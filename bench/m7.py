from __future__ import annotations

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from importlib.metadata import version
from pathlib import Path

import _common
import httpx
import jsonschema
from golden import MAX_NEW_TOKENS, PROMPTS, gateway_outputs, load_prompts, sample_row
from latency_m3 import OFFLINE, Server, serving, write_json
from loadgen import MAX_TOKENS, TRACE, measure, memory_snapshot, read_trace
from spindle_runner.config import DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION

OUT = Path("results/m7")
SCHEMAS_PATH = Path("bench/prompts/schemas_v1.json")
LEVELS = (1, 8)
RUNS = 3
BLOCK_SIZE = 16
DEFAULT_BLOCKS = 1024
MODEL = DEFAULT_MODEL_ID
BUILD = ("cargo", "build", "--release", "--locked", "-p", "spindle-server")
BINARY = _common.REPO / "target/release/spindle-server"
ENV = {
    "SPINDLE_PROVIDERS": "local",
    "SPINDLE_MODEL_ID": MODEL,
    "SPINDLE_MODEL_REVISION": DEFAULT_MODEL_REVISION,
    "SPINDLE_DEVICE": "cpu",
    "SPINDLE_DTYPE": "float32",
    "SPINDLE_ATTENTION": "torch",
    "SPINDLE_CUDA_GRAPHS": "0",
    "SPINDLE_MAX_BATCH_SIZE": "16",
    "SPINDLE_MAX_NEW_TOKENS": str(MAX_TOKENS),
    "SPINDLE_KV_BLOCK_SIZE": str(BLOCK_SIZE),
    "SPINDLE_KV_NUM_BLOCKS": str(DEFAULT_BLOCKS),
    "SPINDLE_PREFIX_CACHE": "1",
    "SPINDLE_PREFILL_CHUNK": "512",
}


def stamp(benchmark: str, weight_format: str, speculative_mode: str) -> dict:
    sha, dirty = _common.git_state()
    return {
        "schema_version": 1,
        "benchmark": benchmark,
        "engine": "spindle-rust",
        "command": _common.command_line(),
        "git_sha": sha,
        "git_dirty": dirty,
        "started_at": _common.now_utc(),
        "hardware": _common.mac_hardware(),
        "software": {
            **_common.software(),
            "httpx": version("httpx"),
            "uvicorn": version("uvicorn"),
        },
        "model": _common.model_stamp(MODEL, DEFAULT_MODEL_REVISION, "float32"),
        "dtype": "float32",
        "weight_format": weight_format,
        "speculative_mode": speculative_mode,
    }


def read_reference() -> list[dict]:
    path = _common.REPO / "results/m2/golden-batched-mac-cpu-samples.json"
    return json.loads(path.read_text("utf-8"))


@asynccontextmanager
async def serve(label: str, *, weights: str = "fp32", speculative: str = "off"):
    env = {
        **ENV,
        "SPINDLE_WEIGHTS": weights,
        "SPINDLE_SPECULATIVE": speculative,
    }
    worker_env = {**env, "SPINDLE_RUNNER_MODE": "worker"}
    worker = Server(
        f"m7-{label}-worker", 8802, ("-m", "spindle_runner.server"), worker_env
    )
    gateway = Server(f"m7-{label}-gateway", 8801, (), env, str(BINARY))
    async with (
        serving(worker, MODEL),
        serving(gateway, MODEL),
        httpx.AsyncClient(
            base_url=gateway.base_url, timeout=600, trust_env=False
        ) as client,
    ):
        health = (await client.get("/healthz")).raise_for_status().json()
        assert (health["model_revision"], health["device"], health["dtype"]) == (
            DEFAULT_MODEL_REVISION,
            "cpu",
            "float32",
        )
        assert health["weights"] == weights
        assert health["speculative"] == speculative
        yield client, health


async def spec_counters(client: httpx.AsyncClient) -> dict[str, int]:
    text = (await client.get("/metrics")).raise_for_status().text
    names = {
        "spindle_gateway_spec_drafted_total": "spec_drafted",
        "spindle_gateway_spec_accepted_total": "spec_accepted",
    }
    found = dict(
        line.split(maxsplit=1)
        for line in text.splitlines()
        if line.partition(" ")[0] in names
    )
    return {out: int(found.get(metric, 0)) for metric, out in names.items()}


def token_match_stats(reference: list[dict], rows: list) -> dict:
    matched_prompts = 0
    matching_tokens = 0
    tokens_compared = 0
    for frozen, res in zip(reference, rows, strict=True):
        ref_ids = frozen["hf_generate_ids"]
        got_ids = res.token_ids
        if ref_ids == got_ids:
            matched_prompts += 1
        tokens_compared += max(len(ref_ids), len(got_ids))
        matching_tokens += sum(a == b for a, b in zip(ref_ids, got_ids, strict=False))
    return {
        "prompts_total": len(reference),
        "prompts_matched": matched_prompts,
        "matching_tokens": matching_tokens,
        "tokens_compared": tokens_compared,
        "token_match_rate": matching_tokens / tokens_compared
        if tokens_compared
        else 0.0,
    }


async def run_sweep(
    client: httpx.AsyncClient,
    items: list[dict],
    levels: tuple[int, ...],
    label: str,
    *,
    schemas_by_id: dict[str, dict] | None = None,
) -> dict:
    out = {}
    for level in levels:
        runs = []
        for index in range(RUNS + 1):
            before = await spec_counters(client)
            row = await measure(client, "/v1/chat/completions", MODEL, items, level)
            after = await spec_counters(client)
            drafted = after["spec_drafted"] - before["spec_drafted"]
            accepted = after["spec_accepted"] - before["spec_accepted"]
            row["spec_drafted"] = drafted
            row["spec_accepted"] = accepted
            row["metrics"]["acceptance_rate"] = (
                accepted / drafted if drafted > 0 else 0.0
            )
            if schemas_by_id is not None:
                for req in row["requests"]:
                    schema = schemas_by_id[req["id"]]
                    jsonschema.validate(json.loads(req["content"]), schema)
            runs.append(row)
            tag = f"run {index}" if index else "warmup"
            print(
                f"{label} c{level} {tag}: {row['output_tokens']} tok in {row['wall_s']:.2f}s "
                f"({row['metrics']['throughput']:.2f} tok/s)"
                + (f" spec={accepted}/{drafted}" if drafted else ""),
                flush=True,
            )
        out[str(level)] = {"warmup": runs[0], "runs": runs[1:]}
    return out


async def bench_speculative() -> None:
    common = stamp("m7_speculative", "fp32", "off_vs_ngram")
    swap_before = memory_snapshot()
    reference = read_reference()
    golden_items = load_prompts()
    trace_items = read_trace(_common.REPO / TRACE)

    data: dict[str, dict] = {}
    goldens: dict[str, dict] = {}
    for mode in ("off", "ngram"):
        async with serve(f"spec-{mode}", weights="fp32", speculative=mode) as (
            client,
            _health,
        ):
            before_c = await spec_counters(client)
            rows = await gateway_outputs(client, golden_items, MODEL)
            after_c = await spec_counters(client)
            stats = token_match_stats(reference, rows)
            goldens[mode] = {
                **stats,
                "spec_drafted": after_c["spec_drafted"] - before_c["spec_drafted"],
                "spec_accepted": after_c["spec_accepted"] - before_c["spec_accepted"],
                "requests": [
                    sample_row(
                        item, frozen["prompt_tokens"], frozen["hf_generate_ids"], res
                    )
                    for item, frozen, res in zip(
                        golden_items, reference, rows, strict=True
                    )
                ],
            }
            print(
                f"spec golden ({mode}): {stats['prompts_matched']}/{stats['prompts_total']} "
                f"({stats['tokens_compared']} tok)",
                flush=True,
            )
            data[mode] = await run_sweep(client, trace_items, LEVELS, f"spec-{mode}")

    swap_after = memory_snapshot()
    metrics: dict[str, dict] = {}
    for mode in ("off", "ngram"):
        for level in map(str, LEVELS):
            runs = data[mode][level]["runs"]
            metrics[f"{mode}_throughput_c{level}"] = _common.spread(
                [r["metrics"]["throughput"] for r in runs], "tokens/s"
            )
            for name in (
                "ttft_p50",
                "ttft_p99",
                "inter_token_latency_p50",
                "inter_token_latency_p99",
            ):
                vals = [
                    r["metrics"][name] for r in runs if r["metrics"][name] is not None
                ]
                if vals:
                    metrics[f"{mode}_{name}_c{level}"] = _common.spread(vals, "ms")
            if mode == "ngram":
                metrics[f"ngram_acceptance_rate_c{level}"] = _common.spread(
                    [r["metrics"]["acceptance_rate"] for r in runs], "ratio"
                )
    for level in map(str, LEVELS):
        denom = metrics[f"off_throughput_c{level}"]["value"]
        metrics[f"ngram_speedup_c{level}"] = _common.spread(
            [v / denom for v in metrics[f"ngram_throughput_c{level}"]["samples"]],
            "ratio",
        )
    metrics["golden_off_prompts_matched"] = _common.single_value(
        goldens["off"]["prompts_matched"], "prompts"
    )
    metrics["golden_off_tokens_compared"] = _common.single_value(
        goldens["off"]["tokens_compared"], "tokens"
    )
    metrics["golden_ngram_prompts_matched"] = _common.single_value(
        goldens["ngram"]["prompts_matched"], "prompts"
    )
    metrics["golden_ngram_tokens_compared"] = _common.single_value(
        goldens["ngram"]["tokens_compared"], "tokens"
    )
    checks = {
        "golden_off_pass": (
            goldens["off"]["prompts_matched"] == 20
            and goldens["off"]["tokens_compared"] == 861
        ),
        "golden_ngram_pass": (
            goldens["ngram"]["prompts_matched"] == 20
            and goldens["ngram"]["tokens_compared"] == 861
        ),
        "published": True,
    }
    raw = OUT / "speculative-samples.json"
    report = {
        **common,
        "trace": TRACE.as_posix(),
        "golden_trace": PROMPTS.as_posix(),
        "concurrency": list(LEVELS),
        "warmup_rounds": 1,
        "runs": RUNS,
        "swap_before": swap_before,
        "swap_after": swap_after,
        "settings": {
            "max_new_tokens": MAX_TOKENS,
            "max_batch_size": 16,
            "kv_block_size": BLOCK_SIZE,
            "kv_num_blocks": DEFAULT_BLOCKS,
            "speculative_k": 4,
            "modes": ["off", "ngram"],
            "server_env": {**OFFLINE, **ENV},
        },
        "checks": checks,
        "metrics": metrics,
        "raw_samples_path": raw.as_posix(),
    }
    write_json(raw, {**report, "goldens": goldens, "samples": data})
    write_json(OUT / "speculative.json", report)
    print(f"speculative checks: {checks}", flush=True)


async def bench_quantization() -> None:
    common = stamp("m7_quantization", "fp32_vs_int8_vs_int4", "off")
    swap_before = memory_snapshot()
    reference = read_reference()
    golden_items = load_prompts()
    trace_items = read_trace(_common.REPO / TRACE)

    data: dict[str, dict] = {}
    goldens: dict[str, dict] = {}
    weight_bytes: dict[str, int] = {}
    for fmt in ("fp32", "int8", "int4"):
        async with serve(f"quant-{fmt}", weights=fmt, speculative="off") as (
            client,
            health,
        ):
            weight_bytes[fmt] = int(health["weight_bytes"])
            rows = await gateway_outputs(client, golden_items, MODEL)
            stats = token_match_stats(reference, rows)
            goldens[fmt] = {
                **stats,
                "requests": [
                    sample_row(
                        item, frozen["prompt_tokens"], frozen["hf_generate_ids"], res
                    )
                    for item, frozen, res in zip(
                        golden_items, reference, rows, strict=True
                    )
                ],
            }
            print(
                f"quant ({fmt}): weight_bytes={weight_bytes[fmt]} "
                f"golden={stats['prompts_matched']}/{stats['prompts_total']} "
                f"token_match={stats['token_match_rate']:.2%}",
                flush=True,
            )
            data[fmt] = await run_sweep(client, trace_items, LEVELS, f"quant-{fmt}")

    swap_after = memory_snapshot()
    metrics: dict[str, dict] = {}
    for fmt in ("fp32", "int8", "int4"):
        metrics[f"{fmt}_weight_bytes"] = _common.single_value(
            weight_bytes[fmt], "bytes"
        )
        metrics[f"{fmt}_golden_prompts_matched"] = _common.single_value(
            goldens[fmt]["prompts_matched"], "prompts"
        )
        metrics[f"{fmt}_golden_token_match_rate"] = _common.single_value(
            goldens[fmt]["token_match_rate"], "ratio"
        )
        for level in map(str, LEVELS):
            runs = data[fmt][level]["runs"]
            metrics[f"{fmt}_throughput_c{level}"] = _common.spread(
                [r["metrics"]["throughput"] for r in runs], "tokens/s"
            )
    for fmt in ("int8", "int4"):
        for level in map(str, LEVELS):
            denom = metrics[f"fp32_throughput_c{level}"]["value"]
            metrics[f"{fmt}_vs_fp32_throughput_c{level}"] = _common.spread(
                [v / denom for v in metrics[f"{fmt}_throughput_c{level}"]["samples"]],
                "ratio",
            )
    checks = {
        "fp32_golden_pass": (
            goldens["fp32"]["prompts_matched"] == 20
            and goldens["fp32"]["tokens_compared"] == 861
        ),
        "published": True,
    }
    raw = OUT / "quantization-samples.json"
    report = {
        **common,
        "trace": TRACE.as_posix(),
        "golden_trace": PROMPTS.as_posix(),
        "concurrency": list(LEVELS),
        "warmup_rounds": 1,
        "runs": RUNS,
        "swap_before": swap_before,
        "swap_after": swap_after,
        "settings": {
            "max_new_tokens": MAX_TOKENS,
            "max_batch_size": 16,
            "kv_block_size": BLOCK_SIZE,
            "kv_num_blocks": DEFAULT_BLOCKS,
            "int4_group_size": 128,
            "modes": ["fp32", "int8", "int4"],
            "server_env": {**OFFLINE, **ENV},
        },
        "checks": checks,
        "metrics": metrics,
        "raw_samples_path": raw.as_posix(),
    }
    write_json(raw, {**report, "goldens": goldens, "samples": data})
    write_json(OUT / "quantization.json", report)
    print(f"quantization checks: {checks}", flush=True)


async def bench_constrained() -> None:
    common = stamp("m7_constrained", "fp32", "off")
    swap_before = memory_snapshot()
    schemas = json.loads((_common.REPO / SCHEMAS_PATH).read_text("utf-8"))
    golden_items = load_prompts()
    trace_items = read_trace(_common.REPO / TRACE)

    constrained_trace = []
    schemas_by_id: dict[str, dict] = {}
    for idx, item in enumerate(trace_items):
        entry = schemas[idx % len(schemas)]
        schemas_by_id[item["id"]] = entry["schema"]
        constrained_trace.append(
            {
                **item,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": entry["id"],
                        "schema": entry["schema"],
                        "strict": True,
                    },
                },
            }
        )

    validation_rows: list[dict] = []
    valid_count = 0
    async with serve("constrained", weights="fp32", speculative="off") as (
        client,
        _health,
    ):
        unconstrained_data = await run_sweep(client, trace_items, (1,), "unconstrained")
        constrained_data = await run_sweep(
            client,
            constrained_trace,
            (1,),
            "constrained",
            schemas_by_id=schemas_by_id,
        )

        # Validate every committed schema across every golden prompt (24 x 20 = 480 pairs).
        sem = asyncio.Semaphore(16)

        async def check_pair(entry: dict, item: dict) -> dict:
            async with sem:
                resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": MODEL,
                        "messages": item["messages"],
                        "max_tokens": MAX_NEW_TOKENS,
                        "temperature": 0,
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": entry["id"],
                                "schema": entry["schema"],
                                "strict": True,
                            },
                        },
                    },
                )
                payload = resp.raise_for_status().json()
                text = payload["choices"][0]["message"]["content"]
                ok = True
                error = None
                try:
                    jsonschema.validate(json.loads(text), entry["schema"])
                except Exception as exc:  # noqa: BLE001
                    ok = False
                    error = str(exc)
                return {
                    "schema_id": entry["id"],
                    "prompt_id": item["id"],
                    "valid": ok,
                    "error": error,
                    "completion_tokens": payload["usage"]["completion_tokens"],
                    "finish_reason": payload["choices"][0]["finish_reason"],
                }

        validation_rows = await asyncio.gather(
            *(check_pair(entry, item) for entry in schemas for item in golden_items)
        )
        valid_count = sum(row["valid"] for row in validation_rows)
        print(
            f"constrained validation: {valid_count}/{len(validation_rows)} valid "
            f"({len(schemas)} schemas x {len(golden_items)} golden prompts)",
            flush=True,
        )

    swap_after = memory_snapshot()
    u_runs = unconstrained_data["1"]["runs"]
    c_runs = constrained_data["1"]["runs"]
    u_tp = _common.spread([r["metrics"]["throughput"] for r in u_runs], "tokens/s")
    c_tp = _common.spread([r["metrics"]["throughput"] for r in c_runs], "tokens/s")
    ratio = _common.spread([v / u_tp["value"] for v in c_tp["samples"]], "ratio")
    metrics = {
        "unconstrained_throughput_c1": u_tp,
        "constrained_throughput_c1": c_tp,
        "constrained_to_unconstrained_c1": ratio,
        "schemas_total": _common.single_value(len(schemas), "schemas"),
        "prompts_total": _common.single_value(len(golden_items), "prompts"),
        "pairs_total": _common.single_value(len(validation_rows), "pairs"),
        "pairs_valid": _common.single_value(valid_count, "pairs"),
        "validation_rate": _common.single_value(
            valid_count / len(validation_rows), "ratio"
        ),
    }
    checks = {
        "validation_pass": valid_count == len(validation_rows) and len(schemas) >= 20,
        "published": True,
    }
    raw = OUT / "constrained-samples.json"
    report = {
        **common,
        "trace": TRACE.as_posix(),
        "golden_trace": PROMPTS.as_posix(),
        "schemas_path": SCHEMAS_PATH.as_posix(),
        "concurrency": [1],
        "warmup_rounds": 1,
        "runs": RUNS,
        "swap_before": swap_before,
        "swap_after": swap_after,
        "settings": {
            "max_new_tokens": MAX_TOKENS,
            "max_batch_size": 16,
            "kv_block_size": BLOCK_SIZE,
            "kv_num_blocks": DEFAULT_BLOCKS,
            "modes": ["unconstrained", "constrained"],
            "server_env": {**OFFLINE, **ENV},
        },
        "checks": checks,
        "metrics": metrics,
        "raw_samples_path": raw.as_posix(),
    }
    write_json(
        raw,
        {
            **report,
            "samples": {
                "unconstrained": unconstrained_data,
                "constrained": constrained_data,
            },
            "validation": validation_rows,
        },
    )
    write_json(OUT / "constrained.json", report)
    print(f"constrained checks: {checks}", flush=True)


def main() -> None:
    sha, dirty = _common.git_state()
    allow_dirty = "--allow-dirty" in sys.argv[1:]
    _common.require_clean(dirty, allow_dirty=allow_dirty)
    _common.run(*BUILD)
    asyncio.run(bench_speculative())
    asyncio.run(bench_quantization())
    asyncio.run(bench_constrained())
    if _common.git_state()[0] != sha:
        raise SystemExit("HEAD changed during measurement")


if __name__ == "__main__":
    main()
