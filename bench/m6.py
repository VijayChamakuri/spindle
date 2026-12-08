import asyncio
import json
import os
import sys
import tarfile
from contextlib import asynccontextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import _common
import httpx
import torch
from gen_shared_prefix import TRACE as SHARED
from golden import PROMPTS, gateway_outputs, load_prompts, sample_row
from latency_m3 import OFFLINE, Server, serving, write_json
from loadgen import MAX_TOKENS, TRACE, measure, memory_snapshot, read_trace
from spindle_runner.batched_engine import PagedModelRunner
from spindle_runner.config import DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION
from spindle_runner.kv_blocks import PagedKVPool, Segment
from spindle_runner.model import load_model
from spindle_runner.runtime import download_checkpoint
from spindle_runner.tokenizer import HFTokenizer

OUT = Path("results/m6")
BASE = "fb96c54505fe44191c7d4608a28047d37a2ecff5"
ORIGINAL_RESULTS = "a6d84b39285f7cfe85de6191922fc1c83ec3045d"
LEVELS = (1, 8, 16)
RUNS = 3
BLOCK_SIZE = 16
DEFAULT_BLOCKS = 1024
PRESSURED_BLOCKS = 10
TOLERANCE = 1e-4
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
}
ALL_ON = {"prefix_cache": True, "prefill_chunk": 512, "recompute_preemption": True}
ALL_OFF = {"prefix_cache": False, "prefill_chunk": 0, "recompute_preemption": False}
COUNTERS = (
    "admissions",
    "prefix_hits",
    "prompt_tokens",
    "cached_prompt_tokens",
    "preemptions",
)


def stamp() -> dict:
    sha, dirty = _common.git_state()
    return {
        "schema_version": 1,
        "benchmark": "m6",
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
    }


@asynccontextmanager
async def serve(mode, flags, blocks=DEFAULT_BLOCKS, baseline=None):
    env = {
        **ENV,
        "SPINDLE_KV_NUM_BLOCKS": str(blocks),
        "SPINDLE_PREFIX_CACHE": str(int(flags["prefix_cache"])),
        "SPINDLE_PREFILL_CHUNK": str(flags["prefill_chunk"]),
    }
    worker_env = {**env, "SPINDLE_RUNNER_MODE": "worker"}
    binary = BINARY
    if baseline is not None:
        worker_env["PYTHONPATH"] = str(baseline / "python/spindle_runner/src")
        binary = _common.REPO / "target/m6-baseline/release/spindle-server"
    worker = Server(
        f"m6-{mode}-worker", 8802, ("-m", "spindle_runner.server"), worker_env
    )
    gateway = Server(f"m6-{mode}-gateway", 8801, (), env, str(binary))
    async with (
        serving(worker, MODEL),
        serving(gateway, MODEL),
        httpx.AsyncClient(
            base_url=gateway.base_url, timeout=300, trust_env=False
        ) as client,
    ):
        health = (await client.get("/healthz")).raise_for_status().json()
        assert (health["model_revision"], health["device"], health["dtype"]) == (
            DEFAULT_MODEL_REVISION,
            "cpu",
            "float32",
        )
        assert health["kv_num_blocks"] == blocks
        yield client


async def counters(client):
    metrics = (await client.get("/metrics")).raise_for_status().text
    names = {f"spindle_gateway_{name}_total": name for name in COUNTERS}
    values = dict(
        line.split(maxsplit=1)
        for line in metrics.splitlines()
        if line.partition(" ")[0] in names
    )
    return {name: int(values.get(metric, 0)) for metric, name in names.items()}


async def golden(blocks, reference, items, flags=ALL_ON):
    assert [row["id"] for row in reference] == [item["id"] for item in items]
    async with serve(
        f"golden-{blocks}-{flags['prefill_chunk']}", flags, blocks
    ) as client:
        before = memory_snapshot()
        rows = await gateway_outputs(client, items, MODEL)
        after = memory_snapshot()
        stats = await counters(client)
    return {
        "kv_num_blocks": blocks,
        "memory_before": before,
        "memory_after": after,
        **stats,
        "requests": [
            sample_row(item, frozen["prompt_tokens"], frozen["hf_generate_ids"], row)
            for item, frozen, row in zip(items, reference, rows, strict=True)
        ],
    }


@torch.inference_mode()
def chunk_equivalence():
    before = memory_snapshot()
    os.environ.update(OFFLINE)
    path = download_checkpoint(MODEL, DEFAULT_MODEL_REVISION)
    model = load_model(path, dtype=torch.float32, device="cpu")
    cfg = model.cfg
    full_table = list(range(34))
    chunk_table = list(range(34, 68))
    pool = PagedKVPool(
        None,
        cfg.num_hidden_layers,
        cfg.num_key_value_heads,
        cfg.head_dim,
        torch.float32,
        "cpu",
        dimensions=(68, BLOCK_SIZE),
    )
    runner = PagedModelRunner(model, pool)
    system = read_trace(SHARED)[0]["messages"][0]["content"]

    tokens = HFTokenizer(path).encode_chat(
        [{"role": "user", "content": f"{system} {system}"}]
    )[:529]
    expected = runner.extend_logits(
        tokens, Segment(0, 0, len(tokens), full_table), last_only=False
    )
    errors = {}
    for chunk in (1, 7, 16, 512):
        error = 0.0
        for start in range(0, len(tokens), chunk):
            part = tokens[start : start + chunk]
            logits = runner.extend_logits(
                part, Segment(1, start, len(part), chunk_table), last_only=False
            )
            error = max(
                error, (logits - expected[start : start + len(part)]).abs().max().item()
            )
        errors[str(chunk)] = error
        print(f"extend chunk {chunk}: max abs logit error {error:.8g}", flush=True)
    return {
        "prompt_tokens": len(tokens),
        "max_abs_logit_error": errors,
        "memory_before": before,
        "memory_after": memory_snapshot(),
    }


async def correctness(common, out):
    reference = read_reference()
    items = load_prompts()
    full = await golden(DEFAULT_BLOCKS, reference, items)
    pressure = await golden(PRESSURED_BLOCKS, reference, items)
    print(
        f"golden: {sum(r['match'] for r in full['requests'])}/{len(items)}; "
        f"tiny pool preemptions: {pressure['preemptions']}",
        flush=True,
    )
    chunks = chunk_equivalence()
    matches = sum(row["match"] for row in full["requests"])
    total = sum(len(row["spindle_ids"]) for row in full["requests"])
    pressure_matches = sum(
        row["spindle_ids"] == other["spindle_ids"]
        and row["spindle_finish_reason"] == other["spindle_finish_reason"]
        for row, other in zip(pressure["requests"], full["requests"], strict=True)
    )
    maximum = max(chunks["max_abs_logit_error"].values())
    checks = {
        "golden": matches == len(items) == 20 and total == 861,
        "preemption": pressure_matches == len(items) and pressure["preemptions"] > 0,
        "chunk_equivalence": maximum <= TOLERANCE,
    }
    raw = out / "correctness-samples.json"
    report = {
        **common,
        "trace": PROMPTS.as_posix(),
        "concurrency": len(items),
        "warmup_requests": 0,
        "runs": 1,
        "settings": {
            **ALL_ON,
            "kv_block_size": BLOCK_SIZE,
            "kv_num_blocks": DEFAULT_BLOCKS,
            "pressured_kv_num_blocks": PRESSURED_BLOCKS,
            "max_new_tokens": MAX_TOKENS,
            "max_batch_size": 16,
            "fp32_absolute_tolerance": TOLERANCE,
        },
        "raw_samples_path": raw.as_posix(),
        "checks": checks,
        "metrics": {
            name: _common.single_value(value, unit)
            for name, value, unit in (
                ("prompts_total", len(items), "prompts"),
                ("golden_matches", matches, "prompts"),
                ("tokens_compared", total, "tokens"),
                ("pressure_matches", pressure_matches, "prompts"),
                ("preemptions", pressure["preemptions"], "sequences"),
                ("max_abs_logit_error", maximum, "logit"),
            )
        },
    }
    write_json(
        raw,
        {
            **report,
            "unpressured": full,
            "pressured": pressure,
            "chunk_equivalence": chunks,
        },
    )
    write_json(out / "correctness.json", report)
    print(f"correctness: {checks}", flush=True)


def read_reference():
    path = _common.REPO / "results/m2/golden-batched-mac-cpu-samples.json"
    return json.loads(path.read_text("utf-8"))


async def golden_chunk16(common):
    path = OUT / "correctness.json"
    report = json.loads((_common.REPO / path).read_text("utf-8"))
    raw_path = Path(report["raw_samples_path"])
    raw = json.loads((_common.REPO / raw_path).read_text("utf-8"))
    flags = {**ALL_ON, "prefill_chunk": 16}
    run = await golden(DEFAULT_BLOCKS, read_reference(), load_prompts(), flags)
    requests = run["requests"]
    matched = sum(row["match"] for row in requests)
    compared = sum(
        max(len(row["spindle_ids"]), len(row["hf_generate_ids"])) for row in requests
    )
    report["checks"]["golden_chunk16"] = (
        matched == len(requests) == 20 and compared == 861
    )
    report["metrics"]["golden_chunk16_prompts_matched"] = _common.single_value(
        matched, "prompts"
    )
    report["metrics"]["golden_chunk16_tokens_compared"] = _common.single_value(
        compared, "tokens"
    )
    report["golden_chunk16_run"] = {
        **common,
        "settings": {**report["settings"], **flags},
        "reference_path": "results/m2/golden-batched-mac-cpu-samples.json",
    }
    write_json(raw_path, {**raw, **report, "golden_chunk16": run})
    write_json(path, report)
    print(
        f"golden_chunk16: {matched}/{len(requests)} prompts and {compared} tokens",
        flush=True,
    )


async def sweep(client, mode, trace):
    items = read_trace(_common.REPO / trace)
    levels = {}
    for level in LEVELS:
        runs = []
        for index in range(RUNS + 1):
            before = await counters(client)
            row = await measure(client, "/v1/chat/completions", MODEL, items, level)
            after = await counters(client)
            row.update({name: after[name] - before[name] for name in before})
            if mode != "all-off":
                assert row["admissions"] == len(items)
                assert 0 <= row["cached_prompt_tokens"] <= row["prompt_tokens"]
                row["metrics"]["prefix_request_hit_rate"] = (
                    row["prefix_hits"] / row["admissions"]
                )
                row["metrics"]["prefix_token_hit_rate"] = (
                    row["cached_prompt_tokens"] / row["prompt_tokens"]
                )
            for request in row["requests"]:
                assert (
                    len(request["inter_token_gaps_ms"]) + 1 == request["output_tokens"]
                )
            runs.append(row)
            print(
                f"{trace.stem} {mode} c{level} {'run ' + str(index) if index else 'warmup'}: "
                f"{row['output_tokens']} tokens in {row['wall_s']:.2f}s",
                flush=True,
            )
        levels[str(level)] = {"warmup": runs[0], "runs": runs[1:]}
    return levels


def publish(common, name, trace, data, settings, original=None):
    metrics = {}
    for mode, levels in data.items():
        for level, rows in levels.items():
            for name_in_run in rows["runs"][0]["metrics"]:
                values = [run["metrics"][name_in_run] for run in rows["runs"]]
                if all(value is not None for value in values):
                    unit = (
                        "ratio"
                        if name_in_run.endswith("_hit_rate")
                        else {
                            "throughput": "tokens/s",
                        }.get(name_in_run, "ms")
                    )
                    metrics[f"{mode}_{name_in_run}_c{level}"] = _common.spread(
                        values, unit
                    )
    checks = {"published": True}
    ratio_key = "all_on_to_all_off_throughput_c16"
    if original is not None:
        metrics[ratio_key] = original["metrics"][ratio_key]
        checks = original["checks"]
    elif name == "chunked-prefill":
        denominator = metrics["all-off_throughput_c16"]["value"]
        ratio = _common.spread(
            [
                value / denominator
                for value in metrics["all-on_throughput_c16"]["samples"]
            ],
            "ratio",
        )
        metrics[ratio_key] = ratio
        checks["throughput_threshold"] = 0.95
        checks["throughput_pass"] = ratio["value"] >= 0.95
    raw = OUT / f"{name}-samples.json"
    report = {
        **common,
        "trace": trace.relative_to(_common.REPO).as_posix()
        if trace.is_absolute()
        else trace.as_posix(),
        "concurrency": list(LEVELS),
        "warmup_requests": len(read_trace(_common.REPO / trace)),
        "warmup_rounds": 1,
        "runs": RUNS,
        "settings": {
            "max_new_tokens": MAX_TOKENS,
            "max_batch_size": 16,
            "kv_block_size": BLOCK_SIZE,
            "kv_num_blocks": DEFAULT_BLOCKS,
            "server_env": {**OFFLINE, **ENV},
            "modes": settings,
        },
        "metrics": metrics,
        "checks": checks,
        "raw_samples_path": raw.as_posix(),
    }
    if original is not None:
        report["stop_rule_reference"] = {
            "results_commit": ORIGINAL_RESULTS,
            "raw_samples_path": original["raw_samples_path"],
            **{key: original[key] for key in ("git_sha", "command", "started_at")},
        }
    write_json(raw, {**report, "samples": data})
    write_json(OUT / f"{name}.json", report)
    return checks


async def latency(common, baseline, base_sha):
    groups = (
        (
            "prefix-cache",
            SHARED,
            {"cache-on": ALL_ON, "cache-off": {**ALL_ON, "prefix_cache": False}},
        ),
        (
            "chunked-prefill",
            TRACE,
            {
                "all-on": ALL_ON,
                "chunk-off": {**ALL_ON, "prefill_chunk": 0},
                "all-off": {**ALL_OFF, "engine_git_sha": base_sha},
            },
        ),
    )
    for name, trace, settings in groups:
        data = {}
        original = None
        for mode, flags in settings.items():
            if mode == "all-off" and baseline is None:
                original = json.loads(
                    _common.run(
                        "git", "show", f"{ORIGINAL_RESULTS}:{OUT / (name + '.json')}"
                    )
                )
                samples = json.loads(
                    _common.run(
                        "git",
                        "show",
                        f"{ORIGINAL_RESULTS}:{original['raw_samples_path']}",
                    )
                )
                data[mode] = samples["samples"][mode]
                continue
            async with serve(
                mode, flags, baseline=baseline if mode == "all-off" else None
            ) as client:
                data[mode] = await sweep(client, mode, trace)
        for level in map(str, LEVELS):
            counts = [
                [request["output_tokens"] for request in run["requests"]]
                for levels in data.values()
                for run in levels[level]["runs"]
            ]
            if any(count != counts[0] for count in counts[1:]):
                print(
                    f"{trace.stem} c{level}: per-request output counts differ; see raw samples",
                    flush=True,
                )
        print(
            f"{name}: {publish(common, name, trace, data, settings, original)}",
            flush=True,
        )


def main():
    common = stamp()
    _common.require_clean(common["git_dirty"], allow_dirty=False)
    refresh = sys.argv[1:] == ["--refresh"]
    if sys.argv[1:] and not refresh:
        raise SystemExit("usage: m6.py [--refresh]")
    _common.run(*BUILD)
    if refresh:
        asyncio.run(golden_chunk16(common))
        asyncio.run(latency(common, None, BASE))
    else:
        with TemporaryDirectory(prefix="spindle-m6-") as temp:
            baseline = Path(temp)
            archive = baseline / "source.tar"
            _common.run("git", "archive", "--output", str(archive), BASE)
            with tarfile.open(archive) as source:
                source.extractall(baseline, filter="data")
            _common.run(
                *BUILD,
                "--manifest-path",
                str(baseline / "Cargo.toml"),
                "--target-dir",
                "target/m6-baseline",
            )
            asyncio.run(correctness(common, OUT))
            asyncio.run(golden_chunk16(common))
            asyncio.run(latency(common, baseline, BASE))
    if _common.run("git", "rev-parse", "HEAD") != common["git_sha"]:
        raise SystemExit("HEAD changed during the measurement")


if __name__ == "__main__":
    main()
