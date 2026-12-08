from __future__ import annotations

import asyncio
import copy
import json
import os
import subprocess
import sys
import tempfile
from contextlib import asynccontextmanager
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import _common
import httpx
import jsonschema
import torch
from golden import MAX_NEW_TOKENS, PROMPTS, gateway_outputs, load_prompts
from latency_m3 import OFFLINE, Server, serving, write_json
from loadgen import MAX_TOKENS, TRACE, measure, memory_snapshot, read_trace, sse_data
from safetensors import safe_open
from spindle_runner.config import DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION
from spindle_runner.model import load_eos_token_ids
from spindle_runner.runtime import download_checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

ROOT = _common.REPO
sys.path.insert(0, str(ROOT / "scripts"))
from make_test_adapters import make_suite

OUT = Path("results/m8")
TOOL_CASES = Path("bench/prompts/tool_cases_v1.json")
MODEL = DEFAULT_MODEL_ID
RUNS = 3
CONCURRENCY = 8
FUZZ_ITERS = 20_000
FUZZ_SEED = 20261208
BUILD = ("cargo", "build", "--release", "--locked", "-p", "spindle-server")
BINARY = ROOT / "target/release/spindle-server"
ENV = {
    "SPINDLE_PROVIDERS": "local",
    "SPINDLE_MODEL_ID": MODEL,
    "SPINDLE_MODEL_REVISION": DEFAULT_MODEL_REVISION,
    "SPINDLE_DEVICE": "cpu",
    "SPINDLE_DTYPE": "float32",
    "SPINDLE_ATTENTION": "torch",
    "SPINDLE_CUDA_GRAPHS": "0",
    "SPINDLE_WEIGHTS": "fp32",
    "SPINDLE_SPECULATIVE": "off",
    "SPINDLE_MAX_BATCH_SIZE": "16",
    "SPINDLE_MAX_NEW_TOKENS": str(MAX_TOKENS),
    "SPINDLE_KV_BLOCK_SIZE": "16",
    "SPINDLE_KV_NUM_BLOCKS": "1024",
    "SPINDLE_PREFIX_CACHE": "1",
    "SPINDLE_PREFILL_CHUNK": "512",
}


def stamp(benchmark: str, sha: str, dirty: bool) -> dict:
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
    }


@asynccontextmanager
async def serve_local(label: str, *, extra_env: dict[str, str] | None = None):
    env = {**ENV, **(extra_env or {})}
    worker_env = {**env, "SPINDLE_RUNNER_MODE": "worker"}
    worker = Server(
        f"m8-{label}-worker", 8802, ("-m", "spindle_runner.server"), worker_env
    )
    gateway = Server(f"m8-{label}-gateway", 8801, (), env, str(BINARY))
    async with (
        serving(worker, MODEL),
        serving(gateway, MODEL),
        httpx.AsyncClient(
            base_url=gateway.base_url, timeout=600, trust_env=False
        ) as client,
    ):
        yield client, worker, gateway


def merge_peft_into_hf(
    base_model: AutoModelForCausalLM, adapter_dir: Path
) -> AutoModelForCausalLM:
    merged = copy.deepcopy(base_model).eval()
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text("utf-8"))
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    pairs: dict[tuple[int, str, str], dict[str, torch.Tensor]] = {}
    with safe_open(
        str(adapter_dir / "adapter_model.safetensors"), framework="pt", device="cpu"
    ) as f:
        for key in f.keys():  # noqa: SIM118
            parts = key.removeprefix("base_model.model.").split(".")
            layer, group, proj = int(parts[2]), parts[3], parts[4]
            side = parts[5].removeprefix("lora_")
            pairs.setdefault((layer, group, proj), {})[side] = f.get_tensor(key)
    with torch.no_grad():
        for (layer, group, proj), ab in pairs.items():
            linear = getattr(getattr(merged.model.layers[layer], group), proj)
            linear.weight.add_((ab["B"] @ ab["A"]) * scale)
    return merged


@torch.inference_mode()
def hf_greedy_ids(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    items: list[dict],
    eos: list[int],
) -> list[list[int]]:
    model.generation_config = GenerationConfig(
        do_sample=False,
        max_new_tokens=MAX_NEW_TOKENS,
        eos_token_id=eos,
        pad_token_id=eos[0],
    )
    out = []
    for item in items:
        text = tok.apply_chat_template(
            item["messages"], tokenize=False, add_generation_prompt=True
        )
        inp = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
        gen = model.generate(inp, attention_mask=torch.ones_like(inp))
        out.append(gen[0, inp.shape[1] :].tolist())
    return out


async def check_tools(client: httpx.AsyncClient) -> dict:
    cases = json.loads((ROOT / TOOL_CASES).read_text("utf-8"))
    passed = 0
    total = 0
    rows = []
    for case in cases:
        schemas = {
            t["function"]["name"]: t["function"]["parameters"] for t in case["tools"]
        }
        for stream in (False, True):
            total += 1
            payload = {
                "model": MODEL,
                "messages": case["messages"],
                "tools": case["tools"],
                "tool_choice": case["tool_choice"],
                "temperature": 0,
                "max_tokens": MAX_TOKENS,
                "stream": stream,
            }
            resp = await client.post("/v1/chat/completions", json=payload)
            resp.raise_for_status()
            ok = False
            reason = None
            tool_name = None
            if not stream:
                choice = resp.json()["choices"][0]
                reason = choice["finish_reason"]
                if case["mode"] in ("required", "named"):
                    tc = choice["message"]["tool_calls"][0]
                    tool_name = tc["function"]["name"]
                    args = json.loads(tc["function"]["arguments"])
                    jsonschema.validate(args, schemas[tool_name])
                    ok = reason == "tool_calls" and (
                        case["mode"] != "named"
                        or tool_name == case["tool_choice"]["function"]["name"]
                    )
                elif case["mode"] == "none":
                    ok = "tool_calls" not in choice["message"]
                else:
                    if reason == "tool_calls":
                        tc = choice["message"]["tool_calls"][0]
                        tool_name = tc["function"]["name"]
                        jsonschema.validate(
                            json.loads(tc["function"]["arguments"]), schemas[tool_name]
                        )
                    ok = reason in ("stop", "length", "tool_calls")
            else:
                frames = [
                    line[5:].removeprefix(" ")
                    for line in resp.text.splitlines()
                    if line.startswith("data:")
                ]
                assert frames[-1] == "[DONE]"
                chunks = [json.loads(f) for f in frames[:-1]]
                reasons = [
                    c["choices"][0]["finish_reason"]
                    for c in chunks
                    if c["choices"][0]["finish_reason"]
                ]
                reason = reasons[-1]
                if case["mode"] in ("required", "named"):
                    parts = []
                    for c in chunks:
                        for tc in c["choices"][0]["delta"].get("tool_calls") or []:
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                tool_name = fn["name"]
                            if "arguments" in fn:
                                parts.append(fn["arguments"])
                    jsonschema.validate(json.loads("".join(parts)), schemas[tool_name])
                    ok = reason == "tool_calls" and (
                        case["mode"] != "named"
                        or tool_name == case["tool_choice"]["function"]["name"]
                    )
                elif case["mode"] == "none":
                    ok = not any(
                        "tool_calls" in c["choices"][0]["delta"] for c in chunks
                    )
                else:
                    ok = reason in ("stop", "length", "tool_calls")
            passed += int(ok)
            rows.append(
                {
                    "id": case["id"],
                    "mode": case["mode"],
                    "stream": stream,
                    "finish_reason": reason,
                    "tool": tool_name,
                    "ok": ok,
                }
            )
    return {
        "passed": passed,
        "total": total,
        "all_pass": passed == total,
        "cases": rows,
    }


async def bench_lora(
    sha: str, dirty: bool, adapter_dirs: list[Path]
) -> tuple[dict, dict]:
    common = stamp("m8_lora", sha, dirty)
    swap_before = memory_snapshot()
    golden_items = load_prompts()
    frozen_ref = json.loads(
        (ROOT / "results/m2/golden-batched-mac-cpu-samples.json").read_text("utf-8")
    )
    trace_items = read_trace(ROOT / TRACE)

    ckpt = download_checkpoint(MODEL, DEFAULT_MODEL_REVISION)
    eos = sorted(load_eos_token_ids(ckpt))
    hf_tok = AutoTokenizer.from_pretrained(str(ckpt))
    hf_base = AutoModelForCausalLM.from_pretrained(
        str(ckpt), dtype=torch.float32
    ).eval()
    merged_refs: dict[str, list[list[int]]] = {}
    for ad_dir in adapter_dirs[:2]:
        merged = merge_peft_into_hf(hf_base, ad_dir)
        merged_refs[ad_dir.name] = hf_greedy_ids(merged, hf_tok, golden_items, eos)
        del merged
    embed_texts = ["Hello world", "Paged KV cache in Rust.", "Multi-LoRA hot swap."]
    hf_embeds = []
    with torch.inference_mode():
        for text in embed_texts:
            ids = hf_tok(text, return_tensors="pt")["input_ids"]
            h = hf_base(ids, output_hidden_states=True).hidden_states[-1][0]
            hf_embeds.append(
                torch.nn.functional.normalize(h.mean(dim=0).float(), p=2, dim=-1)
            )
    del hf_base

    async with serve_local("lora") as (client, _worker, _gateway):
        base_rows = await gateway_outputs(client, golden_items, MODEL)
        golden_off_prompts = sum(
            r.token_ids == f["hf_generate_ids"]
            for r, f in zip(base_rows, frozen_ref, strict=True)
        )
        golden_off_tokens = sum(len(f["hf_generate_ids"]) for f in frozen_ref)
        print(
            f"golden (all off): {golden_off_prompts}/20 ({golden_off_tokens} tok)",
            flush=True,
        )

        emb_resp = (
            (
                await client.post(
                    "/v1/embeddings", json={"model": MODEL, "input": embed_texts}
                )
            )
            .raise_for_status()
            .json()
        )
        emb_max_diff = max(
            float(
                (torch.tensor(row["embedding"], dtype=torch.float32) - ref)
                .abs()
                .max()
                .item()
            )
            for row, ref in zip(emb_resp["data"], hf_embeds, strict=True)
        )
        print(f"embeddings max_abs_diff: {emb_max_diff:.2e}", flush=True)

        tool_check = await check_tools(client)
        print(f"tools: {tool_check['passed']}/{tool_check['total']}", flush=True)

        load_ms: list[float] = []
        unload_ms: list[float] = []
        for i in range(5):
            name = f"bench_lat_{i}"
            t0 = perf_counter()
            (
                await client.post(
                    "/v1/adapters", json={"name": name, "path": str(adapter_dirs[0])}
                )
            ).raise_for_status()
            load_ms.append((perf_counter() - t0) * 1000)
            t1 = perf_counter()
            (await client.delete(f"/v1/adapters/{name}")).raise_for_status()
            unload_ms.append((perf_counter() - t1) * 1000)
        print(f"load ms: {load_ms}, unload ms: {unload_ms}", flush=True)

        for ad_dir in adapter_dirs:
            (
                await client.post(
                    "/v1/adapters", json={"name": ad_dir.name, "path": str(ad_dir)}
                )
            ).raise_for_status()

        lora_goldens = {}
        for ad_dir in adapter_dirs[:2]:
            rows = await gateway_outputs(client, golden_items, ad_dir.name)
            ref = merged_refs[ad_dir.name]
            matched = sum(r.token_ids == exp for r, exp in zip(rows, ref, strict=True))
            compared = sum(
                max(len(r.token_ids), len(exp))
                for r, exp in zip(rows, ref, strict=True)
            )
            diff_from_base = sum(
                r.token_ids != b.token_ids for r, b in zip(rows, base_rows, strict=True)
            )
            lora_goldens[ad_dir.name] = {
                "prompts_matched": matched,
                "prompts_total": len(golden_items),
                "tokens_compared": compared,
                "prompts_differing_from_base": diff_from_base,
            }
            print(
                f"lora golden ({ad_dir.name}): {matched}/20 ({compared} tok, {diff_from_base} differ from base)",
                flush=True,
            )

        async def fetch_ids(model_name: str, item: dict) -> list[int]:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"x-spindle-token-ids": "1"},
                json={
                    "model": model_name,
                    "messages": item["messages"],
                    "temperature": 0,
                    "max_tokens": MAX_NEW_TOKENS,
                    "stream": False,
                },
            )
            resp.raise_for_status()
            return resp.json()["spindle_token_ids"]

        mix_models = [MODEL, adapter_dirs[0].name, adapter_dirs[1].name]
        mix_items = golden_items[:3]
        mix_expected = [
            base_rows[0].token_ids,
            merged_refs[adapter_dirs[0].name][1],
            merged_refs[adapter_dirs[1].name][2],
        ]
        mix_got = await asyncio.gather(
            *(fetch_ids(m, it) for m, it in zip(mix_models, mix_items, strict=True))
        )
        mixed_batch_pass = mix_got == mix_expected
        print(f"mixed batch parity: {mixed_batch_pass}", flush=True)

        # Hot swap during c8 run: base requests + adapter requests while loading & unloading swap_0/swap_1.
        swap_errors = 0
        base_mismatches = 0
        swap_items = golden_items[:16]

        async def hot_swap_driver() -> None:
            for j in range(2):
                name = f"swap_{j}"
                await asyncio.sleep(0.2)
                (
                    await client.post(
                        "/v1/adapters",
                        json={"name": name, "path": str(adapter_dirs[j])},
                    )
                ).raise_for_status()
                req = asyncio.create_task(fetch_ids(name, golden_items[j]))
                await asyncio.sleep(0.05)
                (await client.delete(f"/v1/adapters/{name}")).raise_for_status()
                got_swap = await req
                assert got_swap == merged_refs[adapter_dirs[j].name][j]

        sem = asyncio.Semaphore(CONCURRENCY)

        async def run_one(idx: int) -> None:
            nonlocal swap_errors, base_mismatches
            async with sem:
                use_base = idx % 2 == 0
                m = MODEL if use_base else adapter_dirs[idx % 2].name
                try:
                    ids = await fetch_ids(m, swap_items[idx])
                    if use_base and ids != base_rows[idx].token_ids:
                        base_mismatches += 1
                except Exception:  # noqa: BLE001
                    swap_errors += 1

        await asyncio.gather(
            hot_swap_driver(), *(run_one(i) for i in range(len(swap_items)))
        )
        print(
            f"hot swap: errors={swap_errors}, base_mismatches={base_mismatches}",
            flush=True,
        )

        # c8 throughput with 0, 1, and 4 adapters mixed in the batch vs base in the same session.
        sweep: dict[str, dict] = {}
        mode_models = {
            "0_adapters": [MODEL],
            "1_adapter": [MODEL, adapter_dirs[0].name],
            "4_adapters": [d.name for d in adapter_dirs],
        }
        for label, models_cycle in mode_models.items():
            tagged = [
                {**item, "model": models_cycle[i % len(models_cycle)]}
                for i, item in enumerate(trace_items)
            ]
            runs = []
            for idx in range(RUNS + 1):
                row = await measure(
                    client, "/v1/chat/completions", MODEL, tagged, CONCURRENCY
                )
                runs.append(row)
                tag = f"run {idx}" if idx else "warmup"
                print(
                    f"lora {label} c{CONCURRENCY} {tag}: {row['output_tokens']} tok in {row['wall_s']:.2f}s "
                    f"({row['metrics']['throughput']:.2f} tok/s)",
                    flush=True,
                )
            sweep[label] = {"warmup": runs[0], "runs": runs[1:]}

    swap_after = memory_snapshot()
    metrics: dict[str, dict] = {
        "golden_off_prompts_matched": _common.single_value(
            golden_off_prompts, "prompts"
        ),
        "golden_off_tokens_compared": _common.single_value(golden_off_tokens, "tokens"),
        "adapter_load_ms": _common.spread(load_ms, "ms"),
        "adapter_unload_ms": _common.spread(unload_ms, "ms"),
        "embeddings_max_abs_diff": _common.single_value(emb_max_diff, "abs"),
        "hot_swap_dropped_requests": _common.single_value(swap_errors, "requests"),
        "hot_swap_base_mismatches": _common.single_value(base_mismatches, "prompts"),
    }
    base_tp = None
    for label in ("0_adapters", "1_adapter", "4_adapters"):
        runs = sweep[label]["runs"]
        tp = _common.spread([r["metrics"]["throughput"] for r in runs], "tokens/s")
        metrics[f"{label}_throughput_c{CONCURRENCY}"] = tp
        for mname in (
            "ttft_p50",
            "ttft_p99",
            "inter_token_latency_p50",
            "inter_token_latency_p99",
        ):
            vals = [
                r["metrics"][mname] for r in runs if r["metrics"][mname] is not None
            ]
            if vals:
                metrics[f"{label}_{mname}_c{CONCURRENCY}"] = _common.spread(vals, "ms")
        if label == "0_adapters":
            base_tp = tp["value"]
        else:
            metrics[f"{label}_vs_base_c{CONCURRENCY}"] = _common.spread(
                [v / base_tp for v in tp["samples"]], "ratio"
            )

    checks = {
        "golden_off_pass": golden_off_prompts == 20 and golden_off_tokens == 861,
        "lora_golden_pass": all(
            v["prompts_matched"] == 20 for v in lora_goldens.values()
        ),
        "mixed_batch_pass": mixed_batch_pass,
        "hot_swap_pass": swap_errors == 0 and base_mismatches == 0,
        "tools_pass": tool_check["all_pass"],
        "embeddings_pass": emb_max_diff < 1e-4,
    }
    raw_path = OUT / "lora-samples.json"
    report = {
        **common,
        "trace": TRACE.as_posix(),
        "golden_trace": PROMPTS.as_posix(),
        "concurrency": [CONCURRENCY],
        "warmup_rounds": 1,
        "runs": RUNS,
        "swap_before": swap_before,
        "swap_after": swap_after,
        "settings": {
            "max_new_tokens": MAX_TOKENS,
            "max_batch_size": 16,
            "adapters_tested": [d.name for d in adapter_dirs],
            "modes": ["0_adapters", "1_adapter", "4_adapters"],
            "server_env": {**OFFLINE, **ENV},
        },
        "checks": checks,
        "metrics": metrics,
        "raw_samples_path": raw_path.as_posix(),
    }
    samples = {
        **report,
        "lora_goldens": lora_goldens,
        "tool_check": tool_check,
        "load_ms": load_ms,
        "unload_ms": unload_ms,
        "sweep": sweep,
    }
    return report, samples


async def bench_fuzz(sha: str, dirty: bool, adapter_dir: Path) -> tuple[dict, dict]:
    common = {
        **stamp("m8_fuzz", sha, dirty),
        "model": {
            "name": "spindle-fake",
            "revision": None,
            "dtype": "fake",
            "license": None,
        },
        "dtype": "fake",
    }
    swap_before = memory_snapshot()
    env = {
        "SPINDLE_PROVIDERS": "fake",
        "SPINDLE_MAX_BATCH_SIZE": "16",
        "SPINDLE_MAX_QUEUE": "64",
        "SPINDLE_KV_BLOCK_SIZE": "16",
        "SPINDLE_KV_NUM_BLOCKS": "1024",
    }
    worker = Server(
        "m8-fuzz-worker",
        8802,
        ("-m", "spindle_runner.server"),
        {**env, "SPINDLE_RUNNER_MODE": "worker"},
    )
    gateway = Server("m8-fuzz-gateway", 8801, (), env, str(BINARY))
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        fuzz_out = Path(tmp.name)
    try:
        async with serving(worker, "spindle-fake"), serving(gateway, "spindle-fake"):
            fuzz_env = {
                **os.environ,
                "SPINDLE_FUZZ_URL": gateway.base_url,
                "SPINDLE_FUZZ_ITERS": str(FUZZ_ITERS),
                "SPINDLE_FUZZ_SEED": str(FUZZ_SEED),
                "SPINDLE_FUZZ_ADAPTER_DIR": str(adapter_dir),
                "SPINDLE_FUZZ_OUT": str(fuzz_out),
            }
            proc = await asyncio.to_thread(
                subprocess.run,
                [
                    "cargo",
                    "test",
                    "--release",
                    "--locked",
                    "-p",
                    "spindle-server",
                    "--test",
                    "fuzz",
                    "fuzz_live",
                    "--",
                    "--ignored",
                    "--exact",
                    "--nocapture",
                ],
                cwd=ROOT,
                env=fuzz_env,
                capture_output=True,
                text=True,
                check=False,
            )
            async with httpx.AsyncClient(trust_env=False, timeout=5) as c:
                worker_alive = (await c.get(worker.base_url + "/healthz")).is_success
                gateway_alive = (await c.get(gateway.base_url + "/healthz")).is_success
            summary = json.loads(fuzz_out.read_text("utf-8"))
            if proc.returncode != 0:
                raise RuntimeError(f"fuzzer failed:\n{proc.stdout}\n{proc.stderr}")
    finally:
        fuzz_out.unlink(missing_ok=True)

    swap_after = memory_snapshot()
    corpus_count = len(list((ROOT / "fuzz/corpus").glob("*.json")))
    open_crashes = int(summary["crashes"])
    crashes_found_and_fixed = 0
    raw_path = OUT / "fuzz-samples.json"
    report = {
        **common,
        "swap_before": swap_before,
        "swap_after": swap_after,
        "settings": {
            "iterations": FUZZ_ITERS,
            "seed": FUZZ_SEED,
            "corpus_files": corpus_count,
        },
        "checks": {
            "fuzz_pass": open_crashes == 0 and worker_alive and gateway_alive,
            "worker_alive": worker_alive,
            "gateway_alive": gateway_alive,
        },
        "metrics": {
            "iterations": _common.single_value(summary["iterations"], "iterations"),
            "elapsed_s": _common.single_value(summary["elapsed_s"], "s"),
            "crashes_found": _common.single_value(
                crashes_found_and_fixed + open_crashes, "crashes"
            ),
            "crashes_fixed": _common.single_value(crashes_found_and_fixed, "crashes"),
            "open_crashes": _common.single_value(open_crashes, "crashes"),
            "corpus_files": _common.single_value(corpus_count, "files"),
        },
        "raw_samples_path": raw_path.as_posix(),
    }
    return report, {**report, "summary": summary}


async def bench_shutdown(sha: str, dirty: bool) -> tuple[dict, dict]:
    common = stamp("m8_shutdown", sha, dirty)
    swap_before = memory_snapshot()
    worker_env = {**OFFLINE, **ENV, "SPINDLE_RUNNER_MODE": "worker"}
    gateway_env = {**OFFLINE, **ENV}
    worker = Server(
        "m8-shutdown-worker", 8802, ("-m", "spindle_runner.server"), worker_env
    )
    async with serving(worker, MODEL):
        with tempfile.TemporaryFile() as glog:
            gw = await asyncio.create_subprocess_exec(
                str(BINARY),
                cwd=ROOT,
                env={**os.environ, **gateway_env},
                stdout=glog,
                stderr=asyncio.subprocess.STDOUT,
            )
            try:
                async with httpx.AsyncClient(
                    base_url="http://127.0.0.1:8801", timeout=60, trust_env=False
                ) as client:
                    for _ in range(100):
                        try:
                            if (await client.get("/healthz")).is_success:
                                break
                        except httpx.HTTPError:
                            pass
                        await asyncio.sleep(0.05)
                    body = {
                        "model": MODEL,
                        "messages": [
                            {"role": "user", "content": "Count slowly from 1 to 20."}
                        ],
                        "temperature": 0,
                        "max_tokens": 16,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }
                    async with client.stream(
                        "POST", "/v1/chat/completions", json=body
                    ) as resp:
                        resp.raise_for_status()
                        frames = sse_data(resp)
                        first = [await anext(frames), await anext(frames)]
                        t_sig = perf_counter()
                        gw.terminate()
                        probe_status = 0
                        async with asyncio.timeout(5):
                            while True:
                                probe = await client.post(
                                    "/v1/chat/completions",
                                    json={**body, "stream": False, "max_tokens": 2},
                                )
                                probe_status = probe.status_code
                                if probe_status == 503:
                                    break
                                await asyncio.sleep(0.01)
                        rest = [f async for f in frames]
                    exit_code = await asyncio.wait_for(gw.wait(), 35)
                    drain_ms = (perf_counter() - t_sig) * 1000
            finally:
                if gw.returncode is None:
                    gw.kill()
                    await gw.wait()

    all_frames = first + rest
    completed = all_frames[-1] == "[DONE]"
    usage_frame = json.loads(all_frames[-2]) if len(all_frames) >= 2 else {}
    tokens_streamed = usage_frame.get("usage", {}).get("completion_tokens", 0)
    swap_after = memory_snapshot()
    raw_path = OUT / "shutdown-samples.json"
    passed = (
        completed and probe_status == 503 and exit_code == 0 and tokens_streamed > 0
    )
    report = {
        **common,
        "swap_before": swap_before,
        "swap_after": swap_after,
        "settings": {"drain_timeout_s": 30, "in_flight_max_tokens": 16},
        "checks": {
            "shutdown_pass": passed,
            "in_flight_completed": completed,
            "rejected_with_503": probe_status == 503,
            "exit_code_zero": exit_code == 0,
        },
        "metrics": {
            "drain_ms": _common.single_value(drain_ms, "ms"),
            "in_flight_tokens": _common.single_value(tokens_streamed, "tokens"),
            "new_request_status": _common.single_value(probe_status, "status"),
            "exit_code": _common.single_value(exit_code, "code"),
        },
        "raw_samples_path": raw_path.as_posix(),
    }
    return report, {**report, "frames": all_frames}


async def main() -> None:
    await asyncio.to_thread(subprocess.run, BUILD, cwd=ROOT, check=True)
    sha, dirty = _common.git_state()
    with tempfile.TemporaryDirectory(prefix="spindle-m8-adapters-") as tmp:
        adapter_dirs = make_suite(Path(tmp), count=4)
        lora_rep, lora_raw = await bench_lora(sha, dirty, adapter_dirs)
        fuzz_rep, fuzz_raw = await bench_fuzz(sha, dirty, adapter_dirs[0])
        shut_rep, shut_raw = await bench_shutdown(sha, dirty)

    # Write all result files only after every measurement finishes so git_dirty stays false.
    write_json(OUT / "lora-samples.json", lora_raw)
    write_json(OUT / "lora.json", lora_rep)
    write_json(OUT / "fuzz-samples.json", fuzz_raw)
    write_json(OUT / "fuzz.json", fuzz_rep)
    write_json(OUT / "shutdown-samples.json", shut_raw)
    write_json(OUT / "shutdown.json", shut_rep)
    print(
        "M8 checks:",
        lora_rep["checks"],
        fuzz_rep["checks"],
        shut_rep["checks"],
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())
