from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import signal
import subprocess
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import _common
import httpx
import m5_run
import m9_run
from latency_m3 import Server, serving
from loadgen import MAX_TOKENS, TRACE, closed_loop, measure, read_trace
from spindle_runner.runtime import download_checkpoint

LEVELS = m9_run.CONCURRENCIES
HF_LEVELS = (1, 8)
WARMUPS = 1
RUNS = 3
LLAMA_CTX = 65536
LLAMA_SLOTS = 32
GPU_MEM_LIMIT_MIB = 2000
SHARED_TRACE = Path("bench/prompts/shared_prefix_v1.jsonl")
ENGINES = ("hf-generate", "spindle-rust", "vllm", "llamacpp")


async def compare_client(
    engine: str,
    url: str,
    model_name: str,
    items: list[dict],
    levels: tuple[int, ...] = LEVELS,
    *,
    warmups: int = WARMUPS,
    runs: int = RUNS,
    ignore_eos: bool = True,
) -> tuple[dict, dict]:
    extra = {"ignore_eos": True} if ignore_eos else None
    per_level: dict[str, dict] = {}
    prompt_lengths: dict[str, int] = {}
    output_totals: dict[str, list[int]] = {}
    async with httpx.AsyncClient(timeout=600, trust_env=False) as client:
        for level in levels:
            for _ in range(warmups):
                await closed_loop(
                    client, url, model_name, items[:level], level, extra=extra
                )
            run_rows = []
            for idx in range(runs):
                row = await measure(client, url, model_name, items, level, extra=extra)
                for req in row["requests"]:
                    if req.get("prompt_tokens") is not None:
                        prompt_lengths[req["id"]] = req["prompt_tokens"]
                run_rows.append(row)
                print(
                    f"{engine} c{level} run {idx + 1}: {row['output_tokens']} tok "
                    f"({row['metrics']['throughput']:.2f} tok/s)",
                    flush=True,
                )
            per_level[str(level)] = {"runs": run_rows}
            output_totals[str(level)] = [r["output_tokens"] for r in run_rows]

    metrics: dict[str, dict] = {}
    for level_str, data in per_level.items():
        for name in (
            "throughput",
            "ttft_p50",
            "ttft_p99",
            "inter_token_latency_p50",
            "inter_token_latency_p99",
        ):
            vals = [
                r["metrics"][name]
                for r in data["runs"]
                if r["metrics"].get(name) is not None
            ]
            if vals:
                metrics[f"{name}_c{level_str}"] = _common.spread(
                    vals, "tokens/s" if name == "throughput" else "ms"
                )
        metrics[f"output_tokens_c{level_str}"] = _common.spread(
            output_totals[level_str], "tokens"
        )
    report = {
        "engine": engine,
        "trace": Path(TRACE).as_posix(),
        "concurrency": list(levels),
        "concurrencies": list(levels),
        "warmup_rounds": warmups,
        "runs": runs,
        "runs_per_cell": {"warmup": warmups, "measured": runs},
        "ignore_eos": ignore_eos,
        "prompt_tokens_by_id": prompt_lengths,
        "metrics": metrics,
    }
    return report, {"engine": engine, "levels": per_level}


def summarize_comparisons(reports: dict[str, dict]) -> dict:
    hf = reports.get("hf-generate", {}).get("metrics", {})
    vllm = reports.get("vllm", {}).get("metrics", {})
    ratios: dict[str, dict[str, dict[str, float]]] = {}
    for engine, rep in reports.items():
        m = rep.get("metrics", {})
        ratios[engine] = {"vs_hf": {}, "vs_vllm": {}}
        for level in map(str, LEVELS):
            key = f"throughput_c{level}"
            if key not in m:
                continue
            val = m[key]["value"]
            if key in hf and hf[key]["value"] > 0:
                ratios[engine]["vs_hf"][level] = val / hf[key]["value"]
            if key in vllm and vllm[key]["value"] > 0:
                ratios[engine]["vs_vllm"][level] = val / vllm[key]["value"]

    prompt_mismatches = []
    ref_prompts = reports.get("hf-generate", {}).get("prompt_tokens_by_id") or next(
        (
            r.get("prompt_tokens_by_id", {})
            for r in reports.values()
            if r.get("prompt_tokens_by_id")
        ),
        {},
    )
    for pid, ref_len in sorted(ref_prompts.items()):
        seen = {
            eng: rep.get("prompt_tokens_by_id", {}).get(pid)
            for eng, rep in reports.items()
            if pid in rep.get("prompt_tokens_by_id", {})
        }
        if len(set(seen.values())) > 1:
            prompt_mismatches.append({"id": pid, "ref": ref_len, "by_engine": seen})

    return {
        "engines": list(reports),
        "concurrency": list(LEVELS),
        "ratios": ratios,
        "prompt_length_mismatch": bool(prompt_mismatches),
        "prompt_mismatches": prompt_mismatches,
        "metrics": {
            f"{eng}_{k}": v
            for eng, rep in reports.items()
            for k, v in rep.get("metrics", {}).items()
        },
    }


def _spindle_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    return {
        "SPINDLE_PROVIDERS": "local",
        "SPINDLE_MODEL_ID": m9_run.MODEL_7["name"],
        "SPINDLE_MODEL_REVISION": m9_run.MODEL_7["revision"],
        "SPINDLE_DEVICE": "cuda",
        "SPINDLE_DTYPE": "bfloat16",
        "SPINDLE_ATTENTION": "triton",
        "SPINDLE_CUDA_GRAPHS": "1",
        "SPINDLE_PREFIX_CACHE": "1",
        "SPINDLE_PREFILL_CHUNK": "512",
        "SPINDLE_MAX_BATCH_SIZE": "32",
        "SPINDLE_MAX_NEW_TOKENS": str(MAX_TOKENS),
        "SPINDLE_KV_BLOCK_SIZE": "16",
        "SPINDLE_KV_NUM_BLOCKS": "4096",
        **(extra or {}),
    }


@asynccontextmanager
async def serve_spindle(label: str, extra: dict[str, str] | None = None):
    env = _spindle_env(extra)
    worker = Server(
        f"m9-{label}-worker",
        8802,
        ("-m", "spindle_runner.server"),
        {**env, "SPINDLE_RUNNER_MODE": "worker"},
    )
    gateway = Server(
        f"m9-{label}-gateway",
        8801,
        (),
        env,
        str(_common.REPO / "target/release/spindle-server"),
    )
    async with (
        serving(worker, m9_run.MODEL_7["name"], 240),
        serving(gateway, m9_run.MODEL_7["name"], 120),
    ):
        yield gateway.base_url


async def wait_ready(url: str, timeout: float = 300.0) -> None:
    async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            try:
                if (await client.get(url)).is_success:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.5)
    raise RuntimeError(f"server not ready at {url}")


async def stop_process_group(
    proc: asyncio.subprocess.Process, timeout: float = 30.0
) -> float:
    started = monotonic()
    if proc.returncode is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=timeout)
        except TimeoutError:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()
    return monotonic() - started


async def wait_gpu_free(
    engine: str,
    *,
    limit_mib: int = GPU_MEM_LIMIT_MIB,
    timeout: float = 60.0,
    interval: float = 2.0,
) -> int:
    deadline = monotonic() + timeout
    used = -1
    while True:
        proc = await asyncio.create_subprocess_exec(
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(
                f"{engine}: nvidia-smi memory check failed: {err.decode(errors='replace').strip()}"
            )
        lines = [line.strip() for line in out.decode().splitlines() if line.strip()]
        used = max(int(line) for line in lines)
        if used < limit_mib:
            return used
        if monotonic() >= deadline:
            raise RuntimeError(
                f"{engine}: GPU memory still {used} MiB in use after {int(timeout)}s (limit {limit_mib} MiB)"
            )
        await asyncio.sleep(interval)


async def run_compare_engine(
    engine: str,
    output: Path,
    *,
    checkpoint: str | None = None,
    vllm_python: str | None = None,
    llama_server: str | None = None,
    gguf: str | None = None,
    dry: bool = False,
) -> None:
    items = read_trace(_common.REPO / TRACE)
    model_name = m9_run.MODEL_7["name"]
    levels = HF_LEVELS if engine == "hf-generate" else LEVELS
    extra_meta: dict[str, object] = {}
    stack = AsyncExitStack()
    shutdown_s = 0.0
    try:
        if engine == "spindle-rust":
            base = await stack.enter_async_context(serve_spindle("compare"))
            url = base + "/v1/chat/completions"
        elif engine == "hf-generate":
            env = _spindle_env({"SPINDLE_HF_BASELINE_PORT": "8803"})
            srv = Server("m9-hf", 8803, ("bench/hf_server.py",), env)
            await stack.enter_async_context(serving(srv, model_name, 240))
            url = srv.base_url + "/v1/chat/completions"
        elif engine == "vllm":
            assert vllm_python and checkpoint
            proc = await asyncio.create_subprocess_exec(
                vllm_python,
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--host",
                "127.0.0.1",
                "--port",
                "8804",
                "--model",
                checkpoint,
                "--served-model-name",
                model_name,
                "--dtype",
                "bfloat16",
                "--max-model-len",
                "4096",
                "--gpu-memory-utilization",
                "0.9",
                start_new_session=True,
            )
            stack.push_async_callback(stop_process_group, proc)
            await wait_ready("http://127.0.0.1:8804/health", 300)
            url = "http://127.0.0.1:8804/v1/chat/completions"
        elif engine == "llamacpp":
            assert llama_server and gguf
            extra_meta["ctx_per_slot"] = LLAMA_CTX // LLAMA_SLOTS
            proc = await asyncio.create_subprocess_exec(
                llama_server,
                "--host",
                "127.0.0.1",
                "--port",
                "8805",
                "-m",
                gguf,
                "-a",
                model_name,
                "-ngl",
                "99",
                "-c",
                str(LLAMA_CTX),
                "-np",
                str(LLAMA_SLOTS),
                "--jinja",
                "--metrics",
                start_new_session=True,
            )
            stack.push_async_callback(stop_process_group, proc)
            await wait_ready("http://127.0.0.1:8805/health", 300)
            url = "http://127.0.0.1:8805/v1/chat/completions"
        else:
            raise ValueError(f"unknown engine: {engine}")

        report, samples = await compare_client(
            engine, url, model_name, items, levels=levels
        )
    finally:
        t_down = monotonic()
        await stack.aclose()
        shutdown_s = monotonic() - t_down

    gpu_mem_after = None if dry else await wait_gpu_free(engine)
    raw = output.with_name(output.stem + "-samples.json")
    m5_run.write(raw, samples)
    m5_run.write(
        output,
        report
        | extra_meta
        | {
            "shutdown_seconds": shutdown_s,
            "gpu_mem_used_mib_after": gpu_mem_after,
            "raw_samples_path": f"results/m9/{raw.name}",
        },
    )


async def _prom_counters(
    client: httpx.AsyncClient, names: dict[str, str]
) -> dict[str, int]:
    text = (await client.get("/metrics")).raise_for_status().text
    found = dict(
        line.split(maxsplit=1)
        for line in text.splitlines()
        if line.partition(" ")[0] in names
    )
    return {out: int(float(found.get(k, 0))) for k, out in names.items()}


async def run_extras_kv_prefix_chunk(output: Path) -> None:
    model_name = m9_run.MODEL_7["name"]
    shared = read_trace(_common.REPO / SHARED_TRACE)
    trace = read_trace(_common.REPO / TRACE)
    prefix_out: dict[str, dict] = {}
    prefix_names = {
        "spindle_gateway_admissions_total": "admissions",
        "spindle_gateway_prefix_hits_total": "prefix_hits",
        "spindle_gateway_prompt_tokens_total": "prompt_tokens",
        "spindle_gateway_cached_prompt_tokens_total": "cached_prompt_tokens",
    }
    for mode, flag in (("cache-on", "1"), ("cache-off", "0")):
        async with (
            serve_spindle(mode, {"SPINDLE_PREFIX_CACHE": flag}) as base,
            httpx.AsyncClient(base_url=base, timeout=600, trust_env=False) as client,
        ):
            for level in (1, 8, 16):
                await closed_loop(
                    client, "/v1/chat/completions", model_name, shared[:level], level
                )
                runs = []
                for _ in range(RUNS):
                    before = await _prom_counters(client, prefix_names)
                    row = await measure(
                        client, "/v1/chat/completions", model_name, shared, level
                    )
                    after = await _prom_counters(client, prefix_names)
                    adm = max(1, after["admissions"] - before["admissions"])
                    ptok = max(1, after["prompt_tokens"] - before["prompt_tokens"])
                    row["metrics"]["request_hit_rate"] = (
                        after["prefix_hits"] - before["prefix_hits"]
                    ) / adm
                    row["metrics"]["token_hit_rate"] = (
                        after["cached_prompt_tokens"] - before["cached_prompt_tokens"]
                    ) / ptok
                    runs.append(row)
                prefix_out[f"{mode}_c{level}"] = {
                    k: _common.spread(
                        [r["metrics"][k] for r in runs],
                        "ms" if "ttft" in k else "ratio",
                    )
                    for k in (
                        "request_hit_rate",
                        "token_hit_rate",
                        "ttft_p50",
                        "ttft_p99",
                    )
                }

    chunk_out: dict[str, dict] = {}
    kv_waste: dict[str, dict] = {}
    for mode, chunk in (("chunk-on", "512"), ("chunk-off", "0")):
        async with (
            serve_spindle(
                mode, {"SPINDLE_PREFILL_CHUNK": chunk, "SPINDLE_CAPTURE_STEPS": "1"}
            ) as base,
            httpx.AsyncClient(base_url=base, timeout=600, trust_env=False) as client,
        ):
            await closed_loop(
                client, "/v1/chat/completions", model_name, trace[:16], 16
            )
            await client.post("/internal/step-samples")
            runs = []
            paged_means, contig_means = [], []
            for _ in range(RUNS):
                row = await measure(
                    client, "/v1/chat/completions", model_name, trace, 16
                )
                steps = (
                    (await client.post("/internal/step-samples"))
                    .raise_for_status()
                    .json()
                )
                if steps:
                    paged_means.append(
                        sum(s["stats"]["kv_waste"] for s in steps) / len(steps)
                    )
                    contig_means.append(
                        sum(s["stats"]["contiguous_waste"] for s in steps) / len(steps)
                    )
                runs.append(row)
            chunk_out[mode] = {
                "throughput_c16": _common.spread(
                    [r["metrics"]["throughput"] for r in runs], "tokens/s"
                ),
                "inter_token_latency_p99_c16": _common.spread(
                    [r["metrics"]["inter_token_latency_p99"] for r in runs], "ms"
                ),
            }
            if mode == "chunk-on" and paged_means:
                kv_waste = {
                    "paged_mean_waste": _common.spread(paged_means, "ratio"),
                    "contiguous_mean_waste": _common.spread(contig_means, "ratio"),
                }
    m5_run.write(
        output,
        {
            "prefix_cache": prefix_out,
            "chunked_prefill": chunk_out,
            "kv_waste": kv_waste,
        },
    )


async def run_extras_speculative(output: Path) -> None:
    model_name = m9_run.MODEL_7["name"]
    trace = read_trace(_common.REPO / TRACE)
    spec_names = {
        "spindle_gateway_spec_drafted_total": "drafted",
        "spindle_gateway_spec_accepted_total": "accepted",
    }
    res: dict[str, dict] = {}
    for mode in ("off", "ngram"):
        async with (
            serve_spindle(f"spec-{mode}", {"SPINDLE_SPECULATIVE": mode}) as base,
            httpx.AsyncClient(base_url=base, timeout=600, trust_env=False) as client,
        ):
            for level in (1, 8):
                await closed_loop(
                    client, "/v1/chat/completions", model_name, trace[:level], level
                )
                runs = []
                for _ in range(RUNS):
                    before = await _prom_counters(client, spec_names)
                    row = await measure(
                        client, "/v1/chat/completions", model_name, trace, level
                    )
                    after = await _prom_counters(client, spec_names)
                    d = after["drafted"] - before["drafted"]
                    a = after["accepted"] - before["accepted"]
                    row["metrics"]["acceptance_rate"] = a / d if d else 0.0
                    runs.append(row)
                res[f"{mode}_throughput_c{level}"] = _common.spread(
                    [r["metrics"]["throughput"] for r in runs], "tokens/s"
                )
                if mode == "ngram":
                    res[f"ngram_acceptance_c{level}"] = _common.spread(
                        [r["metrics"]["acceptance_rate"] for r in runs], "ratio"
                    )
    for level in (1, 8):
        off_tp = res[f"off_throughput_c{level}"]["value"]
        res[f"ngram_speedup_c{level}"] = _common.spread(
            [v / off_tp for v in res[f"ngram_throughput_c{level}"]["samples"]], "ratio"
        )
    m5_run.write(output, {"speculative_k": 4, "metrics": res})


async def collect_profiler(
    name: str, proc: asyncio.subprocess.Process | None, svg: Path
) -> tuple[str | None, dict]:
    if proc is None:
        return None, {
            "ok": False,
            "exit_code": None,
            "stderr": f"{name} binary not found",
        }
    _, err = await proc.communicate()
    tail = "\n".join(err.decode(errors="replace").splitlines()[-10:])
    if proc.returncode != 0 or not svg.is_file() or svg.stat().st_size == 0:
        return None, {"ok": False, "exit_code": proc.returncode, "stderr": tail}
    return f"results/m9/profile/{svg.name}", {"ok": True, "exit_code": 0}


def profile_payload(
    worker: tuple[str | None, dict],
    gateway: tuple[str | None, dict],
    top20: list[dict],
) -> dict:
    worker_rel, pyspy_info = worker
    gateway_rel, fg_info = gateway
    errors = [
        f"{tool}: exit={info['exit_code']} {info.get('stderr', '')}".strip()
        for tool, info in (("py-spy", pyspy_info), ("flamegraph", fg_info))
        if not info["ok"]
    ]
    payload = {
        "status": "failed" if errors else "ok",
        "worker_svg": worker_rel,
        "gateway_svg": gateway_rel,
        "profilers": {"py_spy": pyspy_info, "flamegraph": fg_info},
        "cuda_kernels_json": "results/m9/profile/cuda-kernels-top20.json",
        "top20": top20,
    }
    if errors:
        payload["error"] = "; ".join(errors)
    return payload


async def run_profile_spindle(output: Path) -> None:
    import torch
    from spindle_runner.batched_engine import PagedModelRunner
    from spindle_runner.kv_blocks import PagedKVPool, Segment
    from spindle_runner.model import load_model

    prof_dir = output.parent / "profile"
    prof_dir.mkdir(parents=True, exist_ok=True)
    worker_svg = prof_dir / "worker-pyspy.svg"
    gateway_svg = prof_dir / "gateway-flamegraph.svg"
    cuda_json = prof_dir / "cuda-kernels-top20.json"
    env = _spindle_env()
    worker_proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "spindle_runner.server",
        env={**os.environ, **env, "SPINDLE_RUNNER_MODE": "worker"},
    )
    gw_proc = None
    pyspy = None
    rust_fg = None
    try:
        await wait_ready("http://127.0.0.1:8802/healthz", 240)
        gw_proc = await asyncio.create_subprocess_exec(
            str(_common.REPO / "target/release/spindle-server"),
            env={**os.environ, **env},
        )
        await wait_ready("http://127.0.0.1:8801/healthz", 120)
        items = read_trace(_common.REPO / TRACE)
        async with httpx.AsyncClient(
            base_url="http://127.0.0.1:8801", timeout=600, trust_env=False
        ) as client:
            await closed_loop(
                client, "/v1/chat/completions", m9_run.MODEL_7["name"], items[:16], 16
            )
            pyspy_bin = shutil.which("py-spy") or str(
                Path(sys.executable).parent / "py-spy"
            )
            if Path(pyspy_bin).is_file():
                pyspy = await asyncio.create_subprocess_exec(
                    pyspy_bin,
                    "record",
                    "-o",
                    str(worker_svg),
                    "--pid",
                    str(worker_proc.pid),
                    "--duration",
                    "20",
                    "--nonblocking",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
            fg_bin = shutil.which("flamegraph")
            if fg_bin:
                rust_fg = await asyncio.create_subprocess_exec(
                    fg_bin,
                    "--pid",
                    str(gw_proc.pid),
                    "-o",
                    str(gateway_svg),
                    "--",
                    "sleep",
                    "20",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
            await measure(
                client, "/v1/chat/completions", m9_run.MODEL_7["name"], items, 16
            )
            worker_rel, pyspy_info = await collect_profiler("py-spy", pyspy, worker_svg)
            gateway_rel, fg_info = await collect_profiler(
                "flamegraph", rust_fg, gateway_svg
            )
    finally:
        for p in (gw_proc, worker_proc):
            if p and p.returncode is None:
                p.terminate()
                await p.wait()

    ckpt = download_checkpoint(m9_run.MODEL_7["name"], m9_run.MODEL_7["revision"])
    model = load_model(ckpt, dtype=torch.bfloat16, device="cuda")
    pool = PagedKVPool(
        None,
        model.cfg.num_hidden_layers,
        model.cfg.num_key_value_heads,
        model.cfg.head_dim,
        torch.bfloat16,
        torch.device("cuda"),
        dimensions=(1024, 16),
    )
    runner = PagedModelRunner(model, pool, attention="triton", cuda_graphs=False)
    segs = [Segment(i, 0, 32, [i * 2, i * 2 + 1]) for i in range(16)]
    for s in segs:
        runner.prefill_tokens([1] * 32, s)
    dec_segs = [Segment(i, 32, 1, [i * 2, i * 2 + 1, 64 + i]) for i in range(16)]
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        for _ in range(5):
            runner.decode_tokens([2] * 16, dec_segs)
        torch.cuda.synchronize()
    rows = sorted(
        prof.key_averages(),
        key=lambda e: getattr(e, "self_device_time_total", 0),
        reverse=True,
    )[:20]
    top20 = [
        {
            "name": e.key,
            "calls": e.count,
            "cuda_time_us": float(getattr(e, "self_device_time_total", 0.0)),
            "cpu_time_us": float(e.self_cpu_time_total),
        }
        for e in rows
    ]
    m5_run.write(cuda_json, {"top20": top20})
    m5_run.write(
        output,
        profile_payload((worker_rel, pyspy_info), (gateway_rel, fg_info), top20),
    )


def convert_gguf(
    checkpoint: str, llama_dir: str, llama_python: str, gguf: str, output: Path
) -> None:
    script = str(Path(llama_dir) / "convert_hf_to_gguf.py")
    for dtype in ("bf16", "f16"):
        proc = subprocess.run(
            [llama_python, script, checkpoint, "--outfile", gguf, "--outtype", dtype],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            m5_run.write(output, {"gguf_path": gguf, "gguf_dtype": dtype})
            return
    raise SystemExit(f"GGUF conversion failed: {proc.stderr[-1000:]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage")
    parser.add_argument("output", type=Path)
    parser.add_argument("--engine")
    parser.add_argument("--checkpoint")
    parser.add_argument("--vllm-python")
    parser.add_argument("--llama-dir")
    parser.add_argument("--llama-python")
    parser.add_argument("--llama-server")
    parser.add_argument("--gguf")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.stage == "versions":
        import torch

        def probe(cmd: list[str]) -> str | None:
            try:
                return (
                    subprocess.check_output(
                        cmd, text=True, stderr=subprocess.STDOUT, timeout=20
                    )
                    .strip()
                    .splitlines()[-1]
                )
            except Exception:  # noqa: BLE001
                return None

        m5_run.write(
            args.output,
            {
                "torch": torch.__version__,
                "triton": version("triton"),
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None,
                "ninja_version": version("ninja"),
                "flashinfer_version": version("flashinfer-python"),
                "vllm_version": probe(
                    [args.vllm_python, "-c", "import vllm; print(vllm.__version__)"]
                )
                if args.vllm_python
                else None,
                "llamacpp_version": probe([args.llama_server, "--version"])
                if args.llama_server
                else None,
            },
        )
    elif args.stage == "download-7b":
        path = download_checkpoint(m9_run.MODEL_7["name"], m9_run.MODEL_7["revision"])
        m5_run.write(args.output, {"model": m9_run.MODEL_7, "checkpoint": str(path)})
    elif args.stage == "convert-gguf":
        convert_gguf(
            args.checkpoint, args.llama_dir, args.llama_python, args.gguf, args.output
        )
    elif args.stage == "compare-engine":
        asyncio.run(
            run_compare_engine(
                args.engine,
                args.output,
                checkpoint=args.checkpoint,
                vllm_python=args.vllm_python,
                llama_server=args.llama_server,
                gguf=args.gguf,
                dry=args.dry_run,
            )
        )
    elif args.stage == "summarize-compare":
        reports = {
            eng: m5_run.read(args.output.parent / f"compare-{eng}.json")
            for eng in ENGINES
            if (args.output.parent / f"compare-{eng}.json").is_file()
        }
        m5_run.write(args.output, summarize_comparisons(reports))
    elif args.stage == "extras-kv-prefix-chunk":
        asyncio.run(run_extras_kv_prefix_chunk(args.output))
    elif args.stage == "extras-speculative":
        asyncio.run(run_extras_speculative(args.output))
    elif args.stage == "profile-spindle":
        asyncio.run(run_profile_spindle(args.output))
    else:
        raise SystemExit(f"unknown stage: {args.stage}")


if __name__ == "__main__":
    main()
