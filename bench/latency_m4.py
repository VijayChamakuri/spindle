"""Run the fixed M4 Mac CPU SSE sweep across Rust, standalone Python and serial HF."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import monotonic

import _common
import httpx
from latency_m3 import (
    LEVELS,
    OFFLINE,
    RUNS,
    SCRATCH,
    SPINDLE_BATCH,
    WARMUP,
    CountMismatch,
    Server,
    diagnose_counts,
    serving,
    summarize,
    write_json,
)
from loadgen import MAX_TOKENS, TRACE, closed_loop, measure, percentile, read_trace
from spindle_runner.config import DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION, load_config

OUT = Path("results/m4")
GATEWAY = "http://127.0.0.1:8801"
CAPTURE = GATEWAY + "/internal/step-samples"
RUST_BINARY = "target/release/spindle-server"
BUILD = ("cargo", "build", "--release", "--locked", "-p", "spindle-server")
RUST_ENV = {
    "SPINDLE_PROVIDERS": "local",
    "SPINDLE_MAX_BATCH_SIZE": "16",
    "SPINDLE_CAPTURE_STEPS": "1",
}
PYTHON_ENV = {
    "SPINDLE_PROVIDERS": "local",
    "SPINDLE_RUNNER_BIND_ADDR": "127.0.0.1",
    "SPINDLE_RUNNER_PORT": "8802",
    "SPINDLE_MAX_BATCH_SIZE": str(SPINDLE_BATCH),
}
WORKER = Server(
    "spindle-rust-worker",
    8802,
    ("-m", "spindle_runner.server"),
    {**PYTHON_ENV, "SPINDLE_RUNNER_MODE": "worker"},
)
STANDALONE = Server(
    "spindle-python",
    8802,
    WORKER.args,
    {**PYTHON_ENV, "SPINDLE_RUNNER_MODE": "standalone"},
)
HF = Server(
    "hf-generate", 8803, ("bench/hf_server.py",), {"SPINDLE_HF_BASELINE_PORT": "8803"}
)
SERVERS = {"spindle-rust": WORKER, STANDALONE.engine: STANDALONE, HF.engine: HF}
THRESHOLD = 0.95


@asynccontextmanager
async def gateway() -> AsyncIterator[None]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("SPINDLE_")
    }
    env.update(RUST_ENV)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    log_path = SCRATCH / "m4-spindle-rust.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = await asyncio.create_subprocess_exec(
            str(_common.REPO / RUST_BINARY),
            cwd=_common.REPO,
            env=env,
            stdout=log,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            deadline = monotonic() + 20
            async with httpx.AsyncClient(timeout=1, trust_env=False) as client:
                while True:
                    if process.returncode is not None or monotonic() >= deadline:
                        raise RuntimeError(f"gateway failed to start; see {log_path}")
                    try:
                        response = await client.get(GATEWAY + "/healthz")
                        if (
                            response.is_success
                            and response.json()["model"] == DEFAULT_MODEL_ID
                        ):
                            break
                    except httpx.TransportError:
                        pass
                    await asyncio.sleep(0.2)
            yield
        finally:
            if process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 20)
                except TimeoutError:
                    process.kill()
                    await process.wait()


@asynccontextmanager
async def serving_engine(engine: str, server: Server) -> AsyncIterator[str]:
    async with serving(server):
        if engine == "spindle-rust":
            async with gateway():
                yield GATEWAY
        else:
            yield server.base_url


def add_worker_metrics(run: dict, steps: list[dict]) -> None:
    if not steps or len(steps) >= 4096:
        raise RuntimeError(
            "worker step capture is missing samples or hit the ring buffer limit"
        )
    calls = [call for step in steps for call in step["calls"]]
    for name in ("total", "compute"):
        times = sorted(call[f"{name}_ns"] / 1e6 for call in calls)
        for label, p in (("p50", 0.5), ("p99", 0.99)):
            run["metrics"][f"worker_step_{name}_{label}"] = percentile(times, p)
    run["gateway_steps"] = steps


async def sweeps(items: list[dict]) -> dict:
    measurements = {}
    reference = None
    for engine, server in SERVERS.items():
        levels = {}
        async with (
            serving_engine(engine, server) as base,
            httpx.AsyncClient(timeout=300, trust_env=False) as client,
        ):
            url = base + "/v1/chat/completions"
            for level in LEVELS:
                await closed_loop(client, url, DEFAULT_MODEL_ID, items[:WARMUP], level)
                if engine == "spindle-rust":
                    (await client.post(CAPTURE)).raise_for_status()
                runs = []
                for index in range(1, RUNS + 1):
                    run = await measure(client, url, DEFAULT_MODEL_ID, items, level)
                    if engine == "spindle-rust":
                        steps = (await client.post(CAPTURE)).raise_for_status().json()
                        add_worker_metrics(run, steps)
                    counts = [row["output_tokens"] for row in run["requests"]]
                    for row in run["requests"]:
                        if len(row["inter_token_gaps_ms"]) + 1 != row["output_tokens"]:
                            raise RuntimeError(
                                f"{engine} {row['id']}: chunk count differs from usage"
                            )
                    if reference is None:
                        reference = counts
                    for i, (expected, actual) in enumerate(
                        zip(reference, counts, strict=True)
                    ):
                        if actual != expected:
                            raise CountMismatch(engine, level, i, expected, actual)
                    runs.append(run)
                    print(
                        f"{engine} c={level} run {index}: "
                        f"{run['output_tokens']} tokens in {run['wall_s']:.2f}s",
                        flush=True,
                    )
                levels[str(level)] = {"runs": runs}
        measurements[engine] = levels
    return measurements


def rust_metrics(metrics: dict, levels: dict, python: dict) -> None:
    for level, batch in levels.items():
        runs = batch["runs"]
        denominator = python[f"throughput_c{level}"]["value"]
        metrics[f"ratio_vs_python_c{level}"] = _common.spread(
            [run["metrics"]["throughput"] / denominator for run in runs], "ratio"
        )
        for key in ("kv_waste", "contiguous_waste"):
            metrics[f"{key}_mean_c{level}"] = _common.spread(
                [mean(step["stats"][key] for step in r["gateway_steps"]) for r in runs],
                "ratio",
            )
            metrics[f"{key}_max_c{level}"] = _common.spread(
                [max(step["stats"][key] for step in r["gateway_steps"]) for r in runs],
                "ratio",
            )


def overhead_summary() -> dict:
    source = {
        language: OUT / f"sched-overhead-mac-cpu-{language}.json"
        for language in ("python", "rust")
    }
    reports = {
        lang: json.loads((_common.REPO / path).read_text("utf-8"))
        for lang, path in source.items()
    }
    return {
        str(level): {
            lang: report["metrics"][f"step_p50_b{level}"]["value"]
            for lang, report in reports.items()
        }
        for level in LEVELS
    }


def stop_rule(metrics: dict, levels: dict, overhead: dict) -> dict:
    slow_batches = [
        int(level) for level, row in overhead.items() if row["rust"] >= row["python"]
    ]
    slow_http = [
        level
        for level in LEVELS
        if metrics[f"ratio_vs_python_c{level}"]["value"] < THRESHOLD
    ]
    result = {
        "outcome": "miss" if slow_batches or slow_http else "pass",
        "throughput_threshold": THRESHOLD,
        "slow_microbenchmark_batches": slow_batches,
        "slow_http_concurrencies": slow_http,
    }
    if result["outcome"] == "miss":
        for index, run in enumerate(levels["8"]["runs"], start=1):
            for offset, step in enumerate(run["gateway_steps"], start=1):
                if step["stats"]["batch_size"] == 8 and len(step["calls"]) == 1:
                    call = step["calls"][0]
                    result["c8_step"] = {
                        "run": index,
                        "step": offset,
                        "scheduler_ns": step["scheduler_ns"],
                        "worker_round_trip_ns": call["total_ns"],
                        "worker_compute_ns": call["compute_ns"],
                        "transport_and_protocol_ns": call["total_ns"]
                        - call["compute_ns"],
                        "scheduler_step_wall_ns": step["wall_ns"],
                    }
                    return result
        raise RuntimeError(
            "no batch-eight single-call step was captured in the c8 runs"
        )
    return result


def publish(measurements: dict, common: dict, overhead: dict) -> dict:
    hf = measurements[HF.engine]
    metrics = {engine: summarize(levels, hf) for engine, levels in measurements.items()}
    rust = metrics["spindle-rust"]
    rust_metrics(rust, measurements["spindle-rust"], metrics[STANDALONE.engine])
    result = stop_rule(rust, measurements["spindle-rust"], overhead)
    for engine, levels in measurements.items():
        server = SERVERS[engine]
        stem = f"latency-mac-cpu-{engine}"
        samples_path = OUT / f"{stem}-samples.json"
        report = {
            **common,
            "engine": engine,
            "settings": {
                "max_new_tokens": MAX_TOKENS,
                "max_batch_size": SPINDLE_BATCH if engine != HF.engine else 1,
                "decode": "greedy",
                "port": 8801 if engine == "spindle-rust" else server.port,
                "server_argv": ["python", *server.args],
                "server_env": {**OFFLINE, **server.env},
            },
            "notes": "Client-side localhost SSE from the unchanged M3 load generator.",
            "metrics": metrics[engine],
            "memory_snapshots": {
                level: [
                    {
                        "before": r["memory_before"],
                        "after": r["memory_after"],
                        "wall_s": r["wall_s"],
                    }
                    for r in batch["runs"]
                ]
                for level, batch in levels.items()
            },
            "raw_samples_path": samples_path.as_posix(),
        }
        if engine != HF.engine:
            cfg = load_config({})
            report["settings"].update(
                kv_block_size=cfg.kv_block_size, kv_num_blocks=cfg.kv_num_blocks
            )
        if engine == "spindle-rust":
            report["settings"].update(
                gateway_argv=[RUST_BINARY], gateway_env=RUST_ENV, build=BUILD
            )
            report["stop_rule"] = result
        write_json(samples_path, {"levels": levels})
        write_json(OUT / f"{stem}.json", report)
    return result


def main() -> None:
    started_at = _common.now_utc()
    git_sha, git_dirty = _common.git_state()
    _common.require_clean(git_dirty, allow_dirty=False)
    overhead = overhead_summary()
    hardware = _common.mac_hardware()
    docker = _common.run("docker", "info", "--format", "{{.ServerVersion}}")
    _common.run(*BUILD)
    software = {
        **_common.software(),
        "httpx": version("httpx"),
        "uvicorn": version("uvicorn"),
        "docker_server": docker,
    }
    common = {
        "schema_version": 1,
        "benchmark": "http_latency_m4",
        "git_sha": git_sha,
        "git_dirty": False,
        "command": _common.command_line(),
        "started_at": started_at,
        "hardware": hardware,
        "software": software,
        "model": _common.model_stamp(
            DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION, "float32"
        ),
        "trace": TRACE.as_posix(),
        "concurrency": list(LEVELS),
        "warmup_requests": WARMUP,
        "runs": RUNS,
    }
    try:
        measurements = asyncio.run(sweeps(read_trace(_common.REPO / TRACE)))
    except CountMismatch as mismatch:
        print(str(mismatch), flush=True)
        diagnose_counts(mismatch)
        raise SystemExit("per-prompt token counts differ; benchmark stopped") from None
    if _common.git_state() != (git_sha, False):
        raise SystemExit(
            "git tree changed during the sweep; results were not published"
        )
    result = publish(measurements, common, overhead)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
