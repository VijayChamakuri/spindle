"""Run the fixed M3 Mac CPU HTTP sweep with one model server resident at a time."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import _common
import httpx
from loadgen import MAX_TOKENS, TRACE, closed_loop, measure, read_trace
from spindle_runner.config import DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION, load_config

LEVELS = (1, 4, 8, 16)
WARMUP = 4
RUNS = 3
SPINDLE_BATCH = 16
OUT = Path("results/m3")
SCRATCH = _common.REPO / "results/tmp"


@dataclass(frozen=True)
class Server:
    engine: str
    port: int
    args: tuple[str, ...]
    env: dict[str, str]
    executable: str = sys.executable

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


SERVERS = (
    Server(
        "hf_generate",
        8803,
        ("bench/hf_server.py",),
        {"SPINDLE_HF_BASELINE_PORT": "8803"},
    ),
    Server(
        "spindle",
        8802,
        ("-m", "spindle_runner.server"),
        {
            "SPINDLE_PROVIDERS": "local",
            "SPINDLE_RUNNER_BIND_ADDR": "127.0.0.1",
            "SPINDLE_RUNNER_PORT": "8802",
            "SPINDLE_MAX_BATCH_SIZE": str(SPINDLE_BATCH),
        },
    ),
)
OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


@asynccontextmanager
async def serving(
    server: Server, model_id: str = DEFAULT_MODEL_ID, startup_seconds: int = 90
) -> AsyncIterator[None]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("SPINDLE_")
    }
    env.update(OFFLINE, **server.env)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    log_path = SCRATCH / f"m3-{server.engine}.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = await asyncio.create_subprocess_exec(
            server.executable,
            *server.args,
            cwd=_common.REPO,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = monotonic() + startup_seconds
            async with httpx.AsyncClient(timeout=1, trust_env=False) as client:
                while True:
                    if process.returncode is not None or monotonic() >= deadline:
                        raise RuntimeError(
                            f"{server.engine} failed to start; see {log_path}"
                        )
                    try:
                        response = await client.get(server.base_url + "/healthz")
                        if response.is_success and response.json()["model"] == model_id:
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


class CountMismatch(RuntimeError):
    def __init__(
        self, engine: str, level: int, index: int, expected: int, actual: int
    ) -> None:
        super().__init__(
            f"{engine} c={level} request {index}: expected {expected} tokens, got {actual}"
        )
        self.index = index
        self.level = level


async def sweeps(items: list[dict]) -> dict[str, dict]:
    output = {}
    reference = None
    for server in SERVERS:
        levels = {}
        url = server.base_url + "/v1/chat/completions"
        async with (
            serving(server),
            httpx.AsyncClient(timeout=300, trust_env=False) as client,
        ):
            for level in LEVELS:
                await closed_loop(client, url, DEFAULT_MODEL_ID, items[:WARMUP], level)
                runs = []
                for run in range(1, RUNS + 1):
                    row = await measure(client, url, DEFAULT_MODEL_ID, items, level)
                    counts = [r["output_tokens"] for r in row["requests"]]
                    for request in row["requests"]:
                        if (
                            len(request["inter_token_gaps_ms"]) + 1
                            != request["output_tokens"]
                        ):
                            raise RuntimeError(
                                f"{server.engine} {request['id']}: chunk count differs from usage"
                            )
                    if reference is None:
                        reference = counts
                    for index, (expected, actual) in enumerate(
                        zip(reference, counts, strict=True)
                    ):
                        if actual != expected:
                            raise CountMismatch(
                                server.engine, level, index, expected, actual
                            )
                    runs.append(row)
                    print(
                        f"{server.engine} c={level} run {run}: "
                        f"{row['output_tokens']} tokens in {row['wall_s']:.2f}s",
                        flush=True,
                    )
                levels[str(level)] = {"runs": runs}
        output[server.engine] = levels
    return output


def diagnose_counts(mismatch: CountMismatch) -> None:
    """Replay outside the timing run and inspect the first differing token, if reproduced."""
    import gc

    import torch
    from golden import first_mismatch, hf_generate, hf_reference, top2_gap
    from hf_server import cached_checkpoint
    from spindle_runner.model import load_eos_token_ids, load_model
    from spindle_runner.tokenizer import HFTokenizer
    from throughput_m2 import closed_loop as replay_in_process
    from throughput_m2 import load_trace, make_engine

    cfg = load_config({})
    path = cached_checkpoint()
    ids, prompts = load_trace(HFTokenizer(path))
    prompt = prompts[mismatch.index]
    eos = sorted(load_eos_token_ids(path))

    reference = hf_reference(path, eos)
    expected = hf_generate(reference, prompt)
    del reference
    gc.collect()

    model = load_model(path, dtype=torch.float32, device="cpu")
    engine = make_engine(model, eos, cfg)
    try:
        _, results = replay_in_process(engine, prompts, mismatch.level)
    finally:
        engine.stop()
    actual = results[mismatch.index].token_ids
    k = first_mismatch(expected, actual)
    if k is None:
        print(
            f"{ids[mismatch.index]}: token divergence did not reproduce in-process",
            flush=True,
        )
        return

    sequence = torch.tensor(prompt + expected[:k])
    with torch.inference_mode():
        spindle = top2_gap(model(sequence, torch.arange(len(sequence)))[-1])
    del model, engine
    gc.collect()

    reference = hf_reference(path, eos)
    with torch.inference_mode():
        hf = top2_gap(reference(sequence[None]).logits[0, -1])
    print(
        json.dumps(
            {
                "prompt_id": ids[mismatch.index],
                "first_differing_token": k,
                "spindle": spindle,
                "hf_generate": hf,
                "near_tie": min(spindle["gap"], hf["gap"]) < 1e-4,
            }
        ),
        flush=True,
    )


def summarize(levels: dict, reference: dict) -> dict:
    metrics = {}
    for level, data in levels.items():
        runs = data["runs"]
        for name in runs[0]["metrics"]:
            values = [run["metrics"][name] for run in runs]
            if any(value is None for value in values):
                raise RuntimeError(f"{name} missing at concurrency {level}")
            unit = "tokens/s" if name == "throughput" else "ms"
            metrics[f"{name}_c{level}"] = _common.spread(values, unit)
        hf = _common.spread(
            [run["metrics"]["throughput"] for run in reference[level]["runs"]],
            "tokens/s",
        )["value"]
        ratio = [run["metrics"]["throughput"] / hf for run in runs]
        metrics[f"ratio_vs_hf_c{level}"] = _common.spread(ratio, "ratio")
        metrics[f"wall_time_c{level}"] = _common.spread(
            [run["wall_s"] for run in runs], "s"
        )
    return metrics


def write_json(path: Path, data: dict) -> None:
    target = _common.REPO / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    if len(sys.argv) != 1:
        raise SystemExit("M3 takes no options; settings are fixed before measuring")
    started_at = _common.now_utc()
    git_sha, git_dirty = _common.git_state()
    _common.require_clean(git_dirty, allow_dirty=False)
    hardware = _common.mac_hardware()
    software = {**_common.software(), "httpx": version("httpx")}
    items = read_trace(_common.REPO / TRACE)
    try:
        measurements = asyncio.run(sweeps(items))
    except CountMismatch as mismatch:
        print(str(mismatch), flush=True)
        diagnose_counts(mismatch)
        raise SystemExit("per-prompt token counts differ; benchmark stopped") from None
    if _common.git_state() != (git_sha, False):
        raise SystemExit(
            "git tree changed during the sweep; results were not published"
        )

    metrics = {
        server.engine: summarize(
            measurements[server.engine], measurements["hf_generate"]
        )
        for server in SERVERS
    }
    for server in SERVERS:
        levels = measurements[server.engine]
        stem = f"latency-mac-cpu-{server.engine.replace('_', '-')}"
        samples_path = OUT / f"{stem}-samples.json"
        cfg = load_config({})
        report = {
            "schema_version": 1,
            "benchmark": "http_latency_m3",
            "engine": server.engine,
            "git_sha": git_sha,
            "git_dirty": git_dirty,
            "command": _common.command_line(),
            "started_at": started_at,
            "hardware": hardware,
            "software": software,
            "model": _common.model_stamp(
                DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION, cfg.dtype
            ),
            "trace": TRACE.as_posix(),
            "concurrency": list(LEVELS),
            "warmup_requests": WARMUP,
            "runs": RUNS,
            "settings": {
                "max_new_tokens": MAX_TOKENS,
                "max_batch_size": SPINDLE_BATCH if server.engine == "spindle" else 1,
                "kv_block_size": cfg.kv_block_size
                if server.engine == "spindle"
                else None,
                "kv_num_blocks": cfg.kv_num_blocks
                if server.engine == "spindle"
                else None,
                "decode": "greedy",
                "port": server.port,
                "server_argv": ["python", *server.args],
                "server_env": {**OFFLINE, **server.env},
            },
            "notes": "Client-side localhost SSE. HF generate is serial; TTFT includes its queue.",
            "metrics": metrics[server.engine],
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
        write_json(samples_path, {"levels": levels})
        write_json(OUT / f"{stem}.json", report)
    if all(
        metrics["spindle"][f"ratio_vs_hf_c{level}"]["value"] <= 1
        for level in LEVELS[1:]
    ):
        from hf_server import cached_checkpoint
        from spindle_runner.model import load_eos_token_ids
        from spindle_runner.tokenizer import HFTokenizer
        from throughput_m2 import load_trace, profile_decode_step

        checkpoint = cached_checkpoint()
        _, prompts = load_trace(HFTokenizer(checkpoint))
        profile_decode_step(
            checkpoint, sorted(load_eos_token_ids(checkpoint)), prompts, load_config({})
        )


if __name__ == "__main__":
    main()
