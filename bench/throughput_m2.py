"""M2 throughput: Spindle's continuous batching vs one-at-a-time Hugging Face generate.

Run each engine in its own process, Hugging Face first (Spindle's ratios read its file):

    uv run --project python/spindle_runner python bench/throughput_m2.py --engine hf
    uv run --project python/spindle_runner python bench/throughput_m2.py --engine spindle

Fixed settings: trace bench/prompts/throughput_v1.jsonl (32 chat prompts), greedy,
max_new_tokens 64, float32, CPU, in-process (no HTTP). Before every measured run, 4 warmup
requests (the first 4 trace prompts) are served and excluded. 3 measured runs per setting.

- hf: the trace served one request at a time with transformers ``generate`` (the serial
  "one-at-a-time" baseline).
- spindle: closed loop at concurrency 1, 4, 8 and 16 (exactly N requests in flight until
  the trace is done) with max batch size 16 at every level.

Throughput = total output tokens / wall clock (ADR 0002). Output token counts per prompt
must be identical for both engines and every run. Spindle's ``ratio_vs_hf`` at every level
divides by the HF *serial* median.

``--profile-decode-step`` (stop rule only): profile one batched decode step at
concurrency 8 with torch.profiler and print the top 15 ops by self CPU time.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, wait
from pathlib import Path

import _common
import torch
from spindle_runner.batched_engine import BatchedEngine, build_paged_engine
from spindle_runner.config import load_config
from spindle_runner.model import load_eos_token_ids, load_model
from spindle_runner.providers import GenerationResult
from spindle_runner.runtime import download_checkpoint
from spindle_runner.tokenizer import HFTokenizer

TRACE = Path("bench/prompts/throughput_v1.jsonl")
OUT_DIR = Path("results/m2")
HF_OUT = OUT_DIR / "throughput-mac-cpu-hf-generate.json"
SPINDLE_OUT = OUT_DIR / "throughput-mac-cpu-spindle.json"
MAX_NEW_TOKENS = 64
WARMUP_REQUESTS = 4
RUNS = 3
LEVELS = [1, 4, 8, 16]
MAX_BATCH = 16


def load_trace(tokenizer: HFTokenizer) -> tuple[list[str], list[list[int]]]:
    lines = (_common.REPO / TRACE).read_text("utf-8").splitlines()
    items = [json.loads(line) for line in lines if line]
    return [i["id"] for i in items], [tokenizer.encode_chat(i["messages"]) for i in items]


# -- Hugging Face serial baseline ----------------------------------------------------------


def run_hf(path: Path, eos: list[int], prompts: list[list[int]]) -> dict:
    from transformers import AutoModelForCausalLM, GenerationConfig

    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    model.generation_config = GenerationConfig(
        do_sample=False, max_new_tokens=MAX_NEW_TOKENS, eos_token_id=eos, pad_token_id=eos[0]
    )

    @torch.inference_mode()
    def generate(ids: list[int]) -> int:
        t = torch.tensor([ids])
        return model.generate(t, attention_mask=torch.ones_like(t)).shape[1] - len(ids)

    runs = []
    for run in range(RUNS):
        for ids in prompts[:WARMUP_REQUESTS]:
            generate(ids)
        start = time.perf_counter()
        counts = [generate(ids) for ids in prompts]
        wall = time.perf_counter() - start
        runs.append({"wall_s": wall, "output_tokens": sum(counts), "per_prompt_tokens": counts})
        print(f"hf run {run + 1}: {sum(counts)} tokens in {wall:.2f}s", flush=True)
    return {"runs": runs}


# -- Spindle closed loop -------------------------------------------------------------------


def closed_loop(
    engine: BatchedEngine, prompts: list[list[int]], concurrency: int
) -> tuple[float, list[GenerationResult]]:
    pending = deque(range(len(prompts)))
    inflight: dict[Future[GenerationResult], int] = {}
    results: list[GenerationResult | None] = [None] * len(prompts)
    start = time.perf_counter()
    while pending or inflight:
        while pending and len(inflight) < concurrency:
            i = pending.popleft()
            inflight[engine.submit(prompts[i], MAX_NEW_TOKENS)] = i
        done, _ = wait(inflight, return_when=FIRST_COMPLETED)
        for fut in done:
            results[inflight.pop(fut)] = fut.result()
    wall = time.perf_counter() - start
    assert all(r is not None for r in results)
    return wall, [r for r in results if r is not None]


def make_engine(model, eos: list[int], cfg) -> BatchedEngine:
    return build_paged_engine(
        model,
        frozenset(eos),
        max_batch_size=MAX_BATCH,
        max_queue=cfg.max_queue,
        kv_block_size=cfg.kv_block_size,
        kv_num_blocks=cfg.kv_num_blocks,
        record_stats=True,
    )


def run_spindle(path: Path, eos: list[int], prompts: list[list[int]], cfg) -> dict:
    model = load_model(path, dtype=torch.float32, device="cpu")
    engine = make_engine(model, eos, cfg)
    levels = {}
    for level in LEVELS:
        runs = []
        for run in range(RUNS):
            closed_loop(engine, prompts[:WARMUP_REQUESTS], min(level, WARMUP_REQUESTS))
            engine.step_stats.clear()
            wall, results = closed_loop(engine, prompts, level)
            stats = list(engine.step_stats)
            counts = [len(r.token_ids) for r in results]
            runs.append(
                {
                    "wall_s": wall,
                    "output_tokens": sum(counts),
                    "per_prompt_tokens": counts,
                    "steps": len(stats),
                    "mean_batch_size": statistics.mean(s.batch_size for s in stats),
                    "kv_waste_mean": statistics.mean(s.kv_waste for s in stats),
                    "kv_waste_max": max(s.kv_waste for s in stats),
                    "contiguous_waste_mean": statistics.mean(s.contiguous_waste for s in stats),
                    "contiguous_waste_max": max(s.contiguous_waste for s in stats),
                }
            )
            print(
                f"spindle c={level} run {run + 1}: {sum(counts)} tokens in {wall:.2f}s",
                flush=True,
            )
        levels[str(level)] = {"runs": runs}
    engine.stop()
    assert engine.scheduler.allocator.stats().blocks_in_use == 0
    return {"levels": levels}


def profile_decode_step(path: Path, eos: list[int], prompts: list[list[int]], cfg) -> None:
    from torch.profiler import ProfilerActivity, profile

    model = load_model(path, dtype=torch.float32, device="cpu")
    engine = make_engine(model, eos, cfg)
    scheduler = engine.scheduler
    from spindle_runner.scheduler import Request

    for i, ids in enumerate(prompts[:8]):
        scheduler.submit(Request(i, ids, MAX_NEW_TOKENS))
    scheduler.step()  # admits and prefills all 8, then one decode
    scheduler.step()  # warm decode
    assert len(scheduler.running) == 8, "need 8 running requests to profile"
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        scheduler.step()
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15))


# -- result files --------------------------------------------------------------------------


def base_result(engine: str, cfg, hardware, git_sha, git_dirty, started_at, command) -> dict:
    return {
        "schema_version": 1,
        "benchmark": "throughput_m2",
        "engine": engine,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "command": command,
        "started_at": started_at,
        "hardware": hardware,
        "software": _common.software(),
        "model": _common.model_stamp(cfg.model_id, cfg.model_revision, "float32"),
        "trace": TRACE.as_posix(),
        "warmup_requests": WARMUP_REQUESTS,
        "runs": RUNS,
    }


def throughputs(runs: list[dict]) -> list[float]:
    return [r["output_tokens"] / r["wall_s"] for r in runs]


def check_counts(runs: list[dict], reference: list[int], label: str) -> None:
    for i, r in enumerate(runs):
        if r["per_prompt_tokens"] != reference:
            diff = [
                k
                for k, (a, b) in enumerate(zip(r["per_prompt_tokens"], reference, strict=True))
                if a != b
            ]
            raise SystemExit(f"{label} run {i + 1}: per-prompt token counts differ at {diff}")


def write(path: Path, samples_path: Path, result: dict, samples: dict) -> None:
    (_common.REPO / path.parent).mkdir(parents=True, exist_ok=True)
    (_common.REPO / samples_path).write_text(json.dumps(samples, indent=2) + "\n", "utf-8")
    (_common.REPO / path).write_text(json.dumps(result, indent=2) + "\n", "utf-8")
    print(f"wrote {path} and {samples_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine", choices=["hf", "spindle"])
    parser.add_argument("--profile-decode-step", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true", help="development runs only")
    args = parser.parse_args()

    cfg = load_config({})
    path = download_checkpoint(cfg.model_id, cfg.model_revision)
    eos = sorted(load_eos_token_ids(path))
    ids, prompts = load_trace(HFTokenizer(path))
    torch.manual_seed(0)

    if args.profile_decode_step:
        profile_decode_step(path, eos, prompts, cfg)
        return 0
    if args.engine is None:
        parser.error("--engine is required")

    started_at = _common.now_utc()
    command = _common.command_line()
    git_sha, git_dirty = _common.git_state()
    _common.require_clean(git_dirty, args.allow_dirty)
    hardware = _common.mac_hardware()
    result = base_result(
        "hf_generate" if args.engine == "hf" else "spindle",
        cfg,
        hardware,
        git_sha,
        git_dirty,
        started_at,
        command,
    )

    if args.engine == "hf":
        raw = run_hf(path, eos, prompts)
        check_counts(raw["runs"], raw["runs"][0]["per_prompt_tokens"], "hf")
        samples_path = OUT_DIR / "throughput-mac-cpu-hf-generate-samples.json"
        result |= {
            "concurrency": 1,
            "settings": {"max_new_tokens": MAX_NEW_TOKENS, "mode": "serial, one at a time"},
            "metrics": {
                "throughput": _common.spread(throughputs(raw["runs"]), "tokens/s"),
                "output_tokens_per_run": _common.single_value(
                    raw["runs"][0]["output_tokens"], "tokens"
                ),
            },
            "raw_samples_path": samples_path.as_posix(),
        }
        write(HF_OUT, samples_path, result, {"prompt_ids": ids, **raw})
        return 0

    hf = json.loads((_common.REPO / HF_OUT).read_text("utf-8"))
    hf_samples = json.loads((_common.REPO / hf["raw_samples_path"]).read_text("utf-8"))
    hf_counts = hf_samples["runs"][0]["per_prompt_tokens"]
    hf_median = hf["metrics"]["throughput"]["value"]
    del hf_samples
    gc.collect()

    raw = run_spindle(path, eos, prompts, cfg)
    metrics = {}
    for level, data in raw["levels"].items():
        runs = data["runs"]
        check_counts(runs, hf_counts, f"spindle c={level}")
        tps = throughputs(runs)
        m = _common.spread(tps, "tokens/s")
        metrics[f"throughput_c{level}"] = m
        metrics[f"ratio_vs_hf_c{level}"] = {
            "value": m["value"] / hf_median,
            "unit": "ratio",
            "spread": {
                "min": min(tps) / hf_median,
                "median": m["value"] / hf_median,
                "max": max(tps) / hf_median,
            },
        }
        for key in (
            "kv_waste_mean",
            "kv_waste_max",
            "contiguous_waste_mean",
            "contiguous_waste_max",
            "mean_batch_size",
        ):
            unit = "batch" if key == "mean_batch_size" else "ratio"
            metrics[f"{key}_c{level}"] = _common.spread([r[key] for r in runs], unit)

    samples_path = OUT_DIR / "throughput-mac-cpu-spindle-samples.json"
    result |= {
        "concurrency": LEVELS,
        "settings": {
            "max_new_tokens": MAX_NEW_TOKENS,
            "max_batch_size": MAX_BATCH,
            "kv_block_size": cfg.kv_block_size,
            "kv_num_blocks": cfg.kv_num_blocks,
            "mode": "closed loop: exactly N requests in flight until the trace is done",
        },
        "baseline": {
            "file": HF_OUT.as_posix(),
            "git_sha": hf["git_sha"],
            "throughput_median": hf_median,
        },
        "notes": (
            "ratio_vs_hf_cN = Spindle median throughput at concurrency N divided by the Hugging "
            "Face generate median, which is the SERIAL (one-at-a-time) baseline at every level; "
            "its min and max use Spindle's min and max over the same HF median. kv_waste is "
            "sampled after every scheduler step (after writes, before frees); "
            "contiguous_waste is what M1's per-request contiguous cache would waste for the "
            "same running requests at the same step. Per-run mean and max are reported with "
            "their spread over runs."
        ),
        "metrics": metrics,
        "raw_samples_path": samples_path.as_posix(),
    }
    write(SPINDLE_OUT, samples_path, result, {"prompt_ids": ids, **raw})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
