"""Time Python's scheduler and block allocator against the deterministic FakeStepRunner."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter_ns

import _common
from latency_m3 import write_json
from loadgen import percentile
from spindle_runner.batched_engine import FakeStepRunner
from spindle_runner.kv_blocks import BlockAllocator
from spindle_runner.scheduler import Request, Scheduler

LEVELS = (1, 4, 8, 16)
RUNS = 5
GROUPS = 12
PROMPT = 16
NEW_TOKENS = 64
OUT = Path("results/m4/sched-overhead-mac-cpu-python.json")


def group(scheduler: Scheduler, first_id: int, batch: int, samples: list[int]) -> int:
    for rid in range(first_id, first_id + batch):
        scheduler.submit(Request(rid, [1] * PROMPT, NEW_TOKENS))
    while scheduler.has_work():
        started = perf_counter_ns()
        scheduler.step()
        samples.append(perf_counter_ns() - started)
    return first_id + batch


def main() -> None:
    started_at = _common.now_utc()
    git_sha, git_dirty = _common.git_state()
    _common.require_clean(git_dirty, allow_dirty=False)
    hardware = _common.mac_hardware()
    raw, metrics = {}, {}
    for batch in LEVELS:
        scheduler = Scheduler(
            BlockAllocator(1024, 16), FakeStepRunner(), frozenset(), batch, 64
        )
        first_id = group(scheduler, 0, batch, [])
        measured, medians, p99s = [], [], []
        for _ in range(RUNS):
            swap = _common.run("sysctl", "-n", "vm.swapusage")
            steps: list[int] = []
            for _ in range(GROUPS):
                first_id = group(scheduler, first_id, batch, steps)
            ordered = sorted(steps)
            medians.append(percentile(ordered, 0.5))
            p99s.append(percentile(ordered, 0.99))
            assert scheduler.allocator.stats().blocks_in_use == 0
            measured.append({"swap_before": swap, "step_ns": steps})
        print(
            f"Python batch {batch}: {RUNS} runs, {len(steps)} steps per run", flush=True
        )
        metrics[f"step_p50_b{batch}"] = _common.spread(medians, "ns/step")
        metrics[f"step_p99_b{batch}"] = _common.spread(p99s, "ns/step")
        raw[str(batch)] = measured
    if _common.git_state() != (git_sha, False):
        raise SystemExit(
            "git tree changed during the sweep; results were not published"
        )
    write_json(
        OUT,
        {
            "schema_version": 1,
            "benchmark": "scheduler_overhead",
            "engine": "spindle-python",
            "command": _common.command_line(),
            "started_at": started_at,
            "git_sha": git_sha,
            "git_dirty": False,
            "hardware": hardware,
            "software": _common.software(),
            "model": {
                "name": "spindle-fake",
                "revision": None,
                "dtype": "integer token ids",
                "license": "MIT",
            },
            "trace": "deterministic synthetic groups",
            "concurrency": LEVELS,
            "warmup_requests": LEVELS,
            "runs": RUNS,
            "settings": {
                "prompt_tokens": PROMPT,
                "max_new_tokens": NEW_TOKENS,
                "groups_per_run": GROUPS,
            },
            "metrics": metrics,
            "raw_samples_path": OUT.as_posix(),
            "raw": raw,
        },
    )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
