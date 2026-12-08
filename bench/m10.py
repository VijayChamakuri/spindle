from __future__ import annotations

import asyncio
import json
import statistics
import subprocess

import _common
from golden import PROMPTS, gateway_outputs, load_prompts
from latency_m3 import OFFLINE, write_json
from loadgen import MAX_TOKENS, TRACE, measure, read_trace
from m8 import BUILD, CONCURRENCY, ENV, MODEL, ROOT, RUNS, serve_local, stamp

OUT = "results/m10/sampling-mac.json"
SAMPLED = {"temperature": 0.7, "top_p": 0.9, "seed": 1}
TARGET = 0.90


async def main() -> None:
    sha, dirty = _common.git_state()
    _common.require_clean(dirty, allow_dirty=False)
    await asyncio.to_thread(subprocess.run, BUILD, cwd=ROOT, check=True)
    golden = load_prompts()
    frozen = json.loads(
        (ROOT / "results/m2/golden-batched-mac-cpu-samples.json").read_text()
    )
    trace = read_trace(ROOT / TRACE)
    runs: dict[str, list[dict]] = {"greedy": [], "sampled": []}
    async with serve_local("m10") as (client, _worker, _gateway):
        rows = await gateway_outputs(client, golden, MODEL)
        matched = sum(
            r.token_ids == f["hf_generate_ids"]
            for r, f in zip(rows, frozen, strict=True)
        )
        tokens = sum(
            max(len(r.token_ids), len(f["hf_generate_ids"]))
            for r, f in zip(rows, frozen, strict=True)
        )
        for idx in range(RUNS + 1):
            for mode, extra in (("greedy", None), ("sampled", SAMPLED)):
                row = await measure(
                    client,
                    "/v1/chat/completions",
                    MODEL,
                    trace,
                    CONCURRENCY,
                    extra=extra,
                )
                runs[mode].append(row)
    tps = {
        mode: [r["metrics"]["throughput"] for r in done[1:]]
        for mode, done in runs.items()
    }
    ratio = statistics.median(tps["sampled"]) / statistics.median(tps["greedy"])
    metrics = {
        f"{mode}_throughput_c{CONCURRENCY}": _common.spread(values, "tokens/s")
        for mode, values in tps.items()
    }
    metrics["sampled_vs_greedy_c8"] = _common.single_value(ratio, "ratio")
    metrics["golden_prompts_matched"] = _common.single_value(matched, "prompts")
    metrics["golden_tokens_compared"] = _common.single_value(tokens, "tokens")
    if _common.git_state() != (sha, dirty):
        raise SystemExit("git tree changed during the run")
    write_json(
        OUT,
        {
            **stamp("m10_sampling", sha, dirty),
            "trace": TRACE.as_posix(),
            "golden_trace": PROMPTS.as_posix(),
            "concurrency": [CONCURRENCY],
            "warmup_rounds": 1,
            "runs": RUNS,
            "stop_rule": f"median sampled c{CONCURRENCY} tokens/s >= {TARGET} x median greedy",
            "settings": {
                "max_new_tokens": MAX_TOKENS,
                "sampled": SAMPLED,
                "server_env": {**OFFLINE, **ENV},
            },
            "checks": {
                "golden_pass": matched == len(golden),
                "ratio_pass": ratio >= TARGET,
            },
            "metrics": metrics,
            "raw_samples": runs,
        },
    )


if __name__ == "__main__":
    asyncio.run(main())
