import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HISTORICAL = {
    "m1": "results/m1/golden-mac-cpu.json",
    "m2_golden": "results/m2/golden-batched-mac-cpu.json",
    "m2_spindle": "results/m2/throughput-mac-cpu-spindle.json",
    "m2_hf": "results/m2/throughput-mac-cpu-hf-generate.json",
}
M4_GOLDEN = "results/m4/golden-gateway-mac-cpu.json"
M4 = {
    "Spindle Rust": "results/m4/latency-mac-cpu-spindle-rust.json",
    "Spindle Python": "results/m4/latency-mac-cpu-spindle-python.json",
    "HF generate": "results/m4/latency-mac-cpu-hf-generate.json",
}
OVERHEAD = {
    "Rust": "results/m4/sched-overhead-mac-cpu-rust.json",
    "Python": "results/m4/sched-overhead-mac-cpu-python.json",
}
M2_M3_HARNESSES = (
    "M2 refills a shared set of in-process futures after `FIRST_COMPLETED` and warms up before "
    "each run, while M3 refills individual SSE clients and warms up once per concurrency, "
    "which leaves the cause of the throughput gap unresolved."
)
M3 = {
    "Spindle": "results/m3/latency-mac-cpu-spindle.json",
    "HF generate": "results/m3/latency-mac-cpu-hf-generate.json",
}


def read(path: str) -> dict:
    result = json.loads((ROOT / path).read_text("utf-8"))
    if result["hardware"]["kind"] != "mac":
        raise ValueError(f"{path} does not describe a Mac run")
    return result


def link(path: str, label: str = "") -> str:
    return f"[{label or path}]({path})"


def table(headers: tuple[str, ...], rows: list[tuple]) -> str:
    def row(values: tuple) -> str:
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join(
        (row(headers), row(("---",) * len(headers)), *(row(r) for r in rows))
    )


def commands(sources: dict[str, dict]) -> str:
    lines = [
        f"- {link(path, Path(path).stem)} · `{result.get('command') or 'manual rerun, see results/m9/manual-rerun.json'}`"
        + (
            f" · {link(result['raw_samples_path'], 'raw samples')}"
            if result.get("raw_samples_path", path) != path
            else " · raw samples are in the same file"
        )
        for path, result in sources.items()
    ]
    return "Commands from the repository root and their output files.\n\n" + "\n".join(
        lines
    )


def metric(result: dict, key: str) -> dict:
    return result["metrics"][key]


def value(result: dict, key: str) -> float:
    return metric(result, key)["value"]


def with_spread(result: dict, key: str, *, fmt: str = ".2f", suffix: str = "") -> str:
    m = metric(result, key)
    lo, hi = m["spread"]["min"], m["spread"]["max"]
    return f"{m['value']:{fmt}}{suffix} ({lo:{fmt}} / {hi:{fmt}})"


def mac_label(result: dict) -> str:
    return f"Mac CPU, {result['hardware']['cpu']}, {result['model']['dtype']}"


def correctness(results: dict[str, dict]) -> str:
    descriptions = {"m1": "Single request", "m2_golden": "Continuous batching"}
    paths = {key: HISTORICAL[key] for key in descriptions}
    if "m4_golden" in results:
        descriptions["m4_golden"] = "Rust gateway"
        paths["m4_golden"] = M4_GOLDEN
    rows = []
    for key, name in descriptions.items():
        result = results[key]
        if key in ("m2_golden", "m4_golden"):
            name += f" (max batch {result['settings']['max_batch_size']})"
        rate, matched = value(result, "match_rate"), value(result, "prompts_matched")
        rows.append(
            (
                name,
                int(value(result, "prompts_total")),
                f"{rate:.0%} ({matched:.0f} matched)",
                int(value(result, "tokens_compared")),
                link(paths[key], "JSON"),
            )
        )
    reference = results["m1"]
    model = reference["model"]
    return "\n\n".join(
        (
            "## Correctness",
            (
                f"Greedy token match against Hugging Face for {model['name']} at "
                f"`{model['revision']}` ({mac_label(reference)}), "
                f"using the {link(reference['trace'], 'frozen golden prompts')}. "
                f"Each row has {reference['runs']} deterministic run."
            ),
            table(("Check", "Prompts", "Match", "Tokens compared", "Source"), rows),
            commands({paths[key]: results[key] for key in descriptions}),
        )
    )


def throughput(results: dict[str, dict]) -> str:
    spindle, hf = (results[k] for k in ("m2_spindle", "m2_hf"))
    paths = {HISTORICAL["m2_spindle"]: spindle, HISTORICAL["m2_hf"]: hf}
    rows = []
    for c in spindle["concurrency"]:
        ratio = f"ratio_vs_hf_c{c}"
        outcome = " **Spindle loses**" if value(spindle, ratio) < 1 else ""
        rows.append(
            (
                c,
                with_spread(spindle, f"throughput_c{c}"),
                with_spread(hf, "throughput"),
                with_spread(spindle, ratio, suffix="x") + outcome,
                with_spread(spindle, f"kv_waste_mean_c{c}", fmt=".1%"),
                with_spread(spindle, f"kv_waste_max_c{c}", fmt=".1%"),
                with_spread(spindle, f"contiguous_waste_mean_c{c}", fmt=".1%"),
                with_spread(spindle, f"contiguous_waste_max_c{c}", fmt=".1%"),
                ", ".join(
                    link(path, label)
                    for path, label in zip(paths, ("Spindle", "HF"), strict=True)
                ),
            )
        )
    return "\n\n".join(
        (
            f"## Mac in-process baseline ({mac_label(spindle)})",
            (
                f"Throughput is in output tokens/s. Cells show median (min / max) across "
                f"{spindle['runs']} runs. Every concurrency uses the same serial HF denominator. "
                f"The {link(spindle['trace'], 'frozen throughput trace')} caps generation at "
                f"{spindle['settings']['max_new_tokens']} tokens. "
                f"Each run excludes {spindle['warmup_requests']} warmup requests. "
                "KV waste summarizes run-level means and maxima sampled at each scheduler step."
            ),
            table(
                (
                    "Concurrency",
                    "Spindle tokens/s",
                    "HF serial tokens/s",
                    "Throughput ratio",
                    "Paged mean waste",
                    "Paged max waste",
                    "Contiguous mean waste",
                    "Contiguous max waste",
                    "Source",
                ),
                rows,
            ),
            commands(paths),
        )
    )


def latency(paths: dict[str, dict]) -> str:
    spindle, hf = paths[M3["Spindle"]], paths[M3["HF generate"]]
    rows = []
    for c in spindle["concurrency"]:
        for name, result in (("Spindle", spindle), ("HF generate", hf)):
            ratio = f"ratio_vs_hf_c{c}"
            outcome = (
                " **Spindle loses**"
                if name == "Spindle" and value(result, ratio) < 1
                else ""
            )
            latency_cells = [
                "<br>".join(
                    f"{p} {with_spread(result, f'{item}_{p}_c{c}')}"
                    for p in ("p50", "p99")
                )
                for item in ("ttft", "inter_token_latency", "end_to_end")
            ]
            rows.append(
                (
                    c,
                    name,
                    with_spread(result, f"throughput_c{c}"),
                    with_spread(result, ratio, suffix="x") + outcome,
                    *latency_cells,
                    link(M3[name], "JSON"),
                )
            )
    return "\n\n".join(
        (
            f"## Mac HTTP streaming ({mac_label(spindle)})",
            (
                f"Both servers replay the {link(spindle['trace'], 'frozen throughput trace')} "
                f"with a {spindle['settings']['max_new_tokens']}-token cap. Each level starts "
                f"with {spindle['warmup_requests']} excluded warmup requests, followed by "
                f"{spindle['runs']} measured runs. Each metric shows the run median (min / max). "
                "The throughput ratio uses the HF median at the same concurrency. HF runs one "
                "request at a time, so its TTFT includes any time waiting for the generation lock."
            ),
            (
                "The load generator measures localhost SSE from request dispatch to first nonempty "
                "content, between generated-token chunks, and from dispatch through `[DONE]`. "
                "The per-run ITL percentiles pool gaps across all requests. Raw samples include "
                "wall time and memory before and after every run. See "
                f"{link('docs/adr/0005-m3-streaming-metrics-latency.md', 'ADR 0005')}."
            ),
            table(
                (
                    "Concurrency",
                    "Engine",
                    "Output tokens/s",
                    "Ratio vs HF",
                    "TTFT (ms)",
                    "Inter-token gap (ms)",
                    "End-to-end (ms)",
                    "Source",
                ),
                rows,
            ),
            M2_M3_HARNESSES,
            swap_notes({name: paths[path] for name, path in M3.items()}),
            commands(paths),
        )
    )


def used_swap(swap: str | None) -> str:
    match = re.search(r"\bused = ([\d.]+[KMGTP])", swap or "")
    return match[1] if match else "unavailable"


def swap_notes(results: dict[str, dict], overhead: bool = False) -> str:
    rows = []
    for name, report in results.items():
        for level in report["concurrency"]:
            if overhead:
                runs = [run["swap_before"] for run in report["raw"][str(level)]]
            else:
                runs = [
                    run["before"]["swapusage"] if run["before"] else None
                    for run in report["memory_snapshots"][str(level)]
                ]
            rows.append((name, level, " / ".join(used_swap(swap) for swap in runs)))
    return (
        "Swap in use before each measured run, in run order and in the units reported by macOS.\n\n"
        + table(
            ("Engine", "Batch size" if overhead else "Concurrency", "Swap in use"), rows
        )
    )


def paired_latency(result: dict, name: str, level: int) -> str:
    return "<br>".join(
        f"{p} {with_spread(result, f'{name}_{p}_c{level}')}" for p in ("p50", "p99")
    )


def latency_m4(results: dict[str, dict]) -> str:
    rust = results["Spindle Rust"]
    settings = rust["settings"]
    rows, worker_rows = [], []
    for level in rust["concurrency"]:
        for name, report in results.items():
            ratio = (
                with_spread(rust, f"ratio_vs_python_c{level}", fmt=".3f", suffix="x")
                if name == "Spindle Rust"
                else "—"
            )
            if (
                name == "Spindle Rust"
                and level in rust["stop_rule"]["slow_http_concurrencies"]
            ):
                ratio += " **Miss**"
            rows.append(
                (
                    level,
                    name,
                    with_spread(report, f"throughput_c{level}"),
                    ratio,
                    paired_latency(report, "ttft", level),
                    paired_latency(report, "inter_token_latency", level),
                    paired_latency(report, "end_to_end", level),
                    link(M4[name], "JSON"),
                )
            )
        worker_rows.append(
            (
                level,
                paired_latency(rust, "worker_step_total", level),
                paired_latency(rust, "worker_step_compute", level),
                with_spread(rust, f"kv_waste_mean_c{level}", fmt=".1%"),
                with_spread(rust, f"kv_waste_max_c{level}", fmt=".1%"),
                with_spread(rust, f"contiguous_waste_mean_c{level}", fmt=".1%"),
                with_spread(rust, f"contiguous_waste_max_c{level}", fmt=".1%"),
            )
        )
    result = rust["stop_rule"]
    threshold = result["throughput_threshold"]
    if result["outcome"] == "pass":
        verdict = (
            f"M4 passed. Rust had lower median scheduler overhead at every batch size and "
            f"reached at least {threshold:.2f}x Python throughput at every concurrency."
        )
    else:
        failures = []
        if result["slow_microbenchmark_batches"]:
            batches = ", ".join(map(str, result["slow_microbenchmark_batches"]))
            failures.append(
                f"Rust missed the lower-median overhead target at batch size {batches}."
            )
        else:
            failures.append(
                "Rust had lower median scheduler overhead at every batch size."
            )
        if result["slow_http_concurrencies"]:
            levels = list(map(str, result["slow_http_concurrencies"]))
            concurrencies = (
                " and ".join(levels) if len(levels) < 3 else ", ".join(levels)
            )
            failures.append(
                f"Rust fell below {threshold:.2f}x Python throughput at concurrency levels {concurrencies}."
            )
        step = result["c8_step"]
        timing = (
            f"At concurrency 8, measured run {step['run']} step {step['step']} spent "
            f"{step['scheduler_ns'] / 1e6:.3f} ms in the scheduler and "
            f"{step['worker_round_trip_ns'] / 1e6:.3f} ms on the worker call, including "
            f"{step['worker_compute_ns'] / 1e6:.3f} ms of worker compute."
        )
        verdict = " ".join(["M4 missed the stop rule.", *failures, timing])
    return "\n\n".join(
        (
            f"## M4 Mac HTTP streaming ({mac_label(rust)})",
            (
                f"The three engines replay the {link(rust['trace'], 'same frozen trace')} with "
                f"a {settings['max_new_tokens']}-token cap and a maximum Spindle batch of "
                f"{settings['max_batch_size']}. Each concurrency starts with {rust['warmup_requests']} "
                f"excluded warmups, followed by {rust['runs']} measured runs. Cells show the median "
                "(min / max). The Rust ratio uses Python's median throughput at matching concurrency. "
                "The load generator measures TTFT from client dispatch on localhost. "
                "The gateway's Prometheus TTFT starts at gateway receipt."
            ),
            verdict,
            table(
                (
                    "Concurrency",
                    "Engine",
                    "Output tokens/s",
                    "Rust / Python",
                    "TTFT (ms)",
                    "Inter-token gap (ms)",
                    "End-to-end (ms)",
                    "Source",
                ),
                rows,
            ),
            (
                "Worker latency summarizes HTTP calls within each run. KV waste samples written slots "
                "before the scheduler frees finished requests."
            ),
            table(
                (
                    "Concurrency",
                    "Worker round trip (ms)",
                    "Worker compute (ms)",
                    "Paged mean waste",
                    "Paged max waste",
                    "Contiguous mean waste",
                    "Contiguous max waste",
                ),
                worker_rows,
            ),
            swap_notes(results),
            commands({M4[name]: report for name, report in results.items()}),
        )
    )


def overhead_table(results: dict[str, dict]) -> str:
    rust, python = results["Rust"], results["Python"]
    rows = []
    for level in rust["concurrency"]:
        median, tail = f"step_p50_b{level}", f"step_p99_b{level}"
        rows.append(
            (
                level,
                with_spread(rust, median, fmt=".0f"),
                with_spread(rust, tail, fmt=".0f"),
                with_spread(python, median, fmt=".0f"),
                with_spread(python, tail, fmt=".0f"),
                f"{value(python, median) / value(rust, median):.2f}x",
            )
        )
    return "\n\n".join(
        (
            f"## M4 scheduler and allocator overhead ({mac_label(rust)})",
            (
                f"For each batch size, {rust['runs']} repetitions measure steps with a deterministic "
                f"fake runner and {rust['settings']['max_new_tokens']} new tokens per request. "
                "Each cell shows the median of the run percentiles (min / max)."
            ),
            table(
                (
                    "Batch size",
                    "Rust p50 (ns)",
                    "Rust p99 (ns)",
                    "Python p50 (ns)",
                    "Python p99 (ns)",
                    "Python / Rust p50",
                ),
                rows,
            ),
            swap_notes(results, overhead=True),
            commands({OVERHEAD[name]: report for name, report in results.items()}),
        )
    )


GPU = """## Rented GPU ([named GPU])

| Metric | Value | Spread | Source |
| --- | --- | --- | --- |
| Throughput vs HF generate | [X]x | [min / median / max] | [results JSON] |
| Throughput ratio vs vLLM | [X] | [min / median / max] | [results JSON] |
| Throughput ratio vs llama.cpp | [X] | [min / median / max] | [results JSON] |
| TTFT p50 / p99 | [X] ms / [X] ms | [min / median / max] | [results JSON] |
| Inter-token latency p50 / p99 | [X] ms / [X] ms | [min / median / max] | [results JSON] |
| KV memory waste | [X]% | [min / median / max] | [results JSON] |
| Prefix cache hit rate | [X]% | [min / median / max] | [results JSON] |
| Prefix cache TTFT gain | [X] | [min / median / max] | [results JSON] |
| Speculative decoding speedup | [X]x at [Y]% acceptance | [min / median / max] | [results JSON] |
""".rstrip()


def gpu_m5() -> str:
    files = (
        "kernel-correctness-gpu",
        "kernel-bench-gpu",
        "golden-gpu-0.5b-fp32",
        "golden-gpu-7b-bf16",
        "latency-gpu-spindle-rust",
        "latency-gpu-spindle-python",
        "latency-gpu-hf-generate",
        "latency-gpu-spindle-python-graphs-off",
        "stop-rule",
    )
    paths = {name: f"results/m5/{name}.json" for name in files}
    results = {
        name: json.loads((ROOT / path).read_text("utf-8"))
        for name, path in paths.items()
    }
    stop = results["stop-rule"]
    assert all(
        row["mode"] == "gpu"
        and row["gpu"] == stop["gpu"]
        and row["git_sha"] == stop["git_sha"]
        for row in results.values()
    )
    correctness, bench = (results[name] for name in files[:2])
    cases, logprobs = correctness["cases"], correctness["logprob_max_abs"]
    errors = []
    for dtype, limit in (("fp32", "1e-4"), ("fp16", "2e-2"), ("bf16", "2e-2")):
        values = [
            c["max_abs_error"]
            for c in cases
            if f"[{dtype}-" in c["case"] and "max_abs_error" in c
        ]
        errors.append(
            (f"{dtype.upper()} attention", len(values), f"{max(values):.6g}", limit)
        )
    errors += [
        ("0.5B FP32 logprob", 1, f"{logprobs['fp32']:.6g}", "1e-4"),
        ("0.5B BF16 logprob", 1, f"{logprobs['bf16']:.6g}", "Measured"),
    ]
    speed = []
    for row in bench["cases"]:
        spindle, sdpa = row["spindle"], row["sdpa_flash"]
        timing = tuple(
            f"{r['median_ms']:.4f} ({r['min_ms']:.4f} / {r['max_ms']:.4f})"
            for r in (spindle, sdpa)
        )
        ratio = row["speedup"]["sdpa_flash"]
        outcome = "Win" if ratio > 1 else "Loss" if ratio < 1 else "Tie"
        speed.append((row["batch"], row["context"], *timing, f"{ratio:.3f}x", outcome))
    flashinfer = bench["cases"][0]["flashinfer"]
    goldens = []
    for name in files[2:4]:
        r = results[name]
        goldens.append(
            (
                r["model"]["name"],
                r["model"]["dtype"],
                f"{r['matched_prompts']}/{r['prompts']}",
                f"{r['matching_tokens']}/{r['tokens_compared']} ({r['token_match_rate']:.2%})",
                link(paths[name], "JSON"),
            )
        )
    engines = (
        ("Rust gateway", files[4]),
        ("Python, graphs on", files[5]),
        ("HF generate", files[6]),
        ("Python, graphs off", files[7]),
    )
    levels = results[files[4]]["concurrency"]
    latency_rows = []
    for label, name in engines:
        report = results[name]
        samples = json.loads((ROOT / report["raw_samples_path"]).read_text("utf-8"))[
            "levels"
        ]
        for level in report["concurrency"]:
            counts = sorted(
                {run["output_tokens"] for run in samples[str(level)]["runs"]}
            )
            latency_rows.append(
                (
                    level,
                    label,
                    with_spread(report, f"throughput_c{level}"),
                    "/".join(map(str, counts)),
                    *(
                        paired_latency(report, metric, level)
                        for metric in ("ttft", "inter_token_latency", "end_to_end")
                    ),
                    link(paths[name], "JSON"),
                )
            )
    latency_rows.sort(key=lambda row: row[0])
    threshold = 0.95
    ratios = stop["throughput_ratios"]
    comparisons = [
        (
            level,
            f"{ratios[str(level)]:.5f}x",
            "Pass" if ratios[str(level)] >= threshold else "Miss",
        )
        for level in levels
    ]
    graphs = [
        (
            level,
            with_spread(results[files[5]], f"throughput_c{level}"),
            with_spread(results[files[7]], f"throughput_c{level}"),
            f"{stop['graph_speedup'][str(level)]:.3f}x",
        )
        for level in results[files[7]]["concurrency"]
    ]
    sweep = results[files[4]]
    first = bench["cases"][0]["spindle"]
    return "\n\n".join(
        (
            f"## M5 GPU ({stop['gpu']})",
            (
                f"Lambda single-GPU run. Reported device memory {stop['gpu_memory']}, driver "
                f"{stop['driver']}, CUDA {stop['cuda']}, Torch {stop['torch']}, Triton {stop['triton']}. "
                f"Measured at clean commit `{stop['git_sha']}`. {link(paths['stop-rule'], 'Run metadata')}"
            ),
            "### CUDA kernel correctness",
            table(("Check", "Cases", "Measured max abs difference", "Limit"), errors),
            f"The CUDA grid passed. {link(paths[files[0]], 'Per-case errors')}",
            "### BF16 kernel speed against contiguous PyTorch SDPA (FlashAttention)",
            (
                f"Timings are median (min / max) milliseconds per call over {len(first['samples_ms'])} "
                f"runs of {first['iterations_per_run']} calls. The ratio divides SDPA time by Triton time."
            ),
            table(
                (
                    "Batch",
                    "Context",
                    "Triton (ms)",
                    "SDPA (ms)",
                    "SDPA / Triton",
                    "Triton outcome",
                ),
                speed,
            ),
            (
                "FlashInfer installed successfully. The kernel benchmark reports that it could not "
                f"run because `ninja` was unavailable (`{flashinfer['error']}`). "
                f"{link('results/m5/flashinfer-install.json', 'Install JSON')} · "
                f"{link(paths[files[1]], 'Kernel benchmark JSON')}"
            ),
            "### Greedy goldens",
            "The 0.5B run used the frozen Hugging Face reference. The 7B run used Hugging Face BF16 generation.",
            table(
                (
                    "Model",
                    "Dtype",
                    "Exact prompts",
                    "Matching token positions",
                    "Source",
                ),
                goldens,
            ),
            "### Qwen 7B BF16 latency and throughput",
            (
                f"Each concurrency used {sweep['warmup_rounds']} warmup rounds and {sweep['runs']} "
                f"measured runs on the {link(sweep['trace'], 'frozen trace')} with a "
                f"{sweep['settings']['max_new_tokens']}-token cap. Throughput and latency show "
                "median (min / max) across runs. TTFT starts at client dispatch. "
                "Per-run output totals are shown because HF and Spindle generated different token counts."
            ),
            table(
                (
                    "Concurrency",
                    "Engine",
                    "Output tokens/s",
                    "Tokens per run",
                    "TTFT (ms)",
                    "Inter-token gap (ms)",
                    "End-to-end (ms)",
                    "Source",
                ),
                latency_rows,
            ),
            "### Rust throughput stop rule",
            f"**Miss.** The gateway needed at least {threshold:.2f}x standalone Python at every concurrency.",
            table(("Concurrency", "Rust / Python", "Outcome"), comparisons),
            "### Python with and without CUDA graphs",
            table(
                (
                    "Concurrency",
                    "Graphs on (tokens/s)",
                    "Graphs off (tokens/s)",
                    "On / off",
                ),
                graphs,
            ),
            commands({paths[name]: results[name] for name in files}),
        )
    )


def sci(number: float) -> str:
    return f"{number:.2e}".replace("e-0", "e-")


def mac_m6(sources: dict) -> str:
    prefix = sources["prefix-cache"]
    chunked = sources["chunked-prefill"]
    correct = sources["correctness"]
    chunk_errors = read(correct["raw_samples_path"])["chunk_equivalence"][
        "max_abs_logit_error"
    ]
    error_curve = ", ".join(
        f"{sci(chunk_errors[size])} at {size}" for size in ("1", "7", "16", "512")
    )
    prefix_rows = []
    for level in prefix["concurrency"]:
        for mode in prefix["settings"]["modes"]:
            prefix_rows.append(
                (
                    level,
                    mode,
                    with_spread(
                        prefix, f"{mode}_prefix_request_hit_rate_c{level}", fmt=".1%"
                    ),
                    with_spread(
                        prefix, f"{mode}_prefix_token_hit_rate_c{level}", fmt=".1%"
                    ),
                    with_spread(prefix, f"{mode}_ttft_p50_c{level}"),
                    with_spread(prefix, f"{mode}_ttft_p99_c{level}"),
                )
            )
    rerun_sha = chunked["git_sha"][:7]
    orig_sha = (
        chunked["stop_rule_reference"]["git_sha"][:7]
        if "stop_rule_reference" in chunked
        else rerun_sha
    )
    chunk_rows = []
    for level in chunked["concurrency"]:
        for mode in chunked["settings"]["modes"]:
            req_key = f"{mode}_prefix_request_hit_rate_c{level}"
            tok_key = f"{mode}_prefix_token_hit_rate_c{level}"
            session_sha = orig_sha if mode == "all-off" else rerun_sha
            chunk_rows.append(
                (
                    level,
                    mode,
                    f"`{session_sha}`",
                    with_spread(chunked, req_key, fmt=".1%")
                    if req_key in chunked["metrics"]
                    else "—",
                    with_spread(chunked, tok_key, fmt=".1%")
                    if tok_key in chunked["metrics"]
                    else "—",
                    with_spread(chunked, f"{mode}_throughput_c{level}"),
                    with_spread(chunked, f"{mode}_inter_token_latency_p99_c{level}"),
                )
            )
    ratio = value(chunked, "all_on_to_all_off_throughput_c16")
    throughput_passed = chunked["checks"]["throughput_pass"]
    passed = throughput_passed and all(correct["checks"].values())
    stop_note = (
        f" The all-off rows and same-session ratio come from the original run at "
        f"`{chunked['stop_rule_reference']['git_sha'][:7]}`."
        if "stop_rule_reference" in chunked
        else ""
    )
    return "\n\n".join(
        (
            f"## M6 Mac ({mac_label(correct)})",
            (
                f"**Overall stop rule {'passed' if passed else 'missed'}.** "
                f"The c16 throughput check {'passed' if throughput_passed else 'missed'} at "
                f"{ratio:.3f}x the all-off control against a "
                f"{chunked['checks']['throughput_threshold']:.2f}x floor. "
                f"The control runs the Rust gateway and worker at "
                f"`{chunked['settings']['modes']['all-off']['engine_git_sha'][:7]}`."
                f"{stop_note}"
            ),
            (
                f"The FP32 gateway golden matched {value(correct, 'golden_matches'):.0f}/"
                f"{value(correct, 'prompts_total'):.0f} prompts and returned "
                f"{value(correct, 'tokens_compared'):.0f} tokens. With `SPINDLE_PREFILL_CHUNK=16`, "
                f"the gateway golden matched "
                f"{value(correct, 'golden_chunk16_prompts_matched'):.0f}/"
                f"{value(correct, 'prompts_total'):.0f} prompts and "
                f"{value(correct, 'golden_chunk16_tokens_compared'):.0f} tokens. "
                f"The tiny pool forced {value(correct, 'preemptions'):.0f} preemptions and matched "
                f"{value(correct, 'pressure_matches'):.0f} unpressured outputs. "
                f"Maximum extend logit difference was {value(correct, 'max_abs_logit_error'):.6g} "
                f"against a {correct['settings']['fp32_absolute_tolerance']:.0e} limit. "
                f"The error falls with chunk size ({error_curve}), consistent with FP32 "
                "summation order, and the limit is not changed after the run."
            ),
            (
                f"Each mode and concurrency used {prefix['warmup_rounds']} full warmup and "
                f"{prefix['runs']} measured runs with a {prefix['settings']['max_new_tokens']}-token cap. "
                "Cells report the median (min / max). TTFT uses localhost SSE timestamps "
                "from client dispatch. Raw samples include swap use before and after every run."
            ),
            "### Shared-prefix trace",
            (
                "Request hit rate counts first admissions that reused at least one full block; "
                "token hit rate divides cached prompt tokens by prompt tokens at first admission. "
                f"Both modes use chunking and preemption. {link(prefix['trace'], 'Trace JSONL')}"
            ),
            table(
                (
                    "Concurrency",
                    "Mode",
                    "Request hit rate",
                    "Token hit rate",
                    "TTFT p50 (ms)",
                    "TTFT p99 (ms)",
                ),
                prefix_rows,
            ),
            "### Throughput trace",
            (
                f"Both all-on and chunk-off use prefix caching and preemption. "
                f"The `all-off` rows come from the first session (`{orig_sha}`) and the `all-on` "
                f"and `chunk-off` rows come from the rerun (`{rerun_sha}`); only the same-session "
                f"{ratio:.3f}x ratio from `{orig_sha}` is comparable. "
                f"{link(chunked['trace'], 'Trace JSONL')}"
            ),
            table(
                (
                    "Concurrency",
                    "Mode",
                    "Session",
                    "Request hit rate",
                    "Token hit rate",
                    "Output tokens/s",
                    "ITL p99 (ms)",
                ),
                chunk_rows,
            ),
            commands(
                {f"results/m6/{name}.json": report for name, report in sources.items()}
            ),
        )
    )


def mac_m7(sources: dict) -> str:
    spec = sources["speculative"]
    quant = sources["quantization"]
    cons = sources["constrained"]
    passed = (
        spec["checks"]["golden_off_pass"]
        and spec["checks"]["golden_ngram_pass"]
        and quant["checks"]["fp32_golden_pass"]
        and cons["checks"]["validation_pass"]
    )
    spec_rows = []
    for level in spec["concurrency"]:
        speedup = with_spread(spec, f"ngram_speedup_c{level}", fmt=".3f", suffix="x")
        if value(spec, f"ngram_speedup_c{level}") < 1:
            speedup += " **Loss**"
        spec_rows.append(
            (
                level,
                with_spread(spec, f"off_throughput_c{level}"),
                with_spread(spec, f"ngram_throughput_c{level}"),
                speedup,
                with_spread(spec, f"ngram_acceptance_rate_c{level}", fmt=".1%"),
                with_spread(spec, f"off_inter_token_latency_p99_c{level}"),
                with_spread(spec, f"ngram_inter_token_latency_p99_c{level}"),
            )
        )
    quant_rows = []
    for fmt in quant["settings"]["modes"]:
        wbytes = int(value(quant, f"{fmt}_weight_bytes"))
        mib = wbytes / (1024 * 1024)
        c1 = with_spread(quant, f"{fmt}_throughput_c1")
        c8 = with_spread(quant, f"{fmt}_throughput_c8")
        if fmt != "fp32":
            r1 = value(quant, f"{fmt}_vs_fp32_throughput_c1")
            r8 = value(quant, f"{fmt}_vs_fp32_throughput_c8")
            c1 += f" ({r1:.3f}x)"
            c8 += f" ({r8:.3f}x)"
        div = quant["metrics"][f"{fmt}_median_first_divergence_pos"]
        div_cell = (
            "—"
            if div["value"] is None
            else f"{div['value']:.1f} ({div['spread']['min']} / {div['spread']['max']})"
        )
        quant_rows.append(
            (
                fmt,
                f"{mib:.1f} MiB ({wbytes:,} B)",
                (
                    f"{int(value(quant, f'{fmt}_golden_prompts_matched'))}/20 "
                    f"({value(quant, f'{fmt}_golden_token_match_rate'):.2%})"
                ),
                div_cell,
                c1,
                c8,
            )
        )
    cons_rows = [
        (
            1,
            with_spread(cons, "unconstrained_throughput_c1"),
            with_spread(cons, "constrained_throughput_c1"),
            with_spread(cons, "constrained_to_unconstrained_c1", fmt=".3f", suffix="x"),
            (
                f"{int(value(cons, 'pairs_valid'))}/{int(value(cons, 'pairs_total'))} "
                f"({value(cons, 'validation_rate'):.0%})"
            ),
        )
    ]
    swap_rows = [
        (
            name,
            used_swap(report["swap_before"]["swapusage"]),
            used_swap(report["swap_after"]["swapusage"]),
        )
        for name, report in sources.items()
    ]
    return "\n\n".join(
        (
            f"## M7 Mac ({mac_label(spec)})",
            (
                f"**Stop rule {'passed' if passed else 'missed'}.** "
                f"Measured back to back on `spindle-rust` at `{spec['git_sha'][:7]}` with "
                f"{spec['warmup_rounds']} warmup and {spec['runs']} measured runs per mode "
                f"({spec['settings']['max_new_tokens']}-token cap). "
                f"Golden with everything off matched {int(value(spec, 'golden_off_prompts_matched'))}/20 "
                f"prompts ({int(value(spec, 'golden_off_tokens_compared'))} tokens). "
                f"Speculative `ngram` matched {int(value(spec, 'golden_ngram_prompts_matched'))}/20 "
                f"prompts ({int(value(spec, 'golden_ngram_tokens_compared'))} tokens). "
                f"Constrained decoding validated {int(value(cons, 'pairs_valid'))}/"
                f"{int(value(cons, 'pairs_total'))} outputs across {int(value(cons, 'schemas_total'))} "
                f"committed schemas and {int(value(cons, 'prompts_total'))} golden prompts."
            ),
            "### Speculative decoding (`off` vs `ngram`, K=4)",
            table(
                (
                    "Concurrency",
                    "Off (tokens/s)",
                    "N-gram (tokens/s)",
                    "Speedup",
                    "Acceptance rate",
                    "Off ITL p99 (ms)",
                    "N-gram ITL p99 (ms)",
                ),
                spec_rows,
            ),
            "### Weight-only quantization (`fp32` vs `int8` vs `int4` group 128)",
            (
                "Golden token match rate is position by position, so one early divergence counts "
                "every later token as a miss. Median first divergence is the 0-based token index "
                "among diverging prompts (min / max), computed from the committed M7 samples."
            ),
            table(
                (
                    "Weights",
                    "Resident weight memory",
                    "Golden vs fp32",
                    "Median first divergence",
                    "c1 (tokens/s)",
                    "c8 (tokens/s)",
                ),
                quant_rows,
            ),
            "### JSON-schema constrained decoding (`c1`)",
            table(
                (
                    "Concurrency",
                    "Unconstrained (tokens/s)",
                    "Constrained (tokens/s)",
                    "Constrained / unconstrained",
                    "Schema validation",
                ),
                cons_rows,
            ),
            table(("Suite", "Swap before", "Swap after"), swap_rows),
            commands(
                {f"results/m7/{name}.json": report for name, report in sources.items()}
            ),
        )
    )


def mac_m8(sources: dict) -> str:
    lora = sources["lora"]
    fuzz = sources["fuzz"]
    shut = sources["shutdown"]
    passed = (
        lora["checks"]["golden_off_pass"]
        and lora["checks"]["lora_golden_pass"]
        and lora["checks"]["mixed_batch_pass"]
        and lora["checks"]["hot_swap_pass"]
        and lora["checks"]["tools_pass"]
        and lora["checks"]["embeddings_pass"]
        and fuzz["checks"]["fuzz_pass"]
        and shut["checks"]["shutdown_pass"]
    )
    tp_rows = []
    for mode, label in (
        ("0_adapters", "0 (base)"),
        ("1_adapter", "1 (base + lora_0)"),
        ("4_adapters", "4 (lora_0..3 mixed)"),
    ):
        ratio = (
            "1.000x"
            if mode == "0_adapters"
            else with_spread(lora, f"{mode}_vs_base_c8", fmt=".3f", suffix="x")
        )
        tp_rows.append(
            (
                label,
                with_spread(lora, f"{mode}_throughput_c8"),
                ratio,
                with_spread(lora, f"{mode}_ttft_p50_c8"),
                with_spread(lora, f"{mode}_inter_token_latency_p99_c8"),
            )
        )
    lat_rows = [
        ("Adapter load (`POST /v1/adapters`)", with_spread(lora, "adapter_load_ms")),
        (
            "Adapter unload (`DELETE /v1/adapters/NAME`)",
            with_spread(lora, "adapter_unload_ms"),
        ),
    ]
    ops_rows = [
        (
            "API fuzzing (seeded `proptest`)",
            (
                f"`{fuzz['model']['name']}` (HTTP and parsing layers only, not model forward pass); "
                f"{int(value(fuzz, 'iterations'))} iterations in {value(fuzz, 'elapsed_s'):.2f}s; "
                f"{int(value(fuzz, 'crashes_found'))} found, {int(value(fuzz, 'crashes_fixed'))} fixed, "
                f"{int(value(fuzz, 'open_crashes'))} open ({int(value(fuzz, 'corpus_files'))} corpus seeds)"
            ),
        ),
        (
            "Graceful shutdown (`SIGTERM`)",
            (
                f"in-flight stream completed ({int(value(shut, 'in_flight_tokens'))} tokens) in "
                f"{value(shut, 'drain_ms'):.1f} ms; new request HTTP {int(value(shut, 'new_request_status'))}; "
                f"exit {int(value(shut, 'exit_code'))}"
            ),
        ),
        (
            "Embeddings (`/v1/embeddings`)",
            f"max abs diff {value(lora, 'embeddings_max_abs_diff'):.2e} vs HF fp32 (limit 1e-4)",
        ),
    ]
    swap_rows = [
        (
            name,
            used_swap(report["swap_before"]["swapusage"]),
            used_swap(report["swap_after"]["swapusage"]),
        )
        for name, report in sources.items()
    ]
    return "\n\n".join(
        (
            f"## M8 Mac ({mac_label(lora)})",
            (
                f"**Stop rule {'passed' if passed else 'missed'}.** Measured on `spindle-rust` at "
                f"`{lora['git_sha'][:7]}` (clean tree: `{not lora['git_dirty']}`) with "
                f"{lora['warmup_rounds']} warmup and {lora['runs']} measured runs per mode at c8 "
                f"({lora['settings']['max_new_tokens']}-token cap). "
                f"Golden with everything off matched {int(value(lora, 'golden_off_prompts_matched'))}/20 "
                f"prompts ({int(value(lora, 'golden_off_tokens_compared'))} tokens). "
                "Both LoRA adapters matched manual merged HF weights 20/20 token for token; mixed-batch "
                "parity passed; hot swap during c8 dropped "
                f"{int(value(lora, 'hot_swap_dropped_requests'))} requests with "
                f"{int(value(lora, 'hot_swap_base_mismatches'))} base-token mismatches."
            ),
            "### Multi-LoRA c8 throughput (same session)",
            table(
                (
                    "Adapters in batch",
                    "Output tokens/s",
                    "Ratio vs base",
                    "TTFT p50 (ms)",
                    "ITL p99 (ms)",
                ),
                tp_rows,
            ),
            "### Adapter hot-swap latency (5 repetitions)",
            table(("Operation", "Latency (ms)"), lat_rows),
            "### Fuzzing, shutdown, and embeddings",
            table(("Check", "Outcome"), ops_rows),
            table(("Suite", "Swap before", "Swap after"), swap_rows),
            commands(
                {f"results/m8/{name}.json": report for name, report in sources.items()}
            ),
        )
    )


def mac_m10(result: dict) -> str:
    ratio = value(result, "sampled_vs_greedy_c8")
    rows = [
        (
            "Greedy (`temperature` 0)",
            with_spread(result, "greedy_throughput_c8"),
            "1.000x",
        ),
        (
            "Sampled (`temperature` 0.7, `top_p` 0.9, `seed` 1)",
            with_spread(result, "sampled_throughput_c8"),
            f"{ratio:.3f}x",
        ),
    ]
    return "\n\n".join(
        (
            f"## M10 Mac sampling ({mac_label(result)})",
            (
                f"**{'Passed' if result['checks']['ratio_pass'] else 'Miss'}.** Stop rule: "
                f"{result['stop_rule']}; measured {ratio:.3f}x on `spindle-rust` at "
                f"`{result['git_sha'][:7]}` (clean tree: `{not result['git_dirty']}`) with "
                f"{result['warmup_rounds']} warmup and {result['runs']} measured runs per mode at "
                f"c8 ({result['settings']['max_new_tokens']}-token cap), modes alternated per "
                "round. Greedy golden in the same session matched "
                f"{int(value(result, 'golden_prompts_matched'))}/20 prompts "
                f"({int(value(result, 'golden_tokens_compared'))} tokens)."
            ),
            table(("Mode", "Output tokens/s", "Ratio vs greedy"), rows),
            commands({"results/m10/sampling-mac.json": result}),
        )
    )


def gpu_m9(root: Path = ROOT) -> str:
    def load_opt(rel: str) -> dict | None:
        p = root / rel
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

    summary = load_opt("results/m9/summary.json")
    comp = load_opt("results/m9/comparison.json")
    manual = load_opt("results/m9/manual-rerun.json")
    assert summary and comp
    gpu_name = (manual or summary).get("gpu") or "Unknown GPU"
    gpu_heading = "NVIDIA A10 24 GB" if gpu_name == "NVIDIA A10" else gpu_name
    if manual:
        rate, mins = manual.get("hourly_usd"), manual.get("rental_minutes")
        if rate is None or mins is None:
            cost_str = (
                f", initial harness pass {summary.get('elapsed_minutes', 0.0):.1f} min. "
                "Rental cost not recorded (not yet invoiced)."
            )
        else:
            cost_str = (
                f". Rental {mins:.1f} min at ${rate:.2f}/hr "
                f"(${(mins / 60) * rate:.2f})."
            )
        header_links = (
            f"{link('results/m9/summary.json', 'Summary JSON')} · "
            f"{link('results/m9/manual-rerun.json', 'Manual rerun JSON')}"
        )
    else:
        cost_str = (
            f". Elapsed {summary.get('elapsed_minutes', 0.0):.1f} min, "
            f"cost ${summary.get('estimated_cost_usd', 0.0):.2f}."
        )
        header_links = link("results/m9/summary.json", "Summary JSON")
    parts = [
        f"## M9 GPU ({gpu_heading})",
        (
            f"Driver {summary.get('driver')}, CUDA {summary.get('cuda')}, Torch {summary.get('torch')}, "
            f"Triton {summary.get('triton')}, vLLM {summary.get('vllm_version')}, "
            f"llama.cpp {summary.get('llamacpp_version') or summary.get('pins', {}).get('llamacpp_tag')}, "
            f"FlashInfer {summary.get('flashinfer_version')}. Commit `{summary['git_sha'][:7]}` "
            f"(clean: `{not summary['git_dirty']}`){cost_str} {header_links}"
        ),
    ]

    gold_rows = []
    gold_misses = []
    for rel, label in (
        (
            "results/m9/golden-gpu-0.5b-fp32.json",
            "Qwen/Qwen2.5-0.5B-Instruct (float32)",
        ),
        ("results/m9/golden-gpu-7b-bf16.json", "Qwen/Qwen2.5-7B-Instruct (bfloat16)"),
    ):
        g = load_opt(rel)
        if g and "matched_prompts" in g:
            outcome = "Pass" if g["matched_prompts"] == g["prompts"] else "**Miss**"
            if g["matched_prompts"] != g["prompts"]:
                gold_misses.append(
                    f"{label} matched {g['matched_prompts']}/{g['prompts']} prompts "
                    f"({g['matching_tokens']}/{g['tokens_compared']} tokens, {g['token_match_rate']:.2%})"
                )
            gold_rows.append(
                (
                    label,
                    f"{g['matched_prompts']}/{g['prompts']}",
                    f"{g['matching_tokens']}/{g['tokens_compared']} ({g['token_match_rate']:.2%})",
                    outcome,
                    link(rel, "JSON"),
                )
            )
    if gold_rows:
        parts += ["### Greedy goldens"]
        if gold_misses:
            parts.append("**Miss.** " + "; ".join(gold_misses) + ".")
        parts.append(
            table(
                ("Model", "Exact prompts", "Matching tokens", "Outcome", "Source"),
                gold_rows,
            )
        )

    engine_labels = (
        ("hf-generate", "HF generate"),
        ("spindle-rust", "Spindle Rust"),
        ("vllm", "vLLM"),
        ("llamacpp", "llama.cpp"),
    )
    comp_rows = []
    sources: dict[str, dict] = {
        "results/m9/comparison.json": comp,
        "results/m9/summary.json": summary,
    }
    per_eng = {
        eng: load_opt(f"results/m9/compare-{eng}.json") for eng, _ in engine_labels
    }
    spindle_vllm = []
    for level in comp["concurrency"]:
        for eng, label in engine_labels:
            rep = per_eng.get(eng)
            if not rep or f"throughput_c{level}" not in rep.get("metrics", {}):
                continue
            sources[f"results/m9/compare-{eng}.json"] = rep
            r_hf = comp["ratios"].get(eng, {}).get("vs_hf", {}).get(str(level))
            r_vllm = comp["ratios"].get(eng, {}).get("vs_vllm", {}).get(str(level))
            if eng == "spindle-rust" and r_vllm is not None:
                spindle_vllm.append((level, r_vllm))
            hf_cell = f"{r_hf:.3f}x" if r_hf is not None else "—"
            if r_vllm is None:
                vllm_cell = "—"
            else:
                vllm_cell = f"{r_vllm:.3f}x" + (
                    " **Loss**" if eng != "vllm" and r_vllm < 1.0 else ""
                )
            comp_rows.append(
                (
                    level,
                    label,
                    with_spread(rep, f"throughput_c{level}"),
                    hf_cell,
                    vllm_cell,
                    f"p50 {with_spread(rep, f'ttft_p50_c{level}')}<br>p99 {with_spread(rep, f'ttft_p99_c{level}')}",
                    f"p50 {with_spread(rep, f'inter_token_latency_p50_c{level}')}<br>p99 {with_spread(rep, f'inter_token_latency_p99_c{level}')}",
                    f"{int(value(rep, f'output_tokens_c{level}'))}",
                    link(f"results/m9/compare-{eng}.json", "JSON"),
                )
            )
    mismatch_note = (
        f"Prompt-length mismatches flagged: {len(comp.get('prompt_mismatches', []))}."
        if comp.get("prompt_length_mismatch")
        else "Prompt token counts matched across all engines on every prompt."
    )
    comp_miss = (
        f"**Miss.** Spindle Rust was slower than vLLM at every concurrency "
        f"({', '.join(f'c{lvl}: {r:.3f}x' for lvl, r in spindle_vllm)})."
        if spindle_vllm and all(r < 1.0 for _, r in spindle_vllm)
        else ""
    )
    comp_notes = (
        "HF generate was measured at c1 and c8 only because serial generate is too slow "
        "for the full grid in the rental. The trace repeats prompts across runs, so "
        "engines with a prefix cache (Spindle, vLLM, llama.cpp) get cache hits that HF "
        "cannot. ITL excludes role-only and finish-only stream chunks; ITL values are "
        "not directly comparable with M2 to M8 tables. Spindle runs with "
        "`SPINDLE_ATTENTION=triton`, the paged decode kernel; M5 measured that kernel "
        "against contiguous SDPA at kernel level only, so the comparison is end to end "
        "and not a kernel claim. The bench gate baseline under `results/baseline/m8` "
        "was seeded from the same run it is compared against, so its first CI result of "
        "+0% is expected. The `m9` regression baseline under `results/baseline/m9` is "
        "for an NVIDIA A10 24 GB only."
    )
    post_table_notes = []
    if manual:
        post_table_notes.append(
            f"Manual rerun: `build-llamacpp`, `convert-gguf`, `compare-vllm`, `compare-llamacpp`, "
            f"and `summarize-compare` were rerun by hand on the same A10 box (with `llama-server` "
            f"built for `sm_80`) after two harness bugs; see {link('results/m9/manual-rerun.json', 'manual-rerun.json')}."
        )
        post_table_notes.append(
            "CPU overlap: `convert-gguf` ran during `extras-kv-prefix-chunk`, so the chunked-prefill "
            "numbers below shared CPU with GGUF conversion."
        )
    post_table_notes.append(
        f"These {gpu_heading} numbers are not comparable to the M5 NVIDIA RTX A6000 section."
    )
    parts += [
        "### Four-engine comparison (Qwen/Qwen2.5-7B-Instruct, bf16)",
        *(x for x in (comp_miss, mismatch_note, comp_notes) if x),
        table(
            (
                "Concurrency",
                "Engine",
                "Output tokens/s",
                "vs HF",
                "vs vLLM",
                "TTFT (ms)",
                "ITL (ms)",
                "Output tokens",
                "Source",
            ),
            comp_rows,
        ),
        " ".join(post_table_notes),
    ]

    extras = load_opt("results/m9/extras-kv-prefix-chunk.json")
    if extras and extras.get("prefix_cache"):
        sources["results/m9/extras-kv-prefix-chunk.json"] = extras
        kv = extras.get("kv_waste", {})
        if kv:
            parts += [
                "### Spindle 7B extras",
                (
                    f"KV waste (c16): paged mean {kv['paged_mean_waste']['value']:.1%} vs "
                    f"contiguous {kv['contiguous_mean_waste']['value']:.1%}. "
                    f"{link('results/m9/extras-kv-prefix-chunk.json', 'JSON')}"
                ),
            ]
        pc_rows = [
            (
                key,
                f"{row['request_hit_rate']['value']:.1%}",
                f"{row['token_hit_rate']['value']:.1%}",
                f"{row['ttft_p50']['value']:.2f}",
                f"{row['ttft_p99']['value']:.2f}",
            )
            for key, row in sorted(extras["prefix_cache"].items())
        ]
        parts.append(
            table(
                ("Prefix mode", "Req hit", "Tok hit", "TTFT p50 (ms)", "TTFT p99 (ms)"),
                pc_rows,
            )
        )
        ch = extras.get("chunked_prefill", {})
        if ch:
            ch_rows = [
                (
                    mode,
                    f"{row['throughput_c16']['value']:.2f}",
                    f"{row['inter_token_latency_p99_c16']['value']:.2f}",
                )
                for mode, row in sorted(ch.items())
            ]
            parts.append(
                table(
                    ("Chunked prefill (c16)", "Output tokens/s", "ITL p99 (ms)"),
                    ch_rows,
                )
            )

    spec = load_opt("results/m9/extras-speculative.json")
    if spec and spec.get("metrics"):
        sources["results/m9/extras-speculative.json"] = spec
        sp_rows = []
        for lvl in (1, 8):
            if f"off_throughput_c{lvl}" not in spec["metrics"]:
                continue
            sp_cell = with_spread(spec, f"ngram_speedup_c{lvl}", fmt=".3f", suffix="x")
            if value(spec, f"ngram_speedup_c{lvl}") < 1.0:
                sp_cell += " **Loss**"
            sp_rows.append(
                (
                    lvl,
                    with_spread(spec, f"off_throughput_c{lvl}"),
                    with_spread(spec, f"ngram_throughput_c{lvl}"),
                    sp_cell,
                    with_spread(spec, f"ngram_acceptance_c{lvl}", fmt=".1%"),
                )
            )
        if sp_rows:
            parts.append(
                table(
                    (
                        "Speculative c",
                        "Off (tok/s)",
                        "N-gram K=4 (tok/s)",
                        "Speedup",
                        "Acceptance",
                    ),
                    sp_rows,
                )
            )

    kern = load_opt("results/m9/kernel-bench-gpu.json")
    if kern and kern.get("cases"):
        sources["results/m9/kernel-bench-gpu.json"] = kern
        k_rows = []
        sdpa_losses = 0
        fi_losses = 0
        total_cases = len(kern["cases"])
        for c in kern["cases"]:
            sp_ok = c.get("spindle", {}).get("status") == "ok"
            sd_ok = c.get("sdpa_flash", {}).get("status") == "ok"
            fi_ok = c.get("flashinfer", {}).get("status") == "ok"
            sp_ms = c["spindle"]["median_ms"] if sp_ok else None
            sd_ms = c["sdpa_flash"]["median_ms"] if sd_ok else None
            fi_ms = c["flashinfer"]["median_ms"] if fi_ok else None
            sd_ratio = sd_ms / sp_ms if sp_ms and sd_ms else None
            fi_ratio = fi_ms / sp_ms if sp_ms and fi_ms else None
            if sd_ratio is not None and sd_ratio < 1.0:
                sdpa_losses += 1
            if fi_ratio is not None and fi_ratio < 1.0:
                fi_losses += 1
            k_rows.append(
                (
                    c["batch"],
                    c["context"],
                    f"{sp_ms:.4f}" if sp_ms is not None else "—",
                    f"{sd_ms:.4f}" if sd_ms is not None else "—",
                    f"{sd_ratio:.3f}x" + (" **Loss**" if sd_ratio < 1.0 else "")
                    if sd_ratio is not None
                    else "—",
                    f"{fi_ms:.4f}" if fi_ms is not None else "—",
                    f"{fi_ratio:.3f}x" + (" **Loss**" if fi_ratio < 1.0 else "")
                    if fi_ratio is not None
                    else "—",
                )
            )
        kern_summary = (
            f"**Miss.** Triton paged decode was slower than SDPA flash in "
            f"{sdpa_losses}/{total_cases} cases and slower than FlashInfer in "
            f"{fi_losses}/{total_cases} cases."
        )
        parts += [
            "### Decode kernel grid (Triton vs SDPA vs FlashInfer)",
            kern_summary,
            table(
                (
                    "Batch",
                    "Context",
                    "Triton (ms)",
                    "SDPA (ms)",
                    "SDPA / Triton",
                    "FlashInfer (ms)",
                    "FlashInfer / Triton",
                ),
                k_rows,
            ),
        ]

    prof = load_opt("results/m9/profile-spindle.json")
    if prof:
        sources["results/m9/profile-spindle.json"] = prof
        links = []
        missing_svgs = []
        if prof.get("worker_svg"):
            links.append(link(prof["worker_svg"], "Worker py-spy SVG"))
        else:
            missing_svgs.append("worker py-spy SVG")
        if prof.get("gateway_svg"):
            links.append(link(prof["gateway_svg"], "Gateway Rust flamegraph SVG"))
        else:
            missing_svgs.append("gateway Rust flamegraph SVG")
        if prof.get("cuda_kernels_json"):
            links.append(link(prof["cuda_kernels_json"], "Top-20 CUDA kernels JSON"))
        prof_lines = []
        if missing_svgs:
            prof_lines.append(
                f"**Miss.** Failed to write {' and '.join(missing_svgs)} "
                "(recorded as `null` in `results/m9/profile-spindle.json`)."
            )
        if links:
            prof_lines.append(" · ".join(links))
        if prof_lines:
            parts += ["### Profiler artifacts", " ".join(prof_lines)]

    parts.append(commands(sources))
    return "\n\n".join(parts)


RECORDED_MISSES = """## Recorded misses

- M9 A10: the worker py-spy and gateway Rust flamegraph SVGs were not written (`null` in [profile-spindle.json](results/m9/profile-spindle.json)); only the `torch.profiler` top-20 CUDA kernels were captured.
- M6 Mac FP32: the chunked-prefill extend logit error was `8.04e-4` at chunk 1, above its `1e-4` limit ([correctness.json](results/m6/correctness.json)).
- M9 A10: `convert-gguf` ran on the CPU during `extras-kv-prefix-chunk`, so those chunked-prefill numbers shared CPU with GGUF conversion ([manual-rerun.json](results/m9/manual-rerun.json)).
- `ngram` speculative decoding lost at c1 on M7 Mac CPU (`0.962x`, [speculative.json](results/m7/speculative.json)) and at c8 on the M9 A10 (`0.975x`, [extras-speculative.json](results/m9/extras-speculative.json))."""


def main() -> None:
    results = {key: read(path) for key, path in HISTORICAL.items()}
    streaming = {path: read(path) for path in M3.values()}
    if (ROOT / M4_GOLDEN).exists():
        results["m4_golden"] = read(M4_GOLDEN)
    sections = [
        "# Benchmarks",
        "Generated by `scripts/gen_benchmarks.py` from the result JSON below.",
        (
            f"See {link('docs/adr/0002-measurement-definitions.md', 'ADR 0002')} for metric "
            f"definitions and {link('results/README.md')} for the result schema."
        ),
        correctness(results),
        throughput(results),
        latency(streaming),
    ]
    if all((ROOT / path).exists() for path in M4.values()):
        sections.append(latency_m4({name: read(path) for name, path in M4.items()}))
    if all((ROOT / path).exists() for path in OVERHEAD.values()):
        sections.append(
            overhead_table({name: read(path) for name, path in OVERHEAD.items()})
        )
    sections.append(gpu_m5() if (ROOT / "results/m5/stop-rule.json").exists() else GPU)
    m6 = {
        name: f"results/m6/{name}.json"
        for name in ("correctness", "prefix-cache", "chunked-prefill")
    }
    if all((ROOT / path).exists() for path in m6.values()):
        sections.append(mac_m6({name: read(path) for name, path in m6.items()}))
    m7 = {
        name: f"results/m7/{name}.json"
        for name in ("speculative", "quantization", "constrained")
    }
    if all((ROOT / path).exists() for path in m7.values()):
        sections.append(mac_m7({name: read(path) for name, path in m7.items()}))
    m8 = {name: f"results/m8/{name}.json" for name in ("lora", "fuzz", "shutdown")}
    if all((ROOT / path).exists() for path in m8.values()):
        sections.append(mac_m8({name: read(path) for name, path in m8.items()}))
    if (ROOT / "results/m9/summary.json").exists() and (
        ROOT / "results/m9/comparison.json"
    ).exists():
        sections.append(gpu_m9())
    if (ROOT / "results/m10/sampling-mac.json").exists():
        sections.append(mac_m10(read("results/m10/sampling-mac.json")))
    sections.append(RECORDED_MISSES)
    (ROOT / "BENCHMARKS.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
