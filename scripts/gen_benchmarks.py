"""Generate BENCHMARKS.md from the committed Mac benchmark result files."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HISTORICAL = {
    "m1": "results/m1/golden-mac-cpu.json",
    "m2_golden": "results/m2/golden-batched-mac-cpu.json",
    "m2_spindle": "results/m2/throughput-mac-cpu-spindle.json",
    "m2_hf": "results/m2/throughput-mac-cpu-hf-generate.json",
}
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

    return "\n".join((row(headers), row(("---",) * len(headers)), *(row(r) for r in rows)))


def commands(sources: dict[str, dict]) -> str:
    lines = [
        f"- {link(path, Path(path).stem)} · `{result['command']}` · "
        f"{link(result['raw_samples_path'], 'raw samples')}"
        for path, result in sources.items()
    ]
    return "Commands from the repository root and their output files.\n\n" + "\n".join(lines)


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
    rows = []
    for key, name in descriptions.items():
        result = results[key]
        if key == "m2_golden":
            name += f" (max batch {result['settings']['max_batch_size']})"
        rate, matched = value(result, "match_rate"), value(result, "prompts_matched")
        rows.append(
            (
                name,
                int(value(result, "prompts_total")),
                f"{rate:.0%} ({matched:.0f} matched)",
                int(value(result, "tokens_compared")),
                link(HISTORICAL[key], "JSON"),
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
            commands({HISTORICAL[key]: results[key] for key in descriptions}),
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
                    link(path, label) for path, label in zip(paths, ("Spindle", "HF"), strict=True)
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
            outcome = " **Spindle loses**" if name == "Spindle" and value(result, ratio) < 1 else ""
            latency_cells = [
                "<br>".join(
                    f"{p} {with_spread(result, f'{item}_{p}_c{c}')}" for p in ("p50", "p99")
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
            commands(paths),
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


def main() -> None:
    results = {key: read(path) for key, path in HISTORICAL.items()}
    streaming = {path: read(path) for path in M3.values()}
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
        GPU,
    ]
    (ROOT / "BENCHMARKS.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
