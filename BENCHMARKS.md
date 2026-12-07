# Benchmarks

Only the Correctness rows and the Mac baseline table have numbers so far, each backed by committed JSON in results/. Every other cell is a placeholder until a committed JSON file in results/ backs it. From M3 this file is generated from results/.

Definitions for every metric are in [ADR 0002](docs/adr/0002-measurement-definitions.md); the result file schema is in [results/README.md](results/README.md). Mac and GPU numbers live in separate tables and are never compared.

## Correctness

| Check | Prompts | Result | Source |
| --- | --- | --- | --- |
| Greedy token match vs Hugging Face (Qwen/Qwen2.5-0.5B-Instruct @ `7ae5576`, float32, Mac CPU (Apple M2), max 64 new tokens) | 20 | 100% (20/20 prompts, 861 tokens compared) | [results/m1/golden-mac-cpu.json](results/m1/golden-mac-cpu.json) |

| Greedy token match vs Hugging Face, **batched** (all 20 prompts submitted at once; continuous batching, max batch 8, block KV pool: 16-token blocks × 1024; same model, dtype and CPU) | 20 | 100% (20/20 prompts, 861 tokens compared) | [results/m2/golden-batched-mac-cpu.json](results/m2/golden-batched-mac-cpu.json) |

Commands (from the repo root): `uv run --project python/spindle_runner python bench/golden.py` (M1 row) and `uv run --project python/spindle_runner python bench/golden.py --batched` (M2 row). Prompts: [bench/prompts/golden_v1.jsonl](bench/prompts/golden_v1.jsonl). Per-prompt token ids: [results/m1/golden-mac-cpu-samples.json](results/m1/golden-mac-cpu-samples.json) and [results/m2/golden-batched-mac-cpu-samples.json](results/m2/golden-batched-mac-cpu-samples.json). Greedy decoding is deterministic, so each is a single run.

## Mac baseline (Mac CPU, Apple M2, float32)

Throughput in output tokens/s, median of 3 runs with (min / max). Spindle runs a closed loop at the stated concurrency with continuous batching (max batch 16). **HF generate is the serial, one-request-at-a-time baseline, measured once and used as the denominator at every concurrency.** Trace: [bench/prompts/throughput_v1.jsonl](bench/prompts/throughput_v1.jsonl) (32 chat prompts, 25 to 365 prompt tokens), greedy, max 64 new tokens, 1,702 output tokens per run for both engines, Qwen/Qwen2.5-0.5B-Instruct @ `7ae5576`, in-process (no HTTP), 4 warmup requests excluded before every run. KV waste is sampled after every scheduler step; the columns show the median over the 3 runs of each run's mean and max, for Spindle's block pool and for what M1's contiguous per-request cache would have reserved for the same requests.

| Concurrency | Spindle tokens/s | HF generate tokens/s (serial) | Ratio vs HF serial | Spindle KV waste mean / max | Contiguous waste mean / max | Source |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 20.28 (18.80 / 20.89) | 22.97 (22.89 / 22.98) | 0.88x (0.82 / 0.91) — **Spindle loses** | 8.9% / 31.2% | 29.5% / 70.5% | [spindle](results/m2/throughput-mac-cpu-spindle.json), [hf](results/m2/throughput-mac-cpu-hf-generate.json) |
| 4 | 30.19 (29.74 / 30.24) | 22.97 (22.89 / 22.98) | 1.31x (1.29 / 1.32) — Spindle wins | 8.4% / 21.7% | 28.0% / 60.8% | [spindle](results/m2/throughput-mac-cpu-spindle.json), [hf](results/m2/throughput-mac-cpu-hf-generate.json) |
| 8 | 44.05 (21.17 / 47.27) | 22.97 (22.89 / 22.98) | 1.92x (0.92 / 2.06) — Spindle wins | 8.3% / 17.2% | 26.6% / 60.0% | [spindle](results/m2/throughput-mac-cpu-spindle.json), [hf](results/m2/throughput-mac-cpu-hf-generate.json) |
| 16 | 49.72 (48.00 / 54.54) | 22.97 (22.89 / 22.98) | 2.16x (2.09 / 2.37) — Spindle wins | 8.2% / 12.0% | 26.1% / 44.7% | [spindle](results/m2/throughput-mac-cpu-spindle.json), [hf](results/m2/throughput-mac-cpu-hf-generate.json) |

**At concurrency 1 Spindle loses to HF generate (0.88x).** This was not profiled (the stop rule only calls for profiling if Spindle loses at every concurrency above 1); the likely cost is the plain-PyTorch gather-and-pad attention and per-step Python scheduling, which have no batch to amortise them at concurrency 1. At concurrency 8 one of the three runs was much slower than the other two (80.4 s vs 36.0 s and 38.6 s wall clock), which is why that row's minimum is below 1.0x; it is reported as measured, not re-run.

Commands (from the repo root, in this order, each in its own process):

```sh
uv run --project python/spindle_runner python bench/throughput_m2.py --engine hf
uv run --project python/spindle_runner python bench/throughput_m2.py --engine spindle
```

## Rented GPU ([named GPU])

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
