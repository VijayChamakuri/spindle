# Benchmarks

Only the Correctness row has a number so far, backed by committed JSON in results/. Every other cell is a placeholder until a committed JSON file in results/ backs it. From M3 this file is generated from results/.

Definitions for every metric are in [ADR 0002](docs/adr/0002-measurement-definitions.md); the result file schema is in [results/README.md](results/README.md). Mac and GPU numbers live in separate tables and are never compared.

## Correctness

| Check | Prompts | Result | Source |
| --- | --- | --- | --- |
| Greedy token match vs Hugging Face (Qwen/Qwen2.5-0.5B-Instruct @ `7ae5576`, float32, Mac CPU (Apple M2), max 64 new tokens) | 20 | 100% (20/20 prompts, 861 tokens compared) | [results/m1/golden-mac-cpu.json](results/m1/golden-mac-cpu.json) |

Command (from the repo root): `uv run --project python/spindle_runner python bench/golden.py`. Prompts: [bench/prompts/golden_v1.jsonl](bench/prompts/golden_v1.jsonl). Per-prompt token ids: [results/m1/golden-mac-cpu-samples.json](results/m1/golden-mac-cpu-samples.json). Greedy decoding is deterministic, so this is a single run.

## Mac baseline ([CPU or MPS])

| Metric | Concurrency | Spindle | HF generate | Ratio | Source |
| --- | --- | --- | --- | --- | --- |
| Throughput (tokens/s) | [N] | [X] | [X] | [X]x | [results JSON] |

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
