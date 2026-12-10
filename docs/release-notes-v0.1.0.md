# Spindle v0.1.0

Spindle v0.1.0 is the initial release of a from-scratch LLM serving engine combining a Rust continuous-batching scheduler and paged KV-cache allocator with a PyTorch and Triton model runner and an OpenAI-compatible HTTP/SSE API. Every benchmark number below is backed by committed JSON in `results/`.

## Headline results

| Benchmark | Result | Hardware, model, precision, commit | Details |
| --- | --- | --- | --- |
| Throughput (c1 / c8 / c16 / c32) | `29.82 / 196.78 / 340.45 / 526.51` tok/s (`6.944x` HF at c8) | NVIDIA A10 24 GB, Qwen2.5-7B-Instruct, bf16, `7dd46c6` | [BENCHMARKS.md](../BENCHMARKS.md#m9-gpu-nvidia-a10-24-gb) |
| Prefix cache (c16 shared prefix) | TTFT p50 `3613.59 -> 646.70` ms (`100.0%` req / `98.3%` tok hit) | NVIDIA A10 24 GB, Qwen2.5-7B-Instruct, bf16, `7dd46c6` | [BENCHMARKS.md](../BENCHMARKS.md#spindle-7b-extras) |
| Paged KV memory waste (c16) | `9.4%` paged vs `26.3%` contiguous | NVIDIA A10 24 GB, Qwen2.5-7B-Instruct, bf16, `7dd46c6` | [BENCHMARKS.md](../BENCHMARKS.md#spindle-7b-extras) |
| Greedy golden (0.5B) | `20/20` prompts (`861/861` tokens) vs HF reference | NVIDIA A10 24 GB, Qwen2.5-0.5B-Instruct, fp32, `7dd46c6` | [BENCHMARKS.md](../BENCHMARKS.md#m9-gpu-nvidia-a10-24-gb) |
| Multi-LoRA hot swap & API fuzzing | `0` dropped requests at c8 (`3.14 / 1.28` ms load/unload); `20,000` fuzz iterations, `0` crashes | Mac CPU (Apple M2), Qwen2.5-0.5B-Instruct fp32 / `spindle-fake`, `47bf1cf` | [BENCHMARKS.md](../BENCHMARKS.md#m8-mac-mac-cpu-apple-m2-float32) |

See [BENCHMARKS.md](../BENCHMARKS.md) for full concurrency sweeps, latency spreads, and reproduction commands, and [CHANGELOG.md](../CHANGELOG.md) for the full feature summary.
