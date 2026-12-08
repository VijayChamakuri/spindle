# Spindle v0.1.0

Spindle v0.1.0 is the initial release of a from-scratch LLM serving engine combining a Rust continuous-batching scheduler and paged KV-cache allocator with a PyTorch and Triton model runner and an OpenAI-compatible HTTP/SSE API. Every benchmark number below is backed by committed JSON in `results/`, with losses published alongside wins.

## Headline results

| Benchmark | Result | Hardware, model, precision, commit | Details |
| --- | --- | --- | --- |
| Four-engine throughput (c1 / c8 / c16 / c32) | `29.82 / 196.78 / 340.45 / 526.51` tok/s (`6.944x` HF at c8; `0.974x` to `0.638x` vLLM) | NVIDIA A10 24 GB, Qwen2.5-7B-Instruct, bf16, `7dd46c6` | [BENCHMARKS.md](../BENCHMARKS.md#m9-gpu-nvidia-a10-24-gb) |
| Prefix cache (c16 shared prefix) | TTFT p50 `3613.59 -> 646.70` ms (`100.0%` req / `98.3%` tok hit) | NVIDIA A10 24 GB, Qwen2.5-7B-Instruct, bf16, `7dd46c6` | [BENCHMARKS.md](../BENCHMARKS.md#spindle-7b-extras) |
| Paged KV memory waste (c16) | `9.4%` paged vs `26.3%` contiguous | NVIDIA A10 24 GB, Qwen2.5-7B-Instruct, bf16, `7dd46c6` | [BENCHMARKS.md](../BENCHMARKS.md#spindle-7b-extras) |
| Greedy golden (0.5B) | `20/20` prompts (`861/861` tokens) vs HF reference | NVIDIA A10 24 GB, Qwen2.5-0.5B-Instruct, fp32, `7dd46c6` | [BENCHMARKS.md](../BENCHMARKS.md#m9-gpu-nvidia-a10-24-gb) |
| Multi-LoRA hot swap & API fuzzing | `0` dropped requests at c8 (`3.14 / 1.28` ms load/unload); `20,000` fuzz iterations, `0` crashes | Mac CPU (Apple M2), Qwen2.5-0.5B-Instruct fp32 / `spindle-fake`, `47bf1cf` | [BENCHMARKS.md](../BENCHMARKS.md#m8-mac-mac-cpu-apple-m2-float32) |

See [BENCHMARKS.md](../BENCHMARKS.md) for full concurrency sweeps, latency spreads, kernel grids, and reproduction commands, and [CHANGELOG.md](../CHANGELOG.md) for the full feature summary.

## Known limits

- **Throughput vs vLLM (A10 24 GB, 7B bf16, `7dd46c6`):** Spindle Rust trailed vLLM at every concurrency (`0.974x` c1, `0.864x` c8, `0.781x` c16, `0.638x` c32).
- **7B bf16 golden (`7dd46c6`):** Matched `14/20` prompts (`662/834` tokens, `79.38%`) against HF BF16 on A10 (and `14/20` on M5 A6000); 0.5B fp32 passed `20/20`.
- **Triton paged decode (A10 24 GB, `7dd46c6`):** Slower than PyTorch SDPA flash in `12/12` cases and slower than FlashInfer in `11/12` cases (faster only at batch 1, context 512: `0.0269` vs `0.0287` ms).
- **M9 profiler SVGs (`7dd46c6`):** `worker-pyspy.svg` and `gateway-flamegraph.svg` were not written (`null`); `torch.profiler` top-20 CUDA kernels were captured.
- **Earlier milestone misses:** M4 Mac CPU and M5 A6000 Rust gateway missed `0.95x` standalone Python at several concurrencies; M6 Mac FP32 chunked-prefill extend logit error (`8.04e-4` at chunk 1) exceeded `1e-4`; `ngram` speculative lost at c1 on Mac (`0.962x`) and c8 on A10 (`0.975x`); M9 `convert-gguf` overlapped on CPU with `extras-kv-prefix-chunk`.
- **Scope:** Qwen2 models only; greedy decoding only (`temperature=0`, `top_p=1`); no CPU KV swap (preemption recomputes); multi-LoRA requires `SPINDLE_SPECULATIVE=off` and `SPINDLE_WEIGHTS=fp32`.
