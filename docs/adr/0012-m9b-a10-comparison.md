# ADR 0012 — M9b NVIDIA A10 comparison and harness fixes

## Context

[ADR 0011](0011-m9-gpu-comparison-and-gate.md) planned the M9b run on a rented NVIDIA RTX A6000. At launch time Lambda had no A6000 capacity available, so M9b ran on a single `NVIDIA A10` 24 GB (`23028 MiB`, driver `580.105.08`, CUDA `13.2`) at clean commit `7dd46c6`. These A10 numbers are not comparable to the M5 A6000 section in [BENCHMARKS.md](../../BENCHMARKS.md#m5-gpu-nvidia-rtx-a6000).

## Manual reruns on the A10

The unattended harness finished in `44.74` minutes ([summary.json](../../results/m9/summary.json)), with four stages failing because of two harness bugs (`build-llamacpp`, `convert-gguf`, `compare-vllm`, `compare-llamacpp`). On the same A10 instance, `llama-server` was rebuilt for `sm_80` (which runs on A10 compute capability 8.6), and `convert-gguf`, `compare-vllm`, `compare-llamacpp`, and `summarize-compare` were rerun with the real 7B checkpoint path. During the rerun, `convert-gguf` overlapped on CPU with `extras-kv-prefix-chunk`, and a manual `compare-vllm` was started and stopped during the extras stages (`nvidia-smi` afterwards showed only the Spindle worker). All rerun provenance is recorded in [manual-rerun.json](../../results/m9/manual-rerun.json); the rental cost was not recorded because the A10 invoice was not issued at publish time, and `summary.json` is left untouched as the raw record of the initial pass.

## Harness bug fixes

1. **Checkpoint path mismatch (`bench/m9_run.py`).** `download-7b` wrote `results/m9/checkpoint-7b.json` while `m9_run.py` read `results/m9/download-7b.json`, falling back to `"CHECKPOINT_7B"`. The step now uses `"checkpoint-7b"` and fails if no checkpoint path is produced.
2. **Unbounded CUDA architecture build (`bench/m9_run.py`).** `build-llamacpp` omitted `-DCMAKE_CUDA_ARCHITECTURES` and timed out at 720 s building all architectures. The harness now queries `nvidia-smi --query-gpu=compute_cap --format=csv,noheader`, converts `8.6` to `86`, and passes `-DCMAKE_CUDA_ARCHITECTURES=CUDA_ARCH`.
3. **Hardcoded GPU rate (`bench/m9_run.py`).** Removed `HOURLY_USD = 1.09`. Real runs now require `SPINDLE_GPU_HOURLY_USD` in the environment; `--dry-run` works without it.
4. **Silent profiler failure (`bench/m9.py`).** `profile-spindle` did not check `py-spy` or `flamegraph` exit codes and wrote `status: ok` with `worker_svg: null` and `gateway_svg: null`. It now checks both exit codes and non-empty SVG files, writing `status: failed` with the exit code and stderr tail on failure.

## Headline A10 results

- **Goldens:** 0.5B FP32 passed `20/20` prompts (`861/861` tokens, [golden-gpu-0.5b-fp32.json](../../results/m9/golden-gpu-0.5b-fp32.json)). 7B BF16 missed at `14/20` prompts (`662/834` tokens, `79.38%`, [golden-gpu-7b-bf16.json](../../results/m9/golden-gpu-7b-bf16.json)).
- **Four-engine 7B BF16 comparison** ([comparison.json](../../results/m9/comparison.json), prompt lengths matched across all engines):
  - **Spindle Rust** ([compare-spindle-rust.json](../../results/m9/compare-spindle-rust.json)): `29.82` tok/s at c1 (`1.042x` HF, `0.974x` vLLM), `196.78` at c8 (`6.944x` HF, `0.864x` vLLM), `340.45` at c16 (`0.781x` vLLM), `526.51` at c32 (`0.638x` vLLM). **Miss:** slower than vLLM at every concurrency.
  - **vLLM** ([compare-vllm.json](../../results/m9/compare-vllm.json)): `30.61` (c1), `227.72` (c8), `435.72` (c16), `825.76` (c32) tok/s.
  - **llama.cpp** ([compare-llamacpp.json](../../results/m9/compare-llamacpp.json)): `33.03` (c1, `1.079x` vLLM), `84.78` (c8, `84.74 / 90.42`), `137.34` (c16, `137.33 / 187.12`), `384.71` (c32) tok/s.
  - **HF generate** ([compare-hf-generate.json](../../results/m9/compare-hf-generate.json)): `28.63` (c1), `28.34` (c8) tok/s.
- **Spindle 7B extras** ([extras-kv-prefix-chunk.json](../../results/m9/extras-kv-prefix-chunk.json), [extras-speculative.json](../../results/m9/extras-speculative.json)): paged KV mean waste `9.4%` vs `26.3%` contiguous; prefix cache hit `100.0%` req / `98.3%` tok, cutting c16 TTFT p50 from `3613.59` ms to `646.70` ms; chunked prefill c16 (CPU overlapped with `convert-gguf`) `288.19` tok/s / `79.43` ms ITL p99 vs `284.08` / `82.56` ms; `ngram` K=4 speculative `1.066x` at c1 (`31.5%` accept) and `0.975x` **Loss** at c8 (`31.7%` accept).
- **Decode kernel grid** ([kernel-bench-gpu.json](../../results/m9/kernel-bench-gpu.json)): **Miss.** Triton paged decode was slower than SDPA flash in `12/12` cases and slower than FlashInfer in `11/12` cases (faster only at batch 1, context 512: `0.0269` ms vs `0.0287` ms).
- **Profiler** ([profile-spindle.json](../../results/m9/profile-spindle.json), [cuda-kernels-top20.json](../../results/m9/profile/cuda-kernels-top20.json)): **Miss.** Neither `worker-pyspy.svg` nor `gateway-flamegraph.svg` was written; `torch.profiler` captured the top-20 CUDA kernels (`aten::mm` `144.6` ms across 565 calls; Triton `_decode` `1.70` ms across 140 calls).
- **Regression gate:** `results/baseline/m9/compare-spindle-rust.json` is seeded from this A10 run and applies to an NVIDIA A10 24 GB only.
