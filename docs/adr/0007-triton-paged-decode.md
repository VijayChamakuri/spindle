# ADR 0007 — Triton paged decode and CUDA graphs

- Status: Accepted. GPU throughput stop rule missed.
- Date: 2026-12-07

Triton reads decode KV directly through the existing block tables. The kernel
maps query heads to KV groups and accumulates online softmax in FP32.
Prefill still uses the PyTorch paged path. Decode defaults to Triton on CUDA
and PyTorch on CPU. Set `SPINDLE_ATTENTION=torch` to select the reference.

CUDA graphs capture Triton decode lazily at batch sizes 1, 2, 4, 8, 16 and 32.
Zero-length padding cannot write KV, and only live logits are sampled. Batches
above 32 and `SPINDLE_CUDA_GRAPHS=0` use eager decode.

| Check | Maximum absolute difference allowed | A6000 measured maximum |
| --- | --- | --- |
| FP32 attention output | 1e-4 | 1.54972e-06 |
| FP16 attention output | 2e-2 | 0.001953125 |
| BF16 attention output | 2e-2 | 0.0078125 |
| Qwen 0.5B FP32 decode logprob | 1e-4 | 1.52587890625e-05 |
| Qwen 0.5B BF16 decode logprob | Report the measured maximum | 0.1405048370361328 |

All 108 CUDA attention grid cases passed. [Correctness JSON](../../results/m5/kernel-correctness-gpu.json)

The Mac uses CPU Torch. Linux CI adds the pinned Triton interpreter while
keeping CPU Torch. The GPU script installs CUDA Torch and Triton from
[`requirements-gpu.txt`](../../python/spindle_runner/requirements-gpu.txt).
Use an Ampere or newer NVIDIA GPU and a driver compatible with CUDA 13.2.
[PyTorch CUDA support matrix](https://github.com/pytorch/pytorch/blob/v2.15.0/RELEASE.md)

Run `bash scripts/gpu_m5.sh` from a fresh clone. The script uses one Hugging
Face cache, resolves the 7B revision on the box, and archives results within
the 120-minute budget. The HTTP sweep uses two warmup rounds per concurrency
and five measured runs. Each warmup round sends up to one request per client.
The optional FlashInfer result records the install or runtime error when unavailable.

## Stop rule

- Kernel within tolerance for every grid case on CUDA.
- 0.5B fp32 GPU golden 20/20 and 861 tokens.
- spindle-rust at least 0.95x spindle-python throughput at every concurrency on GPU.
- Kernel speed vs SDPA and vs FlashInfer published win or lose.
- A miss is a miss: no post-hoc tuning round without a separate ADR.

## A6000 outcome

- **Pass.** CUDA attention and FP32 decode logprobs met their tolerances. [Correctness JSON](../../results/m5/kernel-correctness-gpu.json)
- **Pass.** The 0.5B FP32 golden matched all 20 prompts and 861 tokens. The 7B BF16 run matched 14 of 20 prompts and 608 of 862 token positions. [0.5B golden](../../results/m5/golden-gpu-0.5b-fp32.json) · [7B golden](../../results/m5/golden-gpu-7b-bf16.json)
- **Miss.** Rust reached 0.92617x, 0.93157x, 0.92982x, 0.94109x, and 0.95798x standalone Python throughput at concurrency 1, 4, 8, 16, and 32 respectively. Only concurrency 32 met the 0.95x threshold. [Stop-rule JSON](../../results/m5/stop-rule.json)
- **Published.** Triton won one case against SDPA and lost eleven. FlashInfer installed successfully, then could not run because `ninja` was unavailable. [Kernel benchmark JSON](../../results/m5/kernel-bench-gpu.json)

The published results are from the original `bash scripts/gpu_m5.sh` run. [Benchmark tables](../../BENCHMARKS.md#m5-gpu-nvidia-rtx-a6000)
