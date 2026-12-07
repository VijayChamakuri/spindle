# ADR 0007 — Triton paged decode and CUDA graphs

- Status: GPU results pending
- Date: 2026-12-07

Triton reads decode KV directly through the existing block tables. The kernel
maps query heads to KV groups and accumulates online softmax in FP32.
Prefill still uses the PyTorch paged path. Decode defaults to Triton on CUDA
and PyTorch on CPU. Set `SPINDLE_ATTENTION=torch` to select the reference.

CUDA graphs capture Triton decode lazily at batch sizes 1, 2, 4, 8, 16 and 32.
Zero-length padding cannot write KV, and only live logits are sampled. Batches
above 32 and `SPINDLE_CUDA_GRAPHS=0` use eager decode.

| Check | Maximum absolute difference |
| --- | --- |
| FP32 attention output | 1e-4 |
| FP16 attention output | 2e-2 |
| BF16 attention output | 2e-2 |
| Qwen 0.5B FP32 decode logprob | 1e-4 |
| Qwen 0.5B BF16 decode logprob | Report the measured maximum |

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
- A miss is a miss: no tuning round without my OK plus an ADR.
