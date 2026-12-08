# Spindle

Spindle is a from-scratch LLM serving engine built with a Rust continuous-batching scheduler and paged KV-cache allocator, a PyTorch and Triton model runner, and an OpenAI-compatible HTTP/SSE API. It is benchmarked honestly against Hugging Face `generate`, vLLM, and llama.cpp on the same GPU and frozen prompts, publishing losses next to wins alongside raw JSON results and reproduction commands.

## Results

Full tables, spreads, and raw JSON links live in [BENCHMARKS.md](BENCHMARKS.md).

| Benchmark | Result | Hardware, model, precision, commit | Details |
| --- | --- | --- | --- |
| Four-engine throughput (c1 / c8 / c16 / c32) | `29.82 / 196.78 / 340.45 / 526.51` tok/s (`6.944x` HF at c8; `0.974x` to `0.638x` vLLM) | NVIDIA A10 24 GB, Qwen2.5-7B-Instruct, bf16, `7dd46c6` | [M9 GPU](BENCHMARKS.md#m9-gpu-nvidia-a10-24-gb) |
| Prefix cache (c16 shared prefix) | TTFT p50 `3613.59 -> 646.70` ms (`100.0%` req / `98.3%` tok hit) | NVIDIA A10 24 GB, Qwen2.5-7B-Instruct, bf16, `7dd46c6` | [M9 extras](BENCHMARKS.md#spindle-7b-extras) |
| Paged KV memory waste (c16) | `9.4%` paged vs `26.3%` contiguous | NVIDIA A10 24 GB, Qwen2.5-7B-Instruct, bf16, `7dd46c6` | [M9 extras](BENCHMARKS.md#spindle-7b-extras) |
| Greedy golden (0.5B) | `20/20` prompts (`861/861` tokens) vs HF reference | NVIDIA A10 24 GB, Qwen2.5-0.5B-Instruct, fp32, `7dd46c6` | [M9 goldens](BENCHMARKS.md#m9-gpu-nvidia-a10-24-gb) |
| Sampling vs greedy (c8) | `0.647x` (`26.73` vs `41.33` tok/s, temperature 0.7, top_p 0.9), missed `0.90x` | Mac CPU (Apple M2), Qwen2.5-0.5B-Instruct, fp32, `0cba6c0` | [M10 Mac](BENCHMARKS.md#m10-mac-sampling-mac-cpu-apple-m2-float32) |
| Multi-LoRA hot swap & API fuzzing | `0` dropped requests at c8 (`3.14 / 1.28` ms load/unload); `20,000` fuzz iterations, `0` crashes | Mac CPU (Apple M2), Qwen2.5-0.5B-Instruct fp32 / `spindle-fake`, `47bf1cf` | [M8 Mac](BENCHMARKS.md#m8-mac-mac-cpu-apple-m2-float32) |

## Architecture

```mermaid
flowchart LR
    client["Client<br/>OpenAI SDK"]
    gw["HTTP gateway<br/>Rust, axum, SSE"]
    tok["Tokenizer<br/>plus grammar masks"]
    sched["Scheduler<br/>Rust: batching, preemption"]
    kv["KV block manager<br/>Rust: paging, radix cache"]
    run["Model runner<br/>PyTorch, CUDA graphs"]
    kern["Triton kernels<br/>paged attention"]
    samp["Sampler<br/>logits processors, spec decode"]
    prom["Prometheus + Grafana<br/>latency, KV usage"]
    bench["Benchmark harness<br/>traces, JSON results"]

    client --> gw
    gw --> tok
    tok --> sched
    sched -->|alloc / free| kv
    sched -->|batch| run
    run --> kern
    run --> samp
    samp -->|"tokens (SSE)"| gw
    sched --> prom
    bench -->|load| gw
```

### Request flow

1. **Request in:** validate request parameters, tokenize the chat prompt, and compile any JSON-schema or tool grammar.
2. **Admit:** check free KV blocks, reuse any matching radix-tree prefix, or place the request in the waiting queue.
3. **Batch:** combine prefill chunks and active decode tokens under the step token budget.
4. **Forward:** execute one model step (CUDA graph for decode), reading paged KV through block tables in Triton.
5. **Sample and stream:** apply temperature, top-p, grammar masks, and draft verification, then stream tokens over SSE.
6. **Free or preempt:** release finished request blocks, or preempt and recompute the newest admission under memory pressure.

Implementation notes:
- Tokenization, grammar-mask compilation, and sampling run in the separate Python worker (`127.0.0.1:8802`); the Rust gateway (`127.0.0.1:8801`) calls it over loopback HTTP (`POST /prepare`, `POST /step`) and streams SSE from the returned deltas.
- `temperature` 0 or omitted is greedy; sampled requests skip speculative drafting, which supports both `ngram` and `draft` (`DraftModelDrafter`), with published benchmarks using `ngram` (K=4).
- Prefill uses PyTorch gather-and-pad attention while Triton paged decode and CUDA graphs accelerate CUDA decode only; preemption recomputes evicted sequences and CPU KV swap is not implemented.

## What's inside

- Continuous batching with FIFO admission and bounded queues ([ADR 0004](docs/adr/0004-m2-batching-and-block-kv.md), [ADR 0006](docs/adr/0006-m4-rust-scheduler-worker.md))
- Paged KV block allocator in Rust with proptest and loom checks ([ADR 0004](docs/adr/0004-m2-batching-and-block-kv.md), [ADR 0006](docs/adr/0006-m4-rust-scheduler-worker.md))
- Radix-tree prefix cache with LRU idle-leaf eviction ([ADR 0008](docs/adr/0008-m6-prefix-cache-and-preemption.md))
- Decode-first chunked prefill under a configurable token budget ([ADR 0008](docs/adr/0008-m6-prefix-cache-and-preemption.md))
- Recompute preemption and client-disconnect cancellation ([ADR 0008](docs/adr/0008-m6-prefix-cache-and-preemption.md))
- Temperature, top-p, and seeded sampling with a per-request generator ([ADR 0013](docs/adr/0013-m10-sampling.md))
- Greedy speculative decoding (`ngram` and `draft`, K=4) with KV rollback ([ADR 0009](docs/adr/0009-m7-speculative-quant-constrained.md))
- Weight-only `int8` (per-channel) and `int4` (group-128) quantization ([ADR 0009](docs/adr/0009-m7-speculative-quant-constrained.md))
- JSON-schema constrained decoding via lazy per-state vocab masks ([ADR 0009](docs/adr/0009-m7-speculative-quant-constrained.md))
- Multi-LoRA hot swap (`POST /v1/adapters`, `DELETE /v1/adapters/NAME`) with adapter-isolated prefix caching ([ADR 0010](docs/adr/0010-m8-lora-tools-fuzz.md))
- OpenAI tool calling (`auto`, `none`, `required`, named), streaming and non-streaming ([ADR 0010](docs/adr/0010-m8-lora-tools-fuzz.md))
- Embeddings (`POST /v1/embeddings`), L2-normalized mean-pooled hidden states ([ADR 0010](docs/adr/0010-m8-lora-tools-fuzz.md))
- CUDA graphs for batched decode on Ampere+ GPUs ([ADR 0007](docs/adr/0007-triton-paged-decode.md))
- Triton paged-attention decode kernel ([ADR 0007](docs/adr/0007-triton-paged-decode.md))
- Regression gate (`scripts/bench_gate.py`) and unattended GPU comparison harness ([ADR 0011](docs/adr/0011-m9-gpu-comparison-and-gate.md), [ADR 0012](docs/adr/0012-m9b-a10-comparison.md))
- Graceful `SIGTERM` drain (HTTP 503 during drain) and seeded `proptest` API fuzzing ([ADR 0010](docs/adr/0010-m8-lora-tools-fuzz.md))

## Quick start

Requires Rust (`rustup`) and [`uv`](https://docs.astral.sh/uv/). Serving `Qwen/Qwen2.5-0.5B-Instruct` on CPU downloads ~1 GB once into `~/.cache/huggingface/hub`.

Start the Python worker (terminal 1):

```sh
SPINDLE_PROVIDERS=local SPINDLE_RUNNER_MODE=worker uv run --project python/spindle_runner python -m spindle_runner.server
```

Start the Rust gateway (terminal 2):

```sh
cargo run --release --locked -p spindle-server
```

Send a chat completion request (terminal 3):

```sh
curl -fsS http://127.0.0.1:8801/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":16}'
```

Omit `SPINDLE_PROVIDERS=local` to use the deterministic `spindle-fake` model with zero downloads. All local ports (`8801`, `8802`, `8803`, `9092`, `3400`) bind to `127.0.0.1` and can be overridden via `.env` (see [.env.example](.env.example)).

## Limits

- **Throughput vs vLLM (A10 24 GB, 7B bf16, `7dd46c6`):** Spindle Rust was slower than vLLM at every concurrency (`0.974x` c1, `0.864x` c8, `0.781x` c16, `0.638x` c32).
- **7B bf16 golden (`7dd46c6`):** Matched `14/20` prompts (`662/834` tokens, `79.38%`) against HF BF16 on A10 (and `14/20` on M5 A6000); 0.5B fp32 passed `20/20`.
- **Triton decode kernel (A10 24 GB, `7dd46c6`):** Slower than PyTorch SDPA flash in `12/12` cases and slower than FlashInfer in `11/12` cases (faster only at batch 1, context 512: `0.0269` vs `0.0287` ms). On M5 A6000 it lost `11/12` cases vs SDPA and FlashInfer could not run without `ninja`.
- **M9 flamegraphs (`7dd46c6`):** `worker-pyspy.svg` and `gateway-flamegraph.svg` were not written (`null`); only `torch.profiler` top-20 CUDA kernels were captured.
- **Other recorded misses:** Rust gateway missed the `0.95x` standalone-Python floor on M4 Mac CPU (c8 `0.815x`, c16 `0.911x`) and M5 A6000 (c1–c16 `0.926x`–`0.941x`); M6 Mac FP32 chunked-prefill extend logit error (`8.04e-4` at chunk 1) exceeded its `1e-4` limit; `ngram` speculative lost at c1 on Mac (`0.962x`) and c8 on A10 (`0.975x`); M9 `convert-gguf` overlapped on CPU with `extras-kv-prefix-chunk`.
- **Sampling (Mac CPU, 0.5B fp32, `0cba6c0`):** c8 sampled throughput was `0.647x` greedy, missing the `0.90x` target; sampled requests get no speculative draft; standalone mode stays greedy.
- **Feature scope:** Qwen2 models only; no CPU KV swap (preemption recomputes); multi-LoRA requires `SPINDLE_SPECULATIVE=off` and `SPINDLE_WEIGHTS=fp32`.

## License

MIT. See [LICENSE](LICENSE) and [CHANGELOG.md](CHANGELOG.md).
