# Spindle

Spindle is an LLM serving engine with a Rust continuous-batching scheduler and paged KV-cache allocator, a PyTorch and Triton model runner, and an OpenAI-compatible HTTP/SSE API.

## Results

- **Throughput:** 196.78 output tok/s (6.944x vs Hugging Face `generate` at 28.34 tok/s) at c8 on an NVIDIA A10 24 GB with `Qwen/Qwen2.5-7B-Instruct` bf16 (median of 3 measured runs after 1 warmup, 2048 output tokens/run; [`results/m9/compare-spindle-rust.json`](results/m9/compare-spindle-rust.json), [`compare-hf-generate.json`](results/m9/compare-hf-generate.json), [`comparison.json`](results/m9/comparison.json)).
- **Prefix cache:** shared-prefix TTFT p50 drops from 3613.59 ms (cache off) to 646.70 ms (cache on; 100.0% request hit, 98.3% token hit) at c16 on an NVIDIA A10 24 GB with `Qwen/Qwen2.5-7B-Instruct` bf16 (median of 3 runs; [`results/m9/extras-kv-prefix-chunk.json`](results/m9/extras-kv-prefix-chunk.json)).
- **Paged KV memory waste:** 9.4% mean waste with paged blocks vs 26.3% with contiguous allocation at c16 on an NVIDIA A10 24 GB with `Qwen/Qwen2.5-7B-Instruct` bf16 (3 runs; [`results/m9/extras-kv-prefix-chunk.json`](results/m9/extras-kv-prefix-chunk.json)).

Full tables, spreads, CPU runs, and raw JSON links live in [BENCHMARKS.md](BENCHMARKS.md).

## Install and run

Requires Rust (`rustup`) and [`uv`](https://docs.astral.sh/uv/). Clone at tag `v0.2.0` and run from source (no published package or container image; [v0.2.0 release notes](https://github.com/VijayChamakuri/spindle/releases/tag/v0.2.0)):

```sh
git clone --branch v0.2.0 https://github.com/VijayChamakuri/spindle.git
cd spindle
```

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

Omit `SPINDLE_PROVIDERS=local` to use the deterministic `spindle-fake` model with zero downloads. All local ports bind to `127.0.0.1` and can be overridden via `.env` (see [.env.example](.env.example)).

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

Implementation notes are in [docs/architecture.md](docs/architecture.md).

## How it works

- **Scheduling and batching:** continuous batching with FIFO admission and bounded queues, and decode-first chunked prefill under a configurable token budget ([ADR 0004](docs/adr/0004-m2-batching-and-block-kv.md), [ADR 0006](docs/adr/0006-m4-rust-scheduler-worker.md), [ADR 0008](docs/adr/0008-m6-prefix-cache-and-preemption.md)).
- **Paged KV and prefix cache:** a Rust paged KV block allocator with proptest and loom checks, and a radix-tree prefix cache with LRU idle-leaf eviction ([ADR 0004](docs/adr/0004-m2-batching-and-block-kv.md), [ADR 0006](docs/adr/0006-m4-rust-scheduler-worker.md), [ADR 0008](docs/adr/0008-m6-prefix-cache-and-preemption.md)).
- **Preemption and cancellation:** recompute preemption, client-disconnect cancellation, and graceful `SIGTERM` drain with HTTP 503 during drain ([ADR 0008](docs/adr/0008-m6-prefix-cache-and-preemption.md), [ADR 0010](docs/adr/0010-m8-lora-tools-fuzz.md)).
- **Decoding:** temperature, top-p, and seeded sampling with a per-request generator; greedy speculative decoding (`ngram` and `draft`, K=4) with KV rollback; weight-only `int8` (per-channel) and `int4` (group-128) quantization; JSON-schema constrained decoding via lazy per-state vocab masks ([ADR 0013](docs/adr/0013-m10-sampling.md), [ADR 0009](docs/adr/0009-m7-speculative-quant-constrained.md)).
- **API:** OpenAI tool calling (`auto`, `none`, `required`, named), streaming and non-streaming; embeddings (`POST /v1/embeddings`, L2-normalized mean-pooled hidden states); multi-LoRA hot swap (`POST /v1/adapters`, `DELETE /v1/adapters/NAME`) with adapter-isolated prefix caching; seeded `proptest` API fuzzing ([ADR 0010](docs/adr/0010-m8-lora-tools-fuzz.md)).
- **Kernels and CUDA graphs:** a Triton paged-attention decode kernel and CUDA graphs for batched decode on Ampere+ GPUs, plus a regression gate (`scripts/bench_gate.py`) and an unattended GPU comparison harness ([ADR 0007](docs/adr/0007-triton-paged-decode.md), [ADR 0011](docs/adr/0011-m9-gpu-comparison-and-gate.md), [ADR 0012](docs/adr/0012-m9b-a10-comparison.md)).

## Reproduce

Run from the repository root; each command writes the result JSON linked from [BENCHMARKS.md](BENCHMARKS.md).

```sh
uv run --project python/spindle_runner python bench/golden.py
bash scripts/gpu_m9.sh
uv run --project python/spindle_runner python bench/m10.py
uv run --project python/spindle_runner python scripts/bench_gate.py
```

The greedy golden check, the sampling benchmark, and the regression gate run on CPU. `scripts/gpu_m9.sh` needs an NVIDIA GPU and regenerates the throughput, prefix-cache, and KV-waste numbers.

## Docs

- [BENCHMARKS.md](BENCHMARKS.md)
- [docs/architecture.md](docs/architecture.md)
- [Architecture decision records](docs/adr/)
- [CHANGELOG.md](CHANGELOG.md)
- Release notes: [v0.1.0](docs/release-notes-v0.1.0.md), [v0.2.0](docs/release-notes-v0.2.0.md)
- [CONTRIBUTING.md](CONTRIBUTING.md)

## License

MIT. See [LICENSE](LICENSE).
