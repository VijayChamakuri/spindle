# Spindle

Spindle is an LLM serving engine with a Rust continuous-batching scheduler and paged KV-cache allocator, a PyTorch and Triton model runner, and an OpenAI-compatible HTTP/SSE API. On an NVIDIA A10 with Qwen2.5-7B-Instruct in bf16 it serves 6.944x the throughput of Hugging Face `generate` at c8, its prefix cache cuts shared-prefix TTFT p50 from 3613.59 to 646.70 ms, and paged KV wastes 9.4% of memory against 26.3% for contiguous allocation. It is still slower than vLLM at every concurrency (0.974x to 0.638x), and those losses are published next to the wins in [BENCHMARKS.md](BENCHMARKS.md).

## Install

```sh
git clone --branch v0.2.0 https://github.com/VijayChamakuri/spindle.git
cd spindle
```

Release notes: [v0.2.0 on GitHub](https://github.com/VijayChamakuri/spindle/releases/tag/v0.2.0). There is no published package or container image; run from source as in [Quick start](#quick-start).

## Results

Full tables, spreads, and raw JSON links live in [BENCHMARKS.md](BENCHMARKS.md).

| Measure | Result | Setup | Source |
| --- | --- | --- | --- |
| Four-engine throughput (c1 / c8 / c16 / c32) | 29.82 / 196.78 / 340.45 / 526.51 tok/s (6.944x HF at c8; 0.974x to 0.638x vLLM) | NVIDIA A10 24 GB, Qwen2.5-7B-Instruct, bf16 | [BENCHMARKS.md at 7dd46c6](BENCHMARKS.md#m9-gpu-nvidia-a10-24-gb) |
| Prefix cache (c16 shared prefix) | TTFT p50 3613.59 -> 646.70 ms (100.0% req / 98.3% tok hit) | NVIDIA A10 24 GB, Qwen2.5-7B-Instruct, bf16 | [BENCHMARKS.md at 7dd46c6](BENCHMARKS.md#spindle-7b-extras) |
| Paged KV memory waste (c16) | 9.4% paged vs 26.3% contiguous | NVIDIA A10 24 GB, Qwen2.5-7B-Instruct, bf16 | [BENCHMARKS.md at 7dd46c6](BENCHMARKS.md#spindle-7b-extras) |
| Greedy golden (0.5B) | 20/20 prompts (861/861 tokens) vs HF reference | NVIDIA A10 24 GB, Qwen2.5-0.5B-Instruct, fp32 | [BENCHMARKS.md at 7dd46c6](BENCHMARKS.md#m9-gpu-nvidia-a10-24-gb) |
| Sampling vs greedy (c8) | 0.647x (26.73 vs 41.33 tok/s, temperature 0.7, top_p 0.9), missed 0.90x | Mac CPU (Apple M2), Qwen2.5-0.5B-Instruct, fp32 | [BENCHMARKS.md at 0cba6c0](BENCHMARKS.md#m10-mac-sampling-mac-cpu-apple-m2-float32) |
| Multi-LoRA hot swap and API fuzzing | 0 dropped requests at c8 (3.14 / 1.28 ms load/unload); 20,000 fuzz iterations, 0 crashes | Mac CPU (Apple M2), Qwen2.5-0.5B-Instruct fp32 / spindle-fake | [BENCHMARKS.md at 47bf1cf](BENCHMARKS.md#m8-mac-mac-cpu-apple-m2-float32) |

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

## Reproduce

Run from the repository root; each command writes the result JSON linked from [BENCHMARKS.md](BENCHMARKS.md).

```sh
uv run --project python/spindle_runner python bench/golden.py
bash scripts/gpu_m9.sh
uv run --project python/spindle_runner python bench/m10.py
uv run --project python/spindle_runner python scripts/bench_gate.py
```

The greedy golden check, the sampling benchmark, and the regression gate run on CPU. `scripts/gpu_m9.sh` needs an NVIDIA GPU and regenerates the four-engine throughput, prefix-cache, and KV-waste numbers.

## Status

| Milestone | What it added | Result file |
| --- | --- | --- |
| M0 | Stack, local ports, repo layout, gateway stub with `/healthz` and `/metrics` | None |
| M1 | Hand-written PyTorch Qwen2 reference model with a 20/20 greedy golden | [golden-mac-cpu.json](results/m1/golden-mac-cpu.json) |
| M2 | Continuous batching and fixed-size block KV allocation | [throughput-mac-cpu-spindle.json](results/m2/throughput-mac-cpu-spindle.json) |
| M3 | SSE streaming, Prometheus metrics, and the latency harness | [latency-mac-cpu-spindle.json](results/m3/latency-mac-cpu-spindle.json) |
| M4 | Rust scheduler and gateway with the Python worker over loopback HTTP | [latency-mac-cpu-spindle-rust.json](results/m4/latency-mac-cpu-spindle-rust.json) |
| M5 | Triton paged decode kernel and CUDA graphs on an RTX A6000 | [stop-rule.json](results/m5/stop-rule.json) |
| M6 | Radix prefix cache, chunked prefill, recompute preemption, cancellation | [prefix-cache.json](results/m6/prefix-cache.json) |
| M7 | Speculative decoding, weight-only quantization, constrained decoding | [speculative.json](results/m7/speculative.json) |
| M8 | Multi-LoRA hot swap, tool calling, embeddings, API fuzzing, graceful drain | [lora.json](results/m8/lora.json) |
| M9 | Four-engine A10 comparison and the regression gate; released as v0.1.0 | [summary.json](results/m9/summary.json) |
| M10 | Temperature, top-p, and seeded sampling; released as v0.2.0 | [sampling-mac.json](results/m10/sampling-mac.json) |

## Limits

- **Throughput:** slower than vLLM at every concurrency on the A10 with 7B bf16 (0.974x c1, 0.864x c8, 0.781x c16, 0.638x c32).
- **7B bf16 golden:** 14/20 prompts (662/834 tokens, 79.38%) match HF bf16 on the A10; the 0.5B fp32 golden passes 20/20.
- **Triton decode kernel:** slower than PyTorch SDPA flash in 12/12 cases and than FlashInfer in 11/12 cases on the A10.
- **Sampling:** sampled c8 throughput is 0.647x greedy on Mac CPU against a 0.90x target, and sampled requests get no speculative draft.
- **Gateway overhead:** the Rust gateway stays below the 0.95x standalone-Python floor on Mac CPU (c8 0.815x, c16 0.911x) and on an RTX A6000 (c1 to c16 0.926x to 0.941x).
- **Scope:** Qwen2 models only; no CPU KV swap (preemption recomputes); multi-LoRA needs `SPINDLE_WEIGHTS=fp32` and `SPINDLE_SPECULATIVE=off`.

Other measured misses are listed under [Recorded misses](BENCHMARKS.md#recorded-misses).

## Docs

- [BENCHMARKS.md](BENCHMARKS.md)
- [docs/architecture.md](docs/architecture.md)
- [Architecture decision records](docs/adr/)
- [CHANGELOG.md](CHANGELOG.md)
- Release notes: [v0.1.0](docs/release-notes-v0.1.0.md), [v0.2.0](docs/release-notes-v0.2.0.md)
- [AGENTS.md](AGENTS.md)

## License

MIT. See [LICENSE](LICENSE).
