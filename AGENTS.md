# Spindle: agent guide (source of truth)

## 1. Mission and pitch
Spindle is a from-scratch LLM serving engine: a Rust scheduler and paged KV-cache allocator, a PyTorch + Triton model runner, an OpenAI-compatible API, benchmarked honestly against Hugging Face, vLLM and llama.cpp. Problem: running open models cheaply and observably needs an engine you understand: why TTFT spiked, how much KV memory is wasted, what a batching policy costs. Most people only call someone else's server. Users: the author's own stack plus the open-source LLM community who read benchmark write-ups. The project exists to prove ML-systems depth: a defensible, benchmarked engine plus a write-up that shows losses next to wins.

## 2. Blueprint
Features:
- OpenAI-compatible server: chat completions, completions, embeddings, SSE streaming, tool calling, JSON-schema constrained decoding.
- Continuous batching with chunked prefill, admission control and preemption under memory pressure.
- Paged KV cache in Rust: fixed-size blocks, per-request block tables, free lists, radix-tree prefix caching, eviction and swap.
- Triton paged-attention decode kernel, validated against a reference and benchmarked against FlashAttention / FlashInfer.
- Speculative decoding with a draft model; int8 or int4 weight loading; multi-LoRA hot swap.
- Prometheus metrics (queue time, TTFT, inter-token latency, KV blocks in use, prefix hit rate) and a reproducible load generator.

Components:
- client: OpenAI SDK
- gw, HTTP gateway: Rust, axum, SSE
- tok, Tokenizer: plus grammar masks
- sched, Scheduler: Rust: batching, preemption
- kv, KV block manager: Rust: paging, radix cache
- run, Model runner: PyTorch, CUDA graphs
- kern, Triton kernels: paged attention
- samp, Sampler: logits processors, spec decode
- prom, Prometheus + Grafana: latency, KV usage
- bench, Benchmark harness: traces, JSON results

Connections: client to gw; gw to tok; tok to sched; sched to kv (alloc / free); sched to run (batch); run to kern; run to samp; samp to gw (tokens over SSE); sched to prom; bench to gw (load).
Flow:
1. Request in: gateway validates, tokenizes and applies any JSON-schema grammar.
2. Admit: scheduler checks free KV blocks; may reuse a cached prefix from the radix tree or queue the request.
3. Batch: each step mixes prefill chunks and decode tokens from many requests under a token budget.
4. Forward: runner executes one step (CUDA graph for decode); attention reads KV through block tables in the Triton kernel.
5. Sample and stream: sampler applies temperature, top-p and grammar masks (and verifies draft tokens); tokens stream back over SSE.
6. Free or preempt: finished requests release blocks; under pressure the scheduler preempts the lowest-priority request and recomputes or swaps it.

Stack:
- Core: Rust (tokio, axum, PyO3 or gRPC to workers), proptest, loom, criterion.
- Model side: Python, PyTorch, Triton, safetensors, optional CUDA C++ kernel.
- Ops: Docker, Prometheus, Grafana, GitHub Actions (CPU CI) plus a rented GPU for benchmark jobs.
- Baselines: Hugging Face generate, vLLM, llama.cpp on the same hardware and prompts.

Rust to Python boundary: OPEN, decided in an ADR at M4 (see ADR 0001).
Repo layout: Cargo.toml (workspace); crates/spindle-core (scheduler, KV block manager, radix cache); crates/spindle-server (axum gateway, SSE, metrics); python/spindle_runner (model runner, Triton kernels, uv project); bench/ (load generator, traces, baseline runners); results/ (raw JSON); infra/docker-compose.yml; docs/adr/, docs/design/; .github/workflows/ci.yml.
Local ports (this Mac runs other projects; never bind default ports): gateway 8801, model-runner worker 8802, Prometheus 9092, Grafana 3400; compose project name spindle; all bound to 127.0.0.1; each overridable from .env.

## 3. Quality bar
- Property tests (proptest) and loom concurrency tests on the allocator: no double free, no block overlap, preemption preserves outputs.
- Golden tests: greedy output token-for-token equal to Hugging Face on a frozen prompt set; logprob tolerances documented for kernels.
- CI runs a tiny model on CPU for every PR; a GPU benchmark job publishes benchmark JSON and fails on regressions.
- API fuzzing, cancellation tests (client disconnect frees blocks), graceful shutdown, profiler write-ups with flamegraphs.
- Strict lint and format: cargo fmt, clippy with warnings denied, ruff lint and format, pytest.
- Every external dependency (model weights, LLMs, cloud) sits behind an interface with a deterministic fake; SPINDLE_PROVIDERS=fake is the default; CI uses only fakes, needs no secrets and costs $0.
- Config is parsed at startup and fails fast, naming the missing or invalid variable without printing any secret value. Logs redact anything that looks like a key or token.
- Every number in README, BENCHMARKS.md or a PR body is backed by committed raw JSON in results/ plus the exact command.

## 4. Current state
(Updated by every PR.)

M0 (foundation) and M1 (Python reference engine) are merged (PR #1, PR #2). M2 (continuous batching scheduler and block-based KV allocator, Python prototype) is on branch m2-batching-kv, in PR #3 awaiting the author's review.

Already in place from M0 and M1: Cargo workspace and the Rust gateway stub (/healthz, /metrics; it accepts SPINDLE_PROVIDERS fake or local but does not forward to the runner); compose (Prometheus, Grafana); CI with SHA-pinned actions; our own Qwen2 forward pass and strict safetensors loader; the contiguous single-request KVCache and GreedyEngine (kept as the reference); the tokenizer adapter; the OpenAI-style runner server on 127.0.0.1:8802; bench/golden.py with 20 frozen prompts; ADRs 0001 to 0003.

What M2 added (python/spindle_runner unless noted):
- Test fixture: tiny checkpoints now randomize every parameter (norm weights 1 + N(0, 0.2), biases N(0, 0.2)), so loader mapping swaps are caught; verified by mutation (attn/mlp norm swap and k/v bias swap both fail the parity tests).
- kv_blocks.py: BlockAllocator (free list, per-request block tables, lazy block take, typed errors for double free, unknown request, duplicate id and exhaustion; stats with ADR 0002 kv_waste and a contiguous baseline), PagedKVPool (per-layer K and V, (num_blocks, kv_heads, block_size, head_dim)) and PagedBatchView (gather-and-pad attention over block tables, plain PyTorch).
- attention.py: one AttentionCache interface (attend, advance) implemented by M1's KVCache (unchanged numerics) and the paged view; the model's forward takes either.
- scheduler.py: bounded FIFO queue, max batch, worst-case block reservation with lazy physical allocation (no preemption needed), per-request prefill then one batched decode per step, eos/length/stop checks, same-step frees, cancel for waiting and running requests.
- batched_engine.py: BatchedEngine (one loop thread, futures per request, thread-safe inbox), PagedModelRunner, FakeStepRunner. server.py submits to it; a full queue returns 429 (rate_limit_error, code queue_full).
- Config: SPINDLE_KV_BLOCK_SIZE (16), SPINDLE_KV_NUM_BLOCKS (1024), SPINDLE_MAX_BATCH_SIZE (8), SPINDLE_MAX_QUEUE (64).
- bench/golden.py --batched; bench/throughput_m2.py with the frozen trace bench/prompts/throughput_v1.jsonl (32 prompts); bench/_common.py; ADR 0004.

Measured results (Mac CPU, Apple M2, 8 GB, float32, Qwen/Qwen2.5-0.5B-Instruct at 7ae557604adf67be50417f59c2c2f167def9a775):
- Correctness: 20 of 20 golden prompts match Hugging Face generate one at a time (results/m1/golden-mac-cpu.json) and batched with max batch 8 (results/m2/golden-batched-mac-cpu.json), 861 tokens compared each.
- Throughput, medians of 3 runs, vs serial HF generate at 22.97 tokens/s (results/m2/throughput-mac-cpu-hf-generate.json): Spindle 20.28 tokens/s at concurrency 1 (0.88x, a loss), 30.19 at 4 (1.31x), 44.05 at 8 (1.92x; one of three runs was slow, min 0.92x), 49.72 at 16 (2.16x) (results/m2/throughput-mac-cpu-spindle.json). Mean KV waste 8.2% to 8.9% for the block pool vs 26.1% to 29.5% for M1's contiguous reservation on the same requests.

Still missing: chunked prefill, prefix caching, preemption and swap, and cancel on client disconnect (M6); SSE streaming, Python-side Prometheus metrics, the HTTP load generator and latency numbers (M3); the Rust port of allocator and scheduler with proptest and loom, and the Rust to Python boundary decision (M4); a paged-attention kernel (M5; M2 gathers and pads in plain PyTorch); sampling beyond greedy; tool calling. The Rust gateway is still the M0 stub. SPINDLE_WORKER_PORT stays reserved for the M4 boundary decision.

## 5. Milestones (an ordered sequence; one PR each; no dates or schedule)
- M0 Foundation: repo docs, AGENTS.md, Cargo workspace, uv project, stub gateway with /healthz and /metrics, compose (Prometheus, Grafana), CI with pinned SHAs, results schema, BENCHMARKS.md skeleton, ADR 0001 and 0002. Done when: CI green on every job; Mac verify commands pass.
- M1 Python reference: load a small HF model, hand-written KV cache, greedy decode matching HF; OpenAI-style endpoint. Done when: golden test passes; curl works. A tiny fake model for CI, so CI needs no downloads.
- M2 Continuous batching scheduler and block-based KV allocator (Python prototype). Done when: beats one-at-a-time HF generate under concurrency; outputs still match the golden set.
- M3 SSE streaming, Prometheus metrics, load generator, benchmark table vs HF, README with architecture diagram. Done when: BENCHMARKS.md with first numbers, each linked to its JSON and command.
- M4 Port allocator and scheduler to Rust with proptest and loom; Grafana dashboard; decide the Rust to Python boundary. Done when: same API, faster, property tests green.
- M5 Triton paged-attention decode kernel, CUDA graphs, kernel correctness tests. Done when: kernel matches the reference within documented tolerance; golden set still matches. Any GPU rental needs a cost range and the author's go first.
- M6 Prefix caching with radix tree, chunked prefill, preemption. Done when: cancellation tests pass (disconnect frees blocks); preemption preserves outputs; property and loom tests extended.
- M7 Speculative decoding, int8 / int4 weights, constrained decoding. Done when: speculative output matches non-speculative greedy; constrained output always validates against its schema.
- M8 Multi-LoRA, tool calling, embeddings, API fuzzing, graceful shutdown. Done when: fuzzing finds no crashes in the committed corpus; hot swap drops no in-flight requests.
- M9 Rented-GPU benchmark vs HF, vLLM and llama.cpp; profiler write-up; blog post; regression-gate workflow; v0.1 release (the author tags it). Done when: full comparison table including losses, each row backed by committed raw JSON, commands and the named GPU; GPU invoice amount in the write-up.

## 6. Targets to measure (goals, not results) and measurement definitions
Targets (every bracket stays a placeholder until committed JSON backs it):
- Correctness: 100% greedy token match vs Hugging Face on [N] prompts (golden test).
- Throughput: [X]x Hugging Face generate at concurrency [N] on [named GPU]; publish the vLLM ratio even if below 1.0 (load generator, same trace).
- Latency: p50 / p99 TTFT and inter-token latency at [N] concurrent streams (benchmark JSON).
- KV efficiency: under [X]% memory waste vs contiguous allocation (allocator stats).
- Prefix cache: hit rate and TTFT gain on a chat trace with shared system prompts (replay of [trace]).
- Speculative decoding: speedup and acceptance rate for the [draft/target] pair (A/B on fixed prompts).

Measurement definitions:
- Hardware and software stamp: every result JSON records the GPU or CPU model, memory, driver and library versions, git SHA, model name and revision, dtype, and the exact command.
- TTFT: time from the gateway receiving the request to the first generated token written to the client.
- Inter-token latency: time between consecutive streamed tokens; report p50 and p99 over all tokens.
- Throughput: total output tokens divided by wall-clock time for a fixed trace at a stated concurrency. Warm up first; discard warmup from the numbers.
- Concurrency sweep: at least three concurrency levels, same trace and prompts for every engine.
- Baselines: Hugging Face generate, vLLM and llama.cpp on the same machine, same prompts, same output lengths, same dtype where possible. Publish the vLLM ratio even when it is below 1.0.
- Correctness: greedy decode compared token for token with Hugging Face on a frozen prompt set (state N); kernel logprob tolerances documented.
- KV memory waste: (allocated KV block bytes minus bytes actually holding live tokens) divided by allocated bytes, compared with a contiguous-allocation baseline on the same trace.
- Repetition: report the number of runs and the spread (min, median, max, or a confidence interval). Never report only the best run.
- Mac versus GPU: numbers from the Mac (CPU or MPS) and from a rented NVIDIA GPU are kept in separate tables and never mixed or compared.

## 7. Non-negotiables
- The agent never merges, tags or releases. It opens the PR and stops. Only the author merges.
- No secrets anywhere: keys live only in a local, gitignored .env; .env.example has empty secret values.
- Never invent numbers. Placeholders stay until committed raw JSON backs them. Publish losses next to wins.
- Commands are zsh-safe: no angle-bracket placeholders, ALL_CAPS placeholders only, one command per line.
- Mac first: every PR body lists the exact Mac commands to verify it. No Homebrew on the author's Mac.
- Low cost: fakes by default; no paid model, GPU, cloud or hosting spend unless a brief says so with a cost range the author approved.
- One PR per milestone, on a branch named mX-short-name cut from an up-to-date main; small conventional commits; no force pushes.
- Clean room: built from scratch; nothing copied or adapted from any other repository.
- Every third-party GitHub Action is pinned to a full commit SHA that has been verified to exist.
- Stay on the blueprint: any deviation needs the author's okay and an ADR in docs/adr/.
- Never bind default host ports; use only this project's ports; compose project name spindle.
- Every PR updates section 4 (Current state).
