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

M0 (foundation) is merged. M1 (Python reference engine) is on branch m1-python-reference, in PR #2 awaiting the author's review.

What M1 added (python/spindle_runner unless noted):
- Dependencies: torch, transformers (tokenizer and test reference only), safetensors, huggingface-hub, fastapi, uvicorn; httpx for tests. On Linux, torch resolves from the official PyTorch CPU wheel index, so CI never downloads CUDA wheels.
- Config: SPINDLE_PROVIDERS accepts fake (default) or local; new SPINDLE_MODEL_ID, SPINDLE_MODEL_REVISION (pinned 40-hex sha), SPINDLE_DEVICE (cpu, mps), SPINDLE_DTYPE (float32, bfloat16, float16), SPINDLE_MAX_NEW_TOKENS, SPINDLE_RUNNER_BIND_ADDR, SPINDLE_RUNNER_PORT. The Rust gateway also accepts local (same behaviour). .env.example documents every variable.
- model/: our own Qwen2-architecture forward pass in plain PyTorch (RMSNorm, RoPE, grouped-query attention with q/k/v biases, SwiGLU, tied or untied head), a strict safetensors loader with an explicit name mapping, and rejection of unsupported config options.
- kv_cache.py: contiguous per-request KV cache (preallocated per layer, explicit length). engine.py: greedy prefill plus decode, stopping on the checkpoint's eos ids or the token cap. ModelProvider now returns a GenerationResult (ids plus finish reason stop or length).
- tokenizer.py: real adapter (checkpoint tokenizer and chat template) and a byte-level fake. server.py: OpenAI-style POST /v1/chat/completions (non-streaming, greedy only, one request at a time behind a lock), GET /v1/models, GET /healthz on 127.0.0.1:8802 (entry point spindle-runner-serve).
- Tests: tiny random-weight Qwen2 parity with transformers (tied and untied; logits within atol 1e-4, rtol 1e-4; greedy ids exact), KV cache vs full recompute, loader failures, engine finish reasons, server contract, config. Real-model tests are marked real_model and never run in CI.
- bench/golden.py and bench/prompts/golden_v1.jsonl (20 frozen prompts); ADR 0003.

Correctness result: greedy output matched Hugging Face generate on 20 of 20 prompts (861 tokens compared), Qwen/Qwen2.5-0.5B-Instruct at revision 7ae557604adf67be50417f59c2c2f167def9a775, float32, Mac CPU (Apple M2). Source: results/m1/golden-mac-cpu.json, produced by `uv run --project python/spindle_runner python bench/golden.py`.

Still missing: batching, block or paged KV allocation and the scheduler (M2); SSE streaming, Python-side Prometheus metrics, the load generator and any throughput or latency numbers (M3); sampling beyond greedy; tool calling. The Rust gateway is still the M0 stub and does not forward to the runner. SPINDLE_WORKER_PORT stays reserved for the M4 boundary decision.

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
