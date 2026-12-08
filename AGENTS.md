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
- Core: Rust (tokio, axum, loopback HTTP to the Python worker), proptest, loom.
- Model side: Python, PyTorch, Triton, safetensors, optional CUDA C++ kernel.
- Ops: Docker, Prometheus, Grafana, GitHub Actions (CPU CI) plus a rented GPU for benchmark jobs.
- Baselines: Hugging Face generate, vLLM, llama.cpp on the same hardware and prompts.

Rust to Python boundary: separate processes over loopback HTTP with JSON (see ADR 0006).
Repo layout: Cargo.toml (workspace); crates/spindle-core (scheduler, KV block manager, radix cache); crates/spindle-server (axum gateway, SSE, metrics); python/spindle_runner (model runner, Triton kernels, uv project); bench/ (load generator, traces, baseline runners); results/ (raw JSON); infra/docker-compose.yml; docs/adr/, docs/design/; .github/workflows/ci.yml.
Local ports (this Mac runs other projects; never bind default ports): gateway 8801, model-runner worker 8802, HF baseline (bench only) 8803, Prometheus 9092, Grafana 3400; compose project name spindle; all bound to 127.0.0.1; each overridable from .env.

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

M0 through M4 are merged. M4 added the Rust FIFO scheduler and paged KV block
allocator, a separate Python worker, and a provisioned Grafana dashboard.
The gateway serves chat JSON, chat SSE, model discovery, health and metrics on
127.0.0.1:8801. It sends Rust-owned block tables to the worker on
127.0.0.1:8802 over loopback HTTP. The worker keeps the chat template,
tokenization, incremental detokenization, stop matching and the gather-and-pad
PyTorch forward pass. The default standalone Python runner can serve on 8802
for the baseline. Serial HF `generate` serves the benchmark on 8803.

Disconnects cancel at a scheduler boundary, and the engine settles callers
on shutdown. The Python scheduler fixture, property tests, loom races, and the
fake-worker HTTP checks run in CI. Prometheus scrapes both processes and the
Grafana dashboard displays gateway latency, queue, KV, and worker timing.

The pinned Qwen gateway golden matched 20 prompts and 861 tokens against
the frozen Hugging Face reference. Run
`uv run --project python/spindle_runner python bench/golden.py --gateway`
with the local worker and gateway up.
[Gateway golden JSON](results/m4/golden-gateway-mac-cpu.json)

M4 missed the stop rule. Rust had lower median scheduler overhead at every batch size. Rust-to-Python HTTP throughput was 0.98422x at 1, 0.95005x at 4, 0.81526x at 8, 0.91069x at 16 concurrent clients. The throughput ratio fell below 0.95x at concurrency levels 8 and 16. The fixed sweep ran with `uv run --project python/spindle_runner python bench/latency_m4.py`.
[Rust HTTP JSON](results/m4/latency-mac-cpu-spindle-rust.json) · [Python HTTP JSON](results/m4/latency-mac-cpu-spindle-python.json) · [Hugging Face HTTP JSON](results/m4/latency-mac-cpu-hf-generate.json)

M5 adds Triton paged decode and CUDA graphs. The NVIDIA RTX A6000 passed
the CUDA kernel grid and the 0.5B FP32 golden. The Rust gateway missed the
throughput stop rule against standalone Python. The kernel table publishes
SDPA wins and losses, and records that FlashInfer could not run without
`ninja`. The GPU results came from `bash scripts/gpu_m5.sh`.
[A6000 benchmarks](BENCHMARKS.md#m5-gpu-nvidia-rtx-a6000) · [Stop-rule JSON](results/m5/stop-rule.json)

M6 adds a block radix cache, decode-first chunked prefill, and recompute
preemption to the Rust gateway. The Python worker extends KV from a supplied
position. The standalone Python reference keeps its existing scheduling.
The Mac gateway goldens (512- and 16-token chunks) and forced preemption
passed. The FP32 chunk logit check missed its tolerance. All-on c16 throughput
reached 1.108x the pinned all-off control. The Mac CPU sweep runs with
`uv run --project python/spindle_runner python bench/m6.py`.
[Mac benchmarks](BENCHMARKS.md#m6-mac-mac-cpu-apple-m2-float32) · [ADR 0008](docs/adr/0008-m6-prefix-cache-and-preemption.md)

M7 adds greedy speculative decoding (`SPINDLE_SPECULATIVE=off|ngram|draft`,
K=4) with batched verification, KV rollback, and Rust variable-step block
accounting; weight-only quantization (`SPINDLE_WEIGHTS=fp32|int8|int4`, int8
per-channel and int4 group-128); and OpenAI `response_format` JSON-schema
constrained decoding with lazy per-state vocab masks. All M7 stop-rule checks
passed on Mac CPU: all-off golden 20/20 (861 tokens), `ngram` golden 20/20
(861 tokens), and 480/480 (100%) constrained validation across 24 schemas and
20 golden prompts. `ngram` gave 0.962x at c1 and 1.222x at c8 (29.8%
acceptance); `int8`/`int4` cut resident weight memory to 862.0 / 700.9 MiB
(vs 1884.6 MiB `fp32`) at 75.87% / 17.72% golden token match and 0.993x /
0.543x c8 throughput; constrained decoding ran at 0.975x unconstrained c1
throughput. Run `uv run --project python/spindle_runner python bench/m7.py`.
[Mac M7 benchmarks](BENCHMARKS.md#m7-mac-mac-cpu-apple-m2-float32) · [ADR 0009](docs/adr/0009-m7-speculative-quant-constrained.md)

M8 adds multi-LoRA loading (`SPINDLE_LORA_DIR`, `POST /v1/adapters`,
`DELETE /v1/adapters/NAME`) with per-sequence mixed-batch deltas, adapter-isolated
prefix caching, and drain-on-unload; OpenAI tool calling (`auto`, `none`,
`required`, named, streaming and non-streaming, using the M7 JSON-schema mask for
required/named calls); `/v1/embeddings` (L2-normalized mean-pooled last hidden
state); a structure-aware `proptest` HTTP API fuzzer with a committed seed corpus
under `fuzz/corpus/`; and 30 s `SIGTERM` graceful drain with HTTP 503 rejection.
All M8 stop-rule checks passed on Mac CPU from clean commit `47bf1cf`: all-off
golden 20/20 (861 tokens), both test LoRA adapters 20/20 against manual merged HF
weights with mixed-batch parity, c8 hot swap with 0 dropped requests, 8/8 tool
cases, embeddings `0.00e+00` max abs diff vs HF, 20,000 fuzz iterations with 0
crashes, and graceful shutdown (503 on new requests, in-flight stream finished,
exit 0). Adapter load/unload medians were 3.14 / 1.28 ms; c8 throughput was 38.82
tok/s (base), 36.49 tok/s (1 adapter, 0.940x), and 41.72 tok/s (4 adapters,
1.075x). Run `uv run --project python/spindle_runner python bench/m8.py`.
[Mac M8 benchmarks](BENCHMARKS.md#m8-mac-mac-cpu-apple-m2-float32) · [ADR 0010](docs/adr/0010-m8-lora-tools-fuzz.md)

M9a adds the unattended A6000 comparison harness (`scripts/gpu_m9.sh`,
`bench/m9_run.py`, `bench/m9.py`), `ignore_eos` parity across HF/Spindle/vLLM/llama.cpp,
profiler tooling (`py-spy`, `cargo-flamegraph`, `torch.profiler` top-20 CUDA kernels),
the M9 GPU section in `scripts/gen_benchmarks.py`, and the `$0` regression gate
(`scripts/bench_gate.py`, seeded `results/baseline/m8/lora.json`, PR CI check, and
`workflow_dispatch` tarball gate `.github/workflows/bench-gate.yml`), plus M8 PR #9
review fixes (`spindle-fake` model stamp on `results/m8/fuzz.json`, MLP LoRA targets
test, and rejection of `use_rslora`/`use_dora`/`fan_in_fan_out`/non-`none` bias).
Mac dry run (`bash scripts/gpu_m9.sh --dry-run`), stub vLLM/llama.cpp comparison
tests, and regression gate tests pass with $0 spend.
[ADR 0011](docs/adr/0011-m9-gpu-comparison-and-gate.md)

M9b ran the GPU comparison on a rented `NVIDIA A10` 24 GB (`23028 MiB`, clean
commit `7dd46c6`; no A6000 available) with manual reruns of `build-llamacpp`
(`sm_80`), `convert-gguf`, `compare-vllm`, `compare-llamacpp`, and
`summarize-compare` after two harness bugs (`results/m9/manual-rerun.json`),
fixed all four harness bugs (checkpoint file mismatch, missing
`-DCMAKE_CUDA_ARCHITECTURES`, `SPINDLE_GPU_HOURLY_USD` env rate, and unchecked
profiler exit codes), seeded the A10-only `results/baseline/m9` regression gate,
and published `BENCHMARKS.md` M9. Headline A10 results on `Qwen/Qwen2.5-7B-Instruct`
BF16: 0.5B FP32 golden passed `20/20` (`861/861`); 7B BF16 golden missed at
`14/20` (`662/834`); Spindle Rust beat HF (`6.944x` at c8) and llama.cpp at
c8–c32 (`196.78 / 340.45 / 526.51` tok/s) but missed against vLLM at every
concurrency (`0.974x` c1 to `0.638x` c32); Triton paged decode missed against
SDPA flash (`12/12`) and FlashInfer (`11/12`); flamegraph SVGs were not written
(`torch.profiler` top-20 CUDA kernels captured).
[A10 M9 benchmarks](BENCHMARKS.md#m9-gpu-nvidia-a10-24-gb) · [ADR 0012](docs/adr/0012-m9b-a10-comparison.md)

Still planned are KV swap, blog write-up, and the author-tagged v0.1 release.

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
