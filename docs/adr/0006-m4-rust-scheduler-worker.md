# ADR 0006 — Rust scheduling and a separate Python worker

- Status: Accepted
- Date: 2026-12-07

## Decision

On December 7, Vijay chose a separate Python worker process over loopback HTTP
with JSON. The Rust gateway on 127.0.0.1:8801 owns the OpenAI-compatible API,
admission, batching, cancellation, and all KV block allocation. The Python
worker on 127.0.0.1:8802 owns the model's KV tensors, the chat template,
tokenization, incremental detokenization, and stop-string matching.
`SPINDLE_RUNNER_MODE=worker` selects the internal protocol. The default
`standalone` mode retains the Python scheduler and M3 API. Both processes
default to deterministic fakes.

The separate process lets the Rust gateway run the scheduler on one owning
thread. It also preserves the Python model and gather-and-pad PyTorch attention
path for M4. The boundary costs JSON encoding, decoding and a localhost
round trip. The measurement below includes those costs.

## Worker HTTP protocol

The gateway validates chat input and sends the validated chat body to
`POST /prepare`. The worker uses the existing model and context checks, applies
the chat template, caps the token limit, and returns `prompt`,
`max_new_tokens`, and `stop`. Invalid input uses the existing OpenAI
`error` object. Prepare retains no request state.

`POST /step` takes a gateway session identifier and three lists.

| Field | Entry data |
| --- | --- |
| `prefill` | Request `id`, the `prompt` token IDs, Rust `blocks`, `max_new_tokens`, and `stop` |
| `decode` | Request `id`, the previous generated `token`, its KV `position`, and the current Rust `blocks` |
| `drop` | Finished or cancelled request IDs whose incremental completion state can be removed |

The response returns `tokens` in phase and input order. Each result includes
`id`, `token`, `delta`, `stop`, and `eos`. `compute_ns` measures the
worker-side step including model forward and text processing. The gateway
maps EOS and stop-string matches to `stop` and the token cap to `length`. The worker clears
completion state when the gateway starts a new session. Health and metrics
remain at `GET /healthz` and `GET /metrics`.

The gateway checks worker mode and the two pool dimensions at startup.
`SPINDLE_WORKER_URL` sets the worker origin and defaults to
`http://127.0.0.1:8802`. Requests that exceed the context or whole KV pool
return 400. A full waiting queue returns 429.

The scheduler admits FIFO until the running limit or reservation limit is
reached. It reserves the worst case and takes the physical blocks as writes
need them. Newly admitted prompts run first. A step with prefill uses a worker
call for that phase and then calls decode with all eligible requests. The
prefill result determines which requests need a decode slot in that same step.
Steady decoding uses one worker call per scheduler step. KV waste is sampled
after writes and before frees, with the contiguous reservation defined in
[ADR 0004](0004-m2-batching-and-block-kv.md).

The owner settles each caller once. A client disconnect enqueues cancellation
and the owner frees any blocks at the next boundary. Shutdown aborts scheduler
work and settles every caller before the gateway exits. A failed step releases
all affected blocks and the next successful worker call begins a fresh session.

The gateway exposes Prometheus histograms for queue, TTFT, inter-token and
request latency, batch size, and worker round trip and compute. The TTFT clock
starts on HTTP request receipt and ends when the SSE body supplies its first
nonempty content frame to the HTTP server. The localhost load generator
measures from client dispatch and reports that interval as client TTFT.
Grafana reads the gateway metrics through the provisioned Prometheus datasource.

## Measurement and stop rule

On December 7, Vijay defined faster as lower median scheduler and allocator
step overhead with the fake runner at every batch size, plus at least 0.95x the
standalone Python HTTP throughput at each matching concurrency. Both use
batch or concurrency 1, 4, 8 and 16. The microbenchmark uses 64 new tokens per
request and reports median and p99 across five measured repetitions.
The HTTP sweep replays the M3 trace on the same Mac CPU in float32, after
four warmup requests at each concurrency and with three measured runs.
Spindle uses a maximum batch of 16, and HF remains the serial baseline.
Each run must generate the same number of tokens for each prompt. The first
mismatch stops the sweep and triggers the M3 diagnostic replay.

A miss publishes the full comparison and the timing split for one c8 step.
Additional tuning and measurement rounds require Vijay's approval and an ADR.

M2 refills a shared set of in-process futures after `FIRST_COMPLETED` and warms up before each run, while M3 refills individual SSE clients and warms up once per concurrency, which leaves the cause of the throughput gap unresolved.
Both recorded the same per-prompt token counts at concurrency 16.
[M2 JSON](../../results/m2/throughput-mac-cpu-spindle.json) ·
[M3 JSON](../../results/m3/latency-mac-cpu-spindle.json)

## Outcome

M4 missed the stop rule. Rust had lower median scheduler overhead at every batch size. Rust-to-Python HTTP throughput was 0.98422x at 1, 0.95005x at 4, 0.81526x at 8, 0.91069x at 16 concurrent clients. The throughput ratio fell below 0.95x at concurrency levels 8 and 16.

At concurrency 8, the median run's p50 and p99 worker round trips were 125.12 ms and 567.75 ms. Worker-reported compute was 124.08 ms and 565.21 ms at those percentiles.

At concurrency 8, measured run 1 step 3 took 117.166 ms overall, with 0.003 ms in scheduling and 117.156 ms in the worker round trip. The round trip included 116.163 ms of worker compute and 0.993 ms of transport and protocol overhead. The sweep stopped without a tuning round.

The gateway matched all 20 golden prompts across 861 generated token IDs.
The golden client requests raw IDs in the JSON response with the
`x-spindle-token-ids` header and compares them with the committed Hugging
Face reference. The three HTTP engines also agreed on per-prompt token counts
throughout the sweep.

```sh
cargo run --release --locked -p spindle-core --bin sched-overhead
uv run --project python/spindle_runner python bench/sched_overhead.py
uv run --project python/spindle_runner python bench/latency_m4.py
uv run --project python/spindle_runner python bench/golden.py --gateway
```

[Rust overhead](../../results/m4/sched-overhead-mac-cpu-rust.json) · [Python overhead](../../results/m4/sched-overhead-mac-cpu-python.json) · [Rust HTTP](../../results/m4/latency-mac-cpu-spindle-rust.json) · [Python HTTP](../../results/m4/latency-mac-cpu-spindle-python.json) · [Hugging Face HTTP](../../results/m4/latency-mac-cpu-hf-generate.json) · [Gateway golden](../../results/m4/golden-gateway-mac-cpu.json)
