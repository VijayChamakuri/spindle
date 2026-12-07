# ADR 0005 — M3 streaming and HTTP latency

- Status: Accepted
- Date: 2026-12-07

## Runner streaming and cancellation

The Python runner accepts `stream=true` on the existing chat endpoint. The
engine loop supplies one generated token per callback. That callback transfers
decoded deltas to an asyncio queue with `call_soon_threadsafe`. The client first
receives the assistant role, then content deltas, a finish-reason chunk, optional
usage, and `[DONE]`. Submission errors such as a full queue still have their HTTP
error status because the handler waits for acceptance before sending SSE headers.

One engine thread owns scheduler and allocator state. Cancelling the caller
future posts cancellation to the engine inbox. The next scheduler boundary
removes the request and frees any blocks. A request that finishes during the
current step frees its blocks there. A disconnect cancels the same future,
including when the connection drops while it is waiting for a token.
Settlement handles races with cancellation on normal completion, explicit
cancel, rejection, shutdown, and whole-batch failure.

The allocator remembers the latest 1024 freed ids in insertion order. This
retains a typed double-free diagnostic for recent requests and bounds memory
use as the server handles more requests. Older ids follow the unknown-id
error contract. Allocating an id again clears its prior freed entry.

## Incremental text

The fake and pinned Qwen tokenizers both decode a UTF-8 byte stream. The
incremental decoder retains only the incomplete UTF-8 bytes. Stop matching
retains the longest suffix that is also a prefix of a stop string. On each
token it searches only that suffix plus the new text and releases everything
that is safe to send. An incomplete UTF-8 character is checked with the same
replacement behavior as one-shot decoding. Stop matches and EOS still count
the generated token in usage. Empty content chunks retain token cadence for
special tokens, partial UTF-8 and withheld text.

Streaming is available for byte-level tokenizers with no tokenization-space
cleanup. Custom checkpoints with other decoders keep their JSON behavior and
legacy stop check. Incremental stop scanning on the fake and pinned Qwen paths
does not grow with the length of the completion.

## Metrics

The runner exposes a separate Prometheus registry at `127.0.0.1:8802/metrics`.
Prometheus scrapes `host.docker.internal:8802`; update that target if
`SPINDLE_RUNNER_PORT` changes. The gateway remains on 8801 and gets its build SHA
from Git at build time. Source archives without a checkout use `unknown`.

All metrics use the `spindle_runner_` prefix.

| Histogram | Measured interval |
| --- | --- |
| `queue_time_seconds` | Engine submission to scheduler admission |
| `ttft_seconds` | Runner receipt to first nonempty content sent by ASGI |
| `inter_token_latency_seconds` | Consecutive generated-token chunks sent by ASGI |
| `request_latency_seconds` | Runner receipt through the final response or disconnect |
| `batch_size` | Admitted requests per scheduler step |

Queue time, TTFT and request latency use second buckets at
0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30 and 60.
Inter-token latency uses 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25,
0.5, 1, 2.5 and 5 seconds. Batch size uses powers of two from 1 through 1024.
Every histogram has an overflow bucket.

Counters are `requests_total` with `finish_reason` and `status` labels, and
`generated_tokens_total`, including EOS and tokens withheld for a stop string.
Disconnects use status 499. Gauges are `kv_blocks_in_use`, `kv_blocks_total`,
`running_requests` and `waiting_requests`. Labels carry no request ids or text.

## HTTP comparison

ADR 0002 starts TTFT at gateway receipt. M3 measures it at the HTTP client's
dispatch on localhost through receipt of the first nonempty content chunk.
The runner measures its own receipt-to-send interval in Prometheus. M4 will
re-measure through the gateway when forwarding lands.

The load generator records gaps between successive generated-token frames,
including frames with empty content (such as EOS), and excludes role, finish,
usage and sentinel frames. This preserves one gap per adjacent token on both
bench servers. End-to-end time ends at `[DONE]`; throughput divides output
tokens from usage by trace wall time. Each run pools token gaps for its
percentiles, then the table reports min, median and max across runs.

The benchmark-only Hugging Face server binds to `127.0.0.1:8803` by default
(`SPINDLE_HF_BASELINE_PORT`). It loads the same cached checkpoint in float32,
uses the checkpoint chat template, and reuses the golden script's replacement
generation config. A single lock serializes `generate`, so HF's TTFT includes
requests queued above concurrency 1. Clients keep issuing requests in frozen
trace order, replacing completed requests until the trace is exhausted.

The driver runs one server process at a time. Each level starts with four
excluded warmup requests then three measured full traces. It records wall
time and the Mac's free pages, pageouts and swap usage before and after each
run. Per-prompt token counts must agree across engines and runs. A mismatch
stops measurement and triggers a diagnostic replay for the first differing
token and its top-two logit gaps. A gap below `1e-4` is reported without
changing the trace or settings.

The stop rule publishes the full sweep. If Spindle fails to beat HF throughput
at every concurrency above one, the driver profiles one eight-request decode
step and prints the top operations by self CPU time. The report keeps Mac and
rented GPU results in their own tables. CI regenerates the report from committed
JSON and checks that the generated file matches.

```sh
uv run --project python/spindle_runner python bench/latency_m3.py
uv run --project python/spindle_runner python scripts/gen_benchmarks.py
```

## Outcome

Spindle lost on throughput with one client and beat serial HF at every
higher concurrency. The stop rule did not require a profiler run. The
generated report gives the timing distributions and links the raw samples.
[Mac HTTP streaming results](../../BENCHMARKS.md#mac-http-streaming-mac-cpu-apple-m2-float32)
