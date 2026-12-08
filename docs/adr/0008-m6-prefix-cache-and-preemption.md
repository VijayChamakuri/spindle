# ADR 0008 — Prefix reuse, chunked prefill, and recompute

## Decision

The Rust gateway owns the radix tree and block tables. Each edge is one full
token block. Admission looks up the longest prefix before allocating its next
chunk and leaves a token to obtain the final logits. Live sequences share
immutable blocks by reference. Idle blocks stay cached until space is needed,
when the allocator evicts the least recently released idle leaf. The Python
reference engine keeps its existing behavior.

A worker step decodes first, then extends sequences in arrival order from
their current KV position. The default budget is 512 tokens, including
decodes. `SPINDLE_PREFILL_CHUNK=0` removes the budget.
`SPINDLE_PREFIX_CACHE=0` disables prefix reuse.

If a decode cannot grow after eviction, the newest admission returns to the
front of the queue. It rebuilds KV from the prompt and prior output. The worker
keeps the existing completion state and continues sampling from the last
emitted token. Cancellation releases the sequence's references at the next
step boundary. A failed worker step invalidates the cache.

## Stop rule

The FP32 gateway golden must match 20 prompts and 861 tokens. Forced
preemption must preserve every greedy token and finish reason. Chunk sizes
1, 7, 16, and 512 must stay within 1e-4 absolute logit error. Publish the
shared-prefix hit rate and TTFT p50 and p99 with caching on and off, and
throughput-trace c16 ITL p99 with chunking on and off.

All-on c16 throughput must reach 0.95x the same-session all-off run. The
all-off control uses the Rust gateway and worker from `fb96c54`, with the
same model and pool sizes. The chunk-only comparison uses M6 with cache and
preemption enabled in both modes. Further tuning after a miss requires
Vijay's approval and an ADR.

## Mac outcome

**Miss.** The golden matched 20/20 prompts and 861 tokens at both
`SPINDLE_PREFILL_CHUNK=512` and `SPINDLE_PREFILL_CHUNK=16`. The 38 forced
preemptions preserved every output. The Qwen logit check exceeded 1e-4 for
chunks of 1, 7, and 16, with an overall maximum error of 0.000804424. The
chunk of 512 passed. The error falls with chunk size (8.04e-4 at 1, 5.71e-4 at
7, 2.26e-4 at 16, 3.81e-5 at 512), consistent with FP32 summation order, and
the limit is not changed after the run.
[Correctness JSON](../../results/m6/correctness.json)

At c16 on the shared-prefix trace, request hit rate was 100.0% and token hit
rate was 98.3% with caching on, versus 0.0% and 0.0% off. TTFT p50 was
1786.39 ms on and 8693.14 ms off. TTFT p99 was 1959.32 ms on and 10016.87 ms
off.
[Prefix-cache JSON](../../results/m6/prefix-cache.json)

At c16 on the throughput trace, request hit rate was 100.0% and token hit rate
was 85.7% for both all-on and chunk-off; ITL p99 was 328.29 ms with chunking
on and 343.44 ms off. All-on throughput was 1.108x the same-session `fb96c54`
all-off control from the original run (`12f6ac6`) and met the 0.95x floor.
[Chunked-prefill JSON](../../results/m6/chunked-prefill.json)
