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

**Miss.** The golden matched 20/20 prompts and 861 tokens. The
38 forced preemptions preserved every output. The Qwen logit check
exceeded 1e-4 for chunks of 1, 7, and 16, with an overall maximum error of
0.000804424. The chunk of 512 passed.
[Correctness JSON](../../results/m6/correctness.json)

The c16 cache hit rate was 100% with caching on and 0% with it off. TTFT p50
was 1658.29 ms on and 11355.30 ms off. TTFT p99 was 1804.99 ms on
and 19058.51 ms off.
[Prefix-cache JSON](../../results/m6/prefix-cache.json)

At c16, ITL p99 was 467.70 ms with chunking on and 883.54 ms off.
All-on throughput was 1.108x the all-off control and met the 0.95x floor.
[Chunked-prefill JSON](../../results/m6/chunked-prefill.json)
