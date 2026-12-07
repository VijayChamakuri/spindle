# ADR 0004: M2 continuous batching and block-based KV allocation

- Status: Accepted
- Date: 2026-12-07

## Context

M1 served one request at a time behind a lock, with a contiguous KV cache sized to each request's worst case. M2 replaces that with a continuous-batching scheduler over a block-based KV allocator, as a Python prototype; M4 ports the allocator and scheduler to Rust. M2 is done when Spindle beats one-at-a-time Hugging Face `generate` under concurrency on the author's Mac **and** its outputs still match the golden set exactly.

## Decisions

### Block KV allocator (`kv_blocks.py`)

- A pool of `SPINDLE_KV_NUM_BLOCKS` blocks (default **1024**) of `SPINDLE_KV_BLOCK_SIZE` tokens (default **16**). Each layer preallocates its K and V tensors once, shaped `(num_blocks, num_kv_heads, block_size, head_dim)`. With the defaults that is 16,384 token slots: 384 MiB for Qwen2.5-0.5B in float32 (24 layers × 2 KV heads × 64 dims × 4 bytes × 2 for K and V = 24,576 bytes per token). Every request in the golden and throughput sets fits many times over.
- Block size 16 balances two costs. Waste is at most `block_size - 1` slots per live request, and the gather in the attention path grows with the number of blocks per request. The block size must be a power of 2 (1 to 256), which keeps the door open for M5's kernel tiling.
- A FIFO free list, a block table and a token count per request, and an owner array per block. `append_tokens` takes a new block only when the last one is full. Double free, freeing an unknown request, allocating a duplicate id and exhaustion each raise a typed error. A block is never handed out while it has an owner.
- `kv_waste` follows ADR 0002: (allocated block bytes − bytes holding live tokens) / allocated bytes. The contiguous baseline uses the same formula over what M1's `KVCache` would reserve for the same running requests (`prompt + max_new_tokens − 1` each).

### Worst-case reservation with lazy allocation, instead of preemption

Admission reserves a request's worst case, `ceil((prompt + max_new_tokens) / block_size)` blocks, against the pool. Physical blocks are only taken as tokens are written. Reservations never exceed the pool, so a running request can never run out of blocks mid-decode, and M2 needs no preemption. Preemption and swap, which let the scheduler overcommit, are M6.

The cost is admission headroom. Requests that stop early on eos leave part of their reservation unused while they run. A request whose worst case exceeds the whole pool is rejected at submission, and the server answers 400 naming `max_tokens`.

### Scheduler (`scheduler.py`)

- A FIFO waiting queue bounded by `SPINDLE_MAX_QUEUE` (default 64); the server answers 429 (`rate_limit_error`, code `queue_full`) beyond it. The batch is bounded by `SPINDLE_MAX_BATCH_SIZE` (default 8).
- Each step: admit in FIFO order while the batch has room and the reservation fits. Admission stops at the first request that does not fit; later, smaller requests never jump the queue. Then prefill each newly admitted request on its own (no chunked prefill; that is M6) and run one batched decode forward over every running request. Finally check eos ids, `max_new_tokens` and stop strings, and free finished requests in the same step.
- `cancel` works for waiting and running requests and frees their blocks. The server does not yet cancel on client disconnect (M6 adds cancellation tests).
- `BatchedEngine` owns the scheduler and a single loop thread. Submissions and cancellations reach it through a thread-safe inbox, and each caller gets a future. A runner failure fails every in-flight future and frees their blocks; the engine keeps serving.

### Gather-and-pad attention, a temporary step before the M5 kernel

The model has one forward pass for both caches. Attention calls `cache.attend(layer, q, k, v)`, which M1's `KVCache` and M2's `PagedBatchView` both implement. M1's attention code moved unchanged into `attention.attend_with_past`, so the M1 path keeps its numerics. M1's tests pass with no edits beyond the fixture fix below.

The paged view scatters new K and V into each request's blocks, gathers each request's blocks into a padded `(batch, kv_heads, max_len, head_dim)` tensor, and runs SDPA with a boolean mask that hides padding and future positions. It uses plain PyTorch, so every decode step copies every running request's whole KV history. That is acceptable for a prototype and is exactly what M5's paged-attention kernel removes.

Tolerance is unchanged from ADR 0003: paged and batched logits must match the contiguous path within `atol=1e-4, rtol=1e-4` (float32, CPU), and token ids must match exactly.

### Test fixture: every parameter randomized

The tiny test checkpoints used to keep transformers' default init: every RMSNorm weight was exactly 1 and every bias exactly 0. With those values, a loader that swapped the attention and MLP norm mappings, or the k and v bias mappings, still passed every parity test. Verified: with the old fixture both mutations passed 3/3 parity tests. The fixture now sets norm weights to `1 + N(0, 0.2)` and every bias to `N(0, 0.2)` with a fixed seed, and both mutations fail the parity tests.

### Throughput benchmark definition

`bench/throughput_m2.py` runs a frozen trace of 32 chat prompts (`bench/prompts/throughput_v1.jsonl`, 25 to 365 prompt tokens). Settings: greedy, max 64 new tokens, float32, CPU, in-process (no HTTP; the HTTP load generator is M3). Before every measured run, 4 warmup requests are served and excluded. There are 3 runs per setting, reported as min, median and max.

- **Hugging Face baseline**: the trace served one request at a time with `generate`. This is the serial baseline M2's done-criterion names. It is not a batched HF run.
- **Spindle**: a closed loop with exactly N requests in flight at concurrency 1, 4, 8 and 16, with `max_batch_size` 16 at every level.
- `ratio_vs_hf_cN` = Spindle median at concurrency N ÷ the HF **serial** median, so the same HF denominator is used at every level.
- Output token counts per prompt must be identical for both engines and every run, or the script fails.
- HF and Spindle run in separate processes, one at a time (the Mac has 8 GB).

### Stop rule (agreed before any measured run)

Whatever the benchmark scores is published, including a loss. If Spindle had not beaten HF at any concurrency above 1, one batched decode step at concurrency 8 would have been profiled with `torch.profiler` (`--profile-decode-step`) and the top 15 ops reported, with no tuning rounds, changed settings or re-runs. Further performance work needs the author's approval and an ADR.

**Outcome:** the rule did not fire, because Spindle beat the serial HF baseline at concurrency 4, 8 and 16. Nothing was tuned or re-run. The one slow run at concurrency 8 (80.4 s against 36.0 s and 38.6 s) is published as measured.

### Measured results (Mac CPU, Apple M2, 8 GB, float32)

- Batched golden: 20/20 prompts match Hugging Face `generate` token for token (861 tokens compared) with all 20 submitted at once and max batch 8. Source: `results/m2/golden-batched-mac-cpu.json`.
- Throughput: HF `generate`, serial, has a median of 22.97 tokens/s. Spindle's medians are 20.28 tokens/s at concurrency 1 (0.88x, **a loss**), 30.19 at 4 (1.31x), 44.05 at 8 (1.92x) and 49.72 at 16 (2.16x). Mean KV waste was 8.2% to 8.9% for the block pool, against 26.1% to 29.5% for M1's contiguous reservation on the same running requests. Sources: `results/m2/throughput-mac-cpu-hf-generate.json` and `results/m2/throughput-mac-cpu-spindle.json`. BENCHMARKS.md has the full table with spreads.

### Deviations from the brief

- No `hypothesis` dependency: the randomized allocator test is a seeded loop (20 trials × 400 operations), which keeps the dependency set unchanged.
- Bench scripts share `bench/_common.py` for git, hardware and software stamps. Result JSON files add `settings`, `notes` and `git_dirty` beside the fields `results/README.md` lists, and the M2 hardware stamp adds the Mac model (`hw.model`). The Spindle throughput file records `concurrency` as the list of levels, with per-level metrics named `<metric>_c<N>`.
- The benchmark scripts refuse to run on a dirty git tree. The first chained attempt at the HF and Spindle throughput runs stopped before measuring anything, because the just-written golden result files were not yet committed. Each result was then committed before the next benchmark ran. No measured run was discarded.
- `GreedyEngine` (M1) stays as the single-request reference and remains `ServedModel.provider`. The server uses only the new `ServedModel.engine`.

## Consequences

- M4 ports `BlockAllocator` and `Scheduler` to Rust behind the same behaviour. The randomized invariant test and the scheduler tests define that behaviour.
- M5 replaces the gather-and-pad attention with a paged kernel reading block tables directly.
- M6 adds chunked prefill, prefix sharing, preemption and swap, at which point reservations can overcommit.
