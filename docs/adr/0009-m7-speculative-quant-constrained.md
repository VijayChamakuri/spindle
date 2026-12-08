# ADR 0009 — Speculative decoding, weight-only quantization, and constrained decoding

## Decision

**Speculative decoding (`SPINDLE_SPECULATIVE=off|ngram|draft`, default `off`, `K=4`).**
The Rust scheduler reserves up to `1 + min(K, remaining - 1)` KV slots per decoding sequence (falling back to 1 slot before preempting under pool pressure) and sends `max_draft` on `Decode`. The Python worker proposes up to `K` draft tokens through one `Drafter` interface (`NgramDrafter` matching trailing 3- or 2-grams over prompt + output; `DraftModelDrafter` running a smaller causal LM with its own paged KV), then scores `[last_token, *draft]` in one batched `PagedBatchView` forward pass. It accepts the longest matching greedy prefix plus one target token (stopping early on EOS, stop string, or schema completion), zeros rejected KV slots in the pool, and returns all accepted tokens per sequence. The Rust scheduler accepts the variable-length token group, truncates unused/rejected slots in `BlockAllocator` before publishing full blocks to the radix cache, and records drafted/accepted counters. On initial `sample=true` extend in speculative mode, the gateway includes the full prompt so drafters see cached prefixes and earlier chunks.

**Weight-only quantization (`SPINDLE_WEIGHTS=fp32|int8|int4`, default `fp32`).**
Decoder block linear projections (`wq, wk, wv, wo, gate, up, down`) are quantized symmetrically at load time from the bf16/fp32 checkpoint into `Int8Linear` (per output channel, `int8` weights + fp32/dtype scale) or `Int4Linear` (group size 128, signed `[-7, 7]` packed two nibbles per `uint8` + per-group scale), and dequantized inside `forward`. Embeddings, RMSNorms, and `lm_head` remain full precision.

**JSON-schema constrained decoding.**
`POST /v1/chat/completions` accepts OpenAI `response_format` (`type: "json_schema"`). The worker validates a regular schema subset (object with required properties and optional `additionalProperties: false`, string, integer, number, boolean, scalar enum, single-item-type array, no `$ref`/combinators/numeric or length bounds) and rejects unsupported features with HTTP 400 naming the feature. Each schema compiles to a character DFA with minimum-characters-to-accept distances; per-state allowed token sets are computed lazily from the tokenizer vocabulary and cached per schema. When approaching `max_tokens`, the mask restricts to tokens that leave room to close the JSON.

## Stop rule

- Speculative outputs equal greedy on all 20 golden prompts with `ngram`.
- Every constrained output validates against its schema (100%).
- Golden 20/20 and 861 tokens with everything off.
- Publish win or lose: `ngram` speedup and acceptance rate at c1 and c8; `int8` and `int4` resident weight memory, tokens/s at c1 and c8, and golden token match rate vs `fp32`; constrained vs unconstrained tokens/s at c1.

## Mac outcome

**Pass.** M7 ran on Gemini 4 Neon. All pairs ran back to back on `spindle-rust` (Apple M2 CPU, Qwen/Qwen2.5-0.5B-Instruct, `float32`, 1 warmup + 3 measured runs, 64-token cap) from clean commit `18ec1b9` (`quantization.json` and `constrained.json` report `git_dirty: true` only because `speculative.json` had already been written to `results/m7/` during the same `bench/m7.py` invocation).

- **Golden (all off):** 20/20 prompts, 861 tokens. [Speculative JSON](../../results/m7/speculative.json)
- **Speculative (`ngram`, K=4):** 20/20 prompts (861 tokens) matched greedy; 29.8% draft acceptance (154/517 per run). At c1, 19.30 vs 20.06 tokens/s (0.962x, loss); at c8, 51.50 vs 42.14 tokens/s (1.222x, win; ITL p99 260.99 vs 446.55 ms).
- **Quantization:** resident weight memory dropped from 1884.6 MiB (`fp32`) to 862.0 MiB (`int8`, -54.3%) and 700.9 MiB (`int4`, -62.8%). Golden match vs `fp32`: 12/20 prompts (75.87% tokens) for `int8`, 4/20 (17.72% tokens) for `int4`. The token match rate is position by position, so one early divergence counts every later token as a miss; median first-divergence position (0-based token index among diverging prompts) is `—` for `fp32` (0/20), `29.0` (min 3 / max 52) for `int8` (8/20), and `2.5` (min 0 / max 10) for `int4` (16/20). Eager CPU dequantization lost throughput at c1 (`int8` 15.79 vs 20.96 = 0.753x; `int4` 6.57 = 0.313x); at c8, `int8` reached near-parity (47.50 vs 47.85 = 0.993x) while `int4` stayed slower (25.99 = 0.543x). [Quantization JSON](../../results/m7/quantization.json)
- **Constrained decoding:** 480/480 (100%) valid across 24 committed schemas and 20 golden prompts. At c1, 20.16 vs 20.68 tokens/s (0.975x, 2.5% overhead). [Constrained JSON](../../results/m7/constrained.json)
