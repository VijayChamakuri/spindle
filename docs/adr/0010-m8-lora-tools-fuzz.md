# ADR 0010 — Multi-LoRA, tool calling, embeddings, API fuzzing, and graceful shutdown

## Decision

**Multi-LoRA (`SPINDLE_LORA_DIR`, `POST /v1/adapters`, `DELETE /v1/adapters/NAME`).**
The worker loads PEFT directories (`adapter_config.json` and `adapter_model.safetensors`, mapping `self_attn.{q,k,v,o}_proj` and `mlp.{gate,up,down}_proj` to Spindle's block projections) from `SPINDLE_LORA_DIR` at startup and dynamically at runtime. LoRA requires `SPINDLE_SPECULATIVE=off` and `SPINDLE_WEIGHTS=fp32`; other combinations fail fast at startup and on load. Each batch constructs a `LoraBatch` grouping token indices per active adapter and adds `((x[idx] @ A.T) @ B.T) * (alpha / r)` to the base linear output, skipping the loop when no adapter is active. The Rust `BlockAllocator` roots its radix tree by monotonic adapter namespace (`0` for base, incremented on every adapter load) so sequences never share KV blocks across adapters or across reloads. `DELETE /v1/adapters/NAME` marks the adapter draining on the Rust engine thread (rejecting new admissions with 404) and waits until all running and waiting sequences using that adapter finish before unloading on the worker. Test adapters are generated locally with fixed seeds by `scripts/make_test_adapters.py`.

**Tool calling and embeddings.**
`POST /v1/chat/completions` accepts OpenAI `tools`, `tool_choice` (`auto`, `none`, `required`, named), `role: "tool"` messages, and assistant `tool_calls`. In `auto` mode, the worker passes `tools` into Qwen2.5's chat template and the gateway parses `<tool_call>...</tool_call>` blocks into OpenAI `tool_calls` with `finish_reason: "tool_calls"` (buffering only tag prefixes when streaming). In `required` and named modes, the worker appends `<tool_call>\n` to the prompt and compiles a union DFA over `{"name": ..., "arguments": <tool_schema>}` using the M7 JSON-schema masker; the gateway streams incremental `tool_calls` argument deltas and validates completion. `POST /v1/embeddings` runs a forward pass returning the L2-normalized mean of `final_norm` hidden states in OpenAI list shape.

**API fuzzing.**
`crates/spindle-server/tests/fuzz.rs` drives a structure-aware `proptest` fuzzer over `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/adapters`, tools, `response_format`, and malformed bodies against the fake worker (`spindle-fake`), covering the HTTP and parsing layers rather than the model forward pass. A crash is any HTTP 5xx, panic, timeout over 30 s, or process exit. Committed seeds under `fuzz/corpus/` replay in CI against both the Rust router and the live gateway + fake worker; the seeded 20,000-iteration run executes locally against live processes.

**Graceful shutdown.**
On `SIGTERM` or `SIGINT`, `AppState` sets `draining` so middleware rejects new requests with HTTP 503 while an `InFlightGuard` (moved into SSE streams) keeps the process alive until all in-flight responses finish or the 30 s drain timeout elapses, then shuts down the engine and exits 0.

## Stop rule

- LoRA greedy outputs match manual merged Hugging Face weights token for token on all 20 golden prompts, and mixed batches match solo runs.
- Hot swap during a c8 run drops 0 requests and preserves base-model tokens.
- 20,000 seeded fuzz iterations finish with 0 open crashes.
- Shutdown test completes the in-flight stream, rejects new requests with 503, and exits 0.
- Golden with everything off matches 20/20 prompts and 861 tokens.
- Publish win or lose: adapter load and unload latency (median of 5), c8 throughput with 0, 1, and 4 adapters mixed in the batch vs base in the same session, and fuzz iterations and crashes found/fixed.

## Mac outcome

**Pass.** Measured on `spindle-rust` (Apple M2 CPU, Qwen/Qwen2.5-0.5B-Instruct, `float32`) from clean commit `47bf1cf` (`git_dirty: false` across all three result files, Gemini 4 Neon).

- **Golden (all off):** 20/20 prompts, 861 tokens. [LoRA JSON](../../results/m8/lora.json)
- **LoRA correctness and hot swap:** `lora_0` (20/20, 691 tokens, 19 differing from base) and `lora_1` (20/20, 978 tokens, 19 differing from base) matched manual merged HF weights token for token; mixed batch `[base, lora_0, lora_1]` matched solo runs; c8 hot swap dropped 0 requests with 0 base-token mismatches. Adapter load median: 3.14 ms (2.86 / 20.35); unload median: 1.28 ms (1.22 / 1.73).
- **Multi-LoRA c8 throughput (same session, 1 warmup + 3 runs, 64-token cap):** base (0 adapters) 38.82 tok/s (38.16 / 43.05); 1 adapter mixed 36.49 tok/s (31.31 / 42.77, 0.940x, loss); 4 adapters mixed 41.72 tok/s (40.59 / 45.53, 1.075x).
- **Tools and embeddings:** 8/8 committed tool-calling cases (all 4 `tool_choice` modes, streaming and non-streaming) passed schema validation; `/v1/embeddings` matched HF fp32 mean-pooled normalized reference with max abs diff `0.00e+00` (limit `1e-4`).
- **Fuzzing:** 20,000 seeded iterations completed in 12.26 s with 0 crashes found, 0 fixed, 0 open, and both gateway and worker alive (22 corpus seeds). [Fuzz JSON](../../results/m8/fuzz.json)
- **Graceful shutdown:** in-flight 16-token stream completed with `[DONE]` in 2075.8 ms after `SIGTERM`, new request received HTTP 503, and the gateway exited 0. [Shutdown JSON](../../results/m8/shutdown.json)
