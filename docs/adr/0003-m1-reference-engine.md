# ADR 0003: M1 Python reference engine

- Status: Accepted
- Date: 2026-12-07

## Context

M1 builds the reference every later milestone is measured against: a Python engine that loads one small open model, runs our own forward pass with a hand-written KV cache, decodes greedily and serves an OpenAI-style chat completions endpoint. Later milestones (batching, paging, the Rust scheduler, Triton kernels) must keep its outputs token-for-token identical, so its correctness gate has to be strict and reproducible on the author's Mac.

The served model is `Qwen/Qwen2.5-0.5B-Instruct` at revision `7ae557604adf67be50417f59c2c2f167def9a775`. At M1 the Hugging Face API reported it ungated with license `apache-2.0`.

## Decisions

### Our own forward pass, not transformers modeling code

`spindle_runner.model` implements the Qwen2 architecture in plain PyTorch: config parsed from the checkpoint's `config.json`; token embedding; RMSNorm (computed in float32); rotary position embedding with the checkpoint's `rope_theta`; grouped-query attention with q/k/v biases; SwiGLU MLP; final norm; an output head tied to the embedding when `tie_word_embeddings` is true. Weights are read straight from the safetensors files and renamed with an explicit mapping. Any missing, unexpected or wrongly shaped tensor fails loading. Unsupported options (sliding-window attention, `rope_scaling`, a non-default `rope_type`, non-full-attention `layer_types`, a non-SiLU activation, an inconsistent `head_dim`) are rejected rather than silently computed differently.

Why: every later milestone changes how this computation is scheduled and stored (paged KV in M2/M4, Triton paged attention in M5, prefix sharing in M6). That is only possible when we own the forward pass and its cache interface. Wrapping `transformers` modeling code would hide exactly the parts Spindle exists to change.

transformers is used only for the tokenizer and chat template (`HFTokenizer`), and as the reference in tests and `bench/golden.py`. It is never in the engine's forward pass.

### Hand-written contiguous KV cache

`KVCache` preallocates, per layer, keys and values shaped `(num_kv_heads, max_seq_len, head_dim)` for one request (prompt length plus `max_new_tokens`), with an explicit `length`, `write`/`advance` and filled views. Prefill processes the whole prompt in one forward call; decode processes one token per step. There is no paging: M2 brings block-based allocation.

### Float32 on CPU is the golden reference

The golden gate compares our greedy output with Hugging Face `generate` in float32 on CPU. Half precision (bfloat16, float16) and the MPS backend change rounding and kernel summation order, which can flip an argmax between two close logits and make a correct engine look wrong (or hide a real bug behind noise). `SPINDLE_DEVICE=mps` and `SPINDLE_DTYPE=bfloat16|float16` are allowed for running the server, but they are not the golden gate.

The reference must be pure greedy. The checkpoint's `generation_config.json` sets sampling defaults including `repetition_penalty: 1.1`, and transformers merges those into a passed config and applies the penalty even with `do_sample=False`. The reference therefore *replaces* the model's generation config with one that sets only `do_sample=False`, `max_new_tokens` and the checkpoint's eos/pad ids. M1 found this the hard way: with the merged config one real-model test prompt diverged at its third token. Both models' logits were bit-identical (max difference 0.0) and both ranked the same token first; HF `generate` picked another only because of the penalty.

### Test tolerance

On tiny random-weight Qwen2 models (2 layers, hidden 64, 4 heads, 2 KV heads, vocab 512, init std 0.2, tied and untied), our prefill logits must match transformers within `atol=1e-4, rtol=1e-4` in float32 on CPU. The same tolerance applies to cached decode versus full recompute. Observed differences were around 1e-6; the margin allows for summation-order differences between kernels and thread counts. Greedy token ids must match exactly, both on the tiny models (every CI run) and on the real model (`bench/golden.py` and the `real_model` tests, run on the Mac).

### Provider protocol reshaped

`ModelProvider.generate_greedy(prompt_token_ids, max_new_tokens, should_stop=None)` now returns a `GenerationResult` (new token ids plus `finish_reason` `stop` or `length`) instead of a bare list. The optional `should_stop` callback lets the server end generation on a stop string without decoding past it. An eos token is included in the returned ids, as Hugging Face `generate` does. `FakeModelProvider` implements the same protocol, with optional eos ids.

### Python server on port 8802, one request at a time

`spindle-runner-serve` (FastAPI + uvicorn) serves `POST /v1/chat/completions` (non-streaming, greedy only), `GET /v1/models` and `GET /healthz` on `SPINDLE_RUNNER_BIND_ADDR:SPINDLE_RUNNER_PORT` (default `127.0.0.1:8802`, the port ADR 0001 reserved for the worker). It is the public API until the Rust gateway takes it over. How the Rust gateway and the Python runner talk is still open and is decided in an ADR at M4.

Generation runs in a worker thread behind a single lock, so requests are decoded one at a time and concurrent requests queue. M2 replaces this with continuous batching.

Sampling parameters that would change the output are rejected with 400 `invalid_request_error`, naming the parameter, instead of being ignored: `temperature > 0`, `top_p < 1`, `n > 1`, `stream: true` and `tools`. An unknown model gives 404 `model_not_found`. Prompt and completion text are never logged.

### CPU-only torch in CI

uv resolves `torch` from the official PyTorch CPU wheel index (`https://download.pytorch.org/whl/cpu`) on Linux, through an explicit index scoped with a `sys_platform == 'linux'` marker. On macOS it comes from PyPI. CI therefore never downloads CUDA wheels. The lock covers only macOS and Linux (`tool.uv.environments`). CI downloads no model weights: every test that needs the real checkpoint is marked `real_model` and deselected by default.

## Consequences

- `bench/golden.py` and its committed JSON are the correctness baseline. Later milestones re-run it and must still match on every prompt.
- Adding another architecture means a new model module and loader mapping, not a configuration switch.
- Throughput and latency of this engine are not measured in M1 (M3 adds the load generator).
