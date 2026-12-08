# ADR 0013 — Temperature, top-p, and seeded sampling

## Decision

- `/v1/chat/completions` accepts `temperature` (0 to 2), `top_p` (greater than 0, at most 1), and an optional 64-bit integer `seed`. Out-of-range values return 400 with the OpenAI parameter name, in the Rust gateway and the Python parser.
- `temperature` 0 or omitted is greedy, whatever `top_p` is. Greedy requests keep the argmax path, the batched decode path, and CUDA graphs unchanged, so goldens and earlier benchmarks still hold.
- The worker's `/prepare` returns a `sampling` object only when `temperature` is above 0. The gateway forwards it on the request's sampling `Extend` and the worker keeps it on that request's `Completion`. The Rust scheduler does not see it.
- One function replaces argmax for sampled requests: softmax of `logits / temperature`, a top-p (nucleus) mask over the sorted probabilities, and `torch.multinomial` with the request's own `torch.Generator`. A given `seed` seeds that generator, so the same request and seed return the same tokens. Without a seed, it is seeded once per request from `os.urandom`.
- A batch with any sampled request decodes through the logits path. Greedy rows in that batch still take argmax of their logits.
- Constrained decoding applies the grammar mask first and then samples among the allowed tokens.
- Sampled requests get no speculative draft and decode one token per step. Rejection sampling is not implemented.
- Standalone mode (`SPINDLE_RUNNER_MODE=standalone`) stays greedy and returns 400 for `temperature` above 0.

## Measurement

Mac CPU (Apple M2, Qwen2.5-0.5B-Instruct float32, `0cba6c0`), c8, 64-token cap, M8 throughput trace, 1 warmup and 3 measured runs per mode. Stop rule set before the run: median sampled tokens/s at least `0.90x` median greedy. Measured: `26.73` vs `41.33` tok/s, `0.647x`. **Miss.** The greedy golden in the same session matched `20/20` (`861` tokens). Raw data: `results/m10/sampling-mac.json`.

Likely causes (not profiled): sampled batches run the full logits path instead of the batched decode path, and every sampled token sorts the full vocabulary.
