# Spindle v0.2.0

## What changed

- OpenAI clients can send `temperature` (0 to 2), `top_p` (greater than 0, at most 1), and an integer `seed` to `/v1/chat/completions` and get sampled output.
- `temperature` 0 or omitted stays greedy and unchanged. Every existing golden and benchmark still applies.
- Each sampled request gets its own `torch.Generator`. A given `seed` makes the output repeatable; without one, the worker seeds from the OS once per request.
- With a JSON schema or forced tool call, the grammar mask is applied first and the sampler picks among the allowed tokens.
- Design: [ADR 0013](adr/0013-m10-sampling.md).

## Measured

| Benchmark | Result | Hardware, model, precision, commit |
| --- | --- | --- |
| Greedy golden (0.5B) | `20/20` prompts (`861` tokens) | Mac CPU (Apple M2), Qwen2.5-0.5B-Instruct, fp32, `0cba6c0` |

Raw data and command: [results/m10/sampling-mac.json](../results/m10/sampling-mac.json).
