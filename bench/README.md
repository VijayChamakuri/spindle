# bench/

## Golden correctness check (M1)

`golden.py` compares Spindle's greedy decode with Hugging Face `generate` token for token. It uses the frozen prompt set `prompts/golden_v1.jsonl` (20 chat prompts: short facts, lists, code, arithmetic, multi-turn chats, system prompts and non-English prompts), float32 on CPU and up to 64 new tokens, at the pinned model revision. It writes `results/m1/golden-mac-cpu.json` (schema in `results/README.md`) plus per-prompt token ids, and exits non-zero if any prompt mismatches. Run it from the repository root:

```sh
uv run --project python/spindle_runner python bench/golden.py
```

The prompt set is frozen: prompts are never edited or dropped to make a run pass. A new set gets a new file name (`golden_v2.jsonl`).

The batched mode (M2) submits all 20 prompts at once to the continuous-batching engine (max batch 8, block KV pool) and compares against the same reference. It writes `results/m2/golden-batched-mac-cpu.json` plus per-prompt token ids:

```sh
uv run --project python/spindle_runner python bench/golden.py --batched
```

On a mismatch both modes record the first differing token index and, at that position, the top-2 logit gap of both models.

## Throughput, M2 (`throughput_m2.py`)

Spindle's continuous batching against one-at-a-time Hugging Face `generate`, in-process (no HTTP). Trace: `prompts/throughput_v1.jsonl` (32 chat prompts, frozen like the golden set). Settings: greedy, max 64 new tokens, float32, CPU. 4 warmup requests are excluded before every run, and there are 3 runs per setting. Spindle runs a closed loop at concurrency 1, 4, 8 and 16 with max batch 16. Throughput is output tokens divided by wall clock (ADR 0002), and the ratio uses the HF serial median at every level.

Run HF first (Spindle's ratios read its committed JSON), each in its own process, with nothing else heavy running. Commit each result before running the next, because the scripts refuse to record from a dirty tree:

```sh
uv run --project python/spindle_runner python bench/throughput_m2.py --engine hf
uv run --project python/spindle_runner python bench/throughput_m2.py --engine spindle
```

`--profile-decode-step` prints the top 15 ops of one batched decode step at concurrency 8 (used only under the stop rule in ADR 0004).

`_common.py` holds the shared git, hardware and software stamps every result file carries.

## Coming in M3

An HTTP load generator that replays request traces against the server at fixed concurrency levels, the traces themselves, and runner scripts that drive the baselines (Hugging Face generate, vLLM and llama.cpp) on the same hardware and prompts. Every script writes raw JSON into `results/` following the schema in `results/README.md`.
