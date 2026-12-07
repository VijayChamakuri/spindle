# bench/

## Golden correctness check (M1)

`golden.py` compares Spindle's greedy decode with Hugging Face `generate` token for token. It uses the frozen prompt set `prompts/golden_v1.jsonl` (20 chat prompts: short facts, lists, code, arithmetic, multi-turn chats, system prompts and non-English prompts), float32 on CPU and up to 64 new tokens, at the pinned model revision. It writes `results/m1/golden-mac-cpu.json` (schema in `results/README.md`) plus per-prompt token ids, and exits non-zero if any prompt mismatches. Run it from the repository root:

```sh
uv run --project python/spindle_runner python bench/golden.py
```

The prompt set is frozen: prompts are never edited or dropped to make a run pass. A new set gets a new file name (`golden_v2.jsonl`).

## Coming in M3

A reproducible load generator that replays request traces against the server at fixed concurrency levels, the traces themselves, and runner scripts that drive the baselines (Hugging Face generate, vLLM and llama.cpp) on the same hardware and prompts. Every script writes raw JSON into `results/` following the schema in `results/README.md`.
