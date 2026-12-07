# bench/

From M3 this directory holds the benchmark harness: a reproducible load generator that replays request traces against the gateway at fixed concurrency levels, the traces and frozen prompt sets themselves, and runner scripts that drive the baselines (Hugging Face generate, vLLM and llama.cpp) on the same hardware and prompts. Every script writes raw JSON into `results/` following the schema in `results/README.md`. Nothing lives here yet.
