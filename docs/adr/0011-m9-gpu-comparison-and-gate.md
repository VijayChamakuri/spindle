# ADR 0011 — M9 GPU comparison harness, profiler, and regression gate

## Decision

**M9 split (M9a / M9b).**
M9 is split into two PRs so zero GPU spend is wasted debugging scripts on a rented box. M9a builds and dry-runs the GPU comparison harness, profiler tooling, benchmark renderer, and regression gate on Mac ($0). M9b runs `bash scripts/gpu_m9.sh` on a rented NVIDIA RTX A6000, commits `results/m9/` and the GPU baseline, and publishes the write-up and `v0.1` release tag (tagged by the author).

**Pinned models and engines.**
- `Qwen/Qwen2.5-7B-Instruct` at `a09a35458c702b33eeacc393d103063234e8bc28` (`bfloat16`), downloaded once into the shared Hugging Face cache. `llama.cpp` converts that same local checkpoint on-box via `convert_hf_to_gguf.py --outtype bf16` (falling back to `f16` and recording the actual dtype; no third-party GGUF downloads).
- `Qwen/Qwen2.5-0.5B-Instruct` at `7ae557604adf67be50417f59c2c2f167def9a775` (`float32`) for the GPU golden gate.
- Spindle GPU venv: `torch==2.15.0`, `triton==3.9.0`, `ninja==1.13.2`, `flashinfer-python==0.7.6.post1`, `py-spy==0.4.4`.
- vLLM separate venv (`results/tmp/m9-gpu/vllm-venv`): `vllm==0.34.0` (isolated because it requires `torch==2.14.0`).
- `llama.cpp`: tag `b13065` (`5bc3f57a4c96b5dc1e3537404643a969db190c2e`), compiled with `-DGGML_CUDA=ON`, served with `-c 65536 -np 32` (`2048` tokens per slot).
- Rust profiler: `flamegraph@0.6.15` (`cargo-flamegraph`).

**Fairness rules.**
All four engines (`HF generate`, `Spindle Rust`, `vLLM`, `llama.cpp`) serve `POST /v1/chat/completions` on the same frozen `bench/prompts/throughput_v1.jsonl` trace and chat messages, with `temperature: 0`, `max_tokens: 64`, `stream: true`, `stream_options.include_usage: true`, and `ignore_eos: true` so every engine generates equal output lengths where supported. The client records actual `output_tokens` and per-prompt `prompt_tokens` from SSE usage frames and flags any prompt-length mismatch across engines. Spindle, vLLM, and llama.cpp run 1 warmup + 3 measured runs at c1, c8, c16, and c32; HF serial `generate` runs at c1 and c8 only (1200 s stage budget) because serial decoding is too slow for the full grid within the rental window. All engines report min/median/max throughput, TTFT p50/p99, and ITL p50/p99, with ratios vs HF and vs vLLM published even when below 1.0.

**Cost guard and stage order.**
`bench/m9_run.py` reuses `bench/m5_run.py`'s stage runner with a 180-minute global deadline (`$1.09/hr`, <= `$3.27` ceiling) and a 30 GB free-disk floor checked before downloads. Each comparison engine runs in its own process group, is stopped with `SIGTERM` (30 s grace) then `SIGKILL`, and the harness polls `nvidia-smi` until GPU memory drops below 2000 MiB before starting the next engine. Correctness runs first: if the 0.5B FP32 GPU golden misses 20/20 (861 tokens), the run aborts before paid comparison benchmarks. The four-engine comparison and a checkpoint tarball run next; Spindle-only 7B extras (KV waste, `shared_prefix_v1`, chunked prefill c16, `ngram` K=4 speculative, FlashInfer vs SDPA vs Triton kernel grid) and the profiler (`py-spy` SVG, Rust flamegraph SVG, `torch.profiler` top-20 CUDA kernels JSON) run after. If the deadline hits, remaining stages are skipped as `"not run"` and `finally:` still stamps all JSON, writes `summary.json`, archives `~/m9-results.tgz`, and prints the `scp` command, elapsed minutes, and estimated cost.

**Regression gate ($0, no scheduled GPU job).**
GitHub-hosted runners have no GPU, and renting a GPU on a cron schedule violates the $0 CI rule. Instead, `scripts/bench_gate.py` compares candidate result JSONs against `results/baseline/` and fails if any `tokens/s` throughput drops or any `ms` `ttft_p99` rises by more than `DEFAULT_TOLERANCE = 0.10` (10%), or if a baseline metric is missing. CI runs `bench_gate.py` on every PR against committed JSON (seeded now from `results/m8/lora.json`; M9b adds the GPU baseline), and `.github/workflows/bench-gate.yml` runs the same gate via `workflow_dispatch` on an uploaded GPU results tarball.
