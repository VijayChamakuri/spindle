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

## HTTP streaming and latency, M3

Run the Hugging Face reference server from the repository root. It reuses the
pinned cache and serves streaming chat on `127.0.0.1:8803`. Requests wait for one
generation lock, so queue time is part of client TTFT.

```sh
uv run --project python/spindle_runner python bench/hf_server.py
```

Point the load generator at a full chat completions URL. The endpoint must
emit final usage via `stream_options.include_usage`. The default trace is
`bench/prompts/throughput_v1.jsonl`; use `--trace` to replay another JSONL file
with unique ids and chat message arrays. The load generator emits JSON to stdout.

```sh
uv run --project python/spindle_runner python bench/loadgen.py --url http://127.0.0.1:8803/v1/chat/completions --model Qwen/Qwen2.5-0.5B-Instruct --concurrency 4
```

For the fixed Mac sweep, stop any manually started servers and use a clean
checkout. The driver starts and stops each model server in turn, verifies
per-prompt token counts, and writes both summaries and per-request samples to
`results/m3/`. Commit those results, then regenerate the tables.

```sh
uv run --project python/spindle_runner python bench/latency_m3.py
uv run --project python/spindle_runner python scripts/gen_benchmarks.py
```

The driver uses float32 CPU weights from the cache, the same chat template
and greedy token cap for both engines, and the frozen throughput trace. The
settings and timing definitions are recorded in [ADR 0005](../docs/adr/0005-m3-streaming-metrics-latency.md).

## Rented GPU comparison runbook (M9)

Single unattended GPU session (`180` min deadline, `30 GB` free-disk floor). Set `SPINDLE_GPU_HOURLY_USD` to the rented box's USD/hr rate before starting a real run; `bash scripts/gpu_m9.sh` refuses a real run without it, while `--dry-run` works without it. See [ADR 0011](../docs/adr/0011-m9-gpu-comparison-and-gate.md) and [ADR 0012](../docs/adr/0012-m9b-a10-comparison.md).

1. Launch a single-GPU instance with >= 24 GB VRAM (Ubuntu, CUDA driver compatible with CUDA 13.2, >= 60 GB disk).
2. SSH into the box and clone the repo at the target commit:
   ```sh
   ssh ubuntu@GPU_HOST
   git clone https://github.com/VijayChamakuri/spindle.git
   cd spindle
   ```
3. Run the unattended harness inside `tmux` so an SSH drop does not abort the run:
   ```sh
   tmux new -s m9
   SPINDLE_GPU_HOURLY_USD=HOURLY_RATE_USD bash scripts/gpu_m9.sh
   ```
4. Wait for the final lines printing `SHA256`, `SCP`, elapsed minutes, and cost, then copy the tarball to your Mac:
   ```sh
   scp ubuntu@GPU_HOST:~/m9-results.tgz .
   ```
5. Terminate the GPU instance immediately in the provider console and verify billing stopped.
6. Extract `m9-results.tgz` into the repo root, run `uv run --project python/spindle_runner python scripts/gen_benchmarks.py`, and run `uv run --project python/spindle_runner python scripts/bench_gate.py`.

The `m9` regression baseline under `results/baseline/m9` is for an NVIDIA A10 24 GB only.
