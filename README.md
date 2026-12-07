# Spindle

Spindle is a from-scratch LLM serving engine: a Rust scheduler and paged KV-cache allocator, a PyTorch + Triton model runner, an OpenAI-compatible API, benchmarked honestly against Hugging Face, vLLM and llama.cpp. Running open models cheaply and observably needs an engine you understand: why TTFT spiked, how much KV memory is wasted, what a batching policy costs. Spindle is built to answer those questions, and its write-ups show losses next to wins.

## Status

**M2 (continuous batching, block KV).** The Python model runner loads Qwen2.5-0.5B-Instruct with Spindle's own PyTorch forward pass and serves an OpenAI-style `POST /v1/chat/completions` on port 8802. Requests are scheduled by a continuous-batching scheduler (FIFO admission, worst-case block reservation) over a block-based KV allocator, and decoded together one step at a time. Greedy output is checked token for token against Hugging Face `generate`, both one at a time and batched (see [Results](#results)). There is no streaming, Prometheus metrics in Python, prefix caching or preemption yet, and the Rust gateway is still the M0 stub. The full blueprint, quality bar and milestone plan live in [AGENTS.md](AGENTS.md).

## Architecture

The planned components and how they connect. The gateway is a stub. The tokenizer adapter, model runner and a greedy-only sampler exist as the M1 Python reference; the scheduler and block KV allocator exist as M2 Python prototypes (the Rust port is M4).

```mermaid
flowchart LR
    client["client: OpenAI SDK<br/>planned"]
    gw["gw: HTTP gateway<br/>Rust, axum, SSE<br/>stub (M0)"]
    tok["tok: Tokenizer<br/>plus grammar masks<br/>adapter (M1), grammar planned"]
    sched["sched: Scheduler<br/>Rust: batching, preemption<br/>Python prototype (M2), no preemption"]
    kv["kv: KV block manager<br/>Rust: paging, radix cache<br/>Python block allocator (M2), no radix"]
    run["run: Model runner<br/>PyTorch, CUDA graphs<br/>Python reference (M1)"]
    kern["kern: Triton kernels<br/>paged attention<br/>planned"]
    samp["samp: Sampler<br/>logits processors, spec decode<br/>greedy only (M1)"]
    prom["prom: Prometheus + Grafana<br/>latency, KV usage<br/>planned"]
    bench["bench: Benchmark harness<br/>traces, JSON results<br/>planned"]

    client --> gw
    gw --> tok
    tok --> sched
    sched -- "alloc / free" --> kv
    sched -- batch --> run
    run --> kern
    run --> samp
    samp -- "tokens over SSE" --> gw
    sched --> prom
    bench -- load --> gw
```

## Run it on a Mac

Prerequisites: Rust via the official rustup installer, [uv](https://docs.astral.sh/uv/), and Docker. The pinned Rust toolchain installs itself from `rust-toolchain.toml` on first use.

Checks:

```sh
cd ~/spindle
rustc --version
uv --version
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cd ~/spindle/python/spindle_runner
uv sync --locked
uv run ruff check .
uv run pytest -q
```

Gateway (run the server in one tab, curl from another, stop it with Ctrl+C):

```sh
cd ~/spindle
cargo run -p spindle-server
curl -s http://127.0.0.1:8801/healthz
curl -s http://127.0.0.1:8801/metrics
```

A bad setting fails fast and names the variable:

```sh
SPINDLE_GATEWAY_PORT=abc cargo run -p spindle-server
```

Model runner tests, including the two that need the real model (the first run downloads it, see [Models](#models)):

```sh
cd ~/spindle/python/spindle_runner
uv run pytest -q -m real_model
```

Model runner server with the real model (first start downloads the weights; stop it with Ctrl+C):

```sh
cd ~/spindle
SPINDLE_PROVIDERS=local uv run --project python/spindle_runner spindle-runner-serve
```

From a second tab:

```sh
curl -s http://127.0.0.1:8802/v1/models
curl -s http://127.0.0.1:8802/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":32}'
```

Without `SPINDLE_PROVIDERS=local` the server runs the deterministic fake model (`spindle-fake`), which needs no download. Only greedy decoding is supported: `temperature` above 0, `top_p` below 1, `n` above 1, `stream: true` and `tools` return 400 naming the parameter.

Several requests at once (the runner batches them; send from a second tab while the server runs). Each `&` line starts a request in the background and `wait` returns when all three are done:

```sh
curl -s http://127.0.0.1:8802/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"Name a primary colour."}],"max_tokens":16}' &
curl -s http://127.0.0.1:8802/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"What is 2 + 2?"}],"max_tokens":16}' &
curl -s http://127.0.0.1:8802/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"Say hello in French."}],"max_tokens":16}' &
wait
```

Batching limits come from `.env` (see [.env.example](.env.example)): `SPINDLE_MAX_BATCH_SIZE` (default 8), `SPINDLE_MAX_QUEUE` (default 64; beyond it the server answers 429), `SPINDLE_KV_BLOCK_SIZE` (16) and `SPINDLE_KV_NUM_BLOCKS` (1024).

Golden correctness checks against Hugging Face `generate` (float32, CPU), one at a time (writes `results/m1/`) and batched (writes `results/m2/`):

```sh
cd ~/spindle
uv run --project python/spindle_runner python bench/golden.py
uv run --project python/spindle_runner python bench/golden.py --batched
```

M2 throughput benchmark (each takes several minutes on an 8 GB M2; run HF first and commit its result before running Spindle, see [bench/README.md](bench/README.md)):

```sh
uv run --project python/spindle_runner python bench/throughput_m2.py --engine hf
uv run --project python/spindle_runner python bench/throughput_m2.py --engine spindle
```

Prometheus and Grafana (add `--env-file .env` after `docker compose` if you copied `.env.example` to `.env` to change ports):

```sh
docker compose -f infra/docker-compose.yml up -d
curl -s http://127.0.0.1:9092/-/ready
docker compose -f infra/docker-compose.yml down
```

## Models

| Model | Revision (pinned) | License | Download |
| --- | --- | --- | --- |
| [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | `7ae557604adf67be50417f59c2c2f167def9a775` | apache-2.0 (ungated; checked through the Hugging Face API at M1) | 999,586,347 bytes (953 MiB) |

The weights are fetched once, at exactly the pinned revision and without any Hugging Face token, into the Hugging Face cache (`~/.cache/huggingface/hub` by default), outside the repository. The download size is the measured total of the fetched files (config, generation config, tokenizer files and the 988,097,824-byte `model.safetensors`). The checkpoint stores bfloat16 weights; the reference engine converts them to float32 on load.

## Ports

All ports bind to 127.0.0.1 and can be overridden from `.env` (see [.env.example](.env.example)). The compose project is named `spindle`.

| Service | Port | Variable |
| --- | --- | --- |
| Gateway | 8801 | `SPINDLE_GATEWAY_PORT` |
| Model runner, OpenAI-style API (M1) | 8802 | `SPINDLE_RUNNER_PORT` |
| Prometheus | 9092 | `PROMETHEUS_PORT` |
| Grafana | 3400 | `GRAFANA_PORT` |

## Results

Correctness: Spindle's greedy output matched Hugging Face `generate` token for token on 20 of 20 frozen prompts (861 tokens compared; float32, Mac CPU), one at a time ([results/m1/golden-mac-cpu.json](results/m1/golden-mac-cpu.json)) and batched ([results/m2/golden-batched-mac-cpu.json](results/m2/golden-batched-mac-cpu.json)).

Throughput (Mac CPU, Apple M2, float32; medians of 3 runs, against serial HF `generate` at 22.97 tokens/s): Spindle loses at concurrency 1 (20.28 tokens/s, 0.88x) and wins at 4 (30.19, 1.31x), 8 (44.05, 1.92x) and 16 (49.72, 2.16x). Sources: [results/m2/throughput-mac-cpu-spindle.json](results/m2/throughput-mac-cpu-spindle.json) and [results/m2/throughput-mac-cpu-hf-generate.json](results/m2/throughput-mac-cpu-hf-generate.json). Latency: no numbers yet. See [BENCHMARKS.md](BENCHMARKS.md); every number is backed by committed raw JSON in [results/](results/README.md) plus the exact command.

## How it is built

Built with AI coding tools; verified by tests and CI.

## License

MIT. See [LICENSE](LICENSE).
