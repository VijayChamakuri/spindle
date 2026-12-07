# Spindle

Spindle is a from-scratch LLM serving engine: a Rust scheduler and paged KV-cache allocator, a PyTorch + Triton model runner, an OpenAI-compatible API, benchmarked honestly against Hugging Face, vLLM and llama.cpp. Running open models cheaply and observably needs an engine you understand: why TTFT spiked, how much KV memory is wasted, what a batching policy costs. Spindle is built to answer those questions, and its write-ups show losses next to wins.

## Status

**M1 (Python reference engine).** The Python model runner loads Qwen2.5-0.5B-Instruct with Spindle's own PyTorch forward pass and a hand-written contiguous KV cache, decodes greedily one request at a time, and serves an OpenAI-style `POST /v1/chat/completions` on port 8802. Its greedy output is checked token for token against Hugging Face `generate` (see [Results](#results)). There is no batching, paging, streaming or throughput measurement yet, and the Rust gateway is still the M0 stub. The full blueprint, quality bar and milestone plan live in [AGENTS.md](AGENTS.md).

## Architecture

The planned components and how they connect. The gateway is a stub; the tokenizer adapter, model runner and a greedy-only sampler exist as the M1 Python reference.

```mermaid
flowchart LR
    client["client: OpenAI SDK<br/>planned"]
    gw["gw: HTTP gateway<br/>Rust, axum, SSE<br/>stub (M0)"]
    tok["tok: Tokenizer<br/>plus grammar masks<br/>adapter (M1), grammar planned"]
    sched["sched: Scheduler<br/>Rust: batching, preemption<br/>planned"]
    kv["kv: KV block manager<br/>Rust: paging, radix cache<br/>planned"]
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

Golden correctness check against Hugging Face `generate` (float32, CPU; writes `results/m1/`):

```sh
cd ~/spindle
uv run --project python/spindle_runner python bench/golden.py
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

Correctness (M1): Spindle's greedy output matched Hugging Face `generate` token for token on 20 of 20 frozen prompts (861 tokens compared; float32, Mac CPU), from [results/m1/golden-mac-cpu.json](results/m1/golden-mac-cpu.json). Throughput and latency: no numbers yet. See [BENCHMARKS.md](BENCHMARKS.md); every number is backed by committed raw JSON in [results/](results/README.md) plus the exact command.

## How it is built

Built with AI coding tools; verified by tests and CI.

## License

MIT. See [LICENSE](LICENSE).
