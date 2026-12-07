# Spindle

Spindle is a from-scratch LLM serving engine: a Rust scheduler and paged KV-cache allocator, a PyTorch + Triton model runner, an OpenAI-compatible API, benchmarked honestly against Hugging Face, vLLM and llama.cpp. Running open models cheaply and observably needs an engine you understand: why TTFT spiked, how much KV memory is wasted, what a batching policy costs. Spindle is built to answer those questions, and its write-ups show losses next to wins.

## Status

**M0 (foundation).** Nothing is measured yet. The gateway is a stub that serves `/healthz` and `/metrics`; there is no model, tokenizer, scheduler or KV allocator yet. The full blueprint, quality bar and milestone plan live in [AGENTS.md](AGENTS.md).

## Architecture

The planned components and how they connect. Only the gateway exists today, as a stub.

```mermaid
flowchart LR
    client["client: OpenAI SDK<br/>planned"]
    gw["gw: HTTP gateway<br/>Rust, axum, SSE<br/>stub (M0)"]
    tok["tok: Tokenizer<br/>plus grammar masks<br/>planned"]
    sched["sched: Scheduler<br/>Rust: batching, preemption<br/>planned"]
    kv["kv: KV block manager<br/>Rust: paging, radix cache<br/>planned"]
    run["run: Model runner<br/>PyTorch, CUDA graphs<br/>planned"]
    kern["kern: Triton kernels<br/>paged attention<br/>planned"]
    samp["samp: Sampler<br/>logits processors, spec decode<br/>planned"]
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

Prometheus and Grafana (add `--env-file .env` after `docker compose` if you copied `.env.example` to `.env` to change ports):

```sh
docker compose -f infra/docker-compose.yml up -d
curl -s http://127.0.0.1:9092/-/ready
docker compose -f infra/docker-compose.yml down
```

## Ports

All ports bind to 127.0.0.1 and can be overridden from `.env` (see [.env.example](.env.example)). The compose project is named `spindle`.

| Service | Port | Variable |
| --- | --- | --- |
| Gateway | 8801 | `SPINDLE_GATEWAY_PORT` |
| Model-runner worker (reserved, unused) | 8802 | `SPINDLE_WORKER_PORT` |
| Prometheus | 9092 | `PROMETHEUS_PORT` |
| Grafana | 3400 | `GRAFANA_PORT` |

## Results

See [BENCHMARKS.md](BENCHMARKS.md): no numbers yet. Every number will be backed by committed raw JSON in [results/](results/README.md) plus the exact command.

## How it is built

Built with AI coding tools; verified by tests and CI.

## License

MIT. See [LICENSE](LICENSE).
