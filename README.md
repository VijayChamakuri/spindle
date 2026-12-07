# Spindle

Spindle is a from-scratch LLM serving engine: a Rust scheduler and paged KV-cache allocator, a PyTorch + Triton model runner, an OpenAI-compatible API, benchmarked honestly against Hugging Face, vLLM and llama.cpp. Running open models cheaply and observably needs an engine you understand: why TTFT spiked, how much KV memory is wasted, what a batching policy costs. Spindle is built to answer those questions, and its write-ups show losses next to wins.

## Status

**M3 (HTTP streaming and latency).** The Python runner serves greedy chat completions
as JSON or server-sent events. Its continuous-batching scheduler feeds Spindle's PyTorch
Qwen2 forward pass from a paged KV pool. The runner exposes Prometheus metrics, and
the HTTP benchmark compares it with serial Hugging Face `generate`. The project
blueprint and milestone plan live in [AGENTS.md](AGENTS.md).

## Architecture

```mermaid
flowchart LR
    subgraph current["Implemented through M3"]
        client["OpenAI client"]
        bench["HTTP load generator"]
        gw["Rust gateway stub<br/>health and metrics"]
        http["Python HTTP runner<br/>JSON and SSE"]
        tok["Chat tokenizer"]
        sched["Python continuous-batching scheduler"]
        kv["Block KV pool"]
        model["PyTorch Qwen2<br/>gather-and-pad attention"]
        prom["Prometheus"]
        hf["Hugging Face serial baseline"]
        client --> http
        bench --> http
        bench --> hf
        http --> tok --> sched
        sched --> kv
        sched --> model
        kv --> model
        model --> http
        prom --> gw
        prom --> http
    end
    subgraph upcoming["Planned"]
        forward["Gateway forwarding (M4)"]
        rust["Rust scheduler and allocator (M4)"]
        triton["Triton paged attention (M5)"]
        forward --> rust
    end
    gw -.-> forward
    model -.-> triton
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

Without `SPINDLE_PROVIDERS=local` the server runs the deterministic fake model (`spindle-fake`), which needs no download. The runner supports greedy decoding with one choice.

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

### Try streaming and metrics with the fake provider

Start the runner from the repository root in one terminal.

```sh
SPINDLE_PROVIDERS=fake uv run --project python/spindle_runner spindle-runner-serve
```

From a second terminal, stream a response with usage and inspect the runner's metrics.

```sh
curl -fsS -N http://127.0.0.1:8802/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"spindle-fake","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true},"max_tokens":4}'
curl -fsS http://127.0.0.1:8802/metrics | grep '^spindle_runner_'
uv run --project python/spindle_runner python bench/loadgen.py --url http://127.0.0.1:8802/v1/chat/completions --model spindle-fake --concurrency 4
```

To check the scrape, keep the runner up and start Prometheus and Grafana. Allow
one scrape interval, then inspect the `spindle-runner` target for `health: up`.
Add `--env-file .env` after `docker compose` if you changed the compose port defaults.

```sh
docker compose -f infra/docker-compose.yml up -d
curl -fsS http://127.0.0.1:9092/api/v1/targets
docker compose -f infra/docker-compose.yml down
```

The benchmark driver runs the pinned local model and the Hugging Face baseline
sequentially. See [bench/README.md](bench/README.md).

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
| Model runner, OpenAI-style API | 8802 | `SPINDLE_RUNNER_PORT` |
| Hugging Face baseline, benchmark only | 8803 | `SPINDLE_HF_BASELINE_PORT` |
| Prometheus | 9092 | `PROMETHEUS_PORT` |
| Grafana | 3400 | `GRAFANA_PORT` |

## Results

The generated benchmark report includes greedy parity checks, the in-process
throughput baseline, and the Mac HTTP comparison with throughput, TTFT, inter-token
latency and end-to-end latency. Each table links to the result JSON and exact
reproduction command. [BENCHMARKS.md](BENCHMARKS.md)

## How it is built

Built with AI coding tools; verified by tests and CI.

## License

MIT. See [LICENSE](LICENSE).
