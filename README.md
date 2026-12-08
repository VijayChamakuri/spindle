# Spindle

Spindle is a from-scratch LLM serving engine: a Rust scheduler and paged KV-cache allocator, a PyTorch + Triton model runner, an OpenAI-compatible API, benchmarked honestly against Hugging Face, vLLM and llama.cpp. Running open models cheaply and observably needs an engine you understand: why TTFT spiked, how much KV memory is wasted, what a batching policy costs. Spindle is built to answer those questions, and its write-ups show losses next to wins.

## Status

**M9a (GPU comparison harness, regression gate, profiler tooling).**
Built and dry-ran on Mac ($0, no rental): unattended A6000 script
(`scripts/gpu_m9.sh`) covering HF generate, Spindle Rust, vLLM (`0.34.0`), and
llama.cpp (`b13065`) on pinned `Qwen/Qwen2.5-7B-Instruct` (`a09a354`), Spindle 7B
extras and `py-spy`/Rust/`torch.profiler` tooling, M9 `BENCHMARKS.md` renderer,
and `$0` CI regression gate (`scripts/bench_gate.py` + `workflow_dispatch`
tarball workflow). M9b runs the rented A6000 session and publishes GPU results.
[ADR 0011](docs/adr/0011-m9-gpu-comparison-and-gate.md) · [GPU runbook](bench/README.md#rented-gpu-comparison-runbook-m9)

**M8 (multi-LoRA hot swap, tool calling, embeddings, API fuzzing, graceful shutdown).**
All M8 stop-rule checks passed on Mac CPU (`47bf1cf`, `git_dirty: false`):
all-off golden 20/20 (861 tokens), both LoRA adapters 20/20 vs manual merged HF
weights with mixed-batch parity, c8 hot swap with 0 dropped requests (load/unload
median 3.14 / 1.28 ms; c8 throughput 0.940x with 1 adapter, 1.075x with 4 mixed),
8/8 tool-calling cases, embeddings `0.00e+00` max diff vs HF, 20,000 seeded fuzz
iterations with 0 crashes, and graceful `SIGTERM` drain (503 admission stop,
in-flight completion, exit 0).
[Mac M8 benchmarks](BENCHMARKS.md#m8-mac-mac-cpu-apple-m2-float32) · [ADR 0010](docs/adr/0010-m8-lora-tools-fuzz.md)

M7 added speculative decoding, int8/int4 weights, and JSON-schema constrained
decoding.
[Mac M7 benchmarks](BENCHMARKS.md#m7-mac-mac-cpu-apple-m2-float32) · [ADR 0009](docs/adr/0009-m7-speculative-quant-constrained.md)

M6 added prefix caching, chunked prefill, and recompute preemption.
[Mac M6 benchmarks](BENCHMARKS.md#m6-mac-mac-cpu-apple-m2-float32) · [ADR 0008](docs/adr/0008-m6-prefix-cache-and-preemption.md)

M5 added Triton paged decode and CUDA graphs for CUDA.
[A6000 benchmarks](BENCHMARKS.md#m5-gpu-nvidia-rtx-a6000)

## Architecture

```mermaid
flowchart LR
    client["OpenAI client"] --> gateway
    bench["HTTP load generator"] --> gateway
    bench --> standalone["Standalone Python runner"]
    bench --> hf["Serial Hugging Face baseline"]

    subgraph rust["Rust gateway · 127.0.0.1:8801"]
        gateway["Chat API and SSE"] --> scheduler["Decode-first continuous batching"]
        scheduler --> allocator["KV block allocator"]
    end

    subgraph python["Python worker · 127.0.0.1:8802"]
        tokenizer["Chat template and tokenizer"]
        forward["PyTorch Qwen2 forward"] --> tensors["Paged KV tensors"]
        forward --> decode["Detokenization and stop matching"]
    end

    gateway -->|"prepare · HTTP JSON"| tokenizer
    tokenizer -->|"prompt token ids"| gateway
    scheduler -->|"step · inputs and block tables"| forward
    decode -->|"token ids and text deltas"| gateway
    prom["Prometheus"] -->|"scrape"| gateway
    prom -->|"scrape"| python
    grafana["Grafana"] -->|"query"| prom
```

## Run it on a Mac

Install Rust with rustup and install [uv](https://docs.astral.sh/uv/). Use Docker
Desktop for the observability stack. Run the following checks from the repository
root.

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
RUSTFLAGS='--cfg loom' cargo test -p spindle-core --locked --test loom
cargo bench --workspace --locked --no-run
uv run --project python/spindle_runner ruff check .
uv run --project python/spindle_runner ruff format --check .
uv run --project python/spindle_runner pytest -q -c python/spindle_runner/pyproject.toml
```

Start the fake worker in one terminal and leave it running.

```sh
SPINDLE_RUNNER_MODE=worker uv run --project python/spindle_runner python -m spindle_runner.server
```

Start the gateway in a second terminal.

```sh
cargo run --release -p spindle-server
```

Stream a chat response and inspect the gateway's metrics in a third terminal.

```sh
curl -fsS -N http://127.0.0.1:8801/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"spindle-fake","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true},"max_tokens":4}'
curl -fsS http://127.0.0.1:8801/v1/models
curl -fsS http://127.0.0.1:8801/metrics
```

The fake provider is deterministic and needs no weights. Set
`SPINDLE_PROVIDERS=local` on the worker to serve the pinned Qwen checkpoint,
then use `Qwen/Qwen2.5-0.5B-Instruct` as the API model name. The gateway
defaults to prefix caching and a 512-token step budget. Set
`SPINDLE_PREFIX_CACHE=0` to disable prefix reuse or `SPINDLE_PREFILL_CHUNK=0` to
remove the budget.

With the gateway and worker stopped, run the Mac FP32 golden, forced
preemption and logit checks, and the M6 latency sweep in one session.

```sh
uv run --project python/spindle_runner python bench/m6.py
```

The default `SPINDLE_RUNNER_MODE=standalone` runs the Python scheduler and chat
API directly on port 8802. Stop worker mode before starting standalone mode on
that port. To apply the settings in your local `.env`, export them in each server
terminal.

```sh
set -a
source .env
set +a
```

### Observability

With the gateway and worker running, start the Compose stack and send a few chat
requests. Prometheus scrapes both processes. Grafana serves the provisioned
[Spindle gateway dashboard](http://127.0.0.1:3400/d/spindle/spindle-gateway)
with request, latency, batch, worker timing, and KV panels.

```sh
docker compose -f infra/docker-compose.yml up -d
curl -fsS http://127.0.0.1:9092/api/v1/targets
```

Add `--env-file .env` after `docker compose` to use local port overrides.
Stop the gateway and worker with Ctrl+C when finished.

```sh
docker compose -f infra/docker-compose.yml down
```

The M4 driver runs the gateway with the worker, the standalone runner, and
serial Hugging Face `generate` one at a time. The measurement rules and exact
commands are in [BENCHMARKS.md](BENCHMARKS.md) and
[ADR 0006](docs/adr/0006-m4-rust-scheduler-worker.md).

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
| Python runner, worker or standalone | 8802 | `SPINDLE_RUNNER_PORT` |
| Hugging Face baseline, benchmark only | 8803 | `SPINDLE_HF_BASELINE_PORT` |
| Prometheus | 9092 | `PROMETHEUS_PORT` |
| Grafana | 3400 | `GRAFANA_PORT` |

## Results

The report links raw results and reproduction commands for the Mac baselines
and the A6000 kernel comparisons, goldens, and HTTP sweeps.
[BENCHMARKS.md](BENCHMARKS.md)

## How it is built

Built with AI coding tools; verified by tests and CI.

## License

MIT. See [LICENSE](LICENSE).
