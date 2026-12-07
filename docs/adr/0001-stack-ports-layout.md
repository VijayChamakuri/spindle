# ADR 0001: Stack, ports and repository layout

- Status: Accepted
- Date: 2026-12-07

## Context

M0 lays the foundation every later milestone builds on. The stack, local ports and repo layout need to be fixed early so later PRs do not relitigate them, and so the project can run on the author's Mac next to other projects without port clashes.

## Decision

### Stack

As in AGENTS.md section 2:

- Core: Rust (tokio, axum, PyO3 or gRPC to workers), proptest, loom, criterion.
- Model side: Python, PyTorch, Triton, safetensors, optional CUDA C++ kernel.
- Ops: Docker, Prometheus, Grafana, GitHub Actions (CPU CI) plus a rented GPU for benchmark jobs.
- Baselines: Hugging Face generate, vLLM, llama.cpp on the same hardware and prompts.

M0 uses only the parts it needs: tokio, axum, tracing and a Prometheus exporter on the Rust side; a dependency-free uv project on the Python side (pytest and ruff as dev tools only); Prometheus and Grafana in Docker Compose.

### Pinned versions

- Rust: `rust-toolchain.toml` pins `1.100.1` (the stable toolchain installed when M0 was written) with `rustfmt` and `clippy`. The workspace `rust-version` matches. Upgrades are a one-line PR that bumps both.
- Python: `.python-version` pins `3.12`; `requires-python = ">=3.12"`. `uv.lock` is committed and CI runs `uv sync --locked`.
- Container images: `prom/prometheus:v3.16.0`, `grafana/grafana:13.3.2` (exact tags, confirmed with `docker pull`).
- GitHub Actions: every action pinned to a full commit SHA, enforced by `scripts/check-pinned-actions.sh` in CI.

### Ports

| Service | Host port | Bound to | Override |
| --- | --- | --- | --- |
| Gateway (`spindle-server`) | 8801 | 127.0.0.1 | `SPINDLE_GATEWAY_PORT`, `SPINDLE_BIND_ADDR` |
| Model-runner worker (reserved) | 8802 | 127.0.0.1 | `SPINDLE_WORKER_PORT` |
| Prometheus | 9092 | 127.0.0.1 | `PROMETHEUS_PORT` |
| Grafana | 3400 | 127.0.0.1 | `GRAFANA_PORT` |

- The compose project name is `spindle`.
- Every port is overridable from `.env` (copied from `.env.example`). Compose reads it only when given `--env-file .env`; without it the defaults apply.
- Default ports of common tools (3000, 5432, 6379, 8080, 9090, ...) are never bound on the host: other projects on the same Mac use them.
- The Prometheus scrape target (`host.docker.internal:8801`) is fixed in `infra/prometheus/prometheus.yml`, because Prometheus does not expand environment variables in its config. Changing `SPINDLE_GATEWAY_PORT` means changing that line too.

### Repository layout

```
Cargo.toml                 workspace (resolver 2, unsafe_code = forbid)
rust-toolchain.toml        pinned Rust toolchain
crates/spindle-core/       scheduler, KV block manager, radix cache (M2, M4, M6)
crates/spindle-server/     axum gateway, SSE, metrics (M0 stub: /healthz, /metrics)
python/spindle_runner/     model runner, Triton kernels (uv project, src layout)
bench/                     load generator, traces, baseline runners (from M3)
results/                   raw benchmark JSON and its schema
infra/docker-compose.yml   Prometheus + Grafana
infra/prometheus/          Prometheus scrape config
docs/adr/                  architecture decision records
docs/design/               per-milestone design docs
scripts/                   repo checks used by CI
.github/workflows/ci.yml   CI (rust, python, repo-hygiene)
```

### Prometheus exporter crate: `prometheus`

The gateway uses the `prometheus` crate (0.14, default features off) rather than `metrics` + `metrics-exporter-prometheus`.

- **Explicit registries.** `prometheus` lets each `AppState` own its own `Registry`. Every in-process router test gets isolated counters, so a test can assert that `spindle_http_requests_total` rose by exactly two. `metrics-exporter-prometheus` installs a process-global recorder, which makes parallel tests share state.
- **Typed label vectors.** `IntGaugeVec` and `IntCounterVec` with fixed label names match how the engine's metrics are specified (route, status, later queue and KV gauges), and wrong label counts fail loudly.
- **Text encoder built in.** `TextEncoder` emits the `text/plain; version=0.0.4` exposition format directly, with no HTTP server of its own to work around; axum serves it.
- **Small footprint.** With default features off it does not pull in protobuf or process metrics.
- **Maintained.** It is the long-standing Rust client in the Prometheus ecosystem and still receives releases.

The trade-off: the `metrics` facade would let library crates emit metrics without depending on a backend. If `spindle-core` later needs that decoupling, a new ADR can revisit it.

### Grafana default login

Grafana runs with its default admin login and no provisioning in M0 (dashboards arrive in M4). That is acceptable **only** because the port is bound to 127.0.0.1 and is unreachable from other machines. If Grafana is ever exposed beyond localhost, credentials must be set through `.env` (empty in `.env.example`) first.

### Rust to Python boundary: OPEN

How the Rust scheduler talks to the Python model runner is not decided yet.

- **Proposed default:** a separate Python worker process listening on 127.0.0.1:8802. Lower blast radius (a Python crash or CUDA fault does not take down the gateway), no linking against libpython, and the per-step messages (batch composition, block tables, sampled tokens) are small.
- **Alternative:** PyO3 in-process. Lower per-step overhead and a single binary, at the cost of GIL interaction, libpython linking and shared failure domains.

M1 to M3 are pure Python, so nothing depends on this choice yet. It will be decided in its own ADR at M4, using measured per-step overhead.

## Consequences

- Later milestones add code inside this layout rather than reshaping it; a layout change needs a new ADR.
- Port 8802 stays reserved and unused until the worker exists.
- Anyone changing the gateway port must also edit the Prometheus scrape target.
