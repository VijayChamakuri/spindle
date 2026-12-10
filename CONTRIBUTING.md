# Contributing to Spindle

## Setup

- Install Rust with `rustup` (pinned in [rust-toolchain.toml](rust-toolchain.toml)) and Python tooling with [`uv`](https://docs.astral.sh/uv/) (Python 3.12).
- Docker is optional and only needed for Prometheus and Grafana (`infra/docker-compose.yml`, compose project `spindle`).
- Local ports bind to `127.0.0.1` and avoid common defaults: gateway `8801`, worker `8802`, HF baseline `8803`, Prometheus `9092`, Grafana `3400`. Override via `.env` (see [.env.example](.env.example)); never commit secrets.
- `SPINDLE_PROVIDERS=fake` is the default so local tests and CI run offline at `$0`.

## Layout

- `crates/spindle-core/` — Rust scheduler, paged KV allocator, radix prefix cache, proptest and loom tests.
- `crates/spindle-server/` — Rust axum HTTP/SSE gateway, Prometheus metrics, graceful drain, API fuzz tests.
- `python/spindle_runner/` — PyTorch Qwen2 model runner, Triton paged decode kernel, quantization, LoRA, grammar masks, speculative drafters.
- `bench/` — load generator, frozen traces, golden checks, GPU comparison harness.
- `results/` — committed raw benchmark JSON and regression baselines (`results/baseline/`).
- `docs/adr/` — architecture and measurement decision records.
- `scripts/` — `gen_benchmarks.py`, `bench_gate.py`, `check_gateway.py`, `gpu_m9.sh`.

## Verification commands

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
RUSTFLAGS='--cfg loom' cargo test -p spindle-core --locked --test loom
uv run --project python/spindle_runner ruff check bench scripts
uv run --project python/spindle_runner ruff format --check bench scripts
(cd python/spindle_runner && uv run ruff check . && uv run ruff format --check .)
uv run --project python/spindle_runner pytest -q -c python/spindle_runner/pyproject.toml
uv run --project python/spindle_runner python scripts/gen_benchmarks.py
git diff --exit-code -- BENCHMARKS.md
uv run --project python/spindle_runner python scripts/bench_gate.py
```

## Architecture Decision Records

Record architectural, protocol, and measurement-rule changes in `docs/adr/NNNN-short-title.md` before or alongside the code change. See [ADR 0002](docs/adr/0002-measurement-definitions.md) for canonical metric definitions.

## Benchmark honesty rules

- Back every published number in `README.md`, `BENCHMARKS.md`, release notes, or ADRs with committed raw JSON under `results/` and the exact reproduction command.
- Publish losses and misses next to wins; never drop failing prompts, hide regressions, or report only the best run.
- Pin model names, 40-character revisions, library versions, and git SHAs in every result file.
- Record hardware (CPU or GPU model, memory, driver/CUDA) and precision alongside every number, and keep Mac CPU and GPU results in separate tables.
- Keep CI `$0` using deterministic fakes; run GPU comparisons only when explicitly intended.
- Pin all third-party GitHub Actions to full verified commit SHAs.

## Commits and PRs

- Commits: no AI author and no Co-authored-by trailers.
- Use small conventional commits on feature branches cut from `main`.
- Keep commands zsh-safe (no angle-bracket placeholders; use `ALL_CAPS` placeholders, one command per line).
