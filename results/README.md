# results/

Raw benchmark results live here, one JSON file per run set. Every number that
appears in README.md, BENCHMARKS.md or a PR body must trace back to a committed
file in this directory plus the exact command that produced it.

Milestone directories contain result summaries and their raw samples.

## Rules

- Numbers come only from committed scripts (under `bench/`) that write here.
  Hand-edited or hand-typed numbers are not allowed.
- Mac results (CPU or MPS) and rented-GPU results are never mixed in one table
  and never compared with each other.
- Never report only the best run. Every metric carries its run count and spread.
- Warmup requests are run first and excluded from every metric.
- `results/tmp/` is gitignored scratch space; nothing there counts.

## Schema (schema_version 1)

Each result file is a single JSON object with these fields. All are required
unless marked optional.

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | integer | Version of this schema; currently `1`. |
| `benchmark` | string | Benchmark name, e.g. `throughput_sweep`, `golden_greedy`. |
| `engine` | string | One of `spindle`, `hf_generate`, `vllm`, `llama_cpp`. |
| `git_sha` | string | Full commit SHA of this repo when the run was made. |
| `command` | string | The exact command line that produced the file. |
| `started_at` | string | Start time, UTC ISO 8601 (`2026-01-31T12:00:00Z`). |
| `hardware` | object | See below. |
| `software` | object | See below. |
| `model` | object | See below. |
| `trace` | string | Name or path of the request trace or prompt set replayed. |
| `concurrency` | integer or list of integers | Concurrent in-flight requests, or the levels of a sweep. |
| `warmup_requests` | integer | Requests sent before measuring. See the benchmark settings for warmup cadence. |
| `runs` | integer | Number of measured repetitions per concurrency level. |
| `metrics` | object | Map of metric name to a metric object (see below). |
| `raw_samples_path` | string | Repo-relative path to the per-request / per-token samples. |
| `git_dirty` | boolean | Working tree status for scripts with a clean-tree guard. Must be false for published M3 runs. |
| `memory_snapshots` | object, M3 | Per-concurrency, per-run wall time and `vm_stat` / swap snapshots before and after measurement. |

`hardware`:

| Field | Type | Meaning |
| --- | --- | --- |
| `kind` | string | `mac` or `gpu`. Decides which BENCHMARKS.md table it may appear in. |
| `cpu` | string | CPU model. |
| `model`, `os` | string, M3 | Mac model identifier and OS version. |
| `gpu` | string or null | GPU model, or null on CPU-only runs. |
| `memory_gb` | number | System memory (and GPU memory in `gpu` if relevant). |
| `driver` | string or null | GPU driver / CUDA version, or null. |

`software`:

| Field | Type | Meaning |
| --- | --- | --- |
| `python` | string | Python version. |
| `torch` | string or null | PyTorch version, if used. |
| `transformers`, `httpx` | string, M3 | Versions of the baseline model and load-generator libraries. |
| `rust` | string or null | rustc version, if used. |
| `engines` | object | Map of engine name to version, e.g. `{"vllm": "x.y.z"}`. |

`model`:

| Field | Type | Meaning |
| --- | --- | --- |
| `name` | string | Model id, e.g. a Hugging Face repo id. |
| `revision` | string | Exact commit / revision of the weights. |
| `dtype` | string | e.g. `float16`, `bfloat16`, `int8`. |
| `license` | string | The model's license identifier. |

Metric object (one per entry in `metrics`):

| Field | Type | Meaning |
| --- | --- | --- |
| `value` | number | Headline value (the median across runs unless stated). |
| `unit` | string | e.g. `tokens/s`, `ms`, `%`, `ratio`. |
| `spread` | object | Either `{"min", "median", "max"}` or `{"ci_low", "ci_high", "ci_level"}`. |

Sweep metrics use a `_cN` suffix for each concurrency. M3 covers localhost SSE timing and pools token gaps within each run as described in [ADR 0005](../docs/adr/0005-m3-streaming-metrics-latency.md).

Metric definitions (TTFT, inter-token latency, throughput, KV waste, ...) are in
[docs/adr/0002-measurement-definitions.md](../docs/adr/0002-measurement-definitions.md).

## Example shape (illustrative only; not a result)

```json
{
  "schema_version": 1,
  "benchmark": "BENCHMARK_NAME",
  "engine": "spindle",
  "git_sha": "FULL_GIT_SHA",
  "command": "EXACT_COMMAND",
  "started_at": "YYYY-MM-DDTHH:MM:SSZ",
  "hardware": { "kind": "mac", "cpu": "CPU_MODEL", "gpu": null, "memory_gb": 0, "driver": null },
  "software": { "python": "X.Y.Z", "torch": "X.Y.Z", "rust": "X.Y.Z", "engines": {} },
  "model": { "name": "MODEL_ID", "revision": "REVISION", "dtype": "DTYPE", "license": "LICENSE" },
  "trace": "TRACE_NAME",
  "concurrency": 0,
  "warmup_requests": 0,
  "runs": 0,
  "metrics": {
    "throughput": {
      "value": 0,
      "unit": "tokens/s",
      "spread": { "min": 0, "median": 0, "max": 0 }
    }
  },
  "raw_samples_path": "results/RUN_ID/samples.jsonl"
}
```
