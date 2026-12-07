# ADR 0002: Measurement definitions

- Status: Accepted
- Date: 2026-12-07

## Context

Spindle's purpose is a defensible, honestly benchmarked engine. Numbers are only comparable if every run measures the same things the same way. These definitions are copied word for word from AGENTS.md section 6 so they can be cited from result files and write-ups. If they ever change, both places change together through a new ADR.

## Decision

Measurement definitions:
- Hardware and software stamp: every result JSON records the GPU or CPU model, memory, driver and library versions, git SHA, model name and revision, dtype, and the exact command.
- TTFT: time from the gateway receiving the request to the first generated token written to the client.
- Inter-token latency: time between consecutive streamed tokens; report p50 and p99 over all tokens.
- Throughput: total output tokens divided by wall-clock time for a fixed trace at a stated concurrency. Warm up first; discard warmup from the numbers.
- Concurrency sweep: at least three concurrency levels, same trace and prompts for every engine.
- Baselines: Hugging Face generate, vLLM and llama.cpp on the same machine, same prompts, same output lengths, same dtype where possible. Publish the vLLM ratio even when it is below 1.0.
- Correctness: greedy decode compared token for token with Hugging Face on a frozen prompt set (state N); kernel logprob tolerances documented.
- KV memory waste: (allocated KV block bytes minus bytes actually holding live tokens) divided by allocated bytes, compared with a contiguous-allocation baseline on the same trace.
- Repetition: report the number of runs and the spread (min, median, max, or a confidence interval). Never report only the best run.
- Mac versus GPU: numbers from the Mac (CPU or MPS) and from a rented NVIDIA GPU are kept in separate tables and never mixed or compared.

## Consequences

- Every result JSON in `results/` must carry the fields needed to apply these definitions (see `results/README.md`).
- BENCHMARKS.md cells cite these definitions; a number measured any other way is not published.
