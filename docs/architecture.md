# Architecture

The component diagram and the request flow are in the [README](../README.md#architecture). Design decisions are recorded in [docs/adr/](adr/).

## Implementation notes

- Tokenization, grammar-mask compilation, and sampling run in the separate Python worker (`127.0.0.1:8802`); the Rust gateway (`127.0.0.1:8801`) calls it over loopback HTTP (`POST /prepare`, `POST /step`) and streams SSE from the returned deltas.
- `temperature` 0 or omitted is greedy; sampled requests skip speculative drafting, which supports both `ngram` and `draft` (`DraftModelDrafter`), with published benchmarks using `ngram` (K=4).
- Prefill uses PyTorch gather-and-pad attention while Triton paged decode and CUDA graphs accelerate CUDA decode only; preemption recomputes evicted sequences and CPU KV swap is not implemented.
