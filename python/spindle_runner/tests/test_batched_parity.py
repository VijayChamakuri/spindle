"""Paged KV and batched decode vs M1's contiguous single-request path.

Tolerance: logits within atol=1e-4, rtol=1e-4 (float32, CPU), the same as M1's tests.
Token ids must match exactly.
"""

from __future__ import annotations

import pytest
import torch
from conftest import TINY, random_prompts

from spindle_runner.batched_engine import PagedModelRunner, build_paged_engine
from spindle_runner.engine import GreedyEngine
from spindle_runner.kv_blocks import BlockAllocator, PagedBatchView, PagedKVPool, Segment
from spindle_runner.model import load_model

ATOL = 1e-4
RTOL = 1e-4


def make_pool(model, num_blocks: int = 64, block_size: int = 4) -> PagedKVPool:
    cfg = model.cfg
    return PagedKVPool(
        BlockAllocator(num_blocks, block_size),
        cfg.num_hidden_layers,
        cfg.num_key_value_heads,
        cfg.head_dim,
        torch.float32,
        "cpu",
    )


@torch.inference_mode()
def test_paged_logits_match_contiguous_over_prefill_and_decode(tiny_checkpoint) -> None:
    model = load_model(tiny_checkpoint(tied=False, seed=21))
    steps = 10
    for rid, prompt in enumerate(random_prompts(4, TINY["vocab_size"], seed=22)):
        cache = model.new_cache(len(prompt) + steps)
        pool = make_pool(model)
        pool.allocator.allocate(rid, len(prompt))
        positions = torch.arange(len(prompt))
        ids = torch.tensor(prompt)
        ref = model(ids, positions, cache=cache)
        view = PagedBatchView(pool, [Segment(rid, 0, len(prompt))])
        paged = model(ids, positions, cache=view)
        torch.testing.assert_close(paged, ref, atol=ATOL, rtol=RTOL)

        token = int(torch.argmax(ref[-1]))
        for _ in range(steps):
            pos = cache.length
            ref = model(torch.tensor([token]), torch.tensor([pos]), cache=cache)
            pool.allocator.append_tokens(rid, 1)
            view = PagedBatchView(pool, [Segment(rid, pos, 1)])
            paged = model(torch.tensor([token]), torch.tensor([pos]), cache=view)
            torch.testing.assert_close(paged, ref, atol=ATOL, rtol=RTOL)
            token = int(torch.argmax(ref[-1]))


@torch.inference_mode()
def test_mixed_length_batch_decode_matches_each_request_alone(tiny_checkpoint) -> None:
    model = load_model(tiny_checkpoint(tied=True, seed=23))
    prompts = random_prompts(5, TINY["vocab_size"], seed=24, max_len=30)
    pool = make_pool(model, block_size=8)
    caches, tokens = [], []
    for rid, prompt in enumerate(prompts):
        cache = model.new_cache(len(prompt) + 1)
        logits = model(torch.tensor(prompt), torch.arange(len(prompt)), cache=cache)
        caches.append(cache)
        tokens.append(int(torch.argmax(logits[-1])))
        pool.allocator.allocate(rid, len(prompt))
        model(
            torch.tensor(prompt),
            torch.arange(len(prompt)),
            cache=PagedBatchView(pool, [Segment(rid, 0, len(prompt))]),
        )

    segments = []
    for rid, prompt in enumerate(prompts):
        pool.allocator.append_tokens(rid, 1)
        segments.append(Segment(rid, len(prompt), 1))
    batched = model(
        torch.tensor(tokens),
        torch.tensor([len(p) for p in prompts]),
        cache=PagedBatchView(pool, segments),
    )
    for i, prompt in enumerate(prompts):
        alone = model(torch.tensor([tokens[i]]), torch.tensor([len(prompt)]), cache=caches[i])
        torch.testing.assert_close(batched[i : i + 1], alone, atol=ATOL, rtol=RTOL)


def test_batched_engine_tokens_equal_single_engine(tiny_checkpoint) -> None:
    model = load_model(tiny_checkpoint(tied=False, seed=25))
    single = GreedyEngine(model, eos_token_ids=frozenset())
    prompts = random_prompts(7, TINY["vocab_size"], seed=26, max_len=40)
    caps = [1, 3, 8, 17, 24, 5, 30]
    expected = [single.generate_greedy(p, c) for p, c in zip(prompts, caps, strict=True)]

    engine = build_paged_engine(
        model, frozenset(), max_batch_size=4, max_queue=16, kv_block_size=4, kv_num_blocks=200
    )
    try:
        futures = [engine.submit(p, c) for p, c in zip(prompts, caps, strict=True)]
        results = [f.result(timeout=60) for f in futures]
    finally:
        engine.stop()
    assert results == expected
    assert engine.scheduler.allocator.stats().blocks_in_use == 0


def test_batched_engine_eos_matches_single_engine(tiny_checkpoint) -> None:
    model = load_model(tiny_checkpoint(seed=27))
    prompts = random_prompts(4, TINY["vocab_size"], seed=28)
    free_run = GreedyEngine(model, frozenset()).generate_greedy(prompts[0], 12).token_ids
    eos = frozenset({free_run[4]})
    single = GreedyEngine(model, eos)
    expected = [single.generate_greedy(p, 12) for p in prompts]
    engine = build_paged_engine(model, eos, 8, 16, 4, 100)
    try:
        results = [f.result(timeout=60) for f in [engine.submit(p, 12) for p in prompts]]
    finally:
        engine.stop()
    assert results == expected
    assert results[0].finish_reason == "stop"


@pytest.mark.parametrize("chunk", [1, 7, 16, 512])
def test_extend_logits_match_one_shot(tiny_checkpoint, chunk: int) -> None:
    model = load_model(tiny_checkpoint(seed=30, max_position_embeddings=1024))
    runner = PagedModelRunner(model, make_pool(model, num_blocks=266))
    tokens = torch.randint(
        0, TINY["vocab_size"], (529,), generator=torch.Generator().manual_seed(31)
    ).tolist()
    blocks = list(range(133))
    expected = runner.extend_logits(tokens, Segment(0, 0, len(tokens), blocks), last_only=False)
    blocks = list(range(133, 266))
    actual = torch.cat(
        [
            runner.extend_logits(
                tokens[start : start + chunk],
                Segment(1, start, min(chunk, len(tokens) - start), blocks),
                last_only=False,
            )
            for start in range(0, len(tokens), chunk)
        ]
    )
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)
