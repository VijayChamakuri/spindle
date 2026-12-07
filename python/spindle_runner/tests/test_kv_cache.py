"""Decoding with the KV cache must agree with recomputing the full sequence each step.

Tolerance: logits within atol=1e-4, rtol=1e-4 (float32, CPU); next tokens identical.
"""

from __future__ import annotations

import pytest
import torch
from conftest import TINY, random_prompts

from spindle_runner.kv_cache import KVCache, KVCacheOverflowError
from spindle_runner.model import load_model


@torch.inference_mode()
def test_cached_decode_matches_full_recompute(tiny_checkpoint) -> None:
    model = load_model(tiny_checkpoint(tied=True, seed=3))
    steps = 12
    for prompt in random_prompts(4, TINY["vocab_size"], seed=5):
        cache = model.new_cache(len(prompt) + steps)
        logits = model(torch.tensor(prompt), torch.arange(len(prompt)), cache=cache)[-1]
        seq = list(prompt)
        for _ in range(steps):
            full = model(torch.tensor(seq), torch.arange(len(seq)))[-1]
            torch.testing.assert_close(logits, full, atol=1e-4, rtol=1e-4)
            next_id = int(torch.argmax(logits))
            assert next_id == int(torch.argmax(full))
            seq.append(next_id)
            logits = model(torch.tensor([next_id]), torch.tensor([len(seq) - 1]), cache=cache)[-1]
        assert cache.length == len(seq)


@torch.inference_mode()
def test_chunked_prefill_on_cached_prefix_matches_full(tiny_checkpoint) -> None:
    model = load_model(tiny_checkpoint(tied=False, seed=4))
    seq = random_prompts(1, TINY["vocab_size"], seed=9, max_len=20)[0] + [1, 2, 3, 4, 5]
    split = len(seq) - 5
    cache = model.new_cache(len(seq))
    model(torch.tensor(seq[:split]), torch.arange(split), cache=cache)
    tail = model(torch.tensor(seq[split:]), torch.arange(split, len(seq)), cache=cache)
    full = model(torch.tensor(seq), torch.arange(len(seq)))[split:]
    torch.testing.assert_close(tail, full, atol=1e-4, rtol=1e-4)


def test_cache_bookkeeping_and_overflow() -> None:
    cache = KVCache(
        num_layers=2, max_seq_len=4, num_kv_heads=2, head_dim=3, dtype=torch.float32, device="cpu"
    )
    k = torch.ones(2, 3, 3)
    keys, values = cache.write(0, k, k * 2)
    assert keys.shape == (2, 3, 3) and torch.equal(values, k * 2)
    assert cache.length == 0
    cache.write(1, k, k)
    cache.advance(3)
    assert cache.length == 3
    assert cache.filled(0)[0].shape == (2, 3, 3)
    with pytest.raises(KVCacheOverflowError):
        cache.write(0, k[:, :2], k[:, :2])
