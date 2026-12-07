"""Shared fixtures: tiny random-weight Qwen2 checkpoints built with transformers.

transformers is used here only as the reference implementation and to write a checkpoint
in the standard on-disk format; Spindle's own loader and forward pass are what is tested.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import torch

TINY = dict(
    vocab_size=512,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=256,
    rms_norm_eps=1e-6,
    # Larger than the usual 0.02 so logits are spread out and argmax is not a near-tie.
    initializer_range=0.2,
)


def build_tiny_checkpoint(directory: Path, tied: bool, seed: int = 0, **overrides) -> Path:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(**{**TINY, "tie_word_embeddings": tied, **overrides})
    model = Qwen2ForCausalLM(cfg).eval()
    model.save_pretrained(directory)
    return directory


@pytest.fixture
def tiny_checkpoint(tmp_path: Path) -> Callable[..., Path]:
    counter = iter(range(1000))

    def make(tied: bool = True, seed: int = 0, **overrides) -> Path:
        return build_tiny_checkpoint(tmp_path / f"ckpt{next(counter)}", tied, seed, **overrides)

    return make


def random_prompts(n: int, vocab: int, seed: int, max_len: int = 24) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    prompts = []
    for _ in range(n):
        length = int(torch.randint(1, max_len + 1, (1,), generator=g))
        prompts.append(torch.randint(0, vocab, (length,), generator=g).tolist())
    return prompts
