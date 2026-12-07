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
    randomize_all_parameters(model, seed)
    model.save_pretrained(directory)
    return directory


def randomize_all_parameters(model: torch.nn.Module, seed: int) -> None:
    """Give every parameter a distinct, non-default value.

    transformers initialises RMSNorm weights to exactly 1 and biases to exactly 0. With those
    values a loader that swapped, say, the attention and MLP norms or the k and v biases
    would still produce identical outputs, so parity tests could not catch it. Norm weights
    become 1 + N(0, 0.2) and every bias N(0, 0.2); other weights keep their random init.
    """
    g = torch.Generator().manual_seed(10_000 + seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            noise = torch.randn(param.shape, generator=g, dtype=param.dtype)
            if name.endswith("norm.weight"):
                param.copy_(1.0 + 0.2 * noise)
            elif name.endswith(".bias"):
                param.copy_(0.2 * noise)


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
