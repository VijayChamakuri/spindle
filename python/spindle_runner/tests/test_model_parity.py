"""Spindle's Qwen2 forward pass and greedy decode vs the transformers reference.

Tolerance: prefill logits must match transformers within atol=1e-4, rtol=1e-4 in float32
on CPU. Observed differences on these tiny models are around 1e-6; the margin covers
summation-order differences between kernels. Greedy token ids must match exactly.
"""

from __future__ import annotations

import pytest
import torch
from conftest import TINY, random_prompts
from transformers import GenerationConfig, Qwen2ForCausalLM

from spindle_runner.engine import GreedyEngine
from spindle_runner.model import load_model

ATOL = 1e-4
RTOL = 1e-4
NEW_TOKENS = 32


@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
def test_prefill_logits_and_greedy_match_transformers(tiny_checkpoint, tied: bool) -> None:
    path = tiny_checkpoint(tied=tied, seed=7)
    reference = Qwen2ForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    ours = load_model(path)
    assert (ours.head is None) == tied
    engine = GreedyEngine(ours, eos_token_ids=frozenset())
    # Replace rather than merge the saved generation config so the reference is pure argmax.
    reference.generation_config = GenerationConfig(
        do_sample=False, max_new_tokens=NEW_TOKENS, eos_token_id=None, pad_token_id=0
    )

    for prompt in random_prompts(6, TINY["vocab_size"], seed=11):
        ids = torch.tensor([prompt])
        with torch.inference_mode():
            ref_logits = reference(ids).logits[0]
            our_logits = ours(torch.tensor(prompt), torch.arange(len(prompt)))
            torch.testing.assert_close(our_logits, ref_logits, atol=ATOL, rtol=RTOL)

            ref_out = reference.generate(ids, attention_mask=torch.ones_like(ids))[
                0, len(prompt) :
            ].tolist()
        result = engine.generate_greedy(prompt, NEW_TOKENS)
        assert result.token_ids == ref_out
        assert result.finish_reason == "length"


def test_tied_checkpoint_has_no_lm_head_tensor(tiny_checkpoint) -> None:
    from safetensors import safe_open

    path = tiny_checkpoint(tied=True)
    with safe_open(str(path / "model.safetensors"), "pt") as f:
        assert "lm_head.weight" not in f.keys()
