"""Tests against the real Qwen/Qwen2.5-0.5B-Instruct checkpoint at the pinned revision.

Marked ``real_model``: skipped by default and never run in CI. Run with
``uv run pytest -q -m real_model`` (downloads about 1 GB into the Hugging Face cache once).
"""

from __future__ import annotations

import pytest
import torch

from spindle_runner.config import load_config

pytestmark = pytest.mark.real_model

PROMPTS = [
    [{"role": "user", "content": "What is the capital of France?"}],
    [
        {"role": "system", "content": "You answer in one short sentence."},
        {"role": "user", "content": "Why is the sky blue?"},
    ],
]


@pytest.fixture(scope="module")
def served():
    from spindle_runner.runtime import build_served_model

    return build_served_model(load_config({"SPINDLE_PROVIDERS": "local"}))


def test_greedy_matches_transformers(served) -> None:
    from transformers import AutoModelForCausalLM, GenerationConfig

    from spindle_runner.runtime import download_checkpoint

    cfg = load_config({})
    path = download_checkpoint(cfg.model_id, cfg.model_revision)
    reference = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    eos = sorted(served.provider.eos_token_ids)
    # Replace (not merge with) the checkpoint's generation_config.json: it sets
    # repetition_penalty=1.1, which transformers applies even with do_sample=False.
    reference.generation_config = GenerationConfig(
        do_sample=False, max_new_tokens=24, eos_token_id=eos, pad_token_id=eos[0]
    )
    for messages in PROMPTS:
        ids = served.tokenizer.encode_chat(messages)
        t = torch.tensor([ids])
        with torch.inference_mode():
            ref = reference.generate(t, attention_mask=torch.ones_like(t))
        assert served.provider.generate_greedy(ids, 24).token_ids == ref[0, len(ids) :].tolist()


def test_server_answers_in_local_mode(served) -> None:
    from fastapi.testclient import TestClient

    from spindle_runner.server import create_app

    client = TestClient(create_app(served))
    resp = client.post(
        "/v1/chat/completions",
        json={"model": served.name, "messages": PROMPTS[0], "max_tokens": 16},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert "Paris" in data["choices"][0]["message"]["content"]
    assert data["usage"]["completion_tokens"] <= 16
