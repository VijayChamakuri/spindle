from __future__ import annotations

import json
from pathlib import Path

import pytest
from safetensors.torch import load_file, save_file

from spindle_runner.model import CheckpointError, UnsupportedConfigError, load_model
from spindle_runner.model.loader import load_eos_token_ids, map_name


def _rewrite(path: Path, edit) -> None:
    tensors = load_file(str(path / "model.safetensors"))
    edit(tensors)
    save_file(tensors, str(path / "model.safetensors"), metadata={"format": "pt"})


def _edit_config(path: Path, **changes) -> None:
    cfg = json.loads((path / "config.json").read_text())
    cfg.update(changes)
    (path / "config.json").write_text(json.dumps(cfg))


def test_name_mapping() -> None:
    assert map_name("model.embed_tokens.weight") == "embed.weight"
    assert map_name("model.layers.3.self_attn.q_proj.bias") == "blocks.3.attn.wq.bias"
    assert map_name("model.layers.0.mlp.down_proj.weight") == "blocks.0.mlp.down.weight"
    assert map_name("model.layers.0.self_attn.rotary_emb.inv_freq") is None


def test_missing_tensor_fails_naming_it(tiny_checkpoint) -> None:
    path = tiny_checkpoint()
    _rewrite(path, lambda t: t.pop("model.layers.1.mlp.up_proj.weight"))
    with pytest.raises(CheckpointError, match=r"missing tensors.*blocks\.1\.mlp\.up\.weight"):
        load_model(path)


def test_unexpected_tensor_fails_naming_it(tiny_checkpoint) -> None:
    path = tiny_checkpoint()
    extra = "model.layers.0.extra.weight"
    _rewrite(path, lambda t: t.update({extra: t["model.norm.weight"].clone()}))
    with pytest.raises(CheckpointError, match=r"unexpected tensors.*model\.layers\.0\.extra"):
        load_model(path)


def test_lm_head_in_tied_checkpoint_is_unexpected(tiny_checkpoint) -> None:
    path = tiny_checkpoint(tied=True)
    _rewrite(path, lambda t: t.update({"lm_head.weight": t["model.embed_tokens.weight"].clone()}))
    with pytest.raises(CheckpointError, match="lm_head.weight"):
        load_model(path)


def test_wrong_shape_fails(tiny_checkpoint) -> None:
    path = tiny_checkpoint()
    _rewrite(path, lambda t: t.update({"model.norm.weight": t["model.norm.weight"][:10]}))
    with pytest.raises(CheckpointError, match="model.norm.weight.*shape"):
        load_model(path)


@pytest.mark.parametrize(
    ("changes", "pattern"),
    [
        ({"use_sliding_window": True, "sliding_window": 16}, "sliding-window"),
        ({"rope_scaling": {"type": "linear", "factor": 2.0}}, "rope_scaling"),
        ({"rope_parameters": {"rope_type": "yarn", "rope_theta": 1e4}}, "rope_type"),
        ({"layer_types": ["sliding_attention", "full_attention"]}, "layer_types"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"model_type": "llama"}, "model_type"),
    ],
)
def test_unsupported_config_fails(tiny_checkpoint, changes, pattern) -> None:
    path = tiny_checkpoint()
    _edit_config(path, **changes)
    with pytest.raises(UnsupportedConfigError, match=pattern):
        load_model(path)


def test_legacy_top_level_rope_theta_is_read(tiny_checkpoint) -> None:
    path = tiny_checkpoint()
    cfg = json.loads((path / "config.json").read_text())
    cfg.pop("rope_parameters", None)
    cfg["rope_theta"] = 1_000_000.0
    (path / "config.json").write_text(json.dumps(cfg))
    assert load_model(path).cfg.rope_theta == 1_000_000.0


def test_eos_ids_prefer_generation_config(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"eos_token_id": 5}))
    assert load_eos_token_ids(tmp_path) == frozenset({5})
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [7, 8]}))
    assert load_eos_token_ids(tmp_path) == frozenset({7, 8})


@pytest.mark.parametrize("tied", [True, False])
def test_loader_selects_embedding_or_independent_lm_head(tiny_checkpoint, tied):
    path = tiny_checkpoint(tied=tied)
    model = load_model(path)
    assert (model.head is None) == tied
    if not tied:
        expected = load_file(path / "model.safetensors")["lm_head.weight"]
        assert model.head.weight.equal(expected)
        assert model.head.weight.data_ptr() != model.embed.weight.data_ptr()
