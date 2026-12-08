"""Load a Qwen2 checkpoint directory into :class:`Qwen2Model`.

Weights are read straight from the ``.safetensors`` files and renamed with an explicit
mapping from checkpoint names to Spindle's module names. Every expected tensor must be
present with the right shape, and every tensor in the files must map to something, or
loading fails with :class:`CheckpointError`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from safetensors import safe_open

from spindle_runner.model.config import Qwen2Config
from spindle_runner.model.quant import make_quant_linear
from spindle_runner.model.qwen2 import Qwen2Model, RotaryEmbedding


class CheckpointError(ValueError):
    """The checkpoint's tensors do not match the model the config describes."""


_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

# Checkpoint suffix inside a decoder layer -> Spindle suffix inside ``blocks.{i}``.
_LAYER_NAMES = {
    "input_layernorm.weight": "attn_norm.weight",
    "self_attn.q_proj.weight": "attn.wq.weight",
    "self_attn.q_proj.bias": "attn.wq.bias",
    "self_attn.k_proj.weight": "attn.wk.weight",
    "self_attn.k_proj.bias": "attn.wk.bias",
    "self_attn.v_proj.weight": "attn.wv.weight",
    "self_attn.v_proj.bias": "attn.wv.bias",
    "self_attn.o_proj.weight": "attn.wo.weight",
    "post_attention_layernorm.weight": "mlp_norm.weight",
    "mlp.gate_proj.weight": "mlp.gate.weight",
    "mlp.up_proj.weight": "mlp.up.weight",
    "mlp.down_proj.weight": "mlp.down.weight",
}

_TOP_NAMES = {
    "model.embed_tokens.weight": "embed.weight",
    "model.norm.weight": "final_norm.weight",
    "lm_head.weight": "head.weight",
}


def map_name(checkpoint_name: str) -> str | None:
    """Spindle parameter name for a checkpoint tensor name, or None if unknown."""
    if checkpoint_name in _TOP_NAMES:
        return _TOP_NAMES[checkpoint_name]
    m = _LAYER_RE.match(checkpoint_name)
    if m and m.group(2) in _LAYER_NAMES:
        return f"blocks.{m.group(1)}.{_LAYER_NAMES[m.group(2)]}"
    return None


def safetensors_files(checkpoint_dir: Path) -> list[Path]:
    index = checkpoint_dir / "model.safetensors.index.json"
    if index.exists():
        with open(index, encoding="utf-8") as f:
            names = sorted(set(json.load(f)["weight_map"].values()))
        return [checkpoint_dir / n for n in names]
    files = sorted(checkpoint_dir.glob("*.safetensors"))
    if not files:
        raise CheckpointError(f"no .safetensors files in {checkpoint_dir}")
    return files


_QUANT_SUBS = ("attn.wq", "attn.wk", "attn.wv", "attn.wo", "mlp.gate", "mlp.up", "mlp.down")


def load_model(
    checkpoint_dir: str | Path,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
    weights: str = "fp32",
) -> Qwen2Model:
    checkpoint_dir = Path(checkpoint_dir)
    cfg = Qwen2Config.from_file(checkpoint_dir / "config.json")

    with torch.device("meta"):
        model = Qwen2Model(cfg)
    expected = {name: p.shape for name, p in model.named_parameters()}
    quant_prefixes = (
        {f"blocks.{i}.{sub}" for i in range(cfg.num_hidden_layers) for sub in _QUANT_SUBS}
        if weights != "fp32"
        else set()
    )

    state: dict[str, torch.Tensor] = {}
    quant_weights: dict[str, torch.nn.Module] = {}
    quant_biases: dict[str, torch.Tensor] = {}
    seen: set[str] = set()
    unexpected: list[str] = []
    for file in safetensors_files(checkpoint_dir):
        with safe_open(str(file), framework="pt", device="cpu") as f:
            for ckpt_name in f.keys():
                ours = map_name(ckpt_name)
                if ours is None or ours not in expected:
                    unexpected.append(ckpt_name)
                    continue
                tensor = f.get_tensor(ckpt_name)
                if tuple(tensor.shape) != tuple(expected[ours]):
                    raise CheckpointError(
                        f"tensor {ckpt_name!r} has shape {tuple(tensor.shape)}, "
                        f"expected {tuple(expected[ours])}"
                    )
                seen.add(ours)
                prefix, leaf = ours.rsplit(".", 1)
                if prefix in quant_prefixes:
                    if leaf == "weight":
                        quant_weights[prefix] = make_quant_linear(
                            tensor, None, weights, dtype, device
                        )
                    else:
                        quant_biases[prefix] = tensor.to(dtype=dtype, device=device)
                else:
                    state[ours] = tensor.to(dtype=dtype, device=device)

    missing = sorted(set(expected) - seen)
    if unexpected or missing:
        parts = []
        if missing:
            parts.append(f"missing tensors (Spindle names): {missing}")
        if unexpected:
            parts.append(f"unexpected tensors (checkpoint names): {sorted(unexpected)}")
        raise CheckpointError(
            f"checkpoint {checkpoint_dir} does not match config: " + "; ".join(parts)
        )

    for prefix, mod in quant_weights.items():
        if prefix in quant_biases:
            mod.register_buffer("bias", quant_biases[prefix])
        _, layer_idx, group, attr = prefix.split(".")
        setattr(getattr(model.blocks[int(layer_idx)], group), attr, mod)

    if weights == "fp32":
        model.load_state_dict(state, strict=True, assign=True)
    else:
        res = model.load_state_dict(state, strict=False, assign=True)
        assert not res.unexpected_keys
    model.rope = RotaryEmbedding(cfg.head_dim, cfg.rope_theta).to(device)
    model.eval()
    return model


def load_eos_token_ids(checkpoint_dir: str | Path) -> frozenset[int]:
    """End-of-sequence ids from ``generation_config.json`` (falling back to config.json)."""
    checkpoint_dir = Path(checkpoint_dir)
    for name in ("generation_config.json", "config.json"):
        path = checkpoint_dir / name
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            eos = json.load(f).get("eos_token_id")
        if eos is None:
            continue
        return frozenset(eos if isinstance(eos, list) else [eos])
    return frozenset()
