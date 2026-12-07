"""Qwen2 architecture config, parsed from a checkpoint's ``config.json``.

Only the options our forward pass implements are accepted. Anything that would make the
checkpoint compute something different (sliding-window attention, RoPE scaling, a
non-SiLU activation, an explicit head_dim that disagrees with hidden/heads) is rejected
with :class:`UnsupportedConfigError` instead of being silently ignored.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class UnsupportedConfigError(ValueError):
    """The checkpoint config uses an option Spindle's Qwen2 implementation does not support."""


@dataclass(frozen=True)
class Qwen2Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_query_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_file(cls, path: str | Path) -> Qwen2Config:
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Qwen2Config:
        def require(key: str) -> Any:
            if key not in raw or raw[key] is None:
                raise UnsupportedConfigError(f"config.json is missing required field {key!r}")
            return raw[key]

        model_type = raw.get("model_type")
        if model_type != "qwen2":
            raise UnsupportedConfigError(
                f"unsupported model_type {model_type!r}: only 'qwen2' is implemented"
            )

        act = raw.get("hidden_act", "silu")
        if act != "silu":
            raise UnsupportedConfigError(f"unsupported hidden_act {act!r}: only 'silu'")

        if raw.get("use_sliding_window"):
            raise UnsupportedConfigError(
                "sliding-window attention (use_sliding_window=true) is not supported"
            )
        layer_types = raw.get("layer_types")
        if layer_types is not None and any(t != "full_attention" for t in layer_types):
            raise UnsupportedConfigError(
                f"unsupported layer_types {sorted(set(layer_types))}: only full_attention"
            )

        if raw.get("rope_scaling") is not None:
            raise UnsupportedConfigError(
                f"rope_scaling is not supported (got {raw['rope_scaling']!r})"
            )
        rope_params = raw.get("rope_parameters")
        if rope_params is not None:
            rope_type = rope_params.get("rope_type", "default")
            if rope_type != "default":
                raise UnsupportedConfigError(
                    f"unsupported rope_parameters.rope_type {rope_type!r}: only 'default'"
                )
            if "rope_theta" not in rope_params:
                raise UnsupportedConfigError("rope_parameters is missing rope_theta")
            rope_theta = float(rope_params["rope_theta"])
        else:
            rope_theta = float(require("rope_theta"))

        hidden = int(require("hidden_size"))
        heads = int(require("num_attention_heads"))
        kv_heads = int(raw.get("num_key_value_heads") or heads)
        if hidden % heads != 0:
            raise UnsupportedConfigError(
                f"hidden_size {hidden} is not divisible by num_attention_heads {heads}"
            )
        if heads % kv_heads != 0:
            raise UnsupportedConfigError(
                f"num_attention_heads {heads} is not divisible by num_key_value_heads {kv_heads}"
            )
        explicit_head_dim = raw.get("head_dim")
        if explicit_head_dim is not None and int(explicit_head_dim) != hidden // heads:
            raise UnsupportedConfigError(
                f"head_dim {explicit_head_dim} differs from hidden_size/num_attention_heads"
            )

        return cls(
            vocab_size=int(require("vocab_size")),
            hidden_size=hidden,
            intermediate_size=int(require("intermediate_size")),
            num_hidden_layers=int(require("num_hidden_layers")),
            num_attention_heads=heads,
            num_key_value_heads=kv_heads,
            max_position_embeddings=int(require("max_position_embeddings")),
            rms_norm_eps=float(require("rms_norm_eps")),
            rope_theta=rope_theta,
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
        )
