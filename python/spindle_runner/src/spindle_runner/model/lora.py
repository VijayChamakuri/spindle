from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from spindle_runner.model.qwen2 import Qwen2Model

_ADAPTER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_PEFT_LAYER_RE = re.compile(
    r"^(?:base_model\.model\.)?model\.layers\.(\d+)\.(self_attn\.[qkvo]_proj|mlp\.(?:gate|up|down)_proj)\.lora_([AB])(?:\.default)?\.weight$"
)
_PROJ_MAP = {
    "self_attn.q_proj": ("attn", "wq"),
    "self_attn.k_proj": ("attn", "wk"),
    "self_attn.v_proj": ("attn", "wv"),
    "self_attn.o_proj": ("attn", "wo"),
    "mlp.gate_proj": ("mlp", "gate"),
    "mlp.up_proj": ("mlp", "up"),
    "mlp.down_proj": ("mlp", "down"),
}


class AdapterError(ValueError):
    pass


def validate_adapter_name(name: str) -> None:
    if not isinstance(name, str) or not _ADAPTER_NAME_RE.match(name) or ".." in name:
        raise AdapterError("adapter name must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}")


@dataclass(frozen=True)
class LoraAdapter:
    name: str
    rank: int
    alpha: float
    scale: float
    target_modules: tuple[str, ...]
    weights: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, float]]
    fake_offset: int


class LoraBatch:
    def __init__(self, groups: list[tuple[LoraAdapter, slice | torch.Tensor]]) -> None:
        self.groups = groups

    @classmethod
    def from_segments(
        cls,
        adapters: list[LoraAdapter | None],
        counts: list[int],
        device: torch.device,
    ) -> LoraBatch | None:
        if not any(adapters):
            return None
        by_adapter: dict[int, tuple[LoraAdapter, list[tuple[int, int]]]] = {}
        offset = 0
        for adapter, count in zip(adapters, counts, strict=True):
            if adapter is not None and count > 0:
                entry = by_adapter.get(id(adapter))
                if entry is None:
                    by_adapter[id(adapter)] = (adapter, [(offset, offset + count)])
                else:
                    spans = entry[1]
                    if spans[-1][1] == offset:
                        spans[-1] = (spans[-1][0], offset + count)
                    else:
                        spans.append((offset, offset + count))
            offset += count
        groups: list[tuple[LoraAdapter, slice | torch.Tensor]] = []
        for adapter, spans in by_adapter.values():
            if len(spans) == 1:
                groups.append((adapter, slice(spans[0][0], spans[0][1])))
            else:
                idx = [i for start, stop in spans for i in range(start, stop)]
                groups.append((adapter, torch.tensor(idx, dtype=torch.long, device=device)))
        return cls(groups)

    def apply(self, layer: int, proj: str, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        for adapter, idx in self.groups:
            pair = adapter.weights.get((layer, proj))
            if pair is None:
                continue
            a, b, scale = pair
            out[idx] = out[idx] + ((x[idx] @ a.T) @ b.T) * scale
        return out


def load_peft_adapter(
    name: str,
    adapter_dir: str | Path,
    model: Qwen2Model | None,
    *,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
) -> LoraAdapter:
    validate_adapter_name(name)
    root = Path(adapter_dir)
    if not root.is_dir():
        raise AdapterError(f"adapter directory not found: {root}")
    cfg_path = root / "adapter_config.json"
    weights_path = root / "adapter_model.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise AdapterError(
            "adapter directory must contain adapter_config.json and adapter_model.safetensors"
        )
    try:
        cfg = json.loads(cfg_path.read_text("utf-8"))
    except (OSError, ValueError) as err:
        raise AdapterError(f"invalid adapter_config.json: {err}") from err
    if not isinstance(cfg, dict):
        raise AdapterError("adapter_config.json must be a JSON object")
    peft_type = cfg.get("peft_type", "LORA")
    if peft_type != "LORA":
        raise AdapterError(f"unsupported peft_type: {peft_type!r}")
    for flag in ("use_rslora", "use_dora", "fan_in_fan_out"):
        if cfg.get(flag):
            raise AdapterError(f"unsupported LoRA option: {flag}=true")
    bias = cfg.get("bias", "none")
    if bias not in (None, "none"):
        raise AdapterError(f"unsupported LoRA bias: {bias!r} (only 'none' is supported)")
    rank = cfg.get("r")
    alpha = cfg.get("lora_alpha")
    if not isinstance(rank, int) or isinstance(rank, bool) or rank <= 0:
        raise AdapterError("adapter_config.json 'r' must be a positive integer")
    if not isinstance(alpha, int | float) or isinstance(alpha, bool):
        raise AdapterError("adapter_config.json 'lora_alpha' must be a number")
    target_modules = cfg.get("target_modules", [])
    if not isinstance(target_modules, list) or not all(isinstance(t, str) for t in target_modules):
        raise AdapterError("adapter_config.json 'target_modules' must be an array of strings")
    scale = float(alpha) / float(rank)

    raw_pairs: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
    try:
        with safe_open(str(weights_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                m = _PEFT_LAYER_RE.match(key)
                if m is None:
                    raise AdapterError(f"unsupported adapter tensor key: {key!r}")
                layer_idx = int(m.group(1))
                group, attr = _PROJ_MAP[m.group(2)]
                side = m.group(3)
                tensor = f.get_tensor(key)
                if tensor.dim() != 2:
                    raise AdapterError(f"adapter tensor {key!r} must be 2-D")
                raw_pairs.setdefault((layer_idx, attr), {})[side] = tensor
    except AdapterError:
        raise
    except Exception as err:  # noqa: BLE001
        raise AdapterError(f"failed to read adapter_model.safetensors: {err}") from err

    if not raw_pairs:
        raise AdapterError("adapter_model.safetensors contains no LoRA weights")

    weights: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, float]] = {}
    for (layer_idx, attr), sides in raw_pairs.items():
        if "A" not in sides or "B" not in sides:
            raise AdapterError(f"incomplete LoRA pair at layer {layer_idx} {attr}")
        a, b = sides["A"], sides["B"]
        if a.shape[0] != rank or b.shape[1] != rank:
            raise AdapterError(f"LoRA rank mismatch at layer {layer_idx} {attr}: expected {rank}")
        if model is not None:
            if not 0 <= layer_idx < len(model.blocks):
                raise AdapterError(f"adapter layer index {layer_idx} out of range")
            block = model.blocks[layer_idx]
            linear = getattr(block.attn if attr in ("wq", "wk", "wv", "wo") else block.mlp, attr)
            if not isinstance(linear, torch.nn.Linear):
                raise AdapterError("LoRA requires fp32 nn.Linear projections")
            if a.shape[1] != linear.in_features or b.shape[0] != linear.out_features:
                raise AdapterError(
                    f"LoRA shape mismatch at layer {layer_idx} {attr}: "
                    f"got A={tuple(a.shape)}, B={tuple(b.shape)} for "
                    f"({linear.out_features}, {linear.in_features})"
                )
            weights[(layer_idx, attr)] = (
                a.to(dtype=dtype, device=device).contiguous(),
                b.to(dtype=dtype, device=device).contiguous(),
                scale,
            )

    fake_offset = (sum(name.encode("utf-8")) % 17) + 1
    return LoraAdapter(
        name=name,
        rank=rank,
        alpha=float(alpha),
        scale=scale,
        target_modules=tuple(target_modules),
        weights=weights,
        fake_offset=fake_offset,
    )
