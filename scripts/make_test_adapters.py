from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

QWEN_05B_DIMS = {
    "num_hidden_layers": 24,
    "hidden_size": 896,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "intermediate_size": 4864,
}
DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
PROJ_PREFIX = {
    "q_proj": "self_attn.q_proj",
    "k_proj": "self_attn.k_proj",
    "v_proj": "self_attn.v_proj",
    "o_proj": "self_attn.o_proj",
    "gate_proj": "mlp.gate_proj",
    "up_proj": "mlp.up_proj",
    "down_proj": "mlp.down_proj",
}


def proj_dims(dims: dict[str, int], target: str) -> tuple[int, int]:
    h = dims["hidden_size"]
    head_dim = h // dims["num_attention_heads"]
    kv = dims["num_key_value_heads"] * head_dim
    inter = dims["intermediate_size"]
    return {
        "q_proj": (h, h),
        "k_proj": (h, kv),
        "v_proj": (h, kv),
        "o_proj": (h, h),
        "gate_proj": (h, inter),
        "up_proj": (h, inter),
        "down_proj": (inter, h),
    }[target]


def make_adapter(
    out_dir: Path,
    seed: int,
    *,
    dims: dict[str, int] = QWEN_05B_DIMS,
    rank: int = 8,
    alpha: float = 16.0,
    targets: tuple[str, ...] = DEFAULT_TARGETS,
    scale: float = 0.03,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}
    for layer in range(dims["num_hidden_layers"]):
        for target in targets:
            in_dim, out_dim = proj_dims(dims, target)
            prefix = f"base_model.model.model.layers.{layer}.{PROJ_PREFIX[target]}"
            tensors[f"{prefix}.lora_A.weight"] = (
                torch.randn((rank, in_dim), generator=gen, dtype=torch.float32) * scale
            )
            tensors[f"{prefix}.lora_B.weight"] = (
                torch.randn((out_dim, rank), generator=gen, dtype=torch.float32) * scale
            )
    cfg = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": alpha,
        "target_modules": list(targets),
        "bias": "none",
    }
    (out_dir / "adapter_config.json").write_text(
        json.dumps(cfg, indent=2) + "\n", encoding="utf-8"
    )
    save_file(tensors, str(out_dir / "adapter_model.safetensors"))
    return out_dir


def make_suite(
    root: Path, count: int = 4, *, dims: dict[str, int] = QWEN_05B_DIMS
) -> list[Path]:
    return [
        make_adapter(root / f"lora_{i}", seed=800 + i, dims=dims) for i in range(count)
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--count", type=int, default=4)
    args = parser.parse_args()
    paths = make_suite(args.out_dir, args.count)
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
