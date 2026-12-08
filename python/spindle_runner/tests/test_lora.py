from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from spindle_runner.batched_engine import PagedModelRunner
from spindle_runner.config import ConfigError, RunnerConfig, load_config
from spindle_runner.kv_blocks import PagedKVPool, Segment
from spindle_runner.model import AdapterError, LoraBatch, Qwen2Config, Qwen2Model, load_peft_adapter
from spindle_runner.server import APIError
from spindle_runner.worker import ModelWorker

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from make_test_adapters import make_adapter  # noqa: E402

TINY_DIMS = {
    "num_hidden_layers": 2,
    "hidden_size": 32,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "intermediate_size": 64,
}


def _tiny_model() -> Qwen2Model:
    torch.manual_seed(7)
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    model = Qwen2Model(cfg).eval()
    return model


def merge_peft_into_model(model: Qwen2Model, adapter_dir: Path) -> Qwen2Model:
    merged = copy.deepcopy(model).eval()
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text("utf-8"))
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    pairs: dict[tuple[int, str, str], dict[str, torch.Tensor]] = {}
    proj_map = {
        "self_attn.q_proj": ("attn", "wq"),
        "self_attn.k_proj": ("attn", "wk"),
        "self_attn.v_proj": ("attn", "wv"),
        "self_attn.o_proj": ("attn", "wo"),
        "mlp.gate_proj": ("mlp", "gate"),
        "mlp.up_proj": ("mlp", "up"),
        "mlp.down_proj": ("mlp", "down"),
    }
    with safe_open(
        str(adapter_dir / "adapter_model.safetensors"), framework="pt", device="cpu"
    ) as f:
        for k in f.keys():
            parts = k.removeprefix("base_model.model.").split(".")
            layer = int(parts[2])
            proj = f"{parts[3]}.{parts[4]}"
            side = parts[5].removeprefix("lora_")
            group, attr = proj_map[proj]
            pairs.setdefault((layer, group, attr), {})[side] = f.get_tensor(k)
    with torch.no_grad():
        for (layer, group, attr), ab in pairs.items():
            lin = getattr(getattr(merged.blocks[layer], group), attr)
            lin.weight.add_((ab["B"] @ ab["A"]) * scale)
    return merged


def _greedy(model: Qwen2Model, prompt: list[int], steps: int, adapter=None) -> list[int]:
    pool = PagedKVPool(None, 2, 2, 8, torch.float32, torch.device("cpu"), dimensions=(32, 16))
    runner = PagedModelRunner(model, pool)
    lora_p = LoraBatch.from_segments([adapter], [len(prompt)], torch.device("cpu"))
    blocks = list(range((len(prompt) + steps + 15) // 16))
    tok = runner.prefill_tokens(prompt, Segment(0, 0, len(prompt), blocks), lora=lora_p)
    out = [tok]
    pos = len(prompt)
    lora_d = LoraBatch.from_segments([adapter], [1], torch.device("cpu"))
    for _ in range(steps - 1):
        tok = runner.decode_tokens([tok], [Segment(0, pos, 1, blocks)], lora=lora_d)[0]
        out.append(tok)
        pos += 1
    return out


def test_lora_startup_rejects_incompatible_modes(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="SPINDLE_LORA_DIR"):
        load_config({"SPINDLE_LORA_DIR": str(tmp_path), "SPINDLE_SPECULATIVE": "ngram"})
    with pytest.raises(ConfigError, match="SPINDLE_LORA_DIR"):
        load_config({"SPINDLE_LORA_DIR": str(tmp_path), "SPINDLE_WEIGHTS": "int8"})
    with pytest.raises(ConfigError, match="SPINDLE_LORA_DIR"):
        load_config({"SPINDLE_LORA_DIR": str(tmp_path), "SPINDLE_WEIGHTS": "int4"})


def test_lora_validation_errors(tmp_path: Path) -> None:
    model = _tiny_model()
    with pytest.raises(AdapterError):
        load_peft_adapter("../bad", tmp_path, model)
    with pytest.raises(AdapterError):
        load_peft_adapter("missing", tmp_path / "nope", model)
    bad = make_adapter(
        tmp_path / "wrong_dims", seed=1, rank=4, dims={**TINY_DIMS, "hidden_size": 16}
    )
    with pytest.raises(AdapterError, match="shape mismatch"):
        load_peft_adapter("wrong_dims", bad, model)


@pytest.mark.parametrize(
    ("patch", "match"),
    [
        ({"use_rslora": True}, "use_rslora"),
        ({"use_dora": True}, "use_dora"),
        ({"fan_in_fan_out": True}, "fan_in_fan_out"),
        ({"bias": "all"}, "bias"),
        ({"bias": "lora_only"}, "bias"),
    ],
)
def test_lora_rejects_unsupported_peft_options(tmp_path: Path, patch: dict, match: str) -> None:
    ad = make_adapter(tmp_path / "opt", seed=5, dims=TINY_DIMS, rank=4)
    cfg_path = ad / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text("utf-8")) | patch
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(AdapterError, match=match):
        load_peft_adapter("opt", ad, _tiny_model())
    worker = ModelWorker(RunnerConfig(providers="fake", mode="worker"))
    with pytest.raises(APIError) as exc:
        worker.load_adapter({"name": "opt", "path": str(ad)})
    assert exc.value.status == 400 and match in exc.value.message
    with pytest.raises(ConfigError, match=match):
        ModelWorker(RunnerConfig(providers="fake", mode="worker", lora_dir=str(tmp_path)))


def test_lora_matches_merged_and_mixed_batch(tmp_path: Path) -> None:
    model = _tiny_model()
    d0 = make_adapter(tmp_path / "a0", seed=11, dims=TINY_DIMS, rank=4, scale=0.2)
    all_targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    d1 = make_adapter(
        tmp_path / "a1", seed=22, dims=TINY_DIMS, rank=4, targets=all_targets, scale=0.2
    )
    a0 = load_peft_adapter("a0", d0, model)
    a1 = load_peft_adapter("a1", d1, model)
    assert any(proj == "gate" for _, proj in a1.weights)
    assert any(proj == "up" for _, proj in a1.weights)
    assert any(proj == "down" for _, proj in a1.weights)
    m0 = merge_peft_into_model(model, d0)
    m1 = merge_peft_into_model(model, d1)

    prompts = [[1, 5, 9, 13, 17], [2, 6, 10, 14, 18, 22], [3, 7, 11, 15]]
    steps = 12
    base_solo = _greedy(model, prompts[0], steps, None)
    a0_solo = _greedy(model, prompts[1], steps, a0)
    a1_solo = _greedy(model, prompts[2], steps, a1)
    assert a0_solo == _greedy(m0, prompts[1], steps, None)
    assert a1_solo == _greedy(m1, prompts[2], steps, None)
    assert a0_solo != _greedy(model, prompts[1], steps, None)

    pool = PagedKVPool(None, 2, 2, 8, torch.float32, torch.device("cpu"), dimensions=(64, 16))
    runner = PagedModelRunner(model, pool)
    adapters = [None, a0, a1]
    tables = [[0, 1], [2, 3], [4, 5]]
    outs: list[list[int]] = []
    pos = []
    for rid, (p, ad, blk) in enumerate(zip(prompts, adapters, tables, strict=True)):
        lora = LoraBatch.from_segments([ad], [len(p)], torch.device("cpu"))
        tok = runner.prefill_tokens(p, Segment(rid, 0, len(p), blk), lora=lora)
        outs.append([tok])
        pos.append(len(p))
    lora_mix = LoraBatch.from_segments(adapters, [1, 1, 1], torch.device("cpu"))
    for _ in range(steps - 1):
        segs = [Segment(rid, pos[rid], 1, tables[rid]) for rid in range(3)]
        toks = runner.decode_tokens([o[-1] for o in outs], segs, lora=lora_mix)
        for rid, tok in enumerate(toks):
            outs[rid].append(tok)
            pos[rid] += 1
    assert outs == [base_solo, a0_solo, a1_solo]


def test_worker_startup_and_runtime_adapters(tmp_path: Path) -> None:
    boot_dir = tmp_path / "boot"
    make_adapter(boot_dir / "boot_a", seed=1, dims=TINY_DIMS, rank=4)
    runtime_dir = make_adapter(tmp_path / "extra" / "rt_b", seed=2, dims=TINY_DIMS, rank=4)
    worker = ModelWorker(RunnerConfig(providers="fake", mode="worker", lora_dir=str(boot_dir)))
    assert "boot_a" in worker.adapters
    loaded = worker.load_adapter({"name": "rt_b", "path": str(runtime_dir)})
    assert loaded["id"] == "rt_b" and loaded["rank"] == 4
    unloaded = worker.unload_adapter("rt_b")
    assert unloaded == {"id": "rt_b", "object": "adapter", "deleted": True}
    assert "rt_b" not in worker.adapters
