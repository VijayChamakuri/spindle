from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from spindle_runner.config import ConfigError, load_config
from spindle_runner.model import load_model, model_weight_bytes
from spindle_runner.model.quant import (
    INT4_GROUP_SIZE,
    Int4Linear,
    Int8Linear,
    dequantize_int4,
    dequantize_int8,
    quantize_int4,
    quantize_int8,
)


def test_int8_round_trip_error_bound_and_linear_parity() -> None:
    g = torch.Generator().manual_seed(42)
    weight = torch.randn(64, 256, generator=g, dtype=torch.float32) * 0.5
    bias = torch.randn(64, generator=g, dtype=torch.float32)
    q, scale = quantize_int8(weight, torch.float32)
    assert q.dtype == torch.int8
    deq = dequantize_int8(q, scale, torch.float32)
    row_bound = weight.abs().amax(dim=1, keepdim=True) / (2.0 * 127.0) + 1e-6
    assert bool(((weight - deq).abs() <= row_bound).all())

    x = torch.randn(7, 256, generator=g, dtype=torch.float32)
    layer = Int8Linear(q, scale, bias)
    actual = layer(x)
    ref = F.linear(x, deq, bias)
    assert float((actual - ref).abs().max().item()) <= 1e-4


@pytest.mark.parametrize("in_features", [64, 128, 200, 256])
def test_int4_round_trip_error_bound_and_linear_parity(in_features: int) -> None:
    g = torch.Generator().manual_seed(100 + in_features)
    weight = torch.randn(48, in_features, generator=g, dtype=torch.float32) * 0.5
    bias = torch.randn(48, generator=g, dtype=torch.float32)
    q, scale = quantize_int4(weight, torch.float32, INT4_GROUP_SIZE)
    assert q.dtype == torch.uint8
    deq = dequantize_int4(q, scale, in_features, torch.float32, INT4_GROUP_SIZE)
    assert deq.shape == weight.shape

    for start in range(0, in_features, INT4_GROUP_SIZE):
        end = min(start + INT4_GROUP_SIZE, in_features)
        chunk = weight[:, start:end]
        bound = chunk.abs().amax(dim=1, keepdim=True) / (2.0 * 7.0) + 1e-6
        assert bool(((chunk - deq[:, start:end]).abs() <= bound).all())

    x = torch.randn(5, in_features, generator=g, dtype=torch.float32)
    layer = Int4Linear(q, scale, in_features, bias, INT4_GROUP_SIZE)
    actual = layer(x)
    ref = F.linear(x, deq, bias)
    assert float((actual - ref).abs().max().item()) <= 1e-4


@pytest.mark.parametrize("tied", [True, False])
def test_load_model_quantizes_decoder_linears_only(tiny_checkpoint, tied: bool) -> None:
    ckpt: Path = tiny_checkpoint(tied=tied, seed=7)
    fp32 = load_model(ckpt, dtype=torch.float32, device="cpu", weights="fp32")
    int8 = load_model(ckpt, dtype=torch.float32, device="cpu", weights="int8")
    int4 = load_model(ckpt, dtype=torch.float32, device="cpu", weights="int4")

    assert model_weight_bytes(int4) < model_weight_bytes(int8) < model_weight_bytes(fp32)

    for model, cls in ((int8, Int8Linear), (int4, Int4Linear)):
        assert model.embed.weight.dtype == torch.float32
        assert model.final_norm.weight.dtype == torch.float32
        if not tied:
            assert model.head is not None and model.head.weight.dtype == torch.float32
        for block in model.blocks:
            assert block.attn_norm.weight.dtype == torch.float32
            assert block.mlp_norm.weight.dtype == torch.float32
            for mod in (
                block.attn.wq,
                block.attn.wk,
                block.attn.wv,
                block.attn.wo,
                block.mlp.gate,
                block.mlp.up,
                block.mlp.down,
            ):
                assert isinstance(mod, cls)

        ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
        pos = torch.arange(4, dtype=torch.long)
        logits = model(ids, pos)
        assert logits.shape == (4, model.cfg.vocab_size)
        assert bool(torch.isfinite(logits).all())


def test_weights_and_speculative_config() -> None:
    assert load_config({}).weights == "fp32"
    assert load_config({}).speculative == "off"
    for w in ("fp32", "int8", "int4"):
        assert load_config({"SPINDLE_WEIGHTS": w}).weights == w
    for s in ("off", "ngram", "draft"):
        assert load_config({"SPINDLE_SPECULATIVE": s}).speculative == s
    with pytest.raises(ConfigError, match="SPINDLE_WEIGHTS"):
        load_config({"SPINDLE_WEIGHTS": "int2"})
    with pytest.raises(ConfigError, match="SPINDLE_SPECULATIVE"):
        load_config({"SPINDLE_SPECULATIVE": "medusa"})
