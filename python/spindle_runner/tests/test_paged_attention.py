import os
import sys
from pathlib import Path

import pytest
import torch

from spindle_runner.batched_engine import PagedModelRunner
from spindle_runner.decode import DecodeInputs, TritonDecodeView
from spindle_runner.kv_blocks import PagedBatchView, PagedKVPool, Segment, blocks_needed
from spindle_runner.model import load_model
from spindle_runner.model.config import Qwen2Config
from spindle_runner.model.qwen2 import Qwen2Model

TOLERANCE = {torch.float32: 1e-4, torch.float16: 2e-2, torch.bfloat16: 2e-2}


@pytest.fixture(scope="module")
def triton_device():
    if sys.platform == "darwin":
        pytest.skip("Triton decode tests require Linux CUDA or the Linux CPU interpreter")
    if os.getenv("TRITON_INTERPRET") == "1":
        __import__("triton")
        return "cpu"
    if not torch.cuda.is_available():
        pytest.skip("Run with CUDA or TRITON_INTERPRET=1")
    __import__("triton")
    return "cuda"


@pytest.mark.parametrize("batch", [1, 4, 16])
@pytest.mark.parametrize("context", [1, 15, 16, 17, 300, 2048])
@pytest.mark.parametrize(("heads", "kv", "dim"), [(14, 2, 64), (28, 4, 128)])
@pytest.mark.parametrize("dtype", list(TOLERANCE), ids=["fp32", "fp16", "bf16"])
def test_decode_matches_paged_torch(
    triton_device, batch, context, heads, kv, dim, dtype, record_property
):
    device = triton_device
    generator = torch.Generator().manual_seed(17)
    lengths = [max(1, context - ((i * 19) % max(1, context // 2))) for i in range(batch)]
    block_counts = [blocks_needed(n, 16) for n in lengths]
    n_blocks = sum(block_counts) + batch
    blocks = torch.randperm(n_blocks, generator=generator).tolist()
    segments = []
    start = 0
    for i, (length, count) in enumerate(zip(lengths, block_counts, strict=True)):
        segments.append(Segment(i, length - 1, 1, blocks[start : start + count]))
        start += count

    def random(shape):
        return torch.randn(shape, generator=generator).to(device=device, dtype=dtype)

    pool = PagedKVPool(None, 1, kv, dim, dtype, device, dimensions=(n_blocks, 16))
    pool.keys[0] = random(pool.keys[0].shape)
    pool.values[0] = random(pool.values[0].shape)
    q, k, v = random((heads, batch, dim)), random((kv, batch, dim)), random((kv, batch, dim))
    expected = PagedBatchView(pool, segments).attend(0, q, k, v)
    keys, values = pool.keys[0].clone(), pool.values[0].clone()

    for seg in segments:
        block, offset = seg.blocks[-1], seg.start % 16
        pool.keys[0][block, :, offset] = 99
        pool.values[0][block, :, offset] = 99
    inputs = DecodeInputs.from_batch(pool, [1] * batch, segments, batch).to(device)
    actual = TritonDecodeView(pool, inputs).attend(0, q, k, v)
    torch.testing.assert_close(pool.keys[0], keys, atol=0, rtol=0)
    torch.testing.assert_close(pool.values[0], values, atol=0, rtol=0)
    record_property("max_abs_error", (actual.float() - expected.float()).abs().max().item())
    torch.testing.assert_close(actual.float(), expected.float(), atol=TOLERANCE[dtype], rtol=0)


@torch.inference_mode()
def logprob_delta(model, device):
    weight, cfg = model.embed.weight, model.cfg
    pool = PagedKVPool(
        None,
        cfg.num_hidden_layers,
        cfg.num_key_value_heads,
        cfg.head_dim,
        weight.dtype,
        device,
        dimensions=(5, 16),
    )
    prompt = [5, 7, 2, 9, 10, 11, 8, 4, 13, 12, 14, 15, 16, 17, 18, 19]
    table = [3, 1]
    runner = PagedModelRunner(model, pool, attention="torch")
    token = runner.prefill_tokens(prompt, Segment(0, 0, len(prompt), [table[0]]))
    segments = [Segment(0, len(prompt), 1, table)]
    batch = DecodeInputs.from_batch(pool, [token], segments, 1).to(device)
    expected = model(batch.ids, batch.positions, cache=PagedBatchView(pool, segments))
    actual = model(batch.ids, batch.positions, cache=TritonDecodeView(pool, batch))
    return (actual.float().log_softmax(-1) - expected.float().log_softmax(-1)).abs().max().item()


def test_qwen_shaped_fp32_logprobs(triton_device):
    torch.manual_seed(31)
    cfg = Qwen2Config(128, 896, 1024, 1, 14, 2, 128, 1e-6, 1e6, True)
    model = Qwen2Model(cfg).to(triton_device).eval()
    assert logprob_delta(model, triton_device) <= 1e-4


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_pinned_qwen_logprobs(triton_device, dtype, record_property):
    checkpoint = os.getenv("SPINDLE_M5_QWEN_CHECKPOINT")
    if triton_device != "cuda" or not checkpoint:
        pytest.skip("The pinned checkpoint logprob test runs in the CUDA benchmark")
    model = load_model(Path(checkpoint), dtype, triton_device)
    delta = logprob_delta(model, triton_device)
    record_property("max_abs_logprob", delta)
    assert delta < float("inf")
    if dtype == torch.float32:
        assert delta <= 1e-4


def test_cuda_graph_replays_ragged_batches(triton_device, tiny_checkpoint):
    if triton_device != "cuda":
        pytest.skip("CUDA graph replay requires a GPU")
    model = load_model(tiny_checkpoint(), device="cuda")
    cfg = model.cfg
    pool = PagedKVPool(
        None,
        cfg.num_hidden_layers,
        cfg.num_key_value_heads,
        cfg.head_dim,
        torch.float32,
        "cuda",
        dimensions=(8, 16),
    )
    eager = PagedModelRunner(model, pool, cuda_graphs=False)
    captured = PagedModelRunner(model, pool)
    segments = [Segment(0, 0, 1, [6]), Segment(1, 16, 1, [2, 5]), Segment(2, 4, 1, [4])]
    for tokens, order in [([4, 5, 6], segments), ([11, 12, 13], segments[::-1])]:
        expected = eager.decode_tokens(tokens, order)
        before = pool.keys[0][0].clone()
        assert captured.decode_tokens(tokens, order) == expected
        torch.testing.assert_close(pool.keys[0][0], before, atol=0, rtol=0)
    assert list(captured.graphs) == [4]
