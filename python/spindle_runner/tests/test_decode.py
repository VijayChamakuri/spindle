import pytest
import torch

from spindle_runner.decode import DecodeInputs, decode_bucket, live_tokens
from spindle_runner.kv_blocks import PagedKVPool, Segment


@pytest.mark.parametrize(
    ("size", "expected"), [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (32, 32), (33, 33)]
)
def test_bucket(size, expected):
    assert decode_bucket(size, True) == expected
    assert decode_bucket(size, False) == size


def test_padded_rows_have_no_live_tokens_and_no_output():
    pool = PagedKVPool(None, 1, 1, 8, torch.float32, "cpu", dimensions=(8, 16))
    segments = [Segment(1, 0, 1, [4]), Segment(2, 16, 1, [1, 3]), Segment(3, 2, 1, [5])]
    batch = DecodeInputs.from_batch(pool, [6, 7, 8], segments, 4)
    assert batch.ids.tolist() == [6, 7, 8, 0]
    assert batch.positions.tolist() == [0, 16, 2, 0]
    assert batch.lengths.tolist() == [1, 17, 3, 0]
    assert batch.tables.tolist() == [[4, 0], [1, 3], [5, 0], [0, 0]]
    logits = torch.tensor([[3.0, 1.0], [1.0, 3.0], [3.0, 1.0], [float("nan"), float("nan")]])
    assert live_tokens(logits, 3) == [0, 1, 0]
