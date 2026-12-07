from __future__ import annotations

from collections.abc import Sequence

import pytest

from spindle_runner.batched_engine import FakeStepRunner
from spindle_runner.kv_blocks import BlockAllocator
from spindle_runner.scheduler import (
    QueueFullError,
    Request,
    RequestTooLargeError,
    Scheduler,
)


class RecordingRunner(FakeStepRunner):
    def __init__(self) -> None:
        self.prefilled: list[int] = []
        self.decode_batches: list[list[int]] = []

    def prefill(self, request: Request) -> int:
        self.prefilled.append(request.request_id)
        return super().prefill(request)

    def decode(self, requests: Sequence[Request]) -> list[int]:
        self.decode_batches.append([r.request_id for r in requests])
        return super().decode(requests)


def make(num_blocks=100, block_size=4, max_batch=8, max_queue=64, eos=frozenset()):
    runner = RecordingRunner()
    alloc = BlockAllocator(num_blocks, block_size)
    return Scheduler(alloc, runner, eos, max_batch, max_queue), runner, alloc


def req(i: int, prompt_len: int = 3, max_new: int = 4, **kw) -> Request:
    return Request(i, list(range(10, 10 + prompt_len)), max_new, **kw)


def drain(s: Scheduler, limit: int = 1000) -> list[Request]:
    done = []
    for _ in range(limit):
        if not s.has_work():
            return done
        done += s.step()
    raise AssertionError("scheduler did not drain")


def test_fifo_admission_and_outputs() -> None:
    s, runner, alloc = make(max_batch=2)
    for i in range(4):
        s.submit(req(i, max_new=3))
    s.step()
    assert runner.prefilled == [0, 1]
    assert [r.request_id for r in s.running] == [0, 1]
    done = drain(s)
    assert runner.prefilled == [0, 1, 2, 3]
    assert [r.request_id for r in done] == [0, 1, 2, 3]
    assert alloc.stats().blocks_in_use == 0


def test_outputs_follow_fake_model() -> None:
    s, _, _ = make()
    r = req(0, prompt_len=2, max_new=4)  # prompt ends in 11
    s.submit(r)
    drain(s)
    assert r.output == [12, 13, 14, 15]
    assert (r.finish_reason, r.state) == ("length", "finished")


def test_max_batch_respected() -> None:
    s, runner, _ = make(max_batch=3)
    for i in range(10):
        s.submit(req(i, max_new=5))
    while s.has_work():
        s.step()
        assert len(s.running) <= 3
    assert max(len(b) for b in runner.decode_batches) == 3


def test_reservation_blocks_admission_until_blocks_free() -> None:
    # Worst case: ceil((4 + 4) / 4) = 2 blocks each; the pool holds 3.
    s, runner, alloc = make(num_blocks=3, block_size=4)
    s.submit(req(0, prompt_len=4, max_new=4))
    s.submit(req(1, prompt_len=4, max_new=4))
    s.step()
    assert [r.request_id for r in s.running] == [0]
    assert s.reserved_blocks == 2
    # Lazy: only one block is physically taken so far, yet request 1 still waits.
    assert alloc.stats().blocks_in_use < 3
    assert [r.request_id for r in s.waiting] == [1]
    drain(s)
    assert runner.prefilled == [0, 1]
    assert s.reserved_blocks == 0


def test_head_of_line_is_not_skipped() -> None:
    s, runner, _ = make(num_blocks=4, block_size=4)
    s.submit(req(0, prompt_len=4, max_new=4))  # 2 blocks
    s.submit(req(1, prompt_len=8, max_new=4))  # 3 blocks: does not fit beside 0
    s.submit(req(2, prompt_len=1, max_new=1))  # 1 block: would fit, but must wait its turn
    s.step()
    assert runner.prefilled == [0]
    drain(s)
    assert runner.prefilled == [0, 1, 2]


def test_oversize_request_rejected() -> None:
    s, _, _ = make(num_blocks=2, block_size=4)
    with pytest.raises(RequestTooLargeError, match="pool has 2"):
        s.submit(req(0, prompt_len=6, max_new=4))
    assert not s.has_work()


def test_queue_full() -> None:
    s, _, _ = make(max_queue=2)
    s.submit(req(0))
    s.submit(req(1))
    with pytest.raises(QueueFullError):
        s.submit(req(2))


def test_cancel_waiting_and_running_frees_blocks() -> None:
    s, _, alloc = make(max_batch=1)
    s.submit(req(0, max_new=50))
    s.submit(req(1, max_new=50))
    s.step()
    assert alloc.has(0)
    waiting = s.cancel(1)
    assert waiting is not None and waiting.state == "cancelled"
    running = s.cancel(0)
    assert running is not None and running.state == "cancelled"
    assert not alloc.has(0)
    assert alloc.stats().blocks_in_use == 0 and s.reserved_blocks == 0
    assert not s.has_work()
    assert s.cancel(99) is None


def test_finished_requests_free_in_the_same_step() -> None:
    s, _, alloc = make()
    s.submit(req(0, max_new=1))  # finishes on its prefill token
    s.submit(req(1, max_new=2))  # finishes on its first decode
    done = s.step()
    assert {r.request_id for r in done} == {0, 1}
    assert alloc.stats().blocks_in_use == 0
    assert not s.running


def test_eos_and_stop_callback() -> None:
    s, _, _ = make(eos=frozenset({15}))
    a = req(0, prompt_len=2, max_new=10)  # 12, 13, 14, 15 -> eos
    b = req(1, prompt_len=2, max_new=10, should_stop=lambda ids: 13 in ids)
    s.submit(a)
    s.submit(b)
    drain(s)
    assert (a.output, a.finish_reason) == ([12, 13, 14, 15], "stop")
    assert (b.output, b.finish_reason) == ([12, 13], "stop")


def test_all_blocks_free_after_drain_and_stats_sampled() -> None:
    s, _, alloc = make(num_blocks=40, block_size=2, max_batch=5)
    for i in range(12):
        s.submit(req(i, prompt_len=1 + i % 5, max_new=1 + (i * 7) % 9))
    drain(s)
    assert alloc.stats().blocks_in_use == 0
    alloc.check_invariants()
    st = s.last_stats
    assert st is not None and 0 <= st.kv_waste <= 1 and 0 <= st.contiguous_waste <= 1


def test_invalid_requests() -> None:
    s, _, _ = make()
    with pytest.raises(ValueError):
        s.submit(Request(0, [], 3))
    with pytest.raises(ValueError):
        s.submit(Request(1, [1], 0))
