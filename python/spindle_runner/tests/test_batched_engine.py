import threading
from collections.abc import Sequence

import pytest

from spindle_runner.batched_engine import BatchedEngine, FakeStepRunner, RequestCancelledError
from spindle_runner.kv_blocks import BlockAllocator
from spindle_runner.scheduler import Request, Scheduler


class DecodeGate(FakeStepRunner):
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.fail = False

    def decode(self, requests: Sequence[Request]) -> list[int]:
        entered, release = self.entered, self.release
        entered.set()
        assert release.wait(5)
        if self.fail:
            self.fail = False
            raise RuntimeError("injected step failure")
        return super().decode(requests)


@pytest.fixture
def gated_engine():
    runner = DecodeGate()
    engine = BatchedEngine(Scheduler(BlockAllocator(64, 4), runner, frozenset(), 3, 8), 128)
    try:
        yield engine, runner
    finally:
        runner.release.set()
        engine.stop()


def test_immediate_cancel_preserves_peer(gated_engine) -> None:
    engine, runner = gated_engine
    gate = engine.submit([0], 2)
    assert runner.entered.wait(5)
    first = engine.submit([1], 2)
    second = engine.submit([2], 2)
    assert first.cancel()
    runner.release.set()
    assert gate.result(5).token_ids == [1, 2]
    assert second.result(5).token_ids == [3, 4]
    assert engine._thread.is_alive()


@pytest.mark.parametrize("fail", [False, True])
def test_cancel_during_shared_terminal_step(gated_engine, fail: bool) -> None:
    engine, runner = gated_engine
    gate = engine.submit([0], 2)
    assert runner.entered.wait(5)
    first = engine.submit([1], 2)
    second = engine.submit([2], 2)
    # Gate the next decode too, after the two requests have been admitted.
    release = runner.release
    runner.entered, runner.release = threading.Event(), threading.Event()
    release.set()
    assert gate.result(5).token_ids == [1, 2]
    assert runner.entered.wait(5)
    runner.fail = fail
    assert first.cancel()
    runner.release.set()
    if fail:
        with pytest.raises(RuntimeError, match="injected"):
            second.result(5)
    else:
        assert second.result(5).token_ids == [3, 4]
    assert engine._thread.is_alive()
    assert engine.submit([4], 1).result(5).token_ids == [5]
    assert engine.scheduler.allocator.stats().blocks_in_use == 0


@pytest.mark.parametrize("explicit_cancel", [False, True])
def test_running_cancel_releases_blocks(gated_engine, explicit_cancel: bool) -> None:
    engine, runner = gated_engine
    request_id, future = engine.submit_with_id([0], 40)
    assert runner.entered.wait(5)
    assert engine.scheduler.allocator.stats().blocks_in_use > 0
    if explicit_cancel:
        engine.cancel(request_id)
    assert future.cancel()
    runner.release.set()
    assert engine.submit([4], 1).result(5).token_ids == [5]
    assert engine.scheduler.allocator.stats().blocks_in_use == 0
    assert engine._thread.is_alive()


def test_explicit_cancel_settles_pending_future(gated_engine) -> None:
    engine, runner = gated_engine
    request_id, future = engine.submit_with_id([0], 40)
    assert runner.entered.wait(5)
    engine.cancel(request_id)
    runner.release.set()
    with pytest.raises(RequestCancelledError):
        future.result(5)
    assert engine.scheduler.allocator.stats().blocks_in_use == 0
