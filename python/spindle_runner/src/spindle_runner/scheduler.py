"""Continuous batching scheduler (Python prototype; the Rust port is M4).

Requests wait in a bounded FIFO queue. Each :meth:`Scheduler.step`:

1. admits waiting requests in FIFO order while the batch has room and the pool can cover
   their worst case (admission stops at the first request that does not fit, so order is
   never skipped);
2. prefills each newly admitted request on its own and takes its first token;
3. runs one batched decode forward over every running request;
4. checks eos ids, ``max_new_tokens`` and stop callbacks per request, and frees finished
   requests' blocks in the same step.

Admission *reserves* a request's worst case, ``ceil((prompt + max_new_tokens) /
block_size)`` blocks, against the pool, but physical blocks are only taken as tokens are
written. Reservations never exceed the pool, so no running request can run out of blocks
mid-decode and M2 needs no preemption (that is M6). A request whose worst case exceeds the
whole pool is rejected at submission.

The scheduler is not thread-safe; :class:`~spindle_runner.batched_engine.BatchedEngine`
drives it from one thread.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from time import perf_counter
from typing import TYPE_CHECKING, Literal, Protocol

from spindle_runner.kv_blocks import (
    BlockAllocator,
    RequestId,
    blocks_needed,
    contiguous_reserved_tokens,
    contiguous_waste,
)
from spindle_runner.providers import FinishReason, StopCheck

if TYPE_CHECKING:
    from spindle_runner.metrics import RunnerMetrics

RequestState = Literal["waiting", "running", "finished", "cancelled"]
TokenHandler = Callable[[int, bool], bool]


class SchedulerError(RuntimeError):
    """Base class for request rejections."""


class QueueFullError(SchedulerError):
    """The waiting queue is at its limit."""


class RequestTooLargeError(SchedulerError):
    """The request's worst case needs more KV blocks than the whole pool holds."""


@dataclass(eq=False)
class Request:
    request_id: RequestId
    prompt_ids: list[int]
    max_new_tokens: int
    should_stop: StopCheck | None = None
    output: list[int] = field(default_factory=list)
    finish_reason: FinishReason | None = None
    state: RequestState = "waiting"
    reserved_blocks: int = 0
    on_token: TokenHandler | None = None
    submitted_at: float = field(default_factory=perf_counter)
    error: Exception | None = None


class StepRunner(Protocol):
    """Runs the model for the scheduler. KV slots are already allocated when called."""

    def prefill(self, request: Request) -> int:
        """Process the whole prompt; return the first generated token id."""
        ...

    def decode(self, requests: Sequence[Request]) -> list[int]:
        """Feed each request's last generated token; return one next token per request."""
        ...


@dataclass(frozen=True)
class StepStats:
    """KV usage sampled after a step's writes and before its frees."""

    batch_size: int
    blocks_in_use: int
    live_tokens: int
    kv_waste: float
    contiguous_waste: float


class Scheduler:
    def __init__(
        self,
        allocator: BlockAllocator,
        runner: StepRunner,
        eos_token_ids: frozenset[int],
        max_batch_size: int,
        max_queue: int,
    ) -> None:
        if max_batch_size < 1 or max_queue < 1:
            raise ValueError("max_batch_size and max_queue must be positive")
        self.allocator = allocator
        self.runner = runner
        self.eos_token_ids = eos_token_ids
        self.max_batch_size = max_batch_size
        self.max_queue = max_queue
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.reserved_blocks = 0
        self.last_stats: StepStats | None = None
        self.metrics: RunnerMetrics | None = None

    # -- submission --------------------------------------------------------------------

    def worst_case_blocks(self, request: Request) -> int:
        total = len(request.prompt_ids) + request.max_new_tokens
        return blocks_needed(total, self.allocator.block_size)

    def submit(self, request: Request) -> None:
        if not request.prompt_ids:
            raise ValueError("prompt_ids must not be empty")
        if request.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        need = self.worst_case_blocks(request)
        if need > self.allocator.num_blocks:
            raise RequestTooLargeError(
                f"request needs up to {need} KV blocks "
                f"({len(request.prompt_ids)} prompt + {request.max_new_tokens} new tokens); "
                f"the pool has {self.allocator.num_blocks}"
            )
        if len(self.waiting) >= self.max_queue:
            raise QueueFullError(f"the waiting queue is full ({self.max_queue} requests)")
        request.state = "waiting"
        self.waiting.append(request)
        self._observe_state()

    def cancel(self, request_id: RequestId) -> Request | None:
        """Cancel a waiting or running request and free its blocks."""
        for r in self.waiting:
            if r.request_id == request_id:
                self.waiting.remove(r)
                r.state = "cancelled"
                self._observe_state()
                return r
        for r in self.running:
            if r.request_id == request_id:
                self._release(r)
                r.state = "cancelled"
                self._observe_state()
                return r
        return None

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    # -- stepping ----------------------------------------------------------------------

    def step(self) -> list[Request]:
        """Run one scheduler step; return the requests that finished in it."""
        finished: list[Request] = []
        admitted = self._admit()
        if self.metrics is not None:
            self.metrics.batch_size.observe(len(self.running))
            self._observe_state()
        for request in admitted:
            self.allocator.allocate(request.request_id, len(request.prompt_ids))
            self._observe_state()
            self._accept(request, self.runner.prefill(request), finished)

        decoding = [r for r in self.running if r.finish_reason is None and r.error is None]
        if decoding:
            for r in decoding:
                self.allocator.append_tokens(r.request_id, 1)
            self._observe_state()
            for r, token in zip(decoding, self.runner.decode(decoding), strict=True):
                self._accept(r, token, finished)

        self.last_stats = self._sample()
        for r in finished:
            self._release(r)
            r.state = "finished"
        self._observe_state()
        return finished

    def abort_all(self) -> list[Request]:
        """Drop every waiting and running request (after a runner failure)."""
        dropped = list(self.waiting) + list(self.running)
        for r in list(self.running):
            self._release(r)
        self.waiting.clear()
        self._observe_state()
        for r in dropped:
            r.state = "cancelled"
        return dropped

    # -- internals ---------------------------------------------------------------------

    def _admit(self) -> list[Request]:
        admitted = []
        while self.waiting and len(self.running) < self.max_batch_size:
            need = self.worst_case_blocks(self.waiting[0])
            if self.reserved_blocks + need > self.allocator.num_blocks:
                break
            request = self.waiting.popleft()
            request.reserved_blocks = need
            request.state = "running"
            self.reserved_blocks += need
            self.running.append(request)
            admitted.append(request)
            if self.metrics is not None:
                self.metrics.queue.observe(perf_counter() - request.submitted_at)
        return admitted

    def _accept(self, request: Request, token: int, finished: list[Request]) -> None:
        request.output.append(token)
        if self.metrics is not None:
            self.metrics.tokens.inc()
        eos = token in self.eos_token_ids
        at_limit = len(request.output) >= request.max_new_tokens
        try:
            stop = request.on_token is not None and request.on_token(token, eos or at_limit)
        except Exception as err:  # noqa: BLE001 - a request callback owns its failure
            request.error = err
            finished.append(request)
            return
        if eos or stop:
            request.finish_reason = "stop"
        elif request.should_stop is not None and request.should_stop(request.output):
            request.finish_reason = "stop"
        elif at_limit:
            request.finish_reason = "length"
        else:
            return
        finished.append(request)

    def _release(self, request: Request) -> None:
        if self.allocator.has(request.request_id):
            self.allocator.free(request.request_id)
        self.running.remove(request)
        self.reserved_blocks -= request.reserved_blocks
        request.reserved_blocks = 0

    def _observe_state(self) -> None:
        if self.metrics is not None:
            self.metrics.running.set(len(self.running))
            self.metrics.waiting.set(len(self.waiting))
            self.metrics.kv_in_use.set(self.allocator.blocks_in_use)

    def _sample(self) -> StepStats:
        stats = self.allocator.stats()
        reserved = [
            contiguous_reserved_tokens(len(r.prompt_ids), r.max_new_tokens) for r in self.running
        ]
        live = [self.allocator.num_tokens(r.request_id) for r in self.running]
        return StepStats(
            batch_size=len(self.running),
            blocks_in_use=stats.blocks_in_use,
            live_tokens=stats.live_tokens,
            kv_waste=stats.kv_waste,
            contiguous_waste=contiguous_waste(reserved, live),
        )
