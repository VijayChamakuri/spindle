"""Batched engine: a block KV pool, the scheduler and one engine-loop thread.

Callers :meth:`BatchedEngine.submit` a prompt and get a ``concurrent.futures.Future``
that resolves to a :class:`~spindle_runner.providers.GenerationResult`. Submissions and
cancellations go through a thread-safe inbox; the loop thread drains it between steps
and is the only thread that touches the scheduler, the allocator and the model.
"""

from __future__ import annotations

import itertools
import logging
import queue
import threading
from collections.abc import Sequence
from concurrent.futures import Future, InvalidStateError
from dataclasses import dataclass

import torch

from spindle_runner.decode import (
    DecodeGraph,
    DecodeInputs,
    TritonDecodeView,
    decode_bucket,
    live_tokens,
)
from spindle_runner.kv_blocks import BlockAllocator, PagedBatchView, PagedKVPool, Segment
from spindle_runner.model.lora import LoraBatch
from spindle_runner.model.qwen2 import Qwen2Model
from spindle_runner.providers import GenerationResult, StopCheck
from spindle_runner.scheduler import Request, Scheduler, StepRunner, StepStats, TokenHandler

log = logging.getLogger(__name__)

FAKE_VOCAB = 256


class RequestCancelledError(RuntimeError):
    """The request was cancelled (or dropped after an engine failure) before finishing."""


class FakeStepRunner:
    """Deterministic runner matching ``FakeModelProvider``: next = (last + 1) mod 256."""

    def prefill(self, request: Request) -> int:
        return (request.prompt_ids[-1] + 1) % FAKE_VOCAB

    def decode(self, requests: Sequence[Request]) -> list[int]:
        return [(r.output[-1] + 1) % FAKE_VOCAB for r in requests]


class PagedModelRunner:
    """Runs Spindle's Qwen2 model with KV read and written through block tables."""

    def __init__(
        self,
        model: Qwen2Model,
        pool: PagedKVPool,
        *,
        attention: str | None = None,
        cuda_graphs: bool = True,
    ) -> None:
        self.model = model
        self.pool = pool
        self.device = model.embed.weight.device
        self.attention = attention or ("triton" if self.device.type == "cuda" else "torch")
        self.cuda_graphs = cuda_graphs and self.device.type == "cuda"
        self.graphs: dict[int, DecodeGraph] = {}

    def prefill(self, request: Request) -> int:
        return self.prefill_tokens(
            request.prompt_ids, Segment(request.request_id, 0, len(request.prompt_ids))
        )

    def prefill_tokens(
        self, prompt: list[int], segment: Segment, *, lora: LoraBatch | None = None
    ) -> int:
        return int(
            self.extend_logits(prompt, segment, last_only=True, lora=lora)[-1].argmax().item()
        )

    @torch.inference_mode()
    def extend_logits(
        self,
        tokens: list[int],
        segment: Segment,
        *,
        last_only: bool,
        lora: LoraBatch | None = None,
    ) -> torch.Tensor:
        view = PagedBatchView(self.pool, [segment])
        ids = torch.tensor(tokens, dtype=torch.long, device=self.device)
        positions = torch.arange(segment.start, segment.start + segment.n, device=self.device)
        return self.model(ids, positions, cache=view, last_only=last_only, lora=lora)

    @torch.inference_mode()
    def extend_logits_batch(
        self,
        token_seqs: list[list[int]],
        segments: list[Segment],
        *,
        lora: LoraBatch | None = None,
    ) -> torch.Tensor:
        view = PagedBatchView(self.pool, segments)
        ids = torch.tensor(
            [tok for seq in token_seqs for tok in seq], dtype=torch.long, device=self.device
        )
        positions = torch.tensor(
            [pos for seg in segments for pos in range(seg.start, seg.start + seg.n)],
            dtype=torch.long,
            device=self.device,
        )
        return self.model(ids, positions, cache=view, last_only=False, lora=lora)

    @torch.inference_mode()
    def embed_tokens(self, tokens: list[int], *, lora: LoraBatch | None = None) -> list[float]:
        ids = torch.tensor(tokens, dtype=torch.long, device=self.device)
        positions = torch.arange(len(tokens), dtype=torch.long, device=self.device)
        hidden = self.model(ids, positions, cache=None, lora=lora, return_hidden=True)
        pooled = hidden.mean(dim=0).to(torch.float32)
        normed = torch.nn.functional.normalize(pooled, p=2, dim=-1)
        return normed.cpu().tolist()

    def decode(self, requests: Sequence[Request]) -> list[int]:
        alloc = self.pool.allocator
        assert alloc is not None
        starts = [alloc.num_tokens(r.request_id) - 1 for r in requests]
        return self.decode_tokens(
            [r.output[-1] for r in requests],
            [Segment(r.request_id, s, 1) for r, s in zip(requests, starts, strict=True)],
        )

    @torch.inference_mode()
    def decode_tokens(
        self,
        tokens: list[int],
        segments: list[Segment],
        *,
        lora: LoraBatch | None = None,
    ) -> list[int]:
        if self.attention == "triton" and lora is None:
            count = len(tokens)
            bucket = decode_bucket(count, self.cuda_graphs)
            batch = DecodeInputs.from_batch(self.pool, tokens, segments, bucket)
            if self.cuda_graphs and count <= 32:
                if bucket not in self.graphs:
                    static = batch.to(self.device)
                    static.lengths.zero_()
                    self.graphs[bucket] = DecodeGraph(
                        self.model, self.pool, static, self.model.cfg.max_position_embeddings
                    )
                return live_tokens(self.graphs[bucket](batch), count)
            batch = batch.to(self.device)
            view = TritonDecodeView(self.pool, batch)
            return self.model(batch.ids, batch.positions, cache=view).argmax(dim=-1).tolist()
        view = PagedBatchView(self.pool, segments)
        ids = torch.tensor(tokens, dtype=torch.long, device=self.device)
        positions = torch.tensor(
            [seg.start for seg in segments], dtype=torch.long, device=self.device
        )
        logits = self.model(ids, positions, cache=view, lora=lora)
        return torch.argmax(logits, dim=-1).tolist()


@dataclass
class _Submit:
    request: Request
    future: Future[GenerationResult]
    accepted: Future[None] | None


@dataclass
class _Cancel:
    request_id: int


_STOP = object()


class BatchedEngine:
    """Continuous-batching engine; also usable as a ``ModelProvider``."""

    def __init__(self, scheduler: Scheduler, max_context: int, record_stats: bool = False) -> None:
        self.scheduler = scheduler
        self.max_context = max_context
        self.record_stats = record_stats
        self.step_stats: list[StepStats] = []
        self._ids = itertools.count()
        self._inbox: queue.SimpleQueue[object] = queue.SimpleQueue()
        self._futures: dict[int, Future[GenerationResult]] = {}
        self._thread: threading.Thread | None = None
        self._start_lock = threading.Lock()
        self._stopping = False

    @property
    def eos_token_ids(self) -> frozenset[int]:
        return self.scheduler.eos_token_ids

    # -- public API (any thread) -------------------------------------------------------

    def submit(
        self,
        prompt_token_ids: list[int],
        max_new_tokens: int,
        should_stop: StopCheck | None = None,
    ) -> Future[GenerationResult]:
        """Queue a request. The future fails with QueueFullError or RequestTooLargeError
        if the scheduler rejects it."""
        return self.submit_with_id(prompt_token_ids, max_new_tokens, should_stop)[1]

    def submit_with_id(
        self,
        prompt_token_ids: list[int],
        max_new_tokens: int,
        should_stop: StopCheck | None = None,
        *,
        on_token: TokenHandler | None = None,
        accepted: Future[None] | None = None,
    ) -> tuple[int, Future[GenerationResult]]:
        """Like :meth:`submit`, also returning the request id for :meth:`cancel`."""
        future: Future[GenerationResult] = Future()
        request_id = next(self._ids)
        if max_new_tokens == 0:
            future.set_result(GenerationResult([], "length"))
            if accepted is not None:
                _resolve(accepted)
            return request_id, future
        if len(prompt_token_ids) + max_new_tokens > self.max_context:
            raise ValueError(
                f"prompt ({len(prompt_token_ids)} tokens) plus max_new_tokens "
                f"({max_new_tokens}) exceeds the model context of {self.max_context}"
            )
        request = Request(
            request_id, list(prompt_token_ids), max_new_tokens, should_stop, on_token=on_token
        )
        future.add_done_callback(lambda done: self.cancel(request_id) if done.cancelled() else None)
        with self._start_lock:
            if self._stopping:
                raise RequestCancelledError("engine is stopping")
            self._ensure_started()
            self._inbox.put(_Submit(request, future, accepted))
        return request_id, future

    def cancel(self, request_id: int) -> None:
        self._inbox.put(_Cancel(request_id))

    def generate_greedy(
        self,
        prompt_token_ids: list[int],
        max_new_tokens: int,
        should_stop: StopCheck | None = None,
    ) -> GenerationResult:
        return self.submit(prompt_token_ids, max_new_tokens, should_stop).result()

    def stop(self, timeout: float | None = 10.0) -> None:
        with self._start_lock:
            thread = self._thread
            if thread is not None and not self._stopping:
                self._stopping = True
                self._inbox.put(_STOP)
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    # -- loop thread -------------------------------------------------------------------

    def _ensure_started(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._loop, name="spindle-engine", daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        try:
            self._run_steps()
        finally:
            with self._start_lock:
                self._stopping = True
            error = RequestCancelledError("engine stopped")
            self._fail_all(error)
            while True:
                try:
                    item = self._inbox.get_nowait()
                except queue.Empty:
                    break
                if isinstance(item, _Submit):
                    if item.accepted is not None:
                        _resolve(item.accepted, error=error)
                    _resolve(item.future, error=error)
            with self._start_lock:
                self._thread = None
                self._stopping = False

    def _run_steps(self) -> None:
        while True:
            block = not self.scheduler.has_work()
            if not self._drain(block):
                return
            if not self.scheduler.has_work():
                continue
            try:
                finished = self.scheduler.step()
            except Exception as err:  # noqa: BLE001 - fail in-flight callers and keep serving
                log.error(
                    "engine step failed (%s); dropping in-flight requests", type(err).__name__
                )
                self._fail_all(err)
                continue
            if self.record_stats and self.scheduler.last_stats is not None:
                self.step_stats.append(self.scheduler.last_stats)
            for r in finished:
                fut = self._futures.pop(r.request_id)
                if r.error is not None:
                    _resolve(fut, error=r.error)
                else:
                    assert r.finish_reason is not None
                    _resolve(fut, GenerationResult(list(r.output), r.finish_reason))

    def _drain(self, block: bool) -> bool:
        """Apply queued commands; return False when asked to stop."""
        try:
            item = self._inbox.get() if block else self._inbox.get_nowait()
        except queue.Empty:
            return True
        while True:
            if item is _STOP:
                return False
            self._apply(item)
            try:
                item = self._inbox.get_nowait()
            except queue.Empty:
                return True

    def _apply(self, item: object) -> None:
        if isinstance(item, _Submit):
            try:
                if item.future.cancelled():
                    raise RequestCancelledError("caller cancelled")
                self.scheduler.submit(item.request)
            except Exception as err:  # noqa: BLE001 - rejection goes to the caller
                if item.accepted is not None:
                    _resolve(item.accepted, error=err)
                _resolve(item.future, error=err)
                return
            self._futures[item.request.request_id] = item.future
            if item.accepted is not None:
                _resolve(item.accepted)
        elif isinstance(item, _Cancel):
            if self.scheduler.cancel(item.request_id) is not None:
                fut = self._futures.pop(item.request_id)
                _resolve(fut, error=RequestCancelledError("request cancelled"))

    def _fail_all(self, err: BaseException) -> None:
        for r in self.scheduler.abort_all():
            fut = self._futures.pop(r.request_id, None)
            if fut is not None:
                _resolve(fut, error=err)


def _resolve[T](
    future: Future[T], result: T | None = None, *, error: BaseException | None = None
) -> None:
    try:
        if error is None:
            future.set_result(result)
        else:
            future.set_exception(error)
    except InvalidStateError:
        # The caller can cancel between any state inspection and settlement.
        pass
    except BaseException:  # noqa: BLE001 - a caller's done callback must not kill the loop
        log.error("future callback failed")


def build_fake_engine(
    max_batch_size: int, max_queue: int, kv_block_size: int, kv_num_blocks: int, max_context: int
) -> BatchedEngine:
    allocator = BlockAllocator(kv_num_blocks, kv_block_size)
    scheduler = Scheduler(allocator, FakeStepRunner(), frozenset(), max_batch_size, max_queue)
    return BatchedEngine(scheduler, max_context)


def build_paged_engine(
    model: Qwen2Model,
    eos_token_ids: frozenset[int],
    max_batch_size: int,
    max_queue: int,
    kv_block_size: int,
    kv_num_blocks: int,
    record_stats: bool = False,
    *,
    attention: str | None = None,
    cuda_graphs: bool = True,
) -> BatchedEngine:
    cfg = model.cfg
    weight = model.embed.weight
    bytes_per_slot = PagedKVPool.bytes_per_slot(
        cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim, weight.dtype
    )
    allocator = BlockAllocator(kv_num_blocks, kv_block_size, bytes_per_slot)
    pool = PagedKVPool(
        allocator,
        cfg.num_hidden_layers,
        cfg.num_key_value_heads,
        cfg.head_dim,
        weight.dtype,
        weight.device,
    )
    runner: StepRunner = PagedModelRunner(model, pool, attention=attention, cuda_graphs=cuda_graphs)
    scheduler = Scheduler(allocator, runner, eos_token_ids, max_batch_size, max_queue)
    return BatchedEngine(scheduler, cfg.max_position_embeddings, record_stats)
