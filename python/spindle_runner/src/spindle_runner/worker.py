from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock
from time import perf_counter_ns
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Histogram, generate_latest
from pydantic import BaseModel, Field

from spindle_runner import __version__
from spindle_runner.batched_engine import FAKE_VOCAB, PagedModelRunner
from spindle_runner.config import RunnerConfig
from spindle_runner.kv_blocks import PagedKVPool, Segment, blocks_needed
from spindle_runner.metrics import RunnerMetrics
from spindle_runner.runtime import FAKE_CONTEXT, FAKE_MODEL_NAME, load_local_model
from spindle_runner.server import APIError, parse_chat_request, prepare_chat
from spindle_runner.streaming import CompletionText, first_stop
from spindle_runner.tokenizer import FakeTokenizer


class Extend(BaseModel):
    id: int
    tokens: list[int] = Field(min_length=1)
    position: int = Field(ge=0)
    sample: bool
    blocks: list[int]
    max_new_tokens: int = Field(ge=1)
    stop: list[str]


class Decode(BaseModel):
    id: int
    token: int
    position: int = Field(ge=1)
    blocks: list[int]


class Step(BaseModel):
    session: str
    extend: list[Extend] = Field(default_factory=list)
    decode: list[Decode] = Field(default_factory=list)
    drop: list[int] = Field(default_factory=list)


@dataclass
class Completion:
    codec: CompletionText | None
    stops: list[str]
    max_tokens: int
    position: int
    generated: int = 0
    previous: int | None = None
    finished: bool = False
    ids: list[int] = field(default_factory=list)


class ModelWorker:
    def __init__(self, cfg: RunnerConfig) -> None:
        self.cfg = cfg
        self.lock = Lock()
        self.session: str | None = None
        self.completions: dict[int, Completion] = {}
        self.metrics = RunnerMetrics(cfg.kv_num_blocks)
        self.compute = Histogram(
            "spindle_runner_worker_step_compute_seconds",
            "Model forward and detokenization time per worker call.",
            registry=self.metrics.registry,
        )
        self.model_runner: PagedModelRunner | None = None
        if cfg.providers == "fake":
            self.name = FAKE_MODEL_NAME
            self.tokenizer = FakeTokenizer()
            self.max_context = FAKE_CONTEXT
            self.eos: frozenset[int] = frozenset()
        else:
            model, self.eos, self.tokenizer = load_local_model(cfg)
            self.name = cfg.model_id
            self.max_context = model.cfg.max_position_embeddings
            weight = model.embed.weight
            pool = PagedKVPool(
                None,
                model.cfg.num_hidden_layers,
                model.cfg.num_key_value_heads,
                model.cfg.head_dim,
                weight.dtype,
                weight.device,
                dimensions=(cfg.kv_num_blocks, cfg.kv_block_size),
            )
            self.model_runner = PagedModelRunner(
                model, pool, attention=cfg.attention, cuda_graphs=cfg.cuda_graphs
            )

    def prepare(self, body: Any) -> dict:
        req = parse_chat_request(body)
        prompt, max_tokens = prepare_chat(
            req, self.name, self.tokenizer, self.cfg.max_new_tokens, self.max_context
        )
        if req.stream and self.tokenizer.incremental_decoder() is None:
            raise APIError(400, "streaming requires a byte-level tokenizer", param="stream")
        return {"prompt": prompt, "max_new_tokens": max_tokens, "stop": req.stop}

    def step(self, batch: Step) -> dict:
        with self.lock:
            if self.session != batch.session:
                self.completions.clear()
                self.session = batch.session
            for rid in batch.drop:
                self.completions.pop(rid, None)

            start = perf_counter_ns()
            tokens = []
            self.validate_blocks(batch)
            if batch.decode:
                for entry in batch.decode:
                    state = self.completions.get(entry.id)
                    if (
                        state is None
                        or state.finished
                        or entry.position != state.position
                        or entry.token != state.previous
                    ):
                        raise APIError(400, "unexpected decode position or token", param="decode")
                ids = [entry.token for entry in batch.decode]
                if self.model_runner is None:
                    output = [(token + 1) % FAKE_VOCAB for token in ids]
                else:
                    output = self.model_runner.decode_tokens(
                        ids,
                        [Segment(e.id, e.position, 1, e.blocks) for e in batch.decode],
                    )
                for entry, token in zip(batch.decode, output, strict=True):
                    self.completions[entry.id].position += 1
                    tokens.append(self.accept(entry.id, token))
            for entry in batch.extend:
                end = entry.position + len(entry.tokens)
                if self.model_runner is None:
                    token = (entry.tokens[-1] + 1) % FAKE_VOCAB
                else:
                    segment = Segment(entry.id, entry.position, len(entry.tokens), entry.blocks)
                    token = self.model_runner.prefill_tokens(entry.tokens, segment)
                if entry.sample:
                    if entry.id in self.completions:
                        raise APIError(400, "duplicate prefill", param="extend")
                    decoder = self.tokenizer.incremental_decoder()
                    codec = CompletionText(decoder, entry.stop) if decoder is not None else None
                    self.completions[entry.id] = Completion(
                        codec, entry.stop, entry.max_new_tokens, end
                    )
                    tokens.append(self.accept(entry.id, token))
            compute_ns = perf_counter_ns() - start
            self.compute.observe(compute_ns / 1e9)
            self.metrics.tokens.inc(len(tokens))
            self.metrics.batch_size.observe(len(batch.decode) + len(batch.extend))
            return {"tokens": tokens, "compute_ns": compute_ns}

    def validate_blocks(self, batch: Step) -> None:
        entries = [(e.id, e.position, 1, e.blocks) for e in batch.decode]
        entries += [(e.id, e.position, len(e.tokens), e.blocks) for e in batch.extend]
        ids: set[int] = set()
        reads: set[int] = set()
        writes: set[int] = set()
        size = self.cfg.kv_block_size
        for rid, start, count, table in entries:
            read = table[: start // size]
            write = table[start // size :]
            if (
                rid in ids
                or len(table) != blocks_needed(start + count, size)
                or any(block < 0 or block >= self.cfg.kv_num_blocks for block in table)
                or len(set(table)) != len(table)
                or writes.intersection(table)
                or reads.intersection(write)
            ):
                raise APIError(400, "invalid KV block table", param="blocks")
            ids.add(rid)
            reads.update(read)
            writes.update(write)

    def accept(self, rid: int, token: int) -> dict:
        state = self.completions[rid]
        state.generated += 1
        state.previous = token
        eos = token in self.eos
        terminal = eos or state.generated == state.max_tokens
        if state.codec is not None:
            delta, stop = state.codec.push(token, terminal)
        else:
            state.ids.append(token)
            text = self.tokenizer.decode(state.ids) if terminal or state.stops else ""
            cut = first_stop(text, state.stops)
            stop = cut is not None
            delta = text[:cut] if stop or terminal else ""
        state.finished = stop or terminal
        return {"id": rid, "token": token, "delta": delta, "stop": stop, "eos": eos}


def create_worker_app(worker: ModelWorker) -> FastAPI:
    app = FastAPI(title="spindle-worker", version=__version__)

    @app.exception_handler(APIError)
    async def api_error(_request: Request, exc: APIError) -> JSONResponse:
        return exc.response()

    @app.exception_handler(RequestValidationError)
    async def invalid_protocol(_request: Request, _exc: RequestValidationError) -> JSONResponse:
        return APIError(400, "invalid worker step", param="body").response()

    @app.get("/healthz")
    def healthz() -> dict:
        revision = worker.cfg.model_revision if worker.cfg.providers == "local" else None
        return {
            "status": "ok",
            "version": __version__,
            "mode": "worker",
            "model": worker.name,
            "model_revision": revision,
            "dtype": worker.cfg.dtype,
            "device": worker.cfg.device,
            "block_size": worker.cfg.kv_block_size,
            "num_blocks": worker.cfg.kv_num_blocks,
        }

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(
            generate_latest(worker.metrics.registry),
            headers={"Content-Type": CONTENT_TYPE_LATEST},
        )

    @app.post("/prepare")
    async def prepare(request: Request) -> dict:
        try:
            body = await request.json()
        except ValueError as err:
            raise APIError(400, "request body must be valid JSON", param="body") from err
        from starlette.concurrency import run_in_threadpool

        return await run_in_threadpool(worker.prepare, body)

    @app.post("/step")
    def step(batch: Step) -> dict:
        return worker.step(batch)

    return app
