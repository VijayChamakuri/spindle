from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock
from time import perf_counter_ns
from typing import Any

import torch
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Histogram, generate_latest
from pydantic import BaseModel, Field

from spindle_runner import __version__
from spindle_runner.batched_engine import FAKE_VOCAB, PagedModelRunner
from spindle_runner.config import (
    DRAFT_MODEL_ID_VAR,
    DRAFT_MODEL_REVISION_VAR,
    ConfigError,
    RunnerConfig,
)
from spindle_runner.constrained import ConstraintState, SchemaCache, VocabIndex
from spindle_runner.kv_blocks import PagedKVPool, Segment, blocks_needed
from spindle_runner.metrics import RunnerMetrics
from spindle_runner.model import Qwen2Model, load_model, model_weight_bytes
from spindle_runner.runtime import (
    FAKE_CONTEXT,
    FAKE_MODEL_NAME,
    download_checkpoint,
    load_local_model,
)
from spindle_runner.server import APIError, parse_chat_request, prepare_chat
from spindle_runner.speculative import Drafter, DraftModelDrafter, FakeDrafter, NgramDrafter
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
    prompt: list[int] = Field(default_factory=list)
    json_schema: dict[str, Any] | None = None


class Decode(BaseModel):
    id: int
    token: int
    position: int = Field(ge=1)
    blocks: list[int]
    max_draft: int = Field(default=0, ge=0)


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
    history: list[int] = field(default_factory=list)
    constraint: ConstraintState | None = None


def _fake_logits(preferred: int) -> torch.Tensor:
    logits = torch.arange(FAKE_VOCAB, dtype=torch.float32) * -1e-4
    logits[preferred] = 1.0
    return logits


class ModelWorker:
    def __init__(self, cfg: RunnerConfig, *, draft_model: Qwen2Model | None = None) -> None:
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
        self.weight_bytes = 0
        self._schema_cache: SchemaCache | None = None
        if cfg.providers == "fake":
            self.name = FAKE_MODEL_NAME
            self.tokenizer = FakeTokenizer()
            self.max_context = FAKE_CONTEXT
            self.eos: frozenset[int] = frozenset()
            self._device = torch.device("cpu")
        else:
            model, self.eos, self.tokenizer = load_local_model(cfg)
            self.name = cfg.model_id
            self.max_context = model.cfg.max_position_embeddings
            self.weight_bytes = model_weight_bytes(model)
            weight = model.embed.weight
            self._device = weight.device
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

        self.drafter: Drafter | None = self._build_drafter(cfg, draft_model)

    def _build_drafter(self, cfg: RunnerConfig, draft_model: Qwen2Model | None) -> Drafter | None:
        if cfg.speculative == "off":
            return None
        if cfg.speculative == "ngram":
            return NgramDrafter()
        if draft_model is not None:
            return DraftModelDrafter(draft_model, cfg.kv_block_size, cfg.kv_num_blocks)
        if cfg.providers == "fake":
            return FakeDrafter()
        if cfg.draft_model_id is None:
            raise ConfigError(
                DRAFT_MODEL_ID_VAR, "a draft model id when SPINDLE_SPECULATIVE=draft", ""
            )
        if cfg.draft_model_revision is None:
            raise ConfigError(
                DRAFT_MODEL_REVISION_VAR,
                "a 40-character draft model revision when SPINDLE_SPECULATIVE=draft",
                "",
            )
        dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[
            cfg.dtype
        ]
        path = download_checkpoint(cfg.draft_model_id, cfg.draft_model_revision)
        loaded = load_model(path, dtype=dtype, device=cfg.device)
        return DraftModelDrafter(loaded, cfg.kv_block_size, cfg.kv_num_blocks)

    def _get_schema_cache(self) -> SchemaCache:
        if self._schema_cache is None:
            vocab = VocabIndex(self.tokenizer.vocab_pieces(), self.eos)
            self._schema_cache = SchemaCache(vocab, self._device)
        return self._schema_cache

    def prepare(self, body: Any) -> dict:
        req = parse_chat_request(body)
        prompt, max_tokens = prepare_chat(
            req, self.name, self.tokenizer, self.cfg.max_new_tokens, self.max_context
        )
        if req.stream and self.tokenizer.incremental_decoder() is None:
            raise APIError(400, "streaming requires a byte-level tokenizer", param="stream")
        return {
            "prompt": prompt,
            "max_new_tokens": max_tokens,
            "stop": req.stop,
            "json_schema": req.json_schema,
        }

    def step(self, batch: Step) -> dict:
        with self.lock:
            if self.session != batch.session:
                self.completions.clear()
                if self.drafter is not None:
                    self.drafter.reset()
                self.session = batch.session
            for rid in batch.drop:
                self.completions.pop(rid, None)
                if self.drafter is not None:
                    self.drafter.drop(rid)

            start = perf_counter_ns()
            tokens: list[dict] = []
            spec_drafted = 0
            spec_accepted = 0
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

                drafts = [
                    self.drafter.propose(
                        entry.id, self.completions[entry.id].history, entry.max_draft
                    )
                    if self.drafter is not None and entry.max_draft > 0
                    else []
                    for entry in batch.decode
                ]
                spec_drafted = sum(len(d) for d in drafts)
                need_verify = spec_drafted > 0 or any(
                    self.completions[e.id].constraint is not None for e in batch.decode
                )
                if not need_verify:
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
                else:
                    seqs = [
                        [entry.token, *draft]
                        for entry, draft in zip(batch.decode, drafts, strict=True)
                    ]
                    if self.model_runner is not None:
                        segments = [
                            Segment(e.id, e.position, len(seq), e.blocks)
                            for e, seq in zip(batch.decode, seqs, strict=True)
                        ]
                        all_logits = self.model_runner.extend_logits_batch(seqs, segments)
                    else:
                        all_logits = None
                    offset = 0
                    for entry, draft, seq in zip(batch.decode, drafts, seqs, strict=True):
                        state = self.completions[entry.id]
                        seq_logits = (
                            all_logits[offset : offset + len(seq)]
                            if all_logits is not None
                            else None
                        )
                        offset += len(seq)
                        accepted_ids: list[int] = []
                        for j in range(len(seq)):
                            if seq_logits is not None:
                                row_logits = seq_logits[j]
                            else:
                                row_logits = _fake_logits((seq[j] + 1) % FAKE_VOCAB)
                            if state.constraint is not None:
                                target_tok = state.constraint.pick_token(
                                    row_logits, state.max_tokens - state.generated
                                )
                            elif seq_logits is not None:
                                target_tok = int(row_logits.argmax().item())
                            else:
                                target_tok = (seq[j] + 1) % FAKE_VOCAB
                            tokens.append(self.accept(entry.id, target_tok))
                            accepted_ids.append(target_tok)
                            if state.finished or j >= len(draft) or target_tok != draft[j]:
                                break
                        spec_accepted += sum(
                            1 for a, d in zip(accepted_ids, draft, strict=False) if a == d
                        )
                        state.position += len(accepted_ids)
                        rejected = len(seq) - len(accepted_ids)
                        if self.model_runner is not None and rejected > 0:
                            self.model_runner.pool.rollback(entry.blocks, state.position, rejected)
                        if self.drafter is not None:
                            self.drafter.on_accept(entry.id, accepted_ids, state.history)

            for entry in batch.extend:
                end = entry.position + len(entry.tokens)
                if entry.sample:
                    if entry.id in self.completions:
                        raise APIError(400, "duplicate prefill", param="extend")
                    constraint = (
                        self._get_schema_cache().state_for(entry.json_schema)
                        if entry.json_schema is not None
                        else None
                    )
                    if self.model_runner is None:
                        preferred = (entry.tokens[-1] + 1) % FAKE_VOCAB
                        token = (
                            constraint.pick_token(_fake_logits(preferred), entry.max_new_tokens)
                            if constraint is not None
                            else preferred
                        )
                    else:
                        segment = Segment(entry.id, entry.position, len(entry.tokens), entry.blocks)
                        if constraint is not None:
                            logits = self.model_runner.extend_logits(
                                entry.tokens, segment, last_only=True
                            )[-1]
                            token = constraint.pick_token(logits, entry.max_new_tokens)
                        else:
                            token = self.model_runner.prefill_tokens(entry.tokens, segment)
                    decoder = self.tokenizer.incremental_decoder()
                    codec = CompletionText(decoder, entry.stop) if decoder is not None else None
                    history = list(entry.prompt) if entry.prompt else list(entry.tokens)
                    self.completions[entry.id] = Completion(
                        codec,
                        entry.stop,
                        entry.max_new_tokens,
                        end,
                        history=history,
                        constraint=constraint,
                    )
                    tokens.append(self.accept(entry.id, token))
                elif self.model_runner is not None:
                    segment = Segment(entry.id, entry.position, len(entry.tokens), entry.blocks)
                    self.model_runner.prefill_tokens(entry.tokens, segment)

            compute_ns = perf_counter_ns() - start
            self.compute.observe(compute_ns / 1e9)
            self.metrics.tokens.inc(len(tokens))
            self.metrics.batch_size.observe(len(batch.decode) + len(batch.extend))
            return {
                "tokens": tokens,
                "compute_ns": compute_ns,
                "spec_drafted": spec_drafted,
                "spec_accepted": spec_accepted,
            }

    def validate_blocks(self, batch: Step) -> None:
        entries = [(e.id, e.position, 1 + e.max_draft, e.blocks) for e in batch.decode]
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
        state.history.append(token)
        constraint_done = state.constraint.advance(token) if state.constraint is not None else False
        eos = token in self.eos
        terminal = eos or constraint_done or state.generated == state.max_tokens
        if state.codec is not None:
            delta, stop = state.codec.push(token, terminal)
        else:
            state.ids.append(token)
            text = self.tokenizer.decode(state.ids) if terminal or state.stops else ""
            cut = first_stop(text, state.stops)
            stop = cut is not None
            delta = text[:cut] if stop or terminal else ""
        stop = stop or constraint_done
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
            "weights": worker.cfg.weights,
            "weight_bytes": worker.weight_bytes,
            "speculative": worker.cfg.speculative,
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
