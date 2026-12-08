"""Serve the pinned Hugging Face reference over SSE, one generate call at a time."""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from golden import MAX_NEW_TOKENS, hf_reference
from huggingface_hub import snapshot_download
from spindle_runner.config import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    load_config,
    parse_var,
)
from spindle_runner.model import load_eos_token_ids
from spindle_runner.runtime import CHECKPOINT_PATTERNS
from spindle_runner.server import APIError, parse_chat_request
from spindle_runner.streaming import ChatEvents, CompletionText, event, token_usage
from spindle_runner.tokenizer import HFTokenizer
from transformers.generation.streamers import BaseStreamer

BASELINE_PORT = 8803


def cached_checkpoint(
    model_id=DEFAULT_MODEL_ID, revision=DEFAULT_MODEL_REVISION
) -> Path:
    return Path(
        snapshot_download(
            model_id,
            revision=revision,
            allow_patterns=CHECKPOINT_PATTERNS,
            token=False,
            local_files_only=True,
        )
    )


class TokenStreamer(BaseStreamer):
    """Skip generate's initial prompt; send one frame per generated token id."""

    def __init__(
        self,
        text: CompletionText,
        eos: frozenset[int],
        max_tokens: int,
        send: Callable[[str], None],
    ) -> None:
        self.text = text
        self.eos = eos
        self.max_tokens = max_tokens
        self.send = send
        self.saw_prompt = False
        self.count = 0
        self.reason = "length"

    def put(self, value: torch.Tensor) -> None:
        if not self.saw_prompt:
            self.saw_prompt = True
            return
        token = int(value.item())
        self.count += 1
        if token in self.eos:
            self.reason = "stop"
        delta, _ = self.text.push(
            token, token in self.eos or self.count == self.max_tokens
        )
        self.send(delta)

    def end(self) -> None:
        # The EOS id or the token cap marks the terminal token in put().
        pass


def create_app(
    checkpoint: Path,
    model_id: str = DEFAULT_MODEL_ID,
    dtype: torch.dtype = torch.float32,
    device: str = "cpu",
) -> FastAPI:
    tokenizer = HFTokenizer(checkpoint)
    eos = load_eos_token_ids(checkpoint)
    model = hf_reference(checkpoint, sorted(eos), dtype, device)
    lock = asyncio.Lock()
    producers: set[asyncio.Task] = set()
    app = FastAPI(title="Spindle Hugging Face benchmark baseline")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "model": model_id}

    @app.exception_handler(APIError)
    async def api_error(_: Request, error: APIError) -> JSONResponse:
        return error.response()

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> StreamingResponse:
        req = parse_chat_request(await request.json())
        if req.model != model_id:
            raise APIError(404, "unknown model", param="model", code="model_not_found")
        if not req.stream or req.stop:
            raise APIError(
                400, "the baseline requires stream=true and no stop sequences"
            )
        prompt = tokenizer.encode_chat(req.messages)
        limit = min(req.max_tokens or MAX_NEW_TOKENS, MAX_NEW_TOKENS)
        decoder = tokenizer.incremental_decoder()
        assert decoder is not None
        loop = asyncio.get_running_loop()
        frames: asyncio.Queue[str | None] = asyncio.Queue()
        streamer = TokenStreamer(
            CompletionText(decoder, ()),
            frozenset() if req.ignore_eos else eos,
            limit,
            lambda delta: loop.call_soon_threadsafe(frames.put_nowait, delta),
        )
        writer = ChatEvents(
            f"chatcmpl-{uuid.uuid4().hex}",
            int(time.time()),
            req.model,
            req.include_usage,
        )

        @torch.inference_mode()
        def generate() -> None:
            ids = torch.tensor([prompt], device=device)
            kwargs = {"max_new_tokens": limit, "streamer": streamer}
            if req.ignore_eos:
                kwargs["min_new_tokens"] = limit
            model.generate(ids, attention_mask=torch.ones_like(ids), **kwargs)

        async def produce() -> bool:
            try:
                async with lock:
                    await asyncio.to_thread(generate)
            except Exception as err:  # noqa: BLE001 - never log prompt or completion text
                logging.getLogger(__name__).error(
                    "HF generate failed (%s)", type(err).__name__
                )
                return False
            finally:
                frames.put_nowait(None)
            return True

        producer = asyncio.create_task(produce())
        producers.add(producer)
        producer.add_done_callback(producers.discard)

        async def stream() -> AsyncIterator[bytes]:
            yield writer.chunk({"role": "assistant"})
            while (delta := await frames.get()) is not None:
                yield writer.chunk({"content": delta})
            if not await asyncio.shield(producer):
                yield event(
                    {"error": {"message": "generation failed", "type": "server_error"}}
                )
                return
            for frame in writer.finish(
                streamer.reason, token_usage(len(prompt), streamer.count)
            ):
                yield frame

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


def _parse_port(raw: str) -> int | None:
    port = int(raw)
    return port if 1 <= port <= 65535 else None


def main() -> None:
    cfg = load_config()
    port = parse_var(
        os.environ,
        "SPINDLE_HF_BASELINE_PORT",
        "integer 1–65535",
        _parse_port,
        BASELINE_PORT,
    )
    uvicorn.run(
        create_app(
            cached_checkpoint(cfg.model_id, cfg.model_revision),
            cfg.model_id,
            getattr(torch, cfg.dtype),
            cfg.device,
        ),
        host="127.0.0.1",
        port=port,
        access_log=False,
    )


if __name__ == "__main__":
    main()
