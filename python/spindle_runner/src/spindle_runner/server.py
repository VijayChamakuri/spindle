"""OpenAI-style HTTP server for the Python reference engine.

Endpoints: ``POST /v1/chat/completions`` (non-streaming, greedy only), ``GET /v1/models``
and ``GET /healthz``.

Requests are submitted to the continuous-batching engine (``BatchedEngine``): its loop
thread admits them FIFO into a batch of at most ``SPINDLE_MAX_BATCH_SIZE`` and decodes the
whole batch one step at a time. Each handler awaits its own future. When more than
``SPINDLE_MAX_QUEUE`` requests are waiting, the server answers 429.

Prompt and completion text are never logged; logs carry ids, token counts and timings.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from spindle_runner import __version__
from spindle_runner.config import RunnerConfig, load_config
from spindle_runner.runtime import ServedModel, build_served_model
from spindle_runner.scheduler import QueueFullError, RequestTooLargeError
from spindle_runner.tokenizer import ChatMessage

log = logging.getLogger("spindle_runner.server")

ALLOWED_ROLES = frozenset({"system", "user", "assistant"})
MAX_STOP_SEQUENCES = 4


class APIError(Exception):
    """An error rendered in the OpenAI error shape."""

    def __init__(
        self,
        status: int,
        message: str,
        type_: str = "invalid_request_error",
        param: str | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.type = type_
        self.param = param
        self.code = code

    def response(self) -> JSONResponse:
        return JSONResponse(
            status_code=self.status,
            content={
                "error": {
                    "message": self.message,
                    "type": self.type,
                    "param": self.param,
                    "code": self.code,
                }
            },
        )


def _bad(param: str, message: str) -> APIError:
    return APIError(400, message, param=param)


@dataclass(frozen=True)
class ChatRequest:
    model: str
    messages: list[ChatMessage]
    max_tokens: int | None
    stop: list[str]


def _is_number(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def parse_chat_request(body: Any) -> ChatRequest:
    """Validate a chat completions body; raises :class:`APIError` naming the bad parameter."""
    if not isinstance(body, dict):
        raise _bad("body", "request body must be a JSON object")

    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise _bad("model", "'model' is required and must be a non-empty string")

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise _bad("messages", "'messages' is required and must be a non-empty array")
    parsed: list[ChatMessage] = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            raise _bad(f"messages[{i}]", f"messages[{i}] must be an object")
        role = m.get("role")
        if role not in ALLOWED_ROLES:
            raise _bad(
                f"messages[{i}].role",
                f"messages[{i}].role must be one of system, user, assistant",
            )
        content = m.get("content")
        if not isinstance(content, str):
            raise _bad(f"messages[{i}].content", f"messages[{i}].content must be a string")
        parsed.append({"role": role, "content": content})

    temperature = body.get("temperature")
    if temperature is not None:
        if not _is_number(temperature) or not 0 <= temperature <= 2:
            raise _bad("temperature", "'temperature' must be a number between 0 and 2")
        if temperature > 0:
            raise _bad(
                "temperature",
                "only greedy decoding is supported: 'temperature' must be 0 or omitted",
            )

    top_p = body.get("top_p")
    if top_p is not None and (not _is_number(top_p) or top_p != 1):
        raise _bad("top_p", "only greedy decoding is supported: 'top_p' must be 1 or omitted")

    n = body.get("n")
    if n is not None and (not isinstance(n, int) or isinstance(n, bool) or n != 1):
        raise _bad("n", "only one choice is supported: 'n' must be 1 or omitted")

    stream = body.get("stream")
    if stream is not None and stream is not False:
        raise _bad("stream", "streaming is not supported yet: 'stream' must be false or omitted")

    if body.get("tools"):
        raise _bad("tools", "tool calling is not supported yet: omit 'tools'")

    max_tokens: int | None = None
    for key in ("max_completion_tokens", "max_tokens"):
        value = body.get(key)
        if value is None:
            continue
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise _bad(key, f"'{key}' must be a positive integer")
        if max_tokens is None:
            max_tokens = value

    raw_stop = body.get("stop")
    stop: list[str]
    if raw_stop is None:
        stop = []
    elif isinstance(raw_stop, str):
        stop = [raw_stop]
    elif isinstance(raw_stop, list) and all(isinstance(s, str) for s in raw_stop):
        stop = list(raw_stop)
    else:
        raise _bad("stop", "'stop' must be a string or an array of strings")
    if len(stop) > MAX_STOP_SEQUENCES or any(s == "" for s in stop):
        raise _bad("stop", f"'stop' allows up to {MAX_STOP_SEQUENCES} non-empty strings")

    return ChatRequest(model=model, messages=parsed, max_tokens=max_tokens, stop=stop)


def _first_stop(text: str, stop: Sequence[str]) -> int | None:
    hits = [i for i in (text.find(s) for s in stop) if i >= 0]
    return min(hits) if hits else None


def create_app(served: ServedModel) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        served.engine.stop()

    app = FastAPI(title="spindle-runner", version=__version__, lifespan=lifespan)
    app.state.served = served
    created = int(time.time())

    @app.exception_handler(APIError)
    async def _api_error(_: Request, exc: APIError) -> JSONResponse:
        return exc.response()

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        if exc.status_code == 404:
            msg = f"no route for {request.method} {request.url.path}"
            return APIError(404, msg, type_="not_found").response()
        return APIError(exc.status_code, str(exc.detail)).response()

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__, "model": served.name}

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {"id": served.name, "object": "model", "created": created, "owned_by": "spindle"}
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except ValueError as err:
            raise _bad("body", "request body must be valid JSON") from err
        req = parse_chat_request(body)
        if req.model != served.name:
            raise APIError(
                404,
                f"the model '{req.model}' does not exist; this server serves '{served.name}'",
                param="model",
                code="model_not_found",
            )

        prompt_ids = served.tokenizer.encode_chat(req.messages)
        max_new = min(req.max_tokens or served.max_new_tokens, served.max_new_tokens)
        if len(prompt_ids) + max_new > served.max_context:
            raise _bad(
                "messages",
                f"prompt is {len(prompt_ids)} tokens; with max_tokens {max_new} it exceeds "
                f"the context length of {served.max_context}",
            )

        def should_stop(ids: Sequence[int]) -> bool:
            return _first_stop(served.tokenizer.decode(ids), req.stop) is not None

        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        started = time.perf_counter()
        try:
            future = served.engine.submit(prompt_ids, max_new, should_stop if req.stop else None)
            result = await asyncio.wrap_future(future)
        except QueueFullError as err:
            raise APIError(429, str(err), type_="rate_limit_error", code="queue_full") from err
        except RequestTooLargeError as err:
            raise _bad("max_tokens", str(err)) from err
        duration_s = time.perf_counter() - started

        text = served.tokenizer.decode(result.token_ids)
        cut = _first_stop(text, req.stop) if req.stop else None
        if cut is not None:
            text = text[:cut]

        usage = {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(result.token_ids),
            "total_tokens": len(prompt_ids) + len(result.token_ids),
        }
        log.info(
            "chat_completion id=%s prompt_tokens=%d completion_tokens=%d finish=%s "
            "duration_ms=%.1f",
            request_id,
            usage["prompt_tokens"],
            usage["completion_tokens"],
            result.finish_reason,
            duration_s * 1000,
        )
        return JSONResponse(
            {
                "id": request_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": served.name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": result.finish_reason,
                    }
                ],
                "usage": usage,
            }
        )

    return app


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def main() -> None:
    """Entry point for ``spindle-runner-serve``."""
    import sys

    import uvicorn

    configure_logging()
    try:
        cfg: RunnerConfig = load_config()
    except ValueError as err:
        print(f"spindle-runner: configuration error: {err}", file=sys.stderr)
        raise SystemExit(2) from err

    served = build_served_model(cfg)
    app = create_app(served)
    log.info(
        "spindle runner listening addr=%s port=%d providers=%s model=%s",
        cfg.bind_addr,
        cfg.port,
        cfg.providers,
        served.name,
    )
    # uvicorn handles SIGINT and SIGTERM by finishing in-flight requests, then exiting.
    uvicorn.run(app, host=cfg.bind_addr, port=cfg.port, log_config=None, access_log=False)


if __name__ == "__main__":
    main()
