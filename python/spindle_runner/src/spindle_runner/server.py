"""OpenAI-style HTTP server for the Python reference engine.

Endpoints: ``POST /v1/chat/completions`` (streaming or JSON, greedy only), ``GET /v1/models``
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
from collections.abc import AsyncIterator, Callable, Sequence
from concurrent.futures import Future
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import anyio
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.background import BackgroundTask
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import Receive, Scope, Send

from spindle_runner import __version__
from spindle_runner.config import RunnerConfig, load_config
from spindle_runner.constrained import SchemaError, parse_response_format, validate_schema
from spindle_runner.metrics import Delivery, RunnerMetrics
from spindle_runner.providers import GenerationResult
from spindle_runner.runtime import ServedModel, build_served_model
from spindle_runner.scheduler import QueueFullError, RequestTooLargeError
from spindle_runner.streaming import ChatEvents, CompletionText, event, first_stop, token_usage
from spindle_runner.tokenizer import ChatMessage, Tokenizer

log = logging.getLogger("spindle_runner.server")

ALLOWED_ROLES = frozenset({"system", "user", "assistant", "tool"})
MAX_STOP_SEQUENCES = 4
MAX_EMBEDDING_INPUTS = 64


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
    stream: bool
    include_usage: bool
    json_schema: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] = "none"
    tool_schemas: list[dict[str, Any]] | None = None
    ignore_eos: bool = False
    sampling: dict[str, Any] | None = None


def _is_number(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _parse_tools(
    raw_tools: Any, raw_choice: Any
) -> tuple[list[dict[str, Any]] | None, str, list[dict[str, Any]] | None]:
    tools: list[dict[str, Any]] = []
    seen: set[str] = set()
    if raw_tools is not None:
        if not isinstance(raw_tools, list):
            raise _bad("tools", "'tools' must be an array")
        for i, item in enumerate(raw_tools):
            if not isinstance(item, dict) or item.get("type") != "function":
                raise _bad(f"tools[{i}]", f"tools[{i}].type must be 'function'")
            fn = item.get("function")
            if not isinstance(fn, dict):
                raise _bad(f"tools[{i}].function", "tool 'function' must be an object")
            name = fn.get("name")
            if not isinstance(name, str) or not name:
                raise _bad(
                    f"tools[{i}].function.name", "tool function 'name' must be a non-empty string"
                )
            if name in seen:
                raise _bad(f"tools[{i}].function.name", f"duplicate tool name '{name}'")
            seen.add(name)
            desc = fn.get("description")
            if desc is not None and not isinstance(desc, str):
                raise _bad(
                    f"tools[{i}].function.description", "tool 'description' must be a string"
                )
            params = fn.get("parameters")
            if params is None:
                params = {"type": "object", "properties": {}, "required": []}
            elif not isinstance(params, dict):
                raise _bad(f"tools[{i}].function.parameters", "tool 'parameters' must be an object")
            tool_obj: dict[str, Any] = {"name": name, "parameters": params}
            if desc is not None:
                tool_obj["description"] = desc
            tools.append({"type": "function", "function": tool_obj})

    if raw_choice is None:
        choice_mode = "auto" if tools else "none"
        chosen: list[dict[str, Any]] = []
    elif isinstance(raw_choice, str):
        if raw_choice not in ("auto", "none", "required"):
            raise _bad(
                "tool_choice",
                "'tool_choice' must be 'auto', 'none', 'required', or a function selector",
            )
        if raw_choice == "required" and not tools:
            raise _bad("tool_choice", "'tool_choice' cannot be 'required' without 'tools'")
        choice_mode = "forced" if raw_choice == "required" else raw_choice
        chosen = tools if raw_choice == "required" else []
    elif isinstance(raw_choice, dict):
        fn = raw_choice.get("function")
        if (
            raw_choice.get("type") != "function"
            or not isinstance(fn, dict)
            or not isinstance(fn.get("name"), str)
            or not fn["name"]
        ):
            raise _bad(
                "tool_choice", "'tool_choice' object must have type 'function' and function.name"
            )
        target = next((t for t in tools if t["function"]["name"] == fn["name"]), None)
        if target is None:
            raise _bad("tool_choice", f"tool '{fn['name']}' is not in 'tools'")
        choice_mode = "forced"
        chosen = [target]
    else:
        raise _bad("tool_choice", "'tool_choice' must be a string or an object")

    if not tools or choice_mode == "none":
        return None, "none", None

    if choice_mode == "auto":
        return tools, "auto", None

    schemas: list[dict[str, Any]] = []
    for t in chosen:
        params = t["function"]["parameters"]
        try:
            validate_schema(params)
        except SchemaError as err:
            raise _bad("tools", f"tool '{t['function']['name']}': {err}") from err
        schemas.append(
            {
                "type": "object",
                "properties": {
                    "name": {"enum": [t["function"]["name"]]},
                    "arguments": params,
                },
                "required": ["name", "arguments"],
                "additionalProperties": False,
            }
        )
    return tools, "forced", schemas


def parse_embeddings_request(body: Any) -> tuple[str, list[str]]:
    if not isinstance(body, dict):
        raise _bad("body", "request body must be a JSON object")
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise _bad("model", "'model' is required and must be a non-empty string")
    encoding = body.get("encoding_format")
    if encoding is not None and encoding != "float":
        raise _bad("encoding_format", "only 'float' encoding_format is supported")
    raw = body.get("input")
    if isinstance(raw, str):
        if not raw:
            raise _bad("input", "'input' must be a non-empty string or array of non-empty strings")
        return model, [raw]
    if (
        isinstance(raw, list)
        and 0 < len(raw) <= MAX_EMBEDDING_INPUTS
        and all(isinstance(x, str) and x for x in raw)
    ):
        return model, list(raw)
    raise _bad(
        "input",
        f"'input' must be a non-empty string or 1..{MAX_EMBEDDING_INPUTS} non-empty strings",
    )


def parse_chat_request(body: Any) -> ChatRequest:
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
        if not isinstance(role, str) or role not in ALLOWED_ROLES:
            raise _bad(
                f"messages[{i}].role",
                f"messages[{i}].role must be one of system, user, assistant, tool",
            )
        content = m.get("content")
        raw_tc = m.get("tool_calls")
        if role == "assistant" and raw_tc is not None:
            if not isinstance(raw_tc, list) or not raw_tc:
                raise _bad(
                    f"messages[{i}].tool_calls", "assistant tool_calls must be a non-empty array"
                )
            if content is not None and not isinstance(content, str):
                raise _bad(
                    f"messages[{i}].content", f"messages[{i}].content must be a string or null"
                )
            norm_tc: list[dict[str, Any]] = []
            for j, tc in enumerate(raw_tc):
                if not isinstance(tc, dict) or not isinstance(tc.get("function"), dict):
                    raise _bad(
                        f"messages[{i}].tool_calls[{j}]", "tool call must have a function object"
                    )
                fn = tc["function"]
                if not isinstance(fn.get("name"), str) or not fn["name"]:
                    raise _bad(
                        f"messages[{i}].tool_calls[{j}].function.name",
                        "function.name must be a non-empty string",
                    )
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        import json as _json

                        args = _json.loads(args)
                    except ValueError:
                        pass
                elif not isinstance(args, dict):
                    raise _bad(
                        f"messages[{i}].tool_calls[{j}].function.arguments",
                        "function.arguments must be a string or object",
                    )
                norm_tc.append(
                    {"type": "function", "function": {"name": fn["name"], "arguments": args}}
                )
            parsed.append({"role": role, "content": content or "", "tool_calls": norm_tc})
        else:
            if not isinstance(content, str):
                raise _bad(f"messages[{i}].content", f"messages[{i}].content must be a string")
            parsed.append({"role": role, "content": content})

    temperature = body.get("temperature")
    if temperature is not None and (not _is_number(temperature) or not 0 <= temperature <= 2):
        raise _bad("temperature", "'temperature' must be a number between 0 and 2")
    top_p = body.get("top_p")
    if top_p is not None and (not _is_number(top_p) or not 0 < top_p <= 1):
        raise _bad("top_p", "'top_p' must be a number greater than 0 and at most 1")
    seed = body.get("seed")
    if seed is not None and (type(seed) is not int or not -(2**63) <= seed < 2**64):
        raise _bad("seed", "'seed' must be a 64-bit integer")
    sampling = (
        {"temperature": temperature, "top_p": top_p or 1, "seed": seed} if temperature else None
    )

    n = body.get("n")
    if n is not None and (not isinstance(n, int) or isinstance(n, bool) or n != 1):
        raise _bad("n", "only one choice is supported: 'n' must be 1 or omitted")

    stream = body.get("stream")
    if stream is not None and not isinstance(stream, bool):
        raise _bad("stream", "'stream' must be a boolean")
    stream_options = body.get("stream_options")
    include_usage = False
    if stream and stream_options is not None:
        if not isinstance(stream_options, dict):
            raise _bad("stream_options", "'stream_options' must be an object")
        include_usage = stream_options.get("include_usage", False)
        if not isinstance(include_usage, bool):
            name = "stream_options.include_usage"
            raise _bad(name, f"'{name}' must be a boolean")

    tools, tool_mode, tool_schemas = _parse_tools(body.get("tools"), body.get("tool_choice"))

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

    try:
        json_schema = parse_response_format(body.get("response_format"))
    except SchemaError as err:
        raise _bad("response_format", str(err)) from err
    if json_schema is not None and tool_schemas is not None:
        raise _bad(
            "response_format", "cannot combine json_schema response_format with forced tool_choice"
        )

    ignore_eos = body.get("ignore_eos")
    if ignore_eos is not None and not isinstance(ignore_eos, bool):
        raise _bad("ignore_eos", "'ignore_eos' must be a boolean")

    return ChatRequest(
        model,
        parsed,
        max_tokens,
        stop,
        stream is True,
        include_usage,
        json_schema,
        tools,
        tool_mode,
        tool_schemas,
        ignore_eos is True,
        sampling,
    )


def prepare_chat(
    req: ChatRequest,
    name: str,
    tokenizer: Tokenizer,
    max_new_tokens: int,
    max_context: int,
    *,
    adapters: frozenset[str] = frozenset(),
) -> tuple[list[int], int]:
    if req.model != name and req.model not in adapters:
        raise APIError(
            404,
            f"the model '{req.model}' does not exist; this server serves '{name}'",
            param="model",
            code="model_not_found",
        )
    prompt_ids = tokenizer.encode_chat(req.messages, tools=req.tools)
    if req.tool_choice == "forced":
        # Prime Qwen2.5 tool-call tag so the JSON-schema mask constrains the call object directly.
        prompt_ids = prompt_ids + tokenizer.encode("<tool_call>\n")
    max_new = min(req.max_tokens or max_new_tokens, max_new_tokens)
    if len(prompt_ids) + max_new > max_context:
        raise _bad(
            "messages",
            f"prompt is {len(prompt_ids)} tokens; with max_tokens {max_new} it exceeds "
            f"the context length of {max_context}",
        )
    return prompt_ids, max_new


class DisconnectStreamingResponse(StreamingResponse):
    """Cancel the producer on disconnect, even when the next chunk is still pending."""

    def __init__(self, chunks: AsyncIterator[bytes], on_close: Callable[[], None]) -> None:
        super().__init__(
            chunks, media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )
        self._on_close = on_close

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            async with anyio.create_task_group() as group:

                async def write() -> None:
                    try:
                        await self.stream_response(send)
                    except OSError:
                        pass
                    finally:
                        group.cancel_scope.cancel()

                group.start_soon(write)
                await self.listen_for_disconnect(receive)
                group.cancel_scope.cancel()
        finally:
            self._on_close()


def _stream(
    served: ServedModel,
    req: ChatRequest,
    text: CompletionText,
    prompt_ids: list[int],
    max_new: int,
    request_id: str,
    delivery: Delivery,
) -> tuple[Future[None], Future[GenerationResult], StreamingResponse]:
    loop = asyncio.get_running_loop()
    frames: asyncio.Queue[str | None] = asyncio.Queue()
    accepted: Future[None] = Future()

    def notify(frame: str | None) -> None:
        try:
            loop.call_soon_threadsafe(frames.put_nowait, frame)
        except RuntimeError:
            # The consumer's event loop already closed.
            pass

    def on_token(token: int, terminal: bool) -> bool:
        delta, stop = text.push(token, terminal)
        notify(delta)
        return stop

    _, result = served.engine.submit_with_id(
        prompt_ids, max_new, on_token=on_token, accepted=accepted
    )
    result.add_done_callback(lambda _: notify(None))
    writer = ChatEvents(request_id, int(time.time()), served.name, req.include_usage)

    async def frames_for_client() -> AsyncIterator[bytes]:
        yield writer.chunk({"role": "assistant"})
        while (delta := await frames.get()) is not None:
            yield writer.chunk({"content": delta})
            delivery.token_sent(delta)
        try:
            generation = result.result()
        except Exception:  # noqa: BLE001 - stream headers have already been sent
            yield event({"error": {"message": "generation failed", "type": "server_error"}})
            delivery.finish(500, "error")
            return
        usage = token_usage(len(prompt_ids), len(generation.token_ids))
        for frame in writer.finish(generation.finish_reason, usage):
            yield frame

        delivery.finish(200, generation.finish_reason)

    def close() -> None:
        result.cancel()
        delivery.finish(499, "cancelled")

    return accepted, result, DisconnectStreamingResponse(frames_for_client(), close)


def create_app(served: ServedModel) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await asyncio.to_thread(served.engine.stop)

    app = FastAPI(title="spindle-runner", version=__version__, lifespan=lifespan)
    app.state.served = served
    scheduler = served.engine.scheduler
    metrics = RunnerMetrics(scheduler.allocator.num_blocks)
    scheduler.metrics = metrics
    created = int(time.time())

    @app.exception_handler(APIError)
    async def _api_error(request: Request, exc: APIError) -> JSONResponse:
        response = exc.response()
        if delivery := getattr(request.state, "delivery", None):
            response.background = BackgroundTask(delivery.finish, exc.status)
        return response

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        if exc.status_code == 404:
            msg = f"no route for {request.method} {request.url.path}"
            return APIError(404, msg, type_="not_found").response()
        return APIError(exc.status_code, str(exc.detail)).response()

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__, "model": served.name}

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        return Response(
            generate_latest(metrics.registry), headers={"Content-Type": CONTENT_TYPE_LATEST}
        )

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {"id": served.name, "object": "model", "created": created, "owned_by": "spindle"}
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        delivery = request.state.delivery = Delivery(metrics)
        try:
            body = await request.json()
        except ValueError as err:
            raise _bad("body", "request body must be valid JSON") from err
        req = parse_chat_request(body)
        if req.sampling is not None:
            raise _bad("temperature", "'temperature' above 0 requires SPINDLE_RUNNER_MODE=worker")
        prompt_ids, max_new = prepare_chat(
            req, served.name, served.tokenizer, served.max_new_tokens, served.max_context
        )

        decoder = served.tokenizer.incremental_decoder() if req.stream or req.stop else None

        def should_stop(ids: Sequence[int]) -> bool:
            return first_stop(served.tokenizer.decode(ids), req.stop) is not None

        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        started = time.perf_counter()
        try:
            if req.stream:
                if decoder is None:
                    raise _bad("stream", "streaming requires a byte-level tokenizer")
                accepted, future, response = _stream(
                    served,
                    req,
                    CompletionText(decoder, req.stop),
                    prompt_ids,
                    max_new,
                    request_id,
                    delivery,
                )
                try:
                    await asyncio.wrap_future(accepted)
                except asyncio.CancelledError:
                    future.cancel()
                    raise
                return response

            completion = CompletionText(decoder, req.stop) if decoder is not None else None
            fallback_stop = should_stop if req.stop and decoder is None else None
            _, future = served.engine.submit_with_id(
                prompt_ids,
                max_new,
                fallback_stop,
                on_token=completion.should_stop if completion is not None else None,
            )
            result = await asyncio.wrap_future(future)
        except QueueFullError as err:
            raise APIError(429, str(err), type_="rate_limit_error", code="queue_full") from err
        except RequestTooLargeError as err:
            raise _bad("max_tokens", str(err)) from err
        except asyncio.CancelledError:
            delivery.finish(499, "cancelled")
            raise
        except APIError:
            raise
        except Exception as err:  # noqa: BLE001 - do not expose engine errors to clients
            log.error("chat generation failed (%s)", type(err).__name__)
            raise APIError(500, "generation failed", type_="server_error") from None
        duration_s = time.perf_counter() - started

        text = served.tokenizer.decode(result.token_ids)
        cut = first_stop(text, req.stop)
        if cut is not None:
            text = text[:cut]

        usage = token_usage(len(prompt_ids), len(result.token_ids))
        log.info(
            "chat_completion id=%s prompt_tokens=%d completion_tokens=%d finish=%s "
            "duration_ms=%.1f",
            request_id,
            usage["prompt_tokens"],
            usage["completion_tokens"],
            result.finish_reason,
            duration_s * 1000,
        )

        async def sent() -> None:
            delivery.token_sent(text)
            delivery.finish(200, result.finish_reason)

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
            },
            background=BackgroundTask(sent),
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

    if cfg.mode == "worker":
        from spindle_runner.worker import ModelWorker, create_worker_app

        worker = ModelWorker(cfg)
        app = create_worker_app(worker)
        name = worker.name
    else:
        served = build_served_model(cfg)
        app = create_app(served)
        name = served.name
    log.info(
        "spindle runner listening addr=%s port=%d providers=%s model=%s mode=%s",
        cfg.bind_addr,
        cfg.port,
        cfg.providers,
        name,
        cfg.mode,
    )
    # uvicorn handles SIGINT and SIGTERM by finishing in-flight requests, then exiting.
    uvicorn.run(app, host=cfg.bind_addr, port=cfg.port, log_config=None, access_log=False)


if __name__ == "__main__":
    main()
