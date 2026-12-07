"""Incremental completion text and OpenAI SSE framing."""

import json
from collections.abc import Sequence

from spindle_runner.tokenizer import Utf8TokenDecoder


def first_stop(text: str, stops: Sequence[str]) -> int | None:
    return min((i for stop in stops if (i := text.find(stop)) >= 0), default=None)


class CompletionText:
    """Emit stable text while checking only new characters and a bounded stop suffix."""

    def __init__(self, decoder: Utf8TokenDecoder, stops: Sequence[str]) -> None:
        self._decoder = decoder
        self._stops = tuple(stops)
        self._pending = ""

    def push(self, token: int, terminal: bool) -> tuple[str, bool]:
        text = self._pending + self._decoder.push(token, final=terminal)
        # The previous non-streaming decoder could stop on a replacement character
        # at the end of a partial UTF-8 sequence. Check it without emitting it early.
        if self._stops:
            cut = first_stop(text + self._decoder.provisional(), self._stops)
            if cut is not None:
                return text[:cut], True
        if terminal:
            return text, False

        # Keep the longest suffix that is a proper prefix of any stop string.
        hold = 0
        for stop in self._stops:
            for size in range(min(len(stop) - 1, len(text)), hold, -1):
                if text.endswith(stop[:size]):
                    hold = size
                    break
        split = len(text) - hold
        self._pending = text[split:]
        return text[:split], False

    def should_stop(self, token: int, terminal: bool) -> bool:
        return self.push(token, terminal)[1]


def token_usage(prompt_tokens: int, completion_tokens: int) -> dict[str, int]:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def event(data: dict) -> bytes:
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode()
    return b"data: " + payload + b"\n\n"


DONE = b"data: [DONE]\n\n"


class ChatEvents:
    def __init__(self, chat_id: str, created: int, model: str, include_usage: bool) -> None:
        self._base = {
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
        }
        self._include_usage = include_usage

    def chunk(self, delta: dict[str, str], finish_reason: str | None = None) -> bytes:
        payload = {
            **self._base,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        if self._include_usage:
            payload["usage"] = None
        return event(payload)

    def finish(self, reason: str, usage: dict[str, int]) -> list[bytes]:
        final = [self.chunk({}, reason)]
        if self._include_usage:
            final.append(event({**self._base, "choices": [], "usage": usage}))
        return [*final, DONE]
