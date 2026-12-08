"""Tokenizer adapter: chat messages to prompt ids, and generated ids back to text.

The real implementation wraps the checkpoint's own tokenizer and chat template through
``transformers.AutoTokenizer``. That is the only use of transformers inside the engine;
the forward pass never touches it. The fake implementation is byte-level and needs no
downloads.
"""

from __future__ import annotations

import codecs
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol, TypedDict


class ChatMessage(TypedDict, total=False):
    role: str
    content: str
    tool_calls: list[dict[str, Any]]
    tool_call_id: str
    name: str


class Tokenizer(Protocol):
    def encode_chat(
        self, messages: Sequence[ChatMessage], tools: Sequence[dict[str, Any]] | None = None
    ) -> list[int]: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, token_ids: Sequence[int]) -> str: ...

    def incremental_decoder(self) -> Utf8TokenDecoder | None: ...

    def vocab_pieces(self) -> list[str | None]: ...


class Utf8TokenDecoder:
    """Decode the token byte stream, retaining only an incomplete UTF-8 character."""

    def __init__(self, token_bytes: Callable[[int], bytes]) -> None:
        self._token_bytes = token_bytes
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, token: int, *, final: bool = False) -> str:
        return self._utf8.decode(self._token_bytes(token), final=final)

    def provisional(self) -> str:
        """What one-shot decoding would append if the sequence ended here."""
        return self._utf8.getstate()[0].decode("utf-8", errors="replace")


def _byte_level_alphabet() -> dict[str, int]:
    # ByteLevel represents printable Latin-1 bytes directly and assigns the rest,
    # in byte order, to code points starting just above Latin-1.
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    remapped = enumerate(sorted(set(range(256)) - direct), start=256)
    return {chr(n): n for n in direct} | {chr(cp): n for cp, n in remapped}


_BYTE_LEVEL_ALPHABET = _byte_level_alphabet()


class FakeTokenizer:
    """Deterministic byte-level tokenizer: UTF-8 bytes in, bytes out.

    Chat template: each message becomes ``<role>content\\n``; then ``<assistant>`` is
    appended as the generation prompt.
    """

    def encode_chat(
        self, messages: Sequence[ChatMessage], tools: Sequence[dict[str, Any]] | None = None
    ) -> list[int]:
        prefix = f"<tools>{json.dumps(list(tools), sort_keys=True)}</tools>\n" if tools else ""
        text = (
            prefix
            + "".join(f"<{m['role']}>{m.get('content', '')}\n" for m in messages)
            + "<assistant>"
        )
        return list(text.encode("utf-8"))

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: Sequence[int]) -> str:
        return bytes(t % 256 for t in token_ids).decode("utf-8", errors="replace")

    def incremental_decoder(self) -> Utf8TokenDecoder:
        return Utf8TokenDecoder(lambda token: bytes((token % 256,)))

    def vocab_pieces(self) -> list[str | None]:
        return [chr(i) if i < 128 else None for i in range(256)]


class HFTokenizer:
    """The checkpoint's tokenizer and chat template, loaded from a local snapshot."""

    def __init__(self, checkpoint_dir: str | Path) -> None:
        from transformers import AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(str(checkpoint_dir))
        backend = getattr(self._tok, "backend_tokenizer", None)
        decoder = backend.decoder if backend is not None else None
        self._byte_level = (
            decoder is not None
            and json.loads(decoder.__getstate__())["type"] == "ByteLevel"
            and not self._tok.clean_up_tokenization_spaces
        )
        self._special_ids = (
            {tid for tid, token in backend.get_added_tokens_decoder().items() if token.special}
            if self._byte_level
            else set()
        )

    def encode_chat(
        self, messages: Sequence[ChatMessage], tools: Sequence[dict[str, Any]] | None = None
    ) -> list[int]:
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if tools:
            kwargs["tools"] = list(tools)
        text = self._tok.apply_chat_template([dict(m) for m in messages], **kwargs)
        return list(self._tok(text, add_special_tokens=False)["input_ids"])

    def encode(self, text: str) -> list[int]:
        return list(self._tok(text, add_special_tokens=False)["input_ids"])

    def decode(self, token_ids: Sequence[int]) -> str:
        return self._tok.decode(list(token_ids), skip_special_tokens=True)

    def incremental_decoder(self) -> Utf8TokenDecoder | None:
        if self._byte_level:
            return Utf8TokenDecoder(self._token_bytes)
        return None

    def vocab_pieces(self) -> list[str | None]:
        size = len(self._tok)
        pieces: list[str | None] = [None] * size
        for tid in range(size):
            if tid in self._special_ids:
                continue
            raw = self._token_bytes(tid)
            if not raw:
                continue
            try:
                pieces[tid] = raw.decode("utf-8")
            except UnicodeDecodeError:
                pass
        return pieces

    def _token_bytes(self, token_id: int) -> bytes:
        if token_id in self._special_ids:
            return b""
        token = self._tok.backend_tokenizer.id_to_token(token_id)
        if token is None:
            return b""
        try:
            return bytes(_BYTE_LEVEL_ALPHABET[c] for c in token)
        except KeyError:
            return token.encode()
