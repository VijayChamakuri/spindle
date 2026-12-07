"""Tokenizer adapter: chat messages to prompt ids, and generated ids back to text.

The real implementation wraps the checkpoint's own tokenizer and chat template through
``transformers.AutoTokenizer``. That is the only use of transformers inside the engine;
the forward pass never touches it. The fake implementation is byte-level and needs no
downloads.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, TypedDict


class ChatMessage(TypedDict):
    role: str
    content: str


class Tokenizer(Protocol):
    def encode_chat(self, messages: Sequence[ChatMessage]) -> list[int]:
        """Token ids for ``messages`` with the generation prompt appended."""
        ...

    def decode(self, token_ids: Sequence[int]) -> str:
        """Text for generated ids, with special tokens removed."""
        ...


class FakeTokenizer:
    """Deterministic byte-level tokenizer: UTF-8 bytes in, bytes out.

    Chat template: each message becomes ``<role>content\\n``; then ``<assistant>`` is
    appended as the generation prompt.
    """

    def encode_chat(self, messages: Sequence[ChatMessage]) -> list[int]:
        text = "".join(f"<{m['role']}>{m['content']}\n" for m in messages) + "<assistant>"
        return list(text.encode("utf-8"))

    def decode(self, token_ids: Sequence[int]) -> str:
        return bytes(t % 256 for t in token_ids).decode("utf-8", errors="replace")


class HFTokenizer:
    """The checkpoint's tokenizer and chat template, loaded from a local snapshot."""

    def __init__(self, checkpoint_dir: str | Path) -> None:
        from transformers import AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(str(checkpoint_dir))

    def encode_chat(self, messages: Sequence[ChatMessage]) -> list[int]:
        text = self._tok.apply_chat_template(
            [dict(m) for m in messages], tokenize=False, add_generation_prompt=True
        )
        # The template already contains every special token it needs.
        return list(self._tok(text, add_special_tokens=False)["input_ids"])

    def decode(self, token_ids: Sequence[int]) -> str:
        return self._tok.decode(list(token_ids), skip_special_tokens=True)
