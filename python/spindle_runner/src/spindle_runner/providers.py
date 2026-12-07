"""Model provider interface and its deterministic fake.

M1 reshaped the M0 interface: ``generate_greedy`` now returns a :class:`GenerationResult`
(token ids plus a finish reason) and accepts an optional ``should_stop`` callback, so the
server can end generation on a stop string without decoding past it. See ADR 0003.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

FinishReason = Literal["stop", "length"]
StopCheck = Callable[[Sequence[int]], bool]

VOCAB_SIZE = 256


@dataclass(frozen=True)
class GenerationResult:
    """Output of one greedy generation.

    ``token_ids`` are the newly generated ids. When generation ended on an end-of-sequence
    token, that token is included (as Hugging Face ``generate`` does) and ``finish_reason``
    is ``"stop"``. ``"stop"`` is also used when ``should_stop`` returned True.
    ``"length"`` means ``max_new_tokens`` was reached.
    """

    token_ids: list[int]
    finish_reason: FinishReason


class ModelProvider(Protocol):
    """Something that can greedily extend a prompt of token ids."""

    def generate_greedy(
        self,
        prompt_token_ids: list[int],
        max_new_tokens: int,
        should_stop: StopCheck | None = None,
    ) -> GenerationResult:
        """Generate at most ``max_new_tokens`` ids by argmax decoding.

        ``should_stop`` is called with all ids generated so far after each step; returning
        True ends generation with finish reason ``"stop"``.
        """
        ...


class FakeModelProvider:
    """Fully deterministic stand-in for a model.

    Each next token is ``(previous token + 1) mod 256``. An empty prompt starts the
    sequence at 0. Any id in ``eos_token_ids`` ends generation with ``"stop"`` (it is
    included in the output). No weights, no randomness, no I/O.
    """

    def __init__(self, eos_token_ids: frozenset[int] = frozenset()) -> None:
        self.eos_token_ids = eos_token_ids

    def generate_greedy(
        self,
        prompt_token_ids: list[int],
        max_new_tokens: int,
        should_stop: StopCheck | None = None,
    ) -> GenerationResult:
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
        out: list[int] = []
        current = (prompt_token_ids[-1] + 1) % VOCAB_SIZE if prompt_token_ids else 0
        for _ in range(max_new_tokens):
            out.append(current)
            if current in self.eos_token_ids:
                return GenerationResult(out, "stop")
            if should_stop is not None and should_stop(out):
                return GenerationResult(out, "stop")
            current = (current + 1) % VOCAB_SIZE
        return GenerationResult(out, "length")
