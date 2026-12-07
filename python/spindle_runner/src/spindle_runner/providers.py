"""Model provider interface and its deterministic fake.

M1 may reshape this interface when the real model runner lands.
"""

from __future__ import annotations

from typing import Protocol

VOCAB_SIZE = 256


class ModelProvider(Protocol):
    """Something that can greedily extend a prompt of token ids.

    M1 may reshape this interface when the real model runner lands.
    """

    def generate_greedy(self, prompt_token_ids: list[int], max_new_tokens: int) -> list[int]:
        """Return exactly ``max_new_tokens`` newly generated token ids."""
        ...


class FakeModelProvider:
    """Fully deterministic stand-in for a model.

    Each next token is ``(previous token + 1) mod 256``. An empty prompt starts
    the sequence at 0. No weights, no randomness, no I/O.

    M1 may reshape this interface when the real model runner lands.
    """

    def generate_greedy(self, prompt_token_ids: list[int], max_new_tokens: int) -> list[int]:
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
        out: list[int] = []
        if max_new_tokens == 0:
            return out
        if prompt_token_ids:
            current = (prompt_token_ids[-1] + 1) % VOCAB_SIZE
        else:
            current = 0
        for _ in range(max_new_tokens):
            out.append(current)
            current = (current + 1) % VOCAB_SIZE
        return out
