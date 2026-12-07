"""Greedy decoding engine over Spindle's own Qwen2 forward pass.

One request at a time: prefill the whole prompt in one forward call, then decode one
token per step from a per-request contiguous KV cache, picking the argmax each step.
"""

from __future__ import annotations

import torch

from spindle_runner.model.qwen2 import Qwen2Model
from spindle_runner.providers import GenerationResult, StopCheck


class PromptTooLongError(ValueError):
    """Prompt plus requested tokens exceed the model's maximum context."""


class GreedyEngine:
    """Implements :class:`spindle_runner.providers.ModelProvider` for a loaded model."""

    def __init__(self, model: Qwen2Model, eos_token_ids: frozenset[int]) -> None:
        self.model = model
        self.eos_token_ids = eos_token_ids
        self.device = model.embed.weight.device

    @property
    def max_context(self) -> int:
        return self.model.cfg.max_position_embeddings

    @torch.inference_mode()
    def generate_greedy(
        self,
        prompt_token_ids: list[int],
        max_new_tokens: int,
        should_stop: StopCheck | None = None,
    ) -> GenerationResult:
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
        if not prompt_token_ids:
            raise ValueError("prompt_token_ids must not be empty")
        if max_new_tokens == 0:
            return GenerationResult([], "length")
        prompt_len = len(prompt_token_ids)
        if prompt_len + max_new_tokens > self.max_context:
            raise PromptTooLongError(
                f"prompt ({prompt_len} tokens) plus max_new_tokens ({max_new_tokens}) "
                f"exceeds the model context of {self.max_context}"
            )

        # The last generated token never needs its KV written, hence the -1.
        cache = self.model.new_cache(prompt_len + max_new_tokens - 1)
        ids = torch.tensor(prompt_token_ids, dtype=torch.long, device=self.device)
        positions = torch.arange(prompt_len, device=self.device)
        logits = self.model(ids, positions, cache=cache, last_only=True)

        out: list[int] = []
        while True:
            next_id = int(torch.argmax(logits[-1]).item())
            out.append(next_id)
            if next_id in self.eos_token_ids:
                return GenerationResult(out, "stop")
            if should_stop is not None and should_stop(out):
                return GenerationResult(out, "stop")
            if len(out) >= max_new_tokens:
                return GenerationResult(out, "length")
            pos = cache.length
            logits = self.model(
                torch.tensor([next_id], dtype=torch.long, device=self.device),
                torch.tensor([pos], device=self.device),
                cache=cache,
            )
