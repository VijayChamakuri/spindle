"""Attention helpers and the cache interface the model's attention layers call.

Both M1's contiguous :class:`~spindle_runner.kv_cache.KVCache` and M2's
:class:`~spindle_runner.kv_blocks.PagedBatchView` implement :class:`AttentionCache`, so the
model has one forward pass for both.
"""

from __future__ import annotations

from typing import Protocol

import torch
import torch.nn.functional as F


class AttentionCache(Protocol):
    def attend(self, layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Store the new k and v for ``layer`` and return attention output.

        Shapes: q ``(heads, T, D)``; k and v ``(kv_heads, T, D)``; output ``(heads, T, D)``.
        """
        ...

    def advance(self, n: int) -> None:
        """Called once per forward, after every layer, with the number of new tokens."""
        ...


def attend_with_past(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, past: int) -> torch.Tensor:
    """Single-sequence attention: ``q`` holds the newest positions, ``k``/``v`` every position.

    ``past`` is the number of positions before the first query. This is M1's attention,
    unchanged, used by ``KVCache`` and by the cache-free full-sequence path.
    """
    seq = q.shape[1]
    groups = q.shape[0] // k.shape[0]
    if groups > 1:
        k = k.repeat_interleave(groups, dim=0)
        v = v.repeat_interleave(groups, dim=0)

    if seq == 1:
        # A single new query attends to every cached position.
        return F.scaled_dot_product_attention(q, k, v)
    if past == 0:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    # Several new queries on top of a cached prefix: query i sees keys <= past + i.
    total = k.shape[1]
    q_pos = torch.arange(past, past + seq, device=q.device)[:, None]
    k_pos = torch.arange(total, device=q.device)[None, :]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=k_pos <= q_pos)
