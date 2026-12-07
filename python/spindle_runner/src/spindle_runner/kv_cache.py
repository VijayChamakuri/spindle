"""Hand-written contiguous KV cache for a single request.

Each layer gets two tensors preallocated for the request's maximum sequence length,
shaped ``(num_kv_heads, max_seq_len, head_dim)``. ``length`` counts the positions already
holding keys and values. A forward step writes its new keys and values for every layer
with :meth:`KVCache.write` and then calls :meth:`KVCache.advance` once.

There is no paging here: M2 replaces this with block-based allocation.
"""

from __future__ import annotations

import torch

from spindle_runner.attention import attend_with_past


class KVCacheOverflowError(RuntimeError):
    """A write would go past the cache's preallocated capacity."""


class KVCache:
    def __init__(
        self,
        num_layers: int,
        max_seq_len: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
        shape = (num_kv_heads, max_seq_len, head_dim)
        self.max_seq_len = max_seq_len
        self.num_layers = num_layers
        self.keys = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)]
        self.values = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)]
        self.length = 0

    def write(
        self, layer: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append ``k`` and ``v`` (shape ``(kv_heads, n, head_dim)``) for ``layer``.

        The positions written are ``[length, length + n)``; ``length`` itself only moves on
        :meth:`advance`, so every layer in one forward step writes the same positions.
        Returns views of the filled keys and values including the new ones.
        """
        n = k.shape[1]
        end = self.length + n
        if end > self.max_seq_len:
            raise KVCacheOverflowError(
                f"KV cache overflow: {end} positions needed, capacity {self.max_seq_len}"
            )
        self.keys[layer][:, self.length : end] = k
        self.values[layer][:, self.length : end] = v
        return self.keys[layer][:, :end], self.values[layer][:, :end]

    def attend(self, layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Append the new k and v for ``layer`` and attend over every cached position."""
        past = self.length
        keys, values = self.write(layer, k, v)
        return attend_with_past(q, keys, values, past)

    def advance(self, n: int) -> None:
        """Mark ``n`` more positions as filled, after all layers have written them."""
        if self.length + n > self.max_seq_len:
            raise KVCacheOverflowError(
                f"KV cache overflow: advancing to {self.length + n}, capacity {self.max_seq_len}"
            )
        self.length += n

    def filled(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Views of the keys and values currently held for ``layer``."""
        return self.keys[layer][:, : self.length], self.values[layer][:, : self.length]
