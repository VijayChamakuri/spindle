"""Qwen2-architecture decoder in plain PyTorch.

Written from the architecture description: token embedding, a stack of pre-norm decoder
blocks (RMSNorm, grouped-query attention with rotary position embeddings and q/k/v biases,
RMSNorm, SwiGLU MLP), a final RMSNorm and an output projection that can share the
embedding matrix.

Shapes are unbatched: one request, ``(seq, hidden)``. Batching arrives in M2.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from spindle_runner.kv_cache import KVCache
from spindle_runner.model.config import Qwen2Config


class RMSNorm(nn.Module):
    """Root-mean-square norm, computed in float32 and cast back to the input dtype."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x32 = x.to(torch.float32)
        mean_sq = x32.pow(2).mean(dim=-1, keepdim=True)
        normed = x32 * torch.rsqrt(mean_sq + self.eps)
        return self.weight * normed.to(in_dtype)


class RotaryEmbedding(nn.Module):
    """Rotary position embedding with the "rotate half" layout."""

    def __init__(self, head_dim: int, theta: float) -> None:
        super().__init__()
        exponents = torch.arange(0, head_dim, 2, dtype=torch.int64).to(torch.float32) / head_dim
        inv_freq = 1.0 / (theta**exponents)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def cos_sin(self, positions: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        """cos and sin tables of shape ``(seq, head_dim)`` for the given positions."""
        angles = positions.to(torch.float32)[:, None] * self.inv_freq[None, :]
        both = torch.cat((angles, angles), dim=-1)
        return both.cos().to(dtype), both.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate ``x`` of shape ``(heads, seq, head_dim)`` by position."""
    return x * cos + _rotate_half(x) * sin


class Attention(nn.Module):
    def __init__(self, cfg: Qwen2Config) -> None:
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.wq = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=True)
        self.wk = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=True)
        self.wv = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=True)
        self.wo = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        layer: int,
        cache: KVCache | None,
    ) -> torch.Tensor:
        seq = x.shape[0]
        q = self.wq(x).view(seq, self.n_heads, self.head_dim).transpose(0, 1)
        k = self.wk(x).view(seq, self.n_kv_heads, self.head_dim).transpose(0, 1)
        v = self.wv(x).view(seq, self.n_kv_heads, self.head_dim).transpose(0, 1)
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)

        past = 0
        if cache is not None:
            past = cache.length
            k, v = cache.write(layer, k, v)

        groups = self.n_heads // self.n_kv_heads
        if groups > 1:
            k = k.repeat_interleave(groups, dim=0)
            v = v.repeat_interleave(groups, dim=0)

        if seq == 1:
            # A single new query attends to every cached position.
            out = F.scaled_dot_product_attention(q, k, v)
        elif past == 0:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # Several new queries on top of a cached prefix: query i sees keys <= past + i.
            total = k.shape[1]
            q_pos = torch.arange(past, past + seq, device=x.device)[:, None]
            k_pos = torch.arange(total, device=x.device)[None, :]
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=k_pos <= q_pos)

        out = out.transpose(0, 1).reshape(seq, self.n_heads * self.head_dim)
        return self.wo(out)


class SwiGLU(nn.Module):
    def __init__(self, cfg: Qwen2Config) -> None:
        super().__init__()
        self.gate = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg: Qwen2Config) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        layer: int,
        cache: KVCache | None,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin, layer, cache)
        return x + self.mlp(self.mlp_norm(x))


class Qwen2Model(nn.Module):
    """The full decoder plus output head."""

    def __init__(self, cfg: Qwen2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.num_hidden_layers))
        self.final_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        if cfg.tie_word_embeddings:
            self.head = None
        else:
            self.head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def new_cache(self, max_seq_len: int) -> KVCache:
        p = self.embed.weight
        return KVCache(
            num_layers=self.cfg.num_hidden_layers,
            max_seq_len=max_seq_len,
            num_kv_heads=self.cfg.num_key_value_heads,
            head_dim=self.cfg.head_dim,
            dtype=p.dtype,
            device=p.device,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        cache: KVCache | None = None,
        last_only: bool = False,
    ) -> torch.Tensor:
        """Run ``input_ids`` (shape ``(seq,)``) at ``positions`` through the model.

        With a cache, keys and values are appended to it and attention covers the cached
        prefix too; the cache is advanced by ``seq`` afterwards. Without a cache, the call
        must cover the whole sequence from position 0.

        Returns logits of shape ``(seq, vocab)``, or ``(1, vocab)`` when ``last_only``.
        """
        if input_ids.dim() != 1 or positions.shape != input_ids.shape:
            raise ValueError("input_ids and positions must be 1-D tensors of the same length")
        x = self.embed(input_ids)
        cos, sin = self.rope.cos_sin(positions, x.dtype)
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, i, cache)
        if cache is not None:
            cache.advance(input_ids.shape[0])
        if last_only:
            x = x[-1:]
        x = self.final_norm(x)
        weight = self.embed.weight if self.head is None else self.head.weight
        return F.linear(x, weight)
