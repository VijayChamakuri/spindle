"""Block-based KV cache: an allocator over a fixed pool of fixed-size blocks.

The pool holds ``num_blocks`` blocks of ``block_size`` token slots each. Every request gets
a block table (the ids of its blocks, in position order) and a token count. Position ``p``
of a request lives in block ``table[p // block_size]`` at offset ``p % block_size``. A new
block is taken only when the request's last block is full, so at most ``block_size - 1``
slots per request are ever allocated but empty.

:class:`BlockAllocator` is pure bookkeeping (no tensors) so its invariants can be tested
quickly. :class:`PagedKVPool` adds the per-layer K and V tensors, and
:class:`PagedBatchView` is the per-step view the model's attention reads and writes
through.

Prototype in Python for M2; M4 ports the allocator to Rust.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

RequestId = Hashable


class BlockAllocatorError(RuntimeError):
    """Base class for allocator errors."""


class OutOfBlocksError(BlockAllocatorError):
    """The free list is empty and a request needs another block."""


class UnknownRequestError(BlockAllocatorError):
    """The request id was never allocated."""


class DoubleFreeError(BlockAllocatorError):
    """The request's blocks were already returned to the pool."""


class DuplicateRequestError(BlockAllocatorError):
    """The request id already holds blocks."""


@dataclass(frozen=True)
class BlockStats:
    """A snapshot of pool usage.

    ``kv_waste`` follows ADR 0002: (allocated block bytes minus bytes holding live tokens)
    divided by allocated bytes. Every slot has the same size, so it equals the fraction of
    allocated slots that hold no token. It is 0 when nothing is allocated.
    """

    blocks_total: int
    blocks_in_use: int
    blocks_free: int
    live_tokens: int
    allocated_slots: int
    bytes_per_slot: int

    @property
    def allocated_bytes(self) -> int:
        return self.allocated_slots * self.bytes_per_slot

    @property
    def live_bytes(self) -> int:
        return self.live_tokens * self.bytes_per_slot

    @property
    def kv_waste(self) -> float:
        if self.allocated_slots == 0:
            return 0.0
        return (self.allocated_slots - self.live_tokens) / self.allocated_slots


def blocks_needed(num_tokens: int, block_size: int) -> int:
    """Blocks required to hold ``num_tokens`` tokens."""
    return -(-num_tokens // block_size)


def contiguous_reserved_tokens(prompt_len: int, max_new_tokens: int) -> int:
    """Slots M1's contiguous ``KVCache`` reserves for one request.

    The last generated token's KV is never written, hence the -1 (see ``engine.py``).
    """
    return prompt_len + max_new_tokens - 1


def contiguous_waste(reserved: Iterable[int], live: Iterable[int]) -> float:
    """ADR 0002 waste for contiguous per-request reservations: (reserved - live) / reserved."""
    total_reserved = sum(reserved)
    if total_reserved == 0:
        return 0.0
    return (total_reserved - sum(live)) / total_reserved


class BlockAllocator:
    """Free list plus per-request block tables over ``num_blocks`` blocks."""

    RECENT_FREES = 1024

    def __init__(self, num_blocks: int, block_size: int, bytes_per_slot: int = 1) -> None:
        if num_blocks < 1 or block_size < 1:
            raise ValueError("num_blocks and block_size must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.bytes_per_slot = bytes_per_slot
        self._free: deque[int] = deque(range(num_blocks))
        self._owner: list[RequestId | None] = [None] * num_blocks
        self._tables: dict[RequestId, list[int]] = {}
        self._tokens: dict[RequestId, int] = {}
        self._freed: dict[RequestId, None] = {}

    # -- request lifecycle -------------------------------------------------------------

    def allocate(self, request_id: RequestId, num_tokens: int = 0) -> list[int]:
        """Register ``request_id`` and make room for ``num_tokens`` tokens."""
        if request_id in self._tables:
            raise DuplicateRequestError(f"request {request_id!r} already holds blocks")
        if num_tokens < 0:
            raise ValueError(f"cannot allocate a negative number of tokens ({num_tokens})")
        needed = blocks_needed(num_tokens, self.block_size)
        if needed > len(self._free):
            raise OutOfBlocksError(
                f"request {request_id!r} needs {needed} blocks, {len(self._free)} free"
            )
        self._freed.pop(request_id, None)
        blocks = [self._take(request_id) for _ in range(needed)]
        self._tables[request_id] = blocks
        self._tokens[request_id] = num_tokens
        return list(blocks)

    def append_tokens(self, request_id: RequestId, n: int) -> list[int]:
        """Account for ``n`` more tokens; take new blocks only when the last one is full.

        Returns the ids of any blocks newly added to the table. On exhaustion nothing
        changes and :class:`OutOfBlocksError` is raised.
        """
        table = self._table(request_id)
        if n < 0:
            raise ValueError(f"cannot append a negative number of tokens ({n})")
        new_count = self._tokens[request_id] + n
        extra = blocks_needed(new_count, self.block_size) - len(table)
        if extra > len(self._free):
            raise OutOfBlocksError(
                f"request {request_id!r} needs {extra} more block(s), "
                f"{len(self._free)} free of {self.num_blocks}"
            )
        added = [self._take(request_id) for _ in range(extra)]
        table.extend(added)
        self._tokens[request_id] = new_count
        return added

    def truncate(self, request_id: RequestId, new_tokens: int) -> None:
        table = self._table(request_id)
        if new_tokens < 0 or new_tokens > self._tokens[request_id]:
            raise ValueError(f"invalid truncate length {new_tokens}")
        keep = blocks_needed(new_tokens, self.block_size)
        while len(table) > keep:
            block = table.pop()
            self._owner[block] = None
            self._free.append(block)
        self._tokens[request_id] = new_tokens

    def free(self, request_id: RequestId) -> list[int]:
        """Return every block of ``request_id`` to the free list."""
        if request_id not in self._tables:
            if request_id in self._freed:
                raise DoubleFreeError(f"request {request_id!r} was already freed")
            raise UnknownRequestError(f"request {request_id!r} holds no blocks")
        blocks = self._tables.pop(request_id)
        del self._tokens[request_id]
        for b in blocks:
            if self._owner[b] != request_id:
                raise BlockAllocatorError(f"block {b} is not owned by {request_id!r}")
            self._owner[b] = None
            self._free.append(b)
        self._freed[request_id] = None
        if len(self._freed) > self.RECENT_FREES:
            del self._freed[next(iter(self._freed))]
        return blocks

    # -- queries -----------------------------------------------------------------------

    def block_table(self, request_id: RequestId) -> list[int]:
        return list(self._table(request_id))

    def num_tokens(self, request_id: RequestId) -> int:
        self._table(request_id)
        return self._tokens[request_id]

    def has(self, request_id: RequestId) -> bool:
        return request_id in self._tables

    def requests(self) -> list[RequestId]:
        return list(self._tables)

    def slots(self, request_id: RequestId, start: int, n: int) -> tuple[list[int], list[int]]:
        """(block id, offset) for positions ``start .. start + n - 1`` of the request."""
        table = self._table(request_id)
        if start < 0 or start + n > self._tokens[request_id]:
            raise ValueError(
                f"positions {start}..{start + n - 1} are outside request {request_id!r} "
                f"({self._tokens[request_id]} tokens)"
            )
        bs = self.block_size
        positions = range(start, start + n)
        return [table[p // bs] for p in positions], [p % bs for p in positions]

    @property
    def blocks_in_use(self) -> int:
        return self.num_blocks - len(self._free)

    def stats(self) -> BlockStats:
        in_use = self.blocks_in_use
        return BlockStats(
            blocks_total=self.num_blocks,
            blocks_in_use=in_use,
            blocks_free=len(self._free),
            live_tokens=sum(self._tokens.values()),
            allocated_slots=in_use * self.block_size,
            bytes_per_slot=self.bytes_per_slot,
        )

    def check_invariants(self) -> None:
        """Raise AssertionError if bookkeeping is inconsistent (used by tests)."""
        seen: set[int] = set()
        for rid, table in self._tables.items():
            assert len(table) == blocks_needed(self._tokens[rid], self.block_size), rid
            for b in table:
                assert b not in seen, f"block {b} is shared"
                assert self._owner[b] == rid, f"block {b} owner mismatch"
                seen.add(b)
        free = set(self._free)
        assert len(free) == len(self._free), "free list has duplicates"
        assert not (free & seen), "a block is both free and in use"
        assert len(free) + len(seen) == self.num_blocks, "blocks leaked"

    # -- internals ---------------------------------------------------------------------

    def _table(self, request_id: RequestId) -> list[int]:
        try:
            return self._tables[request_id]
        except KeyError:
            if request_id in self._freed:
                raise DoubleFreeError(f"request {request_id!r} was already freed") from None
            raise UnknownRequestError(f"request {request_id!r} holds no blocks") from None

    def _take(self, request_id: RequestId) -> int:
        block = self._free.popleft()
        if self._owner[block] is not None:
            raise BlockAllocatorError(f"block {block} on the free list is in use")
        self._owner[block] = request_id
        return block


class PagedKVPool:
    """Per-layer K and V tensors shaped ``(num_blocks, num_kv_heads, block_size, head_dim)``."""

    def __init__(
        self,
        allocator: BlockAllocator | None,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device | str,
        *,
        dimensions: tuple[int, int] | None = None,
    ) -> None:
        if allocator is not None:
            dimensions = (allocator.num_blocks, allocator.block_size)
        if dimensions is None:
            raise ValueError("the pool requires an allocator or explicit dimensions")
        self.num_blocks, self.block_size = dimensions
        shape = (self.num_blocks, num_kv_heads, self.block_size, head_dim)
        self.allocator = allocator
        self.keys = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)]
        self.values = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)]
        self.device = torch.device(device)

    def rollback(self, blocks: Sequence[int], start: int, count: int) -> None:
        if count <= 0:
            return
        bs = self.block_size
        b_idx = torch.tensor(
            [blocks[p // bs] for p in range(start, start + count)],
            dtype=torch.long,
            device=self.device,
        )
        o_idx = torch.tensor(
            [p % bs for p in range(start, start + count)],
            dtype=torch.long,
            device=self.device,
        )
        for k, v in zip(self.keys, self.values, strict=True):
            k[b_idx, :, o_idx] = 0
            v[b_idx, :, o_idx] = 0

    @staticmethod
    def bytes_per_slot(
        num_layers: int, num_kv_heads: int, head_dim: int, dtype: torch.dtype
    ) -> int:
        """Bytes one token occupies across all layers, keys and values."""
        itemsize = torch.empty((), dtype=dtype).element_size()
        return 2 * num_layers * num_kv_heads * head_dim * itemsize


@dataclass(frozen=True)
class Segment:
    """``n`` new tokens of one request, at positions ``start .. start + n - 1``.

    The allocator must already account for them (``append_tokens`` before the forward).
    """

    request_id: RequestId
    start: int
    n: int
    blocks: Sequence[int] | None = None


class PagedBatchView:
    """Attention cache for one forward step over a batch of requests.

    Implements the same ``attend`` / ``advance`` interface as M1's ``KVCache``. New keys
    and values are scattered into each request's blocks; then every request's K and V are
    gathered from its block table into a padded batch, and SDPA runs with a mask that
    hides padding and future positions. Plain PyTorch: the paged-attention kernel is M5.

    Tokens in the flat input are ordered segment by segment.
    """

    def __init__(self, pool: PagedKVPool, segments: Sequence[Segment]) -> None:
        if not segments:
            raise ValueError("a batch view needs at least one segment")
        alloc = pool.allocator
        dev = pool.device
        bs = pool.block_size
        self.pool = pool
        self.batch = len(segments)

        write_blocks: list[int] = []
        write_offsets: list[int] = []
        tables = []
        for seg in segments:
            table = seg.blocks
            if table is None:
                assert alloc is not None
                table = alloc.block_table(seg.request_id)
                blocks, offsets = alloc.slots(seg.request_id, seg.start, seg.n)
                write_blocks += blocks
                write_offsets += offsets
            else:
                for pos in range(seg.start, seg.start + seg.n):
                    write_blocks.append(table[pos // bs])
                    write_offsets.append(pos % bs)
            tables.append(list(table[: blocks_needed(seg.start + seg.n, bs)]))
        self.write_blocks = torch.tensor(write_blocks, dtype=torch.long, device=dev)
        self.write_offsets = torch.tensor(write_offsets, dtype=torch.long, device=dev)

        totals = [seg.start + seg.n for seg in segments]
        self.max_len = max(totals)
        self.max_new = max(seg.n for seg in segments)
        max_blocks = blocks_needed(self.max_len, bs)
        padded = [table + [table[0]] * (max_blocks - len(table)) for table in tables]
        self.gather = torch.tensor(padded, dtype=torch.long, device=dev)

        # Query layout: (batch, max_new) -> flat token index; padding points at token 0.
        q_index = torch.zeros(self.batch, self.max_new, dtype=torch.long)
        q_valid = torch.zeros(self.batch, self.max_new, dtype=torch.bool)
        offset = 0
        for b, seg in enumerate(segments):
            q_index[b, : seg.n] = torch.arange(offset, offset + seg.n)
            q_valid[b, : seg.n] = True
            offset += seg.n
        self.num_tokens = offset
        self.q_index = q_index.to(dev)
        self.q_valid_flat = q_valid.flatten().to(dev)

        # Query i of request b sits at position start_b + i and may see keys <= it.
        starts = torch.tensor([seg.start for seg in segments])[:, None, None]
        q_pos = starts + torch.arange(self.max_new)[None, :, None]
        k_pos = torch.arange(self.max_len)[None, None, :]
        mask = k_pos <= q_pos
        mask[:, :, 0] = True  # padded query rows must see something, or SDPA yields NaN
        self.mask = mask[:, None].to(dev)  # (batch, 1, max_new, max_len)

    def attend(self, layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """q ``(heads, T, D)``, k and v ``(kv_heads, T, D)`` -> output ``(heads, T, D)``."""
        heads, _, head_dim = q.shape
        kv_heads = k.shape[0]
        k_pool = self.pool.keys[layer]
        v_pool = self.pool.values[layer]
        k_pool[self.write_blocks, :, self.write_offsets] = k.transpose(0, 1)
        v_pool[self.write_blocks, :, self.write_offsets] = v.transpose(0, 1)

        keys = self._gather(k_pool)
        values = self._gather(v_pool)
        groups = heads // kv_heads
        if groups > 1:
            keys = keys.repeat_interleave(groups, dim=1)
            values = values.repeat_interleave(groups, dim=1)

        flat = self.q_index.flatten()
        queries = q[:, flat].view(heads, self.batch, self.max_new, head_dim).transpose(0, 1)
        out = F.scaled_dot_product_attention(queries, keys, values, attn_mask=self.mask)
        out = out.transpose(0, 1).reshape(heads, self.batch * self.max_new, head_dim)
        return out[:, self.q_valid_flat]

    def advance(self, n: int) -> None:
        """No-op: the allocator counted these tokens before the forward."""

    def _gather(self, pool: torch.Tensor) -> torch.Tensor:
        # (batch, blocks, kv_heads, block, D) -> (batch, kv_heads, blocks * block, D)
        g = pool[self.gather]
        b, nb, h, bs, d = g.shape
        return g.permute(0, 2, 1, 3, 4).reshape(b, h, nb * bs, d)[:, :, : self.max_len]
