from __future__ import annotations

from typing import Protocol

from spindle_runner.batched_engine import FAKE_VOCAB, PagedModelRunner
from spindle_runner.kv_blocks import BlockAllocator, OutOfBlocksError, PagedKVPool, Segment
from spindle_runner.model.qwen2 import Qwen2Model


class Drafter(Protocol):
    def propose(self, rid: int, history: list[int], k: int) -> list[int]: ...

    def on_accept(self, rid: int, accepted: list[int], history: list[int]) -> None: ...

    def drop(self, rid: int) -> None: ...

    def reset(self) -> None: ...


class NgramDrafter:
    def propose(self, rid: int, history: list[int], k: int) -> list[int]:
        del rid
        length = len(history)
        if k <= 0 or length < 2:
            return []
        for n in (3, 2):
            if length <= n:
                continue
            needle = history[-n:]
            for i in range(length - n - 1, -1, -1):
                if history[i : i + n] == needle:
                    return history[i + n : i + n + k]
        return []

    def on_accept(self, rid: int, accepted: list[int], history: list[int]) -> None:
        del rid, accepted, history

    def drop(self, rid: int) -> None:
        del rid

    def reset(self) -> None:
        pass


class FakeDrafter:
    def propose(self, rid: int, history: list[int], k: int) -> list[int]:
        del rid
        if k <= 0 or not history:
            return []
        last = history[-1]
        return [(last + 1 + i) % FAKE_VOCAB for i in range(k)]

    def on_accept(self, rid: int, accepted: list[int], history: list[int]) -> None:
        del rid, accepted, history

    def drop(self, rid: int) -> None:
        del rid

    def reset(self) -> None:
        pass


class DraftModelDrafter:
    def __init__(self, model: Qwen2Model, block_size: int = 16, num_blocks: int = 1024) -> None:
        weight = model.embed.weight
        self.allocator = BlockAllocator(num_blocks, block_size)
        self.pool = PagedKVPool(
            self.allocator,
            model.cfg.num_hidden_layers,
            model.cfg.num_key_value_heads,
            model.cfg.head_dim,
            weight.dtype,
            weight.device,
        )
        self.runner = PagedModelRunner(model, self.pool, attention="torch", cuda_graphs=False)
        self.kv_len: dict[int, int] = {}

    def propose(self, rid: int, history: list[int], k: int) -> list[int]:
        length = len(history)
        if k <= 0 or length == 0:
            return []
        try:
            if rid not in self.kv_len:
                self.allocator.allocate(rid, length)
                logits = self.runner.extend_logits(history, Segment(rid, 0, length), last_only=True)
                self.kv_len[rid] = length
            else:
                start = self.kv_len[rid]
                self.allocator.append_tokens(rid, length - start)
                logits = self.runner.extend_logits(
                    history[start:length], Segment(rid, start, length - start), last_only=True
                )
                self.kv_len[rid] = length
            tok = int(logits[-1].argmax().item())
            draft = [tok]
            for step in range(1, k):
                pos = length + step - 1
                self.allocator.append_tokens(rid, 1)
                logits = self.runner.extend_logits([tok], Segment(rid, pos, 1), last_only=True)
                self.kv_len[rid] = pos + 1
                tok = int(logits[-1].argmax().item())
                draft.append(tok)
            return draft
        except OutOfBlocksError:
            self.drop(rid)
            return []

    def on_accept(self, rid: int, accepted: list[int], history: list[int]) -> None:
        del accepted
        kv = self.kv_len.get(rid)
        if kv is None:
            return
        # Keep KV only up to the last verified token; the bonus token's KV is not written yet.
        valid = min(kv, len(history) - 1)
        if valid < kv:
            table = self.allocator.block_table(rid)
            self.pool.rollback(table, valid, kv - valid)
            self.allocator.truncate(rid, valid)
            self.kv_len[rid] = valid

    def drop(self, rid: int) -> None:
        if self.kv_len.pop(rid, None) is not None:
            self.allocator.free(rid)

    def reset(self) -> None:
        for rid in list(self.kv_len):
            self.drop(rid)
