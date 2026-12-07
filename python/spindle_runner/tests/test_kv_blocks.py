from __future__ import annotations

import random

import pytest

from spindle_runner.kv_blocks import (
    BlockAllocator,
    DoubleFreeError,
    DuplicateRequestError,
    OutOfBlocksError,
    UnknownRequestError,
    blocks_needed,
    contiguous_reserved_tokens,
    contiguous_waste,
)


def test_allocate_append_and_free() -> None:
    a = BlockAllocator(num_blocks=8, block_size=4)
    assert a.allocate("r1", 5) == [0, 1]
    assert a.num_tokens("r1") == 5
    assert a.append_tokens("r1", 3) == []  # fills block 1 exactly, no new block
    assert a.append_tokens("r1", 1) == [2]  # only now is a new block taken
    assert a.block_table("r1") == [0, 1, 2]
    s = a.stats()
    assert (s.blocks_in_use, s.blocks_free, s.live_tokens) == (3, 5, 9)
    assert a.free("r1") == [0, 1, 2]
    assert a.stats().blocks_in_use == 0
    a.check_invariants()


def test_double_free_raises() -> None:
    a = BlockAllocator(4, 4)
    a.allocate("r", 3)
    a.free("r")
    with pytest.raises(DoubleFreeError):
        a.free("r")
    with pytest.raises(DoubleFreeError):
        a.append_tokens("r", 1)


def test_unknown_free_raises() -> None:
    a = BlockAllocator(4, 4)
    with pytest.raises(UnknownRequestError):
        a.free("nope")
    with pytest.raises(UnknownRequestError):
        a.num_tokens("nope")


def test_duplicate_allocate_raises() -> None:
    a = BlockAllocator(4, 4)
    a.allocate("r", 1)
    with pytest.raises(DuplicateRequestError):
        a.allocate("r", 1)


def test_exhaustion_raises_and_changes_nothing() -> None:
    a = BlockAllocator(num_blocks=3, block_size=2)
    a.allocate("a", 4)
    with pytest.raises(OutOfBlocksError):
        a.allocate("b", 3)
    assert not a.has("b")
    a.allocate("c", 1)
    with pytest.raises(OutOfBlocksError):
        a.append_tokens("c", 2)
    assert a.num_tokens("c") == 1
    assert a.stats().blocks_free == 0
    a.check_invariants()


def test_freed_id_can_be_reused_for_a_new_request() -> None:
    a = BlockAllocator(2, 2)
    a.allocate("r", 2)
    a.free("r")
    a.allocate("r", 2)
    a.check_invariants()


def test_slots_map_positions_to_blocks() -> None:
    a = BlockAllocator(8, 4)
    a.allocate("x", 1)
    a.allocate("r", 10)  # blocks 1, 2, 3
    assert a.slots("r", 3, 3) == ([1, 2, 2], [3, 0, 1])
    with pytest.raises(ValueError):
        a.slots("r", 8, 3)


def test_waste_formula() -> None:
    a = BlockAllocator(10, 4, bytes_per_slot=8)
    a.allocate("a", 5)  # 2 blocks, 8 slots, 5 live
    a.allocate("b", 4)  # 1 block, 4 slots, 4 live
    s = a.stats()
    assert s.allocated_slots == 12 and s.live_tokens == 9
    assert s.allocated_bytes == 96 and s.live_bytes == 72
    assert s.kv_waste == pytest.approx(3 / 12)
    assert BlockAllocator(1, 1).stats().kv_waste == 0.0


def test_contiguous_baseline() -> None:
    assert contiguous_reserved_tokens(10, 64) == 73
    assert contiguous_waste([73, 20], [11, 20]) == pytest.approx(62 / 93)
    assert contiguous_waste([], []) == 0.0


def test_randomized_alloc_append_free_invariants() -> None:
    rng = random.Random(1234)
    for trial in range(20):
        num_blocks = rng.randint(1, 40)
        block_size = rng.choice([1, 2, 4, 8, 16])
        a = BlockAllocator(num_blocks, block_size)
        live: dict[int, int] = {}
        freed: set[int] = set()
        next_id = 0
        for _ in range(400):
            op = rng.random()
            if op < 0.35 or not live:
                n = rng.randint(0, 3 * block_size)
                fits = blocks_needed(n, block_size) <= a.stats().blocks_free
                if fits:
                    a.allocate(next_id, n)
                    live[next_id] = n
                else:
                    with pytest.raises(OutOfBlocksError):
                        a.allocate(next_id, n)
                next_id += 1
            elif op < 0.8:
                rid = rng.choice(list(live))
                n = rng.randint(0, 2 * block_size)
                need = blocks_needed(live[rid] + n, block_size) - len(a.block_table(rid))
                if need <= a.stats().blocks_free:
                    a.append_tokens(rid, n)
                    live[rid] += n
                else:
                    with pytest.raises(OutOfBlocksError):
                        a.append_tokens(rid, n)
            elif op < 0.95:
                rid = rng.choice(list(live))
                a.free(rid)
                del live[rid]
                freed.add(rid)
            else:
                with pytest.raises((DoubleFreeError, UnknownRequestError)):
                    a.free(rng.choice(list(freed)) if freed else -1)

            a.check_invariants()
            tables = [set(a.block_table(r)) for r in live]
            assert sum(map(len, tables)) == len(set().union(*tables)), "blocks shared"
            s = a.stats()
            assert s.live_tokens == sum(live.values())
            assert s.blocks_in_use == sum(blocks_needed(t, block_size) for t in live.values())
            expected_waste = (
                (s.allocated_slots - s.live_tokens) / s.allocated_slots if s.allocated_slots else 0
            )
            assert s.kv_waste == pytest.approx(expected_waste)
            # Lazy allocation: never more than one partially filled block per request.
            assert s.allocated_slots - s.live_tokens < max(1, len(live)) * block_size or not live

        for rid in list(live):
            a.free(rid)
        assert a.stats().blocks_in_use == 0, f"trial {trial} leaked blocks"
        a.check_invariants()


def test_freed_history_is_bounded_and_reused_ids_are_live() -> None:
    allocator = BlockAllocator(1, 4)
    for rid in range(allocator.RECENT_FREES + 1):
        allocator.allocate(rid, 1)
        allocator.free(rid)
    with pytest.raises(UnknownRequestError):
        allocator.free(0)
    recent_id = allocator.RECENT_FREES
    with pytest.raises(DoubleFreeError):
        allocator.free(recent_id)
    allocator.allocate(recent_id, 1)
    assert allocator.free(recent_id) == [0]
