import torch
import triton
import triton.language as tl


@triton.jit
def _write(
    K,
    V,
    NEW_K,
    NEW_V,
    TABLE,
    LENGTH,
    BLOCK: tl.constexpr,
    KV: tl.constexpr,
    DIM: tl.constexpr,
    CHANNELS: tl.constexpr,
    WIDTH: tl.constexpr,
    KS: tl.constexpr,
    KB: tl.constexpr,
    VS: tl.constexpr,
    VB: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    length = tl.load(LENGTH + row)
    if length > 0:
        position = length - 1
        block = tl.load(TABLE + row * WIDTH + position // BLOCK).to(tl.int64)
        dims = tl.arange(0, CHANNELS)
        offset = ((block * KV + head) * BLOCK + position % BLOCK) * DIM + dims
        key = tl.load(NEW_K + head * KS + row * KB + dims, dims < DIM, 0)
        value = tl.load(NEW_V + head * VS + row * VB + dims, dims < DIM, 0)
        tl.store(K + offset, key, dims < DIM)
        tl.store(V + offset, value, dims < DIM)


@triton.jit
def _decode(
    Q,
    K,
    V,
    TABLE,
    LENGTH,
    OUT,
    BLOCK: tl.constexpr,
    HEADS: tl.constexpr,
    KV: tl.constexpr,
    DIM: tl.constexpr,
    CHANNELS: tl.constexpr,
    WIDTH: tl.constexpr,
    QS: tl.constexpr,
    QH: tl.constexpr,
    SCALE: tl.constexpr,
    TILE: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    kv_head = head // (HEADS // KV)
    length = tl.load(LENGTH + row)
    channels = tl.arange(0, CHANNELS)
    query = tl.load(Q + row * QS + head * QH + channels, channels < DIM, 0).to(tl.float32)
    maximum = -float("inf")
    total = 0.0
    weighted = tl.full((CHANNELS,), 0, tl.float32)
    for tile in range(tl.cdiv(length, TILE)):
        positions = tile * TILE + tl.arange(0, TILE)
        live = positions < length
        blocks = tl.load(TABLE + row * WIDTH + positions // BLOCK, live, 0).to(tl.int64)
        slots = ((blocks * KV + kv_head) * BLOCK + positions % BLOCK) * DIM
        mask = live[:, None] & (channels[None, :] < DIM)
        keys = tl.load(K + slots[:, None] + channels[None, :], mask, 0).to(tl.float32)
        values = tl.load(V + slots[:, None] + channels[None, :], mask, 0).to(tl.float32)
        scores = tl.sum(keys * query[None, :], axis=1) * SCALE
        scores = tl.where(live, scores, -float("inf"))
        next_maximum = tl.maximum(maximum, tl.max(scores, axis=0))
        old_weight = tl.exp(maximum - next_maximum)
        weights = tl.exp(scores - next_maximum)
        total = total * old_weight + tl.sum(weights, axis=0)
        weighted = weighted * old_weight + tl.sum(values * weights[:, None], axis=0)
        maximum = next_maximum
    result = weighted / tl.where(length > 0, total, 1.0)
    tl.store(OUT + (row * HEADS + head) * DIM + channels, result, channels < DIM)


def write_kv(keys, values, key, value, tables, lengths):
    _, kv_heads, block, dim = keys.shape
    _write[(lengths.numel(), kv_heads)](
        keys,
        values,
        key,
        value,
        tables,
        lengths,
        block,
        kv_heads,
        dim,
        triton.next_power_of_2(dim),
        tables.shape[1],
        *key.stride()[:2],
        *value.stride()[:2],
    )


def paged_attention(query, keys, values, tables, lengths):
    batch, heads, dim = query.shape
    _, kv_heads, block, _ = keys.shape
    out = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    _decode[(batch, heads)](
        query,
        keys,
        values,
        tables,
        lengths,
        out,
        block,
        heads,
        kv_heads,
        dim,
        triton.next_power_of_2(dim),
        tables.shape[1],
        *query.stride()[:2],
        dim**-0.5,
        32,
    )
    return out
