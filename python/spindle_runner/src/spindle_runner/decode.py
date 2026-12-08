from dataclasses import dataclass

import torch

from spindle_runner.kv_blocks import PagedKVPool, Segment, blocks_needed


def decode_bucket(batch: int, graphs: bool) -> int:
    return 1 << (batch - 1).bit_length() if graphs and batch <= 32 else batch


@dataclass
class DecodeInputs:
    ids: torch.Tensor
    positions: torch.Tensor
    tables: torch.Tensor
    lengths: torch.Tensor

    @classmethod
    def from_batch(cls, pool: PagedKVPool, tokens, segments: list[Segment], batch: int):
        tables = [
            seg.blocks if seg.blocks is not None else pool.allocator.block_table(seg.request_id)
            for seg in segments
        ]
        width = max(map(len, tables))
        pad = batch - len(tokens)
        positions = [seg.start for seg in segments]
        return cls(
            torch.tensor([*tokens, *([0] * pad)], dtype=torch.long),
            torch.tensor(positions + [0] * pad, dtype=torch.long),
            torch.tensor(
                [list(row) + [0] * (width - len(row)) for row in tables] + [[0] * width] * pad,
                dtype=torch.int32,
            ),
            torch.tensor([position + 1 for position in positions] + [0] * pad, dtype=torch.int32),
        )

    def to(self, device):
        return DecodeInputs(
            self.ids.to(device),
            self.positions.to(device),
            self.tables.to(device),
            self.lengths.to(device),
        )

    def copy_from(self, batch):
        self.ids.copy_(batch.ids)
        self.positions.copy_(batch.positions)
        self.tables[:, : batch.tables.shape[1]].copy_(batch.tables)
        self.lengths.copy_(batch.lengths)


class TritonDecodeView:
    def __init__(self, pool: PagedKVPool, batch: DecodeInputs) -> None:
        from spindle_runner.kernels.paged_attention import paged_attention, write_kv

        self.pool = pool
        self.batch = batch
        self.paged_attention = paged_attention
        self.write_kv = write_kv

    def attend(self, layer, q, k, v):
        keys, values = self.pool.keys[layer], self.pool.values[layer]
        tables, lengths = self.batch.tables, self.batch.lengths
        self.write_kv(keys, values, k, v, tables, lengths)
        return self.paged_attention(q.transpose(0, 1), keys, values, tables, lengths).transpose(
            0, 1
        )

    def advance(self, n: int) -> None:
        pass


def live_tokens(output: torch.Tensor, count: int) -> list[int]:
    return output[:count].argmax(dim=-1).tolist()


class DecodeGraph:
    def __init__(self, model, pool, batch, max_context):
        self.batch = batch
        width = min(pool.num_blocks, blocks_needed(max_context, pool.block_size))
        self.batch.tables = torch.zeros(
            (batch.ids.numel(), width), dtype=torch.int32, device=pool.device
        )
        view = TritonDecodeView(pool, batch)

        def forward():
            return model(batch.ids, batch.positions, cache=view)

        stream = torch.cuda.Stream(device=pool.device)
        stream.wait_stream(torch.cuda.current_stream(pool.device))
        with torch.cuda.stream(stream):
            forward()
        torch.cuda.current_stream(pool.device).wait_stream(stream)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = forward()

    def __call__(self, batch: DecodeInputs) -> torch.Tensor:
        self.batch.copy_from(batch)
        self.graph.replay()
        return self.output
