from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

INT4_GROUP_SIZE = 128


def quantize_int8(
    weight: torch.Tensor, scale_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    w = weight.to(torch.float32)
    scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
    q = (w / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale.to(scale_dtype)


def dequantize_int8(qweight: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return qweight.to(dtype).mul_(scale.to(dtype))


def quantize_int4(
    weight: torch.Tensor, scale_dtype: torch.dtype, group_size: int = INT4_GROUP_SIZE
) -> tuple[torch.Tensor, torch.Tensor]:
    out_features, in_features = weight.shape
    w = weight.to(torch.float32)
    rem = in_features % group_size
    if rem:
        w = F.pad(w, (0, group_size - rem))
    grouped = w.view(out_features, -1, group_size)
    scale = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 7.0
    q = (grouped / scale).round().clamp(-7, 7).to(torch.int8).view(out_features, -1)
    # Bias signed [-7, 7] by +8 into unsigned 4-bit nibbles [1, 15], two per byte.
    u = (q + 8).to(torch.uint8)
    packed = u[:, 0::2] | (u[:, 1::2] << 4)
    return packed, scale.to(scale_dtype)


def dequantize_int4(
    qweight: torch.Tensor,
    scale: torch.Tensor,
    in_features: int,
    dtype: torch.dtype,
    group_size: int = INT4_GROUP_SIZE,
) -> torch.Tensor:
    out_features = qweight.shape[0]
    lo = (qweight & 0x0F).to(torch.int8) - 8
    hi = (qweight >> 4).to(torch.int8) - 8
    unpacked = torch.stack((lo, hi), dim=-1).reshape(out_features, -1, group_size)
    w = unpacked.to(dtype).mul_(scale.to(dtype)).reshape(out_features, -1)
    return w[:, :in_features] if w.shape[1] != in_features else w


class Int8Linear(nn.Module):
    def __init__(
        self, qweight: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None
    ) -> None:
        super().__init__()
        self.register_buffer("qweight", qweight)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)

    def dequantize(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        return dequantize_int8(self.qweight, self.scale, dtype or self.scale.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.dequantize(x.dtype), self.bias)


class Int4Linear(nn.Module):
    def __init__(
        self,
        qweight: torch.Tensor,
        scale: torch.Tensor,
        in_features: int,
        bias: torch.Tensor | None,
        group_size: int = INT4_GROUP_SIZE,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.group_size = group_size
        self.register_buffer("qweight", qweight)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)

    def dequantize(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        return dequantize_int4(
            self.qweight, self.scale, self.in_features, dtype or self.scale.dtype, self.group_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.dequantize(x.dtype), self.bias)


def make_quant_linear(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    weights: str,
    dtype: torch.dtype,
    device: str | torch.device,
) -> nn.Module:
    b = bias.to(dtype=dtype, device=device) if bias is not None else None
    if weights == "int8":
        q, s = quantize_int8(weight, dtype)
        return Int8Linear(q.to(device), s.to(device), b)
    if weights == "int4":
        q, s = quantize_int4(weight, dtype)
        return Int4Linear(q.to(device), s.to(device), weight.shape[1], b)
    raise ValueError(f"unsupported weight format: {weights}")


def model_weight_bytes(model: nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for tensor in model.state_dict().values():
        ptr = tensor.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += tensor.numel() * tensor.element_size()
    return total
