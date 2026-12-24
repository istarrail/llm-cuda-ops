"""Python API + W4A16 quantization packer & drop-in nn.Module for llm_cuda_ops."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from . import _C


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _C.rmsnorm(x, weight, eps)


def fused_add_rmsnorm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _C.fused_add_rmsnorm(x, residual, weight, eps)


def online_softmax(x: torch.Tensor) -> torch.Tensor:
    return _C.online_softmax(x)


def sgemm(a: torch.Tensor, b: torch.Tensor, version: int = 4) -> torch.Tensor:
    return _C.sgemm(a, b, version)


def hgemm_wmma(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _C.hgemm_wmma(a, b)


def w4a16_gemv(
    x: torch.Tensor,
    w_q: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    return _C.w4a16_gemv(x, w_q, scales, zeros, group_size)


@torch.no_grad()
def quantize_pack_w4a16(
    weight: torch.Tensor, group_size: int = 128
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric group-wise INT4 quantization + little-endian uint32 packing (8 nibbles/int32).

    Args:
        weight: FP16/FP32 weight matrix of shape `[N, K]`.
        group_size: Quantization group size along K (must divide K and be a multiple of 32).

    Returns:
        (w_q [N, K//8] int32, scales [N, K//group_size] fp16, zeros [N, K//group_size] fp16)
    """
    N, K = weight.shape
    assert K % group_size == 0 and group_size % 32 == 0
    w_f32 = weight.float().view(N, K // group_size, group_size)

    w_min = w_f32.amin(dim=-1, keepdim=True)
    w_max = w_f32.amax(dim=-1, keepdim=True)
    scales = ((w_max - w_min) / 15.0).clamp(min=1e-6)
    zeros = (-w_min / scales).round().clamp(0.0, 15.0)
    q = (w_f32 / scales + zeros).round().clamp(0.0, 15.0).to(torch.int32).view(N, K // 8, 8)

    # Pack 8 x 4-bit unsigned ints into one int32 (little-endian nibbles)
    shifts = torch.arange(0, 32, 4, device=weight.device, dtype=torch.int32)
    packed = torch.sum(q << shifts, dim=-1, dtype=torch.int32).contiguous()

    return (
        packed,
        scales.squeeze(-1).to(torch.float16).contiguous(),
        zeros.squeeze(-1).to(torch.float16).contiguous(),
    )


@torch.no_grad()
def dequantize_w4a16(
    w_q: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor, group_size: int = 128
) -> torch.Tensor:
    """Reference PyTorch dequantizer matching the CUDA W4A16 kernel."""
    N, K8 = w_q.shape
    K = K8 * 8
    shifts = torch.arange(0, 32, 4, device=w_q.device, dtype=torch.int32)
    q = ((w_q.unsqueeze(-1) >> shifts) & 0xF).view(N, K // group_size, group_size).float()
    w = (q - zeros.float().unsqueeze(-1)) * scales.float().unsqueeze(-1)
    return w.view(N, K).to(torch.float16)


class W4A16Linear(nn.Module):
    """Drop-in replacement for nn.Linear using custom CUDA W4A16 GEMV during Decode."""

    def __init__(self, in_features: int, out_features: int, group_size: int = 128, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.register_buffer("w_q", torch.empty((out_features, in_features // 8), dtype=torch.int32))
        self.register_buffer("scales", torch.empty((out_features, in_features // group_size), dtype=torch.float16))
        self.register_buffer("zeros", torch.empty((out_features, in_features // group_size), dtype=torch.float16))
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float16))
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear: nn.Linear, group_size: int = 128) -> "W4A16Linear":
        mod = cls(linear.in_features, linear.out_features, group_size=group_size, bias=linear.bias is not None).to(
            linear.weight.device
        )
        w_q, scales, zeros = quantize_pack_w4a16(linear.weight.data, group_size=group_size)
        mod.w_q.copy_(w_q)
        mod.scales.copy_(scales)
        mod.zeros.copy_(zeros)
        if linear.bias is not None and mod.bias is not None:
            mod.bias.copy_(linear.bias.data.to(torch.float16))
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features).to(torch.float16)
        out = w4a16_gemv(x_2d, self.w_q, self.scales, self.zeros, self.group_size)
        if self.bias is not None:
            out = out + self.bias
        return out.view(*orig_shape[:-1], self.out_features)


__all__ = [
    "rmsnorm",
    "fused_add_rmsnorm",
    "online_softmax",
    "sgemm",
    "hgemm_wmma",
    "w4a16_gemv",
    "quantize_pack_w4a16",
    "dequantize_w4a16",
    "W4A16Linear",
]
