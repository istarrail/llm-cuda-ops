#!/usr/bin/env python3
"""Minimal target script for Nsight Compute (ncu) hardware counter profiling."""

import torch
import llm_cuda_ops as ops

def main() -> None:
    a32 = torch.randn((2048, 2048), device="cuda", dtype=torch.float32)
    b32 = torch.randn((2048, 2048), device="cuda", dtype=torch.float32)
    for v in (0, 1, 2, 3, 4):
        _ = ops.sgemm(a32, b32, version=v)

    a16 = a32.half()
    b16 = b32.half()
    _ = ops.hgemm_wmma(a16, b16)

    w = torch.randn((18944, 3584), device="cuda", dtype=torch.float16)
    wq, s, z = ops.quantize_pack_w4a16(w, group_size=128)
    x1 = torch.randn((1, 3584), device="cuda", dtype=torch.float16)
    _ = ops.w4a16_gemv(x1, wq, s, z, 128)

    x4k = torch.randn((4096, 3584), device="cuda", dtype=torch.float16)
    r4k = torch.randn((4096, 3584), device="cuda", dtype=torch.float16)
    wn = torch.ones((3584,), device="cuda", dtype=torch.float16)
    _ = ops.fused_add_rmsnorm(x4k, r4k, wn)
    torch.cuda.synchronize()

if __name__ == "__main__":
    main()
