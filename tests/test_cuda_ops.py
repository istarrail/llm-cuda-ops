"""Numerical accuracy tests for all llm_cuda_ops CUDA C++ kernels."""

import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

import llm_cuda_ops as ops


def ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * w


class TestLLMCudaOps(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_rmsnorm_and_fused_add(self):
        for shape in [(1, 3584), (17, 3584), (64, 4096)]:
            x = torch.randn(shape, device="cuda", dtype=torch.float16)
            r = torch.randn(shape, device="cuda", dtype=torch.float16)
            w = torch.randn(shape[-1], device="cuda", dtype=torch.float16)

            y_cuda = ops.rmsnorm(x, w)
            y_ref = ref_rmsnorm(x, w)
            torch.testing.assert_close(y_cuda, y_ref, rtol=1e-2, atol=1e-2)

            ya_cuda, ra_cuda = ops.fused_add_rmsnorm(x, r, w)
            ra_ref = x + r
            ya_ref = ref_rmsnorm(ra_ref, w)
            torch.testing.assert_close(ra_cuda, ra_ref, rtol=1e-3, atol=1e-3)
            torch.testing.assert_close(ya_cuda, ya_ref, rtol=1e-2, atol=1e-2)

    def test_online_softmax(self):
        for shape in [(16, 1024), (32, 3584), (8, 513)]:
            x = torch.randn(shape, device="cuda", dtype=torch.float16) * 3.0
            y_cuda = ops.online_softmax(x)
            y_ref = F.softmax(x.float(), dim=-1).to(torch.float16)
            torch.testing.assert_close(y_cuda, y_ref, rtol=1e-2, atol=2e-3)

    def test_sgemm_v0_to_v4(self):
        M, N, K = 512, 512, 256
        a = torch.randn((M, K), device="cuda", dtype=torch.float32) * 0.2
        b = torch.randn((K, N), device="cuda", dtype=torch.float32) * 0.2
        ref = torch.matmul(a, b)
        for v in range(5):
            out = ops.sgemm(a, b, version=v)
            torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-3, msg=f"SGEMM v{v} mismatch")

    def test_hgemm_wmma(self):
        M, N, K = 512, 512, 256
        a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.2
        b = torch.randn((K, N), device="cuda", dtype=torch.float16) * 0.2
        ref = torch.matmul(a, b)
        out = ops.hgemm_wmma(a, b)
        torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)

    def test_w4a16_gemv_and_linear(self):
        for M in (1, 2, 4, 8):
            N, K = 1024, 3584
            x = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.3
            lin = nn.Linear(K, N, bias=True, device="cuda", dtype=torch.float16)
            w4_lin = ops.W4A16Linear.from_linear(lin, group_size=128)

            # Compare against exact dequantized FP16 reference
            w_deq = ops.dequantize_w4a16(w4_lin.w_q, w4_lin.scales, w4_lin.zeros, group_size=128)
            ref = F.linear(x, w_deq, lin.bias)
            out = w4_lin(x)
            torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2, msg=f"W4A16 GEMV M={M} mismatch")


if __name__ == "__main__":
    unittest.main()
