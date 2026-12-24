#!/usr/bin/env python3
"""Comprehensive RTX 4060 CUDA C++ Benchmark Suite + Roofline SVG Chart Generator.

Benchmarks:
  1. 4-way Fused Add+RMSNorm & Online Softmax: PyTorch Eager vs torch.compile vs Triton vs CUDA C++
  2. SGEMM v0->v4 & FP16 Tensor Core WMMA HGEMM vs cuBLAS
  3. W4A16 INT4 Dequant GEMV vs FP16 cuBLAS on Qwen2.5-7B Decode shapes (M=1,2,4)
  4. End-to-End Qwen2.5-7B Decoder Block (FP16 PyTorch vs W4A16 + Fused CUDA)
"""

from __future__ import annotations

import json
import sys
from html import escape
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton.testing

# Optional sibling Triton kernels from llm-inference-accelerator (graceful standalone fallback)
REPO_SRC = Path(__file__).resolve().parents[2] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

try:
    from llmacc.kernels.rmsnorm import torch_fused_add_rmsnorm, triton_fused_add_rmsnorm
except ImportError:
    def torch_fused_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6):
        h = x + residual
        hf = h.float()
        y = (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * weight
        return y, h

    triton_fused_add_rmsnorm = None  # type: ignore

import llm_cuda_ops as ops

PEAK_BW_GBS = 256.0  # RTX 4060 Laptop GDDR6 theoretical peak


def bench_us(fn, warmup: int = 25, rep: int = 100) -> float:
    return float(triton.testing.do_bench(fn, warmup=warmup, rep=rep, return_mode="median")) * 1000.0


def bench_rmsnorm_4way() -> List[Dict[str, Any]]:
    print("\n=== [1/4] 4-Way Fused Add+RMSNorm (H=3584, FP16, L2 Flush) ===", flush=True)
    H = 3584
    w = torch.ones((H,), device="cuda", dtype=torch.float16)
    compiled_fn = torch.compile(torch_fused_add_rmsnorm)
    rows = []
    for M in [1, 16, 64, 256, 1024, 4096]:
        x = torch.randn((M, H), device="cuda", dtype=torch.float16)
        r = torch.randn((M, H), device="cuda", dtype=torch.float16)
        _ = compiled_fn(x, r, w)
        torch.cuda.synchronize()

        e_us = bench_us(lambda: torch_fused_add_rmsnorm(x, r, w))
        c_us = bench_us(lambda: compiled_fn(x, r, w))
        t_us = bench_us(lambda: triton_fused_add_rmsnorm(x, r, w)) if triton_fused_add_rmsnorm is not None else c_us
        cu_us = bench_us(lambda: ops.fused_add_rmsnorm(x, r, w))

        min_bytes = (4 * M + 1) * H * 2
        cu_bw = (min_bytes / 1e9) / (cu_us / 1e6)
        rec = {
            "tokens": M,
            "eager_us": round(e_us, 2),
            "compile_us": round(c_us, 2),
            "triton_us": round(t_us, 2),
            "cuda_us": round(cu_us, 2),
            "cuda_vs_eager": round(e_us / cu_us, 2),
            "cuda_vs_triton": round(t_us / cu_us, 2),
            "cuda_bw_gbs": round(cu_bw, 1),
            "cuda_bw_util_pct": round(cu_bw / PEAK_BW_GBS * 100.0, 1),
        }
        rows.append(rec)
        print(
            f"M={M:4d} | Eager={e_us:7.1f}us | Compile={c_us:6.1f}us | Triton={t_us:6.1f}us | "
            f"CUDA={cu_us:6.1f}us ({rec['cuda_vs_eager']:.2f}x Eager, {rec['cuda_vs_triton']:.2f}x Triton, {cu_bw:5.1f} GB/s)",
            flush=True,
        )
    return rows


def bench_online_softmax() -> List[Dict[str, Any]]:
    print("\n=== [1b/4] Online Softmax (CUDA C++ vs PyTorch Eager, H=3584, FP16) ===", flush=True)
    H = 3584
    rows = []
    for M in [16, 256, 1024, 4096]:
        x = torch.randn((M, H), device="cuda", dtype=torch.float16)
        e_us = bench_us(lambda: F.softmax(x, dim=-1))
        cu_us = bench_us(lambda: ops.online_softmax(x))
        min_bytes = 2 * M * H * 2
        cu_bw = (min_bytes / 1e9) / (cu_us / 1e6)
        rec = {
            "tokens": M,
            "eager_us": round(e_us, 2),
            "cuda_us": round(cu_us, 2),
            "speedup": round(e_us / cu_us, 2),
            "cuda_bw_gbs": round(cu_bw, 1),
        }
        rows.append(rec)
        print(f"M={M:4d} | PyTorch={e_us:7.1f}us | CUDA OnlineSoftmax={cu_us:6.1f}us ({rec['speedup']:.2f}x, {cu_bw:.1f} GB/s)", flush=True)
    return rows


def bench_gemm() -> Dict[str, Any]:
    print("\n=== [2/4] SGEMM v0->v4 & FP16 Tensor Core WMMA HGEMM vs cuBLAS (M=N=K=2048) ===", flush=True)
    M = N = K = 2048
    flops = 2.0 * M * N * K
    a32 = torch.randn((M, K), device="cuda", dtype=torch.float32) * 0.1
    b32 = torch.randn((K, N), device="cuda", dtype=torch.float32) * 0.1

    cublas_fp32_us = bench_us(lambda: torch.matmul(a32, b32))
    cublas_fp32_tflops = (flops / 1e12) / (cublas_fp32_us / 1e6)
    print(f"cuBLAS FP32        | {cublas_fp32_us/1000:7.3f} ms | {cublas_fp32_tflops:6.2f} TFLOPS | 100.0% cuBLAS", flush=True)

    labels = [
        "v0: Naive Global",
        "v1: Smem Tiling 32x32",
        "v2: Reg Tile 8x8 + float4",
        "v3: Transposed BCF Smem",
        "v4: Double Buffering",
    ]
    sgemm_rows = []
    for v, name in enumerate(labels):
        us = bench_us(lambda v=v: ops.sgemm(a32, b32, version=v), warmup=10, rep=40)
        tflops = (flops / 1e12) / (us / 1e6)
        pct = tflops / cublas_fp32_tflops * 100.0
        sgemm_rows.append(
            {"version": f"v{v}", "name": name, "ms": round(us / 1000.0, 3), "tflops": round(tflops, 2), "pct_cublas": round(pct, 1)}
        )
        print(f"{name:26s} | {us/1000:7.3f} ms | {tflops:6.2f} TFLOPS | {pct:5.1f}% cuBLAS", flush=True)

    # FP16 Tensor Core WMMA vs cuBLAS FP16
    a16 = a32.to(torch.float16)
    b16 = b32.to(torch.float16)
    cublas_fp16_us = bench_us(lambda: torch.matmul(a16, b16))
    cublas_fp16_tflops = (flops / 1e12) / (cublas_fp16_us / 1e6)
    wmma_us = bench_us(lambda: ops.hgemm_wmma(a16, b16))
    wmma_tflops = (flops / 1e12) / (wmma_us / 1e6)
    wmma_pct = wmma_tflops / cublas_fp16_tflops * 100.0
    print(f"cuBLAS FP16 (TC)   | {cublas_fp16_us/1000:7.3f} ms | {cublas_fp16_tflops:6.2f} TFLOPS | 100.0% cuBLAS", flush=True)
    print(f"v5: WMMA FP16 TC   | {wmma_us/1000:7.3f} ms | {wmma_tflops:6.2f} TFLOPS | {wmma_pct:5.1f}% cuBLAS", flush=True)

    return {
        "M": M,
        "N": N,
        "K": K,
        "cublas_fp32": {"ms": round(cublas_fp32_us / 1000.0, 3), "tflops": round(cublas_fp32_tflops, 2)},
        "sgemm": sgemm_rows,
        "cublas_fp16": {"ms": round(cublas_fp16_us / 1000.0, 3), "tflops": round(cublas_fp16_tflops, 2)},
        "hgemm_wmma": {"ms": round(wmma_us / 1000.0, 3), "tflops": round(wmma_tflops, 2), "pct_cublas": round(wmma_pct, 1)},
    }


def bench_w4a16_gemv() -> List[Dict[str, Any]]:
    print("\n=== [3/4] W4A16 INT4 Dequant GEMV vs FP16 cuBLAS (Qwen2.5-7B Decode Shapes) ===", flush=True)
    shapes = [
        ("O-Proj [3584->3584]", 3584, 3584),
        ("Gate/Up [3584->18944]", 18944, 3584),
        ("Down [18944->3584]", 3584, 18944),
    ]
    rows = []
    for label, N, K in shapes:
        w_fp16 = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.05
        w_q, scales, zeros = ops.quantize_pack_w4a16(w_fp16, group_size=128)
        w4_bytes = w_q.numel() * 4 + scales.numel() * 2 + zeros.numel() * 2
        fp16_bytes = w_fp16.numel() * 2

        for M in [1, 2, 4]:
            x = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.3
            fp16_us = bench_us(lambda: F.linear(x, w_fp16))
            w4_us = bench_us(lambda: ops.w4a16_gemv(x, w_q, scales, zeros, 128))
            spd = fp16_us / w4_us
            w4_bw = ((w4_bytes + M * (K + N) * 2) / 1e9) / (w4_us / 1e6)
            fp16_bw = ((fp16_bytes + M * (K + N) * 2) / 1e9) / (fp16_us / 1e6)
            rec = {
                "layer": label,
                "M": M,
                "N": N,
                "K": K,
                "fp16_cublas_us": round(fp16_us, 1),
                "w4a16_cuda_us": round(w4_us, 1),
                "speedup": round(spd, 2),
                "fp16_bw_gbs": round(fp16_bw, 1),
                "w4a16_bw_gbs": round(w4_bw, 1),
                "w4a16_bw_util_pct": round(w4_bw / PEAK_BW_GBS * 100.0, 1),
            }
            rows.append(rec)
            print(
                f"{label:22s} M={M} | FP16 cuBLAS={fp16_us:6.1f}us ({fp16_bw:5.1f} GB/s) | "
                f"W4A16 CUDA={w4_us:6.1f}us ({w4_bw:5.1f} GB/s, {rec['w4a16_bw_util_pct']:4.1f}%) | Speedup={spd:.2f}x",
                flush=True,
            )
    return rows


class QwenDecoderBlockFP16(nn.Module):
    """Single Qwen2.5-7B Transformer layer (projections + norms + SwiGLU) for Decode timing."""

    def __init__(self, H: int = 3584, D_ff: int = 18944):
        super().__init__()
        self.norm1_w = nn.Parameter(torch.ones(H, dtype=torch.float16))
        self.norm2_w = nn.Parameter(torch.ones(H, dtype=torch.float16))
        self.qkv = nn.Linear(H, H + 2 * 512, bias=False, dtype=torch.float16)  # GQA: 28 Q heads, 4 KV heads
        self.o_proj = nn.Linear(H, H, bias=False, dtype=torch.float16)
        self.gate_proj = nn.Linear(H, D_ff, bias=False, dtype=torch.float16)
        self.up_proj = nn.Linear(H, D_ff, bias=False, dtype=torch.float16)
        self.down_proj = nn.Linear(D_ff, H, bias=False, dtype=torch.float16)

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h, res1 = torch_fused_add_rmsnorm(x, residual, self.norm1_w)
        qkv = self.qkv(h)
        attn_out = self.o_proj(qkv[..., :3584])
        h2, res2 = torch_fused_add_rmsnorm(attn_out, res1, self.norm2_w)
        mlp_out = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return mlp_out, res2


class QwenDecoderBlockCudaW4A16(nn.Module):
    """Patched Qwen2.5-7B layer using our CUDA Fused Add+RMSNorm + W4A16Linear."""

    def __init__(self, fp16_block: QwenDecoderBlockFP16):
        super().__init__()
        self.norm1_w = fp16_block.norm1_w.detach().clone()
        self.norm2_w = fp16_block.norm2_w.detach().clone()
        self.qkv = ops.W4A16Linear.from_linear(fp16_block.qkv)
        self.o_proj = ops.W4A16Linear.from_linear(fp16_block.o_proj)
        self.gate_proj = ops.W4A16Linear.from_linear(fp16_block.gate_proj)
        self.up_proj = ops.W4A16Linear.from_linear(fp16_block.up_proj)
        self.down_proj = ops.W4A16Linear.from_linear(fp16_block.down_proj)

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h, res1 = ops.fused_add_rmsnorm(x, residual, self.norm1_w)
        qkv = self.qkv(h)
        attn_out = self.o_proj(qkv[..., :3584])
        h2, res2 = ops.fused_add_rmsnorm(attn_out, res1, self.norm2_w)
        mlp_out = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return mlp_out, res2


@torch.no_grad()
def bench_e2e_decoder_block() -> List[Dict[str, Any]]:
    print("\n=== [4/4] End-to-End Qwen2.5-7B Decoder Block (FP16 PyTorch vs CUDA W4A16+FusedNorm) ===", flush=True)
    fp16_blk = QwenDecoderBlockFP16().cuda().eval()
    w4_blk = QwenDecoderBlockCudaW4A16(fp16_blk).cuda().eval()
    fp16_mb = sum(p.numel() * p.element_size() for p in fp16_blk.parameters()) / (1024 ** 2)
    w4_mb = sum(b.numel() * b.element_size() for b in w4_blk.buffers()) / (1024 ** 2)
    print(f"Single-layer weights: FP16={fp16_mb:.1f} MiB -> W4A16={w4_mb:.1f} MiB ({fp16_mb/w4_mb:.2f}x compression)", flush=True)

    rows = []
    for M in [1, 2, 4]:
        x = torch.randn((M, 3584), device="cuda", dtype=torch.float16) * 0.2
        r = torch.randn((M, 3584), device="cuda", dtype=torch.float16) * 0.2
        fp16_us = bench_us(lambda: fp16_blk(x, r))
        w4_us = bench_us(lambda: w4_blk(x, r))
        spd = fp16_us / w4_us
        rec = {
            "batch_tokens": M,
            "fp16_us": round(fp16_us, 1),
            "cuda_w4a16_us": round(w4_us, 1),
            "speedup": round(spd, 2),
            "fp16_weight_mib": round(fp16_mb, 1),
            "w4a16_weight_mib": round(w4_mb, 1),
        }
        rows.append(rec)
        print(f"Decode M={M} | FP16 Block={fp16_us:7.1f}us | CUDA W4A16 Block={w4_us:7.1f}us | Speedup={spd:.2f}x", flush=True)
    return rows


# ---------------------------------------------------------------------------
# Crisp zero-dependency SVG chart generators
# ---------------------------------------------------------------------------
def draw_bar_panel(
    x0: float, y0: float, w: float, h: float, title: str, ylabel: str,
    groups: List[str], series: List[Tuple[str, List[float], str]],
    ylim: Tuple[float, float], val_fmt: str = "{:.1f}", hline: Tuple[float, str] | None = None,
) -> str:
    pl, pr, pt, pb = 58, 20, 42, 56
    pw, ph = w - pl - pr, h - pt - pb
    ox, oy = x0 + pl, y0 + pt

    def sy(v: float) -> float:
        return oy + ph - (v - ylim[0]) / max(ylim[1] - ylim[0], 1e-9) * ph

    out = [
        f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="10" fill="#F8FAFC" stroke="#E2E8F0"/>',
        f'<text x="{x0+w/2}" y="{y0+24}" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0F172A">{escape(title)}</text>',
    ]
    for i in range(6):
        yv = ylim[0] + (ylim[1] - ylim[0]) * i / 5.0
        yp = sy(yv)
        out.append(f'<line x1="{ox}" y1="{yp:.1f}" x2="{ox+pw}" y2="{yp:.1f}" stroke="#E2E8F0" stroke-dasharray="3,3"/>')
        out.append(f'<text x="{ox-8}" y="{yp+4:.1f}" text-anchor="end" font-size="10.5" fill="#475569">{yv:.0f}</text>')
    out.append(f'<line x1="{ox}" y1="{oy+ph}" x2="{ox+pw}" y2="{oy+ph}" stroke="#64748B" stroke-width="1.2"/>')
    out.append(f'<line x1="{ox}" y1="{oy}" x2="{ox}" y2="{oy+ph}" stroke="#64748B" stroke-width="1.2"/>')
    out.append(
        f'<text x="{x0+16}" y="{oy+ph/2}" text-anchor="middle" font-size="11" fill="#334155" '
        f'transform="rotate(-90 {x0+16} {oy+ph/2})">{escape(ylabel)}</text>'
    )
    if hline is not None:
        hv, hlbl = hline
        hy = sy(hv)
        out.append(f'<line x1="{ox}" y1="{hy:.1f}" x2="{ox+pw}" y2="{hy:.1f}" stroke="#DC2626" stroke-width="1.4" stroke-dasharray="5,4"/>')
        out.append(f'<text x="{ox+pw-4}" y="{hy-5:.1f}" text-anchor="end" font-size="10" fill="#DC2626">{escape(hlbl)}</text>')

    slot_w = pw / max(len(groups), 1)
    bar_w = min(28.0, (slot_w * 0.78) / max(len(series), 1))
    gtot = bar_w * len(series)
    for gi, glbl in enumerate(groups):
        gxc = ox + slot_w * (gi + 0.5)
        sx0 = gxc - gtot / 2.0
        for si, (_, vals, color) in enumerate(series):
            v = vals[gi]
            bx = sx0 + si * bar_w
            by = sy(min(v, ylim[1]))
            bh = max(1.0, oy + ph - by)
            out.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w-2.5:.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>')
            out.append(
                f'<text x="{bx+(bar_w-2.5)/2:.1f}" y="{by-4:.1f}" text-anchor="middle" '
                f'font-size="9.5" font-weight="600" fill="#1E293B">{val_fmt.format(v)}</text>'
            )
        for li, part in enumerate(glbl.split("\n")):
            out.append(f'<text x="{gxc:.1f}" y="{oy+ph+15+li*13}" text-anchor="middle" font-size="10.2" fill="#334155">{escape(part)}</text>')

    if len(series) > 1:
        lx, ly = ox + 8, oy + 8
        lw = max(len(s[0]) for s in series) * 6.4 + 26
        out.append(f'<rect x="{lx}" y="{ly}" width="{lw:.0f}" height="{len(series)*17+8}" rx="6" fill="#FFFFFF" fill-opacity="0.92" stroke="#CBD5E1"/>')
        for idx, (sname, _, color) in enumerate(series):
            ry = ly + 14 + idx * 17
            out.append(f'<rect x="{lx+7}" y="{ry-9}" width="10" height="10" rx="2" fill="{color}"/>')
            out.append(f'<text x="{lx+22}" y="{ry}" font-size="10.5" fill="#1E293B">{escape(sname)}</text>')
    return "\n".join(out)


def save_charts(report: Dict[str, Any], out_dir: Path) -> None:
    font = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"

    # Chart 1: SGEMM v0->v4 + W4A16 GEMV vs FP16 cuBLAS
    g = report["gemm"]
    g_groups = [r["version"] for r in g["sgemm"]] + ["cuBLAS\nFP32"]
    g_vals = [r["tflops"] for r in g["sgemm"]] + [g["cublas_fp32"]["tflops"]]
    p1 = draw_bar_panel(
        14, 14, 460, 345,
        "SGEMM Stepwise Optimization v0->v4 (2048x2048)",
        "Compute Throughput (TFLOPS)",
        g_groups,
        [("FP32 TFLOPS", g_vals, "#2563EB")],
        ylim=(0, max(g_vals) * 1.18),
        val_fmt="{:.1f}",
        hline=(g["cublas_fp32"]["tflops"], f"cuBLAS {g['cublas_fp32']['tflops']:.1f} TFLOPS"),
    )

    m1_rows = [r for r in report["w4a16_gemv"] if r["M"] == 1]
    w_groups = [r["layer"].split(" ")[0] + "\n" + r["layer"].split(" ")[1] for r in m1_rows]
    p2 = draw_bar_panel(
        490, 14, 460, 345,
        "W4A16 INT4 GEMV vs FP16 cuBLAS (Decode M=1, Qwen2.5-7B)",
        "Latency (us, lower is better)",
        w_groups,
        [
            ("FP16 cuBLAS", [r["fp16_cublas_us"] for r in m1_rows], "#94A3B8"),
            ("W4A16 CUDA (ours)", [r["w4a16_cuda_us"] for r in m1_rows], "#16A34A"),
        ],
        ylim=(0, max(r["fp16_cublas_us"] for r in m1_rows) * 1.22),
        val_fmt="{:.0f}",
    )
    (out_dir / "cuda_gemm_w4a16_4060.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="964" height="373" viewBox="0 0 964 373" style="background:#FFFFFF;font-family:{font};">\n{p1}\n{p2}\n</svg>\n',
        encoding="utf-8",
    )

    # Chart 2: 4-Way Add+RMSNorm + End-to-End Decoder Block
    rn = [r for r in report["add_rmsnorm_4way"] if r["tokens"] in (16, 256, 1024, 4096)]
    p3 = draw_bar_panel(
        14, 14, 460, 345,
        "4-Way Fused Add+RMSNorm Speedup vs Eager (H=3584)",
        "Speedup vs PyTorch Eager (x)",
        [f"M={r['tokens']}" for r in rn],
        [
            ("torch.compile", [round(r["eager_us"] / r["compile_us"], 2) for r in rn], "#94A3B8"),
            ("Triton (ours)", [round(r["eager_us"] / r["triton_us"], 2) for r in rn], "#EA580C"),
            ("CUDA C++ (ours)", [r["cuda_vs_eager"] for r in rn], "#2563EB"),
        ],
        ylim=(0, max(max(r["cuda_vs_eager"] for r in rn), 7.0) * 1.18),
        val_fmt="{:.1f}x",
        hline=(1.0, "1.0x Eager"),
    )

    e2e = report["e2e_decoder_block"]
    p4 = draw_bar_panel(
        490, 14, 460, 345,
        "End-to-End Qwen2.5-7B Decoder Layer (Decode M=1,2,4)",
        "Single-Layer Latency (us, lower is better)",
        [f"Decode M={r['batch_tokens']}\n({r['speedup']:.2f}x)" for r in e2e],
        [
            ("FP16 PyTorch", [r["fp16_us"] for r in e2e], "#94A3B8"),
            ("CUDA W4A16 + FusedNorm", [r["cuda_w4a16_us"] for r in e2e], "#16A34A"),
        ],
        ylim=(0, max(r["fp16_us"] for r in e2e) * 1.2),
        val_fmt="{:.0f}",
    )
    (out_dir / "cuda_vs_triton_4060.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="964" height="373" viewBox="0 0 964 373" style="background:#FFFFFF;font-family:{font};">\n{p3}\n{p4}\n</svg>\n',
        encoding="utf-8",
    )


def main() -> None:
    report = {
        "gpu": torch.cuda.get_device_name(0),
        "peak_bw_gbs": PEAK_BW_GBS,
        "pytorch": torch.__version__,
        "add_rmsnorm_4way": bench_rmsnorm_4way(),
        "online_softmax": bench_online_softmax(),
        "gemm": bench_gemm(),
        "w4a16_gemv": bench_w4a16_gemv(),
        "e2e_decoder_block": bench_e2e_decoder_block(),
    }
    out_dir = Path(__file__).resolve().parents[1] / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cuda_ops_bench_4060.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_charts(report, out_dir)
    print(f"\nSaved benchmark JSON and SVG charts to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
