# llm-cuda-ops — 高性能大模型推理 CUDA C++ 算子库

> 面向 Qwen2.5 / LLaMA 推理场景的手写 **CUDA C++ / PyTorch Extension** 算子库：覆盖 **计算受限（SGEMM v0→v4 + FP16 Tensor Core WMMA）**、**访存受限融合（Fused Add+RMSNorm & Online Softmax，与 Triton 四方同台对比）** 以及 **LLM Decode 量化专用（W4A16 INT4 Dequant GEMV + `W4A16Linear` 端到端替换）**。
>
> 配套上层推理加速与多实例路由系统仓库：[istarrail/llm-inference-accelerator](https://github.com/istarrail/llm-inference-accelerator)。

所有数据均为本机 **NVIDIA GeForce RTX 4060 Laptop GPU (Ada Lovelace `sm_89`, 8GB GDDR6, 理论峰值带宽 256 GB/s)** + CUDA 12.4 + PyTorch 2.8.0 实测（使用 `triton.testing.do_bench` 自动 L2 Cache Flush）。

---

## 1. 核心实测结果一览

### 1.1 SGEMM 阶梯式优化（v0 → v4）与 FP16 Tensor Core WMMA（`2048×2048`）

![SGEMM 阶梯优化与 W4A16 INT4 GEMV 实测对比](results/cuda_gemm_w4a16_4060.svg)

| 版本 | 核心优化手段 | 耗时 (ms) | 算力 (TFLOPS) | 相对 cuBLAS | `cuobjdump` 资源 (`sm_89`) |
| --- | --- | ---: | ---: | ---: | --- |
| `v0` Naive | 朴素 Global Memory | 18.693 | 0.92 | 11.8% | REG=40, SMEM=0 B, LOCAL=0 |
| `v1` Smem Tiling | 32×32 Shared Memory 分块 | 14.686 | 1.17 | 15.0% | REG=37, SMEM=8,192 B, LOCAL=0 |
| `v2` Reg Tile + `float4` | 128×128×8，每线程 8×8 寄存器分块 + 128-bit 向量加载 | 2.340 | 7.34 | 94.2% | REG=128, SMEM=8,192 B, LOCAL=0 |
| `v3` Transposed BCF | 转置 `As[BK][BM+4]` Padding + `float4` LDS 消除 Bank Conflict | 2.113 | 8.13 | **104.3%** | REG=127, SMEM=8,320 B, LOCAL=0 |
| **`v4` Double Buffer** | 双缓冲预取（Global→Reg 与当前 K-tile FMA 流水重叠） | **1.844** | **9.32** | **119.5%** | REG=125, SMEM=16,640 B, LOCAL=0 |
| `cuBLAS FP32` | NVIDIA 官方参考基线 | 2.204 | 7.79 | 100.0% | — |
| **`v5` WMMA FP16 TC** | FP16 Tensor Core `wmma::mma_sync` 16×16×16 + 双缓冲 + Padding | **0.649** | **26.46** | **91.6%** | REG=126, SMEM=37,888 B, LOCAL=0 |
| `cuBLAS FP16 (TC)` | NVIDIA 官方 FP16 Tensor Core 基线 | 0.595 | 28.88 | 100.0% | — |

---

### 1.2 W4A16 INT4 Dequant GEMV vs FP16 `cuBLAS`（Qwen2.5-7B Decode 真实维度）

采用行主序打包 `[N, K/8]` `uint32`（8×INT4/uint32），每 Warp 负责 1 个输出通道，32 线程按 `uint4`（128-bit = 32 INT4 权重）100% 合并读取 512 字节缓存行；对齐 `group_size=128`（每 32 权重共享 1 组 FP16 `scale/zero`）；`scale/zero` 外提化简并结合 Warp Shuffle 零 Shared Memory 归约（`REG=46, SMEM=0 B, LOCAL=0`）：

| Qwen2.5-7B 线性层 | Decode Batch `M` | FP16 `cuBLAS` | **W4A16 CUDA (ours)** | 相对 FP16 加速 | W4A16 有效带宽 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `O-Proj [3584→3584]` | 1 | 148.5 µs | **46.1 µs** | **3.22×** | 148.4 GB/s (58.0%) |
| `O-Proj [3584→3584]` | 2 | 152.1 µs | **56.3 µs** | **2.70×** | 121.7 GB/s (47.5%) |
| `Gate/Up [3584→18944]` | 1 | 588.7 µs | **208.9 µs** | **2.82×** | **172.9 GB/s (67.5%)** |
| `Gate/Up [3584→18944]` | 2 | 651.3 µs | **223.2 µs** | **2.92×** | 162.0 GB/s (63.3%) |
| `Down [18944→3584]` | 1 | 588.8 µs | **209.9 µs** | **2.80×** | **172.0 GB/s (67.2%)** |
| `Down [18944→3584]` | 2 | 656.4 µs | **228.4 µs** | **2.87×** | 158.3 GB/s (61.9%) |

---

### 1.3 四方对比（`Eager` vs `torch.compile` vs `Triton` vs `CUDA C++`）与端到端 Decoder Layer 替换

![CUDA C++ vs Triton 四方对比与端到端 Decoder Layer 提速](results/cuda_vs_triton_4060.svg)

* **Fused Add + RMSNorm（`H=3584`, FP16，`float4` 向量化 + Warp Shuffle）**：
  * `M=1`：`Eager 32.8 µs` → `CUDA C++ 7.2 µs`（**4.57×**）；
  * `M=4096`：`Eager 2,667.5 µs` → `CUDA C++ 532.5 µs`（**5.01×**，有效显存带宽 **`220.6 GB/s` = 86.2% 硬件峰值**），与自研 Triton 版本（`529.4 µs`）几乎完全持平（`0.99×`）。
* **Single-Pass Online Softmax（Milakov & Gimelshein `(m, d)` 归约，`H=3584`, FP16）**：
  * `M=256 / 1024 / 4096` 相对 PyTorch `F.softmax` 分别实现 **1.76× / 1.53× / 1.39×** 加速，大 batch 有效带宽同样打到 **`220.6 GB/s`（86.2% 峰值）**。
* **端到端 Qwen2.5-7B 单层 Decoder Block 替换（`W4A16Linear` + CUDA `Fused Add+RMSNorm`）**：
  * 单层权重显存从 **`444.5 MiB → 118.1 MiB`（3.76× 压缩）**；
  * Decode `M=1` 单层耗时 **`1,967.6 µs → 621.1 µs`（3.17× 端到端加速）**，`M=2` 达到 **2.97× 加速**。

---

## 2. 目录结构

```
cuda_ops/
├── csrc/
│   ├── rmsnorm_softmax.cu    # float4 向量化 RMSNorm / Fused Add+RMSNorm / Online Softmax
│   ├── gemm.cu               # SGEMM v0->v4 阶梯优化 + FP16 Tensor Core WMMA HGEMM
│   ├── w4a16_gemv.cu         # uint4 合并访存 W4A16 INT4 Dequant GEMV (group_size=128)
│   └── bindings.cpp          # pybind11 / PyTorch C++ Extension 绑定
├── llm_cuda_ops/__init__.py  # Python API、INT4 打包/反量化、W4A16Linear Drop-in 模块
├── tests/test_cuda_ops.py    # 全部算子与 W4A16Linear 数值精度单元测试
├── benchmarks/
│   ├── bench_all.py          # 4 组基准压测 + SVG 图表生成
│   └── ncu_target.py         # Nsight Compute (ncu) 硬件计数器采集入口
├── results/                  # 实测 JSON 与 SVG 图表
└── setup.py                  # PyTorch CUDAExtension 构建脚本
```

---

## 3. 编译、测试与复现

```bash
cd cuda_ops

# 1) 编译 SM89 (RTX 4060 / Ada Lovelace) PyTorch C++ 扩展
MAX_JOBS=1 CUDA_HOME=/usr TORCH_CUDA_ARCH_LIST=8.9 python setup.py build_ext --inplace

# 2) 运行全部 CUDA 数值精度单元测试（5/5 OK）
PYTHONPATH=. python -m unittest tests/test_cuda_ops.py -v

# 3) 运行 4 组完整基准压测并生成 SVG 图表
PYTHONPATH=. python benchmarks/bench_all.py

# 4) 查看编译器寄存器 / Shared Memory 占用（零局部内存溢出）
cuobjdump -res-usage llm_cuda_ops/_C*.so

# 5) （可选）Nsight Compute 硬件计数器剖析
#    注：Windows+WSL2 需先在 NVIDIA 控制面板 -> 开发者 -> 管理 GPU 性能计数器中开启权限
PYTHONPATH=. ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum \
  --kernel-name regex:'sgemm|hgemm|w4a16|fused_add_rmsnorm' python benchmarks/ncu_target.py
```
