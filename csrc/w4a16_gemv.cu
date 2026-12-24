#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

namespace llm_cuda {

// ===========================================================================
// W4A16 Quantized GEMV for LLM Decode (M in {1, 2, 4}, group_size = 128)
//
// Computes: Y[M, N] = X[M, K] @ dequant(W_q[N, K/8], scales[N, K/G], zeros[N, K/G])^T
// where each uint32 packs 8 unsigned 4-bit integers (little-endian nibbles):
//   w_fp16 = (float(q4) - zero) * scale
//
// Key GPU optimizations:
//   1. Coalesced 128-bit `uint4` loads across 32 threads in a warp:
//      Each thread reads 4 uint32 = 32 INT4 weights per instruction, so 1 warp
//      processes 32 * 32 = 1024 INT4 weights per loop iteration with 100% coalesced
//      512-byte HBM transactions.
//   2. Exact group_size=128 alignment: all 32 weights inside a single `uint4` load
//      belong to the SAME quantization group -> only 1 (scale, zero) pair per 32 weights!
//   3. Register weight reuse across M=1..4 Decode batch tokens: weights are read from
//      HBM and dequantized ONCE, then dot-producted against all M cached input vectors.
//   4. Fast warp-shuffle (`__shfl_down_sync`) reduction with zero Shared Memory traffic.
// ===========================================================================

__device__ __forceinline__ float warp_reduce_sum_down(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// Fast 8-nibble unpack & dot product against 8 FP16 activations (stored in float4)
__device__ __forceinline__ float dot_u32_fp16x8(uint32_t packed, float4 x_f4, float scale, float neg_zero_scale) {
    const half2* xh = reinterpret_cast<const half2*>(&x_f4);
    float acc = 0.0f;

    // Unpack 4 pairs of 4-bit weights -> FMA with FP32 activations
    float2 x0 = __half22float2(xh[0]);
    float2 x1 = __half22float2(xh[1]);
    float2 x2 = __half22float2(xh[2]);
    float2 x3 = __half22float2(xh[3]);

    float q0 = static_cast<float>((packed >> 0) & 0xFu);
    float q1 = static_cast<float>((packed >> 4) & 0xFu);
    float q2 = static_cast<float>((packed >> 8) & 0xFu);
    float q3 = static_cast<float>((packed >> 12) & 0xFu);
    float q4 = static_cast<float>((packed >> 16) & 0xFu);
    float q5 = static_cast<float>((packed >> 20) & 0xFu);
    float q6 = static_cast<float>((packed >> 24) & 0xFu);
    float q7 = static_cast<float>((packed >> 28) & 0xFu);

    // Note: sum((q_i * scale + neg_zero_scale) * x_i) = scale * sum(q_i * x_i) + neg_zero_scale * sum(x_i)
    // Factoring scale & zero outside the 8 multiplies saves 14 FP32 ops per uint32!
    float qx = fmaf(q0, x0.x, fmaf(q1, x0.y, fmaf(q2, x1.x, fmaf(q3, x1.y,
               fmaf(q4, x2.x, fmaf(q5, x2.y, fmaf(q6, x3.x, q7 * x3.y)))))));
    float sx = (x0.x + x0.y) + (x1.x + x1.y) + (x2.x + x2.y) + (x3.x + x3.y);
    acc = fmaf(qx, scale, sx * neg_zero_scale);
    return acc;
}

template <int MAX_M, int WARPS_PER_BLOCK = 4>
__global__ void w4a16_gemv_vec4_kernel(
    const half* __restrict__ X,           // [M, K]
    const uint32_t* __restrict__ W_q,     // [N, K / 8]
    const half* __restrict__ scales,      // [N, K / group_size]
    const half* __restrict__ zeros,       // [N, K / group_size]
    half* __restrict__ Y,                 // [M, N]
    int M, int N, int K, int group_size) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (n >= N) return;

    const int k_packed = K >> 3;          // K / 8 uint32s per row
    const int k_vec4 = k_packed >> 2;     // K / 32 uint4s per row
    const int num_groups = K / group_size;

    const uint4* w_row = reinterpret_cast<const uint4*>(W_q + static_cast<size_t>(n) * k_packed);
    const half* s_row = scales + static_cast<size_t>(n) * num_groups;
    const half* z_row = zeros + static_cast<size_t>(n) * num_groups;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc[m] = 0.0f;
    }

    for (int idx = lane; idx < k_vec4; idx += 32) {
        // 128-bit coalesced load of 32 INT4 weights
        uint4 w4 = w_row[idx];
        const int k_base = idx << 5;      // idx * 32
        const int g = k_base / group_size;

        const float sc = __half2float(s_row[g]);
        const float zp = __half2float(z_row[g]);
        const float neg_zp_sc = -zp * sc;

#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4* x_row = reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * K + k_base);
                // 4 x 128-bit loads = 32 FP16 activations (hot in L1/L2 cache across all N rows!)
                float4 x0 = __ldg(&x_row[0]);
                float4 x1 = __ldg(&x_row[1]);
                float4 x2 = __ldg(&x_row[2]);
                float4 x3 = __ldg(&x_row[3]);

                acc[m] += dot_u32_fp16x8(w4.x, x0, sc, neg_zp_sc);
                acc[m] += dot_u32_fp16x8(w4.y, x1, sc, neg_zp_sc);
                acc[m] += dot_u32_fp16x8(w4.z, x2, sc, neg_zp_sc);
                acc[m] += dot_u32_fp16x8(w4.w, x3, sc, neg_zp_sc);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_reduce_sum_down(acc[m]);
            if (lane == 0) {
                Y[static_cast<size_t>(m) * N + n] = __float2half_rn(sum);
            }
        }
    }
}

torch::Tensor cuda_w4a16_gemv(
    torch::Tensor X,
    torch::Tensor W_q,
    torch::Tensor scales,
    torch::Tensor zeros,
    int group_size) {
    TORCH_CHECK(X.is_cuda() && W_q.is_cuda() && scales.is_cuda() && zeros.is_cuda(), "CUDA tensors required");
    TORCH_CHECK(X.scalar_type() == torch::kFloat16, "X must be FP16");
    TORCH_CHECK(W_q.scalar_type() == torch::kInt32, "W_q must be int32 (bit-packed uint32)");
    TORCH_CHECK(scales.scalar_type() == torch::kFloat16 && zeros.scalar_type() == torch::kFloat16, "scales/zeros must be FP16");

    auto X_c = X.contiguous();
    auto W_c = W_q.contiguous();
    auto s_c = scales.contiguous();
    auto z_c = zeros.contiguous();

    const int M = X_c.size(0);
    const int K = X_c.size(1);
    const int N = W_c.size(0);
    TORCH_CHECK(K % 32 == 0 && group_size % 32 == 0 && K % group_size == 0,
                "K and group_size must be multiples of 32");
    TORCH_CHECK(W_c.size(1) == K / 8, "W_q shape must be [N, K/8]");

    auto Y = torch::empty({M, N}, X_c.options());

    constexpr int WARPS_PER_BLOCK = 4;
    dim3 block(WARPS_PER_BLOCK * 32);
    dim3 grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);

    const half* x_ptr = reinterpret_cast<const half*>(X_c.data_ptr<at::Half>());
    const uint32_t* w_ptr = reinterpret_cast<const uint32_t*>(W_c.data_ptr<int32_t>());
    const half* s_ptr = reinterpret_cast<const half*>(s_c.data_ptr<at::Half>());
    const half* z_ptr = reinterpret_cast<const half*>(z_c.data_ptr<at::Half>());
    half* y_ptr = reinterpret_cast<half*>(Y.data_ptr<at::Half>());

    if (M == 1) {
        w4a16_gemv_vec4_kernel<1, WARPS_PER_BLOCK><<<grid, block>>>(x_ptr, w_ptr, s_ptr, z_ptr, y_ptr, M, N, K, group_size);
    } else if (M <= 4) {
        w4a16_gemv_vec4_kernel<4, WARPS_PER_BLOCK><<<grid, block>>>(x_ptr, w_ptr, s_ptr, z_ptr, y_ptr, M, N, K, group_size);
    } else if (M <= 8) {
        w4a16_gemv_vec4_kernel<8, WARPS_PER_BLOCK><<<grid, block>>>(x_ptr, w_ptr, s_ptr, z_ptr, y_ptr, M, N, K, group_size);
    } else {
        // Tile over M in chunks of 8
        for (int m0 = 0; m0 < M; m0 += 8) {
            int cur_m = std::min(8, M - m0);
            w4a16_gemv_vec4_kernel<8, WARPS_PER_BLOCK><<<grid, block>>>(
                x_ptr + static_cast<size_t>(m0) * K,
                w_ptr, s_ptr, z_ptr,
                y_ptr + static_cast<size_t>(m0) * N,
                cur_m, N, K, group_size);
        }
    }
    return Y;
}

}  // namespace llm_cuda
