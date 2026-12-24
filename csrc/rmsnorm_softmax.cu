#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cmath>

namespace llm_cuda {

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    int num_warps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < num_warps) ? shared[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

// ---------------------------------------------------------------------------
// 1) Vectorized Fused RMSNorm (FP16, float4 = 8 halfs per 128-bit load/store)
// ---------------------------------------------------------------------------
__global__ void rmsnorm_fp16_vec8_kernel(
    const half* __restrict__ x,
    const half* __restrict__ weight,
    half* __restrict__ y,
    int N,
    float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int vec_n = N >> 3;  // N / 8

    const float4* x_vec = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * N);
    const float4* w_vec = reinterpret_cast<const float4*>(weight);
    float4* y_vec = reinterpret_cast<float4*>(y + static_cast<size_t>(row) * N);

    // Keep up to 4 float4 chunks per thread in registers when N <= 8192 (eliminates 2nd global load!)
    float4 reg_x[4];
    int reg_count = 0;
    float local_sq = 0.0f;

    for (int i = tid; i < vec_n; i += blockDim.x) {
        float4 v = x_vec[i];
        if (reg_count < 4) {
            reg_x[reg_count++] = v;
        }
        const half2* h2 = reinterpret_cast<const half2*>(&v);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __half22float2(h2[k]);
            local_sq += f.x * f.x + f.y * f.y;
        }
    }

    __shared__ float s_rstd;
    float total_sq = block_reduce_sum(local_sq);
    if (tid == 0) {
        s_rstd = rsqrtf(total_sq / static_cast<float>(N) + eps);
    }
    __syncthreads();
    const float rstd = s_rstd;

    int idx = 0;
    for (int i = tid; i < vec_n; i += blockDim.x) {
        float4 xv = (idx < reg_count) ? reg_x[idx++] : x_vec[i];
        float4 wv = w_vec[i];
        float4 yv;
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        half2* yh = reinterpret_cast<half2*>(&yv);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 xf = __half22float2(xh[k]);
            float2 wf = __half22float2(wh[k]);
            float2 yf = make_float2(xf.x * rstd * wf.x, xf.y * rstd * wf.y);
            yh[k] = __float22half2_rn(yf);
        }
        y_vec[i] = yv;
    }
}

// ---------------------------------------------------------------------------
// 2) Vectorized Fused Residual-Add + RMSNorm (FP16, single global pass)
// ---------------------------------------------------------------------------
__global__ void fused_add_rmsnorm_fp16_vec8_kernel(
    const half* __restrict__ x,
    const half* __restrict__ residual,
    const half* __restrict__ weight,
    half* __restrict__ y,
    half* __restrict__ residual_out,
    int N,
    float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int vec_n = N >> 3;

    const float4* x_vec = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * N);
    const float4* r_vec = reinterpret_cast<const float4*>(residual + static_cast<size_t>(row) * N);
    const float4* w_vec = reinterpret_cast<const float4*>(weight);
    float4* y_vec = reinterpret_cast<float4*>(y + static_cast<size_t>(row) * N);
    float4* rout_vec = reinterpret_cast<float4*>(residual_out + static_cast<size_t>(row) * N);

    float4 reg_h[4];
    int reg_count = 0;
    float local_sq = 0.0f;

    for (int i = tid; i < vec_n; i += blockDim.x) {
        float4 xv = x_vec[i];
        float4 rv = r_vec[i];
        float4 hv;
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        const half2* rh = reinterpret_cast<const half2*>(&rv);
        half2* hh = reinterpret_cast<half2*>(&hv);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 xf = __half22float2(xh[k]);
            float2 rf = __half22float2(rh[k]);
            float2 hf = make_float2(xf.x + rf.x, xf.y + rf.y);
            local_sq += hf.x * hf.x + hf.y * hf.y;
            hh[k] = __float22half2_rn(hf);
        }
        rout_vec[i] = hv;
        if (reg_count < 4) {
            reg_h[reg_count++] = hv;
        }
    }

    __shared__ float s_rstd;
    float total_sq = block_reduce_sum(local_sq);
    if (tid == 0) {
        s_rstd = rsqrtf(total_sq / static_cast<float>(N) + eps);
    }
    __syncthreads();
    const float rstd = s_rstd;

    int idx = 0;
    for (int i = tid; i < vec_n; i += blockDim.x) {
        float4 hv = (idx < reg_count) ? reg_h[idx++] : rout_vec[i];
        float4 wv = w_vec[i];
        float4 yv;
        const half2* hh = reinterpret_cast<const half2*>(&hv);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        half2* yh = reinterpret_cast<half2*>(&yv);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 hf = __half22float2(hh[k]);
            float2 wf = __half22float2(wh[k]);
            float2 yf = make_float2(hf.x * rstd * wf.x, hf.y * rstd * wf.y);
            yh[k] = __float22half2_rn(yf);
        }
        y_vec[i] = yv;
    }
}

// ---------------------------------------------------------------------------
// 3) Online Softmax (Milakov & Gimelshein single-pass max+sum reduction)
// ---------------------------------------------------------------------------
struct MD {
    float m;
    float d;
};

__device__ __forceinline__ MD md_combine(MD a, MD b) {
    if (a.d == 0.0f) return b;
    if (b.d == 0.0f) return a;
    float m = fmaxf(a.m, b.m);
    float d = a.d * __expf(a.m - m) + b.d * __expf(b.m - m);
    return {m, d};
}

__device__ __forceinline__ MD warp_reduce_md(MD val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        MD other;
        other.m = __shfl_xor_sync(0xffffffff, val.m, offset);
        other.d = __shfl_xor_sync(0xffffffff, val.d, offset);
        val = md_combine(val, other);
    }
    return val;
}

__global__ void online_softmax_fp16_kernel(
    const half* __restrict__ x,
    half* __restrict__ y,
    int N) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const half* x_row = x + static_cast<size_t>(row) * N;
    half* y_row = y + static_cast<size_t>(row) * N;

    MD local = {-INFINITY, 0.0f};
    const int vec_n = N >> 3;
    if ((N & 7) == 0) {
        const float4* xv = reinterpret_cast<const float4*>(x_row);
        for (int i = tid; i < vec_n; i += blockDim.x) {
            float4 v = xv[i];
            const half2* h2 = reinterpret_cast<const half2*>(&v);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __half22float2(h2[k]);
                local = md_combine(local, {f.x, 1.0f});
                local = md_combine(local, {f.y, 1.0f});
            }
        }
    } else {
        for (int i = tid; i < N; i += blockDim.x) {
            float v = __half2float(x_row[i]);
            local = md_combine(local, {v, 1.0f});
        }
    }

    __shared__ float s_m[32];
    __shared__ float s_d[32];
    int lane = tid & 31;
    int wid = tid >> 5;
    local = warp_reduce_md(local);
    if (lane == 0) {
        s_m[wid] = local.m;
        s_d[wid] = local.d;
    }
    __syncthreads();

    int num_warps = (blockDim.x + 31) >> 5;
    MD block_md = (tid < num_warps) ? MD{s_m[lane], s_d[lane]} : MD{-INFINITY, 0.0f};
    if (wid == 0) {
        block_md = warp_reduce_md(block_md);
        if (lane == 0) {
            s_m[0] = block_md.m;
            s_d[0] = 1.0f / block_md.d;
        }
    }
    __syncthreads();

    const float row_max = s_m[0];
    const float inv_sum = s_d[0];

    if ((N & 7) == 0) {
        const float4* xv = reinterpret_cast<const float4*>(x_row);
        float4* yv = reinterpret_cast<float4*>(y_row);
        for (int i = tid; i < vec_n; i += blockDim.x) {
            float4 v = xv[i];
            float4 out;
            const half2* xh = reinterpret_cast<const half2*>(&v);
            half2* yh = reinterpret_cast<half2*>(&out);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __half22float2(xh[k]);
                float2 o = make_float2(__expf(f.x - row_max) * inv_sum, __expf(f.y - row_max) * inv_sum);
                yh[k] = __float22half2_rn(o);
            }
            yv[i] = out;
        }
    } else {
        for (int i = tid; i < N; i += blockDim.x) {
            float v = __half2float(x_row[i]);
            y_row[i] = __float2half_rn(__expf(v - row_max) * inv_sum);
        }
    }
}

torch::Tensor cuda_rmsnorm(torch::Tensor x, torch::Tensor weight, double eps) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat16 && weight.scalar_type() == torch::kFloat16, "FP16 required");
    auto x_c = x.contiguous();
    auto w_c = weight.contiguous();
    const int N = x_c.size(-1);
    TORCH_CHECK(N % 8 == 0, "Hidden size N must be divisible by 8");
    const int M = x_c.numel() / N;
    auto y = torch::empty_like(x_c);

    int threads = (N / 8 <= 256) ? 256 : 512;
    rmsnorm_fp16_vec8_kernel<<<M, threads>>>(
        reinterpret_cast<const half*>(x_c.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(w_c.data_ptr<at::Half>()),
        reinterpret_cast<half*>(y.data_ptr<at::Half>()),
        N,
        static_cast<float>(eps));
    return y;
}

std::tuple<torch::Tensor, torch::Tensor> cuda_fused_add_rmsnorm(
    torch::Tensor x, torch::Tensor residual, torch::Tensor weight, double eps) {
    TORCH_CHECK(x.is_cuda() && residual.is_cuda() && weight.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat16, "FP16 required");
    auto x_c = x.contiguous();
    auto r_c = residual.contiguous();
    auto w_c = weight.contiguous();
    const int N = x_c.size(-1);
    TORCH_CHECK(N % 8 == 0, "Hidden size N must be divisible by 8");
    const int M = x_c.numel() / N;
    auto y = torch::empty_like(x_c);
    auto r_out = torch::empty_like(r_c);

    int threads = (N / 8 <= 256) ? 256 : 512;
    fused_add_rmsnorm_fp16_vec8_kernel<<<M, threads>>>(
        reinterpret_cast<const half*>(x_c.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(r_c.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(w_c.data_ptr<at::Half>()),
        reinterpret_cast<half*>(y.data_ptr<at::Half>()),
        reinterpret_cast<half*>(r_out.data_ptr<at::Half>()),
        N,
        static_cast<float>(eps));
    return {y, r_out};
}

torch::Tensor cuda_online_softmax(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat16, "FP16 CUDA tensor required");
    auto x_c = x.contiguous();
    const int N = x_c.size(-1);
    const int M = x_c.numel() / N;
    auto y = torch::empty_like(x_c);
    int threads = 256;
    online_softmax_fp16_kernel<<<M, threads>>>(
        reinterpret_cast<const half*>(x_c.data_ptr<at::Half>()),
        reinterpret_cast<half*>(y.data_ptr<at::Half>()),
        N);
    return y;
}

}  // namespace llm_cuda
