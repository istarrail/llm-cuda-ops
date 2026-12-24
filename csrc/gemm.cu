#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <torch/extension.h>

namespace llm_cuda {

using namespace nvcuda;

// ===========================================================================
// SGEMM Stepwise Optimization: v0 (Naive) -> v4 (Double Buffer + Bank-Free)
// C[M, N] = A[M, K] @ B[K, N] (Row-major FP32)
// ===========================================================================

// v0: Naive Global Memory
__global__ void sgemm_v0_naive_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = acc;
    }
}

// v1: Shared Memory Tiling (32x32)
template <int TILE = 32>
__global__ void sgemm_v1_smem_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;

    for (int bk = 0; bk < K; bk += TILE) {
        As[threadIdx.y][threadIdx.x] = (row < M && (bk + threadIdx.x) < K) ? A[row * K + bk + threadIdx.x] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = ((bk + threadIdx.y) < K && col < N) ? B[(bk + threadIdx.y) * N + col] : 0.0f;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}

// v2: 2D Register Tiling (BM=128, BN=128, BK=8, TM=8, TN=8) + float4 Vectorized Load
__global__ void sgemm_v2_reg_vec4_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;  // 0..255
    const int bx = blockIdx.x * BN;
    const int by = blockIdx.y * BM;

    // 256 threads load 128x8 A (4 floats/thread) and 8x128 B (4 floats/thread)
    const int a_row = tid >> 1;          // 0..127
    const int a_col = (tid & 1) << 2;    // 0 or 4
    const int b_row = tid >> 5;          // 0..7
    const int b_col = (tid & 31) << 2;   // 0..124 step 4

    float reg_c[TM][TN] = {{0.0f}};
    float reg_a[TM];
    float reg_b[TN];

    for (int bk = 0; bk < K; bk += BK) {
        float4 a4 = reinterpret_cast<const float4*>(&A[(by + a_row) * K + bk + a_col])[0];
        As[a_row][a_col + 0] = a4.x;
        As[a_row][a_col + 1] = a4.y;
        As[a_row][a_col + 2] = a4.z;
        As[a_row][a_col + 3] = a4.w;

        reinterpret_cast<float4*>(&Bs[b_row][b_col])[0] =
            reinterpret_cast<const float4*>(&B[(bk + b_row) * N + bx + b_col])[0];
        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; ++k) {
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                reg_a[i] = As[threadIdx.y * TM + i][k];
            }
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                reg_b[j] = Bs[k][threadIdx.x * TN + j];
            }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    reg_c[i][j] += reg_a[i] * reg_b[j];
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        int c_row = by + threadIdx.y * TM + i;
        int c_col = bx + threadIdx.x * TN;
        reinterpret_cast<float4*>(&C[c_row * N + c_col])[0] =
            make_float4(reg_c[i][0], reg_c[i][1], reg_c[i][2], reg_c[i][3]);
        reinterpret_cast<float4*>(&C[c_row * N + c_col + 4])[0] =
            make_float4(reg_c[i][4], reg_c[i][5], reg_c[i][6], reg_c[i][7]);
    }
}

// v3: Transposed As[BK][BM+4] + float4 Shared Loads (Zero Bank Conflict)
__global__ void sgemm_v3_bcf_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
    __shared__ float As[BK][BM + 4];  // Transposed + 4-float padding eliminates bank conflicts
    __shared__ float Bs[BK][BN];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int bx = blockIdx.x * BN;
    const int by = blockIdx.y * BM;

    const int a_row = tid >> 1;
    const int a_col = (tid & 1) << 2;
    const int b_row = tid >> 5;
    const int b_col = (tid & 31) << 2;

    float reg_c[TM][TN] = {{0.0f}};
    float reg_a[TM];
    float reg_b[TN];

    // Stride-split thread tile (4 + 4 separated by 64) for clean 128-bit LDS without bank conflicts
    const int ty = threadIdx.y;  // 0..15
    const int tx = threadIdx.x;  // 0..15

    for (int bk = 0; bk < K; bk += BK) {
        float4 a4 = reinterpret_cast<const float4*>(&A[(by + a_row) * K + bk + a_col])[0];
        As[a_col + 0][a_row] = a4.x;
        As[a_col + 1][a_row] = a4.y;
        As[a_col + 2][a_row] = a4.z;
        As[a_col + 3][a_row] = a4.w;

        reinterpret_cast<float4*>(&Bs[b_row][b_col])[0] =
            reinterpret_cast<const float4*>(&B[(bk + b_row) * N + bx + b_col])[0];
        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; ++k) {
            reinterpret_cast<float4*>(&reg_a[0])[0] = reinterpret_cast<const float4*>(&As[k][ty * 4])[0];
            reinterpret_cast<float4*>(&reg_a[4])[0] = reinterpret_cast<const float4*>(&As[k][ty * 4 + 64])[0];
            reinterpret_cast<float4*>(&reg_b[0])[0] = reinterpret_cast<const float4*>(&Bs[k][tx * 4])[0];
            reinterpret_cast<float4*>(&reg_b[4])[0] = reinterpret_cast<const float4*>(&Bs[k][tx * 4 + 64])[0];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    reg_c[i][j] += reg_a[i] * reg_b[j];
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r0 = by + ty * 4 + i;
        int r1 = r0 + 64;
        int c0 = bx + tx * 4;
        int c1 = c0 + 64;
        reinterpret_cast<float4*>(&C[r0 * N + c0])[0] = make_float4(reg_c[i][0], reg_c[i][1], reg_c[i][2], reg_c[i][3]);
        reinterpret_cast<float4*>(&C[r0 * N + c1])[0] = make_float4(reg_c[i][4], reg_c[i][5], reg_c[i][6], reg_c[i][7]);
        reinterpret_cast<float4*>(&C[r1 * N + c0])[0] = make_float4(reg_c[i + 4][0], reg_c[i + 4][1], reg_c[i + 4][2], reg_c[i + 4][3]);
        reinterpret_cast<float4*>(&C[r1 * N + c1])[0] = make_float4(reg_c[i + 4][4], reg_c[i + 4][5], reg_c[i + 4][6], reg_c[i + 4][7]);
    }
}

// v4: Double Buffering (Prefetch next K-tile to registers while computing current K-tile)
__global__ void sgemm_v4_double_buf_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
    __shared__ float As[2][BK][BM + 4];
    __shared__ float Bs[2][BK][BN];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int bx = blockIdx.x * BN;
    const int by = blockIdx.y * BM;
    const int ty = threadIdx.y;
    const int tx = threadIdx.x;

    const int a_row = tid >> 1;
    const int a_col = (tid & 1) << 2;
    const int b_row = tid >> 5;
    const int b_col = (tid & 31) << 2;

    float reg_c[TM][TN] = {{0.0f}};
    float reg_a[2][TM];
    float reg_b[2][TN];

    // Prologue: load first tile (bk=0) into buffer 0
    {
        float4 a4 = reinterpret_cast<const float4*>(&A[(by + a_row) * K + a_col])[0];
        As[0][a_col + 0][a_row] = a4.x;
        As[0][a_col + 1][a_row] = a4.y;
        As[0][a_col + 2][a_row] = a4.z;
        As[0][a_col + 3][a_row] = a4.w;
        reinterpret_cast<float4*>(&Bs[0][b_row][b_col])[0] =
            reinterpret_cast<const float4*>(&B[b_row * N + bx + b_col])[0];
    }
    __syncthreads();

    int write_stage = 1;
    for (int bk = BK; bk <= K; bk += BK) {
        int read_stage = write_stage ^ 1;
        float4 next_a4, next_b4;
        if (bk < K) {
            next_a4 = reinterpret_cast<const float4*>(&A[(by + a_row) * K + bk + a_col])[0];
            next_b4 = reinterpret_cast<const float4*>(&B[(bk + b_row) * N + bx + b_col])[0];
        }

        // Prefetch k=0 into register bank 0
        reinterpret_cast<float4*>(&reg_a[0][0])[0] = reinterpret_cast<const float4*>(&As[read_stage][0][ty * 4])[0];
        reinterpret_cast<float4*>(&reg_a[0][4])[0] = reinterpret_cast<const float4*>(&As[read_stage][0][ty * 4 + 64])[0];
        reinterpret_cast<float4*>(&reg_b[0][0])[0] = reinterpret_cast<const float4*>(&Bs[read_stage][0][tx * 4])[0];
        reinterpret_cast<float4*>(&reg_b[0][4])[0] = reinterpret_cast<const float4*>(&Bs[read_stage][0][tx * 4 + 64])[0];

#pragma unroll
        for (int k = 0; k < BK; ++k) {
            int cur = k & 1;
            int nxt = cur ^ 1;
            if (k + 1 < BK) {
                reinterpret_cast<float4*>(&reg_a[nxt][0])[0] = reinterpret_cast<const float4*>(&As[read_stage][k + 1][ty * 4])[0];
                reinterpret_cast<float4*>(&reg_a[nxt][4])[0] = reinterpret_cast<const float4*>(&As[read_stage][k + 1][ty * 4 + 64])[0];
                reinterpret_cast<float4*>(&reg_b[nxt][0])[0] = reinterpret_cast<const float4*>(&Bs[read_stage][k + 1][tx * 4])[0];
                reinterpret_cast<float4*>(&reg_b[nxt][4])[0] = reinterpret_cast<const float4*>(&Bs[read_stage][k + 1][tx * 4 + 64])[0];
            }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    reg_c[i][j] += reg_a[cur][i] * reg_b[cur][j];
                }
            }
        }

        if (bk < K) {
            As[write_stage][a_col + 0][a_row] = next_a4.x;
            As[write_stage][a_col + 1][a_row] = next_a4.y;
            As[write_stage][a_col + 2][a_row] = next_a4.z;
            As[write_stage][a_col + 3][a_row] = next_a4.w;
            reinterpret_cast<float4*>(&Bs[write_stage][b_row][b_col])[0] = next_b4;
            __syncthreads();
            write_stage ^= 1;
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r0 = by + ty * 4 + i;
        int r1 = r0 + 64;
        int c0 = bx + tx * 4;
        int c1 = c0 + 64;
        reinterpret_cast<float4*>(&C[r0 * N + c0])[0] = make_float4(reg_c[i][0], reg_c[i][1], reg_c[i][2], reg_c[i][3]);
        reinterpret_cast<float4*>(&C[r0 * N + c1])[0] = make_float4(reg_c[i][4], reg_c[i][5], reg_c[i][6], reg_c[i][7]);
        reinterpret_cast<float4*>(&C[r1 * N + c0])[0] = make_float4(reg_c[i + 4][0], reg_c[i + 4][1], reg_c[i + 4][2], reg_c[i + 4][3]);
        reinterpret_cast<float4*>(&C[r1 * N + c1])[0] = make_float4(reg_c[i + 4][4], reg_c[i + 4][5], reg_c[i + 4][6], reg_c[i + 4][7]);
    }
}

// ===========================================================================
// v5: FP16 Tensor Core WMMA HGEMM (BM=128, BN=128, BK=32, 8 warps = 256 threads)
// Double-buffered smem with 8-half padding (bank-conflict-free) & register FP32->FP16 cast
// ===========================================================================
__global__ void hgemm_v5_wmma_kernel(
    const half* __restrict__ A,
    const half* __restrict__ B,
    half* __restrict__ C,
    int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 32;
    constexpr int APAD = 8, BPAD = 8;
    __shared__ half As[2][BM][BK + APAD];
    __shared__ half Bs[2][BK][BN + BPAD];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int warp_row = (wid >> 1) * 32;
    const int warp_col = (wid & 1) * 64;
    const int bx = blockIdx.x * BN;
    const int by = blockIdx.y * BM;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wmma::fill_fragment(acc[i][j], 0.0f);
        }
    }

    // Prologue: load bk=0 to stage 0
#pragma unroll
    for (int step = 0; step < 2; ++step) {
        int idx = tid + step * 256;
        int ar = idx >> 2, ac = (idx & 3) << 3;
        int br = idx >> 4, bc = (idx & 15) << 3;
        reinterpret_cast<float4*>(&As[0][ar][ac])[0] =
            reinterpret_cast<const float4*>(&A[(by + ar) * K + ac])[0];
        reinterpret_cast<float4*>(&Bs[0][br][bc])[0] =
            reinterpret_cast<const float4*>(&B[br * N + bx + bc])[0];
    }
    __syncthreads();

    int write_stage = 1;
    for (int bk = BK; bk <= K; bk += BK) {
        int read_stage = write_stage ^ 1;
        float4 na0, na1, nb0, nb1;
        if (bk < K) {
            int idx0 = tid, idx1 = tid + 256;
            na0 = reinterpret_cast<const float4*>(&A[(by + (idx0 >> 2)) * K + bk + ((idx0 & 3) << 3)])[0];
            na1 = reinterpret_cast<const float4*>(&A[(by + (idx1 >> 2)) * K + bk + ((idx1 & 3) << 3)])[0];
            nb0 = reinterpret_cast<const float4*>(&B[(bk + (idx0 >> 4)) * N + bx + ((idx0 & 15) << 3)])[0];
            nb1 = reinterpret_cast<const float4*>(&B[(bk + (idx1 >> 4)) * N + bx + ((idx1 & 15) << 3)])[0];
        }

#pragma unroll
        for (int k = 0; k < BK; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> frag_a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> frag_b[4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                wmma::load_matrix_sync(frag_a[i], &As[read_stage][warp_row + i * 16][k], BK + APAD);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                wmma::load_matrix_sync(frag_b[j], &Bs[read_stage][k][warp_col + j * 16], BN + BPAD);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wmma::mma_sync(acc[i][j], frag_a[i], frag_b[j], acc[i][j]);
                }
            }
        }

        if (bk < K) {
            int idx0 = tid, idx1 = tid + 256;
            reinterpret_cast<float4*>(&As[write_stage][idx0 >> 2][(idx0 & 3) << 3])[0] = na0;
            reinterpret_cast<float4*>(&As[write_stage][idx1 >> 2][(idx1 & 3) << 3])[0] = na1;
            reinterpret_cast<float4*>(&Bs[write_stage][idx0 >> 4][(idx0 & 15) << 3])[0] = nb0;
            reinterpret_cast<float4*>(&Bs[write_stage][idx1 >> 4][(idx1 & 15) << 3])[0] = nb1;
            __syncthreads();
            write_stage ^= 1;
        }
    }

    // Cast FP32 accumulator fragment -> FP16 fragment in registers and store directly to C
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, half> out_frag;
#pragma unroll
            for (int t = 0; t < acc[i][j].num_elements; ++t) {
                out_frag.x[t] = __float2half_rn(acc[i][j].x[t]);
            }
            wmma::store_matrix_sync(
                &C[(by + warp_row + i * 16) * N + bx + warp_col + j * 16],
                out_frag,
                N,
                wmma::mem_row_major);
        }
    }
}

torch::Tensor cuda_sgemm(torch::Tensor A, torch::Tensor B, int version) {
    TORCH_CHECK(A.is_cuda() && B.is_cuda() && A.scalar_type() == torch::kFloat32 && B.scalar_type() == torch::kFloat32,
                "SGEMM requires FP32 CUDA tensors");
    auto A_c = A.contiguous();
    auto B_c = B.contiguous();
    const int M = A_c.size(0), K = A_c.size(1), N = B_c.size(1);
    TORCH_CHECK(B_c.size(0) == K, "Inner dimensions must match");
    auto C = torch::empty({M, N}, A_c.options());

    if (version == 0) {
        dim3 block(32, 32);
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        sgemm_v0_naive_kernel<<<grid, block>>>(A_c.data_ptr<float>(), B_c.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
    } else if (version == 1) {
        dim3 block(32, 32);
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        sgemm_v1_smem_kernel<32><<<grid, block>>>(A_c.data_ptr<float>(), B_c.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
    } else {
        TORCH_CHECK(M % 128 == 0 && N % 128 == 0 && K % 8 == 0, "v2-v4 require M,N % 128 == 0 and K % 8 == 0");
        dim3 block(16, 16);
        dim3 grid(N / 128, M / 128);
        if (version == 2) {
            sgemm_v2_reg_vec4_kernel<<<grid, block>>>(A_c.data_ptr<float>(), B_c.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
        } else if (version == 3) {
            sgemm_v3_bcf_kernel<<<grid, block>>>(A_c.data_ptr<float>(), B_c.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
        } else {
            sgemm_v4_double_buf_kernel<<<grid, block>>>(A_c.data_ptr<float>(), B_c.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
        }
    }
    return C;
}

torch::Tensor cuda_hgemm_wmma(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.is_cuda() && B.is_cuda() && A.scalar_type() == torch::kFloat16 && B.scalar_type() == torch::kFloat16,
                "HGEMM WMMA requires FP16 CUDA tensors");
    auto A_c = A.contiguous();
    auto B_c = B.contiguous();
    const int M = A_c.size(0), K = A_c.size(1), N = B_c.size(1);
    TORCH_CHECK(B_c.size(0) == K, "Inner dimensions must match");
    TORCH_CHECK(M % 128 == 0 && N % 128 == 0 && K % 32 == 0, "HGEMM WMMA requires M,N % 128 == 0 and K % 32 == 0");
    auto C = torch::empty({M, N}, A_c.options());

    dim3 block(256);
    dim3 grid(N / 128, M / 128);
    hgemm_v5_wmma_kernel<<<grid, block>>>(
        reinterpret_cast<const half*>(A_c.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(B_c.data_ptr<at::Half>()),
        reinterpret_cast<half*>(C.data_ptr<at::Half>()),
        M, N, K);
    return C;
}

}  // namespace llm_cuda
