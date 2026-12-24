#include <torch/extension.h>

namespace llm_cuda {

torch::Tensor cuda_rmsnorm(torch::Tensor x, torch::Tensor weight, double eps);
std::tuple<torch::Tensor, torch::Tensor> cuda_fused_add_rmsnorm(
    torch::Tensor x, torch::Tensor residual, torch::Tensor weight, double eps);
torch::Tensor cuda_online_softmax(torch::Tensor x);

torch::Tensor cuda_sgemm(torch::Tensor A, torch::Tensor B, int version);
torch::Tensor cuda_hgemm_wmma(torch::Tensor A, torch::Tensor B);

torch::Tensor cuda_w4a16_gemv(
    torch::Tensor X,
    torch::Tensor W_q,
    torch::Tensor scales,
    torch::Tensor zeros,
    int group_size);

}  // namespace llm_cuda

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "High-performance CUDA C++ LLM inference kernels (RMSNorm, Online Softmax, SGEMM/HGEMM, W4A16 GEMV)";

    m.def("rmsnorm", &llm_cuda::cuda_rmsnorm, "Vectorized FP16 RMSNorm (CUDA)",
          py::arg("x"), py::arg("weight"), py::arg("eps") = 1e-6);
    m.def("fused_add_rmsnorm", &llm_cuda::cuda_fused_add_rmsnorm, "Vectorized FP16 Fused Add + RMSNorm (CUDA)",
          py::arg("x"), py::arg("residual"), py::arg("weight"), py::arg("eps") = 1e-6);
    m.def("online_softmax", &llm_cuda::cuda_online_softmax, "Single-pass Online Softmax (CUDA)",
          py::arg("x"));

    m.def("sgemm", &llm_cuda::cuda_sgemm, "Stepwise SGEMM v0..v4 (CUDA)",
          py::arg("A"), py::arg("B"), py::arg("version") = 4);
    m.def("hgemm_wmma", &llm_cuda::cuda_hgemm_wmma, "FP16 Tensor Core WMMA HGEMM (CUDA)",
          py::arg("A"), py::arg("B"));

    m.def("w4a16_gemv", &llm_cuda::cuda_w4a16_gemv, "W4A16 INT4 Dequant + GEMV for LLM Decode (CUDA)",
          py::arg("X"), py::arg("W_q"), py::arg("scales"), py::arg("zeros"), py::arg("group_size") = 128);
}
