from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="llm_cuda_ops",
    version="0.1.0",
    description="High-performance CUDA C++ LLM inference kernels (RMSNorm, Online Softmax, SGEMM/HGEMM, W4A16 GEMV)",
    packages=find_packages(),
    ext_modules=[
        CUDAExtension(
            name="llm_cuda_ops._C",
            sources=[
                "csrc/bindings.cpp",
                "csrc/rmsnorm_softmax.cu",
                "csrc/gemm.cu",
                "csrc/w4a16_gemv.cu",
            ],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": [
                    "-O3",
                    "-std=c++17",
                    "--use_fast_math",
                    "-lineinfo",
                    "-gencode=arch=compute_89,code=sm_89",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
