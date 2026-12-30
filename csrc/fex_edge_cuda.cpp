// fex_edge_cuda.cpp: CUDA binding of the edge contact (module fex_edge_cuda), as fex_edge_cpu.cpp; launches go to the current
// torch stream without synchronisation
#define FEX_TORCH_LIGHT
#include "fex_edge_bind.h"
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

namespace fexe {
void launch_edges(const Arrays& A, double dt, cudaStream_t st);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("step", [](std::vector<torch::Tensor> D, std::vector<torch::Tensor> I, std::vector<double> par, double dt) {
        fexe::launch_edges(fexe::arrays(D, I, par), dt, c10::cuda::getCurrentCUDAStream().stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
}
