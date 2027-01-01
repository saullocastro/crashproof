// fex_edge_cuda.cpp: CUDA binding of the edge contact (module fex_edge_cuda), as fex_edge_cpu.cpp; launches go to the current
// torch stream without synchronisation
#define FEX_TORCH_LIGHT
#include "fex_edge_bind.h"
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

namespace fexe {
void launch_edges(const Arrays& A, double dt, const double* dtv, const int32_t* count, cudaStream_t st);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("step", [](std::vector<torch::Tensor> D, std::vector<torch::Tensor> I, std::vector<double> par, double dt) {
        fexe::launch_edges(fexe::arrays(D, I, par), dt, nullptr, nullptr, c10::cuda::getCurrentCUDAStream().stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
    // the same with the increment dtv (1,) and the number of pairs count (1,) in device memory (device-time mode, CUDA graphs)
    m.def("step_dev", [](std::vector<torch::Tensor> D, std::vector<torch::Tensor> I, std::vector<double> par, torch::Tensor dtv, torch::Tensor count) {
        const fexe::Arrays A = fexe::arrays(D, I, par);
        fexe::check_dev(dtv, count);
        TORCH_CHECK(dtv.is_cuda() && count.is_cuda(), "fex_edge: dtv, count");
        fexe::launch_edges(A, 0., dtv.data_ptr<double>(), count.data_ptr<int32_t>(), c10::cuda::getCurrentCUDAStream().stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
}
