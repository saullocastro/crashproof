// =======================================================================================
// fex_shell4fi_cuda.cpp: CUDA build of the fully integrated shell of fex_shell_fi.h, torch binding (host C++); the
// kernels are in fex_shell_fi_k.cu. Python class ShellBlock as in fex_shell4fi_cpu.cpp (isa: 'cuda', read
// only); launches go to the current torch stream (no synchronisation).
// =======================================================================================
#define FEX_TORCH_LIGHT
#include "fex_shell4fi_bind.h"
#include "fex_shell_fi_launch.h"
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

struct ShellBlock : fexs::FiBlockBase {
    int block_e = 64, block_n = 128;
    using fexs::FiBlockBase::FiBlockBase;
    void launch(const fexs::ShellArrays& S, double dt, double alpha, const double* dtv) {
        cudaStream_t st = c10::cuda::getCurrentCUDAStream().stream();
        fexs::launch_fi(P, S, F, dt, alpha, dtv, mat, block_e, st);
        fexs::launch_fi_gather(S, block_n, st);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor w, torch::Tensor fint,
                torch::Tensor mint, double dt, double alpha) {
        launch(with_nodes(X0, u, v, w, fint, mint), dt, alpha, nullptr);
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor w, torch::Tensor fint,
                    torch::Tensor mint, torch::Tensor dtv) {
        TORCH_CHECK(dtv.is_cuda(), "fex_shell4fi: dtv");
        fexb::check_table(dtv, A, nrow);
        launch(with_nodes(X0, u, v, w, fint, mint), 0., 0., dtv.data_ptr<double>());
    }
    void dt(torch::Tensor X0, torch::Tensor u) {
        cudaStream_t st = c10::cuda::getCurrentCUDAStream().stream();
        fexs::launch_fi_dt(P, with_nodes(X0, u, u, u, X0, X0), block_e, st);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

// Python module: class ShellBlock, as in fex_shell_cpu.cpp, with the state of the Gauss points
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<ShellBlock>(m, "ShellBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>, std::vector<torch::Tensor>>())
        .def("forces", &ShellBlock::forces)
        .def("forces_dev", &ShellBlock::forces_dev)
        .def("set_designs", &ShellBlock::set_designs)
        .def("set_viscosity", &ShellBlock::set_viscosity)
        .def("dt", &ShellBlock::dt)
        .def_property_readonly("isa", [](const ShellBlock&) { return "cuda"; })
        .def_readwrite("block_e", &ShellBlock::block_e)
        .def_readwrite("block_n", &ShellBlock::block_n);
}
