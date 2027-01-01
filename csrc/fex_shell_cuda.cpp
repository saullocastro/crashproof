// =======================================================================================
// fex_shell_cuda.cpp: CUDA build of the shell block forces of fex_shell.h, torch binding.
//
// A torch C++/CUDA extension (module fex_shell_cuda) built by crashproof/ext_build.py from this file
// (host C++, light torch headers) and the kernel units fex_shell_k0.cu .. fex_shell_k5.cu, fex_shell_t*.cu (no torch
// headers, fex_shell_launch.h): nvcc -O3 -std=c++17 -arch=sm_80 -lineinfo (+ -fmad=false with
// FEX_NOFMAD), TORCH_CUDA_ARCH_LIST 8.0 by default, cached in $FEX_BUILD_DIR/shell_cuda. Python
// class ShellBlock as in fex_shell_cpu.cpp; launches go to the current torch stream (no
// synchronisation).
// =======================================================================================
#define FEX_TORCH_LIGHT
#include "fex_shell_bind.h"
#include "fex_shell_launch.h"
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

struct ShellBlock : fexs::ShellBlockBase {
    int block_e = 64, block_n = 128;
    using fexs::ShellBlockBase::ShellBlockBase;
    void launch(const fexs::ShellArrays& S, double dt, double alpha, const double* dtv) {
        cudaStream_t st = c10::cuda::getCurrentCUDAStream().stream();
        if (P.kind == 2) {
            if (lay == 5) fexs::launch_tri5(P, S, dt, alpha, dtv, block_e, st);
            else if (lay == 4) fexs::launch_tri4(P, S, dt, alpha, dtv, block_e, st);
            else if (lay == 2) fexs::launch_tri2(P, S, dt, alpha, dtv, block_e, st);
            else fexs::launch_tri0(P, S, dt, alpha, dtv, block_e, st);
        } else if (lay == 5) fexs::launch_shell5(P, S, dt, alpha, dtv, block_e, st);
        else if (lay == 4) fexs::launch_shell4(P, S, dt, alpha, dtv, block_e, st);
        else if (lay == 3) fexs::launch_shell3(P, S, dt, alpha, dtv, block_e, st);
        else if (lay == 2) fexs::launch_shell2(P, S, dt, alpha, dtv, block_e, st);
        else if (lay == 1) fexs::launch_shell1(P, S, dt, alpha, dtv, block_e, st);
        else fexs::launch_shell0(P, S, dt, alpha, dtv, block_e, st);
        fexs::launch_shell_gather(S, block_n, st);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor w, torch::Tensor fint,
                torch::Tensor mint, double dt, double alpha) {
        launch(with_nodes(X0, u, v, w, fint, mint), dt, alpha, nullptr);
    }
    // forces with dtv = [dt, alpha] in device memory (device-time mode, CUDA graphs)
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor w, torch::Tensor fint,
                    torch::Tensor mint, torch::Tensor dtv) {
        TORCH_CHECK(dtv.is_cuda(), "fex_shell: dtv");
        fexb::check_table(dtv, A, nrow);
        launch(with_nodes(X0, u, v, w, fint, mint), 0., 0., dtv.data_ptr<double>());
    }
    void dt(torch::Tensor X0, torch::Tensor u) {
        cudaStream_t st = c10::cuda::getCurrentCUDAStream().stream();
        if (P.kind == 2) fexs::launch_tri_dt(P, with_nodes(X0, u, u, u, X0, X0), block_e, st);
        else fexs::launch_shell_dt(P, with_nodes(X0, u, u, u, X0, X0), block_e, st);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

// Python module: class ShellBlock, as in fex_shell_cpu.cpp, with the CUDA block sizes block_e
// and block_n.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<ShellBlock>(m, "ShellBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &ShellBlock::forces)
        .def("forces_dev", &ShellBlock::forces_dev)
        .def("set_designs", &ShellBlock::set_designs)
        .def("set_viscosity", &ShellBlock::set_viscosity)
        .def("set_hourglass", &ShellBlock::set_hourglass)
        .def("dt", &ShellBlock::dt)
        .def_readwrite("block_e", &ShellBlock::block_e)
        .def_readwrite("block_n", &ShellBlock::block_n);
}
