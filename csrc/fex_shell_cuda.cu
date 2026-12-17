// =======================================================================================
// fex_shell_cuda.cu: CUDA build of the shell block forces of fex_shell.h: an element kernel
// (one thread per element) and a gather kernel (one thread per block node, no atomics).
//
// A torch C++/CUDA extension (module fex_shell_cuda) built by
// crashproof/explicit/fused_shell.py: nvcc -O3 -std=c++17 -arch=sm_80 -lineinfo (+ -fmad=false
// with FEX_NOFMAD), TORCH_CUDA_ARCH_LIST 8.0 by default, cached in $FEX_BUILD_DIR/shell_cuda.
// Python class ShellBlock as in fex_shell_cpu.cpp; launches go to the current torch stream
// (no synchronisation).
// =======================================================================================
#include "fex_shell_bind.h"
#include <c10/cuda/CUDAStream.h>

// kernel parameter block (ShellParams, ShellArrays, two doubles) within the 4 KB limit of the
// kernel arguments (3496 bytes with MAXN = 32, MAXPLY = 4 and the PlyDamage settings)
static_assert(sizeof(fexs::ShellParams) + sizeof(fexs::ShellArrays) + 2 * sizeof(double) <= 4096,
              "fex_shell: kernel parameters above 4 KB");

// LAY: layered section (a separate instantiation, so the register use of the other
// materials does not change)
template <bool LAY>
__global__ void k_shell(fexs::ShellParams P, fexs::ShellArrays S, double dt, double alpha) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexs::shell_element<LAY>(P, S, e, dt, alpha);
}
template <bool LAY>
__global__ void k_shell_dev(fexs::ShellParams P, fexs::ShellArrays S, const double* dtv) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexs::shell_element<LAY>(P, S, e, dtv[0], dtv[1]);
}
__global__ void k_gather(fexs::ShellArrays S) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < S.nb) fexs::gather_node(S, j);
}
__global__ void k_dt(fexs::ShellParams P, fexs::ShellArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexs::shell_dt(P, S, e);
}

struct ShellBlock : fexs::ShellBlockBase {
    int block_e = 64, block_n = 128;
    using fexs::ShellBlockBase::ShellBlockBase;
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor w, torch::Tensor fint,
                torch::Tensor mint, double dt, double alpha) {
        fexs::ShellArrays S = with_nodes(X0, u, v, w, fint, mint);
        auto stream = c10::cuda::getCurrentCUDAStream();
        int ge = (P.ne + block_e - 1) / block_e, gn = (S.nb + block_n - 1) / block_n;
        if (P.m.type == 2) k_shell<true><<<ge, block_e, 0, stream>>>(P, S, dt, alpha);
        else k_shell<false><<<ge, block_e, 0, stream>>>(P, S, dt, alpha);
        if (gn > 0) k_gather<<<gn, block_n, 0, stream>>>(S);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    // forces with dtv = [dt, alpha] in device memory (device-time mode, CUDA graphs)
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor w, torch::Tensor fint,
                    torch::Tensor mint, torch::Tensor dtv) {
        TORCH_CHECK(dtv.numel() >= 2 && dtv.is_contiguous() && dtv.is_cuda(), "fex_shell: dtv");
        fexs::ShellArrays S = with_nodes(X0, u, v, w, fint, mint);
        auto stream = c10::cuda::getCurrentCUDAStream();
        int ge = (P.ne + block_e - 1) / block_e, gn = (S.nb + block_n - 1) / block_n;
        if (P.m.type == 2) k_shell_dev<true><<<ge, block_e, 0, stream>>>(P, S, dtv.data_ptr<double>());
        else k_shell_dev<false><<<ge, block_e, 0, stream>>>(P, S, dtv.data_ptr<double>());
        if (gn > 0) k_gather<<<gn, block_n, 0, stream>>>(S);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void dt(torch::Tensor X0, torch::Tensor u) {
        fexs::ShellArrays S = with_nodes(X0, u, u, u, X0, X0);
        auto stream = c10::cuda::getCurrentCUDAStream();
        int ge = (P.ne + block_e - 1) / block_e;
        k_dt<<<ge, block_e, 0, stream>>>(P, S);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<ShellBlock>(m, "ShellBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &ShellBlock::forces)
        .def("forces_dev", &ShellBlock::forces_dev)
        .def("dt", &ShellBlock::dt)
        .def_readwrite("block_e", &ShellBlock::block_e)
        .def_readwrite("block_n", &ShellBlock::block_n);
}
