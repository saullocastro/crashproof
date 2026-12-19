// =======================================================================================
// fex_contact_cuda.cu: CUDA build of the TYPE25 contact kernels of fex_contact.h: a broad
// phase kernel and a narrow-phase / pair-force kernel per pass (one thread per secondary
// entity) and a gather kernel (one thread per model node, no atomics).
//
// A torch C++/CUDA extension (module fex_contact_cuda) built by
// crashproof/explicit/fused_contact.py: nvcc -O3 -std=c++17 -arch=sm_80 -lineinfo (+ -fmad=false
// with FEX_NOFMAD), TORCH_CUDA_ARCH_LIST 8.0 by default, cached in $FEX_BUILD_DIR/contact_cuda.
// Python class Type25Kernels as in fex_contact_cpu.cpp; launches go to the current torch
// stream (no synchronisation).
// =======================================================================================
#include "fex_contact_bind.h"
#include <c10/cuda/CUDAStream.h>

__global__ void k_broad(fexc::PassArrays A, fexc::NodeArrays N, fexc::Grid g, int mode, int32_t* cnt,
                        const int32_t* cptr, int32_t* cj) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < A.nsec) fexc::t25_broad(A, N, g, i, mode, cnt, cptr, cj);
}
__global__ void k_secondary(fexc::T25Params P, fexc::PassArrays A, fexc::NodeArrays N, double dt, double alpha,
                            double dtK) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < A.nsec) fexc::t25_secondary(P, A, N, i, dt, alpha, dtK);
}
__global__ void k_secondary_dev(fexc::T25Params P, fexc::PassArrays A, fexc::NodeArrays N, const double* dtv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < A.nsec) fexc::t25_secondary(P, A, N, i, dtv[0], dtv[1], dtv[2]);
}
__global__ void k_gather(fexc::GatherArrays G, fexc::PassSet S, fexc::NodeArrays N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < G.nn) fexc::t25_gather(G, S.p, N, n);
}

struct Type25Kernels : fexc::T25Base {
    int block_s = 64, block_n = 128;
    using fexc::T25Base::T25Base;
    void broad(int p, int mode, torch::Tensor X0, torch::Tensor u, torch::Tensor skeys, torch::Tensor sidx,
               torch::Tensor large, torch::Tensor cnt, torch::Tensor cptr, torch::Tensor cj, std::vector<double> lo,
               double h, std::vector<int64_t> dims, double margin, double slack) {
        TORCH_CHECK(p >= 0 && p < npass, "fex_contact: pass index");
        fexc::NodeArrays N = nodes(X0, u, X0, X0, X0, X0);
        fexc::Grid g = grid(skeys, sidx, large, lo, h, dims, margin, slack);
        const fexc::PassArrays A = S.p[p];
        if (A.nsec == 0) return;
        auto stream = c10::cuda::getCurrentCUDAStream();
        k_broad<<<(A.nsec + block_s - 1) / block_s, block_s, 0, stream>>>(
            A, N, g, mode, fexc::ptr_or_null<int32_t>(cnt), fexc::ptr_or_null<int32_t>(cptr),
            fexc::ptr_or_null<int32_t>(cj));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor mass, torch::Tensor f,
                torch::Tensor stifn, double dt, double alpha, double dtK) {
        check_ready();
        fexc::NodeArrays N = nodes(X0, u, v, mass, f, stifn);
        auto stream = c10::cuda::getCurrentCUDAStream();
        for (int p = 0; p < npass; p++) {
            const fexc::PassArrays& A = S.p[p];
            if (A.nsec == 0) continue;
            k_secondary<<<(A.nsec + block_s - 1) / block_s, block_s, 0, stream>>>(P, A, N, dt, alpha, dtK);
        }
        if (G.nn > 0) k_gather<<<(G.nn + block_n - 1) / block_n, block_n, 0, stream>>>(G, S, N);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    // forces with dtv = [dt, alpha, dtK] in device memory (device-time mode, CUDA graphs)
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor mass, torch::Tensor f,
                    torch::Tensor stifn, torch::Tensor dtv) {
        check_ready();
        TORCH_CHECK(dtv.numel() >= 3 && dtv.is_contiguous() && dtv.is_cuda(), "fex_contact: dtv");
        fexc::NodeArrays N = nodes(X0, u, v, mass, f, stifn);
        auto stream = c10::cuda::getCurrentCUDAStream();
        const double* d = dtv.data_ptr<double>();
        for (int p = 0; p < npass; p++) {
            const fexc::PassArrays& A = S.p[p];
            if (A.nsec == 0) continue;
            k_secondary_dev<<<(A.nsec + block_s - 1) / block_s, block_s, 0, stream>>>(P, A, N, d);
        }
        if (G.nn > 0) k_gather<<<(G.nn + block_n - 1) / block_n, block_n, 0, stream>>>(G, S, N);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<Type25Kernels>(m, "Type25Kernels", pybind11::module_local())
        .def(pybind11::init<std::vector<double>>())
        .def("add_pass", &Type25Kernels::add_pass)
        .def("set_xcap", &Type25Kernels::set_xcap)
        .def("set_candidates", &Type25Kernels::set_candidates)
        .def("set_gather", &Type25Kernels::set_gather)
        .def("broad", &Type25Kernels::broad)
        .def("forces", &Type25Kernels::forces)
        .def("forces_dev", &Type25Kernels::forces_dev)
        .def_readwrite("block_s", &Type25Kernels::block_s)
        .def_readwrite("block_n", &Type25Kernels::block_n);
}
