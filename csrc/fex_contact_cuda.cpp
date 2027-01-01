// =======================================================================================
// fex_contact_cuda.cpp: CUDA build of the contact kernels of fex_contact.h (TYPE25, TYPE24) and
// fex_contact7.h (TYPE7), torch binding.
//
// A torch C++/CUDA extension (module fex_contact_cuda) built by crashproof/ext_build.py from this
// file (host C++, light torch headers) and the kernel units fex_contact_k.cu and fex_contact7_k.cu (no torch
// headers, fex_contact_launch.h): nvcc -O3 -std=c++17 -arch=sm_80 -lineinfo (+ -fmad=false with
// FEX_NOFMAD), TORCH_CUDA_ARCH_LIST 8.0 by default, cached in $FEX_BUILD_DIR/contact_cuda.
// Python classes Type25Kernels and Type7Kernels as in fex_contact_cpu.cpp; launches go to the current torch
// stream (no synchronisation).
// =======================================================================================
#define FEX_TORCH_LIGHT
#include "fex_contact_bind.h"
#include "fex_contact_launch.h"
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

struct Type25Kernels : fexc::T25Base {
    int block_s = 64, block_n = 128;
    using fexc::T25Base::T25Base;
    void broad(int p, int mode, torch::Tensor X0, torch::Tensor u, torch::Tensor skeys, torch::Tensor sidx,
               torch::Tensor large, torch::Tensor cnt, torch::Tensor cptr, torch::Tensor cj, std::vector<double> lo,
               double h, std::vector<int64_t> dims, double margin, double slack) {
        TORCH_CHECK(p >= 0 && p < npass, "fex_contact: pass index");
        fexc::NodeArrays N = nodes(X0, u, X0, X0, X0, X0);
        fexc::Grid g = grid(skeys, sidx, large, lo, h, dims, margin, slack);
        if (S.p[p].nsec == 0) return;
        fexc::launch_broad(S.p[p], N, g, mode, fexc::ptr_or_null<int32_t>(cnt), fexc::ptr_or_null<int32_t>(cptr),
                           fexc::ptr_or_null<int32_t>(cj), keep, block_s, c10::cuda::getCurrentCUDAStream().stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void launch(const fexc::NodeArrays& N, double dt, double alpha, double dtK, const double* dtv) {
        cudaStream_t st = c10::cuda::getCurrentCUDAStream().stream();
        for (int p = 0; p < npass; p++) fexc::launch_secondary(P, S.p[p], N, dt, alpha, dtK, dtv, keep, block_s, st);
        fexc::launch_gather(G, S, N, block_n, st);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor mass, torch::Tensor f,
                torch::Tensor stifn, double dt, double alpha, double dtK) {
        check_ready();
        launch(nodes(X0, u, v, mass, f, stifn), dt, alpha, dtK, nullptr);
    }
    // before the sharing of the stiffnesses: the pairs that begin go to the history (t25_announce)
    void announce(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor mass, double dt, double alpha, double dtK) {
        begin(nodes(X0, u, v, mass, v, mass), dt, alpha, dtK, nullptr);
    }
    void announce_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor mass, torch::Tensor dtv) {
        TORCH_CHECK(dtv.is_cuda(), "fex_contact: dtv");
        check_table(dtv);
        begin(nodes(X0, u, v, mass, v, mass), 0., 0., 0., dtv.data_ptr<double>());
    }
    void begin(const fexc::NodeArrays& N, double dt, double alpha, double dtK, const double* dtv) {
        check_ready();
        check_last();
        cudaStream_t st = c10::cuda::getCurrentCUDAStream().stream();
        for (int p = 0; p < npass; p++) fexc::launch_announce(P, S.p[p], N, dt, alpha, dtK, dtv, keep, block_s, st);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    // only the sum over the gather lists, of rows `out` that the caller has filled (decomposed runs)
    void gather(torch::Tensor f, torch::Tensor stifn) {
        TORCH_CHECK(G.nptr, "fex_contact: gather lists not set");
        fexc::launch_gather(G, S, nodes(f, f, f, stifn, f, stifn), block_n, c10::cuda::getCurrentCUDAStream().stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    // forces with dtv = [dt, alpha, dtK] in device memory (device-time mode, CUDA graphs)
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor mass, torch::Tensor f,
                    torch::Tensor stifn, torch::Tensor dtv) {
        check_ready();
        TORCH_CHECK(dtv.is_cuda(), "fex_contact: dtv");
        check_table(dtv);
        launch(nodes(X0, u, v, mass, f, stifn), 0., 0., 0., dtv.data_ptr<double>());
    }
};

struct Type7Kernels : fexc::T7Base {
    int block_s = 64, block_n = 128;
    using fexc::T7Base::T7Base;
    void broad(int p, int mode, torch::Tensor X0, torch::Tensor u, torch::Tensor skeys, torch::Tensor sidx,
               torch::Tensor large, torch::Tensor cnt, torch::Tensor cptr, torch::Tensor cj, std::vector<double> lo,
               double h, std::vector<int64_t> dims, double margin, double slack) {
        TORCH_CHECK(p >= 0 && p < npass, "fex_contact: pass index");
        fexc::NodeArrays N = nodes(X0, u, X0, X0, X0, X0);
        fexc::Grid g = grid(skeys, sidx, large, lo, h, dims, margin, slack);
        if (S.p[p].nsec == 0) return;
        fexc::launch_broad(S.p[p], N, g, mode, fexc::ptr_or_null<int32_t>(cnt), fexc::ptr_or_null<int32_t>(cptr),
                           fexc::ptr_or_null<int32_t>(cj), false, block_s, c10::cuda::getCurrentCUDAStream().stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void launch(const fexc::NodeArrays& N, double dt, double alpha, const double* dtv) {
        cudaStream_t st = c10::cuda::getCurrentCUDAStream().stream();
        fexc::launch7_secondary(P7, S.p[0], E, N, dt, alpha, dtv, block_s, st);
        if (!split) fexc::launch7_gather(G, S.p[0], E, N, block_n, st);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor mass, torch::Tensor f,
                torch::Tensor stifn, double dt, double alpha, double) {
        check_ready7();
        launch(nodes(X0, u, v, mass, f, stifn), dt, alpha, nullptr);
    }
    void gather(torch::Tensor f, torch::Tensor stifn) {
        check_ready7();
        fexc::launch7_gather(G, S.p[0], E, nodes(f, f, f, stifn, f, stifn), block_n, c10::cuda::getCurrentCUDAStream().stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor mass, torch::Tensor f,
                    torch::Tensor stifn, torch::Tensor dtv) {
        check_ready7();
        TORCH_CHECK(dtv.is_cuda(), "fex_contact: dtv");
        check_table(dtv);
        launch(nodes(X0, u, v, mass, f, stifn), 0., 0., dtv.data_ptr<double>());
    }
};

// Python module: the classes Type25Kernels and Type7Kernels, with the interface of the CPU build.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<Type25Kernels>(m, "Type25Kernels", pybind11::module_local())
        .def(pybind11::init<std::vector<double>>())
        .def("add_pass", &Type25Kernels::add_pass)
        .def("set_xcap", &Type25Kernels::set_xcap)
        .def("set_border", &Type25Kernels::set_border)
        .def("set_designs", &Type25Kernels::set_designs)
        .def("set_candidates", &Type25Kernels::set_candidates)
        .def("set_gather", &Type25Kernels::set_gather)
        .def("gather", &Type25Kernels::gather)
        .def("broad", &Type25Kernels::broad)
        .def("forces", &Type25Kernels::forces)
        .def("forces_dev", &Type25Kernels::forces_dev)
        .def("announce", &Type25Kernels::announce)
        .def("announce_dev", &Type25Kernels::announce_dev)
        .def_readwrite("block_s", &Type25Kernels::block_s)
        .def_readwrite("block_n", &Type25Kernels::block_n)
        .def_readwrite("keep", &Type25Kernels::keep);
    pybind11::class_<Type7Kernels>(m, "Type7Kernels", pybind11::module_local())
        .def(pybind11::init<std::vector<double>>())
        .def("add_pass", &Type7Kernels::add_pass)
        .def("set_type7", &Type7Kernels::set_type7)
        .def("set_rows", &Type7Kernels::set_rows)
        .def("set_links", &Type7Kernels::set_links)
        .def("set_gaps", &Type7Kernels::set_gaps)
        .def("set_designs", &Type7Kernels::set_designs)
        .def("set_candidates", &Type7Kernels::set_candidates)
        .def("set_gather", &Type7Kernels::set_gather)
        .def("gather", &Type7Kernels::gather)
        .def("broad", &Type7Kernels::broad)
        .def("forces", &Type7Kernels::forces)
        .def("forces_dev", &Type7Kernels::forces_dev)
        .def_readwrite("split", &Type7Kernels::split)
        .def_readwrite("block_s", &Type7Kernels::block_s)
        .def_readwrite("block_n", &Type7Kernels::block_n);
}
