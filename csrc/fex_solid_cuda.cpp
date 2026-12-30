// =======================================================================================
// fex_solid_cuda.cpp: CUDA build of the solid block forces of fex_solid.h, torch binding.
//
// A torch C++/CUDA extension (module fex_solid_cuda) built by crashproof/explicit/fused_solid.py
// from this file (host C++, g++) and the kernel translation units fex_solid_k3d.cu,
// fex_solid_kpt4.cu, fex_solid_kpt10.cu, fex_solid_kpt6.cu, fex_solid_kfoam.cu (nvcc -O3 -std=c++17 -arch=sm_80
// -lineinfo, + -fmad=false with FEX_NOFMAD; TORCH_CUDA_ARCH_LIST 8.0 by default), which include
// no torch headers and are compiled in parallel (fex_solid_launch.h); cached in
// $FEX_BUILD_DIR/solid_cuda. Python classes HexBlock, CohBlock, TshBlock, TetBlock and PtBlock as
// in fex_solid_cpu.cpp; launches go to the current torch stream (no synchronisation).
// =======================================================================================
#define FEX_TORCH_LIGHT
#include "fex_solid_bind.h"
#include "fex_solid_launch.h"
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

namespace {
// stream: current CUDA stream of torch, on which all the kernels are launched.
// Notes: no synchronisation.
// References: none (binding).
cudaStream_t stream() { return c10::cuda::getCurrentCUDAStream().stream(); }
}  // namespace

struct HexBlock : fexv::HexBlockBase {
    int block_e = 64, block_n = 128;
    using fexv::HexBlockBase::HexBlockBase;
    void launch(const fexv::HexArrays& S, double dt, double alpha, const double* dtv) {
        if (P.m.type >= 4) fexv::launch_hex_foam(P, S, dt, alpha, dtv, block_e, block_n, stream());
        else fexv::launch_hex(P, S, dt, alpha, dtv, block_e, block_n, stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, double dt, double alpha) {
        launch(with_nodes(X0, u, v, fint), dt, alpha, nullptr);
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, torch::Tensor dtv) {
        TORCH_CHECK(dtv.is_cuda(), "fex_solid: dtv");
        check_table(dtv, A, nrow);
        launch(with_nodes(X0, u, v, fint), 0., 0., dtv.data_ptr<double>());
    }
    void dt(torch::Tensor X0, torch::Tensor u, torch::Tensor v) {
        fexv::launch_hex_dt(P, with_nodes(X0, u, v, X0), block_e, stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

struct CohBlock : fexv::CohBlockBase {
    int block_e = 64, block_n = 128;
    using fexv::CohBlockBase::CohBlockBase;
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor fint, torch::Tensor mass) {
        fexv::launch_coh(P, with_nodes(X0, u, fint, mass), block_e, block_n, stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void dt(torch::Tensor X0, torch::Tensor u, torch::Tensor mass) {
        fexv::launch_coh_dt(P, with_nodes(X0, u, X0, mass), block_e, block_n, stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

struct TshBlock : fexv::TshBlockBase {
    int block_e = 64, block_n = 128;
    using fexv::TshBlockBase::TshBlockBase;
    void launch(const fexv::TshArrays& S, double dt, double alpha, const double* dtv) {
        fexv::launch_tsh(P, S, dt, alpha, dtv, block_e, block_n, stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, double dt, double alpha) {
        launch(with_nodes(X0, u, v, fint), dt, alpha, nullptr);
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, torch::Tensor dtv) {
        TORCH_CHECK(dtv.is_cuda(), "fex_solid: dtv");
        check_table(dtv, A, nrow);
        launch(with_nodes(X0, u, v, fint), 0., 0., dtv.data_ptr<double>());
    }
    void dt(torch::Tensor X0, torch::Tensor u) {
        fexv::launch_tsh_dt(P, with_nodes(X0, u, u, X0), block_e, stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

struct TetBlock : fexv::TetBlockBase {
    int block_e = 64, block_n = 128;
    using fexv::TetBlockBase::TetBlockBase;
    void launch(const fexv::TetArrays& S, double dt, double alpha, const double* dtv) {
        if (P.m.type >= 4) fexv::launch_tet_foam(P, S, dt, alpha, dtv, block_e, block_n, stream());
        else fexv::launch_tet(P, S, dt, alpha, dtv, block_e, block_n, stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, double dt, double alpha) {
        launch(with_nodes(X0, u, v, fint), dt, alpha, nullptr);
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, torch::Tensor dtv) {
        TORCH_CHECK(dtv.is_cuda(), "fex_solid: dtv");
        check_table(dtv, A, nrow);
        launch(with_nodes(X0, u, v, fint), 0., 0., dtv.data_ptr<double>());
    }
    void dt(torch::Tensor X0, torch::Tensor u, torch::Tensor v) {
        fexv::launch_tet_dt(P, with_nodes(X0, u, v, X0), block_e, stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

struct PtBlock : fexv::PtBlockBase {
    int block_e = 64, block_n = 128;
    using fexv::PtBlockBase::PtBlockBase;
    void launch(const fexv::PtArrays& S, double dt, double alpha, const double* dtv) {
        fexv::launch_pt(P, S, dt, alpha, dtv, block_e, block_n, stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, double dt, double alpha) {
        launch(with_nodes(X0, u, v, fint), dt, alpha, nullptr);
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, torch::Tensor dtv) {
        TORCH_CHECK(dtv.is_cuda(), "fex_solid: dtv");
        check_table(dtv, A, nrow);
        launch(with_nodes(X0, u, v, fint), 0., 0., dtv.data_ptr<double>());
    }
    // forces_part: part 1 or 2 of the forces with nodal pressure (launch_pt); dtv [dt, alpha], on the device.
    // Notes: the caller completes the nodal pressures (tensor 25) of a decomposed run in between.
    // References: none (binding).
    void forces_part(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, torch::Tensor dtv,
                     int part) {
        TORCH_CHECK(dtv.is_cuda(), "fex_solid: dtv");
        check_table(dtv, A, nrow);
        TORCH_CHECK(P.nodal && (part == 1 || part == 2), "fex_solid: parts of the nodal pressure");
        fexv::launch_pt(P, with_nodes(X0, u, v, fint), 0., 0., dtv.data_ptr<double>(), block_e, block_n, stream(), part);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void dt(torch::Tensor X0, torch::Tensor u, torch::Tensor v) {
        fexv::launch_pt_dt(P, with_nodes(X0, u, v, X0), block_e, stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};
// PYBIND11_MODULE: Python classes HexBlock, CohBlock, TshBlock, TetBlock and PtBlock of the module.
// Notes: block_e and block_n, the threads per block of the element and node kernels, can be set.
// References: none (binding).
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<HexBlock>(m, "HexBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &HexBlock::forces)
        .def("forces_dev", &HexBlock::forces_dev)
        .def("set_designs", &HexBlock::set_designs)
        .def("dt", &HexBlock::dt)
        .def_readwrite("block_e", &HexBlock::block_e)
        .def_readwrite("block_n", &HexBlock::block_n);
    pybind11::class_<CohBlock>(m, "CohBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &CohBlock::forces)
        .def("dt", &CohBlock::dt)
        .def_readwrite("block_e", &CohBlock::block_e)
        .def_readwrite("block_n", &CohBlock::block_n);
    pybind11::class_<TshBlock>(m, "TshBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &TshBlock::forces)
        .def("forces_dev", &TshBlock::forces_dev)
        .def("set_designs", &TshBlock::set_designs)
        .def("dt", &TshBlock::dt)
        .def_readwrite("block_e", &TshBlock::block_e)
        .def_readwrite("block_n", &TshBlock::block_n);
    pybind11::class_<TetBlock>(m, "TetBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &TetBlock::forces)
        .def("forces_dev", &TetBlock::forces_dev)
        .def("set_designs", &TetBlock::set_designs)
        .def("dt", &TetBlock::dt)
        .def_readwrite("block_e", &TetBlock::block_e)
        .def_readwrite("block_n", &TetBlock::block_n);
    pybind11::class_<PtBlock>(m, "PtBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &PtBlock::forces)
        .def("forces_dev", &PtBlock::forces_dev)
        .def("set_designs", &PtBlock::set_designs)
        .def("forces_part", &PtBlock::forces_part)
        .def("dt", &PtBlock::dt)
        .def_readwrite("block_e", &PtBlock::block_e)
        .def_readwrite("block_n", &PtBlock::block_n);
}
