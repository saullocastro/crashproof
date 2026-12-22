// =======================================================================================
// fex_solid_cuda.cu: CUDA build of the solid block forces of fex_solid.h: element kernels
// (one thread per element) and gather kernels (one thread per block node, no atomics).
//
// A torch C++/CUDA extension (module fex_solid_cuda) built by
// crashproof/explicit/fused_solid.py: nvcc -O3 -std=c++17 -arch=sm_80 -lineinfo (+ -fmad=false
// with FEX_NOFMAD), TORCH_CUDA_ARCH_LIST 8.0 by default, cached in $FEX_BUILD_DIR/solid_cuda.
// Python classes HexBlock and CohBlock as in fex_solid_cpu.cpp; launches go to the current
// torch stream (no synchronisation).
// =======================================================================================
#include "fex_solid_bind.h"
#include <c10/cuda/CUDAStream.h>

static_assert(sizeof(fexv::HexParams) + sizeof(fexv::HexArrays) + 2 * sizeof(double) <= 4096,
              "fex_solid: kernel parameters above 4 KB");
static_assert(sizeof(fexv::TshParams) + sizeof(fexv::TshArrays) + 2 * sizeof(double) <= 4096,
              "fex_solid: kernel parameters above 4 KB");
static_assert(sizeof(fexv::PtParams) + sizeof(fexv::PtArrays) + 3 * sizeof(double) + sizeof(int) <= 4096,
              "fex_solid: kernel parameters above 4 KB");

__global__ void k_hex(fexv::HexParams P, fexv::HexArrays S, double dt, double alpha) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::hex_element(P, S, e, dt, alpha);
}
__global__ void k_hex_dev(fexv::HexParams P, fexv::HexArrays S, const double* dtv) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::hex_element(P, S, e, dtv[0], dtv[1]);
}
__global__ void k_hex_dt(fexv::HexParams P, fexv::HexArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::hex_dt(P, S, e);
}
__global__ void k_gather3(const int32_t* nlist, const int32_t* nptr, const int32_t* nadj, const double* fe,
                          double* fint, int nb) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < nb) fexv::gather3(nlist, nptr, nadj, fe, fint, j);
}
__global__ void k_gather1(const int32_t* nlist, const int32_t* nptr, const int32_t* nadj, const double* r,
                          double* S, int nb) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < nb) fexv::gather1(nlist, nptr, nadj, r, S, j);
}
__global__ void k_coh(fexv::CohParams P, fexv::CohArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::coh_element(P, S, e);
}
__global__ void k_coh_rows(fexv::CohParams P, fexv::CohArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::coh_rows(P, S, e);
}
__global__ void k_coh_dt(fexv::CohParams P, fexv::CohArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::coh_dt(S, e);
}

__global__ void k_tsh(fexv::TshParams P, fexv::TshArrays S, double dt, double alpha) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::tsh_element(P, S, e, dt, alpha);
}
__global__ void k_tsh_dev(fexv::TshParams P, fexv::TshArrays S, const double* dtv) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::tsh_element(P, S, e, dtv[0], dtv[1]);
}
__global__ void k_tsh_dt(fexv::TshParams P, fexv::TshArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::tsh_dt(P, S, e);
}

__global__ void k_tet(fexv::TetParams P, fexv::TetArrays S, double dt, double alpha) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::tet_element(P, S, e, dt, alpha);
}
__global__ void k_tet_dev(fexv::TetParams P, fexv::TetArrays S, const double* dtv) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::tet_element(P, S, e, dtv[0], dtv[1]);
}
__global__ void k_tet_dt(fexv::TetParams P, fexv::TetArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::tet_dt(P, S, e);
}

__global__ void k_pt(fexv::PtParams P, fexv::PtArrays S, double dt, double alpha, const double* dtv, int phase) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) {
        if (dtv) fexv::pt_element_any(P, S, e, dtv[0], dtv[1], phase);
        else fexv::pt_element_any(P, S, e, dt, alpha, phase);
    }
}
__global__ void k_pt_nodal(fexv::PtParams P, fexv::PtArrays S) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < S.nb) fexv::pt_nodal_pressure(S, P.nen, j);
}
__global__ void k_pt_dt(fexv::PtParams P, fexv::PtArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::pt_dt_any(P, S, e);
}
struct HexBlock : fexv::HexBlockBase {
    int block_e = 64, block_n = 128;
    using fexv::HexBlockBase::HexBlockBase;
    void launch(const fexv::HexArrays& S, double dt, double alpha, const double* dtv) {
        auto stream = c10::cuda::getCurrentCUDAStream();
        int ge = (P.ne + block_e - 1) / block_e, gn = (S.nb + block_n - 1) / block_n;
        if (ge > 0) {
            if (dtv) k_hex_dev<<<ge, block_e, 0, stream>>>(P, S, dtv);
            else k_hex<<<ge, block_e, 0, stream>>>(P, S, dt, alpha);
        }
        if (gn > 0) k_gather3<<<gn, block_n, 0, stream>>>(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, double dt, double alpha) {
        launch(with_nodes(X0, u, v, fint), dt, alpha, nullptr);
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, torch::Tensor dtv) {
        TORCH_CHECK(dtv.numel() >= 2 && dtv.is_contiguous() && dtv.is_cuda(), "fex_solid: dtv");
        launch(with_nodes(X0, u, v, fint), 0., 0., dtv.data_ptr<double>());
    }
    void dt(torch::Tensor X0, torch::Tensor u, torch::Tensor v) {
        fexv::HexArrays S = with_nodes(X0, u, v, X0);
        auto stream = c10::cuda::getCurrentCUDAStream();
        int ge = (P.ne + block_e - 1) / block_e;
        if (ge > 0) k_hex_dt<<<ge, block_e, 0, stream>>>(P, S);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

struct CohBlock : fexv::CohBlockBase {
    int block_e = 64, block_n = 128;
    using fexv::CohBlockBase::CohBlockBase;
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor fint, torch::Tensor mass) {
        fexv::CohArrays S = with_nodes(X0, u, fint, mass);
        auto stream = c10::cuda::getCurrentCUDAStream();
        int ge = (P.ne + block_e - 1) / block_e, gn = (S.nb + block_n - 1) / block_n;
        if (ge > 0) k_coh<<<ge, block_e, 0, stream>>>(P, S);
        if (gn > 0) k_gather3<<<gn, block_n, 0, stream>>>(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void dt(torch::Tensor X0, torch::Tensor u, torch::Tensor mass) {
        fexv::CohArrays S = with_nodes(X0, u, X0, mass);
        auto stream = c10::cuda::getCurrentCUDAStream();
        int ge = (P.ne + block_e - 1) / block_e, gn = (S.nb + block_n - 1) / block_n;
        if (ge > 0) k_coh_rows<<<ge, block_e, 0, stream>>>(P, S);
        if (gn > 0) k_gather1<<<gn, block_n, 0, stream>>>(S.nlist, S.nptr, S.nadj, S.rows, S.S, S.nb);
        if (ge > 0) k_coh_dt<<<ge, block_e, 0, stream>>>(P, S);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

struct TshBlock : fexv::TshBlockBase {
    int block_e = 64, block_n = 128;
    using fexv::TshBlockBase::TshBlockBase;
    void launch(const fexv::TshArrays& S, double dt, double alpha, const double* dtv) {
        auto stream = c10::cuda::getCurrentCUDAStream();
        int ge = (P.ne + block_e - 1) / block_e, gn = (S.nb + block_n - 1) / block_n;
        if (ge > 0) {
            if (dtv) k_tsh_dev<<<ge, block_e, 0, stream>>>(P, S, dtv);
            else k_tsh<<<ge, block_e, 0, stream>>>(P, S, dt, alpha);
        }
        if (gn > 0) k_gather3<<<gn, block_n, 0, stream>>>(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, double dt, double alpha) {
        launch(with_nodes(X0, u, v, fint), dt, alpha, nullptr);
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, torch::Tensor dtv) {
        TORCH_CHECK(dtv.numel() >= 2 && dtv.is_contiguous() && dtv.is_cuda(), "fex_solid: dtv");
        launch(with_nodes(X0, u, v, fint), 0., 0., dtv.data_ptr<double>());
    }
    void dt(torch::Tensor X0, torch::Tensor u) {
        fexv::TshArrays S = with_nodes(X0, u, u, X0);
        auto stream = c10::cuda::getCurrentCUDAStream();
        int ge = (P.ne + block_e - 1) / block_e;
        if (ge > 0) k_tsh_dt<<<ge, block_e, 0, stream>>>(P, S);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

struct TetBlock : fexv::TetBlockBase {
    int block_e = 64, block_n = 128;
    using fexv::TetBlockBase::TetBlockBase;
    void launch(const fexv::TetArrays& S, double dt, double alpha, const double* dtv) {
        auto stream = c10::cuda::getCurrentCUDAStream();
        int ge = (P.ne + block_e - 1) / block_e, gn = (S.nb + block_n - 1) / block_n;
        if (ge > 0) {
            if (dtv) k_tet_dev<<<ge, block_e, 0, stream>>>(P, S, dtv);
            else k_tet<<<ge, block_e, 0, stream>>>(P, S, dt, alpha);
        }
        if (gn > 0) k_gather3<<<gn, block_n, 0, stream>>>(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, double dt, double alpha) {
        launch(with_nodes(X0, u, v, fint), dt, alpha, nullptr);
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, torch::Tensor dtv) {
        TORCH_CHECK(dtv.numel() >= 2 && dtv.is_contiguous() && dtv.is_cuda(), "fex_solid: dtv");
        launch(with_nodes(X0, u, v, fint), 0., 0., dtv.data_ptr<double>());
    }
    void dt(torch::Tensor X0, torch::Tensor u) {
        fexv::TetArrays S = with_nodes(X0, u, u, X0);
        auto stream = c10::cuda::getCurrentCUDAStream();
        int ge = (P.ne + block_e - 1) / block_e;
        if (ge > 0) k_tet_dt<<<ge, block_e, 0, stream>>>(P, S);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

struct PtBlock : fexv::PtBlockBase {
    int block_e = 64, block_n = 128;
    using fexv::PtBlockBase::PtBlockBase;
    void launch(const fexv::PtArrays& S, double dt, double alpha, const double* dtv) {
        auto stream = c10::cuda::getCurrentCUDAStream();
        int ge = (P.ne + block_e - 1) / block_e, gn = (S.nb + block_n - 1) / block_n;
        if (ge > 0) {
            if (P.nodal) {
                k_pt<<<ge, block_e, 0, stream>>>(P, S, dt, alpha, dtv, 1);
                if (gn > 0) k_pt_nodal<<<gn, block_n, 0, stream>>>(P, S);
                k_pt<<<ge, block_e, 0, stream>>>(P, S, dt, alpha, dtv, 2);
            } else {
                k_pt<<<ge, block_e, 0, stream>>>(P, S, dt, alpha, dtv, 0);
            }
        }
        if (gn > 0) k_gather3<<<gn, block_n, 0, stream>>>(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, double dt, double alpha) {
        launch(with_nodes(X0, u, v, fint), dt, alpha, nullptr);
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, torch::Tensor dtv) {
        TORCH_CHECK(dtv.numel() >= 2 && dtv.is_contiguous() && dtv.is_cuda(), "fex_solid: dtv");
        launch(with_nodes(X0, u, v, fint), 0., 0., dtv.data_ptr<double>());
    }
    void dt(torch::Tensor X0, torch::Tensor u) {
        fexv::PtArrays S = with_nodes(X0, u, u, X0);
        auto stream = c10::cuda::getCurrentCUDAStream();
        int ge = (P.ne + block_e - 1) / block_e;
        if (ge > 0) k_pt_dt<<<ge, block_e, 0, stream>>>(P, S);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<HexBlock>(m, "HexBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &HexBlock::forces)
        .def("forces_dev", &HexBlock::forces_dev)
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
        .def("dt", &TshBlock::dt)
        .def_readwrite("block_e", &TshBlock::block_e)
        .def_readwrite("block_n", &TshBlock::block_n);
    pybind11::class_<TetBlock>(m, "TetBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &TetBlock::forces)
        .def("forces_dev", &TetBlock::forces_dev)
        .def("dt", &TetBlock::dt)
        .def_readwrite("block_e", &TetBlock::block_e)
        .def_readwrite("block_n", &TetBlock::block_n);
    pybind11::class_<PtBlock>(m, "PtBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &PtBlock::forces)
        .def("forces_dev", &PtBlock::forces_dev)
        .def("dt", &PtBlock::dt)
        .def_readwrite("block_e", &PtBlock::block_e)
        .def_readwrite("block_n", &PtBlock::block_n);
}
