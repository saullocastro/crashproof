// =======================================================================================
// fex_solid_cpu.cpp: CPU (OpenMP) build of the solid block forces of fex_solid.h.
//
// A torch C++ extension (module fex_solid_cpu) built by crashproof/explicit/fused_solid.py
// with torch.utils.cpp_extension.load: g++ -O3 -std=c++17 -fopenmp, JIT on first use, cached
// in $FEX_BUILD_DIR/solid_cpu. Python classes
//   HexBlock(elem, params): forces(X0, u, v, fint, dt, alpha), forces_dev(X0, u, v, fint, dtv),
//                           dt(X0, u, v) (time_step = 'current')
//   CohBlock(elem, params): forces(X0, u, fint, mass), dt(X0, u, mass)
//   TshBlock, TetBlock, PtBlock(elem, params): forces, forces_dev as HexBlock, dt(X0, u)
//   (PtBlock: Tet4 with nodal pressure, Tet10M, Penta6; fex_solid_pt.h)
// Each element writes only its own state and fe rows and each node sums in a fixed order,
// so the result does not depend on the thread count.
// =======================================================================================
#include "fex_solid_bind.h"

struct HexBlock : fexv::HexBlockBase {
    using fexv::HexBlockBase::HexBlockBase;
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, double dt, double alpha) {
        fexv::HexArrays S = with_nodes(X0, u, v, fint);
        const fexv::HexParams& P = this->P;
#pragma omp parallel for schedule(static)
        for (int e = 0; e < P.ne; e++) fexv::hex_element(P, S, e, dt, alpha);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < S.nb; j++) fexv::gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, j);
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, torch::Tensor dtv) {
        TORCH_CHECK(dtv.numel() >= 2 && dtv.is_contiguous(), "fex_solid: dtv");
        const double* d = dtv.data_ptr<double>();
        forces(X0, u, v, fint, d[0], d[1]);
    }
    void dt(torch::Tensor X0, torch::Tensor u, torch::Tensor v) {
        fexv::HexArrays S = with_nodes(X0, u, v, X0);
        const fexv::HexParams& P = this->P;
#pragma omp parallel for schedule(static)
        for (int e = 0; e < P.ne; e++) fexv::hex_dt(P, S, e);
    }
};

struct CohBlock : fexv::CohBlockBase {
    using fexv::CohBlockBase::CohBlockBase;
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor fint, torch::Tensor mass) {
        fexv::CohArrays S = with_nodes(X0, u, fint, mass);
        const fexv::CohParams& P = this->P;
#pragma omp parallel for schedule(static)
        for (int e = 0; e < P.ne; e++) fexv::coh_element(P, S, e);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < S.nb; j++) fexv::gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, j);
    }
    void dt(torch::Tensor X0, torch::Tensor u, torch::Tensor mass) {
        fexv::CohArrays S = with_nodes(X0, u, X0, mass);
        const fexv::CohParams& P = this->P;
#pragma omp parallel for schedule(static)
        for (int e = 0; e < P.ne; e++) fexv::coh_rows(P, S, e);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < S.nb; j++) fexv::gather1(S.nlist, S.nptr, S.nadj, S.rows, S.S, j);
#pragma omp parallel for schedule(static)
        for (int e = 0; e < P.ne; e++) fexv::coh_dt(S, e);
    }
};

struct TshBlock : fexv::TshBlockBase {
    using fexv::TshBlockBase::TshBlockBase;
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, double dt, double alpha) {
        fexv::TshArrays S = with_nodes(X0, u, v, fint);
        const fexv::TshParams& P = this->P;
#pragma omp parallel for schedule(static)
        for (int e = 0; e < P.ne; e++) fexv::tsh_element(P, S, e, dt, alpha);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < S.nb; j++) fexv::gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, j);
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, torch::Tensor dtv) {
        TORCH_CHECK(dtv.numel() >= 2 && dtv.is_contiguous(), "fex_solid: dtv");
        const double* d = dtv.data_ptr<double>();
        forces(X0, u, v, fint, d[0], d[1]);
    }
    void dt(torch::Tensor X0, torch::Tensor u) {
        fexv::TshArrays S = with_nodes(X0, u, u, X0);
        const fexv::TshParams& P = this->P;
#pragma omp parallel for schedule(static)
        for (int e = 0; e < P.ne; e++) fexv::tsh_dt(P, S, e);
    }
};

struct TetBlock : fexv::TetBlockBase {
    using fexv::TetBlockBase::TetBlockBase;
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, double dt, double alpha) {
        fexv::TetArrays S = with_nodes(X0, u, v, fint);
        const fexv::TetParams& P = this->P;
#pragma omp parallel for schedule(static)
        for (int e = 0; e < P.ne; e++) fexv::tet_element(P, S, e, dt, alpha);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < S.nb; j++) fexv::gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, j);
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, torch::Tensor dtv) {
        TORCH_CHECK(dtv.numel() >= 2 && dtv.is_contiguous(), "fex_solid: dtv");
        const double* d = dtv.data_ptr<double>();
        forces(X0, u, v, fint, d[0], d[1]);
    }
    void dt(torch::Tensor X0, torch::Tensor u) {
        fexv::TetArrays S = with_nodes(X0, u, u, X0);
        const fexv::TetParams& P = this->P;
#pragma omp parallel for schedule(static)
        for (int e = 0; e < P.ne; e++) fexv::tet_dt(P, S, e);
    }
};

struct PtBlock : fexv::PtBlockBase {
    using fexv::PtBlockBase::PtBlockBase;
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, double dt, double alpha) {
        fexv::PtArrays S = with_nodes(X0, u, v, fint);
        const fexv::PtParams& P = this->P;
        if (P.nodal) {
#pragma omp parallel for schedule(static)
            for (int e = 0; e < P.ne; e++) fexv::pt_element_any(P, S, e, dt, alpha, 1);
#pragma omp parallel for schedule(static)
            for (int j = 0; j < S.nb; j++) fexv::pt_nodal_pressure(S, P.nen, j);
#pragma omp parallel for schedule(static)
            for (int e = 0; e < P.ne; e++) fexv::pt_element_any(P, S, e, dt, alpha, 2);
        } else {
#pragma omp parallel for schedule(static)
            for (int e = 0; e < P.ne; e++) fexv::pt_element_any(P, S, e, dt, alpha, 0);
        }
#pragma omp parallel for schedule(static)
        for (int j = 0; j < S.nb; j++) fexv::gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, j);
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, torch::Tensor dtv) {
        TORCH_CHECK(dtv.numel() >= 2 && dtv.is_contiguous(), "fex_solid: dtv");
        const double* d = dtv.data_ptr<double>();
        forces(X0, u, v, fint, d[0], d[1]);
    }
    void dt(torch::Tensor X0, torch::Tensor u) {
        fexv::PtArrays S = with_nodes(X0, u, u, X0);
        const fexv::PtParams& P = this->P;
#pragma omp parallel for schedule(static)
        for (int e = 0; e < P.ne; e++) fexv::pt_dt_any(P, S, e);
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<HexBlock>(m, "HexBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &HexBlock::forces)
        .def("forces_dev", &HexBlock::forces_dev)
        .def("dt", &HexBlock::dt);
    pybind11::class_<CohBlock>(m, "CohBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &CohBlock::forces)
        .def("dt", &CohBlock::dt);
    pybind11::class_<TshBlock>(m, "TshBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &TshBlock::forces)
        .def("forces_dev", &TshBlock::forces_dev)
        .def("dt", &TshBlock::dt);
    pybind11::class_<TetBlock>(m, "TetBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &TetBlock::forces)
        .def("forces_dev", &TetBlock::forces_dev)
        .def("dt", &TetBlock::dt);
    pybind11::class_<PtBlock>(m, "PtBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &PtBlock::forces)
        .def("forces_dev", &PtBlock::forces_dev)
        .def("dt", &PtBlock::dt);
}
