// =======================================================================================
// fex_solid_cpu.cpp: CPU (OpenMP) build of the solid block forces of fex_solid.h.
//
// A torch C++ extension (module fex_solid_cpu) built by crashproof/ext_build.py from this binding
// (light torch headers) and the loops in fex_solid_loops3d.cpp, fex_solid_loops_pt4.cpp, _pt10.cpp,
// _pt6.cpp (no torch headers, fex_solid_loops.h): g++ -O3 -std=c++17 -fopenmp, JIT on first use,
// cached in $FEX_BUILD_DIR/solid_cpu. Python classes
//   HexBlock(elem, params): forces(X0, u, v, fint, dt, alpha), forces_dev(X0, u, v, fint, dtv),
//                           dt(X0, u, v) (time_step = 'current')
//   CohBlock(elem, params): forces(X0, u, fint, mass), dt(X0, u, mass)
//   TshBlock, TetBlock, PtBlock(elem, params): forces, forces_dev as HexBlock, dt(X0, u)
//   (PtBlock: Tet4 with nodal pressure, Tet10M, Penta6; fex_solid_pt.h)
// Each element writes only its own state and fe rows and each node sums in a fixed order,
// so the result does not depend on the thread count.
// =======================================================================================
#define FEX_TORCH_LIGHT
#include "fex_solid_bind.h"
#include "fex_solid_loops.h"

struct HexBlock : fexv::HexBlockBase {
    // isa: 'avx512', 'avx2' or 'base': vector loops with this instruction set, the best one of the processor at the start (the same
    // bits for each); 'scalar': one element at a time, the instance that CUDA compiles, which also takes what hex_v_ok refuses
    std::string isa = "scalar";
    void (*loop)(const fexv::HexParams&, const fexv::HexArrays&, double, double) = fexv::loop_hex;
    void (*loop_dt)(const fexv::HexParams&, const fexv::HexArrays&) = fexv::loop_hex_dt;
    static bool has(const std::string& s) {
#ifdef __x86_64__
        if (s == "avx512")
            return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
        if (s == "avx2") return __builtin_cpu_supports("avx2");
#endif
        return s == "base" || s == "scalar";
    }
    void set_isa(const std::string& s) {
        TORCH_CHECK(has(s) && (s == "scalar" || fexv::hex_v_ok(P)), "fex_solid: loops not available: ", s);
        isa = s;
        loop = s == "scalar" ? fexv::loop_hex : fexv::hv_base::loop_hex;
        loop_dt = s == "scalar" ? fexv::loop_hex_dt : fexv::hv_base::loop_hex_dt;
#ifdef __x86_64__
        if (s == "avx512") { loop = fexv::hv_avx512::loop_hex; loop_dt = fexv::hv_avx512::loop_hex_dt; }
        if (s == "avx2") { loop = fexv::hv_avx2::loop_hex; loop_dt = fexv::hv_avx2::loop_hex_dt; }
#endif
    }
    HexBlock(std::vector<torch::Tensor> T, std::vector<double> p) : fexv::HexBlockBase(T, p) {
        if (fexv::hex_v_ok(P)) set_isa(has("avx512") ? "avx512" : (has("avx2") ? "avx2" : "base"));
    }
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, double dt, double alpha) {
        fexv::HexArrays S = with_nodes(X0, u, v, fint);
        const fexv::HexParams& P = this->P;
        if (P.m.type >= 4) fexv::loop_hex_foam(P, S, dt, alpha);
        else loop(P, S, dt, alpha);
        fexv::loop_gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb);
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, torch::Tensor dtv) {
        check_table(dtv, A, nrow);
        const double* d = dtv.data_ptr<double>();
        fexb::TableOfCall table(A, d);
        forces(X0, u, v, fint, d[0], d[1]);
    }
    void dt(torch::Tensor X0, torch::Tensor u, torch::Tensor v) {
        fexv::HexArrays S = with_nodes(X0, u, v, X0);
        const fexv::HexParams& P = this->P;
        loop_dt(P, S);
    }
};

struct CohBlock : fexv::CohBlockBase {
    using fexv::CohBlockBase::CohBlockBase;
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor fint, torch::Tensor mass) {
        fexv::CohArrays S = with_nodes(X0, u, fint, mass);
        const fexv::CohParams& P = this->P;
        fexv::loop_coh(P, S);
        fexv::loop_gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb);
    }
    void dt(torch::Tensor X0, torch::Tensor u, torch::Tensor mass) {
        fexv::CohArrays S = with_nodes(X0, u, X0, mass);
        const fexv::CohParams& P = this->P;
        fexv::loop_coh_dt(P, S);
    }
};

struct TshBlock : fexv::TshBlockBase {
    using fexv::TshBlockBase::TshBlockBase;
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, double dt, double alpha) {
        fexv::TshArrays S = with_nodes(X0, u, v, fint);
        const fexv::TshParams& P = this->P;
        fexv::loop_tsh(P, S, dt, alpha);
        fexv::loop_gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb);
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, torch::Tensor dtv) {
        check_table(dtv, A, nrow);
        const double* d = dtv.data_ptr<double>();
        fexb::TableOfCall table(A, d);
        forces(X0, u, v, fint, d[0], d[1]);
    }
    void dt(torch::Tensor X0, torch::Tensor u) {
        fexv::TshArrays S = with_nodes(X0, u, u, X0);
        const fexv::TshParams& P = this->P;
        fexv::loop_tsh_dt(P, S);
    }
};

struct TetBlock : fexv::TetBlockBase {
    using fexv::TetBlockBase::TetBlockBase;
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, double dt, double alpha) {
        fexv::TetArrays S = with_nodes(X0, u, v, fint);
        const fexv::TetParams& P = this->P;
        if (P.m.type >= 4) fexv::loop_tet_foam(P, S, dt, alpha);
        else fexv::loop_tet(P, S, dt, alpha);
        fexv::loop_gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb);
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, torch::Tensor dtv) {
        check_table(dtv, A, nrow);
        const double* d = dtv.data_ptr<double>();
        fexb::TableOfCall table(A, d);
        forces(X0, u, v, fint, d[0], d[1]);
    }
    void dt(torch::Tensor X0, torch::Tensor u) {
        fexv::TetArrays S = with_nodes(X0, u, u, X0);
        const fexv::TetParams& P = this->P;
        fexv::loop_tet_dt(P, S);
    }
};

struct PtBlock : fexv::PtBlockBase {
    using fexv::PtBlockBase::PtBlockBase;
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, double dt, double alpha) {
        fexv::PtArrays S = with_nodes(X0, u, v, fint);
        const fexv::PtParams& P = this->P;
        fexv::loop_pt(P, S, dt, alpha);
        fexv::loop_gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb);
    }
    // forces_part: part 1 or 2 of the forces with nodal pressure (loop_pt); dtv [dt, alpha].
    // Notes: the caller completes the nodal pressures (tensor 25) of a decomposed run in between.
    // References: none (binding).
    void forces_part(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, torch::Tensor dtv,
                     int part) {
        check_table(dtv, A, nrow);
        fexb::TableOfCall table(A, dtv.data_ptr<double>());
        TORCH_CHECK(this->P.nodal && (part == 1 || part == 2), "fex_solid: parts of the nodal pressure");
        fexv::PtArrays S = with_nodes(X0, u, v, fint);
        const fexv::PtParams& P = this->P;
        const double* d = dtv.data_ptr<double>();
        fexv::loop_pt(P, S, d[0], d[1], part);
        if (part == 2) fexv::loop_gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb);
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, torch::Tensor dtv) {
        check_table(dtv, A, nrow);
        const double* d = dtv.data_ptr<double>();
        fexb::TableOfCall table(A, d);
        forces(X0, u, v, fint, d[0], d[1]);
    }
    void dt(torch::Tensor X0, torch::Tensor u) {
        fexv::PtArrays S = with_nodes(X0, u, u, X0);
        const fexv::PtParams& P = this->P;
        fexv::loop_pt_dt(P, S);
    }
};

// PYBIND11_MODULE: Python classes HexBlock, CohBlock, TshBlock, TetBlock and PtBlock of the module.
// Notes: module_local, so the CPU and CUDA modules can both be loaded in one process.
// References: none (binding).
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<HexBlock>(m, "HexBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &HexBlock::forces)
        .def("forces_dev", &HexBlock::forces_dev)
        .def("set_designs", &HexBlock::set_designs)
        .def("dt", &HexBlock::dt)
        .def_property("isa", [](const HexBlock& b) { return b.isa; }, &HexBlock::set_isa);
    pybind11::class_<CohBlock>(m, "CohBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &CohBlock::forces)
        .def("dt", &CohBlock::dt);
    pybind11::class_<TshBlock>(m, "TshBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &TshBlock::forces)
        .def("forces_dev", &TshBlock::forces_dev)
        .def("set_designs", &TshBlock::set_designs)
        .def("dt", &TshBlock::dt);
    pybind11::class_<TetBlock>(m, "TetBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &TetBlock::forces)
        .def("forces_dev", &TetBlock::forces_dev)
        .def("set_designs", &TetBlock::set_designs)
        .def("dt", &TetBlock::dt);
    pybind11::class_<PtBlock>(m, "PtBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &PtBlock::forces)
        .def("forces_dev", &PtBlock::forces_dev)
        .def("set_designs", &PtBlock::set_designs)
        .def("forces_part", &PtBlock::forces_part)
        .def("dt", &PtBlock::dt);
}
