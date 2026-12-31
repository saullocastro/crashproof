// =======================================================================================
// fex_solid_cpu.cpp: CPU (OpenMP) build of the solid block forces of fex_solid.h.
//
// A torch C++ extension (module fex_solid_cpu) built by crashproof/ext_build.py from this binding
// (light torch headers) and the loops in fex_solid_loops3d.cpp, fex_solid_loops_pt4.cpp, _pt10.cpp,
// _pt6.cpp, fex_solid_v_loops*.cpp (no torch headers, fex_solid_loops.h): g++ -O3 -std=c++17 -fopenmp, JIT on first use,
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

// Isa: which loops a block runs. name 'avx512', 'avx2' or 'base': vector loops with this instruction set, the best one of the processor
// at the start (the same bits for each); 'scalar': one element at a time, the instance that CUDA compiles.
template <class Loop, class LoopDt>
struct Isa {
    struct Set { Loop loop; LoopDt dt; };
    std::string name = "scalar";
    Set scalar, base, avx2, avx512, now;
    Isa(Set scalar, Set base, Set avx2, Set avx512)
        : scalar(scalar), base(base), avx2(avx2), avx512(avx512), now(scalar) {
        set(has("avx512") ? "avx512" : (has("avx2") ? "avx2" : "base"));
    }
    static bool has(const std::string& s) {
#ifdef __x86_64__
        if (s == "avx512")
            return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
        if (s == "avx2") return __builtin_cpu_supports("avx2");
#endif
        return s == "base" || s == "scalar";
    }
    void set(const std::string& s) {
        TORCH_CHECK(has(s), "fex_solid: loops not available: ", s);
        name = s;
        now = s == "scalar" ? scalar : (s == "avx512" ? avx512 : (s == "avx2" ? avx2 : base));
    }
};
#ifdef __x86_64__
#define FEX_ISA_SETS(f) {fexv::hv_base::f, fexv::hv_base::f##_dt}, {fexv::hv_avx2::f, fexv::hv_avx2::f##_dt}, {fexv::hv_avx512::f, fexv::hv_avx512::f##_dt}
#else
#define FEX_ISA_SETS(f) {fexv::hv_base::f, fexv::hv_base::f##_dt}, {fexv::hv_base::f, fexv::hv_base::f##_dt}, {fexv::hv_base::f, fexv::hv_base::f##_dt}
#endif
typedef Isa<fexv::PtLoop, void (*)(const fexv::PtParams&, const fexv::PtArrays&)> PtIsa;

struct HexBlock : fexv::HexBlockBase {
    Isa<void (*)(const fexv::HexParams&, const fexv::HexArrays&, double, double), void (*)(const fexv::HexParams&, const fexv::HexArrays&)> isa;
    HexBlock(std::vector<torch::Tensor> T, std::vector<double> p)
        : fexv::HexBlockBase(T, p), isa({fexv::loop_hex, fexv::loop_hex_dt}, FEX_ISA_SETS(loop_hex)) {}
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, double dt, double alpha) {
        fexv::HexArrays S = with_nodes(X0, u, v, fint);
        const fexv::HexParams& P = this->P;
        isa.now.loop(P, S, dt, alpha);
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
        isa.now.dt(P, S);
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
    Isa<void (*)(const fexv::TshParams&, const fexv::TshArrays&, double, double), void (*)(const fexv::TshParams&, const fexv::TshArrays&)> isa;
    TshBlock(std::vector<torch::Tensor> T, std::vector<double> p)
        : fexv::TshBlockBase(T, p), isa({fexv::loop_tsh, fexv::loop_tsh_dt}, FEX_ISA_SETS(loop_tsh)) {}
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, double dt, double alpha) {
        fexv::TshArrays S = with_nodes(X0, u, v, fint);
        const fexv::TshParams& P = this->P;
        isa.now.loop(P, S, dt, alpha);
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
        isa.now.dt(P, S);
    }
};

struct TetBlock : fexv::TetBlockBase {
    PtIsa isa;              // the vector loops are those of the point solids (point)
    TetBlock(std::vector<torch::Tensor> T, std::vector<double> p)
        : fexv::TetBlockBase(T, p), isa({nullptr, nullptr}, FEX_ISA_SETS(loop_pt)) {}
    // point: settings and arrays of the block as those of a point solid of kind 0 with the pressure of the element.
    // Notes: no table gt, no work arrays of the nodal pressure.
    // References: none (binding).
    static void point(const fexv::TetParams& P, const fexv::TetArrays& S, fexv::PtParams& Q, fexv::PtArrays& R) {
        Q = {P.ne, P.nsv, 0, 4, 1, P.su, P.bvf, P.ero, 0, 0, P.sb, P.b_lin, P.b_quad, P.cs, P.dtf, P.m};
        R = fexv::PtArrays();
        static_cast<fexb::DesignRows&>(R) = S;
        R.X0 = S.X0; R.u = S.u; R.v = S.v; R.fint = S.fint; R.conn = S.conn; R.nlist = S.nlist; R.nptr = S.nptr; R.nadj = S.nadj; R.nb = S.nb;
        R.sig = S.sig; R.sig_loc = S.sig_loc; R.sv = S.sv; R.dp = S.dp; R.eint = S.eint; R.evd = S.evd; R.edis = S.edis; R.edmd = S.edmd;
        R.V = S.V; R.active = S.active; R.failed = S.failed; R.V0 = S.V0; R.J0i = S.J0i; R.mfrac = S.mfrac; R.tab = S.tab;
        R.fe = S.fe; R.dte = S.dte; R.gradX = S.gradX;
    }
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, double dt, double alpha) {
        fexv::TetArrays S = with_nodes(X0, u, v, fint);
        const fexv::TetParams& P = this->P;
        if (isa.now.loop) {
            fexv::PtParams Q;
            fexv::PtArrays R;
            point(P, S, Q, R);
            isa.now.loop(Q, R, dt, alpha, 0);
        } else if (P.m.type >= 4) fexv::loop_tet_foam(P, S, dt, alpha);
        else fexv::loop_tet(P, S, dt, alpha);
        fexv::loop_gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb);
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, torch::Tensor dtv) {
        check_table(dtv, A, nrow);
        const double* d = dtv.data_ptr<double>();
        fexb::TableOfCall table(A, d);
        forces(X0, u, v, fint, d[0], d[1]);
    }
    void dt(torch::Tensor X0, torch::Tensor u, torch::Tensor v) {
        fexv::TetArrays S = with_nodes(X0, u, v, X0);
        const fexv::TetParams& P = this->P;
        if (!isa.now.dt) return fexv::loop_tet_dt(P, S);
        fexv::PtParams Q;
        fexv::PtArrays R;
        point(P, S, Q, R);
        isa.now.dt(Q, R);
    }
};

struct PtBlock : fexv::PtBlockBase {
    PtIsa isa;
    PtBlock(std::vector<torch::Tensor> T, std::vector<double> p)
        : fexv::PtBlockBase(T, p), isa({fexv::pt_loop(P.kind), fexv::loop_pt_dt}, FEX_ISA_SETS(loop_pt)) {}
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, double dt, double alpha) {
        fexv::PtArrays S = with_nodes(X0, u, v, fint);
        const fexv::PtParams& P = this->P;
        fexv::loop_pt(isa.now.loop, P, S, dt, alpha);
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
        fexv::loop_pt(isa.now.loop, P, S, d[0], d[1], part);
        if (part == 2) fexv::loop_gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb);
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint, torch::Tensor dtv) {
        check_table(dtv, A, nrow);
        const double* d = dtv.data_ptr<double>();
        fexb::TableOfCall table(A, d);
        forces(X0, u, v, fint, d[0], d[1]);
    }
    void dt(torch::Tensor X0, torch::Tensor u, torch::Tensor v) {
        fexv::PtArrays S = with_nodes(X0, u, v, X0);
        const fexv::PtParams& P = this->P;
        isa.now.dt(P, S);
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
        .def_property("isa", [](const HexBlock& b) { return b.isa.name; }, [](HexBlock& b, const std::string& s) { b.isa.set(s); });
    pybind11::class_<CohBlock>(m, "CohBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &CohBlock::forces)
        .def("dt", &CohBlock::dt);
    pybind11::class_<TshBlock>(m, "TshBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &TshBlock::forces)
        .def("forces_dev", &TshBlock::forces_dev)
        .def("set_designs", &TshBlock::set_designs)
        .def("dt", &TshBlock::dt)
        .def_property("isa", [](const TshBlock& b) { return b.isa.name; }, [](TshBlock& b, const std::string& s) { b.isa.set(s); });
    pybind11::class_<TetBlock>(m, "TetBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &TetBlock::forces)
        .def("forces_dev", &TetBlock::forces_dev)
        .def("set_designs", &TetBlock::set_designs)
        .def("dt", &TetBlock::dt)
        .def_property("isa", [](const TetBlock& b) { return b.isa.name; }, [](TetBlock& b, const std::string& s) { b.isa.set(s); });
    pybind11::class_<PtBlock>(m, "PtBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &PtBlock::forces)
        .def("forces_dev", &PtBlock::forces_dev)
        .def("set_designs", &PtBlock::set_designs)
        .def("forces_part", &PtBlock::forces_part)
        .def("dt", &PtBlock::dt)
        .def_property("isa", [](const PtBlock& b) { return b.isa.name; }, [](PtBlock& b, const std::string& s) { b.isa.set(s); });
}
