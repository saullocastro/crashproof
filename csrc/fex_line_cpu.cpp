// =======================================================================================
// fex_line_cpu.cpp: CPU (OpenMP) build of the line blocks of fex_line.h, torch binding.
//
// A torch C++ extension (module fex_line_cpu) built by crashproof/ext_build.py from this binding (light
// torch headers) and the loops in fex_line_loops.cpp; cached in $FEX_BUILD_DIR/line_cpu. Python classes
//   TrussBlock(T, p): forces(X0, u, fint, dt, alpha), forces_dev(X0, u, fint, dtv), dt(X0, u)
//   BeamBlock, FibreBlock(T, p): forces(X0, u, w, fint, mint, dt, alpha),
//                                forces_dev(X0, u, w, fint, mint, dtv), dt(X0, u)
//   SpringBlock(T, p): forces(X0, u, v, w, fint, mint, dt, alpha), forces_dev(X0, u, v, w, fint, mint, dtv),
//                      dt(X0, u)
//   TieBlock(T, p): forces(X0, u, v, fint, dt, t1), forces_dev(X0, u, v, fint, dtv), dt(mass)
//   FastenerBlock(T, p): forces(X0, u, v, fint, pd, dt, t1), forces_dev(X0, u, v, fint, pd, dtv), dt(X0, u, mass, lam)
//   CohesiveBlock(T, p): forces(X0, u, w, fint, mint, dt, t1), forces_dev(X0, u, w, fint, mint, dtv), rows(x, mass, Ir), dt(lam)
//   ConnectorBlock(T, p): forces(X0, u, w, fint, mint, dt, t1), forces_dev(X0, u, w, fint, mint, dtv)
// with dtv = [dt, t1], t1 the time at the end of the increment, for the last two (fex_joint_bind.h), and dtv = [dt, alpha] and T, p in the layouts of fex_line_bind.h.
// =======================================================================================
#define FEX_TORCH_LIGHT
#include "fex_line_bind.h"
#include "fex_joint_bind.h"
#include "fex_line_loops.h"

using torch::Tensor;

namespace {
// values: pointer to the two values [dt, alpha] of dtv.
// Notes: CPU tensor, float64.
// References: none (binding).
const double* values(const Tensor& dtv) {
    TORCH_CHECK(dtv.numel() >= 2 && dtv.is_contiguous(), "fex_line: dtv");
    return dtv.data_ptr<double>();
}
}  // namespace

struct TrussBlock : fexl::TrussBase {
    using fexl::TrussBase::TrussBase;
    void forces(Tensor X0, Tensor u, Tensor fint, double dt, double alpha) {
        fexl::loop_truss(P, with_nodes(X0, u, fint), dt, alpha);
    }
    void forces_dev(Tensor X0, Tensor u, Tensor fint, Tensor dtv) {
        const double* d = values(dtv);
        forces(X0, u, fint, d[0], d[1]);
    }
    void dt(Tensor X0, Tensor u) { fexl::loop_truss_dt(P, with_nodes(X0, u, X0)); }
};

struct BeamBlock : fexl::BeamBase {
    using fexl::BeamBase::BeamBase;
    void forces(Tensor X0, Tensor u, Tensor w, Tensor fint, Tensor mint, double dt, double) {
        fexl::loop_beam(P, with_nodes(X0, u, w, fint, mint), Z, dt);
    }
    void forces_dev(Tensor X0, Tensor u, Tensor w, Tensor fint, Tensor mint, Tensor dtv) {
        const double* d = values(dtv);
        forces(X0, u, w, fint, mint, d[0], d[1]);
    }
    void dt(Tensor X0, Tensor u) { fexl::loop_beam_dt(P, with_nodes(X0, u, u, X0, X0)); }
};

struct FibreBlock : fexl::FibreBase {
    using fexl::FibreBase::FibreBase;
    void forces(Tensor X0, Tensor u, Tensor w, Tensor fint, Tensor mint, double dt, double alpha) {
        fexl::loop_fibre(P, with_nodes(X0, u, w, fint, mint), Z, dt, alpha);
    }
    void forces_dev(Tensor X0, Tensor u, Tensor w, Tensor fint, Tensor mint, Tensor dtv) {
        const double* d = values(dtv);
        forces(X0, u, w, fint, mint, d[0], d[1]);
    }
    void dt(Tensor X0, Tensor u) { fexl::loop_fibre_dt(P, with_nodes(X0, u, u, X0, X0), Z); }
};

struct SpringBlock : fexl::SpringBase {
    using fexl::SpringBase::SpringBase;
    void forces(Tensor X0, Tensor u, Tensor v, Tensor w, Tensor fint, Tensor mint, double dt, double) {
        fexl::loop_spring(P, with_nodes(X0, u, v, w, fint, mint), dt);
    }
    void forces_dev(Tensor X0, Tensor u, Tensor v, Tensor w, Tensor fint, Tensor mint, Tensor dtv) {
        const double* d = values(dtv);
        forces(X0, u, v, w, fint, mint, d[0], d[1]);
    }
    void dt(Tensor X0, Tensor u) { fexl::loop_spring_dt(P, with_nodes(X0, u, u, u, X0, X0)); }
};

struct TieBlock : fexl::TieBase {
    using fexl::TieBase::TieBase;
    void forces(Tensor X0, Tensor u, Tensor v, Tensor fint, double dt, double t1) { fexl::loop_tie(P, with_nodes(X0, u, v, fint), dt, t1); }
    void forces_dev(Tensor X0, Tensor u, Tensor v, Tensor fint, Tensor dtv) {
        const double* d = values(dtv);
        forces(X0, u, v, fint, d[0], d[1]);
    }
    void dt(Tensor mass) { fexl::loop_tie_dt(P, with_mass(mass)); }
};

struct FastenerBlock : fexl::FastBase {
    using fexl::FastBase::FastBase;
    void forces(Tensor X0, Tensor u, Tensor v, Tensor fint, Tensor pd, double dt, double t1) {
        const auto q = with_nodes(X0, u, v, fint, pd);
        fexl::loop_fast(q.first, q.second, dt, t1);
    }
    void forces_dev(Tensor X0, Tensor u, Tensor v, Tensor fint, Tensor pd, Tensor dtv) {
        const double* d = values(dtv);
        forces(X0, u, v, fint, pd, d[0], d[1]);
    }
    void dt(Tensor X0, Tensor u, Tensor mass, Tensor lam) { fexl::loop_fast_dt(P, with_mass(X0, u, mass, lam)); }
};

struct CohesiveBlock : fexl::CcBase {
    using fexl::CcBase::CcBase;
    void forces(Tensor X0, Tensor u, Tensor w, Tensor fint, Tensor mint, double dt, double) {
        fexl::loop_cc(P, with_nodes(X0, u, w, fint, mint), dt);
    }
    void forces_dev(Tensor X0, Tensor u, Tensor w, Tensor fint, Tensor mint, Tensor dtv) {
        const double* d = values(dtv);
        forces(X0, u, w, fint, mint, d[0], d[1]);
    }
    void rows(Tensor x, Tensor mass, Tensor Ir) { fexl::loop_cc_rows(P, with_mass(x, mass, Ir)); }
    void dt(Tensor lam) { fexl::loop_cc_dt(P, with_lam(lam)); }
};

// Largest (2 / dt)^2 of the elements of one block at the nodes, into lam (nn,), see NodeBounds of fused_joint.py.
static void node_bounds(Tensor dt, Tensor nodes, Tensor ptr, Tensor rows, Tensor lam, bool first) {
    const int64_t n = nodes.numel();
    fexl::loop_node_bounds(fexl::ptr<double>(dt, dt.numel()), fexl::ptr<int32_t>(nodes, n), fexl::ptr<int32_t>(ptr, n + 1),
                         fexl::ptr<int32_t>(rows, rows.numel()), fexl::ptr<double>(lam, lam.numel()), first, (int)n);
}

struct ConnectorBlock : fexl::ConnBase {
    using fexl::ConnBase::ConnBase;
    void forces(Tensor X0, Tensor u, Tensor w, Tensor fint, Tensor mint, double dt, double) {
        fexl::loop_conn(P, with_nodes(X0, u, w, fint, mint), dt);
    }
    void forces_dev(Tensor X0, Tensor u, Tensor w, Tensor fint, Tensor mint, Tensor dtv) {
        const double* d = values(dtv);
        forces(X0, u, w, fint, mint, d[0], d[1]);
    }
    void parts(Tensor X0, Tensor u, Tensor mass, Tensor Ir, Tensor presc) {
        fexl::loop_conn_parts(P, with_positions(X0, u), with_masses(mass, Ir, presc));
    }
    void steps(Tensor lam, Tensor more) {
        TORCH_CHECK(lam.numel() == more.numel() && lam.numel() == (Q.size() == 21 ? Q[18].numel() : -1), "fex_conn_dt: nodal bounds");
        fexl::loop_conn_steps(P, D, fexl::node(lam), fexl::node(more));
    }
};

// def_block: Python class of the block type B.
// Notes: module_local, so the CPU and CUDA modules can both be loaded in one process.
// References: none (binding).
template <class B>
pybind11::class_<B> def_block(pybind11::module_& m, const char* name) {
    return pybind11::class_<B>(m, name, pybind11::module_local())
        .def(pybind11::init<std::vector<Tensor>, std::vector<double>>())
        .def("forces", &B::forces)
        .def("forces_dev", &B::forces_dev)
        .def("dt", &B::dt);
}

// PYBIND11_MODULE: Python classes TrussBlock, BeamBlock, FibreBlock, SpringBlock, TieBlock, FastenerBlock,
// CohesiveBlock and ConnectorBlock of the module.
// Notes: see def_block.
// References: none (binding).
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    def_block<TrussBlock>(m, "TrussBlock");
    def_block<BeamBlock>(m, "BeamBlock");
    def_block<FibreBlock>(m, "FibreBlock");
    def_block<SpringBlock>(m, "SpringBlock");
    def_block<TieBlock>(m, "TieBlock");
    def_block<FastenerBlock>(m, "FastenerBlock");
    def_block<CohesiveBlock>(m, "CohesiveBlock").def("rows", &CohesiveBlock::rows);
    m.def("node_bounds", &node_bounds);
    pybind11::class_<ConnectorBlock>(m, "ConnectorBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<Tensor>, std::vector<double>>())
        .def("forces", &ConnectorBlock::forces)
        .def("forces_dev", &ConnectorBlock::forces_dev)
        .def("tables", &ConnectorBlock::tables)
        .def("parts", &ConnectorBlock::parts)
        .def("steps", &ConnectorBlock::steps);
}
