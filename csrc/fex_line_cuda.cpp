// =======================================================================================
// fex_line_cuda.cpp: CUDA build of the line blocks of fex_line.h, torch binding.
//
// A torch C++/CUDA extension (module fex_line_cuda) built by crashproof/ext_build.py from this file (host
// C++) and the kernels fex_line_k.cu (no torch headers); cached in $FEX_BUILD_DIR/line_cuda. Python classes
// TrussBlock, BeamBlock, FibreBlock and SpringBlock as in fex_line_cpu.cpp; the launches go to the current torch
// stream (no synchronisation).
// =======================================================================================
#define FEX_TORCH_LIGHT
#include "fex_line_bind.h"
#include "fex_joint_bind.h"
#include "fex_line_launch.h"
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

using torch::Tensor;

namespace {
// stream: current CUDA stream of torch, on which all the kernels are launched.
// Notes: no synchronisation.
// References: none (binding).
cudaStream_t stream() { return c10::cuda::getCurrentCUDAStream().stream(); }
// values: device pointer to the two values [dt, alpha] of dtv.
// Notes: CUDA tensor, float64.
// References: none (binding).
const double* values(const Tensor& dtv) {
    TORCH_CHECK(dtv.numel() >= 2 && dtv.is_contiguous() && dtv.is_cuda(), "fex_line: dtv");
    return dtv.data_ptr<double>();
}
}  // namespace

struct TrussBlock : fexl::TrussBase {
    using fexl::TrussBase::TrussBase;
    void forces(Tensor X0, Tensor u, Tensor fint, double dt, double alpha) {
        fexl::launch_truss(P, with_nodes(X0, u, fint), dt, alpha, nullptr, stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void forces_dev(Tensor X0, Tensor u, Tensor fint, Tensor dtv) {
        fexl::launch_truss(P, with_nodes(X0, u, fint), 0., 0., values(dtv), stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void dt(Tensor X0, Tensor u) {
        fexl::launch_truss_dt(P, with_nodes(X0, u, X0), stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

struct BeamBlock : fexl::BeamBase {
    using fexl::BeamBase::BeamBase;
    void forces(Tensor X0, Tensor u, Tensor w, Tensor fint, Tensor mint, double dt, double) {
        fexl::launch_beam(P, with_nodes(X0, u, w, fint, mint), Z, dt, nullptr, stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void forces_dev(Tensor X0, Tensor u, Tensor w, Tensor fint, Tensor mint, Tensor dtv) {
        fexl::launch_beam(P, with_nodes(X0, u, w, fint, mint), Z, 0., values(dtv), stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void dt(Tensor X0, Tensor u) {
        fexl::launch_beam_dt(P, with_nodes(X0, u, u, X0, X0), stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

struct FibreBlock : fexl::FibreBase {
    using fexl::FibreBase::FibreBase;
    void forces(Tensor X0, Tensor u, Tensor w, Tensor fint, Tensor mint, double dt, double alpha) {
        fexl::launch_fibre(P, with_nodes(X0, u, w, fint, mint), Z, dt, alpha, nullptr, stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void forces_dev(Tensor X0, Tensor u, Tensor w, Tensor fint, Tensor mint, Tensor dtv) {
        fexl::launch_fibre(P, with_nodes(X0, u, w, fint, mint), Z, 0., 0., values(dtv), stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void dt(Tensor X0, Tensor u) {
        fexl::launch_fibre_dt(P, with_nodes(X0, u, u, X0, X0), Z, stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

struct SpringBlock : fexl::SpringBase {
    using fexl::SpringBase::SpringBase;
    void forces(Tensor X0, Tensor u, Tensor v, Tensor w, Tensor fint, Tensor mint, double dt, double) {
        fexl::launch_spring(P, with_nodes(X0, u, v, w, fint, mint), dt, nullptr, stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void forces_dev(Tensor X0, Tensor u, Tensor v, Tensor w, Tensor fint, Tensor mint, Tensor dtv) {
        fexl::launch_spring(P, with_nodes(X0, u, v, w, fint, mint), 0., values(dtv), stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void dt(Tensor X0, Tensor u) {
        fexl::launch_spring_dt(P, with_nodes(X0, u, u, u, X0, X0), stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

struct TieBlock : fexl::TieBase {
    using fexl::TieBase::TieBase;
    void forces(Tensor X0, Tensor u, Tensor v, Tensor fint, double dt, double t1) {
        fexl::launch_tie(P, with_nodes(X0, u, v, fint), dt, t1, nullptr, stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void forces_dev(Tensor X0, Tensor u, Tensor v, Tensor fint, Tensor dtv) {
        fexl::launch_tie(P, with_nodes(X0, u, v, fint), 0., 0., values(dtv), stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void dt(Tensor mass) {
        fexl::launch_tie_dt(P, with_mass(mass), stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

struct FastenerBlock : fexl::FastBase {
    using fexl::FastBase::FastBase;
    void forces(Tensor X0, Tensor u, Tensor v, Tensor fint, Tensor pd, double dt, double t1) {
        const auto q = with_nodes(X0, u, v, fint, pd);
        fexl::launch_fast(q.first, q.second, dt, t1, nullptr, stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void forces_dev(Tensor X0, Tensor u, Tensor v, Tensor fint, Tensor pd, Tensor dtv) {
        const auto q = with_nodes(X0, u, v, fint, pd);
        fexl::launch_fast(q.first, q.second, 0., 0., values(dtv), stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void dt(Tensor X0, Tensor u, Tensor mass, Tensor lam) {
        fexl::launch_fast_dt(P, with_mass(X0, u, mass, lam), stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

struct CohesiveBlock : fexl::CcBase {
    using fexl::CcBase::CcBase;
    void forces(Tensor X0, Tensor u, Tensor w, Tensor fint, Tensor mint, double dt, double) {
        fexl::launch_cc(P, with_nodes(X0, u, w, fint, mint), dt, nullptr, stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void forces_dev(Tensor X0, Tensor u, Tensor w, Tensor fint, Tensor mint, Tensor dtv) {
        fexl::launch_cc(P, with_nodes(X0, u, w, fint, mint), 0., values(dtv), stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void rows(Tensor x, Tensor mass, Tensor Ir) {
        fexl::launch_cc_rows(P, with_mass(x, mass, Ir), stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void dt(Tensor lam) {
        fexl::launch_cc_dt(P, with_lam(lam), stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

// Largest (2 / dt)^2 of the elements of one block at the nodes, into lam (nn,), see NodeBounds of fused_joint.py.
static void node_bounds(Tensor dt, Tensor nodes, Tensor ptr, Tensor rows, Tensor lam, bool first) {
    const int64_t n = nodes.numel();
    fexl::launch_node_bounds(fexl::ptr<double>(dt, dt.numel()), fexl::ptr<int32_t>(nodes, n), fexl::ptr<int32_t>(ptr, n + 1),
                         fexl::ptr<int32_t>(rows, rows.numel()), fexl::ptr<double>(lam, lam.numel()), first, (int)n, stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

struct ConnectorBlock : fexl::ConnBase {
    using fexl::ConnBase::ConnBase;
    void forces(Tensor X0, Tensor u, Tensor w, Tensor fint, Tensor mint, double dt, double) {
        fexl::launch_conn(P, with_nodes(X0, u, w, fint, mint), dt, nullptr, stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void forces_dev(Tensor X0, Tensor u, Tensor w, Tensor fint, Tensor mint, Tensor dtv) {
        fexl::launch_conn(P, with_nodes(X0, u, w, fint, mint), 0., values(dtv), stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void parts(Tensor X0, Tensor u, Tensor mass, Tensor Ir, Tensor presc) {
        fexl::launch_conn_parts(P, with_positions(X0, u), with_masses(mass, Ir, presc), stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    void steps(Tensor lam, Tensor more) {
        TORCH_CHECK(lam.numel() == more.numel() && lam.numel() == (Q.size() == 21 ? Q[18].numel() : -1), "fex_conn_dt: nodal bounds");
        fexl::launch_conn_steps(P, D, fexl::node(lam), fexl::node(more), stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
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
