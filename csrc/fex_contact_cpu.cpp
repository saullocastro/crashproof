// =======================================================================================
// fex_contact_cpu.cpp: CPU (OpenMP) build of the contact kernels of fex_contact.h (TYPE25, TYPE24) and
// fex_contact7.h (TYPE7).
//
// A torch C++ extension (module fex_contact_cpu) built by crashproof/ext_build.py from this
// binding (light torch headers), fex_contact_loops.cpp and fex_contact7_loops.cpp (no torch headers): g++ -O3 -std=c++17
// -fopenmp, JIT on first use, cached in $FEX_BUILD_DIR/contact_cpu. Python class Type25Kernels(params) with
//   add_pass(tensors, flags) -> int            register a pass (layout in fex_contact_bind.h)
//   set_xcap(pass, xcap)                       largest gap extension of the 'shift' jump law
//   set_designs(pass, des, xcap)               design of each secondary entity and gap extension of each
//                                              design: dtv then has a row per design (batch)
//   set_candidates(pass, cptr, cj, ci)         candidate lists of a pass (CSR, int32)
//   set_gather(nptr, ent_a, ent_b)             node gather lists (int32)
//   broad(pass, mode, X0, u, skeys, sidx, large, cnt, cptr, cj, lo, h, dims, margin, slack)
//                                              broad phase of a pass: mode 0 counts into cnt,
//                                              mode 1 fills cj at cptr
//   forces(X0, u, v, mass, f, stifn, dt, alpha, dtK)
//                                              narrow phase and pair forces of every pass,
//                                              then the gather into f (nn, 3), stifn (nn,)
//   forces_dev(X0, u, v, mass, f, stifn, dtv)  the same with dtv = [dt, alpha, dtK] in a tensor
//   keep                                       TYPE24: a node keeps its solid face at any depth
// and Type7Kernels(params) with the same functions (without set_xcap) and
//   set_type7(gap, lms, lmm, pimp, own)        gap rule and arrays of the one pass
//   set_rows(on, rows)                         result rows of the candidate pairs
//   set_links(lbs, lbm, pc, cbond)             nodes bonded by coupled cohesive interfaces, offsets of released nodes
//   set_gaps(rules)                            gap rule of each design (batch)
//   split                                      forces without the gather (decomposed runs)
// Each secondary entity writes only its own history and output rows and each node sums in a
// fixed order, so the result does not depend on the thread count.
// =======================================================================================
#define FEX_TORCH_LIGHT
#include "fex_contact_bind.h"
#include "fex_contact_loops.h"

struct Type25Kernels : fexc::T25Base {
    using fexc::T25Base::T25Base;
    void broad(int p, int mode, torch::Tensor X0, torch::Tensor u, torch::Tensor skeys, torch::Tensor sidx,
               torch::Tensor large, torch::Tensor cnt, torch::Tensor cptr, torch::Tensor cj, std::vector<double> lo,
               double h, std::vector<int64_t> dims, double margin, double slack) {
        TORCH_CHECK(p >= 0 && p < npass, "fex_contact: pass index");
        fexc::NodeArrays N = nodes(X0, u, X0, X0, X0, X0);
        fexc::Grid g = grid(skeys, sidx, large, lo, h, dims, margin, slack);
        fexc::loop_broad(S.p[p], N, g, mode, fexc::ptr_or_null<int32_t>(cnt), fexc::ptr_or_null<int32_t>(cptr),
                         fexc::ptr_or_null<int32_t>(cj), keep);
    }
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor mass, torch::Tensor f,
                torch::Tensor stifn, double dt, double alpha, double dtK) {
        check_ready();
        fexc::NodeArrays N = nodes(X0, u, v, mass, f, stifn);
        for (int p = 0; p < npass; p++) fexc::loop_secondary(P, S.p[p], N, dt, alpha, dtK, keep);
        fexc::loop_gather(G, S.p, N);
    }
    // only the sum over the gather lists, of rows `out` that the caller has filled (decomposed runs)
    void gather(torch::Tensor f, torch::Tensor stifn) {
        TORCH_CHECK(G.nptr, "fex_contact: gather lists not set");
        fexc::loop_gather(G, S.p, nodes(f, f, f, stifn, f, stifn));
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor mass, torch::Tensor f,
                    torch::Tensor stifn, torch::Tensor dtv) {
        check_table(dtv);
        const double* d = dtv.data_ptr<double>();
        for (int p = 0; p < npass; p++) S.p[p].dtv = S.p[p].des ? d : nullptr;
        forces(X0, u, v, mass, f, stifn, d[0], d[1], d[2]);
        for (int p = 0; p < npass; p++) S.p[p].dtv = nullptr;
    }
};

struct Type7Kernels : fexc::T7Base {
    using fexc::T7Base::T7Base;
    void broad(int p, int mode, torch::Tensor X0, torch::Tensor u, torch::Tensor skeys, torch::Tensor sidx,
               torch::Tensor large, torch::Tensor cnt, torch::Tensor cptr, torch::Tensor cj, std::vector<double> lo,
               double h, std::vector<int64_t> dims, double margin, double slack) {
        TORCH_CHECK(p >= 0 && p < npass, "fex_contact: pass index");
        fexc::NodeArrays N = nodes(X0, u, X0, X0, X0, X0);
        fexc::Grid g = grid(skeys, sidx, large, lo, h, dims, margin, slack);
        fexc::loop_broad(S.p[p], N, g, mode, fexc::ptr_or_null<int32_t>(cnt), fexc::ptr_or_null<int32_t>(cptr),
                         fexc::ptr_or_null<int32_t>(cj), false);
    }
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor mass, torch::Tensor f,
                torch::Tensor stifn, double dt, double alpha, double) {
        check_ready7();
        fexc::NodeArrays N = nodes(X0, u, v, mass, f, stifn);
        fexc::loop7_secondary(P7, S.p[0], E, N, dt, alpha);
        if (!split) fexc::loop7_gather(G, S.p[0], E, N);
    }
    void gather(torch::Tensor f, torch::Tensor stifn) {
        check_ready7();
        fexc::loop7_gather(G, S.p[0], E, nodes(f, f, f, stifn, f, stifn));
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor mass, torch::Tensor f,
                    torch::Tensor stifn, torch::Tensor dtv) {
        check_table(dtv);
        const double* d = dtv.data_ptr<double>();
        S.p[0].dtv = S.p[0].des ? d : nullptr;
        forces(X0, u, v, mass, f, stifn, d[0], d[1], d[2]);
        S.p[0].dtv = nullptr;
    }
};

// Python module: the classes Type25Kernels and Type7Kernels.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<Type25Kernels>(m, "Type25Kernels", pybind11::module_local())
        .def(pybind11::init<std::vector<double>>())
        .def("add_pass", &Type25Kernels::add_pass)
        .def("set_xcap", &Type25Kernels::set_xcap)
        .def("set_designs", &Type25Kernels::set_designs)
        .def("set_candidates", &Type25Kernels::set_candidates)
        .def("set_gather", &Type25Kernels::set_gather)
        .def("gather", &Type25Kernels::gather)
        .def("broad", &Type25Kernels::broad)
        .def("forces", &Type25Kernels::forces)
        .def("forces_dev", &Type25Kernels::forces_dev)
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
        .def_readwrite("split", &Type7Kernels::split);
}
