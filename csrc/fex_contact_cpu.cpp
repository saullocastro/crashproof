// =======================================================================================
// fex_contact_cpu.cpp: CPU (OpenMP) build of the TYPE25 contact kernels of fex_contact.h.
//
// A torch C++ extension (module fex_contact_cpu) built by crashproof/ext_build.py from this
// binding (light torch headers) and fex_contact_loops.cpp (no torch headers): g++ -O3 -std=c++17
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
                         fexc::ptr_or_null<int32_t>(cj));
    }
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor mass, torch::Tensor f,
                torch::Tensor stifn, double dt, double alpha, double dtK) {
        check_ready();
        fexc::NodeArrays N = nodes(X0, u, v, mass, f, stifn);
        for (int p = 0; p < npass; p++) fexc::loop_secondary(P, S.p[p], N, dt, alpha, dtK);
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

// Python module: the class Type25Kernels.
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
        .def("forces_dev", &Type25Kernels::forces_dev);
}
