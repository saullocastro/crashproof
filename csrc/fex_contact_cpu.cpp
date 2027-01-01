// =======================================================================================
// fex_contact_cpu.cpp: CPU (OpenMP) build of the contact kernels of fex_contact.h (TYPE25, TYPE24) and
// fex_contact7.h (TYPE7).
//
// A torch C++ extension (module fex_contact_cpu) built by crashproof/ext_build.py from this
// binding (light torch headers), fex_contact_loops.cpp and fex_contact7_loops.cpp (no torch headers): g++ -O3 -std=c++17
// -fopenmp, JIT on first use, cached in $FEX_BUILD_DIR/contact_cpu. Python class Type25Kernels(params) with
//   add_pass(tensors, flags) -> int            register a pass (layout in fex_contact_bind.h)
//   set_xcap(pass, xcap)                       largest gap extension of the 'shift' jump law
//   set_border(pass, host, hw)                 contact points inside the borders of shells
//   set_designs(pass, des, xcap)               design of each secondary entity and gap extension of each
//                                              design: dtv then has a row per design (batch)
//   set_candidates(pass, cptr, cj, ci)         candidate lists of a pass (CSR, int32)
//   set_gather(nptr, ent_a, ent_b)             node gather lists (int32)
//   broad(pass, mode, X0, u, skeys, sidx, large, cnt, cptr, cj, lo, h, dims, margin, slack)
//                                              broad phase of a pass: mode 0 counts into cnt,
//                                              mode 1 fills cj at cptr
//   search(pass, X0, u, rmax, margin, slack)   the same candidates found from the main entities (fex_contact_search.h):
//                                              their number, or -1 if a coordinate is not finite
//   set_tied(ptr, col)                         pairs of nodes joined by ties, which search leaves out (fex_contact_search.h, Tied)
//   found(cptr, cj)                            writes the candidates of the last search
//   forces(X0, u, v, mass, f, stifn, dt, alpha, dtK)
//                                              narrow phase and pair forces of every pass,
//                                              then the gather into f (nn, 3), stifn (nn,)
//   forces_dev(X0, u, v, mass, f, stifn, dtv)  the same with dtv = [dt, alpha, dtK] in a tensor
//   increment(...), near_reset()               the same as forces, with the assembly, for the pairs that can touch (fex_contact_near.h)
//   sums()                                     the sums of increment for the rows of forces or forces_dev
//   keep                                       TYPE24: a node keeps its solid face at any depth
// and Type7Kernels(params) with the same functions (without set_xcap) and
//   set_type7(gap, lms, lmm, pimp, own)        gap rule and arrays of the one pass
//   set_rows(on, rows)                         result rows of the candidate pairs
//   set_links(lbs, lbm, pc, cbond)             nodes bonded by coupled cohesive interfaces, offsets of released nodes
//   set_gaps(rules)                            gap rule of each design (batch)
//   split                                      forces without the gather (decomposed runs)
// and Sharing(law) with start(...), finish(...)        the pairs of nodes and of edges share the capacity of their nodes (fex_contact_share.h)
// Each secondary entity writes only its own history and output rows and each node sums in a
// fixed order, so the result does not depend on the thread count.
// =======================================================================================
#define FEX_TORCH_LIGHT
#include "fex_contact_bind.h"
#include "fex_contact_loops.h"
#include "fex_contact_near.h"
#include "fex_contact_search.h"
#include "fex_contact_share.h"
#include <algorithm>
#include <cstring>

// motion: diagonal of the box of the displacement increments u - w of the nodes `list` (int32, empty: all) and the largest distance
// from its corner to the origin, two bounds of the relative and of the absolute motion of these nodes
static std::pair<double, double> motion(torch::Tensor u, torch::Tensor w, torch::Tensor list) {
    double lo[3], hi[3];
    const int64_t n = list.numel() ? list.numel() : u.size(0);
    TORCH_CHECK(u.is_contiguous() && w.is_contiguous() && u.numel() == w.numel(), "fex_contact: displacements");
    fexc::loop_box(u.data_ptr<double>(), w.data_ptr<double>(), fexc::ptr_or_null<int32_t>(list), n, lo, hi);
    double d = 0., a = 0.;
    for (int c = 0; c < 3; c++) {
        const double x = fmax(fabs(lo[c]), fabs(hi[c]));
        d += (hi[c] - lo[c]) * (hi[c] - lo[c]);
        a += x * x;
    }
    return {sqrt(d), sqrt(a)};
}
// moved: largest |u - w - c| of these nodes, with c the middle of the box (centred) or 0
static double moved(torch::Tensor u, torch::Tensor w, torch::Tensor list, bool centred) {
    double lo[3], hi[3], c[3] = {0., 0., 0.};
    const int64_t n = list.numel() ? list.numel() : u.size(0);
    TORCH_CHECK(u.is_contiguous() && w.is_contiguous() && u.numel() == w.numel(), "fex_contact: displacements");
    const double *a = u.data_ptr<double>(), *b = w.data_ptr<double>();
    const int32_t* l = fexc::ptr_or_null<int32_t>(list);
    if (centred) {
        fexc::loop_box(a, b, l, n, lo, hi);
        for (int q = 0; q < 3; q++) c[q] = 0.5 * (lo[q] + hi[q]);
    }
    return fexc::loop_far(a, b, l, n, c);
}
// same_bytes: whether the tensors a and b hold the same bytes (the active elements now and at the last look)
static bool same_bytes(const std::vector<torch::Tensor>& a, const std::vector<torch::Tensor>& b) {
    if (a.size() != b.size()) return false;
    for (size_t k = 0; k < a.size(); k++)
        if (!a[k].is_contiguous() || !b[k].is_contiguous() || a[k].nbytes() != b[k].nbytes() ||
            (a[k].nbytes() && std::memcmp(a[k].data_ptr(), b[k].data_ptr(), a[k].nbytes()) != 0)) return false;
    return true;
}
// keep: b = a for the displacements of all nodes, in the memory of b
static void keep_copy(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && a.numel() == b.numel(), "fex_contact: displacements");
    fexc::loop_copy(a.data_ptr<double>(), b.data_ptr<double>(), a.numel());
}
// assemble: fcont += f, f_prev = f, u_prev = u; returns the work of the contact forces
static double assemble(torch::Tensor u, torch::Tensor f, torch::Tensor u_prev, torch::Tensor f_prev, torch::Tensor fcont) {
    for (auto* t : {&u, &f, &u_prev, &f_prev, &fcont}) TORCH_CHECK(t->is_contiguous() && t->numel() == u.numel(), "fex_contact: node arrays");
    fexc::AssemblyArrays B{u_prev.data_ptr<double>(), f_prev.data_ptr<double>(), fcont.data_ptr<double>()};
    return fexc::loop_assemble((int)u.size(0), u.data_ptr<double>(), f.data_ptr<double>(), B);
}

// Search: search_pairs for the pass A; the number of candidates, or -1 if a coordinate is not finite. `found` writes them into cptr, cj
struct Search {
    fexc::Candidates C;
    std::vector<torch::Tensor> K;                // set_tied
    fexc::Tied L;
    void set_tied(torch::Tensor ptr, torch::Tensor col) {
        for (auto* t : {&ptr, &col}) TORCH_CHECK(t->is_contiguous() && t->scalar_type() == torch::kInt32, "fex_contact: node pairs of ties int32");
        K = {ptr, col};
        L.nn = (int)ptr.numel() - 1;
        L.ptr = fexc::ptr_or_null<int32_t>(ptr);
        L.col = fexc::ptr_or_null<int32_t>(col);
    }
    int64_t run(const fexc::PassArrays& A, const fexc::NodeArrays& N, double rmax, double margin, double slack, bool keep) {
        return fexc::search_pairs(A, N, rmax, margin, slack, keep, L, C) ? (int64_t)C.cj.size() : -1;
    }
    void found(torch::Tensor cptr, torch::Tensor cj) {
        TORCH_CHECK(cptr.is_contiguous() && cj.is_contiguous() && cptr.numel() == (int64_t)C.cptr.size() && cj.numel() == (int64_t)C.cj.size(),
                    "fex_contact: candidate lists");
        std::copy(C.cptr.begin(), C.cptr.end(), cptr.data_ptr<int32_t>());
        int32_t* j = cj.data_ptr<int32_t>();
        const int64_t n = (int64_t)C.cj.size();
#pragma omp parallel for schedule(static) if (n > 16384)
        for (int64_t k = 0; k < n; k++) j[k] = C.cj[k];
        C = fexc::Candidates();
    }
};

// pair_rows: secondary entity of each candidate, ci[k] = i for cptr[i] <= k < cptr[i + 1]
static void pair_rows(torch::Tensor cptr, torch::Tensor ci) {
    for (auto* t : {&cptr, &ci}) TORCH_CHECK(t->is_contiguous() && t->scalar_type() == torch::kInt32, "fex_contact: candidates int32");
    const int32_t* p = cptr.data_ptr<int32_t>();
    int32_t* r = ci.data_ptr<int32_t>();
    const int64_t ns = cptr.numel() - 1;
    TORCH_CHECK(ns >= 0 && p[ns] == ci.numel(), "fex_contact: candidate lists");
#pragma omp parallel for schedule(static) if (ci.numel() > 16384)
    for (int64_t i = 0; i < ns; i++) std::fill(r + p[i], r + p[i + 1], (int32_t)i);
}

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
    Search R;
    int64_t search(int p, torch::Tensor X0, torch::Tensor u, double rmax, double margin, double slack) {
        TORCH_CHECK(p >= 0 && p < npass, "fex_contact: pass index");
        return R.run(S.p[p], nodes(X0, u, X0, X0, X0, X0), rmax, margin, slack, keep);
    }
    void found(torch::Tensor cptr, torch::Tensor cj) { R.found(cptr, cj); }
    void set_tied(torch::Tensor ptr, torch::Tensor col) { R.set_tied(ptr, col); }
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor mass, torch::Tensor f,
                torch::Tensor stifn, double dt, double alpha, double dtK) {
        check_ready();
        fexc::NodeArrays N = nodes(X0, u, v, mass, f, stifn);
        for (int p = 0; p < npass; p++) fexc::loop_secondary(P, S.p[p], N, dt, alpha, dtK, keep);
        fexc::loop_gather(G, S.p, N);
    }
    fexc::NearState Z;                           // sleeping pairs (fex_contact_near.h)
    // all pairs awake: after a search, or when somebody has changed the history or the displacements
    void near_reset() {
        for (auto& p : Z.p) { p.all = true; p.listed = false; }
        Z.mark.clear();
        Z.path = 0.;
    }
    // the sleeping pairs belong to the present candidates
    void check_near() const {
        for (int p = 0; p < npass; p++)
            TORCH_CHECK(Z.p[p].all || (int64_t)Z.p[p].wake.size() == (S.p[p].nsec ? S.p[p].cptr[S.p[p].nsec] : 0), "fex_contact: near_reset() after new candidates");
    }
    // forces and the assembly with the pairs that can touch; `path`: growth of the path in this increment. Returns the work of the
    // contact forces, then per pass 22 sums over `out` and the smallest contact time step
    std::vector<double> increment(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor mass, torch::Tensor stifn, torch::Tensor u_prev,
                                  torch::Tensor f_prev, torch::Tensor fcont, double dt, double alpha, double dtK, double path) {
        for (int p = 0; p < npass; p++) TORCH_CHECK(S.p[p].cptr, "fex_contact: candidates of pass ", p, " not set");
        check_near();
        const int nn = (int)u.size(0);
        fexc::NodeArrays N = nodes(X0, u, v, mass, f_prev, stifn);
        for (auto* t : {&u, &v, &u_prev, &f_prev, &fcont})
            TORCH_CHECK(t->is_contiguous() && t->numel() == 3 * (int64_t)nn, "fex_contact: node arrays");
        fexc::AssemblyArrays B{u_prev.data_ptr<double>(), f_prev.data_ptr<double>(), fcont.data_ptr<double>()};
        if (!Z.p[0].listed) Z.path += path;      // else announce() has done it
        std::vector<double> S(1 + npass * (fexc::NOUT + 1), 0.);
        S[0] = fexc::loop_near(P, S_passes(), npass, nn, N, B, Z, dt, alpha, dtK, keep, S.data() + 1);
        return S;
    }
    // before the sharing of the stiffnesses: the pairs that begin go to the history (t25_announce); near: only the pairs that can touch, `path` as in
    // increment
    void announce(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor mass, double dt, double alpha, double dtK, double path, bool near) {
        check_last();
        for (int p = 0; p < npass; p++) TORCH_CHECK(S.p[p].cptr, "fex_contact: candidates of pass ", p, " not set");
        fexc::NodeArrays N = nodes(X0, u, v, mass, v, mass);
        if (near) {
            check_near();
            Z.path += path;
            fexc::loop_announce(P, S_passes(), npass, N, Z, dt, alpha, dtK, keep);
        } else
            for (int p = 0; p < npass; p++) fexc::loop_announce(P, S.p[p], N, dt, alpha, dtK, keep);
    }
    // the same for all pairs with dtv = [dt, alpha, dtK] in a tensor, as fex_contact_cuda
    void announce_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor mass, torch::Tensor dtv) {
        check_table(dtv);
        const double* q = dtv.data_ptr<double>();
        for (int p = 0; p < npass; p++) S.p[p].dtv = S.p[p].des ? q : nullptr;
        announce(X0, u, v, mass, q[0], q[1], q[2], 0., false);
        for (int p = 0; p < npass; p++) S.p[p].dtv = nullptr;
    }
    // the sums of `increment` after the work, for the rows that forces or forces_dev have written
    std::vector<double> sums() const {
        std::vector<double> s(npass * (fexc::NOUT + 1), 0.);
        fexc::loop_sums(S.p, npass, s.data());
        return s;
    }
    const fexc::PassArrays* S_passes() const { return S.p; }
    // secondary entities with candidates, those looked at in the last increment, those with a force; pairs, pairs within reach (for
    // tests and measurements)
    std::vector<int64_t> near_counts() const {
        std::vector<int64_t> n(5, 0);
        for (int p = 0; p < npass; p++) {
            const auto& z = Z.p[p];
            n[0] += z.rows.size(); n[1] += z.awake.size(); n[2] += z.active.size(); n[3] += z.wake.size();
            for (double w : z.wake) n[4] += w < 0.;
        }
        return n;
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
    Search R;
    int64_t search(int p, torch::Tensor X0, torch::Tensor u, double rmax, double margin, double slack) {
        TORCH_CHECK(p >= 0 && p < npass, "fex_contact: pass index");
        return R.run(S.p[p], nodes(X0, u, X0, X0, X0, X0), rmax, margin, slack, false);
    }
    void found(torch::Tensor cptr, torch::Tensor cj) { R.found(cptr, cj); }
    void set_tied(torch::Tensor ptr, torch::Tensor col) { R.set_tied(ptr, col); }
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

// Sharing: fexs::Sharing with tensors. Passes: sec, main, hseg, host (int64), hw, pold, kold, last (host, hw empty: contact at the nodes); edge
// contacts: sec, main, i, j, count (int64), state; nodes: v, mass, w2, slip (empty: new pairs begin with their shared stiffness)
struct SharingKernels {
    fexs::Law L;
    fexs::Sharing X;
    using Lists = std::vector<std::vector<torch::Tensor>>;

    explicit SharingKernels(std::vector<double> p) {
        TORCH_CHECK(p.size() == 4, "fex_contact: constants of the sharing");
        L = {p[0], p[1], p[2], p[3]};
    }
    static int64_t* i64(const torch::Tensor& t, int64_t n) {
        TORCH_CHECK(t.scalar_type() == torch::kInt64 && t.is_contiguous() && t.numel() == n, "fex_contact: int64 array of the sharing");
        return t.data_ptr<int64_t>();
    }
    static double* f64(const torch::Tensor& t, int64_t n) {
        TORCH_CHECK(t.scalar_type() == torch::kFloat64 && t.is_contiguous() && t.numel() == n, "fex_contact: float64 array of the sharing");
        return t.data_ptr<double>();
    }
    static std::vector<fexs::Pass> passes(const Lists& T) {
        std::vector<fexs::Pass> P;
        for (const auto& t : T) {
            TORCH_CHECK(t.size() == 8, "fex_contact: tensors of a pass of the sharing");
            const int64_t n = t[0].numel();
            const bool b = t[3].numel() > 0;
            P.push_back({n, i64(t[0], n), i64(t[1], 4 * t[1].size(0)), i64(t[2], n), b ? i64(t[3], 4 * n) : nullptr, b ? f64(t[4], 4 * n) : nullptr,
                         f64(t[5], n), f64(t[6], n), f64(t[7], 9 * n)});
        }
        return P;
    }
    static std::vector<fexs::Edges> edges(const Lists& T) {
        std::vector<fexs::Edges> E;
        for (const auto& t : T) {
            TORCH_CHECK(t.size() == 6 && t[5].dim() == 2, "fex_contact: tensors of an edge contact of the sharing");
            const int64_t n = t[0].size(0), m = t[2].numel();
            E.push_back({m, (int)t[5].size(1), i64(t[0], 2 * n), i64(t[1], 2 * n), i64(t[2], m), i64(t[3], m), i64(t[4], 2 * n), f64(t[5], m * t[5].size(1))});
        }
        return E;
    }
    static fexs::Nodes nodes(const std::vector<torch::Tensor>& t) {
        TORCH_CHECK(t.size() == 4, "fex_contact: nodal arrays of the sharing");
        const int64_t n = t[1].numel();
        return {n, f64(t[0], 3 * n), f64(t[1], n), f64(t[2], n), t[3].numel() ? f64(t[3], 3 * n) : nullptr};
    }
    void start(const Lists& P, const Lists& E, const std::vector<torch::Tensor>& N, torch::Tensor seen, bool fresh, double dtk, torch::Tensor load) {
        int64_t n = 0;
        for (const auto& t : P) n += t[0].numel();
        const auto Q = nodes(N);
        X.start(L, passes(P), edges(E), Q, f64(seen, n), fresh, dtk, f64(load, Q.nn));
    }
    void finish(const Lists& P, const Lists& E, const std::vector<torch::Tensor>& N, double dt, torch::Tensor load) {
        const auto Q = nodes(N);
        X.finish(passes(P), edges(E), Q, dt, f64(load, Q.nn));
    }
    // pairs of nodes and of edges of the last sharing
    std::pair<int64_t, int64_t> counts() const { return {(int64_t)X.faces.size(), (int64_t)X.edges.size()}; }
};

// Python module: the classes Type25Kernels, Type7Kernels and Sharing.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("motion", &motion);
    m.def("pair_rows", &pair_rows);
    m.def("moved", &moved);
    m.def("same_bytes", &same_bytes);
    m.def("keep_copy", &keep_copy);
    m.def("assemble", &assemble);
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
        .def("search", &Type25Kernels::search)
        .def("found", &Type25Kernels::found)
        .def("set_tied", &Type25Kernels::set_tied)
        .def("forces", &Type25Kernels::forces)
        .def("sums", &Type25Kernels::sums)
        .def("near_reset", &Type25Kernels::near_reset)
        .def("near_counts", &Type25Kernels::near_counts)
        .def("increment", &Type25Kernels::increment)
        .def("announce", &Type25Kernels::announce)
        .def("announce_dev", &Type25Kernels::announce_dev)
        .def("forces_dev", &Type25Kernels::forces_dev)
        .def_readwrite("keep", &Type25Kernels::keep);
    pybind11::class_<SharingKernels>(m, "Sharing", pybind11::module_local())
        .def(pybind11::init<std::vector<double>>())
        .def("start", &SharingKernels::start)
        .def("finish", &SharingKernels::finish)
        .def("counts", &SharingKernels::counts);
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
        .def("search", &Type7Kernels::search)
        .def("found", &Type7Kernels::found)
        .def("set_tied", &Type7Kernels::set_tied)
        .def("forces", &Type7Kernels::forces)
        .def("forces_dev", &Type7Kernels::forces_dev)
        .def_readwrite("split", &Type7Kernels::split);
}
