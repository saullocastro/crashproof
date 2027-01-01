// =======================================================================================
// fex_contact_bind.h: host-side packing shared by the CPU and CUDA bindings of fex_contact.h and fex_contact7.h.
//
// T25Base keeps the tensors of the passes of one TYPE25 or TYPE24 interface (so the pointers stay
// valid), their candidate lists and the gather lists; the CPU (fex_contact_cpu.cpp) and CUDA
// (fex_contact_cuda.cpp) modules derive the class Type25Kernels exposed to Python
// (crashproof/explicit/fused_contact.py) from it, and from T7Base the class Type7Kernels. Needs torch (fex_torch.h): host code only.
// =======================================================================================
#pragma once
#include "fex_torch.h"
#include <vector>
#include "fex_contact7.h"
#include "fex_design_bind.h"

namespace fexc {

constexpr int NPARAM = 18;
constexpr int NPASS_T = 33;
constexpr int NPARAM7 = 18;

// make_params: T25Params from the flat settings vector of FusedType25._params:
//   0 istf 1 stfac 2 stmin 3 stmax 4 stfac_mdt 5 ifric 6 has_fric 7 fric 8-12 C1..C5
//   13 vis_s 14 inacti 15 ishape 16 pen_jump (0 off, 1 stiffness law, 2 shift) 17 crossing
inline T25Params make_params(const std::vector<double>& p) {
    TORCH_CHECK((int)p.size() == NPARAM, "fex_contact: expected ", NPARAM, " settings");
    T25Params P;
    P.istf = (int)p[0]; P.stfac = p[1]; P.stmin = p[2]; P.stmax = p[3]; P.stfac_mdt = p[4];
    P.ifric = (int)p[5]; P.has_fric = (int)p[6]; P.fric = p[7];
    P.C1 = p[8]; P.C2 = p[9]; P.C3 = p[10]; P.C4 = p[11]; P.C5 = p[12];
    P.vis_s = p[13]; P.inacti = (int)p[14]; P.ishape = (int)p[15]; P.pen_jump = (int)p[16];
    P.crossing = (int)p[17];
    return P;
}

// make_params7: T7Params from the flat settings vector of FusedType7._params:
//   0 istf 1 stfac 2 stmin 3 stmax 4 ifric 5 has_fric 6 fric 7-11 C1..C5 12 vis_s 13 vis_f 14 iform
//   15 inacti 16 blend 17 multi
inline T7Params make_params7(const std::vector<double>& p) {
    TORCH_CHECK((int)p.size() == NPARAM7, "fex_contact: expected ", NPARAM7, " settings (TYPE7)");
    T7Params P;
    P.istf = (int)p[0]; P.stfac = p[1]; P.stmin = p[2]; P.stmax = p[3]; P.stfac_mdt = 0.;
    P.ifric = (int)p[4]; P.has_fric = (int)p[5]; P.fric = p[6];
    P.C1 = p[7]; P.C2 = p[8]; P.C3 = p[9]; P.C4 = p[10]; P.C5 = p[11];
    P.vis_s = p[12]; P.vis_f = p[13]; P.iform = (int)p[14]; P.inacti = (int)p[15];
    P.blend = (int)p[16]; P.multi = (int)p[17];
    P.ishape = 2; P.pen_jump = 0; P.crossing = 0;
    return P;
}

// Data pointer of a tensor, null when it is empty (an input that the pass does not use).
template <typename T>
inline T* ptr_or_null(const torch::Tensor& t) {
    return t.numel() ? t.data_ptr<T>() : nullptr;
}

// Pass tensors (NPASS_T contiguous tensors on the device of the module; empty when unused):
//   0 sec 1 main (int32)  2 gs 3 ks 4 area 5 gm 6 km (float64)  7 solid (bool) 8 depth
//   9 sef (bool) 10 mfree (bool) 11 mseg (int32) 12 off 13 dsec 14 moff 15 dmain (bool)
//   16 excl (float64) 17 piece 18 skey 19 mkey (int32) 20 s_in_m 21 m_in_s (bool)
//   22 p0 23 pold 24 kold 25 ft 26 side (float64) 27 hseg (int64) 28 sel (int32) 29 out (float64)
//   30 pshift 31 kimp 32 last (float64; last only with pen_jump 2 or istf 8)
// flags: kind, has_excl, has_piece, has_dedupe
struct T25Base {
    T25Params P;
    std::vector<std::vector<torch::Tensor>> T;   // per pass: static, state and output tensors
    std::vector<std::vector<torch::Tensor>> C;   // per pass: cptr, cj, ci
    std::vector<torch::Tensor> GT;               // gather: nptr, ent_a, ent_b
    std::vector<torch::Tensor> B[MAXPASS];       // border points (set_border)
    std::vector<torch::Tensor> D;                // designs of the secondary entities (set_designs)
    int nrow = 1;                                // rows of the increment table
    PassSet S;
    GatherArrays G;
    int npass = 0;
    bool keep = false;                           // TYPE24: a node keeps its solid face at any depth

    explicit T25Base(std::vector<double> p) : P(make_params(p)) {
        G.nn = 0; G.npass = 0; G.nptr = nullptr; G.ent_a = nullptr; G.ent_b = nullptr;
    }

    int add_pass(std::vector<torch::Tensor> t, std::vector<int64_t> flags) {
        TORCH_CHECK(npass < MAXPASS, "fex_contact: too many passes");
        TORCH_CHECK((int)t.size() == NPASS_T, "fex_contact: expected ", NPASS_T, " pass tensors");
        TORCH_CHECK(flags.size() == 4, "fex_contact: expected 4 pass flags");
        for (auto& x : t) TORCH_CHECK(x.is_contiguous(), "fex_contact: pass tensors must be contiguous");
        PassArrays& A = S.p[npass];
        A.kind = (int)flags[0]; A.has_excl = (int)flags[1]; A.has_piece = (int)flags[2]; A.has_dedupe = (int)flags[3];
        A.nss = A.kind == 0 ? 1 : 2;
        A.nms = A.kind == 0 ? 4 : 2;
        A.nsec = (int)(t[0].numel() / A.nss);
        A.nm = (int)(t[1].numel() / A.nms);
        A.sec = ptr_or_null<int32_t>(t[0]); A.main = ptr_or_null<int32_t>(t[1]);
        A.gs = ptr_or_null<double>(t[2]); A.ks = ptr_or_null<double>(t[3]); A.area = ptr_or_null<double>(t[4]);
        A.gm = ptr_or_null<double>(t[5]); A.km = ptr_or_null<double>(t[6]);
        A.solid = ptr_or_null<bool>(t[7]); A.depth = ptr_or_null<double>(t[8]); A.sef = ptr_or_null<bool>(t[9]);
        A.mfree = ptr_or_null<bool>(t[10]); A.mseg = ptr_or_null<int32_t>(t[11]);
        A.off = ptr_or_null<bool>(t[12]); A.dsec = ptr_or_null<bool>(t[13]);
        A.moff = ptr_or_null<bool>(t[14]); A.dmain = ptr_or_null<bool>(t[15]);
        A.excl = ptr_or_null<double>(t[16]); A.piece = ptr_or_null<int32_t>(t[17]);
        A.skey = ptr_or_null<int32_t>(t[18]); A.mkey = ptr_or_null<int32_t>(t[19]);
        A.s_in_m = ptr_or_null<bool>(t[20]); A.m_in_s = ptr_or_null<bool>(t[21]);
        A.p0 = ptr_or_null<double>(t[22]); A.pold = ptr_or_null<double>(t[23]); A.kold = ptr_or_null<double>(t[24]);
        A.ft = ptr_or_null<double>(t[25]); A.side = ptr_or_null<double>(t[26]);
        A.hseg = ptr_or_null<int64_t>(t[27]); A.sel = ptr_or_null<int32_t>(t[28]); A.out = ptr_or_null<double>(t[29]);
        A.pshift = ptr_or_null<double>(t[30]); A.kimp = ptr_or_null<double>(t[31]);
        A.last = ptr_or_null<double>(t[32]);
        TORCH_CHECK((P.pen_jump != 2 && P.istf != 8 && t[32].numel() == 0) || t[32].numel() == 9 * (int64_t)A.nsec, "fex_contact: last must be (nsec, 9) with pen_jump 2 or istf 8");
        TORCH_CHECK(t[29].numel() == (int64_t)NOUT * A.nsec, "fex_contact: out must be (nsec, ", NOUT, ")");
        TORCH_CHECK(A.kind == 1 || A.nsec == 0 || A.nm == 0 || (A.solid && A.depth && A.sef),
                    "fex_contact: node-to-segment pass needs solid, depth, sef");
        TORCH_CHECK(A.kind == 0 || A.nsec == 0 || A.nm == 0 || (A.mfree && A.mseg),
                    "fex_contact: edge-to-edge pass needs mfree, mseg");
        A.cptr = nullptr; A.cj = nullptr; A.ci = nullptr;
        A.xcap = 0.;
        T.push_back(t);
        C.push_back({});
        npass++;
        G.npass = npass;
        return npass - 1;
    }

    // largest gap extension of pass p for pen_jump 2 (Type25._jump_shift, _Pass.xcap)
    void set_xcap(int p, double xcap) {
        TORCH_CHECK(p >= 0 && p < npass, "fex_contact: pass index");
        S.p[p].xcap = xcap;
    }

    // contact points inside the borders (border_points.py) of node-to-segment pass p: host (nsec, 4) int32, hw (nsec, 4) float64
    void set_border(int p, torch::Tensor host, torch::Tensor hw) {
        TORCH_CHECK(p >= 0 && p < npass && S.p[p].kind == 0, "fex_contact: pass index");
        TORCH_CHECK(host.is_contiguous() && host.scalar_type() == torch::kInt32 && hw.is_contiguous() && hw.scalar_type() == torch::kFloat64 &&
                        host.numel() == 4 * (int64_t)S.p[p].nsec && hw.numel() == 4 * (int64_t)S.p[p].nsec, "fex_contact: border points");
        S.p[p].host = ptr_or_null<int32_t>(host);
        S.p[p].hw = ptr_or_null<double>(hw);
        B[p] = {host, hw};
    }

    // rows of pass p in a contact of several designs: design of each secondary entity (int32), gap extension
    // of each design (n,)
    void set_designs(int p, torch::Tensor des, torch::Tensor xcap) {
        TORCH_CHECK(p >= 0 && p < npass, "fex_contact: pass index");
        TORCH_CHECK(xcap.is_contiguous() && xcap.scalar_type() == torch::kFloat64, "fex_contact: xcap float64");
        torch::Tensor keep;
        fexb::set_rows(S.p[p], keep, nrow, des, xcap.numel(), S.p[p].nsec);
        S.p[p].xcapd = S.p[p].des ? xcap.data_ptr<double>() : nullptr;
        D.push_back(des);
        D.push_back(xcap);
    }

    void set_candidates(int p, torch::Tensor cptr, torch::Tensor cj, torch::Tensor ci) {
        TORCH_CHECK(p >= 0 && p < npass, "fex_contact: pass index");
        for (auto* x : {&cptr, &cj, &ci})
            TORCH_CHECK(x->is_contiguous() && x->scalar_type() == torch::kInt32, "fex_contact: candidates int32");
        TORCH_CHECK(cptr.numel() == S.p[p].nsec + 1, "fex_contact: cptr size");
        C[p] = {cptr, cj, ci};
        S.p[p].cptr = cptr.data_ptr<int32_t>();
        S.p[p].cj = ptr_or_null<int32_t>(cj);
        S.p[p].ci = ptr_or_null<int32_t>(ci);
    }

    void set_gather(torch::Tensor nptr, torch::Tensor ea, torch::Tensor eb) {
        for (auto* x : {&nptr, &ea, &eb})
            TORCH_CHECK(x->is_contiguous() && x->scalar_type() == torch::kInt32, "fex_contact: gather int32");
        GT = {nptr, ea, eb};
        G.nn = (int)nptr.numel() - 1;
        G.nptr = nptr.data_ptr<int32_t>();
        G.ent_a = ptr_or_null<int32_t>(ea);
        G.ent_b = ptr_or_null<int32_t>(eb);
    }

    void check_ready() const {
        for (int p = 0; p < npass; p++) TORCH_CHECK(S.p[p].cptr, "fex_contact: candidates of pass ", p, " not set");
        TORCH_CHECK(G.nptr, "fex_contact: gather lists not set");
    }

    // the record of the previous pairs, which t25_announce reads and writes
    void check_last() const {
        for (int p = 0; p < npass; p++) TORCH_CHECK(S.p[p].last || S.p[p].nsec == 0, "fex_contact: pass ", p, " without the record of its pairs (last)");
    }

    void check_table(const torch::Tensor& dtv) const {
        TORCH_CHECK(dtv.is_contiguous() && dtv.numel() >= 3 * (int64_t)nrow, "fex_contact: dtv, 3 columns, a row per design");
    }

    static NodeArrays nodes(torch::Tensor& X0, torch::Tensor& u, torch::Tensor& v, torch::Tensor& mass,
                            torch::Tensor& f, torch::Tensor& stifn) {
        for (auto* t : {&X0, &u, &v, &mass, &f, &stifn})
            TORCH_CHECK(t->is_contiguous() && t->scalar_type() == torch::kFloat64, "fex_contact: node tensors");
        NodeArrays N;
        N.X0 = X0.data_ptr<double>(); N.u = u.data_ptr<double>(); N.v = v.data_ptr<double>();
        N.mass = mass.data_ptr<double>(); N.f = f.data_ptr<double>(); N.stifn = stifn.data_ptr<double>();
        return N;
    }

    // grid of the broad phase of pass p (see fex_contact.h Grid)
    static Grid grid(torch::Tensor& skeys, torch::Tensor& sidx, torch::Tensor& large, std::vector<double> lo, double h,
                     std::vector<int64_t> dims, double margin, double slack) {
        TORCH_CHECK(skeys.is_contiguous() && skeys.scalar_type() == torch::kInt64, "fex_contact: skeys int64");
        TORCH_CHECK(sidx.is_contiguous() && sidx.scalar_type() == torch::kInt32, "fex_contact: sidx int32");
        TORCH_CHECK(large.is_contiguous() && large.scalar_type() == torch::kInt32, "fex_contact: large int32");
        TORCH_CHECK(lo.size() == 3 && dims.size() == 3, "fex_contact: grid lo, dims");
        Grid g;
        for (int c = 0; c < 3; c++) {
            g.lo[c] = lo[c];
            g.dims[c] = dims[c];
        }
        g.h = h; g.margin = margin; g.slack = slack;
        g.nsm = (int)skeys.numel();
        g.nlarge = (int)large.numel();
        g.skeys = ptr_or_null<int64_t>(skeys);
        g.sidx = ptr_or_null<int32_t>(sidx);
        g.large = ptr_or_null<int32_t>(large);
        return g;
    }
};

// One TYPE7 interface: the pass and the lists of T25Base (one pass) and the arrays of Pass7
struct T7Base : T25Base {
    T7Params P7;
    Pass7 E;
    std::vector<torch::Tensor> X;                // tensors of set_type7 and set_rows
    torch::Tensor on_, rows_, gaps_;
    bool split = false;                          // decomposed run: forces leaves out the gather

    explicit T7Base(std::vector<double> p) : T25Base(std::vector<double>(NPARAM, 0.)), P7(make_params7(p)) {}

    // gap rule [igap, gap_min, scale, largest gap, mesh fraction]; lms (nsec,), lmm (nm,) smallest edges; pimp (nsec,) offset of a
    // hand-over; own (nsec,) bool, empty: all nodes
    void set_type7(std::vector<double> g, torch::Tensor lms, torch::Tensor lmm, torch::Tensor pimp, torch::Tensor own) {
        TORCH_CHECK(npass == 1 && S.p[0].kind == 0 && g.size() == 5, "fex_contact: TYPE7 has one node-to-segment pass");
        PassArrays& A = S.p[0];
        TORCH_CHECK(lms.numel() == A.nsec && lmm.numel() == A.nm && pimp.numel() == A.nsec, "fex_contact: TYPE7 arrays");
        TORCH_CHECK(own.numel() == 0 || own.numel() == A.nsec, "fex_contact: own");
        X = {lms, lmm, pimp, own};
        for (int q = 0; q < 3; q++)
            TORCH_CHECK(X[q].is_contiguous() && X[q].scalar_type() == torch::kFloat64, "fex_contact: TYPE7 arrays float64");
        A.igap = (int)g[0];
        for (int q = 0; q < 4; q++) A.grule[q] = g[1 + q];
        A.lms = ptr_or_null<double>(lms); A.lmm = ptr_or_null<double>(lmm);
        E.pimp = ptr_or_null<double>(pimp);
        E.own = ptr_or_null<bool>(own);
    }

    // coupled cohesive interfaces: lbs, lbm (nn,) int32 bits of the bonded nodes; pc (nsec,), cbond (nsec,) int8, both empty
    // without the offset of released nodes
    void set_links(torch::Tensor lbs, torch::Tensor lbm, torch::Tensor pc, torch::Tensor cbond) {
        for (auto* t : {&lbs, &lbm}) TORCH_CHECK(t->is_contiguous() && t->scalar_type() == torch::kInt32, "fex_contact: bonded nodes");
        TORCH_CHECK(pc.numel() == cbond.numel() && (pc.numel() == 0 || pc.numel() == S.p[0].nsec) && pc.is_contiguous() &&
                        cbond.is_contiguous(), "fex_contact: release offsets");
        X.insert(X.end(), {lbs, lbm, pc, cbond});
        E.lbs = lbs.data_ptr<int32_t>(); E.lbm = lbm.data_ptr<int32_t>();
        E.pc = ptr_or_null<double>(pc);
        E.cbond = ptr_or_null<int8_t>(cbond);
    }

    // gap rule of each design of a batch (n, 4): gap_min, scale, largest gap, mesh fraction; after set_designs
    void set_gaps(torch::Tensor g) {
        TORCH_CHECK(npass == 1 && g.is_contiguous() && g.scalar_type() == torch::kFloat64 && g.numel() == 4 * (int64_t)nrow,
                    "fex_contact: a gap rule per design");
        gaps_ = g;
        S.p[0].gruled = S.p[0].des ? g.data_ptr<double>() : nullptr;
    }

    // results of the candidate pairs: on (ncand,) int32, rows (ncand, NR7); at least as long as the candidate list
    void set_rows(torch::Tensor on, torch::Tensor rows) {
        TORCH_CHECK(on.is_contiguous() && on.scalar_type() == torch::kInt32 && rows.is_contiguous() &&
                        rows.scalar_type() == torch::kFloat64 && rows.numel() >= NR7 * on.numel(),
                    "fex_contact: rows of the pairs");
        on_ = on;
        rows_ = rows;
        E.on = on.data_ptr<int32_t>();
        E.rows = rows.data_ptr<double>();
    }

    void check_ready7() const {
        check_ready();
        TORCH_CHECK(E.on && (E.pimp || S.p[0].nsec == 0) && on_.numel() >= C[0][1].numel(), "fex_contact: TYPE7 arrays not set");
    }
};

}  // namespace fexc
