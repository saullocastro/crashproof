// =======================================================================================
// fex_contact_bind.h: host-side packing shared by the CPU and CUDA bindings of fex_contact.h.
//
// T25Base keeps the tensors of the passes of one TYPE25 interface (so the pointers stay
// valid), their candidate lists and the gather lists; the CPU (fex_contact_cpu.cpp) and CUDA
// (fex_contact_cuda.cpp) modules derive the class Type25Kernels exposed to Python
// (crashproof/explicit/fused_contact.py) from it. Needs torch (fex_torch.h): host code only.
// =======================================================================================
#pragma once
#include "fex_torch.h"
#include <vector>
#include "fex_contact.h"
#include "fex_design_bind.h"

namespace fexc {

constexpr int NPARAM = 17;
constexpr int NPASS_T = 32;

// make_params: T25Params from the flat settings vector of FusedType25._params:
//   0 istf 1 stfac 2 stmin 3 stmax 4 stfac_mdt 5 ifric 6 has_fric 7 fric 8-12 C1..C5
//   13 vis_s 14 inacti 15 ishape 16 pen_jump (0 off, 1 stiffness law, 2 shift)
inline T25Params make_params(const std::vector<double>& p) {
    TORCH_CHECK((int)p.size() == NPARAM, "fex_contact: expected ", NPARAM, " settings");
    T25Params P;
    P.istf = (int)p[0]; P.stfac = p[1]; P.stmin = p[2]; P.stmax = p[3]; P.stfac_mdt = p[4];
    P.ifric = (int)p[5]; P.has_fric = (int)p[6]; P.fric = p[7];
    P.C1 = p[8]; P.C2 = p[9]; P.C3 = p[10]; P.C4 = p[11]; P.C5 = p[12];
    P.vis_s = p[13]; P.inacti = (int)p[14]; P.ishape = (int)p[15]; P.pen_jump = (int)p[16];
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
//   30 pshift 31 kimp (float64)
// flags: kind, has_excl, has_piece, has_dedupe
struct T25Base {
    T25Params P;
    std::vector<std::vector<torch::Tensor>> T;   // per pass: static, state and output tensors
    std::vector<std::vector<torch::Tensor>> C;   // per pass: cptr, cj, ci
    std::vector<torch::Tensor> GT;               // gather: nptr, ent_a, ent_b
    std::vector<torch::Tensor> D;                // designs of the secondary entities (set_designs)
    int nrow = 1;                                // rows of the increment table
    PassSet S;
    GatherArrays G;
    int npass = 0;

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

}  // namespace fexc
