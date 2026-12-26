// =======================================================================================
// fex_joint_bind.h: host-side packing of the joints of fex_joint.h, shared by the CPU and CUDA bindings of the
// line extension (fex_line_cpu.cpp, fex_line_cuda.cpp).
//
// TieBase and FastBase keep the tensors of one block (so that the pointers stay valid) and its settings, written by
// crashproof/explicit/fused_joint.py. Needs torch: host code only.
// =======================================================================================
#pragma once
#include "fex_line_bind.h"
#include "fex_joint.h"

namespace fexl {

constexpr int NTIE = 16, NTIE_T = 25, NFAST = 35, NFAST_T = 33;

// TieBase: tensors and settings of a TiedType2Rupture block.
//   T   0 sec 1 seg 2 nlist 3 nptr 4 nadj (int32) 5 H 6 A 7 k 8 d0 9 side 10 tab 11 f 12 delta 13 dn 14 dtg 15 sig_n
//       16 sig_t 17 sig_eq 18 eint 19 active (bool) 20 t_fail 21 fn_old 22 fs_old 23 fe (ns, 5, 3) 24 dte
//   p   0 ns 1 rupt 2 isym 3 ifiltr 4 dn_max 5 dt_max 6 alpha 7 scale_stress 8 scale_rate 9 scale_dist, 10-12 points and
//       13-15 offsets of the curves sn, st, sr
struct TieBase {
    std::vector<torch::Tensor> T;
    TieParams P;
    TieArrays A;
    TieBase(std::vector<torch::Tensor> t, std::vector<double> p) : T(t) {
        TORCH_CHECK((int)T.size() == NTIE_T && (int)p.size() == NTIE, "fex_joint: tie tensors or settings");
        const int64_t n = P.ns = (int)p[0], nt = T[10].numel();
        P.rupt = (int)p[1]; P.isym = (int)p[2]; P.ifiltr = (int)p[3];
        P.dn_max = p[4]; P.dt_max = p[5]; P.alpha = p[6]; P.ss = p[7]; P.sr = p[8]; P.sd = p[9];
        for (int k = 0; k < 3; k++) {
            P.n[k] = (int)p[10 + k]; P.o[k] = (int)p[13 + k];
            TORCH_CHECK(P.n[k] >= (k < 2 ? 1 : 0) && P.o[k] >= 0 && P.o[k] + 2 * P.n[k] <= nt, "fex_joint: tie curve");
        }
        A.nb = (int)T[2].numel();
        A.sec = ptr<int32_t>(T[0], n); A.seg = ptr<int32_t>(T[1], 4 * n); A.nlist = ptr<int32_t>(T[2], A.nb);
        A.nptr = ptr<int32_t>(T[3], A.nb + 1); A.nadj = ptr<int32_t>(T[4], 5 * n);
        A.H = ptr<double>(T[5], 4 * n); A.A = ptr<double>(T[6], n); A.k = ptr<double>(T[7], n);
        A.d0 = ptr<double>(T[8], 3 * n); A.side = ptr<double>(T[9], n); A.tab = ptr<double>(T[10], nt);
        A.f = ptr<double>(T[11], 3 * n); A.delta = ptr<double>(T[12], 3 * n); A.dn = ptr<double>(T[13], n);
        A.dtg = ptr<double>(T[14], n); A.sig_n = ptr<double>(T[15], n); A.sig_t = ptr<double>(T[16], n);
        A.sig_eq = ptr<double>(T[17], n); A.eint = ptr<double>(T[18], n); A.active = ptr<bool>(T[19], n);
        A.t_fail = ptr<double>(T[20], n); A.fn_old = ptr<double>(T[21], 12 * n); A.fs_old = ptr<double>(T[22], 3 * n);
        A.fe = ptr<double>(T[23], 15 * n); A.dte = ptr<double>(T[24], n);
    }
    TieArrays with_nodes(const torch::Tensor& X0, const torch::Tensor& u, const torch::Tensor& v, const torch::Tensor& fint) const {
        TieArrays S = A;
        S.X0 = node(X0); S.u = node(u); S.v = node(v); S.fint = node(fint); S.mass = nullptr;
        return S;
    }
    TieArrays with_mass(const torch::Tensor& mass) const {
        TieArrays S = A;
        S.mass = node(mass);
        return S;
    }
};

// FastBase: tensors and settings of a Fasteners block.
//   T   0 cn 1 ca 2 cb 3 nlist 4 nptr 5 nadj (int32) 6 cw 7 rF0 8 nconn 9 E0 10 d0l 11 R 12 xprev 13 cg (nc, 15) 14 f 15 m
//       16 u 17 phi 18 d 19 crit 20 ubar0 21 ubar_max 22 F0 23 eint 24 edis 25 ese 26 t_fail 27 Fn (ne, 2, nk, 3) 28 pd_old
//       29 f3_old 30 dte 31 initiated 32 active (bool)
//   p   0 nc 1 nk 2 ne 3 evo 4 removes 5 fails, 6-11 stiffness of the six components, 12-15 fn_max fs_max mr_max mt_max,
//       16-19 their exponents, 20-25 mot, 26-31 aff, 32 du 33 alpha 34 G
struct FastBase {
    std::vector<torch::Tensor> T;
    FastParams P;
    FastArrays A;
    FastBase(std::vector<torch::Tensor> t, std::vector<double> p) : T(t) {
        TORCH_CHECK((int)T.size() == NFAST_T && (int)p.size() == NFAST, "fex_joint: fastener tensors or settings");
        const int64_t nc = P.nc = (int)p[0], nk = P.nk = (int)p[1], n = P.ne = (int)p[2];
        P.evo = (int)p[3]; P.removes = (int)p[4]; P.fails = (int)p[5]; P.pd = 0;
        for (int i = 0; i < 6; i++) { P.k[i] = p[6 + i]; P.mot[i] = p[20 + i]; P.aff[i] = p[26 + i]; }
        for (int i = 0; i < 4; i++) { P.fmax[i] = p[12 + i]; P.ex[i] = p[16 + i]; }
        P.du = p[32]; P.alpha = p[33]; P.G = p[34];
        A = FastArrays{};
        A.nb = (int)T[3].numel();
        A.cn = ptr<int32_t>(T[0], nc * nk); A.ca = ptr<int32_t>(T[1], n); A.cb = ptr<int32_t>(T[2], n);
        A.nlist = ptr<int32_t>(T[3], A.nb); A.nptr = ptr<int32_t>(T[4], A.nb + 1); A.nadj = ptr<int32_t>(T[5], 2 * nk * n);
        A.cw = ptr<double>(T[6], nc * nk); A.rF0 = ptr<double>(T[7], 3 * nc); A.nconn = ptr<double>(T[8], nc);
        A.E0 = ptr<double>(T[9], 9 * n); A.d0l = ptr<double>(T[10], 3 * n); A.R = ptr<double>(T[11], 9 * nc);
        A.xprev = ptr<double>(T[12], 3 * nc * nk); A.cg = ptr<double>(T[13], 15 * nc); A.f = ptr<double>(T[14], 3 * n);
        A.m = ptr<double>(T[15], 3 * n); A.u = ptr<double>(T[16], 3 * n); A.phi = ptr<double>(T[17], 3 * n);
        A.d = ptr<double>(T[18], n); A.crit = ptr<double>(T[19], n); A.ubar0 = ptr<double>(T[20], n);
        A.ubar_max = ptr<double>(T[21], n); A.F0 = ptr<double>(T[22], n); A.eint = ptr<double>(T[23], n);
        A.edis = ptr<double>(T[24], n); A.ese = ptr<double>(T[25], n); A.t_fail = ptr<double>(T[26], n);
        A.Fn = ptr<double>(T[27], 6 * nk * n); A.pd_old = ptr<double>(T[28], n); A.f3_old = ptr<double>(T[29], n);
        A.dte = ptr<double>(T[30], n); A.initiated = ptr<bool>(T[31], n); A.active = ptr<bool>(T[32], n);
    }
    // pd: adjustments of a pretension (ne,), or empty
    std::pair<FastParams, FastArrays> with_nodes(const torch::Tensor& X0, const torch::Tensor& u, const torch::Tensor& v,
                                                 const torch::Tensor& fint, const torch::Tensor& pd) const {
        FastParams Q = P;
        FastArrays S = A;
        S.X0 = node(X0); S.uu = node(u); S.v = node(v); S.fint = node(fint);
        S.pd = ptr<double>(pd, P.ne, true);
        Q.pd = S.pd != nullptr;
        return {Q, S};
    }
    // lam: largest element bound at the nodes (nn,), or empty
    FastArrays with_mass(const torch::Tensor& X0, const torch::Tensor& u, const torch::Tensor& mass, const torch::Tensor& lam) const {
        FastArrays S = A;
        S.X0 = node(X0); S.uu = node(u); S.mass = node(mass); S.lam = lam.numel() ? node(lam) : nullptr;
        return S;
    }
};

}  // namespace fexl
