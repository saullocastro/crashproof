// =======================================================================================
// fex_joint_bind.h: host-side packing of the joints of fex_joint.h, fex_cohcon.h and fex_connector.h, shared by the CPU and CUDA bindings of the
// line extension (fex_line_cpu.cpp, fex_line_cuda.cpp).
//
// TieBase, FastBase, CcBase and ConnBase keep the tensors of one block (so that the pointers stay valid) and its settings, written by
// crashproof/explicit/fused_joint.py. Needs torch: host code only.
// =======================================================================================
#pragma once
#include "fex_line_bind.h"
#include "fex_joint.h"
#include "fex_cohcon.h"
#include "fex_connector.h"
#include "fex_conn_dt.h"

namespace fexl {

constexpr int NTIE = 16, NTIE_T = 25, NFAST = 35, NFAST_T = 33, NCC = 18, NCC_T = 32, NCONN = 14, NCONN_T = 16;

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

// CcBase: tensors and settings of a CohesiveContact block.
//   T   0 tab (ne, Lf) 1 nlist 2 nptr 3 nadj 4 rtab (ne, Lr) 5 rlist 6 rptr 7 radj (int32) 8 H 9 area 10 cref 11 rw (ne, Lr)
//       12 wk (ne, K) 13 q (ne, K, 3) 14 wm (ne, 4, Km) 15 qm (ne, 4, Km, 3) 16 p_s 17 p_m 18 delta 19 trac 20 kappa 21 D
//       22 eint 23 ese 24 failed 25 active (bool) 26 bond (nn,; bool) 27 fe (ne, Lf, 3) 28 mom (ne, 2, 3) 29 lam_t 30 lam_r
//       (nn,) 31 dte
//   p   0 ne 1 Lf 2 Ls 3 Lr 4 K 5 Km 6 normals 7 frame 8 kmax 9 mixed 10 EN 11 ES 12 GIC 13 GIIC 14 d0n 15 d0s 16 eta 17 alpha
struct CcBase {
    std::vector<torch::Tensor> T;
    CcParams P;
    CcArrays A;
    CcBase(std::vector<torch::Tensor> t, std::vector<double> p) : T(t) {
        TORCH_CHECK((int)T.size() == NCC_T && (int)p.size() == NCC, "fex_joint: cohesive contact tensors or settings");
        const int64_t n = P.ne = (int)p[0], L = P.Lf = (int)p[1];
        P.Ls = (int)p[2]; P.Lr = (int)p[3]; P.K = (int)p[4]; P.Km = (int)p[5]; P.normals = (int)p[6]; P.frame = (int)p[7];
        P.kmax = p[8];
        TORCH_CHECK(L == 5 + (P.normals ? 4 * P.K + 16 * P.Km : 0), "fex_joint: rows of a cohesive pair");
        P.law = fexv::CohParams{};
        P.law.mixed = (int)p[9]; P.law.EN = p[10]; P.law.ES = p[11]; P.law.GIC = p[12]; P.law.GIIC = p[13];
        P.law.d0n = p[14]; P.law.d0s = p[15]; P.law.eta = p[16]; P.law.alpha = p[17];
        A = CcArrays{};
        A.nb = (int)T[1].numel(); A.nr = (int)T[5].numel();
        A.tab = ptr<int32_t>(T[0], L * n); A.nlist = ptr<int32_t>(T[1], A.nb); A.nptr = ptr<int32_t>(T[2], A.nb + 1);
        A.nadj = ptr<int32_t>(T[3], L * n);
        A.rtab = ptr<int32_t>(T[4], P.Lr * n); A.rlist = ptr<int32_t>(T[5], A.nr); A.rptr = ptr<int32_t>(T[6], A.nr + 1);
        A.radj = ptr<int32_t>(T[7], T[7].numel());
        A.H = ptr<double>(T[8], 4 * n); A.area = ptr<double>(T[9], n); A.cref = ptr<double>(T[10], 3 * n);
        A.rw = ptr<double>(T[11], P.Lr * n);
        const int64_t k = P.normals ? P.K * n : 0, m = P.normals ? 4 * P.Km * n : 0;
        A.wk = ptr<double>(T[12], k); A.q = ptr<double>(T[13], 3 * k); A.wm = ptr<double>(T[14], m); A.qm = ptr<double>(T[15], 3 * m);
        A.ps = ptr<double>(T[16], 3 * n); A.pm = ptr<double>(T[17], 3 * n); A.delta = ptr<double>(T[18], 3 * n);
        A.trac = ptr<double>(T[19], 3 * n); A.kappa = ptr<double>(T[20], n); A.D = ptr<double>(T[21], n);
        A.eint = ptr<double>(T[22], n); A.ese = ptr<double>(T[23], n);
        A.failed = ptr<bool>(T[24], n); A.active = ptr<bool>(T[25], n); A.bond = ptr<bool>(T[26], T[26].numel());
        A.fe = ptr<double>(T[27], 3 * L * n); A.mom = ptr<double>(T[28], 6 * n);
        A.lamt = ptr<double>(T[29], T[26].numel()); A.lamr = ptr<double>(T[30], T[26].numel()); A.dte = ptr<double>(T[31], n);
    }
    // w, mint: rotation rates and moments, or empty for a model without rotations
    CcArrays with_nodes(const torch::Tensor& X0, const torch::Tensor& u, const torch::Tensor& w, const torch::Tensor& fint,
                        const torch::Tensor& mint) const {
        CcArrays S = A;
        S.X0 = node(X0); S.u = node(u); S.fint = node(fint);
        S.w = w.numel() ? node(w) : nullptr;
        S.mint = mint.numel() && P.Lr ? node(mint) : nullptr;
        return S;
    }
    // x: positions (nn, 3)
    CcArrays with_mass(const torch::Tensor& x, const torch::Tensor& mass, const torch::Tensor& Ir) const {
        CcArrays S = A;
        S.X0 = node(x); S.mass = node(mass); S.Ir = node(Ir);
        return S;
    }
    // lam: largest element bound at the nodes (nn,), or empty
    CcArrays with_lam(const torch::Tensor& lam) const {
        CcArrays S = A;
        S.lam = lam.numel() ? node(lam) : nullptr;
        return S;
    }
};

// ConnBase: tensors and settings of a Connectors block.
//   T   0 conn (ne, 2) 1 nlist 2 nptr 3 nadj (int32) 4 s0 5 E 6 Eb (ne, 3, 3) 7 u 8 phi 9 f 10 m 11 mv 12 eint 13 ese
//       14 fe 15 me (ne, 2, 3)
//   p   0 ne 1 kind, 2-7 stiffness and 8-13 damping of the six components
struct ConnBase {
    std::vector<torch::Tensor> T;
    ConnParams P;
    ConnArrays A;
    ConnBase(std::vector<torch::Tensor> t, std::vector<double> p) : T(t) {
        TORCH_CHECK((int)T.size() == NCONN_T && (int)p.size() == NCONN, "fex_connector: tensors or settings");
        const int64_t n = P.ne = (int)p[0];
        P.kind = (int)p[1];
        for (int i = 0; i < 6; i++) { P.k[i] = p[2 + i]; P.c[i] = p[8 + i]; }
        A = ConnArrays{};
        A.nb = (int)T[1].numel();
        A.conn = ptr<int32_t>(T[0], 2 * n); A.nlist = ptr<int32_t>(T[1], A.nb); A.nptr = ptr<int32_t>(T[2], A.nb + 1);
        A.nadj = ptr<int32_t>(T[3], 2 * n); A.s0 = ptr<double>(T[4], 3 * n); A.E = ptr<double>(T[5], 9 * n);
        A.Eb = ptr<double>(T[6], 9 * n); A.d = ptr<double>(T[7], 3 * n); A.phi = ptr<double>(T[8], 3 * n);
        A.f = ptr<double>(T[9], 3 * n); A.m = ptr<double>(T[10], 3 * n); A.mv = ptr<double>(T[11], 3 * n);
        A.eint = ptr<double>(T[12], n); A.ese = ptr<double>(T[13], n); A.fe = ptr<double>(T[14], 6 * n);
        A.me = ptr<double>(T[15], 6 * n);
    }
    ConnArrays with_nodes(const torch::Tensor& X0, const torch::Tensor& u, const torch::Tensor& w, const torch::Tensor& fint,
                          const torch::Tensor& mint) const {
        ConnArrays S = A;
        S.X0 = node(X0); S.u = node(u); S.w = node(w); S.fint = node(fint); S.mint = node(mint);
        return S;
    }
    // Tables of the time step (ConnDt), once:
    //   0 kind 1 idx (ne, 2) (int32) 2 body (ne, 2, 5) 3 cptr 4 cnodes 5 cref (int32) 6 Wt 7 Wr 8 St 9 Sr (float64) 10 rptr 11 rnodes
    //   12 nlist 13 nptr 14 nadj (int32) 15 C 16 lam 17 mu 18 lamn 19 mun (nn) 20 dte 21 wi (float64; empty unless all weights are
    //   multiples of the unit matrix)
    std::vector<torch::Tensor> Q;
    ConnDt D;
    void tables(std::vector<torch::Tensor> q) {
        TORCH_CHECK(q.size() == 22, "fex_conn_dt: expected 22 tensors");
        Q = q;
        const int64_t n = P.ne, nc = D.nc = (int)Q[5].numel(), ne = D.ne = (int)Q[4].numel(), nn = Q[18].numel();
        D.nq = (int)Q[12].numel();
        D.kind = ptr<int32_t>(Q[0], 2 * n); D.idx = ptr<int32_t>(Q[1], 2 * n); D.body = ptr<double>(Q[2], 10 * n);
        D.cptr = ptr<int32_t>(Q[3], nc + 1); D.cnodes = ptr<int32_t>(Q[4], ne); D.cref = ptr<int32_t>(Q[5], nc);
        D.Wt = ptr<double>(Q[6], 9 * ne); D.Wr = ptr<double>(Q[7], 9 * ne); D.St = ptr<double>(Q[8], 9 * nc);
        D.Sr = ptr<double>(Q[9], 9 * nc); D.rptr = ptr<int32_t>(Q[10], n + 1); D.rnodes = ptr<int32_t>(Q[11], Q[11].numel());
        D.nlist = ptr<int32_t>(Q[12], D.nq); D.nptr = ptr<int32_t>(Q[13], D.nq + 1); D.nadj = ptr<int32_t>(Q[14], Q[14].numel());
        D.C = ptr<double>(Q[15], 36 * nc); D.lam = ptr<double>(Q[16], n); D.mu = ptr<double>(Q[17], n);
        D.lamn = ptr<double>(Q[18], nn); D.mun = ptr<double>(Q[19], nn); D.dte = ptr<double>(Q[20], n);
        D.wi = ptr<double>(Q[21], 2 * ne, true);
    }
    ConnArrays with_positions(const torch::Tensor& X0, const torch::Tensor& u) const {
        ConnArrays S = A;
        S.X0 = node(X0); S.u = node(u);
        return S;
    }
    ConnDt with_masses(const torch::Tensor& mass, const torch::Tensor& Ir, const torch::Tensor& presc) const {
        TORCH_CHECK(Q.size() == 22, "fex_conn_dt: no tables");
        ConnDt S = D;
        S.mass = node(mass); S.Ir = node(Ir); S.presc = ptr<bool>(presc, 6 * mass.numel());
        return S;
    }
};

}  // namespace fexl
