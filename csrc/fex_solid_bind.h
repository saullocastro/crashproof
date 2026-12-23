// =======================================================================================
// fex_solid_bind.h: host-side packing shared by the CPU and CUDA bindings of fex_solid.h.
//
// HexBlockBase and CohBlockBase keep the element tensors of one Hex8R or Cohesive8 block (so
// the pointers stay valid) and the block settings; the CPU (fex_solid_cpu.cpp) and CUDA
// (fex_solid_cuda.cpp) modules derive the classes HexBlock and CohBlock exposed to Python
// (crashproof/explicit/fused_solid.py) from them. Needs torch/extension.h: host code only.
// =======================================================================================
#pragma once
#ifdef FEX_TORCH_LIGHT
// only the tensor class and its pybind11 caster (the CUDA binding: about half the compile time of
// torch/extension.h, which pulls in all of ATen, autograd and torch::nn)
#include <ATen/core/Tensor.h>
#include <torch/csrc/utils/pybind.h>
namespace torch {
using at::Tensor;
constexpr auto kFloat64 = at::kDouble;  // as in torch/types.h
}  // namespace torch
#else
#include <torch/extension.h>
#endif
#include <vector>
#include "fex_solid.h"

namespace fexv {

// Settings vector of the Hex8R block (FusedHex8R._params):
//   0 ne 1 nsv 2 hg 3 su 4 grad 5 bvf 6 len 7 icpre 8 h 9 hq 10 hs 11 dn 12 b_lin 13 b_quad 14 cs
//   material from 15: 15 type 16 E 17 nu 18 rho 19 G 20 K 21 lam 22 wave 23 pres 24 rm
//   25 maxit 26 tol 27 htype 28 a 29 b 30 n 31 eps_max 32 sig_max 33 c 34 eps_dot0 35 icc
//   36 vp 37 nrate 38 logi 39.. rates (MAXRATE) then off (MAXRATE + 1)
//   then (Hex8R only, entries NHEXPAR, NHEXPAR + 1) hgpl, hgmin
constexpr int NHEXPAR = 39 + 2 * MAXRATE + 1;
constexpr int NHEX_T = 23;
// Material extension (MatExt), the last NMATX entries of every settings vector:
//   0 therm 1 tm 2 t_ref 3 t_melt 4 heat 5 fm 6 k0 7 nsv 8 i_eps 9 i_lc 10 i_sig 11 i_crit
//   12 ccur 13 npts 14 ti 15 hsplit 16 csrc 17 nmech 18 comb 19 del 20 i_D 21 i_W 22 dmax
//   23 visc, then per mechanism k (16 entries from 24 + 16 k): ini evo kind soft ftoff ks
//   d1 d2 d3 d4 d5 jtm jtr jed0 val alpha; then c10 c01 d1 (Neo-Hooke / Mooney-Rivlin, not read);
//   then NHYPX entries of the hyperelastic materials, Prony series and Mullins effect (from
//   NMATX0, MatExt): 0 hb 1 hw 2 nt 3 hvol 4 nd 5 np 6 pdf 7 hK 8 hDab 9 omg 10 omk 11 mr 12 mm
//   13 mbeta 14 mrsp, per term k < MAXHT (from 15 + 5 k) hti htj tc t1 t2, per volumetric term
//   k < MAXHD (from 15 + 5 MAXHT + 4 k) dex dc1 dc2 dD, per Prony term k < MAXPRONY (from
//   15 + 5 MAXHT + 4 MAXHD + 7 k) ptau pg pk pg2 pk2 pg4 pk4;
//   then NFAILX entries of the failure criteria of a FailureMaterial (from NMATX0 + NHYPX):
//   0 ncrit 1 fsoft 2 fmode, then per criterion c (4 entries from 3 + 4 c) ctype cic cdel cpoff
constexpr int NMATX0 = 24 + 16 * MAXMECH + 3;
constexpr int NHYPX = 15 + 5 * MAXHT + 4 * MAXHD + 7 * MAXPRONY;
constexpr int NFAILX = 3 + 4 * MAXCRIT;
constexpr int NMATX = NMATX0 + NHYPX + NFAILX;
inline MatExt parse_ext(const double* x) {
    MatExt X;
    X.therm = (int)x[0]; X.tm = x[1]; X.t_ref = x[2]; X.t_melt = x[3]; X.heat = x[4];
    X.fm = (int)x[5]; X.k0 = (int)x[6]; X.nsv = (int)x[7]; X.i_eps = (int)x[8]; X.i_lc = (int)x[9];
    X.i_sig = (int)x[10]; X.i_crit = (int)x[11]; X.ccur = (int)x[12]; X.npts = (int)x[13]; X.ti = (int)x[14];
    X.hsplit = (int)x[15]; X.csrc = (int)x[16]; X.nmech = (int)x[17]; X.comb = (int)x[18]; X.del = (int)x[19];
    X.i_D = (int)x[20]; X.i_W = (int)x[21]; X.dmax = x[22]; X.visc = x[23];
    for (int k = 0; k < MAXMECH; k++) {
        const double* y = x + 24 + 16 * k;
        X.ini[k] = (int)y[0]; X.evo[k] = (int)y[1]; X.kind[k] = (int)y[2]; X.soft[k] = (int)y[3];
        X.ftoff[k] = (int)y[4]; X.ks[k] = y[5];
        for (int j = 0; j < 5; j++) X.d[k][j] = y[6 + j];
        X.jtm[k] = y[11]; X.jtr[k] = y[12]; X.jed0[k] = y[13]; X.val[k] = y[14]; X.alpha[k] = y[15];
    }
    X.c10 = x[24 + 16 * MAXMECH]; X.c01 = x[25 + 16 * MAXMECH]; X.d1 = x[26 + 16 * MAXMECH];
    const double* h = x + NMATX0;
    X.hb = (int)h[0]; X.hw = (int)h[1]; X.nt = (int)h[2]; X.hvol = (int)h[3]; X.nd = (int)h[4];
    X.np = (int)h[5]; X.pdf = (int)h[6]; X.hK = h[7]; X.hDab = h[8]; X.omg = h[9]; X.omk = h[10];
    X.mr = h[11]; X.mm = h[12]; X.mbeta = h[13]; X.mrsp = h[14];
    for (int k = 0; k < MAXHT; k++) {
        const double* y = h + 15 + 5 * k;
        X.hti[k] = (int)y[0]; X.htj[k] = (int)y[1]; X.tc[k] = y[2]; X.t1[k] = y[3]; X.t2[k] = y[4];
    }
    for (int k = 0; k < MAXHD; k++) {
        const double* y = h + 15 + 5 * MAXHT + 4 * k;
        X.dex[k] = (int)y[0]; X.dc1[k] = y[1]; X.dc2[k] = y[2]; X.dD[k] = y[3];
    }
    for (int k = 0; k < MAXPRONY; k++) {
        const double* y = h + 15 + 5 * MAXHT + 4 * MAXHD + 7 * k;
        X.ptau[k] = y[0]; X.pg[k] = y[1]; X.pk[k] = y[2]; X.pg2[k] = y[3]; X.pk2[k] = y[4]; X.pg4[k] = y[5];
        X.pk4[k] = y[6];
    }
    TORCH_CHECK(X.nt >= 0 && X.nt <= MAXHT && X.nd >= 0 && X.nd <= MAXHD && X.np >= 0 && X.np <= MAXPRONY,
                "fex_solid: hyperelastic terms");
    const double* f = x + NMATX0 + NHYPX;       // failure criteria of the FailureMaterial
    X.ncrit = (int)f[0]; X.fsoft = (int)f[1]; X.fmode = (int)f[2];
    for (int c = 0; c < MAXCRIT; c++) {
        X.ctype[c] = (int)f[3 + 4 * c]; X.cic[c] = (int)f[4 + 4 * c];
        X.cdel[c] = (int)f[5 + 4 * c]; X.cpoff[c] = (int)f[6 + 4 * c];
    }
    TORCH_CHECK(X.nmech >= 0 && X.nmech <= MAXMECH, "fex_solid: damage mechanisms");
    TORCH_CHECK(!X.fm || (X.nsv <= MAXSVS && X.ncrit >= 1 && X.ncrit <= MAXCRIT && X.fmode >= 1 && X.fmode <= 3),
                "fex_solid: FailureMaterial state variables and criteria");
    for (int c = 0; X.fm && c < X.ncrit; c++)
        TORCH_CHECK(X.ctype[c] >= 0 && X.ctype[c] <= 4 && X.cic[c] > 0 && X.cic[c] < X.nsv &&
                    (X.ctype[c] != 0 || (X.nmech >= 1 && X.cic[c] == X.i_crit)), "fex_solid: failure criterion");
    return X;
}
constexpr int NCOHPAR = 13;
constexpr int NCOH_T = 20;

inline HexParams make_hex_params(const std::vector<double>& p) {
    TORCH_CHECK((int)p.size() == NHEXPAR + 2 + NMATX, "fex_solid: expected ", NHEXPAR + 2 + NMATX,
                " Hex8R settings");
    HexParams P;
    bool hx = true;
    P.hgpl = hx ? (int)p[NHEXPAR] : 0;
    P.hgmin = hx ? p[NHEXPAR + 1] : 0.;
    P.ne = (int)p[0]; P.nsv = (int)p[1]; P.hg = (int)p[2]; P.su = (int)p[3]; P.grad = (int)p[4];
    P.bvf = (int)p[5]; P.len = (int)p[6]; P.icpre = (int)p[7];
    P.h = p[8]; P.hq = p[9]; P.hs = p[10]; P.dn = p[11]; P.b_lin = p[12]; P.b_quad = p[13]; P.cs = p[14];
    SolidMat& M = P.m;
    M.type = (int)p[15]; M.E = p[16]; M.nu = p[17]; M.rho = p[18]; M.G = p[19]; M.K = p[20]; M.lam = p[21];
    M.wave = p[22]; M.pres = (int)p[23]; M.rm = (int)p[24]; M.maxit = (int)p[25]; M.tol = p[26];
    M.htype = (int)p[27]; M.a = p[28]; M.b = p[29]; M.n = p[30]; M.eps_max = p[31]; M.sig_max = p[32];
    M.c = p[33]; M.eps_dot0 = p[34]; M.icc = (int)p[35]; M.vp = (int)p[36]; M.nrate = (int)p[37];
    M.logi = (int)p[38];
    for (int k = 0; k < MAXRATE; k++) M.rates[k] = p[39 + k];
    for (int k = 0; k <= MAXRATE; k++) M.off[k] = (int)p[39 + MAXRATE + k];
    M.x = parse_ext(p.data() + NHEXPAR + 2);
    TORCH_CHECK(P.nsv >= 0 && P.nsv <= MAXSVS, "fex_solid: state variables");
    const int hsv = M.x.hw == 1 ? 15 + 10 * M.x.np : (M.x.hw == 2 ? 4 : 2);
    TORCH_CHECK(M.type == 0 || P.nsv == (M.type == 2 ? hsv : (M.type == 3 ? 7 + 7 * M.x.np :
                                         (M.x.fm ? M.x.nsv : (M.x.therm ? 5 : 4)))),
                "fex_solid: state variables of the material");
    TORCH_CHECK(M.type != 2 || (M.x.nt >= 1 && (M.x.hvol != 0 || M.x.nd >= 1)), "fex_solid: hyperelastic terms");
    TORCH_CHECK(M.htype == 0 || (M.nrate >= 1 && M.nrate <= MAXRATE), "fex_solid: number of curves");
    return P;
}

// HexBlockBase: element tensors (kept alive) and settings of a Hex8R block.
//   elem  19 contiguous tensors on the device of the module (shapes in fex_solid.h):
//          0 conn  1 nlist  2 nptr  3 nadj                         int32
//          4 sig  5 sig_loc  6 sv  7 hgs  8 eint  9 ehg 10 evd 11 edis 12 V   float64
//         13 active                                                bool
//         14 V0 15 J0ci 16 E0 17 a0 18 tab                         float64
//         19 fe (ne, 8, 3) 20 dte (ne,) 21 edmd (ne,)              float64
//         22 b0V (ne, 8, 3) (hyperelastic, 'fb'; else empty)        float64
struct HexBlockBase {
    std::vector<torch::Tensor> T;
    HexParams P;
    HexArrays A;
    HexBlockBase(std::vector<torch::Tensor> elem, std::vector<double> p) : T(elem), P(make_hex_params(p)) {
        TORCH_CHECK((int)T.size() == NHEX_T, "fex_solid: expected ", NHEX_T, " Hex8R tensors");
        for (auto& t : T) TORCH_CHECK(t.is_contiguous(), "fex_solid: tensors must be contiguous");
        TORCH_CHECK(T[0].numel() == 8 * P.ne && T[4].numel() == 6 * P.ne && T[7].numel() == 12 * P.ne,
                    "fex_solid: Hex8R element count");
        TORCH_CHECK(T[6].numel() == P.nsv * P.ne && T[19].numel() == 24 * P.ne && T[20].numel() == P.ne,
                    "fex_solid: Hex8R state variables");
        A.conn = T[0].data_ptr<int32_t>(); A.nlist = T[1].data_ptr<int32_t>();
        A.nptr = T[2].data_ptr<int32_t>(); A.nadj = T[3].data_ptr<int32_t>();
        A.nb = (int)T[1].numel();
        A.sig = T[4].data_ptr<double>(); A.sig_loc = T[5].data_ptr<double>();
        A.sv = P.nsv ? T[6].data_ptr<double>() : nullptr;
        A.hgs = T[7].data_ptr<double>(); A.eint = T[8].data_ptr<double>(); A.ehg = T[9].data_ptr<double>();
        A.evd = T[10].data_ptr<double>(); A.edis = T[11].data_ptr<double>(); A.V = T[12].data_ptr<double>();
        A.active = T[13].data_ptr<bool>();
        A.V0 = T[14].data_ptr<double>(); A.J0ci = T[15].data_ptr<double>(); A.E0 = T[16].data_ptr<double>();
        A.a0 = T[17].data_ptr<double>();
        A.tab = T[18].numel() ? T[18].data_ptr<double>() : nullptr;
        A.fe = T[19].data_ptr<double>(); A.dte = T[20].data_ptr<double>();
        TORCH_CHECK(T[21].numel() == P.ne, "fex_solid: Hex8R edmd");
        A.edmd = T[21].data_ptr<double>();
        TORCH_CHECK(P.m.type != 2 || P.grad != 0 || T[22].numel() == 24 * P.ne, "fex_solid: Hex8R b0V");
        A.b0V = T[22].numel() ? T[22].data_ptr<double>() : nullptr;
    }
    HexArrays with_nodes(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint) const {
        for (auto* t : {&X0, &u, &v, &fint})
            TORCH_CHECK(t->is_contiguous() && t->scalar_type() == torch::kFloat64, "fex_solid: node tensors");
        HexArrays S = A;
        S.X0 = X0.data_ptr<double>(); S.u = u.data_ptr<double>(); S.v = v.data_ptr<double>();
        S.fint = fint.data_ptr<double>();
        return S;
    }
};

// Settings of the Cohesive8 block (FusedCohesive8._params):
//   0 ne 1 mixed 2 ndel 3 areai 4 frame 5 EN 6 ES 7 GIC 8 GIIC 9 d0n 10 d0s 11 eta 12 alpha
inline CohParams make_coh_params(const std::vector<double>& p) {
    TORCH_CHECK((int)p.size() == NCOHPAR, "fex_solid: expected ", NCOHPAR, " Cohesive8 settings");
    CohParams P;
    P.ne = (int)p[0]; P.mixed = (int)p[1]; P.ndel = (int)p[2]; P.areai = (int)p[3]; P.frame = (int)p[4];
    P.EN = p[5]; P.ES = p[6]; P.GIC = p[7]; P.GIIC = p[8]; P.d0n = p[9]; P.d0s = p[10]; P.eta = p[11];
    P.alpha = p[12];
    return P;
}

// CohBlockBase: element tensors and settings of a Cohesive8 block.
//   elem  20 contiguous tensors:
//          0 conn  1 nlist  2 nptr  3 nadj                         int32
//          4 dref  5 A0g  6 wa                                     float64 (set-up values)
//          7 delta  8 trac  9 kappa 10 D 11 eint 12 ese           float64
//         13 failed 14 active                                      bool
//         15 fe 16 rows 17 S 18 dte                                float64
//         19 (unused, empty)
struct CohBlockBase {
    std::vector<torch::Tensor> T;
    CohParams P;
    CohArrays A;
    CohBlockBase(std::vector<torch::Tensor> elem, std::vector<double> p) : T(elem), P(make_coh_params(p)) {
        TORCH_CHECK((int)T.size() == NCOH_T, "fex_solid: expected ", NCOH_T, " Cohesive8 tensors");
        for (auto& t : T) TORCH_CHECK(t.is_contiguous(), "fex_solid: tensors must be contiguous");
        TORCH_CHECK(T[0].numel() == 8 * P.ne && T[7].numel() == 12 * P.ne && T[15].numel() == 24 * P.ne &&
                    T[16].numel() == 8 * P.ne && T[18].numel() == P.ne, "fex_solid: Cohesive8 element count");
        A.conn = T[0].data_ptr<int32_t>(); A.nlist = T[1].data_ptr<int32_t>();
        A.nptr = T[2].data_ptr<int32_t>(); A.nadj = T[3].data_ptr<int32_t>();
        A.nb = (int)T[1].numel();
        A.dref = T[4].data_ptr<double>(); A.A0g = T[5].data_ptr<double>(); A.wa = T[6].data_ptr<double>();
        A.delta = T[7].data_ptr<double>(); A.trac = T[8].data_ptr<double>(); A.kappa = T[9].data_ptr<double>();
        A.D = T[10].data_ptr<double>(); A.eint = T[11].data_ptr<double>(); A.ese = T[12].data_ptr<double>();
        A.failed = T[13].data_ptr<bool>(); A.active = T[14].data_ptr<bool>();
        A.fe = T[15].data_ptr<double>(); A.rows = T[16].data_ptr<double>(); A.S = T[17].data_ptr<double>();
        A.dte = T[18].data_ptr<double>();
        A.X0 = A.u = A.mass = nullptr; A.fint = nullptr;
    }
    CohArrays with_nodes(torch::Tensor X0, torch::Tensor u, torch::Tensor fint, torch::Tensor mass) const {
        for (auto* t : {&X0, &u, &fint, &mass})
            TORCH_CHECK(t->is_contiguous() && t->scalar_type() == torch::kFloat64, "fex_solid: node tensors");
        CohArrays S = A;
        S.X0 = X0.data_ptr<double>(); S.u = u.data_ptr<double>(); S.fint = fint.data_ptr<double>();
        S.mass = mass.data_ptr<double>();
        return S;
    }
};

// Settings vector of the TShell8 block (FusedTShell8._params):
//   0 ne 1 N 2 nsv 3 grad 4 len 5 ero 6 dn 7 b_lin 8 b_quad 9 cs 10 nub 11 cap 12 dtf
//   13.. zeta (MAXNT), w (MAXNT), then the material as entries 15.. of the Hex8R vector,
//   then (optional, 2 entries) hgpl, hgmin (absent: 'elastic')
constexpr int NTSHPAR = 13 + 2 * MAXNT + (NHEXPAR - 15);
constexpr int NTSH_T = 22;

inline TshParams make_tsh_params(const std::vector<double>& p) {
    TORCH_CHECK((int)p.size() == NTSHPAR + 2 + NMATX, "fex_solid: expected ", NTSHPAR + 2 + NMATX,
                " TShell8 settings");
    TshParams P;
    bool hx = true;
    P.hgpl = hx ? (int)p[NTSHPAR] : 0;
    P.hgmin = hx ? p[NTSHPAR + 1] : 0.;
    P.ne = (int)p[0]; P.N = (int)p[1]; P.nsv = (int)p[2]; P.grad = (int)p[3]; P.len = (int)p[4];
    P.ero = (int)p[5]; P.dn = p[6]; P.b_lin = p[7]; P.b_quad = p[8]; P.cs = p[9]; P.nub = p[10];
    P.cap = p[11]; P.dtf = p[12];
    for (int k = 0; k < MAXNT; k++) { P.zeta[k] = p[13 + k]; P.w[k] = p[13 + MAXNT + k]; }
    // material: the same layout as entries 15.. of the Hex8R settings
    std::vector<double> h(NHEXPAR + 2 + NMATX, 0.);
    for (int k = 15; k < NHEXPAR; k++) h[k] = p[13 + 2 * MAXNT + k - 15];
    for (int k = 0; k < NMATX; k++) h[NHEXPAR + 2 + k] = p[p.size() - NMATX + k];
    h[1] = p[2];
    P.m = make_hex_params(h).m;
    TORCH_CHECK(P.N >= 1 && P.N <= MAXNT, "fex_solid: TShell8 points");
    TORCH_CHECK(P.nsv >= 0 && P.nsv <= MAXSVS, "fex_solid: state variables");
    return P;
}

// TshBlockBase: element tensors and settings of a TShell8 block.
//   elem  22 contiguous tensors:
//          0 conn  1 nlist  2 nptr  3 nadj                         int32
//          4 sig  5 sig_loc (ne, N, 6)  6 sv (ne, N, nsv)  7 hgs  8 eint  9 ehg 10 evd
//         11 edis 12 V                                             float64
//         13 active  14 failed_pts (ne, N)                         bool
//         15 V0 16 J0ci 17 E0 18 a0 19 tab                         float64
//         20 fe (ne, 8, 3) 21 dte (ne,)                            float64
struct TshBlockBase {
    std::vector<torch::Tensor> T;
    TshParams P;
    TshArrays A;
    TshBlockBase(std::vector<torch::Tensor> elem, std::vector<double> p) : T(elem), P(make_tsh_params(p)) {
        TORCH_CHECK((int)T.size() == NTSH_T, "fex_solid: expected ", NTSH_T, " TShell8 tensors");
        for (auto& t : T) TORCH_CHECK(t.is_contiguous(), "fex_solid: tensors must be contiguous");
        TORCH_CHECK(T[0].numel() == 8 * P.ne && T[4].numel() == 6 * P.N * P.ne && T[7].numel() == 12 * P.ne &&
                    T[6].numel() == P.nsv * P.N * P.ne && T[14].numel() == P.N * P.ne &&
                    T[20].numel() == 24 * P.ne && T[21].numel() == P.ne, "fex_solid: TShell8 element count");
        A.conn = T[0].data_ptr<int32_t>(); A.nlist = T[1].data_ptr<int32_t>();
        A.nptr = T[2].data_ptr<int32_t>(); A.nadj = T[3].data_ptr<int32_t>();
        A.nb = (int)T[1].numel();
        A.sig = T[4].data_ptr<double>(); A.sig_loc = T[5].data_ptr<double>();
        A.sv = P.nsv ? T[6].data_ptr<double>() : nullptr;
        A.hgs = T[7].data_ptr<double>(); A.eint = T[8].data_ptr<double>(); A.ehg = T[9].data_ptr<double>();
        A.evd = T[10].data_ptr<double>(); A.edis = T[11].data_ptr<double>(); A.V = T[12].data_ptr<double>();
        A.active = T[13].data_ptr<bool>(); A.failed = T[14].data_ptr<bool>();
        A.V0 = T[15].data_ptr<double>(); A.J0ci = T[16].data_ptr<double>(); A.E0 = T[17].data_ptr<double>();
        A.a0 = T[18].data_ptr<double>();
        A.tab = T[19].numel() ? T[19].data_ptr<double>() : nullptr;
        A.fe = T[20].data_ptr<double>(); A.dte = T[21].data_ptr<double>();
    }
    TshArrays with_nodes(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint) const {
        for (auto* t : {&X0, &u, &v, &fint})
            TORCH_CHECK(t->is_contiguous() && t->scalar_type() == torch::kFloat64, "fex_solid: node tensors");
        TshArrays S = A;
        S.X0 = X0.data_ptr<double>(); S.u = u.data_ptr<double>(); S.v = v.data_ptr<double>();
        S.fint = fint.data_ptr<double>();
        return S;
    }
};

// Settings vector of the Tet4 block (FusedTet4._params):
//   0 ne 1 nsv 2 su 3 bvf 4 ero 5 b_lin 6 b_quad 7 cs 8 dtf, then the material as entries
//   15.. of the Hex8R vector
constexpr int NTETPAR = 9 + (NHEXPAR - 15);
constexpr int NTET_T = 22;

inline TetParams make_tet_params(const std::vector<double>& p) {
    TORCH_CHECK((int)p.size() == NTETPAR + NMATX, "fex_solid: expected ", NTETPAR + NMATX, " Tet4 settings");
    TetParams P;
    P.ne = (int)p[0]; P.nsv = (int)p[1]; P.su = (int)p[2]; P.bvf = (int)p[3]; P.ero = (int)p[4];
    P.b_lin = p[5]; P.b_quad = p[6]; P.cs = p[7]; P.dtf = p[8];
    std::vector<double> h(NHEXPAR + 2 + NMATX, 0.);
    for (int k = 15; k < NHEXPAR; k++) h[k] = p[9 + k - 15];
    for (int k = 0; k < NMATX; k++) h[NHEXPAR + 2 + k] = p[NTETPAR + k];
    h[1] = p[1];
    P.m = make_hex_params(h).m;
    return P;
}

// TetBlockBase: element tensors and settings of a Tet4 block (pressure = 'element').
//   elem  20 contiguous tensors:
//          0 conn (ne, 4)  1 nlist  2 nptr  3 nadj                 int32
//          4 sig  5 sig_loc (ne, 1, 6)  6 sv (ne, 1, nsv)  7 _dp (ne, 1)  8 eint  9 evd
//         10 edis 11 V                                             float64
//         12 active  13 failed_pts (ne, 1)                         bool
//         14 V0 15 J0i (ne, 3, 3) 16 mfrac (ne, 4) 17 tab           float64
//         18 fe (ne, 4, 3) 19 dte (ne,) 20 edmd (ne,)              float64
//         21 gradX (ne, 1, 4, 3) (hyperelastic; else empty)         float64
struct TetBlockBase {
    std::vector<torch::Tensor> T;
    TetParams P;
    TetArrays A;
    TetBlockBase(std::vector<torch::Tensor> elem, std::vector<double> p) : T(elem), P(make_tet_params(p)) {
        TORCH_CHECK((int)T.size() == NTET_T, "fex_solid: expected ", NTET_T, " Tet4 tensors");
        for (auto& t : T) TORCH_CHECK(t.is_contiguous(), "fex_solid: tensors must be contiguous");
        TORCH_CHECK(T[0].numel() == 4 * P.ne && T[4].numel() == 6 * P.ne && T[6].numel() == P.nsv * P.ne &&
                    T[16].numel() == 4 * P.ne && T[18].numel() == 12 * P.ne && T[19].numel() == P.ne,
                    "fex_solid: Tet4 element count");
        A.conn = T[0].data_ptr<int32_t>(); A.nlist = T[1].data_ptr<int32_t>();
        A.nptr = T[2].data_ptr<int32_t>(); A.nadj = T[3].data_ptr<int32_t>();
        A.nb = (int)T[1].numel();
        A.sig = T[4].data_ptr<double>(); A.sig_loc = T[5].data_ptr<double>();
        A.sv = P.nsv ? T[6].data_ptr<double>() : nullptr;
        A.dp = T[7].data_ptr<double>(); A.eint = T[8].data_ptr<double>(); A.evd = T[9].data_ptr<double>();
        A.edis = T[10].data_ptr<double>(); A.V = T[11].data_ptr<double>();
        A.active = T[12].data_ptr<bool>(); A.failed = T[13].data_ptr<bool>();
        A.V0 = T[14].data_ptr<double>(); A.J0i = T[15].data_ptr<double>(); A.mfrac = T[16].data_ptr<double>();
        A.tab = T[17].numel() ? T[17].data_ptr<double>() : nullptr;
        A.fe = T[18].data_ptr<double>(); A.dte = T[19].data_ptr<double>();
        TORCH_CHECK(T[20].numel() == P.ne, "fex_solid: Tet4 edmd");
        A.edmd = T[20].data_ptr<double>();
        TORCH_CHECK(P.m.type != 2 || T[21].numel() == 12 * P.ne, "fex_solid: Tet4 gradX");
        A.gradX = T[21].numel() ? T[21].data_ptr<double>() : nullptr;
    }
    TetArrays with_nodes(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint) const {
        for (auto* t : {&X0, &u, &v, &fint})
            TORCH_CHECK(t->is_contiguous() && t->scalar_type() == torch::kFloat64, "fex_solid: node tensors");
        TetArrays S = A;
        S.X0 = X0.data_ptr<double>(); S.u = u.data_ptr<double>(); S.v = v.data_ptr<double>();
        S.fint = fint.data_ptr<double>();
        return S;
    }
};

// Settings vector of the point-solid block (FusedPointSolid._params):
//   0 ne 1 nsv 2 kind 3 nen 4 ng 5 su 6 bvf 7 ero 8 vol 9 nodal 10 b_lin 11 b_quad 12 cs 13 dtf,
//   then the material as entries 15.. of the Hex8R vector, then the NMATX extension
constexpr int NPTPAR = 14 + (NHEXPAR - 15);
constexpr int NPT_T = 27;
inline PtParams make_pt_params(const std::vector<double>& p) {
    TORCH_CHECK((int)p.size() == NPTPAR + NMATX, "fex_solid: expected ", NPTPAR + NMATX, " point-solid settings");
    PtParams P;
    P.ne = (int)p[0]; P.nsv = (int)p[1]; P.kind = (int)p[2]; P.nen = (int)p[3]; P.ng = (int)p[4];
    P.su = (int)p[5]; P.bvf = (int)p[6]; P.ero = (int)p[7]; P.vol = (int)p[8]; P.nodal = (int)p[9];
    P.b_lin = p[10]; P.b_quad = p[11]; P.cs = p[12]; P.dtf = p[13];
    std::vector<double> h(NHEXPAR + 2 + NMATX, 0.);
    for (int k = 15; k < NHEXPAR; k++) h[k] = p[14 + k - 15];
    for (int k = 0; k < NMATX; k++) h[NHEXPAR + 2 + k] = p[NPTPAR + k];
    h[1] = p[1];
    P.m = make_hex_params(h).m;
    const int nen[3] = {4, 10, 6}, ng[3] = {1, 4, 6};
    TORCH_CHECK(P.kind >= 0 && P.kind <= 2 && P.nen == nen[P.kind] && P.ng == ng[P.kind],
                "fex_solid: point-solid kind");
    TORCH_CHECK(!P.nodal || P.kind == 0, "fex_solid: nodal pressure of Tet4 only");
    return P;
}

// PtBlockBase: element tensors and settings of a Tet4 (nodal pressure), Tet10M or Penta6 block.
//   elem  27 contiguous tensors:
//          0 conn (ne, nen)  1 nlist  2 nptr  3 nadj               int32
//          4 sig  5 sig_loc (ne, ng, 6)  6 sv (ne, ng, nsv)  7 _dp (ne, ng)  8 eint  9 evd
//         10 edis 11 edmd 12 V                                     float64
//         13 active  14 failed_pts (ne, ng)                        bool
//         15 V0 16 J0i (ne, 3, 3) 17 mfrac (ne, nen) 18 tab 19 gt  float64
//         20 fe (ne, nen, 3) 21 dte (ne,) 22 wk (ne, ng, PTWK) 23 pv 24 vv (ne,) 25 pa (nn,)
//         26 gradX (ne, ng, nen, 3) (hyperelastic; else empty)    float64
struct PtBlockBase {
    std::vector<torch::Tensor> T;
    PtParams P;
    PtArrays A;
    PtBlockBase(std::vector<torch::Tensor> elem, std::vector<double> p) : T(elem), P(make_pt_params(p)) {
        TORCH_CHECK((int)T.size() == NPT_T, "fex_solid: expected ", NPT_T, " point-solid tensors");
        for (auto& t : T) TORCH_CHECK(t.is_contiguous(), "fex_solid: tensors must be contiguous");
        const int ne = P.ne, ng = P.ng, nen = P.nen;
        TORCH_CHECK(T[0].numel() == nen * ne && T[4].numel() == 6 * ng * ne && T[6].numel() == P.nsv * ng * ne &&
                    T[7].numel() == ng * ne && T[14].numel() == ng * ne && T[17].numel() == nen * ne &&
                    T[20].numel() == 3 * nen * ne && T[21].numel() == ne, "fex_solid: point-solid element count");
        TORCH_CHECK(!P.nodal || (T[22].numel() == PTWK * ng * ne && T[23].numel() == ne && T[24].numel() == ne),
                    "fex_solid: nodal pressure work arrays");
        TORCH_CHECK(P.kind != 1 || T[19].numel() == 256, "fex_solid: Tet10M tables");
        TORCH_CHECK(P.kind != 2 || T[19].numel() == 126, "fex_solid: Penta6 tables");
        A.conn = T[0].data_ptr<int32_t>(); A.nlist = T[1].data_ptr<int32_t>();
        A.nptr = T[2].data_ptr<int32_t>(); A.nadj = T[3].data_ptr<int32_t>();
        A.nb = (int)T[1].numel();
        A.sig = T[4].data_ptr<double>(); A.sig_loc = T[5].data_ptr<double>();
        A.sv = P.nsv ? T[6].data_ptr<double>() : nullptr;
        A.dp = T[7].data_ptr<double>(); A.eint = T[8].data_ptr<double>(); A.evd = T[9].data_ptr<double>();
        A.edis = T[10].data_ptr<double>(); A.edmd = T[11].data_ptr<double>(); A.V = T[12].data_ptr<double>();
        A.active = T[13].data_ptr<bool>(); A.failed = T[14].data_ptr<bool>();
        A.V0 = T[15].data_ptr<double>(); A.J0i = T[16].data_ptr<double>(); A.mfrac = T[17].data_ptr<double>();
        A.tab = T[18].numel() ? T[18].data_ptr<double>() : nullptr;
        A.gt = T[19].numel() ? T[19].data_ptr<double>() : nullptr;
        A.fe = T[20].data_ptr<double>(); A.dte = T[21].data_ptr<double>();
        A.wk = T[22].numel() ? T[22].data_ptr<double>() : nullptr;
        A.pv = T[23].numel() ? T[23].data_ptr<double>() : nullptr;
        A.vv = T[24].numel() ? T[24].data_ptr<double>() : nullptr;
        A.pa = T[25].numel() ? T[25].data_ptr<double>() : nullptr;
        TORCH_CHECK(P.m.type != 2 || T[26].numel() == 3 * nen * ng * ne, "fex_solid: point-solid gradX");
        A.gradX = T[26].numel() ? T[26].data_ptr<double>() : nullptr;
    }
    PtArrays with_nodes(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor fint) const {
        for (auto* t : {&X0, &u, &v, &fint})
            TORCH_CHECK(t->is_contiguous() && t->scalar_type() == torch::kFloat64, "fex_solid: node tensors");
        TORCH_CHECK(!P.nodal || T[25].numel() >= X0.numel() / 3, "fex_solid: nodal pressure array");
        PtArrays S = A;
        S.X0 = X0.data_ptr<double>(); S.u = u.data_ptr<double>(); S.v = v.data_ptr<double>();
        S.fint = fint.data_ptr<double>();
        return S;
    }
};
}  // namespace fexv
