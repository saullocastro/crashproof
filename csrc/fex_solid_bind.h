// =======================================================================================
// fex_solid_bind.h: host-side packing shared by the CPU and CUDA bindings of fex_solid.h.
//
// HexBlockBase and CohBlockBase keep the element tensors of one Hex8R or Cohesive8 block (so
// the pointers stay valid) and the block settings; the CPU (fex_solid_cpu.cpp) and CUDA
// (fex_solid_cuda.cpp) modules derive the classes HexBlock and CohBlock exposed to Python
// (crashproof/explicit/fused_solid.py) from them. Needs torch/extension.h: host code only.
// =======================================================================================
#pragma once
#include "fex_torch.h"
#include <vector>
#include "fex_solid_ext.h"
#include "fex_design_bind.h"

namespace fexv {
using fexb::check_table;

// Settings vector of the Hex8R block (FusedHex8R._params):
//   0 ne 1 nsv 2 hg 3 su 4 grad 5 bvf 6 len 7 icpre 8 h 9 hq 10 hs 11 dn 12 b_lin 13 b_quad 14 cs
//   material from 15: 15 type 16 E 17 nu 18 rho 19 G 20 K 21 lam 22 wave 23 pres 24 rm
//   25 maxit 26 tol 27 htype 28 a 29 b 30 n 31 eps_max 32 sig_max 33 c 34 eps_dot0 35 icc
//   36 vp 37 nrate 38 logi 39.. rates (MAXRATE) then off (MAXRATE + 1)
//   then (Hex8R only, entries NHEXPAR, NHEXPAR + 1) hgpl, hgmin
constexpr int NHEXPAR = 39 + 2 * MAXRATE + 1;
constexpr int NHEX_T = 23;
constexpr int NCOHPAR = 13;
constexpr int NCOH_T = 20;

// make_hex_params: HexParams of the settings vector p (layout above), with checks.
// Notes:
//   Checks the length of p, the number of state variables against the material type, the
//   hyperelastic terms and the number of hardening curves; an error raises through TORCH_CHECK.
//   Also used by the other blocks to read the material part of their settings.
// References:
//   fused_solid.py, FusedHex8R._params (writes the vector).
inline HexParams make_hex_params(const std::vector<double>& p) {
    TORCH_CHECK((int)p.size() == NHEXPAR + 3 + NMATX, "fex_solid: expected ", NHEXPAR + 3 + NMATX,
                " Hex8R settings");
    HexParams P;
    bool hx = true;
    P.hgpl = hx ? (int)p[NHEXPAR] : 0;
    P.hgmin = hx ? p[NHEXPAR + 1] : 0.;
    P.sb = (int)p[NHEXPAR + 2 + NMATX];
    P.ne = (int)p[0]; P.nsv = (int)p[1]; P.hg = (int)p[2]; P.su = (int)p[3]; P.grad = (int)p[4];
    P.bvf = (int)p[5]; P.len = (int)p[6]; P.icpre = (int)p[7];
    P.h = p[8]; P.hq = p[9]; P.hs = p[10]; P.dn = p[11]; P.b_lin = p[12]; P.b_quad = p[13]; P.cs = p[14];
    SolidMat& M = P.m;
    parse_mat(p.data() + 15, M);
    M.x = parse_ext(p.data() + NHEXPAR + 2);
    TORCH_CHECK(P.nsv >= 0 && P.nsv <= MAXSVS, "fex_solid: state variables");
    const int hsv = M.x.hw == 1 ? 15 + 10 * M.x.np : (M.x.hw == 2 ? 4 : 2);
    TORCH_CHECK(M.type >= 0 && M.type <= 5, "fex_solid: material type");
    TORCH_CHECK(M.type < 4 || P.nsv == (M.type == 4 ? 15 : 8), "fex_solid: state variables of the foam");
    TORCH_CHECK(M.type == 0 || M.type >= 4 || P.nsv == (M.type == 2 ? hsv : (M.type == 3 ? 7 + 7 * M.x.np :
                                         (M.x.fm ? M.x.nsv : (M.x.therm ? 5 : 4)))),
                "fex_solid: state variables of the material");
    TORCH_CHECK(M.type != 2 || (M.x.nt >= 1 && (M.x.hvol != 0 || M.x.nd >= 1)), "fex_solid: hyperelastic terms");
    TORCH_CHECK(M.htype == 0 || (M.nrate >= 1 && M.nrate <= MAXRATE), "fex_solid: number of curves");
    return P;
}

// HexBlockBase: element tensors (kept alive) and settings of a Hex8R block.
//   elem  23 contiguous tensors on the device of the module (shapes in fex_solid.h):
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
    torch::Tensor des;   // design of each element (set_designs), rows of the increment table
    int nrow = 1;
    void set_designs(torch::Tensor d, int64_t n) { fexb::set_rows(A, des, nrow, d, n, P.ne); }
    HexBlockBase(std::vector<torch::Tensor> elem, std::vector<double> p) : T(elem), P(make_hex_params(p)) {
        TORCH_CHECK((int)T.size() == NHEX_T, "fex_solid: expected ", NHEX_T, " Hex8R tensors");
        for (auto& t : T) TORCH_CHECK(t.is_contiguous(), "fex_solid: tensors must be contiguous");
        TORCH_CHECK(T[0].numel() == 8 * P.ne && T[4].numel() == 6 * P.ne && T[7].numel() == (P.hg >= 4 ? (P.hg == 6 ? 25 : 37) : 12) * P.ne,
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
//   then (2 entries) hgpl, hgmin
constexpr int NTSHPAR = 13 + 2 * MAXNT + (NHEXPAR - 15);
constexpr int NTSH_T = 22;

// make_tsh_params: TshParams of the settings vector p (layout above), with checks.
// Notes:
//   The material entries are copied to the layout of the Hex8R vector and read by
//   make_hex_params, which makes its checks. Also checks 1 <= N <= MAXNT.
// References:
//   fused_solid.py, FusedTShell8._params (writes the vector).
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
    std::vector<double> h(NHEXPAR + 3 + NMATX, 0.);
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
    torch::Tensor des;   // design of each element (set_designs), rows of the increment table
    int nrow = 1;
    void set_designs(torch::Tensor d, int64_t n) { fexb::set_rows(A, des, nrow, d, n, P.ne); }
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

// make_tet_params: TetParams of the settings vector p (layout above), with checks.
// Notes:
//   The material entries are copied to the layout of the Hex8R vector and read by
//   make_hex_params, which makes its checks.
// References:
//   fused_solid.py, FusedTet4._params (writes the vector).
inline TetParams make_tet_params(const std::vector<double>& p) {
    TORCH_CHECK((int)p.size() == NTETPAR + NMATX + 1, "fex_solid: expected ", NTETPAR + NMATX + 1, " Tet4 settings");
    TetParams P;
    P.sb = (int)p[NTETPAR + NMATX];
    P.ne = (int)p[0]; P.nsv = (int)p[1]; P.su = (int)p[2]; P.bvf = (int)p[3]; P.ero = (int)p[4];
    P.b_lin = p[5]; P.b_quad = p[6]; P.cs = p[7]; P.dtf = p[8];
    std::vector<double> h(NHEXPAR + 3 + NMATX, 0.);
    for (int k = 15; k < NHEXPAR; k++) h[k] = p[9 + k - 15];
    for (int k = 0; k < NMATX; k++) h[NHEXPAR + 2 + k] = p[NTETPAR + k];
    h[1] = p[1];
    P.m = make_hex_params(h).m;
    return P;
}

// TetBlockBase: element tensors and settings of a Tet4 block (pressure = 'element').
//   elem  22 contiguous tensors:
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
    torch::Tensor des;   // design of each element (set_designs), rows of the increment table
    int nrow = 1;
    void set_designs(torch::Tensor d, int64_t n) { fexb::set_rows(A, des, nrow, d, n, P.ne); }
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
// make_pt_params: PtParams of the settings vector p (layout above), with checks.
// Notes:
//   The material is read as in make_tet_params. Also checks that the nodes and points are those
//   of the kind (4 and 1, 10 and 4, 6 and 6) and that only Tet4 has the nodal pressure.
// References:
//   fused_solid.py, _FusedPoint._params (writes the vector).
inline PtParams make_pt_params(const std::vector<double>& p) {
    TORCH_CHECK((int)p.size() == NPTPAR + NMATX + 1, "fex_solid: expected ", NPTPAR + NMATX + 1, " point-solid settings");
    PtParams P;
    P.sb = (int)p[NPTPAR + NMATX];
    P.ne = (int)p[0]; P.nsv = (int)p[1]; P.kind = (int)p[2]; P.nen = (int)p[3]; P.ng = (int)p[4];
    P.su = (int)p[5]; P.bvf = (int)p[6]; P.ero = (int)p[7]; P.vol = (int)p[8]; P.nodal = (int)p[9];
    P.b_lin = p[10]; P.b_quad = p[11]; P.cs = p[12]; P.dtf = p[13];
    std::vector<double> h(NHEXPAR + 3 + NMATX, 0.);
    for (int k = 15; k < NHEXPAR; k++) h[k] = p[14 + k - 15];
    for (int k = 0; k < NMATX; k++) h[NHEXPAR + 2 + k] = p[NPTPAR + k];
    h[1] = p[1];
    P.m = make_hex_params(h).m;
    const int nen[4] = {4, 10, 6, 11}, ng[4] = {1, 4, 6, 4};
    TORCH_CHECK(P.kind >= 0 && P.kind <= 3 && P.nen == nen[P.kind] && P.ng == ng[P.kind],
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
    torch::Tensor des;   // design of each element (set_designs), rows of the increment table
    int nrow = 1;
    void set_designs(torch::Tensor d, int64_t n) { fexb::set_rows(A, des, nrow, d, n, P.ne); }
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
        TORCH_CHECK(P.kind != 3 || (T[19].numel() == sb::QT_GT && T[22].numel() == sb::QT_HG * (int64_t)ne), "fex_solid: C3D10M tables");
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
