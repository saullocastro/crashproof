// =======================================================================================
// fex_line_bind.h: host-side packing shared by the CPU and CUDA bindings of fex_line.h.
//
// TrussBase, BeamBase, FibreBase and SpringBase keep the element tensors of one block (so that the pointers stay
// valid) and its settings; the CPU (fex_line_cpu.cpp) and CUDA (fex_line_cuda.cpp) modules derive the
// Python classes TrussBlock, BeamBlock, FibreBlock and SpringBlock (crashproof/explicit/fused_line.py)
// from them.
// Needs torch (fex_torch.h): host code only.
// =======================================================================================
#pragma once
#include "fex_torch.h"
#include <vector>
#include "fex_line.h"
#include "fex_solid_ext.h"

namespace fexl {

// Hardening of the settings vectors, NLMAT entries (fused_line.py, _material_params): the NMATB entries
// of parse_mat (fex_solid_ext.h; entry 9, rm: 1 without strain-rate filter), then therm tm t_ref t_melt heat
constexpr int NLMAT = fexv::NMATB + 5;
constexpr int NTRUSS = 9 + NLMAT + 1, NBEAM = 35 + 1, NFIBRE = 37 + NLMAT + 2;     // the last one: b_1
constexpr int NTRUSS_T = 20 + 3, NLINE_T = 22, NBEAM_T = NLINE_T + 5 + 3, NFIBRE_T = NLINE_T + 14 + 3;
constexpr int NSPRING = 10, NDOF = 19, NSPRING_T = 17;

// line_material: SolidMat of the NLMAT entries q.
// Notes: the entries of the extension that lines do not use are zero.
// References:
//   fused_line.py, _material_params (writes the entries).
inline SolidMat line_material(const double* q) {
    SolidMat M{};
    fexv::parse_mat(q, M);
    const double* x = q + fexv::NMATB;
    M.x.therm = (int)x[0]; M.x.tm = x[1]; M.x.t_ref = x[2]; M.x.t_melt = x[3]; M.x.heat = x[4];
    TORCH_CHECK(M.htype == 0 || (M.nrate >= 1 && M.nrate <= fexv::MAXRATE), "fex_line: number of curves");
    return M;
}

// ptr: data pointer of a contiguous tensor of n entries; null for an empty tensor when opt.
// Notes: data_ptr<T> raises for another dtype.
// References: none (binding).
template <class T>
inline T* ptr(const torch::Tensor& t, int64_t n, bool opt = false) {
    if (opt && t.numel() == 0) return nullptr;
    TORCH_CHECK(t.is_contiguous() && t.numel() == n, "fex_line: tensor of ", t.numel(), " entries, expected ", n);
    return t.data_ptr<T>();
}

// node: data pointer of a solver node array.
// Notes: contiguous float64.
// References: none (binding).
inline double* node(const torch::Tensor& t) {
    TORCH_CHECK(t.is_contiguous() && t.scalar_type() == torch::kFloat64, "fex_line: node tensors");
    return t.data_ptr<double>();
}

// viscous_tensors: constants kbv (ne, k), forces qbv (ne, q) and energy evd (ne,) of the bulk viscosity, the last three
// tensors of a truss or beam block; all empty without viscosity.
// References:
//   crashproof/explicit/line_viscosity.py, viscous_constants (torch reference).
template <class S>
inline void viscous_tensors(const std::vector<torch::Tensor>& T, int ne, int k, int q, S& A) {
    const size_t n = T.size();
    A.kbv = ptr<double>(T[n - 3], (int64_t)k * ne, true);
    A.qbv = ptr<double>(T[n - 2], (int64_t)q * ne, !A.kbv);
    A.evd = ptr<double>(T[n - 1], ne, !A.kbv);
}

// TrussBase: tensors and settings of a Truss block.
//   T   0 conn 1 nlist 2 nptr 3 nadj (int32) 4 A 5 gap 6 L0 7 tab 8 Lold 9 area_now 10 F 11 stress 12 epsp
//       13 rate 14 eint 15 edis 16 temp (or empty) 17 active (bool) 18 fe (ne, 2, 3) 19 dte
//       20 kbv (ne, 1) 21 qbv (ne, 1) 22 evd (viscous_tensors)
//   p   0 ne 1 area 2 plastic 3 E 4 nu 5 G 6 eps_t 7 eps_c 8 cw, then the hardening and b_1
struct TrussBase {
    std::vector<torch::Tensor> T;
    TrussParams P;
    TrussArrays A;
    TrussBase(std::vector<torch::Tensor> t, std::vector<double> p) : T(t) {
        TORCH_CHECK((int)T.size() == NTRUSS_T && (int)p.size() == NTRUSS, "fex_line: Truss tensors or settings");
        const int ne = P.ne = (int)p[0];
        P.area = (int)p[1]; P.plastic = (int)p[2]; P.E = p[3]; P.nu = p[4]; P.G = p[5]; P.eps_t = p[6];
        P.eps_c = p[7]; P.cw = p[8];
        P.M = line_material(p.data() + 9);
        P.b1 = p[NTRUSS - 1];
        A.nb = (int)T[1].numel();
        A.conn = ptr<int32_t>(T[0], 2 * ne); A.nlist = ptr<int32_t>(T[1], A.nb);
        A.nptr = ptr<int32_t>(T[2], A.nb + 1); A.nadj = ptr<int32_t>(T[3], 2 * ne);
        A.A = ptr<double>(T[4], ne); A.gap = ptr<double>(T[5], ne); A.L0 = ptr<double>(T[6], ne);
        A.tab = ptr<double>(T[7], T[7].numel(), true);
        A.Lold = ptr<double>(T[8], ne); A.area_now = ptr<double>(T[9], ne); A.F = ptr<double>(T[10], ne);
        A.stress = ptr<double>(T[11], ne); A.epsp = ptr<double>(T[12], ne); A.rate = ptr<double>(T[13], ne);
        A.eint = ptr<double>(T[14], ne); A.edis = ptr<double>(T[15], ne);
        A.temp = ptr<double>(T[16], ne, !P.M.x.therm);
        A.active = ptr<bool>(T[17], ne); A.fe = ptr<double>(T[18], 6 * ne); A.dte = ptr<double>(T[19], ne);
        viscous_tensors(T, ne, 1, 1, A);
        TORCH_CHECK(!P.M.htype || A.tab, "fex_line: hardening curves");
    }
    TrussArrays with_nodes(const torch::Tensor& X0, const torch::Tensor& u, const torch::Tensor& fint) const {
        TrussArrays S = A;
        S.X0 = node(X0); S.u = node(u); S.fint = node(fint);
        return S;
    }
};

// LineBase: tensors shared by the two-node beams.
//   T   0 conn 1 nlist 2 nptr 3 nadj (int32) 4 A 5 Iyy 6 Izz 7 Ixx 8 L0 9 triad (ne, 3, 3) 10 Lold
//       11 F 12 M 13 Fd 14 Md (ne, 3) 15 eint 16 edis 17 edamp 18 off 19 active (bool) 20 fe (ne, 2, 6) 21 dte;
//       the last ones of the block: gam (ne, 2), empty for shear_axes 'chord', then kbv (ne, 6) qbv (ne, 3) evd (viscous_tensors)
//   c   settings 0 ne 1 E 2 G 3 rho 4 dm 5 df 6 sqrt(2 E rho) 7 sqrt(2 G rho); the last one of the block: b_1
struct LineBase {
    std::vector<torch::Tensor> T;
    BeamCommon C;
    BeamArrays A;
    LineBase(const std::vector<torch::Tensor>& t, const std::vector<double>& c, int nt, int np) : T(t) {
        TORCH_CHECK((int)T.size() == nt && (int)c.size() == np, "fex_line: beam tensors or settings");
        const int ne = C.ne = (int)c[0];
        C.E = c[1]; C.G = c[2]; C.rho = c[3]; C.dm = c[4]; C.df = c[5]; C.sE = c[6]; C.sG = c[7]; C.b1 = c[np - 1];
        A.nb = (int)T[1].numel();
        A.conn = ptr<int32_t>(T[0], 2 * ne); A.nlist = ptr<int32_t>(T[1], A.nb);
        A.nptr = ptr<int32_t>(T[2], A.nb + 1); A.nadj = ptr<int32_t>(T[3], 2 * ne);
        A.A = ptr<double>(T[4], ne); A.Iyy = ptr<double>(T[5], ne); A.Izz = ptr<double>(T[6], ne);
        A.Ixx = ptr<double>(T[7], ne); A.L0 = ptr<double>(T[8], ne); A.triad = ptr<double>(T[9], 9 * ne);
        A.Lold = ptr<double>(T[10], ne); A.F = ptr<double>(T[11], 3 * ne); A.M = ptr<double>(T[12], 3 * ne);
        A.Fd = ptr<double>(T[13], 3 * ne); A.Md = ptr<double>(T[14], 3 * ne); A.eint = ptr<double>(T[15], ne);
        A.edis = ptr<double>(T[16], ne); A.edamp = ptr<double>(T[17], ne); A.off = ptr<double>(T[18], ne);
        A.active = ptr<bool>(T[19], ne); A.fe = ptr<double>(T[20], 12 * ne); A.dte = ptr<double>(T[21], ne);
        A.gam = ptr<double>(T[nt - 4], 2 * ne, true);
        viscous_tensors(T, ne, 6, 3, A);
    }
    BeamArrays with_nodes(const torch::Tensor& X0, const torch::Tensor& u, const torch::Tensor& w,
                          const torch::Tensor& fint, const torch::Tensor& mint) const {
        BeamArrays S = A;
        S.X0 = node(X0); S.u = node(u); S.w = node(w); S.fint = node(fint); S.mint = node(mint);
        return S;
    }
};

// BeamBase: tensors and settings of a Beam block.
//   T   those of LineBase, then 22 epsp 23 twist 24 damage 25 on (ne, 6) 26 gam (the last four may be empty), then those of the viscosity
//   p   0 to 7 LineBase 8 plastic 9 twist 10 shear 11 icc 12 fail 13 rel 14 ya 15 hb 16 hn 17 eps_max
//       18 sig_max 19 hc 20 eps_dot0 21 ky 22 kz 23 scf 24 cw 25.. fp (9, jc_fail) 34 secin 35 b_1
struct BeamBase : LineBase {
    BeamParams P;
    BeamState Z;
    BeamBase(std::vector<torch::Tensor> t, std::vector<double> p) : LineBase(t, p, NBEAM_T, NBEAM) {
        const int ne = C.ne;
        P.c = C;
        P.plastic = (int)p[8]; P.twist = (int)p[9]; P.shear = (int)p[10]; P.icc = (int)p[11]; P.fail = (int)p[12];
        P.rel = (int)p[13]; P.ya = p[14]; P.hb = p[15]; P.hn = p[16]; P.eps_max = p[17]; P.sig_max = p[18];
        P.hc = p[19]; P.eps_dot0 = p[20]; P.ky = p[21]; P.kz = p[22]; P.scf = p[23]; P.cw = p[24];
        for (int i = 0; i < 9; i++) P.fp[i] = p[25 + i];
        P.secin = (int)p[34];
        TORCH_CHECK(!P.rel || (!P.plastic && !P.twist && !A.gam), "fex_line: released rotations of a nonlinear beam");
        Z.epsp = ptr<double>(T[22], ne); Z.twist = ptr<double>(T[23], ne, !P.twist);
        Z.damage = ptr<double>(T[24], ne, !P.fail); Z.on = ptr<double>(T[25], 6 * ne, !P.rel);
    }
};

// FibreBase: tensors and settings of a FibreBeam block.
//   T   those of LineBase, then 22 pts (np, 6) 23 tab 24 m 25 I 26 dtc 27 sigf (ne, np, 3) 28 svf (ne, np, 2)
//       29 alive (bool) 30 temp 31 damage (ne, np) 32 Fel (ne, 2) 33 Mel 34 twist 35 gam (tab, temp, damage, gam may be empty), then
//       those of the viscosity
//   p   0 to 7 LineBase 8 np 9 plastic 10 integ 11 radial 12 twist 13 check 14 fail 15 npf 16 rad 17 area
//       18 J 19 Jel 20 nus 21 ffrac 22 ys 23 zs 24 Imc 25 26 kGA 27 28 rs 29.. fp (8: d1 d2 d3 d4 eps_dot0
//       epsf_min t_melt t_ref), then the hardening, the factor of the viscosity in the time step and b_1
struct FibreBase : LineBase {
    FibreParams P;
    FibreState Z;
    FibreBase(std::vector<torch::Tensor> t, std::vector<double> p) : LineBase(t, p, NFIBRE_T, NFIBRE) {
        const int ne = C.ne;
        P.c = C;
        const int np = P.np = (int)p[8];
        P.plastic = (int)p[9]; P.integ = (int)p[10]; P.radial = (int)p[11]; P.twist = (int)p[12];
        P.check = (int)p[13]; P.fail = (int)p[14]; P.npf = (int)p[15]; P.rad = (int)p[16]; P.area = p[17];
        P.J = p[18]; P.Jel = p[19]; P.nus = p[20]; P.ffrac = p[21]; P.ys = p[22]; P.zs = p[23]; P.Imc = p[24];
        P.kGA[0] = p[25]; P.kGA[1] = p[26]; P.rs[0] = p[27]; P.rs[1] = p[28];
        for (int i = 0; i < 6; i++) P.fp[i] = p[29 + i];
        P.fp[6] = 0.; P.fp[7] = p[35]; P.fp[8] = p[36];
        P.M = line_material(p.data() + 37);
        P.bvs = p[p.size() - 2];
        Z.pts = ptr<double>(T[22], 6 * np); Z.tab = ptr<double>(T[23], T[23].numel(), true);
        Z.m = ptr<double>(T[24], ne); Z.I = ptr<double>(T[25], ne); Z.dtc = ptr<double>(T[26], ne);
        Z.sigf = ptr<double>(T[27], 3 * ne * np); Z.svf = ptr<double>(T[28], 2 * ne * np);
        Z.alive = ptr<bool>(T[29], ne * np); Z.temp = ptr<double>(T[30], ne * np, !P.M.x.therm);
        Z.damage = ptr<double>(T[31], ne * np, !P.fail); Z.Fel = ptr<double>(T[32], 2 * ne);
        Z.Mel = ptr<double>(T[33], ne); Z.twist = ptr<double>(T[34], ne);
        TORCH_CHECK(!P.M.htype || Z.tab, "fex_line: hardening curves");
    }
};

// SpringBase: tensors and settings of a Spring4 (nd = 1) or Spring13 (nd = 6) block.
//   T   0 conn 1 nlist 2 nptr 3 nadj (int32) 4 L0 5 xl0 6 tab 7 f 8 fep 9 dp 10 dp2 11 d (ne, nd) 12 ey (ne, 3),
//       empty for Spring4 13 eint 14 active (bool) 15 fe (ne, 2, 3) or (ne, 2, 6) 16 dte
//   p   0 ne 1 nd 2 m 3 J 4 kt 5 ct 6 kr 7 ks 8 cr 9 cs, then NDOF entries per direction: linear H n[3] o[3]
//       K C A B D E F As dmin dmax Ku
struct SpringBase {
    std::vector<torch::Tensor> T;
    SpringParams P;
    SpringArrays A;
    SpringBase(std::vector<torch::Tensor> t, std::vector<double> p) : T(t) {
        TORCH_CHECK((int)T.size() == NSPRING_T && (int)p.size() >= NSPRING, "fex_line: spring tensors or settings");
        const int ne = P.ne = (int)p[0], nd = P.nd = (int)p[1];
        TORCH_CHECK((nd == 1 || nd == 6) && (int)p.size() == NSPRING + nd * NDOF, "fex_line: spring settings");
        P.m = p[2]; P.J = p[3]; P.kt = p[4]; P.ct = p[5]; P.kr = p[6]; P.ks = p[7]; P.cr = p[8]; P.cs = p[9];
        const int64_t nt = T[6].numel();
        for (int j = 0; j < 6; j++) {
            SpringDof& q = P.q[j];
            q = SpringDof{};
            if (j >= nd) continue;
            const double* y = p.data() + NSPRING + j * NDOF;
            q.linear = (int)y[0]; q.H = (int)y[1];
            for (int k = 0; k < 3; k++) {
                q.n[k] = (int)y[2 + k]; q.o[k] = (int)y[5 + k];
                TORCH_CHECK(q.n[k] == 0 || (q.n[k] >= 2 && q.o[k] >= 0 && q.o[k] + 2 * q.n[k] <= nt), "fex_line: spring curve");
            }
            q.K = y[8]; q.C = y[9]; q.A = y[10]; q.B = y[11]; q.D = y[12]; q.E = y[13]; q.F = y[14]; q.As = y[15];
            q.dmin = y[16]; q.dmax = y[17]; q.Ku = y[18];
            TORCH_CHECK(q.linear || (q.n[0] > 0 && (q.H == 0 || q.H == 1 || q.H == 2 || ((q.H == 4 || q.H == 7) && q.n[2] > 0))),
                        "fex_line: spring law");
        }
        A.nb = (int)T[1].numel();
        A.conn = ptr<int32_t>(T[0], 2 * ne); A.nlist = ptr<int32_t>(T[1], A.nb);
        A.nptr = ptr<int32_t>(T[2], A.nb + 1); A.nadj = ptr<int32_t>(T[3], 2 * ne);
        A.L0 = ptr<double>(T[4], ne); A.xl0 = ptr<double>(T[5], ne); A.tab = ptr<double>(T[6], nt, true);
        A.f = ptr<double>(T[7], nd * ne); A.fep = ptr<double>(T[8], nd * ne); A.dp = ptr<double>(T[9], nd * ne);
        A.dp2 = ptr<double>(T[10], nd * ne); A.d = ptr<double>(T[11], nd * ne);
        A.ey = ptr<double>(T[12], 3 * ne, nd == 1); A.eint = ptr<double>(T[13], ne); A.active = ptr<bool>(T[14], ne);
        A.fe = ptr<double>(T[15], (nd == 1 ? 6 : 12) * ne); A.dte = ptr<double>(T[16], ne);
    }
    SpringArrays with_nodes(const torch::Tensor& X0, const torch::Tensor& u, const torch::Tensor& v, const torch::Tensor& w,
                            const torch::Tensor& fint, const torch::Tensor& mint) const {
        SpringArrays S = A;
        S.X0 = node(X0); S.u = node(u); S.v = node(v); S.w = node(w); S.fint = node(fint); S.mint = node(mint);
        return S;
    }
};

}  // namespace fexl
