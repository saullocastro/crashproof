// =======================================================================================
// fex_shell_bind.h: host-side packing shared by the CPU and CUDA bindings of fex_shell.h.
//
// ShellBlockBase keeps the element tensors of one shell block (so the pointers stay valid)
// and the block settings; the CPU (fex_shell_cpu.cpp) and CUDA (fex_shell_cuda.cpp) modules
// derive the class ShellBlock exposed to Python (crashproof/explicit/fused_shell.py) from it.
// Needs torch (fex_torch.h): host code only.
// =======================================================================================
#pragma once
#include "fex_torch.h"
#include <vector>
#include "fex_shell.h"
#include "fex_solid_ext.h"
#include "fex_design_bind.h"

namespace fexs {

// Number of entries of the settings vector of make_params and of the element tensor list.
constexpr int NPLYPAR = 90;
constexpr int NFAILP = 6 + 5 * MAXFLD + MAXN;
constexpr int NSMAT = 7 + fexv::MAXCRIT + MAXN + fexv::NMATB + fexv::NMATX + 1 + NANMAT;
constexpr int NPARAM = 52 + 4 * MAXN + MAXPLY * NPLYPAR + NFAILP + NSMAT;
constexpr int NELEM_T = 31;

// make_params: ShellParams from the flat settings vector of FusedShellMixin._params:
//   0 kind 1 ne 2 N 3 nsv 4 ishell 5 frame 6 rotcorr 7 hgE 8 ithick 9 proj
//   10 hm 11 hf 12 hr 13 kshear 14 dn 15 dm 16 wave 17 dtdamp
//   18 type 19 E 20 nu 21 rho 22 G 23 A11 24 a 25 b 26 n 27 eps_max 28 sig_max 29 c
//   30 eps_dot0 31 icc 32 vp 33 iplas 34 rmap 35 maxit 36 tol
//   37.. zeta (MAXN), wN (MAXN), wM (MAXN)   37 + 3 MAXN drill   38 + 3 MAXN zhu   39 + 3 MAXN kdrill
//   layered section (type 2; zeros otherwise), from L = 40 + 3 MAXN:
//   L nply  L+1 lay_rule  L+2 lay_nfc  L+3 lay_nf  L+4 lay_io  L+5 lay_epsd  L+6 lay_thr
//   L+7 lay_imm   L+8.. grp (MAXN)   then MAXPLY ply materials of NPLYPAR entries each:
//     0 type 1 nsv 2 E1 3 E2 4 nu12 5 nu21 6 G12 7 Q00 8 Q01 9 Q11 10 Q22 11 nu13 12 nu23
//     13 F1 14 F2 15 F11 16 F22 17 F44 18 F12 19 b 20 n 21 fmax 22 wpref 23 wpmax 24 c
//     25 eps_rate0 26 fcut 27 dmax 28-29 et 30-31 em 32-33 ef 34-35 crf 36 ioff 37 icc
//     PlyDamage: 38 crit 39 tshear 40 visc 41 XT 42 XC 43 YT 44 YC 45 SL 46 alpha 47 ST2
//     48 kmc 49 ppt 50 ppc 51 pppc 52 RppA 53 tau21c 54 kA 55 cC 56 c2 57 alft 58-61 Gc
//     (ft, fc, mt, mc) 62-65 eta 66 failm (failure = 'fibre+matrix')
//     CCF3DPlaneStress (type 3): 67-89 the 23 PROPS (ccf3d_init builds the constants)
//   FailureMaterial with FLD criteria (zeros otherwise), from F = L + 8 + MAXN + MAXPLY NPLYPAR:
//   F fm  F+1 fk0  F+2 fie  F+3 filc  F+4 flccur  F+5 nfc, then MAXFLD criteria of 5 entries each
//   (fci, fish, fp, fnp, foff), then fw (MAXN)
//   tabulated or heated J2 material, general FailureMaterial (LAY 4; zeros otherwise), from
//   G = F + NFAILP (ShellMat): G on  G+1 area  G+2 imm  G+3 tens  G+4 et1  G+5 et2  G+6 ef, then
//   fp (MAXCRIT), fw (MAXN), the hardening (NMATB entries, parse_mat) and the extension (NMATX
//   entries, parse_ext) of fex_solid_ext.h, then 1 with an AnisotropicPlaneStress (LAY 5) and its
//   NANMAT entries (AnMat, in the order of parse_an)
//   Shell3 (kind 2): 4 ish3n, 5 lumping (0 angle, 1 equal), 14 frequency ratio of the equilateral triangle
//   last four (NPARAM - 4 .. NPARAM - 1): dtdel, the time-step deletion threshold (0: off);
//   dtdam (1: time step on the damaged moduli); dtfloor; dtrel (per-element deletion ratio)
// The ply materials go to Y and the ccf3d constants to C (MAXPLY entries each, host memory), the
// material of LAY 4 to F (gen true); P.ply, P.ccf and P.sm are set by ShellBlockBase to the copy on the device of the block.
inline void parse_an(const double* q, AnMat& Y) {
    int* const I[7] = {&Y.yk, &Y.gen, &Y.hk, &Y.hbn, &Y.rk, &Y.tens, &Y.maxit};
    for (int* i : I) *i = (int)*q++;
    double* const V[10] = {&Y.eps_t, &Y.eps_m, &Y.ce, &Y.er, &Y.eps_max, &Y.tol, &Y.A11, &Y.A22, &Y.A1122, &Y.A12};
    for (double* v : V) *v = *q++;
    for (double& v : Y.B) v = *q++;
    for (double& v : Y.Bi) v = *q++;
    for (double& v : Y.lam) v = *q++;
    for (double* v : {&Y.m, &Y.ca, &Y.cb, &Y.k0, &Y.k1}) *v = *q++;
    for (double& v : Y.wa) v = *q++;
    for (double& v : Y.wb) v = *q++;
    for (double* v : {&Y.b2, &Y.b4, &Y.b6}) *v = *q++;
    Y.rho = *q++;
    for (double& v : Y.h) v = *q++;
}

// an: 1 with an AnisotropicPlaneStress (LAY 5)
inline ShellParams make_params(const std::vector<double>& p, PlyMat* Y0, CCF3DProps* C, ShellMat& F, bool& gen, bool& an) {
    TORCH_CHECK((int)p.size() == NPARAM, "fex_shell: expected ", NPARAM, " settings");
    ShellParams P;
    P.ply = nullptr;
    P.ccf = nullptr;
    P.sm = nullptr;
    P.kind = (int)p[0]; P.ne = (int)p[1]; P.N = (int)p[2]; P.nsv = (int)p[3]; P.ishell = (int)p[4];
    P.frame = (int)p[5]; P.rotcorr = (int)p[6]; P.hgE = (int)p[7]; P.ithick = (int)p[8]; P.proj = (int)p[9];
    P.hm = p[10]; P.hf = p[11]; P.hr = p[12]; P.kshear = p[13]; P.dn = p[14]; P.dm = p[15];
    P.wave = p[16]; P.dtdamp = p[17];
    PSMat& M = P.m;
    M.type = (int)p[18]; M.E = p[19]; M.nu = p[20]; M.rho = p[21]; M.G = p[22]; M.A11 = p[23];
    M.a = p[24]; M.b = p[25]; M.n = p[26]; M.eps_max = p[27]; M.sig_max = p[28]; M.c = p[29];
    M.eps_dot0 = p[30]; M.icc = (int)p[31]; M.vp = (int)p[32]; M.iplas = (int)p[33]; M.rmap = (int)p[34];
    M.maxit = (int)p[35]; M.tol = p[36];
    for (int k = 0; k < MAXN; k++) {
        P.zeta[k] = p[37 + k]; P.wN[k] = p[37 + MAXN + k]; P.wM[k] = p[37 + 2 * MAXN + k];
    }
    P.drill = p[37 + 3 * MAXN];
    P.zhu = (int)p[38 + 3 * MAXN];
    P.kdrill = p[39 + 3 * MAXN];
    const int L = 40 + 3 * MAXN;
    P.nply = (int)p[L]; P.lay_rule = (int)p[L + 1]; P.lay_nfc = (int)p[L + 2]; P.lay_nf = (int)p[L + 3];
    P.lay_io = (int)p[L + 4]; P.lay_epsd = (int)p[L + 5]; P.lay_thr = p[L + 6]; P.lay_imm = (int)p[L + 7];
    for (int k = 0; k < MAXN; k++) P.grp[k] = (int)p[L + 8 + k];
    for (int j = 0; j < MAXPLY; j++) {
        const double* q = p.data() + L + 8 + MAXN + NPLYPAR * j;
        PlyMat& Y = Y0[j];
        Y.type = (int)q[0]; Y.nsv = (int)q[1];
        Y.E1 = q[2]; Y.E2 = q[3]; Y.nu12 = q[4]; Y.nu21 = q[5]; Y.G12 = q[6];
        Y.Q00 = q[7]; Y.Q01 = q[8]; Y.Q11 = q[9]; Y.Q22 = q[10]; Y.nu13 = q[11]; Y.nu23 = q[12];
        Y.F1 = q[13]; Y.F2 = q[14]; Y.F11 = q[15]; Y.F22 = q[16]; Y.F44 = q[17]; Y.F12 = q[18];
        Y.b = q[19]; Y.n = q[20]; Y.fmax = q[21]; Y.wpref = q[22]; Y.wpmax = q[23]; Y.c = q[24];
        Y.eps_rate0 = q[25]; Y.fcut = q[26]; Y.dmax = q[27];
        for (int i = 0; i < 2; i++) {
            Y.et[i] = q[28 + i]; Y.em[i] = q[30 + i]; Y.ef[i] = q[32 + i]; Y.crf[i] = q[34 + i];
        }
        Y.ioff = (int)q[36]; Y.icc = (int)q[37];
        Y.crit = (int)q[38]; Y.tshear = (int)q[39]; Y.visc = (int)q[40];
        Y.XT = q[41]; Y.XC = q[42]; Y.YT = q[43]; Y.YC = q[44]; Y.SL = q[45]; Y.alpha = q[46]; Y.ST2 = q[47];
        Y.kmc = q[48]; Y.ppt = q[49]; Y.ppc = q[50]; Y.pppc = q[51]; Y.RppA = q[52]; Y.tau21c = q[53];
        Y.kA = q[54]; Y.cC = q[55]; Y.c2 = q[56]; Y.alft = q[57];
        for (int i = 0; i < 4; i++) { Y.Gc[i] = q[58 + i]; Y.eta[i] = q[62 + i]; }
        Y.failm = (int)q[66];
        if (Y.type == 3) ccf3d_init(q + 67, C[j]);
        TORCH_CHECK(Y.nsv <= MAXSVL, "fex_shell: too many ply state variables");
    }
    const double* f = p.data() + L + 8 + MAXN + NPLYPAR * MAXPLY;
    P.fm = (int)f[0]; P.fk0 = (int)f[1]; P.fie = (int)f[2]; P.filc = (int)f[3]; P.flccur = (int)f[4];
    P.nfc = (int)f[5];
    for (int c = 0; c < MAXFLD; c++) {
        const double* q = f + 6 + 5 * c;
        P.fci[c] = (int)q[0]; P.fish[c] = (int)q[1]; P.fp[c] = q[2]; P.fnp[c] = (int)q[3]; P.foff[c] = (int)q[4];
    }
    for (int k = 0; k < MAXN; k++) P.fw[k] = f[6 + 5 * MAXFLD + k];
    const double* g = f + NFAILP;
    gen = g[0] != 0.;
    if (gen) {
        F.area = (int)g[1]; F.imm = (int)g[2]; F.tens = (int)g[3]; F.et1 = g[4]; F.et2 = g[5]; F.ef = g[6];
        for (int c = 0; c < fexv::MAXCRIT; c++) F.fp[c] = g[7 + c];
        for (int k = 0; k < MAXN; k++) F.fw[k] = g[7 + fexv::MAXCRIT + k];
        const double* q = g + 7 + fexv::MAXCRIT + MAXN;
        fexv::parse_mat(q, F.h);
        F.h.x = fexv::parse_ext(q + fexv::NMATB, 5);
        an = q[fexv::NMATB + fexv::NMATX] != 0.;
        if (an) {
            parse_an(q + fexv::NMATB + fexv::NMATX + 1, F.an);
            TORCH_CHECK(F.an.yk >= 0 && F.an.yk <= 1 && F.an.hk >= 0 && F.an.hk <= 2 && F.an.rk >= 0 && F.an.rk <= 3,
                        "fex_shell: anisotropic material");
        }
    }
    P.dtdel = p[NPARAM - 4];
    P.dtdam = (int)p[NPARAM - 3];
    P.dtfloor = p[NPARAM - 2];
    P.dtrel = p[NPARAM - 1];
    TORCH_CHECK(P.N >= 1 && P.N <= MAXN, "fex_shell: N out of range");
    if (P.m.type == 2) {
        TORCH_CHECK(P.nply >= 1 && P.nply <= MAXPLY, "fex_shell: number of ply materials");
        for (int k = 0; k < P.N; k++)
            TORCH_CHECK(P.grp[k] >= 0 && P.grp[k] < P.nply && Y0[P.grp[k]].nsv <= P.nsv, "fex_shell: ply map");
        TORCH_CHECK(P.nsv <= MAXSVL, "fex_shell: too many state variables");
    } else {
        TORCH_CHECK(P.N <= (P.kind == 3 ? 15 : 10), "fex_shell: N out of range");
        if (gen) {
            const fexv::MatExt& X = F.h.x;
            const int k0 = an || F.tens ? 6 : (X.therm ? 4 : 3);
            TORCH_CHECK(P.m.type == 1 && !P.fm && P.nsv == (X.fm ? X.nsv : k0) && (!X.fm || X.k0 == k0) &&
                        !(F.tens && X.therm), "fex_shell: state variables of the material");
            TORCH_CHECK(F.h.htype == 0 || (F.h.nrate >= 1 && F.h.nrate <= fexv::MAXRATE), "fex_shell: yield curves");
        } else if (P.fm) {
            TORCH_CHECK(P.m.type == 1 && P.fk0 >= 1 && P.fk0 <= MAXSV && P.nsv <= MAXSVF && P.nfc >= 1 &&
                        P.nfc <= MAXFLD && P.fie + 3 <= P.nsv && P.filc < P.nsv, "fex_shell: FailureMaterial settings");
            for (int c = 0; c < P.nfc; c++)
                TORCH_CHECK(P.fci[c] >= P.fk0 && P.fci[c] + 1 < P.nsv && P.fnp[c] >= 2,
                            "fex_shell: FLD criterion settings");
        } else {
            TORCH_CHECK(P.nsv <= MAXSV, "fex_shell: too many state variables");
        }
    }
    return P;
}

// ShellBlockBase: the element tensors (kept alive here) and settings of one block.
//   elem  30 contiguous tensors on the device of the module (shapes in fex_shell.h):
//          0 conn  1 nlist  2 nptr  3 nadj                         int32
//          4 thk  5 sig  6 sv  7 off                               float64
//          8 active                                                bool
//          9 tau 10 Nres 11 Mres 12 Qres 13 hg 14 eint 15 ehg 16 edis 17 estab 18 fe 19 dte
//          20 mdr 21 edrill 22 hgd                                 float64 (Shell3: hgd (ne,) stiffness of the drill penalty)
//          23 lc 24 ls (ne, N) 25 Gts (ne, 2, 2)  layered section, float64 (empty otherwise)
//          26 kdr (ne,)  drilling stiffness on the initial geometry, float64 (empty: current);
//                  Shell3 (conn (ne, 3), fe (ne, 3, 6)): initial thickness
//          27 fld  FLD curves of a FailureMaterial (P.fm; layout at ShellArrays::fld), float64
//                  (LAY 4: hardening curves and tables of the criteria; empty otherwise)
//          28 hgv (ne, 6)  viscous hourglass forces, float64 (empty: hg_visc_energy 'end'); Shell3 without time-step
//             options: (ne, 5) first step, nodal masses, ratio of the rotary inertias (tri_dt_fallen)
//          29 edmd (ne,)  damage part of edis, float64
//          30 dtf (ne,)  factor of the time steps of a layered section, float64 (empty: none)
//   p     settings vector (make_params)
// The ply materials (MAXPLY PlyMat, then MAXPLY CCF3DProps, ~27 kB) and the ShellMat of LAY 4 are kept in the uint8 tensor
// mats on the device of the block and reached through the pointers P.ply, P.ccf and P.sm, so the
// kernel parameter block (ShellParams, ShellArrays and two doubles; 4 KB limit) does not grow
// with the ply models. lay: 0 point material, 1 layered section, 2 layered section with
// CCF3DPlaneStress plies, 3 point material in a FailureMaterial with FLD criteria, 4
// tabulated or heated J2 material or FailureMaterial with any criteria, 5 anisotropic plasticity
// (template argument LAY of shell_element; of tri_element for Shell3: 0, 2, 4, 5).
struct ShellBlockBase {
    std::vector<torch::Tensor> T;
    torch::Tensor mats;
    int lay = 0;
    ShellParams P;
    ShellArrays A;
    torch::Tensor des;   // design of each element (set_designs), rows of the increment table
    int nrow = 1;
    void set_designs(torch::Tensor d, int64_t n) { fexb::set_rows(A, des, nrow, d, n, P.ne); }
    // set_viscosity: constants, state and energy of the bulk viscosity (fex_shell_bv.h); without this call there is none
    void set_viscosity(torch::Tensor kbv, torch::Tensor qbv, torch::Tensor evd) {
        const int64_t ne = P.ne, n[3] = {2 * ne, (P.kind == 3 ? 8 : 2) * ne, ne};
        const torch::Tensor* t[3] = {&kbv, &qbv, &evd};
        double** const d[3] = {&A.kbv, &A.qbv, &A.evd};
        for (int i = 0; i < 3; i++) {
            TORCH_CHECK(t[i]->is_contiguous() && t[i]->scalar_type() == torch::kFloat64 && t[i]->numel() == n[i] &&
                        t[i]->device() == T[4].device(), "fex_shell: tensor ", i, " of the bulk viscosity");
            *d[i] = t[i]->data_ptr<double>();
            T.push_back(*t[i]);
        }
    }
    // set_hourglass: constants (ne, 7) and forces and factors (ne, 12) of the hourglass control of S4R (fex_shell_hg.h); without this call that of hm, hf, hr
    void set_hourglass(torch::Tensor khg, torch::Tensor hga) {
        TORCH_CHECK(P.kind == 0, "fex_shell: this hourglass control is for Shell4");
        for (const torch::Tensor* t : {&khg, &hga})
            TORCH_CHECK(t->is_contiguous() && t->scalar_type() == torch::kFloat64 && t->numel() == (t == &khg ? 7 : 12) * (int64_t)P.ne &&
                        t->device() == T[4].device(), "fex_shell: tensors of the hourglass control");
        A.khg = khg.data_ptr<double>(); A.hga = hga.data_ptr<double>();
        T.push_back(khg); T.push_back(hga);
    }
    static ShellParams params_and_mats(const std::vector<double>& p, const torch::Tensor& like, torch::Tensor& mats,
                                       int& lay) {
        const size_t o = MAXPLY * (sizeof(PlyMat) + sizeof(CCF3DProps));   // offset of the ShellMat
        static_assert(alignof(ShellMat) <= 8 && (sizeof(PlyMat) + sizeof(CCF3DProps)) % 8 == 0, "fex_shell: mats");
        const int64_t nb = (int64_t)(o + sizeof(ShellMat));
        torch::Tensor h = torch::zeros({nb}, torch::dtype(torch::kUInt8));
        PlyMat* Y = reinterpret_cast<PlyMat*>(h.data_ptr<uint8_t>());
        CCF3DProps* C = reinterpret_cast<CCF3DProps*>(h.data_ptr<uint8_t>() + MAXPLY * sizeof(PlyMat));
        bool gen = false, an = false;
        ShellParams P = make_params(p, Y, C, *reinterpret_cast<ShellMat*>(h.data_ptr<uint8_t>() + o), gen, an);
        lay = 0;
        if (P.m.type == 2) {
            lay = 1;
            for (int j = 0; j < P.nply; j++) if (Y[j].type == 3) lay = 2;
        }
        if (P.fm) lay = 3;
        if (gen) lay = an ? 5 : 4;
        if (P.kind == 2) {   // Shell3: one instance for all layered sections, FailureMaterial in LAY 4
            TORCH_CHECK(!P.fm, "fex_shell: FLD instance not available for Shell3");
            if (lay == 1) lay = 2;
        }
        mats = h.to(like.device());
        const uint8_t* b = mats.data_ptr<uint8_t>();
        if (P.m.type == 2) {
            P.ply = reinterpret_cast<const PlyMat*>(b);
            P.ccf = reinterpret_cast<const CCF3DProps*>(b + MAXPLY * sizeof(PlyMat));
        }
        if (gen) P.sm = reinterpret_cast<const ShellMat*>(b + o);
        return P;
    }
    ShellBlockBase(std::vector<torch::Tensor> elem, std::vector<double> p)
        : T(elem), P(params_and_mats(p, elem.at(0), mats, lay)) {
        TORCH_CHECK((int)T.size() == NELEM_T, "fex_shell: expected ", NELEM_T, " element tensors");
        for (auto& t : T) TORCH_CHECK(t.is_contiguous(), "fex_shell: tensors must be contiguous");
        A.conn = T[0].data_ptr<int32_t>(); A.nlist = T[1].data_ptr<int32_t>();
        A.nptr = T[2].data_ptr<int32_t>(); A.nadj = T[3].data_ptr<int32_t>();
        A.nb = (int)T[1].numel();
        A.thk = T[4].data_ptr<double>(); A.sig = T[5].data_ptr<double>();
        A.sv = P.nsv > 0 ? T[6].data_ptr<double>() : nullptr;
        A.off = T[7].data_ptr<double>(); A.active = T[8].data_ptr<bool>();
        A.tau = T[9].data_ptr<double>(); A.Nres = T[10].data_ptr<double>(); A.Mres = T[11].data_ptr<double>();
        A.Qres = T[12].data_ptr<double>(); A.hg = T[13].data_ptr<double>(); A.eint = T[14].data_ptr<double>();
        A.ehg = T[15].data_ptr<double>(); A.edis = T[16].data_ptr<double>(); A.estab = T[17].data_ptr<double>();
        A.fe = T[18].data_ptr<double>(); A.dte = T[19].data_ptr<double>();
        A.mdr = T[20].data_ptr<double>(); A.edrill = T[21].data_ptr<double>();
        A.hgd = T[22].data_ptr<double>();
        if (P.m.type == 2) {
            TORCH_CHECK(T[23].numel() == P.ne * P.N && T[24].numel() == P.ne * P.N && T[25].numel() == 4 * P.ne,
                        "fex_shell: layered section tensors");
            A.lc = T[23].data_ptr<double>(); A.ls = T[24].data_ptr<double>(); A.Gts = T[25].data_ptr<double>();
        } else {
            A.lc = nullptr; A.ls = nullptr; A.Gts = nullptr;
            if (lay == 5) {   // angle of the rolling direction at the points
                TORCH_CHECK(T[23].numel() == P.ne * P.N && T[24].numel() == P.ne * P.N, "fex_shell: material axes");
                A.lc = T[23].data_ptr<double>(); A.ls = T[24].data_ptr<double>();
            }
        }
        TORCH_CHECK(T[26].numel() == 0 || T[26].numel() == P.ne, "fex_shell: drilling stiffness tensor");
        A.kdr = T[26].numel() ? T[26].data_ptr<double>() : nullptr;
        if (P.fm) {
            for (int c = 0; c < P.nfc; c++)
                TORCH_CHECK(P.foff[c] >= 0 && P.foff[c] + 2 * P.fnp[c] <= T[27].numel(), "fex_shell: FLD curves");
            A.fld = T[27].data_ptr<double>();
        } else {
            A.fld = P.sm && T[27].numel() ? T[27].data_ptr<double>() : nullptr;
        }
        TORCH_CHECK(T[29].numel() == P.ne, "fex_shell: damage dissipation tensor");
        A.edmd = T[29].data_ptr<double>();
        TORCH_CHECK(T[28].numel() == 0 || T[28].numel() == (P.kind == 2 ? 5 : 6) * P.ne, "fex_shell: viscous hourglass forces");
        A.hgv = T[28].numel() ? T[28].data_ptr<double>() : nullptr;
        TORCH_CHECK(T[30].numel() == 0 || T[30].numel() == P.ne, "fex_shell: factor of the time steps");
        A.dtf = T[30].numel() ? T[30].data_ptr<double>() : nullptr;
        const int nn = P.kind == 2 ? 3 : 4;   // nodes per element
        TORCH_CHECK(T[0].numel() == nn * P.ne && T[18].numel() == 6 * nn * P.ne, "fex_shell: element count");
        TORCH_CHECK(P.kind != 2 || T[26].numel() == P.ne, "fex_shell: initial thickness of Shell3");
    }
    // nodes: pointers to the solver node tensors of this call
    ShellArrays with_nodes(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor w,
                           torch::Tensor fint, torch::Tensor mint) const {
        for (auto* t : {&X0, &u, &v, &w, &fint, &mint})
            TORCH_CHECK(t->is_contiguous() && t->scalar_type() == torch::kFloat64, "fex_shell: node tensors");
        ShellArrays S = A;
        S.X0 = X0.data_ptr<double>(); S.u = u.data_ptr<double>(); S.v = v.data_ptr<double>();
        S.w = w.data_ptr<double>(); S.fint = fint.data_ptr<double>(); S.mint = mint.data_ptr<double>();
        return S;
    }
};

}  // namespace fexs
