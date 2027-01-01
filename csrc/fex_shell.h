// =======================================================================================
// fex_shell.h: internal forces of the four-node shell blocks of the general explicit solver,
// one element per thread, written once for the host (OpenMP) and the device (CUDA).
//
// Contents: the plane-stress materials of the points through the thickness (elastic and J2
// with Johnson-Cook hardening: PSMat, ps_update; the plies of layered sections: PlyMat,
// ply_update, ply_fail_count), the element geometry (shell_geometry), the
// erosion / material / resultant stage shared by both elements (resultants), the element
// routines qeph_element (ShellQEPH, OpenRadioss Ishell 24) and bt_element (Shell4, Ishell 1
// and 4), the time steps (qeph_dt, bt_dt) and the deterministic node gather (gather_node).
//
// Each routine is a line-by-line port of the vectorised torch reference, which holds the
// theory and the references in its docstrings:
//   crashproof/explicit/shell4.py        Shell4.forces, Shell4._resultants, Shell4._hourglass,
//                                      ShellQEPH.forces, _bmatrix, _rigid_basis, _project,
//                                      _hourglass_qeph, _plastic_factors, char_length
//   crashproof/explicit/composite.py     LayeredSection.update / delete_flag, rotate_strain,
//                                      rotate_stress, OrthotropicPlaneStress.update,
//                                      TsaiWuCompSh.update / element_failed / delete_flag
//   crashproof/explicit/plane_stress.py  ElasticPlaneStress.update,
//                                      J2JohnsonCookPlaneStress.update (iplas 0 and 1,
//                                      return_map 'converged' and 'radioss'),
//                                      JohnsonCookHardening.flow / rate_factor,
//                                      shell_equivalent_strain_rate
// The order of the floating-point operations follows the torch expressions, so that the CPU
// build equals the reference to round-off (reductions inside torch may still sum in another
// order). Wrapped by crashproof/explicit/fused_shell.py; bindings fex_shell_cpu.cpp and
// fex_shell_cuda.cpp. All arithmetic in fp64.
//
// Flat array conventions (row-major, C-contiguous; ne elements, nn nodes, N points):
//   X0, u, v, w, fint, mint (nn, 3)   solver node arrays (global axes)
//   conn       (ne, 4)    int32 node indices
//   thk        (ne,)      thickness                         in/out
//   sig        (ne, N, 3) stresses 11, 22, 12, element axes in/out
//   sv         (ne, N, nsv) material state                  in/out
//   off        (ne,)      erosion factor                    in/out
//   active     (ne,)      bool, element not deleted         in/out
//   tau        (ne, 2)    transverse shear stresses         in/out
//   Nres, Mres (ne, 3), Qres (ne, 2)   resultants           in/out
//   hg         (ne, 12)   QEPH hourglass stresses hgs, or (ne, 3) Shell4 elastic hourglass
//                         forces hgf                        in/out
//   eint, ehg, edis, estab (ne,)  cumulative energies       in/out (estab QEPH only)
//   mdr        (ne, 4)    drilling moments                  in/out
//   edrill     (ne,)      drilling energy                   in/out
//   hgv        (ne, 6)    viscous hourglass forces of the last increment (hg_visc_energy
//                         'trapezoid'; null: their work is booked with the end value)   in/out
//   hgd        (ne, 7)    QEPH drilling stresses of Zhu and Zacharia (ShellQEPH.hgd)   in/out
//   lc, ls     (ne, N)    layered section: cos, sin of the ply angle of each point (from the
//                         element axis e1; LayeredSection._cs)
//   Gts        (ne, 2, 2) layered section: transverse shear stiffness (LayeredSection.Gts)
//   fe         (ne, 4, 6) element nodal forces and moments, global axes   out
//   dte        (ne,)      element time step on the geometry of the call (inf if deleted)  out
//   nlist (nb,), nptr (nb + 1,), nadj (4 ne,): the nb nodes of the block, CSR lists of the
//                         rows 4 e + a of fe that act on each, in increasing order
// =======================================================================================
#pragma once
#include <cfloat>
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define FEX_HD __host__ __device__
#else
#define FEX_HD
#endif
#include "fex_design.h"   // DesignRows: a time increment per design of a batch
#include "ccf3d.cuh"   // CCF3DProps, ccf3d_init, ccf3d_vumat (CCF3DPlaneStress plies)

namespace fexs {

constexpr int MAXN = 32;        // points through the thickness (thickness_rule: 1..10; layered
                                // sections up to 32)
constexpr int MAXSV = 3;        // state variables per point (J2 Johnson-Cook: 3)
constexpr int MAXSVL = 31;      // state variables per point of a layered section (TsaiWuCompSh: 10,
                                // PlyDamage: 27, CCF3DPlaneStress: 31)
constexpr int MAXPLY = 4;       // ply materials of a layered section
constexpr int MAXFLD = 4;       // FLD criteria of a FailureMaterial on a point material (LAY 3)
constexpr int MAXSVF = 3 + 4 + 2 * MAXFLD;   // its state variables per point

// Plane-stress material of the points.
//   type     0 ElasticPlaneStress, 1 J2JohnsonCookPlaneStress, 2 LayeredSection (the plies in
//            ShellParams; E, nu, rho the section values of the time step and hourglass control)
//   E, nu, rho, G, A11   elastic constants, G = E / (2 (1 + nu)), A11 = E / (1 - nu^2)
//   a, b, n, eps_max, sig_max, c, eps_dot0, icc, vp   JohnsonCookHardening
//   iplas    0 radial return, 1 plane-stress return
//   rmap     iplas 1: 0 'converged' (Newton + bisection), 1 'radioss' (two Newton updates)
//   tol, maxit   tolerance and iteration limit of 'converged'
struct PSMat {
    int type;
    double E, nu, rho, G, A11;
    double a, b, n, eps_max, sig_max, c, eps_dot0;
    int icc, vp, iplas, rmap, maxit;
    double tol;
};

// =======================================================================================
// Layered sections (crashproof/explicit/composite.py: LayeredSection, OrthotropicPlaneStress,
// TsaiWuCompSh)
// =======================================================================================

// Ply material of a layered section (one entry per material object of the section).
//   type     0 OrthotropicPlaneStress, 1 TsaiWuCompSh (OpenRadioss /MAT/COMPSH, Iform 0),
//            2 PlyDamage (crashproof/explicit/ply_damage.py), 3 CCF3DPlaneStress (its constants
//            in ShellParams.ccf, same index as the ply material)
//   nsv      state variables of the ply (0, 10, 27 or 31)
//   E1, E2, nu12, nu21, G12, Q00, Q01, Q11, Q22, nu13, nu23   elastic constants and the
//            reduced stiffness (reduced_stiffness) of the ply
//   F1 .. F12   Tsai-Wu coefficients; b, n, fmax, wpref, wpmax (already divided by wpref)
//   c, eps_rate0, fcut, icc   strain-rate effect; dmax, et, em, ef   tensile damage;
//   crf      ef - et (total tensile failure); ioff   deletion rule (its sign: stress decay)
// PlyDamage (type 2; dmax above is its dmax):
//   crit     0 HashinCriterion, 1 PuckCriterion (closed form)
//   tshear   1: shear = 'tensor' (gamma_12 / 2 in the equivalent displacements)
//   visc     1: max(eta) > 0 (backward Euler regularisation, else d^v = d)
//   XT, XC, YT, YC, SL   strengths of the criterion
//   Hashin:  alpha, ST2 = 2 ST, kmc = (YC / (2 ST))^2 - 1
//   Puck:    ppt, ppc = p_perp_par (+), (-); pppc = p_perp_perp (-); RppA; tau21c;
//            kA = 1 - ppt YT / SL; cC = 2 (1 + pppc) SL; c2 = 2 (1 + pppc)
//            (the Python float constants of PuckCriterion.iff_closed, evaluated there)
//   alft     criterion.alpha_ft; Gc, eta   fracture energies and viscosities of ft, fc, mt, mc
struct PlyMat {
    int type, nsv;
    double E1, E2, nu12, nu21, G12, Q00, Q01, Q11, Q22, nu13, nu23;
    double F1, F2, F11, F22, F44, F12, b, n, fmax, wpref, wpmax, c, eps_rate0, fcut, dmax;
    double et[2], em[2], ef[2], crf[2];
    int ioff, icc;
    int crit, tshear, visc;
    double XT, XC, YT, YC, SL, alpha, ST2, kmc, ppt, ppc, pppc, RppA, tau21c, kA, cC, c2, alft;
    double Gc[4], eta[4];
    int failm;   // PlyDamage failure = 'fibre+matrix'
};


// Block settings (constant over a run).
//   kind     0 Shell4 (Belytschko-Tsay, Ishell 1/4), 1 ShellQEPH (Ishell 24), 2 Shell3
//   ne, N, nsv  elements, points through the thickness, state variables per point
//   ishell   1 or 4 (Shell4)
//   frame    0 'bisector', 1 'v4' (Shell4.local_frame)
//   rotcorr  0 'none', 1 'full', 2 'normal', 3 'radioss' (Shell4)
//   hgE      0 'trapezoid', 1 'radioss' (Shell4 hourglass energy)
//   ithick   1: thickness update
//   proj     1: Belytschko-Leviathan projection of warped QEPH elements
//   hm, hf, hr   Shell4 hourglass coefficients
//   kshear   transverse shear factor (0 for QEPH with N = 1)
//   dn, dm   QEPH hourglass and membrane damping; Shell4: dn 1 rotary inertia 'scaled'
//   wave     wave speed of the time step; dtdamp = max(dn, dm) (QEPH)
//   drill    factor of the drilling penalty (Shell4.drilling; 0: none)
//   zhu      1: drilling rotations of Zhu and Zacharia (ShellQEPH drilling_model = 'zhu'),
//            2: the same with drill_coupling = 'radioss'
//   kdrill   factor k of the drilling stresses (ShellQEPH.kdrill)
//   zeta, wN, wM   points and weights through the thickness (thickness_rule)
// Layered section (m.type 2):
//   nply, ply  ply materials (ply: MAXPLY entries in a read-only buffer of the block, device
//            memory on CUDA; see ShellBlockBase); grp (N,) ply material of each point
//   ccf      MAXPLY CCF3DProps in the same buffer (entry j used when ply[j].type == 3)
//   lay_rule  deletion rule of the section (LayeredSection.delete_flag): 0 weight of the failed
//            points >= lay_thr (p_thick_fail >= 0), 1 number of failed points >= lay_nfc
//            (p_thick_fail < 0), 2 TsaiWuCompSh.element_failed of the single ply material
//            with n_f = lay_nf and the rule lay_io (Ioff, or -(Ioff + 1))
//   lay_epsd  1: a ply uses the strain rate (pass the element strain rate)
//   lay_imm   1: erosion = 'immediate' (Abaqus/Explicit): the erosion factor of a failed
//            element is set to 0 at once instead of 0.8
// FailureMaterial with FLDFailure criteria around the point material (crashproof/explicit/
// failure.py; LAY 3, fm 1):
//   fk0      state variables of the point material (k0); nsv those of the FailureMaterial
//   fie, filc   indices of the total strain (3) and of the element length
//   flccur   1: charlen_current (else the length of the first increment is kept)
//   nfc      number of criteria; per criterion c: fci its flag index (the damage at fci + 1),
//            fish Ifail_sh, fp the effective pthk (FailureMaterial._pthk_eff), fnp, foff the
//            points of its curve in S.fld
//   fw       thickness weights of the points (FailureMaterial.w)
// Tabulated or heated J2 material, or a FailureMaterial with any criteria (LAY 4):
//   sm       ShellMat (fex_shell_fm.h) in the device buffer of the block (null otherwise)
// AnisotropicPlaneStress, alone or in a FailureMaterial (LAY 5): sm->an
// Shell3 (kind 2, fex_shell_tri.h): ishell = ish3n, frame 0 lumping 'angle', 1 'equal', dn = the
// frequency ratio of the equilateral triangle (Shell3.reference_ratio)
struct ShellMat;
struct ShellParams {
    int kind, ne, N, nsv, ishell, frame, rotcorr, hgE, ithick, proj;
    double hm, hf, hr, kshear, dn, dm, wave, dtdamp, drill;
    int zhu;
    double kdrill;
    double zeta[MAXN], wN[MAXN], wM[MAXN];
    PSMat m;
    int nply, lay_rule, lay_nfc, lay_nf, lay_io, lay_epsd, lay_imm;
    double lay_thr;
    int grp[MAXN];
    const PlyMat* ply;             // MAXPLY entries (device buffer; null without a layered section)
    const CCF3DProps* ccf;         // MAXPLY entries (device buffer; null without a layered section)
    double dtdel;   // time-step deletion threshold (Shell4.dt_delete_threshold; 0: off)
    int dtdam;      // 1: time step on the damaged moduli (Shell4.dt_damaged)
    double dtfloor; // floor of the stiffness ratio of the damaged time step (Shell4.dt_damaged_floor)
    double dtrel;   // per-element time-step deletion ratio (Shell4.dt_delete_per_element; 0: off)
    // FailureMaterial with FLDFailure criteria around the point material (LAY 3; fm = 0 otherwise)
    int fm, fk0, fie, filc, flccur, nfc;
    int fci[MAXFLD], fish[MAXFLD], fnp[MAXFLD], foff[MAXFLD];
    double fp[MAXFLD];
    double fw[MAXN];
    const ShellMat* sm;            // LAY 4 (device buffer; null otherwise)
};

// Pointers into the tensors of one block (shapes in the file header); passed by value.
// PointSums: sums over the points of an element: weighted stresses, thickness strain, dissipated energy, deletion flag; plastic factors of QEPH.
struct PointSums { double sN[3] = {0., 0., 0.}, sM[3] = {0., 0., 0.}, s33 = 0., sden = 0., lsum = 0., ysum = 0.; bool failed = false, flowing = false; };
// PointsIn: what the points of an element need of it: thickness, increments of the membrane strains and curvatures, element strain rate, increment.
struct PointsIn { double t, de[3], dk[3], dt, epsd, alpha; };
// loop over the N points of each of ng consecutive elements in the lanes of a vector (fex_shell_pts.h)
typedef void (*PointLoop)(const PSMat& M, int ng, int N, int nsv, const double* zeta, const double* wN, const double* wM, const PointsIn* I,
                          double* sig, double* sv, bool dopf, PointSums* R);
constexpr int PTS_GROUP = 8;       // elements whose points go through that loop together (bt_group)
// PlySums: running sums over the plies of an element: weighted stresses, thickness strain, dissipated energy, weight and number of failed points.
struct PlySums { double sN[3], sM[3], s33, sden, wpf; int npf; };
// loop over n consecutive points of one PlyDamage material in the lanes of a vector (fex_shell_pts.h); adds to R
struct PlyMat;
typedef void (*PlyLoop)(const PlyMat& M, int n, int nsv, const double* zeta, const double* wN, const double* wM, double t, const double* de,
                        const double* dk, const double* cs, const double* sn, double* sig, double* sv, double dt, double lc, PlySums& R);

struct ShellArrays : fexb::DesignRows {
    const double *X0, *u, *v, *w;
    double *fint, *mint;
    const int32_t* conn;
    const int32_t *nlist, *nptr, *nadj;
    int nb;
    double *thk, *sig, *sv, *off;
    bool* active;
    double *tau, *Nres, *Mres, *Qres, *hg, *eint, *ehg, *edis, *estab, *fe, *dte;
    double *mdr, *edrill, *hgd, *hgv;
    double *kbv = nullptr, *qbv = nullptr, *evd = nullptr;   // bulk viscosity (fex_shell_bv.h), null: none
    double *khg = nullptr, *hga = nullptr;                   // hourglass control and shear of S4R (fex_shell_hg.h), null: that of hm, hf, hr
    const double *dtf;             // (ne,) factor of the time steps of a layered section (Shell4._dt_section), null: none
    const double* kdr;             // drilling stiffness of each element (Shell4.drill_geometry = 'initial'),
                                   // null: on the current area and thickness
    const double *lc, *ls, *Gts;   // layered section: cos, sin of the ply angle of each point
                                   // (ne, N), transverse shear stiffness (ne, 2, 2); LAY 5: cos, sin
                                   // of the rolling direction (ne, N); else null
    const double* fld;             // FLD curves of a FailureMaterial (LAY 3): per criterion c the
                                   // abscissae then the ordinates, fnp[c] each, from foff[c]; LAY 4:
                                   // hardening curves and tables of the criteria; else null
    double* edmd;                  // (ne,) damage part of edis (LAY 4 with ductile damage)
    PointLoop pts = nullptr;       // CPU, LAY 0 with J2 points: their loop in vectors; null: one after the other
    PlyLoop plies = nullptr;       // CPU, layered sections: loop over the points of PlyDamage plies in vectors; null: one after the other
};

// sq: square x^2.
// Notes: one product, no call of pow.
// References: none (elementary algebra).
FEX_HD inline double sq(double x) { return x * x; }
// torch.maximum / torch.minimum without the NaN propagation (not reached in valid states)
// Notes: with a NaN the second argument is returned; tmax and tmin propagate NaN.
// References: none (elementary algebra).
FEX_HD inline double dmax(double a, double b) { return a > b ? a : b; }
// dmin: smaller of two values (see dmax).
// Notes: with a NaN the second argument is returned.
// References: none (elementary algebra).
FEX_HD inline double dmin(double a, double b) { return a < b ? a : b; }

// =======================================================================================
// Materials
// =======================================================================================

// jc_pow_n: ep^n of the flow stress (ep itself for n = 1, negative ep clamped to 0 otherwise).
// Notes: hardening term ep^n of sigma_y = (a + b ep^n) q.
// References:
//   plane_stress.py, JohnsonCookHardening.flow (torch reference).
FEX_HD inline double jc_pow_n(const PSMat& M, double ep) {
    return M.n == 1. ? ep : pow(ep > 0. ? ep : 0., M.n);
}

// jc_flow_s: Johnson-Cook flow stress min((a + b pn) q, sig_max) from pn = jc_pow_n(ep)
// (JohnsonCookHardening.flow; sig_max multiplied by q for icc = 1).
// Notes: sigma_y = min((a + b pn) q, s_max), s_max = sig_max, or sig_max q for icc = 1.
// References:
//   plane_stress.py, JohnsonCookHardening.flow (torch reference); Johnson and Cook (1985).
FEX_HD inline double jc_flow_s(const PSMat& M, double pn, double q) {
    double smax = M.icc == 1 ? M.sig_max * q : M.sig_max;
    double s = (M.a + M.b * pn) * q;
    return s >= smax ? smax : s;
}

// jc_flow: flow stress s and hardening slope H at plastic strain ep and rate factor q
// (JohnsonCookHardening.flow: H = n b q max(ep, 1e-12)^(n-1), 0 on the cap).
// Notes:
//   H = d sigma_y / d ep at constant q. The clamp of ep keeps H finite at ep = 0 for n < 1.
// References:
//   plane_stress.py, JohnsonCookHardening.flow (torch reference); Johnson and Cook (1985).
FEX_HD inline void jc_flow(const PSMat& M, double ep, double q, double& s, double& H) {
    s = jc_flow_s(M, jc_pow_n(M, ep), q);
    double smax = M.icc == 1 ? M.sig_max * q : M.sig_max;
    if (s >= smax) {
        H = 0.;
    } else if (M.n == 1.) {
        H = M.b * q;
    } else {
        double epc = ep < 1e-12 ? 1e-12 : ep;
        H = M.n * M.b * q * pow(epc, M.n - 1.);
    }
}

// jc_rate_factor: q = 1 + c ln(max(rate, eps_dot0) / eps_dot0), 1 when c = 0.
// Notes: a rate below eps_dot0 gives q = 1; rate and eps_dot0 in 1/time.
// References:
//   plane_stress.py, JohnsonCookHardening.rate_factor (torch reference); Johnson and Cook (1985).
FEX_HD inline double jc_rate_factor(const PSMat& M, double rate) {
    if (M.c == 0.) return 1.;
    double r = rate < M.eps_dot0 ? M.eps_dot0 : rate;
    return 1. + M.c * log(r / M.eps_dot0);
}

// ps_update: stress update of one point (the update method of the material).
//
// Parameters:
//   d      (3,) strain increment 11, 22, 12 (engineering shear)
//   so     (3,) stress at the start
//   sv     (nsv,) state at the start
//   dt     increment; epsd element strain rate (vp 2); alpha strain-rate filter coefficient
//   s      out (3,) stress at the end
//   sv1    out (nsv,) state at the end (may not alias sv)
//   dener  out dissipated energy density; de33 out thickness strain increment
//   yld    out trial stress above the flow stress (last_yield)
//   qo, sy0o, pw1o  out (J2) rate factor, flow stress at the start and (ep + 1e-7)^(n-1)
//          (NaN when not evaluated), reused by the QEPH plastic factors
// Notes:
//   The powers ep^n of the flow stress at an unchanged plastic strain are evaluated once;
//   the values are those of evaluating JohnsonCookHardening.flow each time.
//   Trial stress s_t = s_o + C d (plane stress). With S1 = s11 + s22, S2 = s11 - s22 and
//   A = S1^2 / 4, B = 3/4 S2^2 + 3 s12^2 the von Mises stress is sqrt(A + B). The return on
//   x = dep / sigma_bar divides S1 by 1 + E x / (2 (1 - nu)) and S2, s12 by 1 + 3 G x; the
//   consistency condition sigma_bar(x) = sigma_y(ep + x sigma_bar) is solved for x (iplas 1).
//   iplas 0 scales the trial stress to the flow stress of the start, dep = (sbar_t - sy) / E.
//   Thickness strain: de33 = (-nu (d11 + d22) - (1 - 2 nu) ezz) / (1 - nu), ezz the in-plane
//   trace of the plastic strain increment. Dissipation: dener = 1/2 (s_o + s) . (d - C^-1 ds).
// References:
//   plane_stress.py, ElasticPlaneStress.update and J2JohnsonCookPlaneStress.update (torch
//   reference); Simo and Taylor (1986), plane-stress return mapping.
FEX_HD inline void ps_update(const PSMat& M, const double* d, const double* so, const double* sv,
                             double dt, double epsd, double alpha, double* s, double* sv1,
                             double& dener, double& de33, bool& yld, double& qo, double& sy0o,
                             double& pw1o) {
    const double E = M.E, nu = M.nu, G = M.G, A11 = M.A11;
    double st[3];
    st[0] = so[0] + A11 * (d[0] + nu * d[1]);
    st[1] = so[1] + A11 * (d[1] + nu * d[0]);
    st[2] = so[2] + G * d[2];
    if (M.type == 0) {
        de33 = -nu / (1. - nu) * (d[0] + d[1]);
        s[0] = st[0]; s[1] = st[1]; s[2] = st[2];
        dener = 0.;
        yld = false;
        qo = 1.; sy0o = 0.; pw1o = NAN;
        return;
    }
    double ep = sv[0];
    // strain rate of the rate term (_rate)
    double rate;
    if (M.vp == 1) {
        rate = sv[1];
    } else {
        double e;
        if (M.vp == 2) {
            e = epsd;
        } else {
            double dav = (d[0] + d[1]) / 3.;
            double e1 = d[0] - dav, e2 = d[1] - dav, e3 = -dav, e4 = 0.5 * d[2];
            e = sqrt((2. / 3.) * (e1 * e1 + e2 * e2 + e3 * e3 + 2. * (e4 * e4))) / dt;
        }
        rate = alpha * e + (1. - alpha) * sv[1];
    }
    double q = jc_rate_factor(M, rate);
    double S1t = st[0] + st[1], S2t = st[0] - st[1], tt = st[2];
    double A = 0.25 * (S1t * S1t), B = 0.75 * (S2t * S2t) + 3. * (tt * tt);
    double sbt = sqrt(A + B);
    double pn0 = jc_pow_n(M, ep);
    double sy0 = jc_flow_s(M, pn0, q);
    yld = (sbt > sy0) && (ep < M.eps_max);
    double pw1 = NAN;
    double dep, ezz, syn;
    if (M.iplas == 0) {
        double r = yld ? sy0 / (sbt < 1e-300 ? 1e-300 : sbt) : 1.;
        s[0] = st[0] * r; s[1] = st[1] * r; s[2] = st[2] * r;
        dep = yld ? (sbt - sy0) / E : 0.;
        ezz = dep * 0.5 * (s[0] + s[1]) / sy0;
        syn = sy0;
    } else if (M.rmap == 1) {
        // OpenRadioss Iplas 1: two Newton updates with the hardening slope of the start
        double smax = M.icc == 1 ? M.sig_max * q : M.sig_max;
        double Hs;
        if (M.n != 1.) {
            pw1 = pow(ep + 1e-7, M.n - 1.);
            Hs = M.n * M.b * q * pw1;
        } else {
            Hs = M.b * q;
        }
        if (sy0 >= smax) Hs = 0.;
        double c1 = 1. / (1. - nu), c2 = 3. / (1. + nu);
        dep = yld ? (sbt - sy0) / (3. * G + Hs) : 0.;
        double Y;
        for (int it = 0; it < 2; it++) {
            Y = jc_flow_s(M, dep == 0. ? pn0 : jc_pow_n(M, ep + dep), q);
            double r = 0.5 * E * dep / Y;
            double p = 1. / (1. + c1 * r), ss = 1. / (1. + c2 * r);
            double f = A * p * p + B * ss * ss - Y * Y;
            double df = -(A * c1 * (p * p * p) + B * c2 * (ss * ss * ss)) * (E - 2. * r * Hs) / Y - 2. * Hs * Y;
            if (dep > 0.) {
                double dn = dep - f / df;
                dep = dn < 0. ? 0. : dn;
            } else {
                dep = 0.;
            }
        }
        Y = jc_flow_s(M, dep == 0. ? pn0 : jc_pow_n(M, ep + dep), q);
        double x = dep / Y;
        double p = 1. / (1. + 0.5 * E * c1 * x), ss = 1. / (1. + 0.5 * E * c2 * x);
        double S1 = (st[0] + st[1]) * p, S2 = (st[0] - st[1]) * ss;
        if (yld) {
            s[0] = 0.5 * (S1 + S2); s[1] = 0.5 * (S1 - S2); s[2] = st[2] * ss;
        } else {
            s[0] = st[0]; s[1] = st[1]; s[2] = st[2];
        }
        ezz = yld ? 0.5 * x * S1 : 0.;
        syn = yld ? Y : sy0;
    } else {
        // converged plane-stress return: Newton safeguarded by bisection on x = dep / sigma_bar
        double al = E / (2. * (1. - nu)), be = 3. * G;
        double smax0 = M.icc == 1 ? M.sig_max * q : M.sig_max;
        double H0 = sy0 >= smax0 ? 0. : (M.n == 1. ? M.b * q
                                         : M.n * M.b * q * pow(ep < 1e-12 ? 1e-12 : ep, M.n - 1.));
        double lo = 0., hi = yld ? (sbt / sy0 - 1.) / al : 0.;
        double x0 = (sbt - sy0) / (be + H0) / sy0;
        double x = x0 > 0.5 * hi ? 0.5 * hi : x0;
        if (!yld) x = 0.;
        bool act = yld;
        for (int it = 0; it < M.maxit; it++) {
            double p = 1. / (1. + al * x), ss = 1. / (1. + be * x);
            double sb = sqrt(A * p * p + B * ss * ss);
            double dsb = -(A * al * (p * p * p) + B * be * (ss * ss * ss)) / (sb < 1e-300 ? 1e-300 : sb);
            double sy, Hs;
            jc_flow(M, ep + x * sb, q, sy, Hs);
            double res = sb - sy;
            act = act && (fabs(res) > M.tol * sy);
            if (!act) break;
            if (res > 0.) lo = x;
            if (res < 0.) hi = x;
            double dres = dsb - Hs * (sb + x * dsb);
            double xn = x - res / dres;
            if (!((xn > lo) && (xn < hi))) xn = 0.5 * (lo + hi);
            x = xn;
        }
        double p = 1. / (1. + al * x), ss = 1. / (1. + be * x);
        double S1 = S1t * p, S2 = S2t * ss;
        s[0] = 0.5 * (S1 + S2); s[1] = 0.5 * (S1 - S2); s[2] = tt * ss;
        double sb = sqrt(A * p * p + B * ss * ss);
        dep = yld ? x * sb : 0.;
        ezz = 0.5 * x * S1;
        syn = yld ? sb : sy0;
    }
    de33 = (-nu * (d[0] + d[1]) - (1. - 2. * nu) * ezz) / (1. - nu);
    double ds0 = s[0] - so[0], ds1 = s[1] - so[1], ds2 = s[2] - so[2];
    double dp0 = d[0] - (ds0 - nu * ds1) / E;
    double dp1 = d[1] - (ds1 - nu * ds0) / E;
    double dp2 = d[2] - ds2 / G;
    dener = 0.5 * ((so[0] + s[0]) * dp0 + (so[1] + s[1]) * dp1 + (so[2] + s[2]) * dp2);
    sv1[0] = ep + dep;
    sv1[1] = M.vp == 1 ? alpha * dep / dt + (1. - alpha) * sv[1] : rate;
    sv1[2] = syn;
    qo = q;
    sy0o = sy0;
    pw1o = pw1;
}

}  // namespace fexs

// smallest plastic strain in the slope of the hardening curve (QEPH plastic factors; shell4.py, _EP_SLOPE)
constexpr double EP_SLOPE = 1e-7;
#include "fex_shell_fm.h"   // ShellMat, fm_point: tabulated / heated J2 and FailureMaterial (LAY 4)

namespace fexs {

// NaN-propagating maximum / minimum (torch.maximum, torch.minimum, clamp)
// Notes: NaN when a or b is NaN, so an invalid state is not hidden by a clamp.
// References: none (elementary algebra).
FEX_HD inline double tmax(double a, double b) { return (a != a || b != b) ? NAN : (a > b ? a : b); }
// tmin: smaller of two values, NaN when one is NaN (see tmax).
// Notes: as torch.minimum.
// References: none (elementary algebra).
FEX_HD inline double tmin(double a, double b) { return (a != a || b != b) ? NAN : (a < b ? a : b); }

// tpow: x ** p of a tensor and a Python float as torch evaluates it (exact special cases of
// the exponents 0, 1, 2, 0.5, -0.5, -1; std::pow otherwise).
// Notes: the special cases avoid the last-bit differences between pow and the products.
// References: none (elementary algebra).
FEX_HD inline double tpow(double x, double p) {
    if (p == 0.) return 1.;
    if (p == 1.) return x;
    if (p == 2.) return x * x;
    if (p == 0.5) return sqrt(x);
    if (p == -1.) return 1. / x;
    if (p == -0.5) {
#ifdef __CUDA_ARCH__
        return rsqrt(x);
#else
        return 1. / sqrt(x);
#endif
    }
    return pow(x, p);
}

// rotate_strain / rotate_stress of composite.py for one point, c = cos theta, s = sin theta
// (inverse: ply to element frame).
// Notes:
//   r11 = c^2 d11 + s^2 d22 + c s d12, r22 = s^2 d11 + c^2 d22 - c s d12,
//   r12 = 2 c s (d22 - d11) + (c^2 - s^2) d12 (engineering shear). r must not alias d.
// References:
//   composite.py, rotate_strain (torch reference); Jones (1999), chapter 2.
FEX_HD inline void rot_strain(const double* d, double c, double s, double* r) {
    double cc = c * c, ss = s * s, cs = c * s;
    r[0] = cc * d[0] + ss * d[1] + cs * d[2];
    r[1] = ss * d[0] + cc * d[1] - cs * d[2];
    r[2] = 2. * cs * (d[1] - d[0]) + (cc - ss) * d[2];
}
// rot_stress: stress sg (11, 22, 12) of the element axes in the ply axes, or back (inverse).
// Notes:
//   r11 = c^2 s11 + s^2 s22 + 2 c s s12, r22 = s^2 s11 + c^2 s22 - 2 c s s12,
//   r12 = c s (s22 - s11) + (c^2 - s^2) s12; the inverse has -s in place of s. r must not alias sg.
// References:
//   composite.py, rotate_stress (torch reference); Jones (1999), chapter 2.
FEX_HD inline void rot_stress(const double* sg, double c, double s, bool inverse, double* r) {
    if (inverse) s = -s;
    double cc = c * c, ss = s * s, cs = c * s;
    r[0] = cc * sg[0] + ss * sg[1] + 2. * cs * sg[2];
    r[1] = ss * sg[0] + cc * sg[1] - 2. * cs * sg[2];
    r[2] = cs * (sg[1] - sg[0]) + (cc - ss) * sg[2];
}

// tw_compliance: elastic strain of the stress sg with the damage d1, d2 active at its signs
// (TsaiWuCompSh._compliance_strain).
// Notes:
//   e11 = (s11 / k1 - nu12 s22) / E1, e22 = (s22 / k2 - nu21 s11) / E2, e12 = s12 / (k1 k2 G12),
//   k_i = 1 - d_i for a tensile stress s_ii >= 0 and 1 otherwise. The Poisson terms are dropped
//   while k1 or k2 is below 1.
// References:
//   composite.py, TsaiWuCompSh._compliance_strain (torch reference).
FEX_HD inline void tw_compliance(const PlyMat& M, const double* sg, double d1, double d2, double* e) {
    double de1 = sg[0] >= 0. ? 1. - d1 : 1., de2 = sg[1] >= 0. ? 1. - d2 : 1.;
    double sc = (de1 >= 1. && de2 >= 1.) ? 1. : 0.;
    e[0] = (sg[0] / de1 - M.nu12 * sg[1] * sc) / M.E1;
    e[1] = (sg[1] / de2 - M.nu21 * sg[0] * sc) / M.E2;
    e[2] = sg[2] / (de1 * de2 * M.G12);
}

// tw_bits: failure state of a ply point (TsaiWuCompSh._fail_bits): plastic work, total
// tensile failure 1 and 2, damage 1 and 2 at dmax.
// Notes:
//   sv[0] is the plastic work, negative once its limit is reached; sv[1], sv[2] the damages;
//   sv[3], sv[4] the crack strains, compared with crf = ef - et.
// References:
//   composite.py, TsaiWuCompSh._fail_bits (torch reference).
FEX_HD inline void tw_bits(const PlyMat& M, const double* sv, bool& wp, bool& t1, bool& t2, bool& d1,
                           bool& d2) {
    wp = sv[0] < 0.; t1 = sv[3] >= M.crf[0]; t2 = sv[4] >= M.crf[1];
    d1 = sv[1] >= M.dmax; d2 = sv[2] >= M.dmax;
}

// =======================================================================================
// PlyDamage (crashproof/explicit/ply_damage.py: PlyDamage, HashinCriterion, PuckCriterion
// with method 'closed'). State variables as ply_damage.SV: 0-3 f, 4-7 delta0, 8-11 deltaf,
// 12-15 d, 16-19 dv, 20-22 eps, 23 failed, 24 theta, 25 iff_mode, 26 edis; modes ft, fc, mt, mc.
// =======================================================================================

// pd_select: PlyDamage._select, the damage df, dm, ds of the signs t1, t2 (bounded by dmax).
// Notes:
//   df = d_ft or d_fc and dm = d_mt or d_mc by the signs (t1, t2 true: tension);
//   ds = 1 - (1 - d_ft)(1 - d_fc)(1 - d_mt)(1 - d_mc).
// References:
//   ply_damage.py, PlyDamage._select (torch reference); Lapczyk and Hurtado (2007).
FEX_HD inline void pd_select(const PlyMat& M, const double* d, bool t1, bool t2, double& df, double& dm,
                             double& ds) {
    df = tmin(t1 ? d[0] : d[1], M.dmax);
    dm = tmin(t2 ? d[2] : d[3], M.dmax);
    ds = tmin(1. - (1. - d[0]) * (1. - d[1]) * (1. - d[2]) * (1. - d[3]), M.dmax);
}

// pd_effective: PlyDamage._effective, effective stress of the total strain e.
// Notes:
//   sigma_eff = M C_d e, M = diag(1 / (1 - df), 1 / (1 - dm), 1 / (1 - ds)), written without a
//   division by 1 - d: with D = 1 - (1 - df)(1 - dm) nu12 nu21,
//   s11 = E1 (e11 + (1 - dm) nu21 e22) / D, s22 = E2 ((1 - df) nu12 e11 + e22) / D, s12 = G12 e12.
// References:
//   ply_damage.py, PlyDamage._effective (torch reference); Lapczyk and Hurtado (2007).
FEX_HD inline void pd_effective(const PlyMat& M, const double* e, double df, double dm, double* s) {
    double D = 1. - (1. - df) * (1. - dm) * M.nu12 * M.nu21;
    s[0] = M.E1 * (e[0] + (1. - dm) * M.nu21 * e[1]) / D;
    s[1] = M.E2 * ((1. - df) * M.nu12 * e[0] + e[1]) / D;
    s[2] = M.G12 * e[2];
}

// pd_stress: PlyDamage.stress, nominal stress C_d e.
// Notes:
//   With D as in pd_effective and a = (1 - df)(1 - dm) nu21 E1:
//   s11 = ((1 - df) E1 e11 + a e22) / D, s22 = (a e11 + (1 - dm) E2 e22) / D,
//   s12 = (1 - ds) G12 e12.
// References:
//   ply_damage.py, PlyDamage.stress (torch reference); Lapczyk and Hurtado (2007).
FEX_HD inline void pd_stress(const PlyMat& M, const double* e, double df, double dm, double ds, double* s) {
    double D = 1. - (1. - df) * (1. - dm) * M.nu12 * M.nu21;
    double a = (1. - df) * (1. - dm) * M.nu21 * M.E1;
    s[0] = ((1. - df) * M.E1 * e[0] + a * e[1]) / D;
    s[1] = (a * e[0] + (1. - dm) * M.E2 * e[1]) / D;
    s[2] = (1. - ds) * M.G12 * e[2];
}

// pd_signs: PlyDamage.signs, sign conditions t1, t2 and the effective stress s with the damage d.
// Notes:
//   The signs depend on the damage and the damage on the signs. Two passes: the signs of the
//   undamaged stress select the damage, the effective stress with it gives the final signs.
// References:
//   ply_damage.py, PlyDamage.signs (torch reference).
FEX_HD inline void pd_signs(const PlyMat& M, const double* e, const double* d, bool& t1, bool& t2, double* s) {
    double s0[3], df, dm, ds;
    pd_effective(M, e, tmin(0., M.dmax), tmin(0., M.dmax), s0);
    pd_select(M, d, s0[0] >= 0., s0[1] >= 0., df, dm, ds);
    pd_effective(M, e, df, dm, s);
    t1 = s[0] >= 0.;
    t2 = s[1] >= 0.;
}

// pd_exposure: criterion.exposure, stress exposures f (4) of the effective stress s; th, md the
// fracture angle and IFF mode (Puck; unchanged for Hashin).
// Notes:
//   f = 1 is the onset of a mode; f scales linearly with the stress. Hashin, with q = (s12 / SL)^2:
//   f_ft = sqrt((s11 / XT)^2 + alpha q), f_fc = -s11 / XC, f_mt = sqrt((s22 / YT)^2 + q) and f_mc
//   the positive root of f^2 = kmc s22 / YC f + (s22 / (2 ST))^2 + q.
//   Puck, plane stress: f_ft = s11 / XT, f_fc = -s11 / XC and the inter-fibre modes A (s22 >= 0),
//   B and C (s22 < 0; C for |s22| tau21c > RppA |s12|), all in closed form; mode C has the fracture
//   angle th = acos(sqrt((1 + (RppA s12 / (SL s22))^2) / (2 (1 + pppc)))) [rad].
// References:
//   ply_damage.py, HashinCriterion.exposure, PuckCriterion.exposure and iff_closed (torch
//   reference); Hashin and Rotem (1973), Hashin (1980); Puck and Schuermann (1998, 2002).
FEX_HD inline void pd_exposure(const PlyMat& M, const double* s, double* f, double& th, double& md) {
    const double s1 = s[0], s2 = s[1], t = s[2];
    if (M.crit == 0) {   // HashinCriterion.exposure
        double q = sq(t / M.SL);
        f[0] = s1 >= 0. ? sqrt(sq(s1 / M.XT) + M.alpha * q) : 0.;
        f[1] = s1 < 0. ? -s1 / M.XC : 0.;
        f[2] = s2 >= 0. ? sqrt(sq(s2 / M.YT) + q) : 0.;
        double b = sq(s2 / M.ST2) + q;
        double c = M.kmc * s2 / M.YC;
        f[3] = s2 < 0. ? 0.5 * (c + sqrt(c * c + 4. * b)) : 0.;
        return;
    }
    // PuckCriterion.exposure with iff_closed
    const double R = M.SL, Rp = M.YT, Rc = M.YC, t21 = t;
    f[0] = s1 >= 0. ? s1 / M.XT : 0.;
    f[1] = s1 < 0. ? -s1 / M.XC : 0.;
    double ta = fabs(t21);
    double fA = sqrt(sq(t21 / R) + sq(M.kA * s2 / Rp)) + M.ppt * s2 / R;
    double fB = (sqrt(t21 * t21 + sq(M.ppc * s2)) + M.ppc * s2) / R;
    bool neg = s2 < 0.;
    double sn = neg ? s2 : -1.;
    double fC = (sq(t21 / M.cC) + sq(sn / Rc)) * Rc / (-sn);
    bool isB = neg && (fabs(s2) * M.tau21c <= M.RppA * ta);
    bool isC = neg && !isB;
    double fi = isC ? fC : (isB ? fB : fA);
    double r = sq(M.RppA * t21 / (R * sn));
    double cth = sqrt(tmin((r + 1.) / M.c2, 1.));
    th = isC ? acos(cth) : 0.;
    md = isC ? 3. : (isB ? 2. : 1.);
    f[2] = s2 >= 0. ? fi : 0.;
    f[3] = s2 < 0. ? fi : 0.;
}

// pd_equivalent: PlyDamage.equivalent, equivalent displacements dq and stresses seq (4) of the
// total strain e and the stress s, characteristic length lc.
// Notes:
//   With <x> = max(x, 0) and g the shear strain e12 (e12 / 2 for tshear):
//   ft: dq = lc sqrt(<e11>^2 + alpha g^2), fc: lc <-e11>, mt: lc sqrt(<e22>^2 + g^2),
//   mc: lc sqrt(<-e22>^2 + g^2). seq is the work of the same components divided by dq / lc:
//   for example ft (<s11> <e11> + alpha s12 g) / (dq / lc); 0 for dq = 0.
// References:
//   ply_damage.py, PlyDamage.equivalent (torch reference); Lapczyk and Hurtado (2007).
FEX_HD inline void pd_equivalent(const PlyMat& M, const double* e, const double* s, double lc, double* dq,
                                 double* seq) {
    double g = M.tshear ? 0.5 * e[2] : e[2];
    double a = M.alft;
    double e1p = tmax(e[0], 0.), e1n = tmax(-e[0], 0.);
    double e2p = tmax(e[1], 0.), e2n = tmax(-e[1], 0.);
    double s1p = tmax(s[0], 0.), s1n = tmax(-s[0], 0.);
    double s2p = tmax(s[1], 0.), s2n = tmax(-s[1], 0.);
    double tg = s[2] * g;
    double q[4] = {sqrt(e1p * e1p + a * g * g), e1n, sqrt(e2p * e2p + g * g), sqrt(e2n * e2n + g * g)};
    double w[4] = {s1p * e1p + a * tg, s1n * e1n, s2p * e2p + tg, s2n * e2n + tg};
    for (int i = 0; i < 4; i++) {
        seq[i] = q[i] > 0. ? w[i] / q[i] : 0.;
        dq[i] = lc * q[i];
    }
}

// pd_update: PlyDamage.update of one point in the ply axes; arguments as ply_update, lc the
// characteristic length (the shells pass sqrt(A)). sv1 may not alias sv.
// Notes:
//   At the onset of a mode (f >= 1) the equivalent displacement and stress are scaled back to
//   f = 1: delta0 = dq / f, sigma0 = seq / f, deltaf = max(2 Gc / sigma0, delta0). Then
//   d = deltaf (dq - delta0) / (dq (deltaf - delta0)), limited to [0, 1] and never decreasing.
//   Viscous damage, backward Euler: dv = (eta dv_old + dt d) / (eta + dt). The stress is
//   C_d(dv) e of the total strain. Dissipated energy density: trapezoidal work of the increment
//   minus the change of 1/2 s . e. The point fails when a fibre damage (or a matrix damage with
//   failm) reaches dmax.
// References:
//   ply_damage.py, PlyDamage.update (torch reference); Lapczyk and Hurtado (2007); Bazant and Oh
//   (1983) for the element length in the softening law.
FEX_HD inline void pd_update(const PlyMat& M, const double* d, const double* so, const double* sv, double dt,
                             double lc, double* s, double* sv1, double& dener, double& de33) {
    double e_old[3] = {sv[20], sv[21], sv[22]};
    double e[3] = {e_old[0] + d[0], e_old[1] + d[1], e_old[2] + d[2]};
    const double* d_old = sv + 12;
    const double* dv_old = sv + 16;
    bool t1, t2;
    double seff[3];
    pd_signs(M, e, dv_old, t1, t2, seff);
    bool act[4] = {t1, !t1, t2, !t2};
    // trial (nominal) stress with the damage of the start
    double df, dm, ds, sig_t[3];
    pd_select(M, dv_old, t1, t2, df, dm, ds);
    pd_stress(M, e, df, dm, ds, sig_t);
    double f[4], th = sv[24], md = sv[25];
    double thn = 0., mdn = 0.;
    pd_exposure(M, seff, f, thn, mdn);
    double dq[4], seq[4];
    pd_equivalent(M, e, sig_t, lc, dq, seq);
    double d0[4], dfin[4], dd[4], dv[4];
    bool newm[4];
    for (int i = 0; i < 4; i++) {
        f[i] = act[i] ? f[i] : 0.;
        bool started = sv[i] >= 1.;
        newm[i] = act[i] && (f[i] >= 1.) && !started;
        double fs = newm[i] ? f[i] : 1.;
        d0[i] = newm[i] ? dq[i] / fs : sv[4 + i];
        double s0 = tmax(seq[i] / fs, 1e-300);
        dfin[i] = newm[i] ? tmax(2. * M.Gc[i] / s0, d0[i]) : sv[8 + i];
        // damage evolution (linear softening on the equivalent displacement)
        // a mode with Gc = inf has no softening: it stays undamaged (dfin = inf)
        bool on = act[i] && (started || newm[i]) && (dq[i] > d0[i]) && (dfin[i] <= DBL_MAX);
        double span = dfin[i] - d0[i];
        double dn = span > 0. ? dfin[i] * (dq[i] - d0[i]) / ((dq[i] > 0. ? dq[i] : 1.) * (span > 0. ? span : 1.))
                              : 1.;
        dn = tmin(tmax(dn, 0.), 1.);
        dd[i] = on ? tmax(d_old[i], dn) : d_old[i];
        // viscous regularisation (backward Euler)
        double v = M.visc ? (M.eta[i] * dv_old[i] + dt * dd[i]) / (M.eta[i] + dt) : dd[i];
        dv[i] = tmax(v, dv_old[i]);
    }
    // stress with the damage of the end
    double sx[3];
    pd_signs(M, e, dv, t1, t2, sx);
    pd_select(M, dv, t1, t2, df, dm, ds);
    pd_stress(M, e, df, dm, ds, s);
    const double dlim = M.dmax * (1. - 1e-12);   // the regularised damage can end an ulp below dmax
    bool failed = (sv[23] > 0.5) || (tmax(dv[0], dv[1]) >= dlim);
    if (M.failm) failed = failed || (tmax(dv[2], dv[3]) >= dlim);   // failure = 'fibre+matrix'
    dener = (0.5 * (so[0] + s[0]) * d[0] + 0.5 * (so[1] + s[1]) * d[1] + 0.5 * (so[2] + s[2]) * d[2])
            - 0.5 * ((s[0] * e[0] + s[1] * e[1] + s[2] * e[2]) - (so[0] * e_old[0] + so[1] * e_old[1] + so[2] * e_old[2]));
    if (M.crit == 1 && (newm[2] || newm[3])) { th = thn; md = mdn; }
    for (int i = 0; i < 4; i++) {
        sv1[i] = tmax(sv[i], f[i]);
        sv1[4 + i] = d0[i]; sv1[8 + i] = dfin[i]; sv1[12 + i] = dd[i]; sv1[16 + i] = dv[i];
    }
    sv1[20] = e[0]; sv1[21] = e[1]; sv1[22] = e[2];
    sv1[23] = failed ? 1. : 0.;
    sv1[24] = th; sv1[25] = md;
    sv1[26] = sv[26] + dener;
    double ds0 = s[0] - so[0], ds1 = s[1] - so[1];
    de33 = -M.nu13 * ds0 / M.E1 - M.nu23 * ds1 / M.E2;
}

// ply_update: stress update of one point in the ply axes (OrthotropicPlaneStress.update,
// TsaiWuCompSh.update, PlyDamage.update); arguments as ps_update, lc the characteristic length
// (PlyDamage; sv1 may not alias sv).
// Notes:
//   Type 0: ds = Q d, no dissipation. Type 1: Tsai-Wu criterion F(s) = f(wp, rate) of the Radioss
//   Reference Guide, checked on the trial stress with the damaged moduli. With g = dF/ds at the start
//   of the increment and r = (g1, g2, 2 g12) the flow in engineering strains, the step is
//   lambda = g.(s_t - s_o) / (g.C r + H s_o.r), s = s_t - lambda C r, H = q b n wp^(n-1);
//   lambda < 0 where a point outside the criterion unloads without reaching it (as OpenRadioss).
//   Damage d = em x / ((em - et)(x + et)), x the strain since its initiation. A failed point keeps
//   the fraction 0.8 (measured on OpenRadioss runs) of its stress per increment. dener is the
//   trapezoidal work minus the change of the elastic energy.
// References:
//   composite.py, OrthotropicPlaneStress.update and TsaiWuCompSh.update (torch reference); Tsai
//   and Wu (1971); Radioss Reference Guide, /MAT/LAW25 (COMPSH), Tsai-Wu formulation; Simo and
//   Hughes (1998), Computational Inelasticity, for the linearised step.
FEX_HD inline void ply_update(const PlyMat& M, const double* d, const double* so, const double* sv,
                              double dt, double epsd, double lc, double* s, double* sv1, double& dener,
                              double& de33) {
    if (M.type == 2) {
        pd_update(M, d, so, sv, dt, lc, s, sv1, dener, de33);
        return;
    }
    if (M.type == 0) {
        double ds[3] = {M.Q00 * d[0] + M.Q01 * d[1], M.Q01 * d[0] + M.Q11 * d[1], M.Q22 * d[2]};
        for (int i = 0; i < 3; i++) s[i] = so[i] + ds[i];
        dener = 0.;
        de33 = -M.nu13 * ds[0] / M.E1 - M.nu23 * ds[1] / M.E2;
        return;
    }
    // type 1, TsaiWuCompSh.update
    double dm[2] = {sv[1], sv[2]}, x[2] = {sv[3], sv[4]}, fac[2], tot[3];
    bool dead = x[0] >= M.ef[0] - M.et[0] || x[1] >= M.ef[1] - M.et[1] || (M.ioff >= 0 && sv[0] < 0.);
    double de[3];
    for (int i = 0; i < 3; i++) { de[i] = dead ? 0. : d[i]; tot[i] = sv[5 + i] + d[i]; }
    // tensile damage under the strain since the initiation
    for (int i = 0; i < 2; i++) {
        bool has = fabs(M.et[i]) <= DBL_MAX;
        fac[i] = has ? M.em[i] / (M.em[i] - M.et[i]) : 0.;
        if (has && dm[i] > 0.) {
            x[i] = x[i] + de[i];
            double e = x[i] + M.et[i];
            dm[i] = tmax(dm[i], tmin(fac[i] * x[i] / (e == 0. ? 1. : e), M.dmax));
        }
    }
    // trial stress with the damaged moduli; tension judged on the stress of the start
    double ee[3], es[3];
    tw_compliance(M, so, sv[1], sv[2], es);
    for (int i = 0; i < 3; i++) ee[i] = es[i] + de[i];
    double k1 = so[0] >= 0. ? 1. - dm[0] : 1., k2 = so[1] >= 0. ? 1. - dm[1] : 1.;
    bool whole = k1 >= 1. && k2 >= 1.;
    double C11 = whole ? M.Q00 : k1 * M.E1, C22 = whole ? M.Q11 : k2 * M.E2, C12 = whole ? M.Q01 : 0.,
           C33 = k1 * k2 * M.G12;
    double st[3] = {C11 * ee[0] + C12 * ee[1], C12 * ee[0] + C22 * ee[1], C33 * ee[2]};
    // limit of the criterion: hardening and strain rate
    double rate = sv[8], q = 1.;
    if (M.c != 0.) {
        double a = M.fcut <= DBL_MAX ? tmin(1., 2. * M_PI * M.fcut * dt) : 1.;
        rate = a * epsd + (1. - a) * sv[8];
        q = 1. + M.c * log(tmax(rate / M.eps_rate0, 1.));
    }
    double fmax = (M.icc == 1 || M.icc == 3) ? M.fmax * q : M.fmax, W = fabs(sv[0]);
    double f = tmin((1. + M.b * pow(W, M.n)) * q, fmax);
    double F = M.F1 * st[0] + M.F2 * st[1] + M.F11 * (st[0] * st[0]) + M.F22 * (st[1] * st[1])
             + M.F44 * (st[2] * st[2]) + 2. * M.F12 * st[0] * st[1];
    for (int i = 0; i < 3; i++) s[i] = st[i];
    if (!dead && F > f) {
        // one linearised step along the gradient at the start of the increment
        double g[3] = {M.F1 + 2. * M.F11 * so[0] + 2. * M.F12 * so[1],
                       M.F2 + 2. * M.F22 * so[1] + 2. * M.F12 * so[0], 2. * M.F44 * so[2]};
        double r[3] = {g[0], g[1], 2. * g[2]};
        double Cr[3] = {C11 * r[0] + C12 * r[1], C12 * r[0] + C22 * r[1], C33 * r[2]};
        double H = (W > 0. && f < fmax) ? q * M.b * M.n * pow(W, M.n - 1.) : 0.;
        double den = (g[0] * Cr[0] + g[1] * Cr[1] + g[2] * Cr[2])
                   + H * (so[0] * r[0] + so[1] * r[1] + so[2] * r[2]);
        double lam = (g[0] * (st[0] - so[0]) + g[1] * (st[1] - so[1]) + g[2] * (st[2] - so[2])) / den;
        double dp[3] = {lam * r[0], lam * r[1], lam * r[2]};
        s[0] = st[0] - (C11 * dp[0] + C12 * dp[1]);
        s[1] = st[1] - (C12 * dp[0] + C22 * dp[1]);
        s[2] = st[2] - C33 * dp[2];
        W += tmax(0.5 * ((so[0] + s[0]) * dp[0] + (so[1] + s[1]) * dp[1] + (so[2] + s[2]) * dp[2]), 0.) / M.wpref;
    }
    // stress of a failed point (TsaiWuCompSh.decay)
    if (dead) for (int i = 0; i < 3; i++) s[i] = 0.8 * so[i];
    for (int i = 0; i < 2; i++)      // initiation, active from the next increment on
        if (fac[i] != 0. && dm[i] == 0. && tot[i] >= M.et[i])
            dm[i] = tmin(fac[i] * (tot[i] - M.et[i]) / tot[i], M.dmax);
    double wmax = (M.icc == 3 || M.icc == 4) ? M.wpmax * q : M.wpmax;
    double index = tmax(sv[9], tmin(F / f, 1.));
    // dissipation: stress work less the change of the elastic energy (damage of each end)
    double e1[3];
    tw_compliance(M, s, dm[0], dm[1], e1);
    dener = 0.5 * ((so[0] + s[0]) * d[0] + (so[1] + s[1]) * d[1] + (so[2] + s[2]) * d[2])
          - 0.5 * (s[0] * e1[0] + s[1] * e1[1] + s[2] * e1[2])
          + 0.5 * (so[0] * es[0] + so[1] * es[1] + so[2] * es[2]);
    de33 = -M.nu13 * (s[0] - so[0]) / M.E1 - M.nu23 * (s[1] - so[1]) / M.E2;
    sv1[0] = (W >= wmax || sv[0] < 0.) ? -W : W;
    sv1[1] = dm[0]; sv1[2] = dm[1]; sv1[3] = x[0]; sv1[4] = x[1];
    for (int i = 0; i < 3; i++) sv1[5 + i] = tot[i];
    sv1[8] = rate; sv1[9] = index;
}

// ccf_update: CCF3DPlaneStress.update of one point in the ply axes (ply type 3); arguments as
// ply_update, C the ccf3d constants of the ply material, lc the characteristic length (sqrt(A),
// replaced by PROPS l when > 0 inside ccf3d_core), sv1 (31) a copy of sv on entry.
// Notes:
//   Plane stress (CCF3DPlaneStress.thickness_strain): with eps = e0 + (d11, d22, ., d12, 0, 0),
//   e0 = SDV 25-30 and q_i = 1 - d_i of the start of the increment (SDV 5-7, clamped to
//   [0, 0.999999]), the effective stress shat33 is linear in eps33, so sigma33 = (1 - d3) shat33 = 0
//   gives the thickness strain increment
//     d33 = -shat33(eps|eps33=0) / shat33(e_33) - e0_33,
//   both terms the third row of the adjugate solve of ccf3d_core (same expressions as the torch
//   _effstr). Then the 3D VUMAT update (ccf3d_vumat) with de = (d11, d22, d33, d12, 0, 0) and
//   s0 = (s11, s22, 0, s12, 0, 0) (engineering shear, ccfcore order 11, 22, 33, 12, 13, 23);
//   s = (s1_11, s1_22, s1_12), dener the increment of SDV 19 (dissipated energy density),
//   de33 = d33. The transverse shear strains are zero (the section's Gts carries them).
// References:
//   composite.py, CCF3DPlaneStress.update and thickness_strain (torch reference); ccf3d.cuh.
FEX_HD inline void ccf_update(const CCF3DProps& C, const double* d, const double* so, const double* sv,
                              double dt, double lc, double* s, double* sv1, double& dener, double& de33) {
    const double q1 = 1.0 - fmin(fmax(sv[4], 0.0), 0.999999);
    const double q2 = 1.0 - fmin(fmax(sv[5], 0.0), 0.999999);
    const double q3 = 1.0 - fmin(fmax(sv[6], 0.0), 0.999999);
    const double m11 = C.m11, m22 = C.m22, m33 = C.m33;
    const double m12 = C.c12 * q2, m13 = C.c13 * q3, m21 = C.c12 * q1;
    const double m23 = C.c23 * q3, m31 = C.c13 * q1, m32 = C.c23 * q2;
    const double a11 = m22 * m33 - m23 * m32, a21 = m23 * m31 - m21 * m33, a31 = m21 * m32 - m22 * m31;
    const double a32 = m12 * m31 - m11 * m32, a33 = m11 * m22 - m12 * m21;
    const double det = m11 * a11 + m12 * a21 + m13 * a31;
    const double e1 = sv[24] + d[0], e2 = sv[25] + d[1];
    const double a0 = a31 * e1 / det + a32 * e2 / det + a33 * 0.0 / det;
    const double b = a31 * 0.0 / det + a32 * 0.0 / det + a33 * 1.0 / det;
    const double d33 = -a0 / b - sv[26];
    const double de6[6] = {d[0], d[1], d33, d[2], 0., 0.};
    const double s06[6] = {so[0], so[1], 0., so[2], 0., 0.};
    double s6[6];
    ccf3d_vumat<0>(C, de6, s06, sv1, dt, lc, s6);
    s[0] = s6[0]; s[1] = s6[1]; s[2] = s6[3];
    dener = sv1[18] - sv[18];
    de33 = d33;
}

// Failure counters of the points of one element for the deletion rule of the section
// (LayeredSection.delete_flag, TsaiWuCompSh.element_failed).
struct LayFail {
    int nwp, nf1, nf2, nf3, npf;
    double wpf;
};

// ply_fail_count: add the failure state of a point (state sv1 of the end, ply material M,
// weight w) to the counters.
// Notes:
//   nwp counts the points at the plastic work limit, nf1 and nf2 those failed in direction 1 and 2,
//   nf3 those failed in either, npf and wpf the number and the weight of the failed points.
// References:
//   composite.py, LayeredSection.delete_flag and TsaiWuCompSh.element_failed (torch reference).
FEX_HD inline void ply_fail_count(const PlyMat& M, const double* sv1, double w, LayFail& L) {
    if (M.type == 2) {   // PlyDamage.delete_flag: failed point
        if (sv1[23] > 0.5) { L.npf += 1; L.wpf += w; }
        return;
    }
    if (M.type == 3) {   // CCF3DPlaneStress.delete_flag: deletion flag (SDV 31) zero
        if (sv1[30] < 0.5) { L.npf += 1; L.wpf += w; }
        return;
    }
    if (M.type != 1) return;
    bool wp, t1, t2, d1, d2;
    tw_bits(M, sv1, wp, t1, t2, d1, d2);
    bool f1 = wp || d1 || t1, f2 = wp || d2 || t2;
    L.nwp += wp; L.nf1 += f1; L.nf2 += f2; L.nf3 += (f1 || f2);
    if (wp || f1 || f2) { L.npf += 1; L.wpf += w; }
}

// =======================================================================================
// Geometry
// =======================================================================================

// cross3: vector product c = a x b.
// Notes: c must not alias a or b.
// References: none (elementary algebra).
FEX_HD inline void cross3(const double* a, const double* b, double* c) {
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}
// norm3: Euclidean length of a vector.
// Notes: no scaling against overflow.
// References: none (elementary algebra).
FEX_HD inline double norm3(const double* a) { return sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }

// shell_geometry: element axes, local nodal coordinates, shape function derivatives at the
// centre and projected area (Shell4.local_frame + Shell4.geometry).
//
// Parameters:
//   xe     (4, 3) nodal positions
//   frame  0 'bisector', 1 'v4'
//   R      out (3, 3) rows e1, e2, n (local = R global)
//   bx, by out (4,) derivatives of the bilinear shape functions at the centre
//   xl, yl, zl  out (4,) local coordinates relative to the nodal centroid
// Returns:
//   area A = (x31 y42 - x42 y31) / 2
// Notes:
//   g1 = x2 + x3 - x1 - x4, g2 = x3 + x4 - x1 - x2, n = g1 x g2 / |g1 x g2|. 'bisector':
//   e1 || g1 + (|g1| / |g2|) g2 x n; 'v4': e1 || |g2|^2 g1 + g2 x (g1 x g2). e2 = n x e1.
//   With x_ij = x_i - x_j in element axes: bx = (-y42, y31, y42, -y31) / (2 A),
//   by = (x42, -x31, -x42, x31) / (2 A). Lengths are clamped at 1e-300.
// References:
//   shell4.py, Shell4.local_frame and Shell4.geometry (torch reference); Belytschko, Lin and Tsay
//   (1984) for the one-point operators.
FEX_HD inline double shell_geometry(const double xe[4][3], int frame, double R[3][3], double* bx,
                                    double* by, double* xl, double* yl, double* zl) {
    double g1[3], g2[3], n3[3], n[3], e1[3], e2[3], t[3];
    for (int i = 0; i < 3; i++) {
        g1[i] = xe[1][i] + xe[2][i] - xe[0][i] - xe[3][i];
        g2[i] = xe[2][i] + xe[3][i] - xe[0][i] - xe[1][i];
    }
    cross3(g1, g2, n3);
    double nn = norm3(n3);
    nn = nn < 1e-300 ? 1e-300 : nn;
    for (int i = 0; i < 3; i++) n[i] = n3[i] / nn;
    if (frame == 0) {
        double l2 = norm3(g2);
        double r = norm3(g1) / (l2 < 1e-300 ? 1e-300 : l2);
        cross3(g2, n, t);
        for (int i = 0; i < 3; i++) e1[i] = g1[i] + r * t[i];
    } else {
        double gg = g2[0] * g2[0] + g2[1] * g2[1] + g2[2] * g2[2];
        cross3(g2, n3, t);
        for (int i = 0; i < 3; i++) e1[i] = gg * g1[i] + t[i];
    }
    double ne1 = norm3(e1);
    ne1 = ne1 < 1e-300 ? 1e-300 : ne1;
    for (int i = 0; i < 3; i++) e1[i] = e1[i] / ne1;
    cross3(n, e1, e2);
    for (int i = 0; i < 3; i++) { R[0][i] = e1[i]; R[1][i] = e2[i]; R[2][i] = n[i]; }
    double xm[3];
    for (int i = 0; i < 3; i++) xm[i] = (xe[0][i] + xe[1][i] + xe[2][i] + xe[3][i]) / 4.;
    for (int a = 0; a < 4; a++) {
        double dx0 = xe[a][0] - xm[0], dx1 = xe[a][1] - xm[1], dx2 = xe[a][2] - xm[2];
        xl[a] = R[0][0] * dx0 + R[0][1] * dx1 + R[0][2] * dx2;
        yl[a] = R[1][0] * dx0 + R[1][1] * dx1 + R[1][2] * dx2;
        zl[a] = R[2][0] * dx0 + R[2][1] * dx1 + R[2][2] * dx2;
    }
    double x31 = xl[2] - xl[0], x42 = xl[3] - xl[1];
    double y31 = yl[2] - yl[0], y42 = yl[3] - yl[1];
    double A = 0.5 * (x31 * y42 - x42 * y31);
    double i2A = 0.5 / A;
    bx[0] = -y42 * i2A; bx[1] = y31 * i2A; bx[2] = y42 * i2A; bx[3] = -y31 * i2A;
    by[0] = x42 * i2A; by[1] = -x31 * i2A; by[2] = -x42 * i2A; by[3] = x31 * i2A;
    return A;
}

// load_element: nodal positions X0 + u, velocities and angular velocities of element e.
// Notes: gathered by the connectivity; global axes.
// References: none (array access).
FEX_HD inline void load_element(const ShellArrays& S, int e, double xe[4][3], double ve[4][3], double we[4][3]) {
    for (int a = 0; a < 4; a++) {
        int nd = S.conn[4 * e + a];
        for (int i = 0; i < 3; i++) {
            xe[a][i] = S.X0[3 * nd + i] + S.u[3 * nd + i];
            ve[a][i] = S.v[3 * nd + i];
            we[a][i] = S.w[3 * nd + i];
        }
    }
}

// to_local: (4, 3) global vectors to element axes, l = R g.
// Notes: the rows of R are the element axes. l must not alias g.
// References: none (elementary algebra).
FEX_HD inline void to_local(const double R[3][3], const double g[4][3], double l[4][3]) {
    for (int a = 0; a < 4; a++)
        for (int i = 0; i < 3; i++) l[a][i] = R[i][0] * g[a][0] + R[i][1] * g[a][1] + R[i][2] * g[a][2];
}

// store_forces: element forces fl and moments ml (element axes) to global axes, into fe.
// Notes: g = R^T l per node, the rows of R being the element axes; written, not added.
// References: none (elementary algebra).
FEX_HD inline void store_forces(const ShellArrays& S, int e, const double R[3][3], const double fl[4][3],
                                const double ml[4][3]) {
    double* f = S.fe + 24 * e;
    for (int a = 0; a < 4; a++)
        for (int i = 0; i < 3; i++) {
            f[6 * a + i] = R[0][i] * fl[a][0] + R[1][i] * fl[a][1] + R[2][i] * fl[a][2];
            f[6 * a + 3 + i] = R[0][i] * ml[a][0] + R[1][i] * ml[a][1] + R[2][i] * ml[a][2];
        }
}

// =======================================================================================
// Resultants (Shell4._resultants and ShellQEPH._plastic_factors)
// =======================================================================================

// Output of the plastic factors of the QEPH hourglass control: mean of E_t/E over the points, any
// point flowing in the increment, mean flow stress; H and the flow stress at the start of the
// increment (valid when has = true).
struct PlasticFactors {
    bool has, flow;
    double lm, sigy;
};

// fld_point: FailureMaterial.update with FLDFailure criteria at point k, after the update of the
// point material.
// Parameters:
//   d       (3,) strain increment 11, 22, 12
//   lcf     element length of the increment
//   sv      in/out state of the point, the part of the point material not yet written
//   fold    the point had failed before the increment
//   sn, dener  in/out its stress and dissipation; zero for a failed point, as torch
//   fwf, fcf   in/out weight and number of the points failed by each criterion
//              (FailureMaterial.element_failed)
// Notes:
//   Total strain eps += d; element length (kept from the first increment unless flccur). Each
//   criterion takes the principal strains of eps, emaj = s1 + q and emin = s1 - q, and the limit
//   em = FLC(emin), linear between the points of the curve and extrapolated with the end segments.
//   Damage emaj / em; failure for emaj >= em (Ifail_sh 3: the mid-surface point only).
// References:
//   failure.py, FailureMaterial.update and FLDFailure.evaluate (torch reference).
FEX_HD inline void fld_point(const ShellParams& P, const ShellArrays& S, int k, const double* d, double lcf,
                             double* sv, bool fold, double* sn, double& dener, double* fwf, double* fcf) {
    double* ep = sv + P.fie;
    const double eps[3] = {ep[0] + d[0], ep[1] + d[1], ep[2] + d[2]};
    for (int i = 0; i < 3; i++) ep[i] = eps[i];
    const double lc0 = sv[P.filc];
    sv[P.filc] = P.flccur ? lcf : (lc0 > 0. ? lc0 : lcf);
    const double s1 = 0.5 * (eps[0] + eps[1]), s2 = 0.5 * (eps[0] - eps[1]);
    const double h = 0.5 * eps[2];
    const double q = sqrt(s2 * s2 + h * h);
    const double emaj = s1 + q, emin = s1 - q;
    const bool mid = (P.N % 2 == 1) && k == P.N / 2;
    bool any = false;
    for (int c = 0; c < P.nfc; c++) {
        const int i = P.fci[c], m = P.fnp[c];
        const double* xs = S.fld + P.foff[c];
        const double* ys = xs + m;
        // segment: searchsorted(xs, emin, right=True) - 1 clamped to [0, m - 2] (NaN: the last)
        int j = 0;
        if (emin != emin) j = m;
        else while (j < m && xs[j] <= emin) j++;
        j = j - 1;
        j = j < 0 ? 0 : (j > m - 2 ? m - 2 : j);
        const double sl = (ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j]);
        const double em = ys[j] + sl * (emin - xs[j]);
        const bool live = sv[i] < 0.5 && !fold;
        const double dam = live ? emaj / em : sv[i + 1];
        const bool chk = live && (P.fish[c] < 3 || mid);
        sv[i + 1] = dam;
        if (chk && emaj >= em) sv[i] = 1.;
        if (sv[i] > 0.5) {
            any = true;
            fwf[c] += P.fw[k];
            fcf[c] += 1.;
        }
    }
    if (any) { sn[0] = 0.; sn[1] = 0.; sn[2] = 0.; }
    if (fold) dener = 0.;
}

// off_start: factor of the stresses of element e in this increment, from that of the last one (erosion, see resultants).
// Notes: 1, or 0.8 of the last value, 0 below 0.1.
// References: shell4.py, Shell4._resultants (torch reference).
FEX_HD inline double off_start(const ShellArrays& S, int e) {
    const double o = S.off[e];
    return o < 0.1 ? 0. : (o < 1. ? 0.8 * o : o);
}
// strain_rate: element strain rate of the increments de, dk for the thickness t (formula at resultants).
// References: shell4.py, Shell4._resultants (torch reference).
FEX_HD inline double strain_rate(const double* de, const double* dk, double t, double dt) {
    const double em = (4. / 3.) * (de[0] * de[0] + de[1] * de[1] + de[0] * de[1] + 0.25 * (de[2] * de[2]));
    const double ek = (dk[0] * dk[0] + dk[1] * dk[1] + dk[0] * dk[1] + 0.25 * (dk[2] * dk[2])) * (t * t) / 9.;
    return sqrt(em + ek) / dt;
}
// pts_vector: whether the points of a block of LAY 0 go through the vector loop S.pts (CPU).
// References: none (elementary algorithm).
FEX_HD inline bool pts_vector(const ShellParams& P, const ShellArrays& S) { return S.pts && P.m.type == 1 && P.nsv == 3; }

// resultants: erosion factor, material update at the N points, thickness, dissipated energy,
// transverse shear, resultants (scaled by the erosion factor) and their internal energy.
//
// Parameters:
//   de, dk, dg  in/out (3), (3), (2) increments of the membrane strains, curvatures and
//               transverse shear; zeroed for deleted elements
//   A           area; dt increment; alpha strain-rate filter coefficient
//   Nn, Mn, Qn  out resultants at the end of the increment
//   pf          out plastic factors (computed when qeph and the material is J2)
//   qeph        1: add the QEPH membrane damping and compute pf
//   lcf         element length of the failure criteria (LAY 3 to 5)
//   LAY         0 point material; 1 layered section (P.m.type 2): LayeredSection.update at the
//               points, the transverse shear stiffness Gts and the deletion rule of the section;
//               2 the same with CCF3DPlaneStress plies (a separate instance, so the ccf3d code
//               does not enter the kernels of the other sections); 3 FailureMaterial with FLD
//               criteria around the Johnson-Cook material; 4 tabulated or heated J2 material
//               and FailureMaterial with any criteria (P.sm, fm_point); 5 as 4 with an
//               AnisotropicPlaneStress (fex_shell_an.h; S.lc, S.ls its angles)
// Returns:
//   the element activity after the erosion update
// Notes:
//   Strain increment of point k at z = zeta_k t: d = de + z dk. With the weights wN, wM of the rule
//   and the thickness t of the start: N = t sum wN s, M = t^2 sum wM s, Q = t tau,
//   tau += k_s G dg. Thickness: t (1 + sum wN de33).
//   Element strain rate: sqrt(4/3 (exx^2 + eyy^2 + exx eyy + exy^2 / 4) + t^2/9 (the same form of
//   the curvatures)) / dt.
//   Erosion: the factor of a failed element falls to 0.8 (0 at once for 'immediate'), is
//   multiplied by 0.8 in each later increment and becomes 0 below 0.1.
//   Membrane damping: N += t eta (dexx + deyy / 2, deyy + dexx / 2, dexy / 3),
//   eta = sqrt(2) dm rho c sqrt(A) / dt.
//   Internal energy: trapezoidal rule, eint += A/2 (N_old + N) . de, and the same for M and Q.
//   Plastic factors: E_t / E = H / (H + E) at a point that yields in the increment, 1 at the others,
//   H and the flow stress at the end of the increment; mean and minimum of E_t / E, mean flow stress.
// References:
//   shell4.py, Shell4._resultants, ShellQEPH._membrane_damping and _plastic_factors (torch
//   reference).
//   Rg: the sums over the points when they have been updated before (bt_group), else null.
template <int LAY>
FEX_HD inline bool resultants(const ShellParams& P, const ShellArrays& S, int e, double* de, double* dk,
                              double* dg, double A, double dt, double alpha, double* Nn, double* Mn,
                              double* Qn, PlasticFactors& pf, int qeph, double lcf, const PointSums* Rg = nullptr) {
    constexpr bool LY = LAY == 1 || LAY == 2;   // layered section
    constexpr bool FM = LAY == 3;               // point material with FLD criteria
    const PSMat& M = P.m;
    const int N = P.N, nsv = P.nsv;
    const int64_t pe = (int64_t)N * e;   // first point of the element: 3 pe and nsv pe can exceed 32 bits
    double off = off_start(S, e);
    bool act = S.active[e] && (off > 0.);
    S.active[e] = act;
    double fa = act ? 1. : 0.;
    for (int i = 0; i < 3; i++) { de[i] *= fa; dk[i] *= fa; }
    dg[0] *= fa; dg[1] *= fa;
    double t = S.thk[e];
    double epsd = 0.;
    if (!Rg && ((M.type == 1 && M.vp == 2) || (LY && P.lay_epsd))) epsd = strain_rate(de, dk, t, dt);
    double sN[3] = {0., 0., 0.}, sM[3] = {0., 0., 0.};
    double s33 = 0., sden = 0.;
    bool failed = false;
    // plastic factors: sums over the points (ShellQEPH._plastic_factors)
    const bool dopf = qeph && !LY && (M.type == 1 || LAY == 4 || LAY == 5);
    double lsum = 0., ysum = 0.;
    bool flowing = false;
    auto tangent = [&](bool y, double sy, double H) {
        const double Hp = H > 0. ? H : 0.;
        lsum += y ? Hp / (Hp + M.E) : 1.; ysum += sy;
        flowing = flowing || y;
    };
    if constexpr (LY) {
        // LayeredSection.update: strain increment and stress rotated into the ply axes, the
        // ply material, the stress rotated back; the deletion rule of the section
        LayFail L = {0, 0, 0, 0, 0, 0.};
        const double lcA = sqrt(fabs(A));   // characteristic length of PlyDamage (sqrt(A))
        for (int k = 0; k < N; k++) {
#ifndef __CUDA_ARCH__
            if (S.plies && P.ply[P.grp[k]].type == 2) {
                int n = 1;
                while (k + n < N && P.grp[k + n] == P.grp[k]) n++;
                PlySums R = {{sN[0], sN[1], sN[2]}, {sM[0], sM[1], sM[2]}, s33, sden, L.wpf, L.npf};
                const int64_t q = pe + k;
                S.plies(P.ply[P.grp[k]], n, nsv, P.zeta + k, P.wN + k, P.wM + k, t, de, dk, S.lc + q, S.ls + q, S.sig + 3 * q, S.sv + nsv * q, dt, lcA, R);
                for (int i = 0; i < 3; i++) { sN[i] = R.sN[i]; sM[i] = R.sM[i]; }
                s33 = R.s33; sden = R.sden; L.wpf = R.wpf; L.npf = R.npf;
                k += n - 1;
                continue;
            }
#endif
            double zt = P.zeta[k] * t;
            double d[3] = {de[0] + zt * dk[0], de[1] + zt * dk[1], de[2] + zt * dk[2]};
            double* sg = S.sig + 3 * (pe + k);
            double* sv = S.sv + nsv * (pe + k);
            const double c = S.lc[pe + k], sn_ = S.ls[pe + k];
            const PlyMat& Mp = P.ply[P.grp[k]];
            double dl[3], sl[3], sp[3], sn[3], svo[MAXSVL], sv1[MAXSVL];
            rot_strain(d, c, sn_, dl);
            rot_stress(sg, c, sn_, false, sl);
            for (int j = 0; j < Mp.nsv; j++) { svo[j] = sv[j]; sv1[j] = sv[j]; }
            double dener, de33;
            if constexpr (LAY == 2) {   // section with CCF3DPlaneStress plies
                if (Mp.type == 3) ccf_update(P.ccf[P.grp[k]], dl, sl, svo, dt, lcA, sp, sv1, dener, de33);
                else ply_update(Mp, dl, sl, svo, dt, epsd, lcA, sp, sv1, dener, de33);
            } else {
                ply_update(Mp, dl, sl, svo, dt, epsd, lcA, sp, sv1, dener, de33);
            }
            rot_stress(sp, c, sn_, true, sn);
            for (int i = 0; i < 3; i++) sg[i] = sn[i];
            for (int j = 0; j < Mp.nsv; j++) sv[j] = sv1[j];
            s33 += P.wN[k] * de33;
            sden += P.wN[k] * dener;
            for (int i = 0; i < 3; i++) { sN[i] += P.wN[k] * sn[i]; sM[i] += P.wM[k] * sn[i]; }
            ply_fail_count(Mp, sv1, P.wN[k], L);
        }
        if (P.lay_rule == 0) {
            failed = L.wpf >= P.lay_thr;
        } else if (P.lay_rule == 1) {
            failed = L.npf >= P.lay_nfc;
        } else {
            const int nf = P.lay_nf;
            switch (P.lay_io) {
                case 0: failed = L.nwp >= 1; break;
                case 1: failed = L.nwp >= nf; break;
                case 2: failed = L.nf1 >= nf; break;
                case 3: failed = L.nf2 >= nf; break;
                case 4: failed = (L.nf1 >= nf) && (L.nf2 == nf); break;
                case 5: failed = (L.nf1 >= nf) || (L.nf2 >= nf); break;
                default: failed = L.nf3 >= nf;
            }
        }
    } else if constexpr (LAY == 4 || LAY == 5) {
        constexpr bool AN = LAY == 5;   // AnisotropicPlaneStress
        const ShellMat& F = *P.sm;
        const fexv::MatExt& X = F.h.x;
        const double lc = F.area ? sqrt(fabs(A)) : lcf;
        double fwf[fexv::MAXCRIT], fcf[fexv::MAXCRIT], sdmd = 0.;
        for (int c = 0; c < fexv::MAXCRIT; c++) { fwf[c] = 0.; fcf[c] = 0.; }
        for (int k = 0; k < N; k++) {
            const double zt = P.zeta[k] * t;
            const double d[3] = {de[0] + zt * dk[0], de[1] + zt * dk[1], de[2] + zt * dk[2]};
            double* sg = S.sig + 3 * (pe + k);
            double* sv = S.sv + nsv * (pe + k);
            const double so[3] = {sg[0], sg[1], sg[2]};
            const double sv0[4] = {sv[0], sv[1], 0., X.therm ? sv[3] : 0.};   // start, for fm_flow
            double sn[3], dener, dmd, de33;
            bool yld;
            const double ca = AN ? S.lc[pe + k] : 1., sa = AN ? S.ls[pe + k] : 0.;
            fm_point<AN>(M, F, S.fld, d, so, ca, sa, sv, dt, epsd, alpha, lc, N % 2 == 1 && k == N / 2, F.fw[k], sn, dener, dmd,
                     de33, yld, fwf, fcf);
            for (int i = 0; i < 3; i++) sg[i] = sn[i];
            s33 += P.wN[k] * de33;
            sden += P.wN[k] * dener;
            sdmd += P.wN[k] * dmd;
            for (int i = 0; i < 3; i++) { sN[i] += P.wN[k] * sn[i]; sM[i] += P.wM[k] * sn[i]; }
            if (pt_delete<AN>(M, F, sv)) failed = true;
            if (dopf) {
                double sy, H;
                fm_flow<AN>(F, S.fld, sv0, yld, sy, H);
                tangent(yld, sy, H);
            }
        }
        for (int c = 0; X.fm && c < X.ncrit; c++)   // FailureMaterial.element_failed
            failed = failed || (F.fp[c] > 0. ? fwf[c] >= F.fp[c] : fcf[c] / N >= -F.fp[c]);
        if (X.nmech > 0) S.edmd[e] = S.edmd[e] + t * A * sdmd * fa;
    } else {
    double fwf[FM ? MAXFLD : 1], fcf[FM ? MAXFLD : 1];   // weight and number of the points failed by each criterion
    if constexpr (FM) for (int c = 0; c < P.nfc; c++) { fwf[c] = 0.; fcf[c] = 0.; }
    const int nm = FM ? P.fk0 : nsv;                   // state variables of the point material
    int k0 = 0;
#ifndef __CUDA_ARCH__
    if (!FM && pts_vector(P, S)) {
        PointSums R;
        if (Rg) {
            R = *Rg;
        } else {
            const PointsIn I = {t, {de[0], de[1], de[2]}, {dk[0], dk[1], dk[2]}, dt, epsd, alpha};
            S.pts(M, 1, N, nsv, P.zeta, P.wN, P.wM, &I, S.sig + 3L * N * e, S.sv + (long)nsv * N * e, dopf, &R);
        }
        for (int i = 0; i < 3; i++) { sN[i] = R.sN[i]; sM[i] = R.sM[i]; }
        s33 = R.s33; sden = R.sden; failed = R.failed; lsum = R.lsum; ysum = R.ysum; flowing = R.flowing;
        k0 = N;
    }
#endif
    for (int k = k0; k < N; k++) {
        double zt = P.zeta[k] * t;
        double d[3] = {de[0] + zt * dk[0], de[1] + zt * dk[1], de[2] + zt * dk[2]};
        double* sg = S.sig + 3 * (pe + k);
        double* sv = S.sv + nsv * (pe + k);
        double so[3] = {sg[0], sg[1], sg[2]}, svo[MAXSV], sv1[MAXSV];
        for (int j = 0; j < nm; j++) { svo[j] = sv[j]; sv1[j] = sv[j]; }
        bool fold = false;
        if constexpr (FM) {   // FailureMaterial.update: a failed point is updated from zero stress
            for (int c = 0; c < P.nfc; c++) fold = fold || sv[P.fci[c]] > 0.5;
            if (fold) { so[0] = 0.; so[1] = 0.; so[2] = 0.; }
        }
        double sn[3], dener, de33, qp, sy0p, pw1;
        bool yld;
        ps_update(M, d, so, svo, dt, epsd, alpha, sn, sv1, dener, de33, yld, qp, sy0p, pw1);
        if constexpr (FM) fld_point(P, S, k, d, lcf, sv, fold, sn, dener, fwf, fcf);
        for (int i = 0; i < 3; i++) sg[i] = sn[i];
        for (int j = 0; j < nm; j++) sv[j] = sv1[j];
        s33 += P.wN[k] * de33;
        sden += P.wN[k] * dener;
        for (int i = 0; i < 3; i++) { sN[i] += P.wN[k] * sn[i]; sM[i] += P.wM[k] * sn[i]; }
        if (M.type == 1) {
            if (sv1[0] >= M.eps_max) failed = true;
            if (dopf) {
                double sy, H;
                const double q = jc_rate_factor(M, svo[1]);
                jc_flow(M, svo[0], q, sy, H);
                if (yld && svo[0] < EP_SLOPE) { double s; jc_flow(M, EP_SLOPE, q, s, H); }
                tangent(yld, sy, H);
            }
        }
    }
    if constexpr (FM) {   // FailureMaterial.element_failed: per criterion, by weight (p > 0) or count
        for (int c = 0; c < P.nfc; c++)
            failed = failed || (P.fp[c] > 0. ? fwf[c] >= P.fp[c] : fcf[c] / N >= -P.fp[c]);
    }
    }
    if (P.ithick) S.thk[e] = t + t * s33 * fa;
    S.edis[e] = S.edis[e] + t * A * sden * fa;
    // progressive removal (0.8), or immediate (erosion = 'immediate': layered section, ductile_material)
    bool imm = LY && P.lay_imm;
    if constexpr (LAY == 4 || LAY == 5) imm = P.sm->imm;
    if (failed && off == 1. && act) off = imm ? 0. : 0.8;
    off = off * fa;
    S.off[e] = off;
    double* tau = S.tau + 2 * e;
    if constexpr (LY) {
        const double* Gt = S.Gts + 4 * e;
        tau[0] = tau[0] + P.kshear * (Gt[0] * dg[0] + Gt[1] * dg[1]);
        tau[1] = tau[1] + P.kshear * (Gt[2] * dg[0] + Gt[3] * dg[1]);
    } else {
        tau[0] = tau[0] + P.kshear * M.G * dg[0];
        tau[1] = tau[1] + P.kshear * M.G * dg[1];
    }
    for (int i = 0; i < 3; i++) { Nn[i] = t * sN[i]; Mn[i] = (t * t) * sM[i]; }
    Qn[0] = t * tau[0]; Qn[1] = t * tau[1];
    if (qeph && P.dm != 0.) {
        double eta = sqrt(2.) * P.dm * M.rho * P.wave * sqrt(fabs(A)) / dt;
        double te = t * eta;
        Nn[0] = Nn[0] + te * (de[0] + 0.5 * de[1]);
        Nn[1] = Nn[1] + te * (de[1] + 0.5 * de[0]);
        Nn[2] = Nn[2] + te * (de[2] / 3.);
    }
    for (int i = 0; i < 3; i++) { Nn[i] *= off; Mn[i] *= off; }
    Qn[0] *= off; Qn[1] *= off;
    double* Nr = S.Nres + 3 * e; double* Mr = S.Mres + 3 * e; double* Qr = S.Qres + 2 * e;
    double eN = 0.5 * (Nr[0] + Nn[0]) * de[0] + 0.5 * (Nr[1] + Nn[1]) * de[1] + 0.5 * (Nr[2] + Nn[2]) * de[2];
    double eM = 0.5 * (Mr[0] + Mn[0]) * dk[0] + 0.5 * (Mr[1] + Mn[1]) * dk[1] + 0.5 * (Mr[2] + Mn[2]) * dk[2];
    double eQ = 0.5 * (Qr[0] + Qn[0]) * dg[0] + 0.5 * (Qr[1] + Qn[1]) * dg[1];
    S.eint[e] = S.eint[e] + A * eN + A * eM + A * eQ;
    for (int i = 0; i < 3; i++) { Nr[i] = Nn[i]; Mr[i] = Mn[i]; }
    Qr[0] = Qn[0]; Qr[1] = Qn[1];
    pf.has = dopf;
    if (dopf) { pf.lm = lsum / N; pf.flow = flowing; pf.sigy = ysum / N; }
    return act;
}

// =======================================================================================
// QEPH (ShellQEPH, OpenRadioss Ishell 24)
// =======================================================================================

#include "fex_shell_bv.h"   // bulk_viscosity, for the three elements
#include "fex_shell_hg.h"   // s4r_hourglass, for bt_element

// Local geometry of the QEPH element (ShellQEPH._geom).
struct QGeom {
    double R[3][3], bx[4], by[4], xl[4], yl[4], A;
    double X13, X24, Y13, Y24, MX13, MY13, MX23, MY23, MX34, MY34, L13, L24, Z1;
    bool flat;
};

// qeph_geom: local geometry of the QEPH element from the nodal positions xe, N the points through
// the thickness.
// Notes:
//   X13 = (x1 - x3) / 2, X24 = (x2 - x4) / 2 and the same for y; MXij, MYij midpoints of the nodes
//   i, j; L13, L24 squared half diagonals. In these axes the nodes are at z = +Z1, -Z1, +Z1, -Z1.
//   The element is taken as flat (Z1 = 0) for Z1^2 < 1e-8 (L13 + L24) / 2 or with one point.
// References:
//   shell4.py, ShellQEPH._geom (torch reference).
FEX_HD inline void qeph_geom(const double xe[4][3], int N, QGeom& g) {
    double zl[4];
    g.A = shell_geometry(xe, 0, g.R, g.bx, g.by, g.xl, g.yl, zl);
    const double* xl = g.xl; const double* yl = g.yl;
    g.X13 = 0.5 * (xl[0] - xl[2]); g.X24 = 0.5 * (xl[1] - xl[3]);
    g.Y13 = 0.5 * (yl[0] - yl[2]); g.Y24 = 0.5 * (yl[1] - yl[3]);
    g.MX13 = 0.5 * (xl[0] + xl[2]); g.MY13 = 0.5 * (yl[0] + yl[2]);
    g.MX23 = 0.5 * (xl[1] + xl[2]); g.MY23 = 0.5 * (yl[1] + yl[2]);
    g.MX34 = 0.5 * (xl[2] + xl[3]); g.MY34 = 0.5 * (yl[2] + yl[3]);
    double Z1 = zl[0];
    g.L13 = g.X13 * g.X13 + g.Y13 * g.Y13;
    g.L24 = g.X24 * g.X24 + g.Y24 * g.Y24;
    g.flat = (Z1 * Z1 < 0.5 * (g.L13 + g.L24) * 1e-8) || N == 1;
    g.Z1 = g.flat ? 0. : Z1;
}

// qeph_charlen: characteristic length of the QEPH time step (ShellQEPH.char_length).
// Notes:
//   Lc = A / sqrt(2 f1 f2 (5/4 + h) max(L13, L24)). c1, c2 are twice the lengths of the lines
//   through the midpoints of opposite sides; f1 = 1 + min((cmax / cmin - 1) / 4, 1/2) for the
//   aspect ratio; f2 = 0.78 + 0.22 (3.413 max(4 A / (c1 c2) - 0.7071, 0))^3 for the skewness;
//   h = max(|x2 y4 - y2 x4|, |x1 y3 - y1 x3|) / A.
// References:
//   shell4.py, ShellQEPH.char_length (torch reference).
FEX_HD inline double qeph_charlen(const QGeom& g) {
    const double* xl = g.xl; const double* yl = g.yl;
    double rx = (xl[1] + xl[2]) - (xl[0] + xl[3]);
    double ry = (yl[1] + yl[2]) - (yl[0] + yl[3]);
    double sx = (xl[2] + xl[3]) - (xl[0] + xl[1]);
    double sy = (yl[2] + yl[3]) - (yl[0] + yl[1]);
    double c1 = sqrt(rx * rx + ry * ry), c2 = sqrt(sx * sx + sy * sy);
    double f1 = 0.25 * (dmax(c1, c2) / dmin(c1, c2) - 1.);
    f1 = 1. + (f1 > 0.5 ? 0.5 : f1);
    double f2 = 4. * g.A / (c1 * c2) - 0.7071;
    f2 = 3.413 * (f2 < 0. ? 0. : f2);
    f2 = 0.78 + 0.22 * (f2 * f2 * f2);
    double cr1 = xl[1] * yl[3] - yl[1] * xl[3];
    double cr2 = xl[0] * yl[2] - yl[0] * xl[2];
    double hs = dmax(fabs(cr1), fabs(cr2)) / g.A;
    double ll = dmax(g.L13, g.L24);
    double s = sqrt(2. * f1 * f2 * (1.25 + hs) * ll);
    s = s < 1e-10 ? 1e-10 : s;
    return g.A / s;
}

// del_small_dt: time-step deletion at the end of the forces (Shell4._delete_small_dt): a live
// element whose time step dte on the geometry of the increment is below the threshold thr
// (P.dtdel, or the per-element threshold of dt_options) is deleted (off 0, inactive) and no
// longer limits the time step.
// Notes: dte is INFINITY for a deleted element, so the minimum over the block ignores it.
// References:
//   shell4.py, Shell4._delete_small_dt (torch reference); Radioss Reference Guide, /DT/SHELL/DEL.
FEX_HD inline void del_small_dt(const ShellArrays& S, int e, bool act, double thr, double& dte) {
    if (act && dte < thr) {
        S.off[e] = 0.;
        S.active[e] = false;
        dte = INFINITY;
    }
}

// ---------------------------------------------------------------------------------------
// Time step on the damaged moduli (Shell4._dmg_factor, set_dt_damaged); layered sections with
// PlyDamage (type 2) or elastic orthotropic (type 0) plies only.
// ply_qd: in-plane stiffness Q11, Q12, Q22, Q66 of a point in the ply axes with the damage and
// the signs of its state sv (PlyDamage.stress), q, and undamaged, q0 (type 0: Q in both).
// Notes:
//   With D = 1 - (1 - df)(1 - dm) nu12 nu21: Q11 = (1 - df) E1 / D, Q22 = (1 - dm) E2 / D,
//   Q12 = (1 - df)(1 - dm) nu21 E1 / D, Q66 = (1 - ds) G12.
// References:
//   shell4.py, _ply_q (torch reference); ply_damage.py, PlyDamage.stress.
FEX_HD inline void ply_qd(const PlyMat& M, const double* sv, double* q, double* q0) {
    if (M.type == 2) {
        bool t1, t2;
        double se[3], df, dm, ds;
        pd_signs(M, sv + 20, sv + 16, t1, t2, se);
        pd_select(M, sv + 16, t1, t2, df, dm, ds);
        double D = 1. - (1. - df) * (1. - dm) * M.nu12 * M.nu21;
        q[0] = (1. - df) * M.E1 / D;
        q[1] = (1. - df) * (1. - dm) * M.nu21 * M.E1 / D;
        q[2] = (1. - dm) * M.E2 / D;
        q[3] = (1. - ds) * M.G12;
        double D0 = 1. - M.nu12 * M.nu21;
        q0[0] = M.E1 / D0;
        q0[1] = M.nu21 * M.E1 / D0;
        q0[2] = M.E2 / D0;
        q0[3] = M.G12;
    } else {
        q[0] = q0[0] = M.Q00; q[1] = q0[1] = M.Q01; q[2] = q0[2] = M.Q11; q[3] = q0[3] = M.Q22;
    }
}

// rot_add_q: C += w T^T Q T, T the strain rotation of rot_strain (ply angle cos c, sin s), Q of
// ply_qd; C the symmetric section stiffness in the element axes (11 12 13 22 23 33).
// Notes: sum over the points with w = wN gives the mean membrane stiffness of the section.
// References:
//   shell4.py, _section_stiffness (torch reference); Jones (1999), chapter 2.
FEX_HD inline void rot_add_q(const double* q, double c, double s, double w, double* C) {
    const double cc = c * c, ss = s * s, cs = c * s;
    const double T[3][3] = {{cc, ss, cs}, {ss, cc, -cs}, {-2. * cs, 2. * cs, cc - ss}};
    const double Q[3][3] = {{q[0], q[1], 0.}, {q[1], q[2], 0.}, {0., 0., q[3]}};
    double QT[3][3];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) QT[i][j] = Q[i][0] * T[0][j] + Q[i][1] * T[1][j] + Q[i][2] * T[2][j];
    const int I[6] = {0, 0, 0, 1, 1, 2}, J[6] = {0, 1, 2, 1, 2, 2};
    for (int k = 0; k < 6; k++)
        C[k] += w * (T[0][I[k]] * QT[0][J[k]] + T[1][I[k]] * QT[1][J[k]] + T[2][I[k]] * QT[2][J[k]]);
}

// cubic_max: largest root of l^3 - I1 l^2 + I2 l - I3 (three real roots), trigonometric form.
// Notes:
//   l = a + y with a = I1 / 3 gives y^3 + p y + q = 0, p = I2 - I1^2 / 3, q = -2 a^3 + a I2 - I3.
//   For p < 0: y = m cos(acos(3 q / (p m)) / 3), m = 2 sqrt(-p / 3), the argument of acos clamped
//   to [-1, 1]. For p >= 0 (equal roots up to round-off): y = cbrt(-q).
// References:
//   shell4.py, _cubic_max (torch reference).
FEX_HD inline double cubic_max(double I1, double I2, double I3) {
    double a = I1 / 3.;
    double p = I2 - I1 * a;
    double q = -2. * a * a * a + a * I2 - I3;
    if (!(p < 0.)) return a + cbrt(-q);
    double m = 2. * sqrt(-p / 3.);
    double x = 3. * q / (p * m);
    x = x > 1. ? 1. : (x < -1. ? -1. : x);
    return a + m * cos(acos(x) / 3.);
}

// lam_gc: largest eigenvalue of G C, G = [[gxx, 0, gxy], [0, gyy, gxy], [gxy, gxy, gxx + gyy]]
// (B B^T of the centre strain operator), C (6) symmetric.
// Notes: from the three invariants of the product G C and cubic_max.
// References:
//   shell4.py, _lam_gc (torch reference).
FEX_HD inline double lam_gc(double gxx, double gyy, double gxy, const double* C) {
    const double G[3][3] = {{gxx, 0., gxy}, {0., gyy, gxy}, {gxy, gxy, gxx + gyy}};
    const double Cm[3][3] = {{C[0], C[1], C[2]}, {C[1], C[3], C[4]}, {C[2], C[4], C[5]}};
    double P[3][3];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) P[i][j] = G[i][0] * Cm[0][j] + G[i][1] * Cm[1][j] + G[i][2] * Cm[2][j];
    double I1 = P[0][0] + P[1][1] + P[2][2];
    double I2 = (P[0][0] * P[1][1] - P[0][1] * P[1][0]) + (P[0][0] * P[2][2] - P[0][2] * P[2][0])
                + (P[1][1] * P[2][2] - P[1][2] * P[2][1]);
    double I3 = P[0][0] * (P[1][1] * P[2][2] - P[1][2] * P[2][1]) - P[0][1] * (P[1][0] * P[2][2] - P[1][2] * P[2][0])
                + P[0][2] * (P[1][0] * P[2][1] - P[1][1] * P[2][0]);
    return cubic_max(I1, I2, I3);
}

// scaled_gyration2: rotary inertia of a node over its mass in S4R of Abaqus/Explicit, A / 12 + R t^2 / 12.
// Notes: x0 initial positions, A initial area; R = (16 + (3/4 L^2 / t^2)^4)^(1/4), L = 2 |x,xi x x,eta| / max(|x,xi|, |x,eta|) at the centre.
// References: shell4.py, scaled_gyration2 (torch reference).
FEX_HD inline double scaled_gyration2(const double x0[4][3], double A, double t) {
    double a[3], b[3];
    for (int i = 0; i < 3; i++) {
        a[i] = 0.25 * (x0[1][i] + x0[2][i] - x0[0][i] - x0[3][i]);
        b[i] = 0.25 * (x0[2][i] + x0[3][i] - x0[0][i] - x0[1][i]);
    }
    const double c0 = a[1] * b[2] - a[2] * b[1], c1 = a[2] * b[0] - a[0] * b[2], c2 = a[0] * b[1] - a[1] * b[0];
    const double L2 = 4. * (c0 * c0 + c1 * c1 + c2 * c2) / dmax(a[0] * a[0] + a[1] * a[1] + a[2] * a[2], b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
    return A / 12. + t * t / 12. * sqrt(sqrt(16. + sq(sq(0.75 * L2 / (t * t)))));
}

// dmg_dt_factor: factor 1 / sqrt(r) of the element time step on the damaged moduli
// (Shell4._dmg_factor): r the ratio of the largest membrane eigenvalue of the element (centre
// derivatives bx, by of the current geometry) with the damaged and the undamaged section
// stiffness, bounded below by the undamaged transverse shear (initial area A0, current
// thickness) and by P.dtfloor, at most 1.
// Notes:
//   gxx = sum bx^2, gyy = sum by^2, gxy = sum bx by, divided by s = gxx + gyy. The membrane
//   eigenvalue is lam_gc(g, C), C = sum wN T^T Q T. Shear bound:
//   k_s G_max (g_max + 1 / (4 s (A0 / 9 + t^2 / 12))) / lambda_0, G_max and g_max the largest
//   eigenvalues of Gts and of the 2 x 2 matrix g. The factor is 1 when s or lambda_0 is not
//   positive.
// References:
//   shell4.py, dmg_dt_factor and Shell4._dmg_factor (torch reference).
FEX_HD inline double dmg_dt_factor(const ShellParams& P, const ShellArrays& S, int e, const double* bx,
                                   const double* by, double A0, const double x0[4][3]) {
    double gxx = 0., gyy = 0., gxy = 0.;
    for (int a = 0; a < 4; a++) {
        gxx += bx[a] * bx[a];
        gyy += by[a] * by[a];
        gxy += bx[a] * by[a];
    }
    double s = gxx + gyy;
    if (!(s > 0. && s < INFINITY)) return 1.;
    gxx /= s; gyy /= s; gxy /= s;
    double C[6] = {0., 0., 0., 0., 0., 0.}, C0[6] = {0., 0., 0., 0., 0., 0.};
    const int N = P.N, nsv = P.nsv;
    const int64_t pe = (int64_t)N * e;
    for (int k = 0; k < N; k++) {
        double q[4], q0[4];
        ply_qd(P.ply[P.grp[k]], S.sv + nsv * (pe + k), q, q0);
        const double c = S.lc[pe + k], sn = S.ls[pe + k];
        rot_add_q(q, c, sn, P.wN[k], C);
        rot_add_q(q0, c, sn, P.wN[k], C0);
    }
    double l0 = lam_gc(gxx, gyy, gxy, C0);
    if (!(l0 > 0.)) return 1.;
    double r = lam_gc(gxx, gyy, gxy, C) / l0;
    const double* Gt = S.Gts + 4 * e;
    double h = 0.5 * (Gt[0] - Gt[3]);
    double gts = 0.5 * (Gt[0] + Gt[3]) + sqrt(h * h + Gt[1] * Gt[1]);
    double hg = 0.5 * (gxx - gyy);
    double g2 = 0.5 * (gxx + gyy) + sqrt(hg * hg + gxy * gxy);
    double t = S.thk[e];
    double gyr = A0 / 9. + t * t / 12.;
    if (P.kind == 0 && P.dn > 0.) gyr = scaled_gyration2(x0, A0, t);
    double rts = P.kshear * gts * (g2 + 1. / (4. * s * gyr)) / l0;
    if (!(r >= rts)) r = rts;
    if (!(r >= P.dtfloor)) r = P.dtfloor;
    if (!(r <= 1.)) r = 1.;
    return 1. / sqrt(r);
}

// qeph_dt_of: time step of a QEPH element of geometry g.
// Notes: dt = Lc (sqrt(1 + mu^2) - mu) / c, mu = max(dn, dm) the damping ratio, c the wave speed.
// References:
//   shell4.py, ShellQEPH.stable_dt_of (torch reference).
FEX_HD inline double qeph_dt_of(const ShellParams& P, const QGeom& g) {
    double mu = P.dtdamp;
    return qeph_charlen(g) * (sqrt(1. + mu * mu) - mu) / P.wave;
}

// bt_charlen is defined with Shell4 below
FEX_HD inline double bt_charlen(const ShellParams& P, const double* xl, const double* yl, double A);

// dt_options: the options of the element time step dte (current geometry, live element e;
// centre derivatives bx, by): with P.dtdam the factor of the damaged moduli (dmg_dt_factor);
// returns the threshold of the time-step deletion, P.dtdel or, with the per-element ratio
// P.dtrel, max(P.dtdel, P.dtrel dte0) with dte0 the time step of the element on X0.
// (LAY false: blocks without a layered section, no damaged moduli.)
// Notes:
//   dte is multiplied by the factor of dmg_dt_factor (at least 1). dte0 is evaluated here from X0
//   at each call, not stored.
// References:
//   shell4.py, Shell4._dt_threshold and Shell4._dmg_factor (torch reference).
template <int LAY>
FEX_HD inline double dt_options(const ShellParams& P, const ShellArrays& S, int e, const double* bx,
                                const double* by, double& dte) {
    if (!(P.dtdam || P.dtrel > 0.)) return P.dtdel;
    double x0[4][3];
    for (int a = 0; a < 4; a++) {
        int nd = S.conn[4 * e + a];
        for (int i = 0; i < 3; i++) x0[a][i] = S.X0[3 * nd + i];
    }
    double A0, dte0;
    if (P.kind == 1) {
        QGeom g0;
        qeph_geom(x0, P.N, g0);
        A0 = g0.A;
        dte0 = qeph_dt_of(P, g0);
    } else {
        double R[3][3], b0x[4], b0y[4], xl[4], yl[4], zl[4];
        A0 = shell_geometry(x0, P.frame, R, b0x, b0y, xl, yl, zl);
        dte0 = bt_charlen(P, xl, yl, A0) / P.wave;
    }
    if (S.dtf) dte0 = dte0 * S.dtf[e];
    if ((LAY == 1 || LAY == 2) && P.dtdam) dte = dte * dmg_dt_factor(P, S, e, bx, by, A0, x0);
    return P.dtrel > 0. ? dmax(P.dtdel, P.dtrel * dte0) : P.dtdel;
}

// Coefficients of the operator B (ShellQEPH._bmatrix) at the four nodes: the 14 rates are
// r = B x with x (4, 6) the local nodal velocities and angular velocities; nonzero entries
//   r0: bx.vx   r1: by.vy   r2: by.vx + bx.vy
//   r3: bx.wy + cwx.vx      r4: -by.wx + cwy.vy        r5: by.wy - bx.wx + cwx.vy + cwy.vx
//   r6: bx.vz + c64.wy + c63.wx     r7: by.vz + c73.wx + c74.wy
//   r8: gam.vx + zbx.vz     r9: gam.vy + zby.vz        r10: gam.wy     r11: -gam.wx
//   r12: g4.vz + c123.wx + c124.wy  r13: g4.vz + c133.wx + c134.wy
struct QB {
    double bx[4], by[4], cwx[4], cwy[4], c63[4], c64[4], c73[4], c74[4], gam[4], zbx[4], zby[4],
        g4[4], c123[4], c124[4], c133[4], c134[4];
};

// qeph_bmat: coefficients of the operator B of the 14 generalised rates (struct QB) from the
// geometry g.
// Notes:
//   Rates 0-7 are the constant membrane strain rates, curvature rates and transverse shear rates,
//   8-13 the hourglass rates. gam_i = G_i / 4 - MX13 bx_i - MY13 by_i, G = (1, -1, 1, -1). The
//   warping Z1 couples the curvatures with the in-plane velocities through 4 Z1 / A^2, and the
//   hourglass rates 8, 9 with vz.
// References:
//   shell4.py, ShellQEPH._bmatrix (torch reference); Zeng and Combescure (1998).
FEX_HD inline void qeph_bmat(const QGeom& g, QB& b) {
    const double Gm[4] = {1., -1., 1., -1.};
    const double d13[4] = {1., 0., -1., 0.}, d24[4] = {0., 1., 0., -1.};
    double cw = 4. * g.Z1 / (g.A * g.A);
    double Ai = 1. / g.A;
    for (int i = 0; i < 4; i++) {
        b.bx[i] = g.bx[i]; b.by[i] = g.by[i];
        double wx = g.X13 * d13[i] - g.X24 * d24[i];
        double wy = g.Y13 * d13[i] - g.Y24 * d24[i];
        b.cwx[i] = cw * wx; b.cwy[i] = cw * wy;
        double ee = (g.Y24 * d13[i] + g.Y13 * d24[i]) * Ai;
        double ff = (g.X13 * d24[i] + g.X24 * d13[i]) * Ai;
        b.c64[i] = 0.25 + g.MX13 * ee;
        b.c63[i] = -g.MY13 * ee;
        b.c73[i] = -0.25 + g.MY13 * ff;
        b.c74[i] = -g.MX13 * ff;
        b.gam[i] = 0.25 * Gm[i] - g.MX13 * g.bx[i] - g.MY13 * g.by[i];
        b.zbx[i] = g.Z1 * g.bx[i]; b.zby[i] = g.Z1 * g.by[i];
        b.g4[i] = 4. * Gm[i];
        double dp = d13[i] + d24[i], dm = d13[i] - d24[i];
        b.c123[i] = -4. * (g.MY13 - g.MY23 * dp);
        b.c124[i] = -4. * (g.MX23 * dp - g.MX13);
        b.c133[i] = -4. * (g.MY13 - g.MY34 * dm);
        b.c134[i] = -4. * (g.MX34 * dm - g.MX13);
    }
}

// qeph_rates: r (14,) = B x, x (4, 6).
// Notes: the sums of the table at struct QB; the drilling rate x[i][5] does not enter.
// References:
//   shell4.py, ShellQEPH._bmatrix (torch reference).
FEX_HD inline void qeph_rates(const QB& b, const double x[4][6], double* r) {
    for (int k = 0; k < 14; k++) r[k] = 0.;
    for (int i = 0; i < 4; i++) {
        const double vx = x[i][0], vy = x[i][1], vz = x[i][2], wx = x[i][3], wy = x[i][4];
        r[0] += b.bx[i] * vx;
        r[1] += b.by[i] * vy;
        r[2] += b.by[i] * vx + b.bx[i] * vy;
        r[3] += b.cwx[i] * vx + b.bx[i] * wy;
        r[4] += b.cwy[i] * vy - b.by[i] * wx;
        r[5] += b.cwy[i] * vx + b.cwx[i] * vy - b.bx[i] * wx + b.by[i] * wy;
        r[6] += b.bx[i] * vz + b.c63[i] * wx + b.c64[i] * wy;
        r[7] += b.by[i] * vz + b.c73[i] * wx + b.c74[i] * wy;
        r[8] += b.gam[i] * vx + b.zbx[i] * vz;
        r[9] += b.gam[i] * vy + b.zby[i] * vz;
        r[10] += b.gam[i] * wy;
        r[11] += -b.gam[i] * wx;
        r[12] += b.g4[i] * vz + b.c123[i] * wx + b.c124[i] * wy;
        r[13] += b.g4[i] * vz + b.c133[i] * wx + b.c134[i] * wy;
    }
}

// qeph_forces_t: fl (4, 6) = B^T F, F (14,).
// Notes: transpose of qeph_rates, so the nodal power fl . x equals F . r.
// References:
//   shell4.py, ShellQEPH.forces (torch reference).
FEX_HD inline void qeph_forces_t(const QB& b, const double* F, double fl[4][6]) {
    for (int i = 0; i < 4; i++) {
        fl[i][0] = b.bx[i] * F[0] + b.by[i] * F[2] + b.cwx[i] * F[3] + b.cwy[i] * F[5] + b.gam[i] * F[8];
        fl[i][1] = b.by[i] * F[1] + b.bx[i] * F[2] + b.cwy[i] * F[4] + b.cwx[i] * F[5] + b.gam[i] * F[9];
        fl[i][2] = b.bx[i] * F[6] + b.by[i] * F[7] + b.zbx[i] * F[8] + b.zby[i] * F[9] + b.g4[i] * (F[12] + F[13]);
        fl[i][3] = -b.by[i] * F[4] - b.bx[i] * F[5] + b.c63[i] * F[6] + b.c73[i] * F[7] - b.gam[i] * F[11]
                   + b.c123[i] * F[12] + b.c133[i] * F[13];
        fl[i][4] = b.bx[i] * F[3] + b.by[i] * F[5] + b.c64[i] * F[6] + b.c74[i] * F[7] + b.gam[i] * F[10]
                   + b.c124[i] * F[12] + b.c134[i] * F[13];
        fl[i][5] = 0.;
    }
}

// Projection of Belytschko and Leviathan (1994b) of a warped element (ShellQEPH._rigid_basis,
// ShellQEPH._project): the least-squares components of x (4, 6) on the 7 columns of W, the
// three rigid rotations about the centre (translations e_k x p_J, rotations e_k at the nodes
// p_J) and the four drilling rotations about the nodal normals nI_J, are removed. The normal
// equations G a = W^T x have the blocks G_rr = sum_J (|p_J|^2 I - p_J p_J^T) + 4 I,
// G_rd = (nI_1 .. nI_4), G_dd = diag(|nI_J|^2); they are solved through the Schur complement
// S = G_rr - sum_J nI_J nI_J^T / |nI_J|^2 (3 x 3, inverted once per element and used for
// the velocities and for the forces): S a_r = r_r - sum_J nI_J r_J / |nI_J|^2,
// a_J = (r_J - nI_J . a_r) / |nI_J|^2. The result equals the 7 x 7 solve of the torch block
// up to round-off.
struct QProj {
    double p[4][3], nI[4][3], dd[4], Si[3][3];
    int keep;   // 1: only the rigid rotations are removed (drilling_model = 'zhu')
};

// qeph_proj_setup: data of the projection of a warped element: nodal positions p, nodal normals nI
// and the inverse Si of the Schur complement. keep = 1 leaves the drilling rotations in.
// Notes: equations at struct QProj; nI_J is the unit normal of the two sides that meet at node J;
// S is inverted by its adjugate. With keep = 1, S = G_rr.
// References:
//   shell4.py, ShellQEPH._rigid_basis (torch reference); Belytschko and Leviathan (1994b).
FEX_HD inline void qeph_proj_setup(const QGeom& g, QProj& Q, int keep = 0) {
    Q.keep = keep;
    const double Gm[4] = {1., -1., 1., -1.};
    for (int J = 0; J < 4; J++) { Q.p[J][0] = g.xl[J]; Q.p[J][1] = g.yl[J]; Q.p[J][2] = g.Z1 * Gm[J]; }
    for (int J = 0; J < 4; J++) {
        int nx = (J + 1) % 4, pv = (J + 3) % 4;
        double a[3], b[3];
        for (int i = 0; i < 3; i++) { a[i] = Q.p[nx][i] - Q.p[J][i]; b[i] = Q.p[pv][i] - Q.p[J][i]; }
        cross3(a, b, Q.nI[J]);
        double nn = norm3(Q.nI[J]);
        for (int i = 0; i < 3; i++) Q.nI[J][i] = Q.nI[J][i] / nn;
        Q.dd[J] = Q.nI[J][0] * Q.nI[J][0] + Q.nI[J][1] * Q.nI[J][1] + Q.nI[J][2] * Q.nI[J][2];
    }
    double S[3][3];
    for (int k = 0; k < 3; k++)
        for (int l = 0; l < 3; l++) {
            double v = k == l ? 4. : 0.;
            for (int J = 0; J < 4; J++) {
                double pp = Q.p[J][0] * Q.p[J][0] + Q.p[J][1] * Q.p[J][1] + Q.p[J][2] * Q.p[J][2];
                v += (k == l ? pp : 0.) - Q.p[J][k] * Q.p[J][l];
                if (!keep) v -= Q.nI[J][k] * Q.nI[J][l] / Q.dd[J];
            }
            S[k][l] = v;
        }
    double c00 = S[1][1] * S[2][2] - S[1][2] * S[2][1], c01 = S[0][2] * S[2][1] - S[0][1] * S[2][2];
    double c02 = S[0][1] * S[1][2] - S[0][2] * S[1][1], c10 = S[1][2] * S[2][0] - S[1][0] * S[2][2];
    double c11 = S[0][0] * S[2][2] - S[0][2] * S[2][0], c12 = S[0][2] * S[1][0] - S[0][0] * S[1][2];
    double c20 = S[1][0] * S[2][1] - S[1][1] * S[2][0], c21 = S[0][1] * S[2][0] - S[0][0] * S[2][1];
    double c22 = S[0][0] * S[1][1] - S[0][1] * S[1][0];
    double det = S[0][0] * c00 + S[0][1] * c10 + S[0][2] * c20;
    Q.Si[0][0] = c00 / det; Q.Si[0][1] = c01 / det; Q.Si[0][2] = c02 / det;
    Q.Si[1][0] = c10 / det; Q.Si[1][1] = c11 / det; Q.Si[1][2] = c12 / det;
    Q.Si[2][0] = c20 / det; Q.Si[2][1] = c21 / det; Q.Si[2][2] = c22 / det;
}

// qeph_project: remove the rigid (and drilling) components of x (4, 6), in place.
// Notes:
//   x <- (I - W G^-1 W^T) x. The projector is symmetric, so the same routine serves the nodal
//   velocities and the nodal forces. Column order of x: translations, rotations.
// References:
//   shell4.py, ShellQEPH._project (torch reference); Belytschko and Leviathan (1994b).
FEX_HD inline void qeph_project(const QProj& Q, double x[4][6]) {
    double rr[3] = {0., 0., 0.}, rd[4];
    for (int J = 0; J < 4; J++) {
        double pv[3];
        cross3(Q.p[J], x[J], pv);
        for (int k = 0; k < 3; k++) rr[k] += pv[k] + x[J][3 + k];
        rd[J] = Q.keep ? 0. : Q.nI[J][0] * x[J][3] + Q.nI[J][1] * x[J][4] + Q.nI[J][2] * x[J][5];
    }
    double bb[3];
    for (int k = 0; k < 3; k++) {
        double v = rr[k];
        if (!Q.keep)
            for (int J = 0; J < 4; J++) v -= Q.nI[J][k] * rd[J] / Q.dd[J];
        bb[k] = v;
    }
    double ar[3];
    for (int k = 0; k < 3; k++) ar[k] = Q.Si[k][0] * bb[0] + Q.Si[k][1] * bb[1] + Q.Si[k][2] * bb[2];
    for (int J = 0; J < 4; J++) {
        double ad = Q.keep ? 0. : (rd[J] - (Q.nI[J][0] * ar[0] + Q.nI[J][1] * ar[1] + Q.nI[J][2] * ar[2])) / Q.dd[J];
        double t[3];
        cross3(ar, Q.p[J], t);
        for (int k = 0; k < 3; k++) {
            x[J][k] = x[J][k] - t[k];
            x[J][3 + k] = x[J][3 + k] - (ar[k] + ad * Q.nI[J][k]);
        }
    }
}

// Drilling rotations of Zhu and Zacharia (1996) (ShellQEPH._zhu_bmatrix): coefficients of the
// eleven rates rz = Bz x at the four nodes,
//   rz0..3: n0..n3 . wz (Allman parts of the membrane hourglass strains)
//   rz4, rz5: s?x . vx + s?y . vy + s?z . vz + s?w . wz (in-plane shear hourglass, xi and eta)
//   rz6..8: d?x . vx + d?y . vy + d?w . wz (constant, xi and eta drilling rates)
//   rz9, rz10: k?x . wx + k?y . wy (twisting hourglass, xi and eta)
struct QZ {
    double n[4][4], sx[2][4], sy[2][4], sz[2][4], sw[2][4], dx[3][4], dy[3][4], dw[3][4], kx[2][4], ky[2][4];
    double c[3][4];   // wz coefficients of the constant membrane strain rates r0..r2
};

// zhu_bmat: coefficients of the rates of Zhu and Zacharia (struct QZ) from the geometry g and b.
// Notes:
//   The derivatives of the Allman functions of the drilling rotations are the products of their
//   natural derivatives with J^-1, each expanded in (1, xi, eta); the terms of second order are
//   dropped. Constant drilling rate: (dvy/dx - dvx/dy) / 2 - mean wz, with the Allman part.
//   c: coefficients -(J1 d_xi + J2 d_eta) / (3 J0) of the constant membrane rates, d_xi and d_eta
//   the linear parts and J0 + J1 xi + J2 eta the Jacobian; used with drill_coupling 'radioss'.
// References:
//   shell4.py, ShellQEPH._zhu_bmatrix (torch reference); Zhu and Zacharia (1996).
FEX_HD inline void zhu_bmat(const QGeom& g, const QB& b, QZ& z) {
    const double XI[4] = {-1., 1., 1., -1.}, ET[4] = {-1., -1., 1., 1.}, Hm[4] = {1., -1., 1., -1.};
    const int JN[4] = {3, 2, 1, 0}, LN[4] = {1, 0, 3, 2};
    const double* xl = g.xl; const double* yl = g.yl;
    double A = g.A, J0 = A / 4.;
    double sxx = 0., sex = 0., shx = 0., sxy = 0., sey = 0., shy = 0.;
    for (int i = 0; i < 4; i++) {
        sxx += XI[i] * xl[i]; sex += ET[i] * xl[i]; shx += Hm[i] * xl[i];
        sxy += XI[i] * yl[i]; sey += ET[i] * yl[i]; shy += Hm[i] * yl[i];
    }
    double bxxi = -sxy / A, bxet = sey / A, byxi = sxx / A, byet = -sex / A;
    sxx /= 4.; sex /= 4.; shx /= 4.; sxy /= 4.; sey /= 4.; shy /= 4.;
    // J^-1 entries (const, xi, eta)
    double jxix[3] = {sey / J0, shy / J0, 0. / J0}, jetx[3] = {-sxy / J0, -0. / J0, -shy / J0};
    double jxiy[3] = {-sex / J0, -shx / J0, -0. / J0}, jety[3] = {sxx / J0, 0. / J0, shx / J0};
    // derivatives of the Allman functions: d[comp][dir][c][I], comp x/y, dir x/y, c const/xi/eta
    double d[2][2][3][4];
    for (int i = 0; i < 4; i++) {
        for (int comp = 0; comp < 2; comp++) {
            double cIJ = comp == 0 ? yl[i] - yl[JN[i]] : -(xl[i] - xl[JN[i]]);
            double cIL = comp == 0 ? yl[i] - yl[LN[i]] : -(xl[i] - xl[LN[i]]);
            double Nxi[3] = {cIJ * XI[i] / 16., -2. * cIL / 16., 0. * cIL / 16.};
            double Net[3] = {cIL * ET[i] / 16., 0. * cIJ / 16., -2. * cIJ / 16.};
            const double* ja[2] = {jxix, jxiy};
            const double* jb[2] = {jetx, jety};
            for (int dir = 0; dir < 2; dir++) {
                const double* a = ja[dir]; const double* bb = jb[dir];
                d[comp][dir][0][i] = a[0] * Nxi[0] + bb[0] * Net[0];
                d[comp][dir][1][i] = (a[0] * Nxi[1] + a[1] * Nxi[0]) + (bb[0] * Net[1] + bb[1] * Net[0]);
                d[comp][dir][2][i] = (a[0] * Nxi[2] + a[2] * Nxi[0]) + (bb[0] * Net[2] + bb[2] * Net[0]);
            }
        }
    }
    // d[0][0] = Nxx, d[0][1] = Nxy, d[1][0] = Nyx, d[1][1] = Nyy
    const double cy[2] = {byxi, byet}, cx[2] = {bxxi, bxet};
    double J1 = sxx * shy - shx * sxy, J2 = shx * sey - sex * shy, c3 = -1. / (3. * J0);
    for (int i = 0; i < 4; i++) {
        z.c[0][i] = c3 * (J1 * d[0][0][1][i] + J2 * d[0][0][2][i]);
        z.c[1][i] = c3 * (J1 * d[1][1][1][i] + J2 * d[1][1][2][i]);
        z.c[2][i] = c3 * (J1 * (d[1][0][1][i] + d[0][1][1][i]) + J2 * (d[1][0][2][i] + d[0][1][2][i]));
    }
    for (int i = 0; i < 4; i++) {
        z.n[0][i] = d[0][0][2][i];
        z.n[1][i] = -d[0][0][1][i];
        z.n[2][i] = -d[1][1][2][i];
        z.n[3][i] = d[1][1][1][i];
        for (int r = 0; r < 2; r++) {
            z.sx[r][i] = cy[r] * b.gam[i];
            z.sy[r][i] = cx[r] * b.gam[i];
            z.sz[r][i] = g.Z1 * (cy[r] * g.bx[i] + cx[r] * g.by[i]);
            z.sw[r][i] = d[1][0][1 + r][i] + d[0][1][1 + r][i];
        }
        z.dx[0][i] = -0.5 * g.by[i];
        z.dy[0][i] = 0.5 * g.bx[i];
        z.dw[0][i] = 0.5 * (d[1][0][0][i] - d[0][1][0][i]) - 0.25;
        const double nat[2] = {XI[i], ET[i]};
        for (int r = 0; r < 2; r++) {
            z.ky[r][i] = cy[r] * b.gam[i];
            z.kx[r][i] = -cx[r] * b.gam[i];
        }
        for (int r = 0; r < 2; r++) {
            z.dx[1 + r][i] = -0.5 * cy[r] * b.gam[i];
            z.dy[1 + r][i] = 0.5 * cx[r] * b.gam[i];
            z.dw[1 + r][i] = 0.5 * (d[1][0][1 + r][i] - d[0][1][1 + r][i]) - 0.25 * nat[r];
        }
    }
}

// zhu_rates: rz (11,) = Bz x, x (4, 6) local nodal velocities.
// Notes: the sums of the table at struct QZ.
// References:
//   shell4.py, ShellQEPH._zhu_bmatrix (torch reference); Zhu and Zacharia (1996).
FEX_HD inline void zhu_rates(const QZ& z, const double x[4][6], double* rz) {
    for (int k = 0; k < 11; k++) rz[k] = 0.;
    for (int i = 0; i < 4; i++) {
        const double vx = x[i][0], vy = x[i][1], vz = x[i][2], wx = x[i][3], wy = x[i][4], wz = x[i][5];
        for (int r = 0; r < 2; r++) rz[9 + r] += z.kx[r][i] * wx + z.ky[r][i] * wy;
        for (int k = 0; k < 4; k++) rz[k] += z.n[k][i] * wz;
        for (int r = 0; r < 2; r++) rz[4 + r] += z.sx[r][i] * vx + z.sy[r][i] * vy + z.sz[r][i] * vz + z.sw[r][i] * wz;
        for (int r = 0; r < 3; r++) rz[6 + r] += z.dx[r][i] * vx + z.dy[r][i] * vy + z.dw[r][i] * wz;
    }
}

// zhu_forces_t: fl (4, 6) += Bz^T Fz
// Notes: transpose of zhu_rates; adds to the forces of qeph_forces_t.
// References:
//   shell4.py, ShellQEPH.forces (torch reference); Zhu and Zacharia (1996).
FEX_HD inline void zhu_forces_t(const QZ& z, const double* Fz, double fl[4][6]) {
    for (int i = 0; i < 4; i++) {
        double fx = 0., fy = 0., fz = 0., mx = 0., my = 0., mz = 0.;
        for (int k = 0; k < 4; k++) mz += z.n[k][i] * Fz[k];
        for (int r = 0; r < 2; r++) { mx += z.kx[r][i] * Fz[9 + r]; my += z.ky[r][i] * Fz[9 + r]; }
        for (int r = 0; r < 2; r++) {
            fx += z.sx[r][i] * Fz[4 + r]; fy += z.sy[r][i] * Fz[4 + r];
            fz += z.sz[r][i] * Fz[4 + r]; mz += z.sw[r][i] * Fz[4 + r];
        }
        for (int r = 0; r < 3; r++) {
            fx += z.dx[r][i] * Fz[6 + r]; fy += z.dy[r][i] * Fz[6 + r]; mz += z.dw[r][i] * Fz[6 + r];
        }
        fl[i][0] += fx; fl[i][1] += fy; fl[i][2] += fz; fl[i][3] += mx; fl[i][4] += my; fl[i][5] += mz;
    }
}

// Pseudo-normals of a warped element at its nodes (ShellQEPH._zhu_normals) and the drilling
// projection of Eq. (46) (ShellQEPH._zhu_P) on the rotations (or its transpose on the moments).
// Notes:
//   Per node, with w_n = w . n: P w = (w1 - w_n n1, w2 - w_n n2, w_n). x is changed in place.
// References:
//   shell4.py, ShellQEPH._zhu_P (torch reference); Zhu and Zacharia (1996), Eq. (46).
FEX_HD inline void zhu_P(const QProj& Q, double x[4][6], bool transpose) {
    for (int J = 0; J < 4; J++) {
        const double* n = Q.nI[J];
        double w0 = x[J][3], w1 = x[J][4], w2 = x[J][5];
        if (!transpose) {
            double wn = w0 * n[0] + w1 * n[1] + w2 * n[2];
            x[J][3] = w0 - wn * n[0]; x[J][4] = w1 - wn * n[1]; x[J][5] = wn;
        } else {
            double s = w0 * n[0] + w1 * n[1];
            x[J][3] = w0 - s * n[0] + w2 * n[0];
            x[J][4] = w1 - s * n[1] + w2 * n[1];
            x[J][5] = 0. - s * n[2] + w2 * n[2];
        }
    }
}

// zhu_gen: generalised forces (11,) conjugate to rz (ShellQEPH._zhu_gen).
// Notes:
//   Fz = off t A / 3 (Sv0..3, Sd0, Sd1), off t A Sd4 for the constant drilling rate,
//   off t A / 3 (Sd2, Sd3) for the linear ones and off t3 A / 3 (Sd5, Sd6) for the twisting rates;
//   t3 = t^3 / 12. The factor 1/3 is the mean of xi^2 over the element.
// References:
//   shell4.py, ShellQEPH._zhu_gen (torch reference); Zhu and Zacharia (1996).
FEX_HD inline void zhu_gen(const double* Sv, const double* Sd, double A, double t, double off, double t3,
                           double* Fz) {
    double a3 = off * t * A / 3.;
    for (int i = 0; i < 4; i++) Fz[i] = a3 * Sv[i];
    Fz[4] = a3 * Sd[0]; Fz[5] = a3 * Sd[1];
    Fz[6] = off * t * A * Sd[4];
    Fz[7] = a3 * Sd[2]; Fz[8] = a3 * Sd[3];
    double b3 = off * t3 * A / 3.;
    Fz[9] = b3 * Sd[5]; Fz[10] = b3 * Sd[6];
}

// hg_corner: largest value of X^2 + Y^2 + |X Y| over the corners eta = +-1, xi = +-1 of the hourglass
// stresses X = s0 eta - s1 xi, Y = -s2 eta + s3 xi (ShellQEPH._hourglass_criterion); plus
// 3 (d0^2 + d1^2) with the shear or twist stresses d of the drilling formulation (may be null).
// Notes: the two sign combinations below cover the four corners.
// References: shell4.py, ShellQEPH._hourglass_criterion (torch reference).
FEX_HD inline double hg_corner(const double* s, const double* d, double c) {
    double r = 0.;
    for (int k = 0; k < 2; k++) {
        const double x = k ? -1. : 1., X = c * (s[0] + x * s[1]), Y = c * (s[2] + x * s[3]);
        r = tmax(r, X * X + Y * Y + fabs(X * Y));
    }
    return d ? r + 3. * (c * c) * (d[0] * d[0] + d[1] * d[1]) : r;
}

// hg_mises: squared plane-stress von Mises stress of c (s0, s1, s2).
// Notes: s0^2 + s1^2 - s0 s1 + 3 s2^2.
// References: standard.
FEX_HD inline double hg_mises(const double* s, double c) {
    const double a = c * s[0], b = c * s[1], t = c * s[2];
    return a * a + b * b - a * b + 3. * (t * t);
}

// qeph_hourglass: hourglass stresses of element e and their generalised forces F (6), conjugate to
// the hourglass rates q (6); with rz, Fz the terms of the drilling formulation (11). Updates S.hg,
// S.hgd, S.hgv and the energies (ShellQEPH._hourglass_qeph).
//
// Parameters:
//   g           local geometry; q hourglass rates; dt increment
//   Nn, Mn      resultants at the end of the increment; pf plastic factors of the element
//   rz, Fz      rates and forces of the drilling formulation, or null
// Notes:
//   Physical stabilisation: the hourglass strain field is phi_,x q1 = (eta xi_x + xi eta_x) q1, and the
//   like for the other rates, with the gradients of xi and eta at the centre. The 12 stresses are kept
//   as coefficients of (eta, -xi) for xx and (-eta, xi) for yy (membrane, bending) and of (eta, xi)
//   for the transverse shear, with C11 = E / (1 - nu^2), C12 = nu C11 and k_s G. Forces: integral of
//   stress times strain, mean of xi^2 = 1/3, bending with t^2 / 12.
//   Plasticity: criterion Q = [mises(N/t) + hm Hm + cb mises(6 M/t^2) + hb Hb] / sy^2 on the trial
//   stresses. Increments that load the hourglass stresses (work of the stresses of the start not
//   negative, membrane and bending apart): membrane, and shear and twist of the drilling formulation, times mean(E_t)/E while points flow, else times
//   max(1 - Qm, 0.001) for Q >= 1; bending times 0.001 while points flow or for Q >= 1. Unloading is
//   elastic. The numbers are measured on OpenRadioss runs (Notes of ShellQEPH).
//   Damping: the same forces with the moduli M replaced by dn sqrt(rho M A), sqrt(12) times in bending
//   and shear.
// References:
//   shell4.py, ShellQEPH._hourglass_qeph (torch reference); Radioss Theory Manual, One-Point
//   Quadrature Shell Element and Advanced Elasto-plastic Hourglass Control; Zeng and Combescure (1998);
//   Belytschko and Leviathan (1994a).
FEX_HD inline void qeph_hourglass(const ShellParams& P, const ShellArrays& S, int e, const QGeom& g,
                                  const double* q, double dt, const double* Nn, const double* Mn,
                                  const PlasticFactors& pf, double* F, const double* rz = nullptr,
                                  double* Fz = nullptr) {
    const PSMat& M = P.m;
    const double E = M.E, nu = M.nu, t = S.thk[e], A = g.A, off = S.off[e];
    const double C11 = E / (1. - nu * nu), C12 = nu * C11, Gk = P.kshear * E / (2. * (1. + nu));
    const double xix = -2. * (g.Y13 + g.Y24) / A, etx = 2. * (g.Y13 - g.Y24) / A;
    const double xiy = 2. * (g.X13 + g.X24) / A, ety = -2. * (g.X13 - g.X24) / A;
    const double hx[2] = {xix, -etx}, hy[2] = {-xiy, ety};
    const double s5[2] = {xix / 16., xiy / 16.}, s6[2] = {etx / 16., ety / 16.};
    bool bend = false;
    for (int k = 0; k < P.N; k++) bend = bend || P.wM[k] != 0.;
    const double a3 = off * t * A / 3., b3 = bend ? a3 * t * t / 12. : 0.;
    double* hs = S.hg + 12 * e;
    double So[12], dS[12], Sn[12], wm = 0., wb = 0.;   // wm, wb: work of the stresses of the start
    for (int i = 0; i < 12; i++) So[i] = hs[i];
    for (int i = 0; i < 2; i++) {
        double ax = hx[i] * (q[0] * dt), ay = hy[i] * (q[1] * dt);
        const double bx = hx[i] * (q[2] * dt), by = hy[i] * (q[3] * dt);
        if (rz) { ax += rz[i] * dt; ay += rz[2 + i] * dt; }
        dS[i] = C11 * ax - C12 * ay; dS[2 + i] = C11 * ay - C12 * ax;
        dS[4 + i] = C11 * bx - C12 * by; dS[6 + i] = C11 * by - C12 * bx;
        wm += So[i] * ax + So[2 + i] * ay; wb += So[4 + i] * bx + So[6 + i] * by;
        dS[8 + i] = Gk * s5[i] * (q[4] * dt); dS[10 + i] = Gk * s6[i] * (q[5] * dt);
    }
    double lm = 1., lb = 1.;
    if (pf.has) {
        double tr[8];
        for (int i = 0; i < 8; i++) tr[i] = So[i] + dS[i];
        const double iy2 = 1. / (pf.sigy * pf.sigy);
        double sd[4] = {0., 0., 0., 0.};
        if (rz) {              // shear and twist stresses of the drilling formulation
            const double G = E / (2. * (1. + nu)), *hd = S.hgd + 7 * e;
            for (int i = 0; i < 2; i++) {
                const double g = rz[4 + i] * dt, k = rz[9 + i] * dt;
                wm += hd[i] * g; wb += hd[5 + i] * k;
                sd[i] = hd[i] + G * g; sd[2 + i] = hd[5 + i] + G * k;
            }
        }
        const double qm = (hg_mises(Nn, 1. / t) + 0.722 * hg_corner(tr, rz ? sd : nullptr, 1.)) * iy2;
        const double Q = qm + (0.694 * hg_mises(Mn, 6. / (t * t))
                               + 0.282 * hg_corner(tr + 4, rz ? sd + 2 : nullptr, 0.5 * t)) * iy2;
        const bool over = Q >= 1.;
        if (!(wm < 0.)) lm = pf.flow ? pf.lm : (over ? tmax(1. - qm, 1e-3) : 1.);
        if (!(wb < 0.) && (pf.flow || over)) lb = 1e-3;
    }
    for (int i = 0; i < 4; i++) { Sn[i] = So[i] + lm * dS[i]; Sn[4 + i] = So[4 + i] + lb * dS[4 + i]; }
    for (int i = 8; i < 12; i++) Sn[i] = So[i] + dS[i];
    auto forces = [&](const double* s, double* f) {
        f[0] = a3 * (hx[0] * s[0] + hx[1] * s[1]); f[1] = a3 * (hy[0] * s[2] + hy[1] * s[3]);
        f[2] = b3 * (hx[0] * s[4] + hx[1] * s[5]); f[3] = b3 * (hy[0] * s[6] + hy[1] * s[7]);
        f[4] = a3 * (s5[0] * s[8] + s5[1] * s[9]); f[5] = a3 * (s6[0] * s[10] + s6[1] * s[11]);
    };
    double F0[6], F1[6], Fv[6], sv[12], de = 0., dv = 0.;
    forces(So, F0);
    forces(Sn, F1);
    for (int i = 0; i < 12; i++) hs[i] = Sn[i];
    for (int i = 0; i < 6; i++) de += 0.5 * (F0[i] + F1[i]) * (q[i] * dt);
    // hourglass damping: viscous stresses from the hourglass strain rates, not accumulated
    const double sA = sqrt(fabs(A)), r12 = sqrt(12.), v11 = P.dn * sqrt(M.rho * C11) * sA, v12 = sqrt(nu) * v11;
    const double vs = r12 * P.dn * sqrt(M.rho * Gk) * sA;
    for (int i = 0; i < 2; i++) {
        const double rx = hx[i] * q[0], ry = hy[i] * q[1], px = hx[i] * q[2], py = hy[i] * q[3];
        sv[i] = v11 * rx - v12 * ry; sv[2 + i] = v11 * ry - v12 * rx;
        sv[4 + i] = r12 * (v11 * px - v12 * py); sv[6 + i] = r12 * (v11 * py - v12 * px);
        sv[8 + i] = vs * s5[i] * q[4]; sv[10 + i] = vs * s6[i] * q[5];
    }
    forces(sv, Fv);
    double* hv = S.hgv ? S.hgv + 6 * e : nullptr;   // hg_visc_energy = 'trapezoid'
    for (int i = 0; i < 6; i++) {
        dv += (hv ? 0.5 * (hv[i] + Fv[i]) : Fv[i]) * (q[i] * dt);
        if (hv) hv[i] = Fv[i];
        F[i] = F1[i] + Fv[i];
    }
    if (rz) {                  // drilling formulation: shear, drilling and twist stresses
        const double G = E / (2. * (1. + nu)), kG = P.kdrill * G, Gp = G * lm, t3 = bend ? t * t * t / 12. : 0.;
        double* hd = S.hgd + 7 * e;
        double Fo[11], dr = 0., dz = 0.;
        zhu_gen(So, hd, A, t, off, t3, Fo);
        hd[0] += Gp * (rz[4] * dt); hd[1] += Gp * (rz[5] * dt);
        hd[2] += kG * (rz[7] * dt); hd[3] += kG * (rz[8] * dt); hd[4] += kG * (rz[6] * dt);
        hd[5] += Gp * (rz[9] * dt); hd[6] += Gp * (rz[10] * dt);
        zhu_gen(Sn, hd, A, t, off, t3, Fz);
        for (int i = 0; i < 11; i++) {
            const double w = 0.5 * (Fo[i] + Fz[i]) * (rz[i] * dt);
            dz += w;
            if (i >= 6 && i < 9) dr += w;
        }
        de += dz;
        S.edrill[e] = S.edrill[e] + dr;       // part of estab
    }
    S.estab[e] = S.estab[e] + de;
    S.ehg[e] = S.ehg[e] + dv;
    S.eint[e] = S.eint[e] + de + dv;
}

// drill_term: drilling penalty of element e (Shell4.drilling_stiffness and Shell4._drilling),
// called after the resultants (current thickness, active flag): updates mdr, edrill, eint and
// returns the in-plane nodal forces fx, fy and the moments mz about the normal (element axes).
// Notes:
//   m_a += k (wz_a - spin) dt, spin = 1/2 sum (bx vy - by vx),
//   k = drill k_s G t^3 A / (2 (A + 10 t^2)), or S.kdr when given. The nodal forces
//   fx = 1/2 M by, fy = -1/2 M bx with M = sum m_a are conjugate to the spin. Energy: trapezoidal
//   rule.
// References:
//   shell4.py, Shell4.drilling_stiffness and Shell4._drilling (torch reference).
FEX_HD inline void drill_term(const ShellParams& P, const ShellArrays& S, int e, bool act, const double* vx,
                              const double* vy, const double* wz, const double* bx, const double* by,
                              double A, double dt, double* fx, double* fy, double* mz) {
    const PSMat& M = P.m;
    double t = S.thk[e];
    // layered section: mean of the direct transverse shear moduli
    double Gm = S.Gts ? 0.5 * (S.Gts[4 * e] + S.Gts[4 * e + 3]) : M.E / (2. * (1. + M.nu));
    double Kts = P.kshear * Gm * t;
    double Aa = fabs(A);
    double k = S.kdr ? S.kdr[e] : P.drill * Kts * t * t * Aa / (2. * (Aa + 10. * t * t));
    double fa = act ? 1. : 0.;
    double sb = 0., sa = 0.;
    for (int a = 0; a < 4; a++) { sb += bx[a] * vy[a]; sa += by[a] * vx[a]; }
    double spin = 0.5 * (sb - sa);
    double* m = S.mdr + 4 * e;
    double off = S.off[e];
    double de = 0., Ssum = 0.;
    for (int a = 0; a < 4; a++) {
        double dd = (wz[a] - spin) * dt * fa;
        double old = m[a];
        m[a] = (m[a] + k * dd) * fa;
        de += 0.5 * (old + m[a]) * dd;
        mz[a] = m[a] * off;
        Ssum += mz[a];
    }
    de = de * off;
    S.edrill[e] = S.edrill[e] + de;
    S.eint[e] = S.eint[e] + de;
    for (int a = 0; a < 4; a++) { fx[a] = 0.5 * Ssum * by[a]; fy[a] = -0.5 * Ssum * bx[a]; }
}

// qeph_element: one increment of element e (ShellQEPH.forces): state update, nodal forces and
// moments in fe, time step of the current geometry in dte.
// Notes:
//   Order: geometry, velocities in the element axes with the half-step rotation correction,
//   projection of a warped element, rates r = B x, resultants, hourglass forces, F = A (N, M, Q)
//   with the hourglass forces, nodal forces B^T F, projection of the forces, drilling penalty,
//   global axes, time step and time-step deletion.
// References:
//   shell4.py, ShellQEPH.forces (torch reference); Zeng and Combescure (1998); Belytschko and
//   Leviathan (1994a, 1994b).
template <int LAY>
FEX_HD inline void qeph_element(const ShellParams& P, const ShellArrays& S, int e, double dt, double alpha) {
    double xe[4][3], ve[4][3], we[4][3];
    load_element(S, e, xe, ve, we);
    QGeom g;
    qeph_geom(xe, P.N, g);
    double vl[4][3], wl[4][3];
    to_local(g.R, ve, vl);
    to_local(g.R, we, wl);
    // velocities rotated back by half the rotation of the element in the increment
    double sbz = 0., sbyz = 0.;
    for (int a = 0; a < 4; a++) { sbz += g.bx[a] * vl[a][2]; sbyz += g.by[a] * vl[a][2]; }
    double thy = 0.5 * dt * sbz, thx = 0.5 * dt * sbyz;
    double V13[3], V24[3];
    for (int i = 0; i < 3; i++) { V13[i] = vl[0][i] - vl[2][i]; V24[i] = vl[1][i] - vl[3][i]; }
    double den1 = g.X13 - g.X24, den2 = g.Y13 + g.Y24;
    double rz1 = fabs(den1) >= 1e-10 ? 0.25 * dt * (V13[1] - V24[1]) / den1 : 0.;
    double rz2 = fabs(den2) >= 1e-10 ? 0.25 * dt * (V13[0] + V24[0]) / den2 : 0.;
    double x[4][6];
    for (int a = 0; a < 4; a++) {
        x[a][0] = vl[a][0] - thy * vl[a][2] - rz1 * vl[a][1];
        x[a][1] = vl[a][1] - thx * vl[a][2] - rz2 * vl[a][0];
        x[a][2] = vl[a][2];
        x[a][3] = wl[a][0]; x[a][4] = wl[a][1]; x[a][5] = wl[a][2];
    }
    bool proj = P.proj && !g.flat;
    QProj Q;
    if (proj) {
        qeph_proj_setup(g, Q, P.zhu);
        qeph_project(Q, x);
        if (P.zhu) zhu_P(Q, x, false);
    }
    QB b;
    qeph_bmat(g, b);
    double r[14];
    qeph_rates(b, x, r);
    QZ z;
    double rz[11], Fz[11];
    if (P.zhu) {
        zhu_bmat(g, b, z);
        zhu_rates(z, x, rz);
        if (P.zhu == 2)
            for (int k = 0; k < 3; k++)
                for (int i = 0; i < 4; i++) r[k] += z.c[k][i] * x[i][5];
    }
    double de[3] = {r[0] * dt, r[1] * dt, r[2] * dt}, dk[3] = {r[3] * dt, r[4] * dt, r[5] * dt};
    double dg[2] = {r[6] * dt, r[7] * dt};
    double Nn[3], Mn[3], Qn[2];
    PlasticFactors pf;
    // failure criteria: element length of the time step on this geometry (Shell4._resultants)
    const double lcf = LAY >= 3 ? qeph_charlen(g) : 0.;
    bool act = resultants<LAY>(P, S, e, de, dk, dg, g.A, dt, alpha, Nn, Mn, Qn, pf, 1, lcf);
    double fa = act ? 1. : 0.;
    double F[14];
    for (int i = 0; i < 3; i++) { F[i] = g.A * Nn[i]; F[3 + i] = g.A * Mn[i]; }
    F[6] = g.A * Qn[0]; F[7] = g.A * Qn[1];
    double q[6];
    for (int i = 0; i < 6; i++) q[i] = r[8 + i] * fa;
    if (P.zhu) {
        for (int i = 0; i < 11; i++) rz[i] = rz[i] * fa;
        qeph_hourglass(P, S, e, g, q, dt, Nn, Mn, pf, F + 8, rz, Fz);
    } else {
        qeph_hourglass(P, S, e, g, q, dt, Nn, Mn, pf, F + 8);
    }
    if (S.kbv) {
        double n, m;
        bulk_viscosity<4>(S, e, g.xl, g.yl, g.A, dt, de, dk, n, m);
        F[0] += g.A * n; F[1] += g.A * n; F[3] += g.A * m; F[4] += g.A * m;
    }
    for (int i = 0; i < 14; i++) F[i] = F[i] * fa;
    double fl[4][6];
    qeph_forces_t(b, F, fl);
    if (P.zhu) {
        for (int i = 0; i < 11; i++) Fz[i] = Fz[i] * fa;
        zhu_forces_t(z, Fz, fl);
        if (P.zhu == 2)
            for (int i = 0; i < 4; i++) fl[i][5] += z.c[0][i] * F[0] + z.c[1][i] * F[1] + z.c[2][i] * F[2];
    }
    if (proj) {
        if (P.zhu) zhu_P(Q, fl, true);
        qeph_project(Q, fl);
    }
    if (P.drill > 0.) {
        double dvx[4], dvy[4], dwz[4], dfx[4], dfy[4], dmz[4];
        for (int a = 0; a < 4; a++) { dvx[a] = vl[a][0]; dvy[a] = vl[a][1]; dwz[a] = wl[a][2]; }
        drill_term(P, S, e, act, dvx, dvy, dwz, g.bx, g.by, g.A, dt, dfx, dfy, dmz);
        for (int a = 0; a < 4; a++) {
            fl[a][0] = fl[a][0] + dfx[a] * fa;
            fl[a][1] = fl[a][1] + dfy[a] * fa;
            fl[a][5] = fl[a][5] + dmz[a] * fa;
        }
    }
    double f3[4][3], m3[4][3];
    for (int a = 0; a < 4; a++)
        for (int i = 0; i < 3; i++) { f3[a][i] = fl[a][i]; m3[a][i] = fl[a][3 + i]; }
    store_forces(S, e, g.R, f3, m3);
    double dte = act ? qeph_dt_of(P, g) : INFINITY;
    if (S.dtf) dte = dte * S.dtf[e];
    double thr = P.dtdel;
    if (act) thr = dt_options<LAY>(P, S, e, g.bx, g.by, dte);
    del_small_dt(S, e, act, thr, dte);
    S.dte[e] = dte;
}

// qeph_dt: time step of element e on the current geometry (ShellQEPH.stable_dt_current).
// Notes: INFINITY for a deleted element; with P.dtdam the factor of the damaged moduli.
// References:
//   shell4.py, ShellQEPH.stable_dt_of and Shell4.stable_dt_current (torch reference).
FEX_HD inline void qeph_dt(const ShellParams& P, const ShellArrays& S, int e) {
    double xe[4][3];
    for (int a = 0; a < 4; a++) {
        int nd = S.conn[4 * e + a];
        for (int i = 0; i < 3; i++) xe[a][i] = S.X0[3 * nd + i] + S.u[3 * nd + i];
    }
    QGeom g;
    qeph_geom(xe, P.N, g);
    double dte = S.active[e] ? qeph_dt_of(P, g) : INFINITY;
    if (S.dtf) dte = dte * S.dtf[e];
    if (P.dtdam && S.active[e]) dt_options<1>(P, S, e, g.bx, g.by, dte);
    S.dte[e] = dte;
}

// =======================================================================================
// Shell4 (Belytschko-Tsay with the OpenRadioss Ishell 1/4 hourglass control)
// =======================================================================================

// bt_charlen: characteristic length (Shell4.char_length).
// Notes:
//   Lc^2 = max(A^2 / max(d13^2, d24^2), l_min^2), l_min the shortest nonzero side or diagonal. With
//   hourglass control, h = max(hm, hf): Lc^2 = min(Lc^2, (l_min^2 + Lc^2) / (2 h)).
// References:
//   shell4.py, Shell4.char_length (torch reference).
FEX_HD inline double bt_charlen(const ShellParams& P, const double* xl, const double* yl, double A) {
    double l2[6];
    const int ii[6] = {0, 1, 2, 3, 0, 1}, jj[6] = {1, 2, 3, 0, 2, 3};
    for (int k = 0; k < 6; k++) {
        double dx = xl[ii[k]] - xl[jj[k]], dy = yl[ii[k]] - yl[jj[k]];
        l2[k] = dx * dx + dy * dy;
    }
    double d13 = l2[4], d24 = l2[5];
    double lmin2 = INFINITY;
    for (int k = 0; k < 6; k++) {
        double v = l2[k] > 0. ? l2[k] : INFINITY;
        lmin2 = v < lmin2 ? v : lmin2;
    }
    double L1 = A * A / dmax(d13, d24);
    double Lc2 = dmax(L1, lmin2);
    double hmax = dmax(P.hm, P.hf);
    if (hmax > 0.) Lc2 = dmin(Lc2, 0.5 * (lmin2 + Lc2) / hmax);
    return sqrt(Lc2);
}

// bt_element: one increment of element e (Shell4.forces).
// Notes:
//   One-point rates: exx = bx . vx, eyy = by . vy, exy = by . vx + bx . vy, kxx = bx . wy,
//   kyy = -by . wx, kxy = by . wy - bx . wx, gxz = bx . vz + mean wy, gyz = by . vz - mean wx.
//   ishell 4: the in-plane velocities are corrected with the warping, v += grad vz (z - mean z),
//   and fz with the transposed term. rotcorr 1: de -= 1/2 H^T H, H the gradient of the
//   displacement increment; 2: only its terms of vz; 3: 2 for ishell 4, else a correction with
//   the vz differences of the diagonals.
//   Hourglass: gam = G - (G . x) bx - (G . y) by, G = (1, -1, 1, -1). Elastic forces with the
//   stiffness hm E t / 8 (membrane) and hf k_s G t^3 / (3 (d13^2 + d24^2)) (bending), viscous
//   forces quadratic in the hourglass rates; none for a degenerate quadrilateral (node 3 = node 4).
// References:
//   shell4.py, Shell4.forces and Shell4._hourglass (torch reference); Belytschko, Lin and Tsay
//   (1984); Belytschko and Tsay (1983) for the hourglass modes.
// PART: 0 the whole element. 1 and 2, for bt_group on the CPU: up to the strain increments, which go with the geometry into B and nothing else is written;
//   the rest from B, with the sums Rg over the points (see resultants).
struct BtState { double R[3][3], wl[4][3], bx[4], by[4], xl[4], yl[4], zr[4], vx[4], vy[4], vz[4], wx[4], wy[4], de[3], dk[3], dg[2], A, s0[3 * MAXN]; };
struct BtRefs {                    // the same members, as references to variables of bt_element
    double (&R)[3][3], (&wl)[4][3], (&bx)[4], (&by)[4], (&xl)[4], (&yl)[4], (&zr)[4], (&vx)[4], (&vy)[4], (&vz)[4], (&wx)[4], (&wy)[4], (&de)[3], (&dk)[3],
        (&dg)[2];
};
template <int LAY, int PART = 0>
FEX_HD inline void bt_element(const ShellParams& P, const ShellArrays& S, int e, double dt, double alpha, BtState* B = nullptr,
                              const PointSums* Rg = nullptr) {
    const double Gm[4] = {1., -1., 1., -1.};
    double R[3][3], bx[4], by[4], xl[4], yl[4], wl[4][3], vx[4], vy[4], vz[4], wx[4], wy[4], de[3], dk[3], dg[2], A;
    double zr[4] = {0., 0., 0., 0.};
    if constexpr (PART < 2) {
    double xe[4][3], ve[4][3], we[4][3];
    load_element(S, e, xe, ve, we);
    double zl[4];
    A = shell_geometry(xe, P.frame, R, bx, by, xl, yl, zl);
    double vl[4][3];
    to_local(R, ve, vl);
    to_local(R, we, wl);
    for (int a = 0; a < 4; a++) {
        vx[a] = vl[a][0]; vy[a] = vl[a][1]; vz[a] = vl[a][2];
        wx[a] = wl[a][0]; wy[a] = wl[a][1];
    }
    double gzx = 0., gzy = 0.;
    for (int a = 0; a < 4; a++) { gzx += bx[a] * vz[a]; gzy += by[a] * vz[a]; }
    if (P.ishell == 4) {
        double zm = (zl[0] + zl[1] + zl[2] + zl[3]) / 4.;
        for (int a = 0; a < 4; a++) {
            zr[a] = zl[a] - zm;
            vx[a] = vx[a] + gzx * zr[a];
            vy[a] = vy[a] + gzy * zr[a];
        }
    }
    double exx = 0., eyy = 0., exy = 0., kxx = 0., kyy = 0., kxy = 0., mwx = 0., mwy = 0.;
    double hxx = 0., hxy = 0., hyx = 0., hyy = 0.;
    for (int a = 0; a < 4; a++) {
        exx += bx[a] * vx[a];
        eyy += by[a] * vy[a];
        exy += by[a] * vx[a] + bx[a] * vy[a];
        kxx += bx[a] * wy[a];
        kyy += by[a] * wx[a];
        kxy += by[a] * wy[a] - bx[a] * wx[a];
        mwx += wx[a]; mwy += wy[a];
        hxy += by[a] * vx[a];
        hyx += bx[a] * vy[a];
    }
    kyy = -kyy;
    hxx = exx; hyy = eyy;
    double gxz = gzx + mwy / 4., gyz = gzy - mwx / 4.;
    if (S.khg) s4r_centre_shear(xl, yl, vz, wx, wy, S.khg[7 * e + 2], gxz, gyz);
    de[0] = exx * dt; de[1] = eyy * dt; de[2] = exy * dt;
    dk[0] = kxx * dt; dk[1] = kyy * dt; dk[2] = kxy * dt;
    dg[0] = gxz * dt; dg[1] = gyz * dt;
    if (P.rotcorr == 1) {
        hxx *= dt; hxy *= dt; hyx *= dt; hyy *= dt;
        double hzx = gzx * dt, hzy = gzy * dt;
        de[0] = de[0] - 0.5 * (hxx * hxx + hyx * hyx + hzx * hzx);
        de[1] = de[1] - 0.5 * (hxy * hxy + hyy * hyy + hzy * hzy);
        de[2] = de[2] - (hxx * hxy + hyx * hyy + hzx * hzy);
    } else if (P.rotcorr == 2 || (P.rotcorr == 3 && P.ishell == 4)) {
        double ax = gzx * dt, ay = gzy * dt;
        de[0] = de[0] - 0.5 * ax * ax;
        de[1] = de[1] - 0.5 * ay * ay;
    } else if (P.rotcorr == 3) {
        double vz13 = vz[0] - vz[2], vz24 = vz[1] - vz[3];
        double bxd = bx[1] - bx[0], bys = by[0] + by[1];
        double s1 = A * bys, s2 = A * bxd;
        s1 = s1 >= 0. ? (s1 < 1e-20 ? 1e-20 : s1) : (s1 > -1e-20 ? -1e-20 : s1);
        s2 = s2 >= 0. ? (s2 < 1e-20 ? 1e-20 : s2) : (s2 > -1e-20 ? -1e-20 : s2);
        double c1 = 0.25 * dt * sq(vz13 - vz24) / s1;
        double c2 = 0.25 * dt * sq(vz13 + vz24) / s2;
        de[0] = de[0] + dt * (c1 * bxd);
        de[1] = de[1] + dt * (c2 * bys);
        de[2] = de[2] + dt * (c1 * (by[1] - by[0]) + c2 * (bx[0] + bx[1]));
    }
    }
    if constexpr (PART > 0) {
        auto keep = [](auto& to, const auto& from) { for (int i = 0; i < 4; i++) to[i] = from[i]; };
        auto move = [&](auto& to, const auto& from) {
            keep(to.bx, from.bx); keep(to.by, from.by); keep(to.xl, from.xl); keep(to.yl, from.yl); keep(to.zr, from.zr);
            keep(to.vx, from.vx); keep(to.vy, from.vy); keep(to.vz, from.vz); keep(to.wx, from.wx); keep(to.wy, from.wy);
            for (int i = 0; i < 3; i++) {
                to.de[i] = from.de[i]; to.dk[i] = from.dk[i];
                for (int j = 0; j < 3; j++) to.R[i][j] = from.R[i][j];
            }
            for (int a = 0; a < 4; a++) to.wl[a][2] = from.wl[a][2];
            to.dg[0] = from.dg[0]; to.dg[1] = from.dg[1];
        };
        const BtRefs L = {R, wl, bx, by, xl, yl, zr, vx, vy, vz, wx, wy, de, dk, dg};
        if constexpr (PART == 1) {
            move(*B, L);
            B->A = A;
            if (S.khg) s4r_keep(P, S, e, B->s0);
            return;
        } else {
            move(L, *B);
            A = B->A;
        }
    }
    double Nn[3], Mn[3], Qn[2];
    PlasticFactors pf;
    const double lcf = LAY >= 3 ? bt_charlen(P, xl, yl, A) : 0.;
    constexpr bool PLIES = LAY == 1 || LAY == 2;
    const double t0 = S.thk[e];
    double s0[PART == 0 && !PLIES ? 3 * MAXN : 1];
    const double* old = s0;                                     // stresses at the start of the increment, for s4r_flow_factor
    if constexpr (PART == 2) old = B->s0;
    else if constexpr (!PLIES) { if (S.khg) s4r_keep(P, S, e, s0); }
    bool act = resultants<LAY>(P, S, e, de, dk, dg, A, dt, alpha, Nn, Mn, Qn, pf, 0, lcf, Rg);
    if constexpr (!PLIES) { if (S.khg && act) s4r_flow_factor(P, S, e, old, de, dk, t0); }
    double fa = act ? 1. : 0.;
    if (S.kbv) {
        double n, m;
        bulk_viscosity<4>(S, e, xl, yl, A, dt, de, dk, n, m);
        Nn[0] += n; Nn[1] += n; Mn[0] += m; Mn[1] += m;
    }
    double fx[4], fy[4], fz[4], mx[4], my[4];
    for (int a = 0; a < 4; a++) {
        fx[a] = A * (Nn[0] * bx[a] + Nn[2] * by[a]);
        fy[a] = A * (Nn[2] * bx[a] + Nn[1] * by[a]);
        fz[a] = A * (Qn[0] * bx[a] + Qn[1] * by[a]);
        mx[a] = -A * (Mn[1] * by[a] + Mn[2] * bx[a]) - 0.25 * (A * Qn[1]);
        my[a] = A * (Mn[0] * bx[a] + Mn[2] * by[a]) + 0.25 * (A * Qn[0]);
    }
    if (S.khg) {
        for (int a = 0; a < 4; a++) {
            fz[a] = 0.;
            mx[a] = -A * (Mn[1] * by[a] + Mn[2] * bx[a]);
            my[a] = A * (Mn[0] * bx[a] + Mn[2] * by[a]);
        }
        s4r_shear_forces(xl, yl, Qn, A * S.khg[7 * e + 2], fz, mx, my);
        const double on = (act && S.conn[4 * e + 2] != S.conn[4 * e + 3] ? 1. : 0.) * S.off[e];
        s4r_hourglass(S, e, vx, vy, vz, wx, wy, xl, yl, bx, by, A, on, dt, fx, fy, fz, mx, my);
    } else {                   // hourglass (Shell4._hourglass)
        const PSMat& M = P.m;
        bool tri = S.conn[4 * e + 2] == S.conn[4 * e + 3];
        double sgx = 0., sgy = 0.;
        for (int a = 0; a < 4; a++) { sgx += Gm[a] * xl[a]; sgy += Gm[a] * yl[a]; }
        double on = ((act && !tri) ? 1. : 0.) * S.off[e];
        double gam[4];
        double qx = 0., qy = 0., qz = 0., rx = 0., ry = 0.;
        for (int a = 0; a < 4; a++) {
            gam[a] = (Gm[a] - sgx * bx[a] - sgy * by[a]) * on;
            qx += gam[a] * vx[a]; qy += gam[a] * vy[a]; qz += gam[a] * vz[a];
            rx += Gm[a] * wx[a]; ry += Gm[a] * wy[a];
        }
        rx *= on; ry *= on;
        double t = S.thk[e], rho = M.rho, E = M.E, nu = M.nu;
        double G = E / (2. * (1. + nu));
        double d2 = sq(xl[2] - xl[0]) + sq(yl[2] - yl[0]) + sq(xl[3] - xl[1]) + sq(yl[3] - yl[1]);
        double km = P.hm * E * t / 8.;
        double kf = P.hf * P.kshear * G * (t * t * t) / (3. * d2);
        double* hgf = S.hg + 3 * e;
        double hold[3] = {hgf[0], hgf[1], hgf[2]};
        hgf[0] = hgf[0] + km * qx * dt * on;
        hgf[1] = hgf[1] + km * qy * dt * on;
        hgf[2] = hgf[2] + kf * qz * dt * on;
        double hel[3];
        for (int i = 0; i < 3; i++) hel[i] = P.hgE == 0 ? 0.5 * (hold[i] + hgf[i]) : hgf[i];
        double cm = 12.5 * rho * P.hm * t * sqrt(fabs(A));
        double cf = 12.5 * rho * P.hf * t * t * sqrt(P.kshear / (3. * (1. + nu)));
        double cr = 25. * sqrt(3.) / 48. * rho * P.hr * t * t * A;
        double Fx = hgf[0] + cm * fabs(qx) * qx;
        double Fy = hgf[1] + cm * fabs(qy) * qy;
        double Fz = hgf[2] + cf * fabs(qz) * qz;
        double Rx = cr * fabs(rx) * rx, Ry = cr * fabs(ry) * ry;
        double eh = dt * ((hel[0] + Fx - hgf[0]) * qx + (hel[1] + Fy - hgf[1]) * qy
                          + (hel[2] + Fz - hgf[2]) * qz + Rx * rx + Ry * ry);
        if (S.hgv) {   // mean of the viscous forces of both ends of the increment
            double* o = S.hgv + 6 * e;
            const double w[5] = {cm * fabs(qx) * qx, cm * fabs(qy) * qy, cf * fabs(qz) * qz, Rx, Ry};
            const double r[5] = {qx, qy, qz, rx, ry};
            double s = hel[0] * qx + hel[1] * qy + hel[2] * qz;
            for (int i = 0; i < 5; i++) { s += 0.5 * (o[i] + w[i]) * r[i]; o[i] = w[i]; }
            eh = dt * s;
        }
        for (int a = 0; a < 4; a++) {
            fx[a] = fx[a] + Fx * gam[a];
            fy[a] = fy[a] + Fy * gam[a];
            fz[a] = fz[a] + Fz * gam[a];
            mx[a] = mx[a] + Rx * Gm[a];
            my[a] = my[a] + Ry * Gm[a];
        }
        S.ehg[e] = S.ehg[e] + eh;
        S.eint[e] = S.eint[e] + eh;
    }
    double mz[4] = {0., 0., 0., 0.};
    if (P.drill > 0.) {
        double wz[4], dfx[4], dfy[4];
        for (int a = 0; a < 4; a++) wz[a] = wl[a][2];
        drill_term(P, S, e, act, vx, vy, wz, bx, by, A, dt, dfx, dfy, mz);
        for (int a = 0; a < 4; a++) { fx[a] = fx[a] + dfx[a]; fy[a] = fy[a] + dfy[a]; }
    }
    if (P.ishell == 4) {
        double sx = 0., sy = 0.;
        for (int a = 0; a < 4; a++) { sx += fx[a] * zr[a]; sy += fy[a] * zr[a]; }
        for (int a = 0; a < 4; a++) fz[a] = fz[a] + sx * bx[a] + sy * by[a];
    }
    double fl[4][3], ml[4][3];
    for (int a = 0; a < 4; a++) {
        fl[a][0] = fx[a] * fa; fl[a][1] = fy[a] * fa; fl[a][2] = fz[a] * fa;
        ml[a][0] = mx[a] * fa; ml[a][1] = my[a] * fa; ml[a][2] = mz[a] * fa;
    }
    store_forces(S, e, R, fl, ml);
    double dte = act ? bt_charlen(P, xl, yl, A) / P.wave : INFINITY;
    if (S.dtf) dte = dte * S.dtf[e];
    double thr = P.dtdel;
    if (act) thr = dt_options<LAY>(P, S, e, bx, by, dte);
    del_small_dt(S, e, act, thr, dte);
    S.dte[e] = dte;
}

#ifndef __CUDA_ARCH__
// bt_group: bt_element of the n <= PTS_GROUP consecutive elements from e on, whose points go through the vector loop together (CPU, pts_vector).
// Notes: five points of one element fill five of the eight lanes of AVX-512 and of two registers of AVX2; those of eight elements fill all. Every lane
//   works on its own and the sums run over the points of an element in their order, so the bits are those of bt_element.
// References: none (elementary algorithm).
inline void bt_group(const ShellParams& P, const ShellArrays& S, int e, int n, double dt0, double alpha0) {
    BtState B[PTS_GROUP];
    PointsIn I[PTS_GROUP];
    PointSums R[PTS_GROUP];
    for (int j = 0; j < n; j++) {
        const double dt = fexb::inc_of<2>(S, S.dtv, e + j, 0, dt0), alpha = fexb::inc_of<2>(S, S.dtv, e + j, 1, alpha0);
        bt_element<0, 1>(P, S, e + j, dt, alpha, B + j);
        const double fa = S.active[e + j] && off_start(S, e + j) > 0. ? 1. : 0.;     // as in resultants
        I[j].t = S.thk[e + j]; I[j].dt = dt; I[j].alpha = alpha;
        for (int i = 0; i < 3; i++) { I[j].de[i] = B[j].de[i] * fa; I[j].dk[i] = B[j].dk[i] * fa; }
        I[j].epsd = P.m.vp == 2 ? strain_rate(I[j].de, I[j].dk, I[j].t, dt) : 0.;
    }
    S.pts(P.m, n, P.N, P.nsv, P.zeta, P.wN, P.wM, I, S.sig + 3L * P.N * e, S.sv + (long)P.nsv * P.N * e, false, R);
    for (int j = 0; j < n; j++) bt_element<0, 2>(P, S, e + j, I[j].dt, I[j].alpha, B + j, R + j);
}
#endif

// bt_dt: time step of element e on the current geometry (Shell4.stable_dt_current).
// Notes: dt = Lc / c; INFINITY for a deleted element; with P.dtdam the factor of the damaged
// moduli.
// References:
//   shell4.py, Shell4.stable_dt_current (torch reference).
FEX_HD inline void bt_dt(const ShellParams& P, const ShellArrays& S, int e) {
    double xe[4][3];
    for (int a = 0; a < 4; a++) {
        int nd = S.conn[4 * e + a];
        for (int i = 0; i < 3; i++) xe[a][i] = S.X0[3 * nd + i] + S.u[3 * nd + i];
    }
    double R[3][3], bx[4], by[4], xl[4], yl[4], zl[4];
    double A = shell_geometry(xe, P.frame, R, bx, by, xl, yl, zl);
    double dte = S.active[e] ? bt_charlen(P, xl, yl, A) / P.wave : INFINITY;
    if (S.dtf) dte = dte * S.dtf[e];
    if (P.dtdam && S.active[e]) dt_options<1>(P, S, e, bx, by, dte);
    S.dte[e] = dte;
}

// =======================================================================================
// Node gather
// =======================================================================================

// gather_node: add the element forces and moments acting on block node j (fint[n], mint[n],
// n = nlist[j]) in the fixed order of nadj (that of index_add_ over the flattened
// connectivity), so the sums do not depend on the thread schedule.
// Notes: one thread per node, no atomic operation; adds to the values already in fint and mint.
// References: none (elementary algorithm).
FEX_HD inline void gather_node(const ShellArrays& S, int j) {
    int n = S.nlist[j];
    for (int i = 0; i < 3; i++) {
        double f = S.fint[3 * n + i], m = S.mint[3 * n + i];
        for (int k = S.nptr[j]; k < S.nptr[j + 1]; k++) {
            const double* r = S.fe + 6 * S.nadj[k];
            f = f + r[i];
            m = m + r[3 + i];
        }
        S.fint[3 * n + i] = f;
        S.mint[3 * n + i] = m;
    }
}

// shell_element: dispatch on the block kind (LAY: 1 layered section, P.m.type 2; 2 with
// CCF3DPlaneStress plies; 3 point material in a FailureMaterial with FLD criteria; 4 tabulated or
// heated J2 material, FailureMaterial with any criteria; 5 AnisotropicPlaneStress; 0 otherwise).
// Notes: Shell3 blocks (P.kind 2) do not come here; they have tri_element (fex_shell_tri.h).
// References:
//   shell4.py, ShellQEPH.forces and Shell4.forces (torch reference).
template <int LAY>
FEX_HD inline void shell_element(const ShellParams& P, const ShellArrays& S, int e, double dt, double alpha) {
    if (P.kind == 1) qeph_element<LAY>(P, S, e, dt, alpha);
    else bt_element<LAY>(P, S, e, dt, alpha);
}

// shell_dt: time step of element e, dispatch on the block kind.
// Notes: Shell3 blocks (P.kind 2) have tri_dt (fex_shell_tri.h).
// References:
//   shell4.py, Shell4.stable_dt_current (torch reference).
FEX_HD inline void shell_dt(const ShellParams& P, const ShellArrays& S, int e) {
    if (P.kind == 1) qeph_dt(P, S, e);
    else bt_dt(P, S, e);
}

}  // namespace fexs
