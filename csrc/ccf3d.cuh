// =======================================================================================
// ccf3d.cuh: the ccf3d (v0.9) material point, scalar C++11 for the host (g++) and the
// device (nvcc).
//
// Contents: CCF3DProps (constants and trig tables), ccf3d_init, the plane and loading
// functions (ccf3d_plane, ccf3d_plane_a, ccf3d_matphi), the threshold, damage and
// crack-band laws (ccf3d_rvisc, ccf3d_dlaw, ccf3d_aparm), the material routine ccf3d_core
// and the VUMAT wrapper ccf3d_vumat.
//
// Port of the subroutine ccfcore and of the VUMAT wrapper of the project file
// scripts/umat/ccf3d_vumat.f, for the explicit call only (afix = -1: the fracture plane is
// searched; no tangent, no packaging call at stepTime = 0). The Fortran subroutine of each
// function is named in its comment. Expressions keep the Fortran order of operations; on
// the host (no -ffast-math, no FMA contraction) the result is bit-identical to gfortran -O2
// up to libm; nvcc contracts a*b+c into FMA by default (use -fmad=false for the Fortran
// rounding). Differences from the Fortran that do not change the results: the constants
// that depend only on PROPS are computed once in ccf3d_init (the Fortran recomputes them
// in every call), the trig of the search angles is tabulated, the no-kinking-solution case
// sets the snap-back flag without the Fortran message.
//
// Conventions: material frame 1 = fibre direction. Order 11, 22, 33, 12, 13, 23 with
// engineering shear strains (ccfcore order; fex_core.h maps from the solver order 11, 22,
// 33, 12, 23, 31 with tensor shear). Units: N, mm, s, MPa, N/mm (as the Fortran).
//   PROPS 1-23 (props[0..22]): E1 E2 E3 nu12 nu13 nu23 G12 G13 G23 [MPa], XT XC YT YC SL
//     [MPa] (strengths: fibre tension, fibre compression, transverse tension, transverse
//     compression, in-plane shear), G1+ G1- G2+ G2- G6 [N/mm] (fracture energies),
//     alpha0 [deg] (fracture plane angle in pure transverse compression), eta [s]
//     (viscosity, 0 = none), dmax (damage cap, <= 0 means 0.999), l_override [mm] (crack
//     band length, 0 = characteristic length of the element).
//   SDV (31 per point; sv[k] = SDV k+1):
//      1 r1+   2 r1-   3 r2+   4 r2-     damage thresholds (>= 1 once loaded)
//      5 d1    6 d2    7 d3    8 d6      active damage variables (unilateral)
//      9 d1+  10 d1-  11 d2+  12 d2-     damage of each mode
//     13 phi1+  14 phi1-  15 phi2        loading functions (phi2: current value)
//     16 alpha [deg]  17 psi [deg]       matrix fracture plane, kink plane
//     18 W                               total work per unit volume [MPa]
//     19 W - sigma:eps/2                 dissipated energy per unit volume [MPa]
//     20 l [mm]                          crack band length used
//     21 snap-back flag: units digit 1 when the crack band length of a mode exceeds its
//        snap-back limit; increased by 10 in every call when the kinking equation has no
//        solution (as the Fortran)
//     22 phiC [deg]  23 phi0 [deg]       misalignment at failure, initial misalignment
//     24 fibre failure status (1 when d1 >= 0.99)
//     25-30 total strain at the end of the increment (ccfcore order, engineering shear)
//     31 deletion flag: 1 active, 0 once SDV 24 >= 0.5 (*DEPVAR, DELETE=31 in Abaqus)
//
// Device use: about 6.2 kB of CCF3DProps, read-only and the same for all points, so
// fex_cuda_mats.cuh keeps it in __constant__ memory (inside fex::Mats); 112 registers per thread
// on sm_80 (ptxas -v, test/ccf3d_nvcc_test.cu). Verified bit-identical to the gfortran
// VUMAT on the 28 verification strain paths of the project (tests/test_ccf3d_cuh.py,
// verif/ccf3d_cuh_check.py).
// =======================================================================================
#ifndef FEX_CCF3D_CUH
#define FEX_CCF3D_CUH

#include <math.h>

#ifdef __CUDACC__
#define FEX_HD __host__ __device__
#else
#define FEX_HD
#endif

#ifndef FEX_ACC_T
#define FEX_ACC_T double    // FEX_KEEP (state variable storage, see fex_core.h)
#endif

#define CCF3D_NGRID 182   // plane-search grid k = -1..180 (index k + 1)

// Constants of one ccf3d material, built from PROPS by ccf3d_init.
//   e1 .. dmax, lovr     PROPS 1-23 (a0 in radians; dmax replaced by 0.999 when <= 0)
//   pi, h                pi and the search step h = 1 deg in radians
//   etat, stt, etal      friction coefficients eta_T, eta_L and transverse shear strength
//                        S_T [MPa] from YC and alpha0
//   phic, phi0           misalignment angle at failure and initial misalignment [rad]
//   sp, cp, cc_ss        sin phic, cos phic, cos^2 phic - sin^2 phic
//   sl2                  SL^2
//   m11 m22 m33          1/E1, 1/E2, 1/E3 (compliance diagonal)
//   c12 c13 c23          -nu12/E1, -nu13/E1, -nu23/E2 (Poisson terms, scaled by 1 - d in
//                        the effective stress: m12 = c12 q2, m21 = c12 q1, ...)
//   isnap_add            10 when the kinking equation has no solution, else 0 (added to
//                        SDV 21 in every call)
//   bound_ok             1 when eta_T >= 0 and eta_L >= 0 (the phi2 bound of ccf3d_core holds)
//   c2a s2a ca sa        cos 2a, sin 2a, cos a, sin a of the grid angles a = k h,
//                        k = -1..180 at index k + 1 (k = -1 and 180 serve the parabolic
//                        refinement next to the ends of the grid)
//   a0c2 a0s2 a0c a0s    the same for alpha0
struct CCF3DProps {
    double e1, e2, e3, v12, v13, v23, g12, g13, g23, xt, xc, yt, yc, sl;
    double gf1p, gf1m, gf2p, gf2m, gf6, a0, eta, dmax, lovr;
    double pi, h, etat, stt, etal, phic, phi0, sp, cp, cc_ss, sl2;
    double m11, m22, m33, c12, c13, c23;   // effstr: m12 = c12 q2, m21 = c12 q1, ...
    int isnap_add, bound_ok;
    // trig of the grid angles k*h and of alpha0: cos 2a, sin 2a, cos a, sin a
    double c2a[CCF3D_NGRID], s2a[CCF3D_NGRID], ca[CCF3D_NGRID], sa[CCF3D_NGRID];
    double a0c2, a0s2, a0c, a0s;
};

// ccf3d_init: constants and trig tables of a material from its PROPS (the PROPS-only part
// of the Fortran ccfcore).
//
// Parameters:
//   props  (23,) PROPS 1-23 (see the file header)
//   p      out, the material constants
// Notes:
//   Friction and transverse shear strength [P, Eqs. (136)-(138)]:
//     eta_T = -1/tan(2 alpha0),  S_T = YC cos alpha0 (sin alpha0 + cos alpha0 / tan 2 alpha0),
//     eta_L = eta_T SL / S_T.
//   Misalignment angle at failure [M, Eq. (12)] = [P, Eq. (141)], with t = SL/XC + eta_L:
//     phiC = atan((1 - sqrt(1 - 4 t SL/XC)) / (2 t)); a negative discriminant is set to 0
//     and flagged (isnap_add = 10).
//   Initial misalignment, linear shear law [P, Eqs. (143)-(144)]: phi0 = phiC - phiC XC/G12.
// References:
//   [M] P. Maimi, P. P. Camanho, J. A. Mayugo, C. G. Davila, A thermodynamically consistent
//   damage model for advanced composites, NASA/TM-2006-214282, NASA Langley Research
//   Center, 2006.
//   [P] S. T. Pinho, C. G. Davila, P. P. Camanho, L. Iannucci, P. Robinson, Failure models
//   and criteria for FRP under in-plane or three-dimensional stress states including shear
//   non-linearity, NASA/TM-2005-213530, NASA Langley Research Center, 2005.
FEX_HD inline void ccf3d_init(const double props[23], CCF3DProps& p)
{
    p.e1 = props[0]; p.e2 = props[1]; p.e3 = props[2];
    p.v12 = props[3]; p.v13 = props[4]; p.v23 = props[5];
    p.g12 = props[6]; p.g13 = props[7]; p.g23 = props[8];
    p.xt = props[9]; p.xc = props[10]; p.yt = props[11]; p.yc = props[12];
    p.sl = props[13];
    p.gf1p = props[14]; p.gf1m = props[15]; p.gf2p = props[16]; p.gf2m = props[17];
    p.gf6 = props[18];
    double pi = 4.0*atan(1.0);
    p.pi = pi;
    double a0 = props[19]*pi/180.0;
    p.a0 = a0;
    p.eta = props[20];
    p.dmax = props[21];
    if (p.dmax <= 0.0) p.dmax = 0.999;
    p.lovr = props[22];
    p.etat = -1.0/tan(2.0*a0);
    p.stt = p.yc*cos(a0)*(sin(a0) + cos(a0)/tan(2.0*a0));
    p.etal = p.etat*p.sl/p.stt;
    double tmp = p.sl/p.xc + p.etal;
    double disc = 1.0 - 4.0*tmp*p.sl/p.xc;
    p.isnap_add = 0;
    if (disc < 0.0) { disc = 0.0; p.isnap_add = 10; }
    p.phic = atan((1.0 - sqrt(disc))/(2.0*tmp));
    p.phi0 = p.phic - p.phic*p.xc/p.g12;
    p.sp = sin(p.phic);
    p.cp = cos(p.phic);
    p.cc_ss = p.cp*p.cp - p.sp*p.sp;
    p.sl2 = p.sl*p.sl;
    p.bound_ok = (p.etat >= 0.0 && p.etal >= 0.0) ? 1 : 0;
    p.m11 = 1.0/p.e1; p.m22 = 1.0/p.e2; p.m33 = 1.0/p.e3;
    p.c12 = -p.v12/p.e1; p.c13 = -p.v13/p.e1; p.c23 = -p.v23/p.e2;
    p.h = pi/180.0;
    for (int k = -1; k <= 180; ++k) {
        double a = (double)k*p.h;
        p.c2a[k + 1] = cos(2.0*a); p.s2a[k + 1] = sin(2.0*a);
        p.ca[k + 1] = cos(a);      p.sa[k + 1] = sin(a);
    }
    p.a0c2 = cos(2.0*a0); p.a0s2 = sin(2.0*a0); p.a0c = cos(a0); p.a0s = sin(a0);
}

// ccf3d_plane: matrix loading function on one potential fracture plane (Fortran subroutine
// plane, with the trig of the plane angle alpha given).
//
// Parameters:
//   p               material constants
//   st              (6,) effective stress, ccfcore order [MPa]
//   c2, s2, c1, s1  cos 2 alpha, sin 2 alpha, cos alpha, sin alpha
//   sn              out, normal traction on the plane [MPa]
// Returns:
//   phi2 on the plane (>= 0; failure at 1)
// Notes:
//   Tractions on the plane at angle alpha about the fibre axis: sn, transverse tT and
//   longitudinal tL. Tension (sn >= 0): phi = sqrt((sn/YT)^2 + (tT/S_T)^2 + (tL/SL)^2).
//   Compression: with theta = atan2(|tL|, |tT|), the friction-reduced shears
//   tTe = max(0, |tT| + eta_T sn cos theta), tLe = max(0, |tL| + eta_L sn sin theta) and
//   phi = sqrt((tTe/S_T)^2 + (tLe/SL)^2) [P, Eq. (139) corrected, cf. Eq. (152)].
// References:
//   [P] (see ccf3d_init).
FEX_HD inline double ccf3d_plane(const CCF3DProps& p, const double st[6], double c2, double s2,
                                 double c1, double s1, double& sn)
{
    sn = 0.5*(st[1] + st[2]) + 0.5*(st[1] - st[2])*c2 + st[5]*s2;
    double tt = -(0.5*(st[1] - st[2])*s2) + st[5]*c2;
    double tl = st[3]*c1 + st[4]*s1;
    double f;
    if (sn >= 0.0) {
        double x = sn/p.yt, y = tt/p.stt, z = tl/p.sl;
        f = sqrt(x*x + y*y + z*z);
    } else {
        double th = atan2(fabs(tl), fabs(tt));
        double tte = fmax(0.0, fabs(tt) + p.etat*sn*cos(th));
        double tle = fmax(0.0, fabs(tl) + p.etal*sn*sin(th));
        double x = tte/p.stt, y = tle/p.sl;
        f = sqrt(x*x + y*y);
    }
    return f;
}

// ccf3d_plane_a: ccf3d_plane at the angle a [rad] (trig computed here). Returns phi2 and
// sets sn as ccf3d_plane.
// Notes:
//   The search calls ccf3d_plane with tabulated cosines and sines; this form serves the angles
//   between the table entries.
// References:
//   [P] (see ccf3d_init).
FEX_HD inline double ccf3d_plane_a(const CCF3DProps& p, const double st[6], double a, double& sn)
{
    return ccf3d_plane(p, st, cos(2.0*a), sin(2.0*a), cos(a), sin(a), sn);
}

// ccf3d_matphi: matrix loading function, maximum of ccf3d_plane over the fracture planes
// (Fortran subroutine matphi).
//
// Parameters:
//   p    material constants
//   st   (6,) effective stress, ccfcore order [MPa]
//   f    out, phi2 = max over alpha of the plane function
//   alp  out, the maximising angle alpha in [0, pi) [rad]
//   sn   out, normal traction on that plane [MPa]
// Notes:
//   Grid search over alpha = k h, k = 0..179 (h = 1 deg, tabulated trig; the first maximum
//   wins ties), parabolic refinement through the best grid angle and its two neighbours
//   (accepted only when it raises phi2), then alpha0 is always tested; alpha is wrapped to
//   [0, pi). [P, Eq. (139) corrected, cf. Eq. (152)].
// References:
//   [P] (see ccf3d_init).
FEX_HD inline void ccf3d_matphi(const CCF3DProps& p, const double st[6], double& f,
                                double& alp, double& sn)
{
    f = -1.0;
    int kb = 0;
    alp = 0.0;
    sn = 0.0;
    for (int k = 0; k < 180; ++k) {
        double sna;
        double fa = ccf3d_plane(p, st, p.c2a[k + 1], p.s2a[k + 1], p.ca[k + 1], p.sa[k + 1], sna);
        if (fa > f) { f = fa; alp = (double)k*p.h; sn = sna; kb = k; }
    }
    // neighbours kb - 1 and kb + 1 of the best grid angle (table indices kb and kb + 2)
    double sna, fb, snb;
    double fm = ccf3d_plane(p, st, p.c2a[kb], p.s2a[kb], p.ca[kb], p.sa[kb], sna);
    double fp = ccf3d_plane(p, st, p.c2a[kb + 2], p.s2a[kb + 2], p.ca[kb + 2], p.sa[kb + 2], sna);
    double den = fm - 2.0*f + fp;
    if (den < 0.0) {
        double da = 0.5*(fm - fp)/den*p.h;
        fb = ccf3d_plane_a(p, st, alp + da, snb);
        if (fb > f) { f = fb; alp = alp + da; sn = snb; }
    }
    fb = ccf3d_plane(p, st, p.a0c2, p.a0s2, p.a0c, p.a0s, snb);
    if (fb > f) { f = fb; alp = p.a0; sn = snb; }
    if (alp < 0.0) alp = alp + p.pi;
    if (alp >= p.pi) alp = alp - p.pi;
}

// ccf3d_rvisc: damage threshold update (Fortran function rvisc).
//
// Parameters:
//   rold  threshold at the start of the increment (>= 1)
//   phi   loading function at the end of the increment
//   eta   viscosity [s] (0: rate independent)
//   dt    time increment [s]
// Returns:
//   r = rold if phi <= rold; otherwise phi (eta = 0) or (eta rold + dt phi)/(eta + dt)
// Notes:
//   Backward-Euler form of the Duvaut-Lions type regularisation of the threshold
//   [M, Eq. (44)].
// References:
//   [M] (see ccf3d_init).
FEX_HD inline double ccf3d_rvisc(double rold, double phi, double eta, double dt)
{
    double r = rold;
    if (phi > rold) r = (eta > 0.0) ? (eta*rold + dt*phi)/(eta + dt) : phi;
    return r;
}

// ccf3d_dlaw: exponential damage law (Fortran function dlaw).
//
// Parameters:
//   r     threshold
//   a     crack-band parameter A of the mode (ccf3d_aparm)
//   dmax  damage cap
// Returns:
//   d = min(1 - exp(A (1 - r)) / r, dmax) for r > 1, else 0 (the exponent is bounded
//   below by -700) [M, Eq. (33)].
// References:
//   [M] (see ccf3d_init).
// Notes: d grows from 0 at r = 1 towards 1; A sets the slope of the softening branch.
FEX_HD inline double ccf3d_dlaw(double r, double a, double dmax)
{
    double d = 0.0;
    if (r > 1.0) {
        double arg = fmax(a*(1.0 - r), -700.0);
        d = fmin(1.0 - exp(arg)/r, dmax);
    }
    return d;
}

// ccf3d_aparm: crack-band parameter of one mode (Fortran function aparm).
//
// Parameters:
//   x      strength of the mode [MPa]
//   e      modulus of the mode [MPa]
//   g      fracture energy of the mode [N/mm]
//   el     crack band length l [mm]
//   isnap  snap-back flag, in/out: its units digit is set to 1 at the first mode whose
//          length exceeds the snap-back limit
// Returns:
//   A = 2 l X^2 / (2 E G - l X^2), which dissipates G per unit crack area over the band l;
//   1e6 (immediate softening) when l >= 2 E G / X^2 (snap-back) [M, Eqs. (38)-(40)].
// References:
//   [M] (see ccf3d_init).
// Notes: A grows with the band length l, so that the dissipated energy does not depend on the mesh.
FEX_HD inline double ccf3d_aparm(double x, double e, double g, double el, int& isnap)
{
    double den = 2.0*e*g - el*x*x;
    if (den <= 0.0) {
        if (isnap % 10 == 0) isnap = isnap + 1;
        return 1.0e6;
    }
    return 2.0*el*x*x/den;
}

// ccf3d_core: one strain-driven update of the material point (Fortran subroutine ccfcore,
// afix = -1, explicit in the damage variables).
//
// Parameters:
//   p       material constants
//   e0      (6,) total strain at the start of the increment, ccfcore order, engineering
//           shear
//   de      (6,) strain increment, same order
//   s0      (6,) stress at the start of the increment [MPa] (energy bookkeeping only)
//   sv      (24,) SDV 1-24, in/out (meaning in the file header)
//   dt      time increment [s]
//   celent  characteristic length of the element [mm] (replaced by l_override when > 0)
//   sig     out, (6,) stress at the end of the increment [MPa]
//   slot    (9,) plane-search slot of the point (CUDA build, fex_cuda_ks.cu): de (0-5), and
//           phi2, alpha, sn of the search (6-8)
//   MODE    plane search in a separate pass (CUDA build; the arithmetic is that of MODE 0):
//           0  normal call
//           1  probe: effective stress and plane bound only; when the bound fails, de goes to
//              slot[0..5]; nothing else is written
//           3  search: the call of MODE 0 up to the plane search, whose result goes to
//              slot[6..8]; nothing else is written
//           2  as 0, with the search result read from slot[6..8] when slot is not null (else
//              searched here)
// Returns:
//   MODE 1, 2: whether the plane bound failed (the point needs the search); MODE 3: whether
//   the search was done; MODE 0: false
// Notes:
//   With eps = e0 + de:
//   1. Effective stress shat = D^-1 sigma, solving (Sdiag + Soff D) shat = eps for the
//      normal block with D = diag(1 - d1, 1 - d2, 1 - d3) of the start of the increment
//      (q_i = 1 - d_i, d_i clamped to [0, 0.999999]) in the Poisson coupling only; shear
//      shat = G gamma.
//   2. Loading functions. Fibre tension phi1+ = max(0, shat11/XT). Fibre kinking phi1-
//      (shat11 < 0): kink plane psi [P, Eqs. (145)-(146)] (principal direction of the
//      2-3 block, or the plane of the largest |t12psi| when the block is hydrostatic;
//      frozen at SDV 17 once r1- > 1), stresses rotated into the misalignment frame phiC,
//      phi1- = max(0, |t12m| + eta_L s2m)/SL [M, Eqs. (9), (11)], limited by the
//      shear-dominated branch max(0, (eta_L - 1) shat11/(2 SL)) [M, Eq. (21)]. Matrix
//      phi2: if eta_T, eta_L >= 0 and the Mohr-circle upper bound
//      w = sqrt((max(c + R, 0)/YT)^2 + (R/S_T)^2 + (t12^2 + t13^2)/SL^2) does not exceed
//      min(r2+, r2-), then phi2 = w, alpha = SDV 16 and sn = c (no damage can change);
//      otherwise ccf3d_matphi. phi2 goes to the tension mode when sn >= 0, else to the
//      compression mode.
//   3. Thresholds [M, Eqs. (24), (26)] with ccf3d_rvisc [M, Eq. (44)]:
//      r1- then r1+ = max(r1+, r1-), r2- then r2+ = max(r2+, r2-).
//   4. Damage [M, Eqs. (28), (33)]: d1+-, d2+- from ccf3d_dlaw with the crack-band
//      parameters of XT, XC, YT, YC; shear d6 = min(1 - (1 - d6r)(1 - d1+), dmax) with
//      d6r from r2+ and the SL, G12, G6 parameter. Active variables by the sign of the
//      effective stress (unilateral effect, [M, Eq. (6)]): d1 = d1+ or d1-, d2 and d3 =
//      d2+ or d2- by shat22 and shat33.
//   5. sigma_i = (1 - d_i) shat_i (d6 for the three shears); with d unchanged this equals
//      C(d) eps [M, Eq. (5)].
//   6. Energies: W += (s0 + sigma) . de / 2 (trapezoidal), SDV 19 = W - sigma . eps / 2.
//   The tables of ccf3d_init replace the Fortran recomputation of the PROPS constants.
// References:
//   [M], [P] (see ccf3d_init).
template <int MODE = 0>
FEX_HD inline bool ccf3d_core(const CCF3DProps& p, const double e0[6], const double de[6],
                              const double s0[6], double* sv, double dt, double celent,
                              double sig[6], double* slot = nullptr)
{
    const double pi = p.pi;
    double el = celent;
    if (p.lovr > 0.0) el = p.lovr;
    double eps[6], st[6];
    for (int i = 0; i < 6; ++i) eps[i] = e0[i] + de[i];
    {   // effstr: effective stress st = shat
        double q1 = 1.0 - fmin(fmax(sv[4], 0.0), 0.999999);
        double q2 = 1.0 - fmin(fmax(sv[5], 0.0), 0.999999);
        double q3 = 1.0 - fmin(fmax(sv[6], 0.0), 0.999999);
        double m11 = p.m11, m22 = p.m22, m33 = p.m33;
        double m12 = p.c12*q2, m13 = p.c13*q3, m21 = p.c12*q1;
        double m23 = p.c23*q3, m31 = p.c13*q1, m32 = p.c23*q2;
        double a11 = m22*m33 - m23*m32, a12 = m13*m32 - m12*m33, a13 = m12*m23 - m13*m22;
        double a21 = m23*m31 - m21*m33, a22 = m11*m33 - m13*m31, a23 = m13*m21 - m11*m23;
        double a31 = m21*m32 - m22*m31, a32 = m12*m31 - m11*m32, a33 = m11*m22 - m12*m21;
        double det = m11*a11 + m12*a21 + m13*a31;
        st[0] = a11*eps[0]/det + a12*eps[1]/det + a13*eps[2]/det;
        st[1] = a21*eps[0]/det + a22*eps[1]/det + a23*eps[2]/det;
        st[2] = a31*eps[0]/det + a32*eps[1]/det + a33*eps[2]/det;
        st[3] = p.g12*eps[3];
        st[4] = p.g13*eps[4];
        st[5] = p.g23*eps[5];
    }
    int isnap = (int)(sv[20] + 0.5) + p.isnap_add;
    bool req = false;

    // fibre modes, frozen kink plane (E12)
    int ifpsi = (sv[1] > 1.0) ? 1 : 0;
    double f1p = 0.0, f1m = 0.0, psi = 0.0;
    if (ifpsi == 1) psi = sv[16]*pi/180.0;
    if (MODE != 1) {   // (the probe needs only the matrix bound)
    if (st[0] >= 0.0) {
        f1p = fmax(0.0, st[0]/p.xt);
    } else {   // kinkphi
        if (ifpsi != 1) {
            double x = 0.5*(st[1] - st[2]);
            double rr = sqrt(x*x + st[5]*st[5]);
            double sm = fabs(st[0]) + fabs(st[1]) + fabs(st[2]) + fabs(st[3]) + fabs(st[4])
                        + fabs(st[5]);
            if (rr > 1.0e-6*sm) psi = 0.5*atan2(2.0*st[5], st[1] - st[2]);
            else psi = atan2(st[4], st[3]);
        }
        double s2psi = 0.5*(st[1] + st[2]) + 0.5*(st[1] - st[2])*cos(2.0*psi)
                       + st[5]*sin(2.0*psi);
        double t12psi = fabs(st[3]*cos(psi) + st[4]*sin(psi));
        double sp = p.sp, cp = p.cp;
        double s2m = st[0]*sp*sp + s2psi*cp*cp - 2.0*t12psi*sp*cp;
        double t12m = (s2psi - st[0])*sp*cp + t12psi*p.cc_ss;
        f1m = fmax(0.0, fabs(t12m) + p.etal*s2m)/p.sl;
        f1m = fmin(f1m, fmax(0.0, (p.etal - 1.0)*st[0]/(2.0*p.sl)));
    }
    }

    // matrix: bound of v0.9, else plane search
    double f2, alp, sn;
    {
        double tmp = 0.5*(st[1] + st[2]);
        double x = 0.5*(st[1] - st[2]);
        double disc = sqrt(x*x + st[5]*st[5]);
        double y = fmax(tmp + disc, 0.0)/p.yt, z = disc/p.stt;
        double w = sqrt(y*y + z*z + (st[3]*st[3] + st[4]*st[4])/p.sl2);
        const bool bnd = p.bound_ok && w <= fmin(fmax(1.0, sv[2]), fmax(1.0, sv[3]));
        if (bnd) {
            f2 = w;
            alp = sv[15]*pi/180.0;
            sn = tmp;
        } else if (MODE == 1) {
            for (int i = 0; i < 6; ++i) slot[i] = de[i];
            return true;
        } else if (MODE == 2 && slot) {
            f2 = slot[6]; alp = slot[7]; sn = slot[8];
        } else {
            ccf3d_matphi(p, st, f2, alp, sn);
            if (MODE == 3) {
                slot[6] = f2; slot[7] = alp; slot[8] = sn;
                return true;
            }
        }
        if (MODE == 1 || MODE == 3) return false;
        if (MODE == 2) req = !bnd;
    }
    double f2p = 0.0, f2m = 0.0;
    if (sn >= 0.0) f2p = f2; else f2m = f2;

    // thresholds
    double r1p = fmax(1.0, sv[0]), r1m = fmax(1.0, sv[1]);
    double r2p = fmax(1.0, sv[2]), r2m = fmax(1.0, sv[3]);
    r1m = ccf3d_rvisc(r1m, f1m, p.eta, dt);
    r1p = fmax(ccf3d_rvisc(r1p, f1p, p.eta, dt), r1m);
    r2m = ccf3d_rvisc(r2m, f2m, p.eta, dt);
    r2p = fmax(ccf3d_rvisc(r2p, f2p, p.eta, dt), r2m);

    // crack-band parameters
    double a1p = ccf3d_aparm(p.xt, p.e1, p.gf1p, el, isnap);
    double a1m = ccf3d_aparm(p.xc, p.e1, p.gf1m, el, isnap);
    double a2p = ccf3d_aparm(p.yt, p.e2, p.gf2p, el, isnap);
    double a2m = ccf3d_aparm(p.yc, p.e2, p.gf2m, el, isnap);
    double a6 = ccf3d_aparm(p.sl, p.g12, p.gf6, el, isnap);

    // damage variables, active by the sign of the effective stress
    double d1p = ccf3d_dlaw(r1p, a1p, p.dmax);
    double d1m = ccf3d_dlaw(r1m, a1m, p.dmax);
    double d2p = ccf3d_dlaw(r2p, a2p, p.dmax);
    double d2m = ccf3d_dlaw(r2m, a2m, p.dmax);
    double d6r = ccf3d_dlaw(r2p, a6, p.dmax);
    double d6 = fmin(1.0 - (1.0 - d6r)*(1.0 - d1p), p.dmax);
    double d1 = (st[0] >= 0.0) ? d1p : d1m;
    double d2 = (st[1] >= 0.0) ? d2p : d2m;
    double d3 = (st[2] >= 0.0) ? d2p : d2m;

    // stress sigma = D(d) shat
    sig[0] = (1.0 - d1)*st[0];
    sig[1] = (1.0 - d2)*st[1];
    sig[2] = (1.0 - d3)*st[2];
    sig[3] = (1.0 - d6)*st[3];
    sig[4] = (1.0 - d6)*st[4];
    sig[5] = (1.0 - d6)*st[5];

    // energy bookkeeping: total work W (trapezoidal) and recoverable energy ue
    double w = sv[17];
    for (int i = 0; i < 6; ++i) w = w + 0.5*(s0[i] + sig[i])*de[i];
    double ue = 0.0;
    for (int i = 0; i < 6; ++i) ue = ue + 0.5*sig[i]*eps[i];

    sv[0] = r1p; sv[1] = r1m; sv[2] = r2p; sv[3] = r2m;
    sv[4] = d1; sv[5] = d2; sv[6] = d3; sv[7] = d6;
    sv[8] = d1p; sv[9] = d1m; sv[10] = d2p; sv[11] = d2m;
    sv[12] = f1p; sv[13] = f1m; sv[14] = f2;
    sv[15] = alp*180.0/pi;
    sv[16] = psi*180.0/pi;
    sv[17] = w;
    sv[18] = w - ue;
    sv[19] = el;
    sv[20] = (double)isnap;
    sv[21] = p.phic*180.0/pi;
    sv[22] = p.phi0*180.0/pi;
    sv[23] = (d1 >= 0.99) ? 1.0 : 0.0;
    return req;
}

// ccf3d_vumat: the VUMAT wrapper for stepTime > 0, in ccfcore order (the reordering from
// the VUMAT order and the doubling of the shears are done by the caller, fex_core.h).
//
// Parameters:
//   p        material constants
//   de       (6,) strain increment, ccfcore order 11, 22, 33, 12, 13, 23, engineering shear
//   s0       (6,) stress at the start of the increment, same order [MPa]
//   sv       (31,) SDV 1-31, in/out; the start strain is SDV 25-30
//   dt       time increment [s]
//   charlen  characteristic length of the element [mm]
//   s1       out, (6,) stress at the end of the increment [MPa]
// Notes:
//   Calls ccf3d_core with e0 = SDV 25-30, stores e0 + de in SDV 25-30 and sets the deletion
//   flag SDV 31 = 0 once the fibre failure status SDV 24 >= 0.5 (else 1), as the Fortran
//   VUMAT. The Fortran enerInternNew and enerInelasNew are not formed; the solver takes the
//   dissipated energy density from SDV 19.
#ifdef FEX_REDUCED
// Reduced-precision builds (see fex_core.h): ccf3d_core works on a copy of the state in the
// arithmetic type; the total strain (SDV 25-30) and the work (SDV 18, 19) are accumulated in
// FEX_ACC_T from the increments, as their increments are far below the resolution of fp32.
// Notes:
//   The update is the one described above; only the accumulation of SDV 18, 19 and 25-30
//   differs from the fp64 build.
// References:
//   [M], [P] (see ccf3d_init).
template <int MODE = 0>
FEX_HD inline bool ccf3d_vumat(const CCF3DProps& p, const double de[6], const double s0[6],
                               FEX_ACC_T sv[31], double dt, double charlen, double s1[6],
                               double* slot = nullptr)
{
    double svl[31], e0[6];
    for (int i = 0; i < 31; ++i) svl[i] = sv[i];
    for (int i = 0; i < 6; ++i) e0[i] = svl[24 + i];
    bool req = ccf3d_core<MODE>(p, e0, de, s0, svl, dt, charlen, s1, slot);
    if (MODE == 1 || MODE == 3) return req;
    FEX_ACC_T w = sv[17];
    for (int i = 0; i < 6; ++i) w = w + 0.5*(s0[i] + s1[i])*de[i];
    double ue = 0.0;
    for (int i = 0; i < 6; ++i) ue = ue + 0.5*s1[i]*(e0[i] + de[i]);
    for (int i = 0; i < 24; ++i) sv[i] = svl[i];
    sv[17] = w;
    sv[18] = w - ue;
    for (int i = 0; i < 6; ++i) sv[24 + i] = sv[24 + i] + de[i];
    sv[30] = (svl[23] >= 0.5) ? 0.0 : 1.0;
    return req;
}
#else
// MODE and slot: see ccf3d_core (MODE 1 and 3 write nothing to sv).
// Notes:
//   The update is the one described above.
// References:
//   [M], [P] (see ccf3d_init).
template <int MODE = 0>
FEX_HD inline bool ccf3d_vumat(const CCF3DProps& p, const double de[6], const double s0[6],
                               double sv[31], double dt, double charlen, double s1[6],
                               double* slot = nullptr)
{
    double e0[6];
    for (int i = 0; i < 6; ++i) e0[i] = sv[24 + i];
    bool req = ccf3d_core<MODE>(p, e0, de, s0, sv, dt, charlen, s1, slot);
    if (MODE == 1 || MODE == 3) return req;
    for (int i = 0; i < 6; ++i) sv[24 + i] = e0[i] + de[i];
    sv[30] = (sv[23] >= 0.5) ? 0.0 : 1.0;
    return req;
}
#endif

#endif
