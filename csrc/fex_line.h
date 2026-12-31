// =======================================================================================
// fex_line.h: internal forces of the line elements of the general explicit solver, one element per
// thread, written once for the host (OpenMP) and the device (CUDA).
//
// Contents: the point material of beams and trusses (j2_uniaxial), the two-node truss
// (truss_element, truss_dt), the corotational kinematics, damping and nodal forces of the two-node
// beams (beam_rotations, beam_tilt, beam_frame, beam_finish), the resultant beam Beam (beam_element, beam_dt),
// the integrated beam FibreBeam (fibre_element, fibre_dt), the springs Spring4 and Spring13
// (spring_element, spring_dt) and the node gather (gather_line).
//
// Each routine is a line-by-line port of the vectorised torch reference, which holds the theory and
// the references in its docstrings:
//   crashproof/explicit/truss.py        Truss.forces, _dt
//   crashproof/explicit/beam.py         _BeamKinematics, Beam._section_forces, _dt
//   crashproof/explicit/fibre_beam.py   FibreBeam._section_forces, _dt; j2_uniaxial_shear
//   crashproof/explicit/spring.py       _Law.update, Spring4.forces, Spring13.forces
// The hardening (SolidMat: Johnson-Cook or tabulated, with the temperature term) and the
// Johnson-Cook failure strain are the functions of fex_solid.h. Wrapped by
// crashproof/explicit/fused_line.py; bindings fex_line_cpu.cpp and fex_line_cuda.cpp (CUDA kernels in
// fex_line_k.cu). All arithmetic in fp64.
//
// Flat array conventions (row-major, C-contiguous; ne elements, nn nodes):
//   X0, u, w, fint, mint (nn, 3)    solver node arrays (global axes)
//   conn (ne, 2)  int32;  nlist (nb,), nptr (nb + 1,), nadj (2 ne,): the nb nodes of the block and
//                 the CSR lists of the rows 2 e + a of fe that act on each, in the order of the
//                 index_add_ calls of the torch block
//   fe   (ne, 2, 3) trusses, (ne, 2, 6) beams: nodal forces (and moments), global axes      out
//   dte  (ne,)      element time steps on the geometry of the last evaluation               out
//   the other arrays carry the names and shapes of the attributes of the torch blocks and are
//   updated in place
// =======================================================================================
#pragma once
#include "fex_solid.h"

namespace fexl {

using fexv::SolidMat;
using fexv::cross;
using fexv::dot3;
using fexv::norm3;

constexpr double DT0 = 1e-200;     // increments below: cycle 0 of an initial state, no rates

// Truss settings. area 0 'poisson', 1 'incompressible', 2 'constant'; plastic 1: with hardening M
struct TrussParams {
    int ne, area, plastic;
    double E, nu, G, eps_t, eps_c, cw, b1;     // cw = sqrt(E / rho); b1 of the bulk viscosity
    SolidMat M;
};
struct TrussArrays {
    const int32_t *conn, *nlist, *nptr, *nadj;
    int nb;
    const double *A, *gap, *L0, *tab;
    double *Lold, *area_now, *F, *stress, *epsp, *rate, *eint, *edis, *temp;
    const double* kbv;             // bulk viscosity (line_viscosity.py): b1 sqrt(E rho L0), (ne,); null without
    double *qbv, *evd;             // its force in the last increment and its energy
    bool* active;
    double *fe, *dte;
    const double *X0, *u;
    double* fint;
};

// What the two-node beams share: damping (dm, df), moduli, sE = sqrt(2 E rho), sG = sqrt(2 G rho),
// b1 of the bulk viscosity
struct BeamCommon {
    int ne;
    double E, G, rho, dm, df, sE, sG, b1;
};
struct BeamArrays {
    const int32_t *conn, *nlist, *nptr, *nadj;
    int nb;
    const double *A, *Iyy, *Izz, *Ixx, *L0;
    double *triad, *Lold, *F, *M, *Fd, *Md, *eint, *edis, *edamp, *off;
    bool* active;
    double *fe, *dte;
    const double *X0, *u, *w;
    double *fint, *mint;
    double* gam;     // (ne, 2) shear strains of the section axes (shear_axes 'section'); null: 'chord'
    const double* kbv;   // (ne, 6) bulk viscosity: b1 sqrt(E rho L0) times A Iyy Izz A zc -A yc -A yc zc; null without
    double *qbv, *evd;   // (ne, 3) its N My Mz in the last increment, (ne,) its energy
};

// Beam settings. shear 0 shear factor 5/6, 1 none (Euler-Bernoulli), 2 factors ky, kz in series,
// 3 slenderness compensation scf; fail 1: Johnson-Cook failure strain, parameters fp (jc_fail); secin 1:
// rotary inertia 'section' (time step of the modes)
struct BeamParams {
    BeamCommon c;
    int plastic, twist, shear, icc, fail, rel, secin;
    double ya, hb, hn, eps_max, sig_max, hc, eps_dot0, ky, kz, scf, cw;
    double fp[9];
};
// epsp (ne,); twist (ne,) with twist; damage (ne,) with fail; on (ne, 6) released rotations, with rel
struct BeamState {
    double *epsp, *twist, *damage;
    const double* on;
};

// FibreBeam settings. np points; plastic: with hardening M; integ 1 shear 'integrated', 0 'elastic';
// radial 1 flow 'radial'; twist 1: with the axial strain of finite twist; check 1: points can fail;
// npf: number of failed points that removes the element (0: not used); rad 1 rotary inertia 'radioss'
// (time-step limit); nus section_poisson; kGA, rs: S = kGA / (1 + rs L^2) along y and z; Imc the
// larger bending inertia about the centroid; ys, zs shear centre; sl, st: cw factors of the limit
struct FibreParams {
    BeamCommon c;
    int np, plastic, integ, radial, twist, check, fail, npf, rad;
    double area, J, Jel, nus, ffrac, ys, zs, Imc;
    double bvs;          // 0, or for an offset section the factor of the viscosity in the time step of all modes
    double kGA[2], rs[2];
    double fp[9];
    SolidMat M;
};
// pts (np, 6): y z A ty tz rr (squared radius of the twist strain); m, I, dtc (ne,) mass, inertia and
// factor of the time step; sigf (ne, np, 3), svf (ne, np, 2), alive, temp, damage (ne, np), Fel
// (ne, 2), Mel, twist (ne,)
struct FibreState {
    const double *pts, *tab, *m, *I, *dtc;
    double *sigf, *svf, *temp, *damage, *Fel, *Mel, *twist;
    bool* alive;
};

// j2_uniaxial: backward-Euler return of a point with one normal and two shear stresses.
// Parameters:
//   M, tab  hardening;  s, t2  trial normal stress and trial t1^2 + t2^2;  ep  plastic strain
//   q       rate factor;  E, G  moduli;  radial  radial return instead of the associated flow
//   dti     > 0: the rate factor follows the plastic strain rate dp / dti of the increment itself
//   soft    factor of the flow stress (temperature), used with therm
//   fs, ft, dp, sy  out: factors of the normal and shear stress, plastic strain increment, flow stress
// Notes:
//   s = s_tr / (1 + E r), t = t_tr / (1 + 3 G r), r = dp / sy; s^2 + 3 t^2 = sy(ep + dp)^2 by Newton
//   iterations inside a bracket, relative residual 1e-12. Every point stops at its own convergence;
//   the torch reference iterates until all points of the block have converged.
// References:
//   fibre_beam.py, j2_uniaxial_shear (torch reference).
FEX_HD inline void j2_uniaxial(const SolidMat& M, const double* tab, double s, double t2, double ep, double q,
                               double E, double G, bool radial, double dti, bool therm, double soft, double& fs,
                               double& ft, double& dp, double& sy) {
    if (therm) {
        if (soft < 1e-9) soft = 1e-9;
        q = q * soft;
    } else {
        soft = 1.;
    }
    double H;
    fexv::flow(M, tab, ep, q, sy, H);
    fs = 1.; ft = 1.; dp = 0.;
    const double seq = sqrt(s * s + 3. * t2);
    if (!(seq > sy)) return;
    const double b = 3. * t2;
    if (radial) G = E / 3.;
    double lo = 0., hi = seq / fexv::dmin(E, 3. * G), x = (seq - sy) / fexv::dmax(E, 3. * G), sg = sy;
    for (int it = 0; it < 60; it++) {
        if (dti > 0.) q = fexv::rate_factor(M, x / dti) * soft;
        fexv::flow(M, tab, ep + x, q, sg, H);
        if (dti > 0.) {
            const double h = 1e-6 * x + 1e-300;
            double s1, H1;
            fexv::flow(M, tab, ep + x, fexv::rate_factor(M, (x + h) / dti) * soft, s1, H1);
            H = H + (s1 - sg) / h;
        }
        const double r = x / sg, uu = 1. + E * r, v = 1. + 3. * G * r;
        const double eq = sqrt((s / uu) * (s / uu) + b / (v * v)), f = eq - sg;
        if (fabs(f) <= 1e-12 * sg) break;
        if (f > 0) lo = x; else hi = x;
        const double df = -(s * s * E / (uu * uu * uu) + b * 3. * G / (v * v * v)) / eq * (1. / sg - x * H / (sg * sg)) - H;
        const double xn = x - f / df;
        x = (xn > lo && xn < hi) ? xn : 0.5 * (lo + hi);
    }
    if (dti > 0.) q = fexv::rate_factor(M, x / dti) * soft;
    fexv::flow(M, tab, ep + x, q, sg, H);
    const double r = x / sg;
    fs = 1. / (1. + E * r); ft = 1. / (1. + 3. * G * r); dp = x; sy = sg;
}

// implicit_rate: true if the rate term is solved within the return mapping.
// Notes: plastic strain rate (vp = 1) without a filter; the binding stores nofilt in M.rm.
// References:
//   fibre_beam.py, implicit_rate (torch reference).
FEX_HD inline bool implicit_rate(const SolidMat& M) { return M.c != 0. && M.vp == 1 && M.rm == 1; }

// LMEET: below this fraction of the last length the nodes of an element count as at one place: it keeps its last length and direction. Without
// it a removed element pressed to a point would send NaN to its nodes.
constexpr double LMEET = 1e-12;

// chord: vector d from node 1 to node 2 of element e in the current geometry; returns its length.
// Notes: d = (X0 + u)_2 - (X0 + u)_1.
// References:
//   truss.py, Truss.forces; beam.py, _BeamKinematics._kinematics (torch reference).
FEX_HD inline double chord(const double* X0, const double* u, const int32_t* conn, int e, double* d) {
    const int a = 3 * conn[2 * e], b = 3 * conn[2 * e + 1];
    for (int i = 0; i < 3; i++) d[i] = (X0[b + i] + u[b + i]) - (X0[a + i] + u[a + i]);
    return norm3(d);
}

// truss_step: time step of a truss of length L with the current area.
// Notes: the smaller of L / c and sqrt(A0 L0 L / A) / c, with the factor of the bulk viscosity; infinite for a removed element.
// References:
//   truss.py, Truss._dt, stable_dt_current (torch reference).
FEX_HD inline double truss_step(const TrussParams& P, const TrussArrays& S, int e, double L) {
    const double lim = sqrt(S.A[e] * S.L0[e] * L / S.area_now[e]);
    if (!S.active[e]) return INFINITY;
    const double dt = fexv::dmin(L, lim) / P.cw;
    if (!S.kbv) return dt;
    const double x = P.b1 * fexv::dmax(sqrt(S.area_now[e] / S.A[e]), 1.);
    return dt * (sqrt(1. + x * x) - x);
}

// truss_element: stress update and nodal forces of one truss.
// Parameters:
//   dt, alpha  increment and coefficient of the strain-rate filter
// Notes:
//   Strain increment 2 (L - Lold) / (L + Lold), gap, area rule, uniaxial return with the rate term and
//   the temperature, removal by strain, bulk viscosity, internal energy by the trapezoidal rule. Writes only the state
//   and the rows of fe of element e, and its time step on the new geometry.
// References:
//   truss.py, Truss.forces (torch reference).
FEX_HD inline void truss_element(const TrussParams& P, const TrussArrays& S, int e, double dt, double alpha) {
    double d[3];
    const double Lo = S.Lold[e], Lx = chord(S.X0, S.u, S.conn, e, d), L = Lx < LMEET * Lo ? Lo : Lx, dL = L - Lo;
    double de = 2. * dL / (L + Lo);
    const double Lc = S.L0[e] - S.gap[e];
    const bool has = S.gap[e] > 0, slack = has && L >= Lc;
    if (has) de = slack ? 0. : 2. * (L - fexv::dmin(Lo, Lc)) / (L + Lo);
    if (P.area == 0) S.area_now[e] = S.area_now[e] / ((1. + P.nu * de) * (1. + P.nu * de));
    else if (P.area == 1) S.area_now[e] = S.A[e] * S.L0[e] / L;
    const double an = S.area_now[e];
    double sg = (P.area == 0 ? S.F[e] / an : S.stress[e]) + P.E * de;
    bool act = S.active[e];
    if (P.plastic) {
        const SolidMat& M = P.M;
        const bool cyc0 = dt < DT0, impl = implicit_rate(M) && !cyc0, therm = M.x.therm != 0;
        if (M.c != 0. && M.vp != 1 && !cyc0) S.rate[e] = alpha * fabs(de) / dt + (1. - alpha) * S.rate[e];
        const double q = fexv::rate_factor(M, impl ? 0. : S.rate[e]);
        double fs, ft, dp, sy;
        j2_uniaxial(M, S.tab, sg, 0., S.epsp[e], q, P.E, P.G, false, impl ? dt : 0., therm,
                    therm ? fexv::thermal_factor(M, S.temp[e]) : 1., fs, ft, dp, sy);
        sg = sg * fs;
        if (!act) dp = 0.;
        S.epsp[e] = S.epsp[e] + dp;
        if (M.c != 0. && M.vp == 1 && !cyc0) S.rate[e] = alpha * dp / dt + (1. - alpha) * S.rate[e];
        S.edis[e] = S.edis[e] + sy * dp * an * L;
        if (therm) S.temp[e] = S.temp[e] + M.x.heat * sy * dp;
        act = act && S.epsp[e] < M.eps_max;
    }
    if (slack) sg = 0.;
    else if (has && sg > 0.) sg = 0.;
    const double ev = log(L / S.L0[e]);
    act = act && ev < P.eps_t && -ev < P.eps_c;
    S.active[e] = act;
    S.stress[e] = act ? sg : 0.;
    const double F = S.stress[e] * an;
    S.eint[e] = S.eint[e] + 0.5 * (S.F[e] + F) * dL;
    double Ft = F;
    if (S.kbv) {                                       // bulk viscosity
        const double q = act && dt > DT0 ? S.kbv[e] * sqrt(L) * an * de / dt : 0.;
        const double w = 0.5 * (S.qbv[e] + q) * (0.5 * de * (L + Lo));
        S.qbv[e] = q;
        S.evd[e] = S.evd[e] + w;
        S.eint[e] = S.eint[e] + w;
        Ft = F + q;
    }
    S.F[e] = F;
    S.Lold[e] = L;
    for (int i = 0; i < 3; i++) {
        const double f = Ft / L * d[i];
        S.fe[6 * e + i] = -f;
        S.fe[6 * e + 3 + i] = f;
    }
    S.dte[e] = truss_step(P, S, e, L);
}

// truss_dt: time step of a truss on the current geometry, into dte.
// Notes: see truss_step.
// References:
//   truss.py, Truss.stable_dt_current (torch reference).
FEX_HD inline void truss_dt(const TrussParams& P, const TrussArrays& S, int e) {
    double d[3];
    S.dte[e] = truss_step(P, S, e, chord(S.X0, S.u, S.conn, e, d));
}

// ---------------------------------------------------------------------------------------
// two-node beams: shared kinematics
// ---------------------------------------------------------------------------------------
// qmul: product r = p q of quaternions (w, x, y, z).
// Notes: r may not alias p or q.
// References:
//   beam.py, _qmul (torch reference).
FEX_HD inline void qmul(const double* p, const double* q, double* r) {
    double c[3];
    cross(p + 1, q + 1, c);
    r[0] = p[0] * q[0] - dot3(p + 1, q + 1);
    for (int i = 0; i < 3; i++) r[1 + i] = p[0] * q[1 + i] + q[0] * p[1 + i] + c[i];
}

// quat_of: unit quaternion q of the rotation vector th.
// Notes: series of sin(t / 2) / t for angles t up to 1e-8.
// References:
//   beam.py, _quat (torch reference).
FEX_HD inline void quat_of(const double* th, double* q) {
    const double t = norm3(th), h = 0.5 * t;
    const double sc = t > 1e-8 ? sin(h) / t : 0.5 - t * t / 48.;
    q[0] = cos(h);
    for (int i = 0; i < 3; i++) q[1 + i] = sc * th[i];
}

// rotvec: rotation vector r of the unit quaternion q, angle in [0, pi].
// Notes: 2 atan2(|v|, w) / |v| times v, the sign of q chosen for w >= 0.
// References:
//   beam.py, _rotvec (torch reference).
FEX_HD inline void rotvec(const double* q, double* r) {
    const double sgn = q[0] < 0 ? -1. : 1., w = q[0] * sgn;
    const double v[3] = {q[1] * sgn, q[2] * sgn, q[3] * sgn};
    const double n = norm3(v), ang = 2. * atan2(n, w);
    const double f = n > 1e-12 ? ang / n : 2. / fexv::dmax(w, 1e-300);
    for (int i = 0; i < 3; i++) r[i] = f * v[i];
}

// beam_rotations: length, new axis, swing and the end rotations relative to it.
// Parameters:
//   e1  out, unit vector along the chord;  qs  out, quaternion of the swing from the old axis to e1
//   rl  out, rotation increments of the ends relative to the swing, components on the old axes
// Notes:
//   Returns the current length. The swing is the smallest rotation between the two axes; r_a is the
//   rotation vector of R_s^T exp(w_a dt).
// References:
//   beam.py, _BeamKinematics._kinematics (torch reference); Notes of Beam for the literature.
FEX_HD inline double beam_rotations(const BeamArrays& S, int e, double dt, double* e1, double* qs, double rl[2][3]) {
    double d[3], k[3];
    const double* Q = S.triad + 9 * e;
    double L = chord(S.X0, S.u, S.conn, e, d);
    if (L < LMEET * S.Lold[e]) {                        // the nodes meet
        L = S.Lold[e];
        for (int i = 0; i < 3; i++) d[i] = L * Q[i];
    }
    for (int i = 0; i < 3; i++) e1[i] = d[i] / L;
    cross(Q, e1, k);
    const double cs = dot3(Q, e1), qw = fexv::dmax(sqrt(0.5 * (1. + cs)), 1e-150);
    qs[0] = qw;
    for (int i = 0; i < 3; i++) qs[1 + i] = k[i] / (2. * qw);
    const double qc[4] = {qs[0], -qs[1], -qs[2], -qs[3]};
    for (int a = 0; a < 2; a++) {
        const double* w = S.w + 3 * S.conn[2 * e + a];
        const double th[3] = {w[0] * dt, w[1] * dt, w[2] * dt};
        double qa[4], qr[4], r[3];
        quat_of(th, qa);
        qmul(qc, qa, qr);
        rotvec(qr, r);
        for (int i = 0; i < 3; i++) rl[a][i] = dot3(Q + 3 * i, r);
    }
    return L;
}

// beam_tilt: axes of the line of the nodes (rows of R) on the section axes, for the shear strains gm = (gy, gz).
// Notes:
//   Returns the cosine c between the section normal and the line; c^2 not below 1e-4.
// References:
//   beam.py, _BeamKinematics._tilt, _cos (torch reference).
FEX_HD inline double beam_tilt(const double* gm, double R[3][3]) {
    const double a = gm[0], b = gm[1], c = sqrt(fexv::dmax(1. - (a * a + b * b), 1e-4)), q = 1. / (1. + c);
    R[0][0] = c;  R[0][1] = a;               R[0][2] = b;
    R[1][0] = -a; R[1][1] = 1. - a * a * q;  R[1][2] = -a * b * q;
    R[2][0] = -b; R[2][1] = -a * b * q;      R[2][2] = 1. - b * b * q;
    return c;
}

// turn_x: components y, z of the vector v on the axes turned by the angle a about x (c = cos a, s = sin a).
// Notes: v is replaced.
// References:
//   beam.py, _BeamKinematics._turned (torch reference).
FEX_HD inline void turn_x(double c, double s, double* v) {
    const double y = v[1], z = v[2];
    v[1] = c * y + s * z;
    v[2] = c * z - s * y;
}

// beam_frame: new axes of element e, and its deformation increments g = (de, dgy, dgz, dkx, dky, dkz).
// Parameters:
//   rl  rotation increments of the ends (beam_rotations), on the axes at the start of the increment
// Notes:
//   The old y axis is carried by the swing, turned about e1 by the mean twist al of the two ends and made
//   orthonormal. The strain increment is ln(L / Lold). The others are those at the middle of the increment: on the
//   axes turned by al / 2, with the mean length Lm, which is returned; with gam on the section axes with the tilt there. Writes triad and Lold.
// References:
//   beam.py, _BeamKinematics._kinematics, _increments, _orthonormal (torch reference).
FEX_HD inline double beam_frame(const BeamArrays& S, int e, double L, const double* e1, const double* qs,
                                const double rl[2][3], double* g) {
    double* Q = S.triad + 9 * e;
    double t[3], c[3], e2[3], e3[3];
    cross(qs + 1, Q + 3, t);
    for (int i = 0; i < 3; i++) t[i] = 2. * t[i];
    cross(qs + 1, t, c);
    for (int i = 0; i < 3; i++) e2[i] = Q[3 + i] + qs[0] * t[i] + c[i];
    cross(e1, e2, e3);
    const double al = 0.5 * (rl[0][0] + rl[1][0]), ca = cos(al), sa = sin(al);
    for (int i = 0; i < 3; i++) e2[i] = ca * e2[i] + sa * e3[i];
    const double p = dot3(e2, e1);
    for (int i = 0; i < 3; i++) e2[i] = e2[i] - p * e1[i];
    const double n = norm3(e2);
    for (int i = 0; i < 3; i++) e2[i] = e2[i] / n;
    cross(e1, e2, e3);
    for (int i = 0; i < 3; i++) { Q[i] = e1[i]; Q[3 + i] = e2[i]; Q[6 + i] = e3[i]; }
    const double Lm = 0.5 * (L + S.Lold[e]), ch = cos(0.5 * al), sh = sin(0.5 * al);
    double m[3], d[3];
    for (int i = 0; i < 3; i++) { m[i] = 0.5 * (rl[0][i] + rl[1][i]); d[i] = rl[1][i] - rl[0][i]; }
    g[0] = log1p((L - S.Lold[e]) / S.Lold[e]);
    if (S.gam) {
        const double* gm = S.gam + 2 * e;
        double R[3][3], q[3];
        const double c0 = beam_tilt(gm, R);
        for (int j = 0; j < 3; j++) q[j] = R[0][j] * m[0] + R[1][j] * m[1] + R[2][j] * m[2];
        const double gh[2] = {gm[0] + 0.5 * (gm[1] * q[0] - c0 * q[2]), gm[1] + 0.5 * (c0 * q[1] - gm[0] * q[0])};
        const double cs = beam_tilt(gh, R);
        turn_x(ch, sh, m);
        turn_x(ch, sh, d);
        for (int j = 0; j < 3; j++) q[j] = R[0][j] * m[0] + R[1][j] * m[1] + R[2][j] * m[2];
        g[1] = gh[1] * q[0] - cs * q[2];
        g[2] = cs * q[1] - gh[0] * q[0];
        for (int j = 0; j < 3; j++) g[3 + j] = (R[0][j] * d[0] + R[1][j] * d[1] + R[2][j] * d[2]) / Lm;
    } else {
        turn_x(ch, sh, m);
        turn_x(ch, sh, d);
        g[1] = -m[2];
        g[2] = m[1];
        for (int i = 0; i < 3; i++) g[3 + i] = d[i] / Lm;
    }
    S.Lold[e] = L;
    return Lm;
}

// beam_shear_strain: shear strains gam at the end of the increment, and the work of the shears in the stretch.
// Parameters:
//   Lm  mean length;  V0, V1  shear forces (y, z) at the start and the end of the increment;  g  deformation increments (beam_frame)
// Notes:
//   Adds Lm de (V0 + V1) / 2 (gam + dg / 2) to eint of an element that carries forces, then dg to gam.
// References:
//   beam.py, _BeamKinematics._advance (torch reference).
FEX_HD inline void beam_shear_strain(const BeamArrays& S, int e, double Lm, const double* V0, const double* V1,
                                     const double* g, bool act) {
    double *gm = S.gam + 2 * e, w = 0.;
    for (int i = 0; i < 2; i++) {
        w = w + (V0[i] + V1[i]) * (gm[i] + 0.5 * g[1 + i]);
        gm[i] = gm[i] + g[1 + i];
    }
    if (act) S.eint[e] = S.eint[e] + 0.5 * Lm * g[0] * w;
}

// beam_viscosity: bulk viscosity of element e: adds its axial force and bending moments to Ft, Mt.
// Parameters:
//   L, Lm  length at the end and at the middle of the increment;  g  deformation increments (beam_frame)
//   act  the element carries forces
// Notes:
//   Viscous stress b1 rho c L times the axial strain rate, with the initial section. Books the
//   work, with the mean of the forces of both ends of the increment, in evd and eint. Nothing in cycle 0.
// References:
//   line_viscosity.py, section_forces, book (torch reference).
FEX_HD inline void beam_viscosity(const BeamArrays& S, int e, double dt, double L, double Lm, const double* g, bool act,
                                  double* Ft, double* Mt) {
    const double *k = S.kbv + 6 * e, r = act && dt > DT0 ? sqrt(L) / dt * S.off[e] : 0., x = g[0], y = g[4], z = g[5];
    const double n[3] = {(k[0] * x + k[3] * y + k[4] * z) * r, (k[3] * x + k[1] * y + k[5] * z) * r,
                         (k[4] * x + k[5] * y + k[2] * z) * r};
    double* q = S.qbv + 3 * e;
    const double w = Lm * (0.5 * (q[0] + n[0]) * x + 0.5 * (q[1] + n[1]) * y + 0.5 * (q[2] + n[2]) * z);
    for (int i = 0; i < 3; i++) q[i] = n[i];
    S.evd[e] = S.evd[e] + w;
    S.eint[e] = S.eint[e] + w;
    if (act) { Ft[0] += n[0]; Mt[1] += n[1]; Mt[2] += n[2]; }
}

// beam_finish: damping forces, their work, and the nodal forces and moments of element e.
// Parameters:
//   L, Lm  length at the end and at the middle of the increment;  g  deformation increments (beam_frame)
//   act  the element carries forces
// Notes:
//   No damping in cycle 0 (dt below 1e-200). Nodal forces: gradient of the internal power, turned to
//   the global axes with the new triad. With gam: normal force along the line of the nodes, shear forces and
//   moments on the section axes at the end of the increment.
// References:
//   beam.py, _BeamKinematics._damping, _damp_and_assemble, _assemble_tilted (torch reference).
FEX_HD inline void beam_finish(const BeamCommon& C, const BeamArrays& S, int e, double dt, double L, double Lm,
                               const double* g, bool act) {
    const double* Q = S.triad + 9 * e;
    double *F = S.F + 3 * e, *M = S.M + 3 * e, *Fd = S.Fd + 3 * e, *Md = S.Md + 3 * e;
    const double on = act && dt > DT0 ? S.off[e] : 0., dtd = fexv::dmax(dt, DT0);
    const double cf = S.A[e] * L * C.sE / dtd * on, cm = L * on;
    Fd[0] = C.dm * g[0] * cf;
    Fd[1] = C.df * g[1] * cf;
    Fd[2] = C.df * g[2] * cf;
    Md[0] = C.df / dtd * (g[3] * S.Ixx[e] * C.sG) * cm;
    Md[1] = C.df / dtd * (g[4] * S.Iyy[e] * C.sE) * cm;
    Md[2] = C.df / dtd * (g[5] * S.Izz[e] * C.sE) * cm;
    S.edamp[e] = S.edamp[e] + L * (dot3(Fd, g) + dot3(Md, g + 3));
    const double h = 0.5 * L;
    double Ft[3], Mt[3];
    for (int i = 0; i < 3; i++) { Ft[i] = act ? F[i] + Fd[i] : 0.; Mt[i] = act ? M[i] + Md[i] : 0.; }
    if (S.kbv) beam_viscosity(S, e, dt, L, Lm, g, act, Ft, Mt);
    double* fe = S.fe + 12 * e;
    if (S.gam) {
        const double* gm = S.gam + 2 * e;
        double R[3][3], A[9];
        const double cs = beam_tilt(gm, R), hc = h * cs;
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 3; k++) A[3 * j + k] = R[0][j] * Q[k] + R[1][j] * Q[3 + k] + R[2][j] * Q[6 + k];
        const double f2[3] = {Ft[0] * cs, Ft[0] * gm[0] + Ft[1], Ft[0] * gm[1] + Ft[2]};
        const double s[3] = {h * (gm[1] * Ft[1] - gm[0] * Ft[2]), hc * Ft[2], -hc * Ft[1]};
        for (int i = 0; i < 3; i++) {
            const double f = A[i] * f2[0] + A[3 + i] * f2[1] + A[6 + i] * f2[2];
            fe[i] = -f;
            fe[6 + i] = f;
            fe[3 + i] = A[i] * (s[0] - Mt[0]) + A[3 + i] * (s[1] - Mt[1]) + A[6 + i] * (s[2] - Mt[2]);
            fe[9 + i] = A[i] * (s[0] + Mt[0]) + A[3 + i] * (s[1] + Mt[1]) + A[6 + i] * (s[2] + Mt[2]);
        }
        return;
    }
    const double m1[3] = {-Mt[0], -Mt[1] + h * Ft[2], -Mt[2] - h * Ft[1]};
    const double m2[3] = {Mt[0], Mt[1] + h * Ft[2], Mt[2] - h * Ft[1]};
    for (int i = 0; i < 3; i++) {
        const double f = Q[i] * Ft[0] + Q[3 + i] * Ft[1] + Q[6 + i] * Ft[2];
        fe[i] = -f;
        fe[6 + i] = f;
        fe[3 + i] = Q[i] * m1[0] + Q[3 + i] * m1[1] + Q[6 + i] * m1[2];
        fe[9 + i] = Q[i] * m2[0] + Q[3 + i] * m2[1] + Q[6 + i] * m2[2];
    }
}

// ---------------------------------------------------------------------------------------
// Beam: resultant beam
// ---------------------------------------------------------------------------------------
// beam_shear: stiffness Sy, Sz of the shears along z and y at length L.
// Notes: series combination of shear and bending, or the slenderness compensation of Abaqus.
// References:
//   beam.py, Beam._shear_stiffness (torch reference).
FEX_HD inline void beam_shear(const BeamParams& P, const BeamArrays& S, int e, double L, double& Sy, double& Sz) {
    const double A = S.A[e], S12 = 12. * P.c.E / (L * L);
    Sy = S12 * S.Iyy[e];
    Sz = S12 * S.Izz[e];
    if (P.shear == 1) return;
    const double ky = (P.shear == 0 ? 5. / 6. : P.ky) * P.c.G * A, kz = (P.shear == 0 ? 5. / 6. : P.kz) * P.c.G * A;
    if (P.shear == 3) {
        const double r = P.scf * A * L * L / 12.;
        Sy = kz / (1. + r / S.Iyy[e]);
        Sz = ky / (1. + r / S.Izz[e]);
    } else {
        Sy = kz * Sy / (kz + Sy);
        Sz = ky * Sz / (ky + Sz);
    }
}

// mode_step: stable increment of a mode with the squared frequency w2 and the damping factor c.
// Notes:
//   2 (sqrt(1 + xi^2) - xi) / w with xi = c w / 2, c the damping coefficient over the stiffness of the mode.
// References:
//   beam.py, mode_step (torch reference).
FEX_HD inline double mode_step(double w2, double c) {
    const double w = sqrt(fexv::dmax(w2, 1e-300)), xi = 0.5 * c * w;
    return 2. / (w * (sqrt(1. + xi * xi) + xi));
}

// viscous_ratio: viscous over elastic axial stiffness of element e at length L, b1 sqrt(rho L0 L / E).
// References:
//   line_viscosity.py, axial_ratio (torch reference).
FEX_HD inline double viscous_ratio(const BeamCommon& C, const BeamArrays& S, int e, double L) {
    return S.kbv ? C.b1 * sqrt(C.rho / C.E * S.L0[e] * L) : 0.;
}

// beam_mode_step: time step of the free Beam of length L with the inertia of the section.
// Notes: smallest step of the axial, torsion, two bending and two shear modes.
// References:
//   beam.py, Beam._modes, _dt (torch reference).
FEX_HD inline double beam_mode_step(const BeamParams& P, const BeamArrays& S, int e, double L) {
    const double E = P.c.E, G = P.c.G, A = S.A[e], h = P.c.rho * S.L0[e] / 2., m = h * A, df = P.c.df;
    const double q = L * sqrt(2. * P.c.rho), Iy = S.Iyy[e], Iz = S.Izz[e];
    const double J = h * fexv::dmax(S.Ixx[e], fexv::dmax(Iy, Iz));
    const double bv = viscous_ratio(P.c, S, e, L);
    double Sy, Sz;
    beam_shear(P, S, e, L, Sy, Sz);
    double dt = mode_step(2. * E * A / (L * m), P.c.dm * q / sqrt(E) + bv);
    dt = fexv::dmin(dt, mode_step(2. * G * S.Ixx[e] / (L * J), df * q / sqrt(G)));
    dt = fexv::dmin(dt, mode_step(2. * E * fexv::dmax(Iy, Iz) / (L * J), df * q / sqrt(E) + bv));
    const double V[2] = {Sz, Sy};
    for (int k = 0; k < 2; k++)
        dt = fexv::dmin(dt, mode_step(V[k] * L * (2. / (m * L * L) + 0.5 / J),
                                      df * A * q * sqrt(E) / fexv::dmax(V[k], 1e-300)));
    return dt;
}

// beam_step: time step of a Beam of length L.
// Notes: formula in the Notes of Beam (Time step); infinite for a removed element.
// References:
//   beam.py, Beam._dt, stable_dt_current (torch reference).
FEX_HD inline double beam_step(const BeamParams& P, const BeamArrays& S, int e, double L) {
    if (!S.active[e]) return INFINITY;
    if (P.secin) return beam_mode_step(P, S, e, L);
    const double Im = fexv::dmax(fexv::dmax(S.Iyy[e], S.Izz[e]), 1e-30);
    const double f = S.A[e] * L * L / (12. * Im), cst = 1.2 * P.c.E / P.c.G;
    const double s = fexv::dmax(L / (f + cst), 1.), dmp = sqrt(2.) * fexv::dmax(P.c.dm, P.c.df) + P.c.b1;
    return (sqrt(1. + dmp * dmp) - dmp) * L / P.cw / sqrt(s);
}

// beam_release: end rotations rl without the released ones, of a linear beam.
// Parameters:
//   on  (6,) 1 for released rotations about x, y, z at node 1, then node 2
//   rl  in/out, rotation increments of the ends
// Notes:
//   Closed form: the released rotations x = K^+ m make the end moments vanish, with the diagonal section
//   stiffness, the damping, and the forces carried over from the last increment. K^+ is the
//   pseudo-inverse of the released stiffness, plane by plane. The twist comes first: it does not depend on the
//   axes and gives those at half the mean twist, on which the bending rotations are released.
// References:
//   beam.py, _BeamKinematics._solve_releases, _plane_inverse, _end_moments (torch reference).
FEX_HD inline void beam_release(const BeamParams& P, const BeamArrays& S, int e, double dt, double L, const double* on,
                                double rl[2][3]) {
    double Sy, Sz, D[6], T[6], m[2][3];
    const double Lm = 0.5 * (L + S.Lold[e]);
    beam_shear(P, S, e, Lm, Sy, Sz);
    const double A = S.A[e], E = P.c.E;
    D[0] = E * A; D[1] = Sz; D[2] = Sy; D[3] = P.c.G * S.Ixx[e]; D[4] = E * S.Iyy[e]; D[5] = E * S.Izz[e];
    if (dt > DT0) {
        const double f = A * L * P.c.sE, h = P.c.df * L;
        D[0] += P.c.dm * f / dt; D[1] += P.c.df * f / dt; D[2] += P.c.df * f / dt;
        D[3] += S.Ixx[e] * P.c.sG * h / dt; D[4] += S.Iyy[e] * P.c.sE * h / dt; D[5] += S.Izz[e] * P.c.sE * h / dt;
        if (S.kbv) {
            const double *k = S.kbv + 6 * e, r = sqrt(L) / dt;
            D[0] += k[0] * r; D[4] += k[1] * r; D[5] += k[2] * r;
        }
    }
    const double h = 0.5 * L, Sd[3] = {0., 0.25 * L * D[2], 0.25 * L * D[1]};
    double ch = 1., sh = 0.;
    for (int i = 0; i < 3; i++) {
        if (i == 1) {
            const double al = 0.25 * (rl[0][0] + rl[1][0]);
            ch = cos(al); sh = sin(al);
            turn_x(ch, sh, rl[0]);
            turn_x(ch, sh, rl[1]);
            const double g[6] = {log1p((L - S.Lold[e]) / S.Lold[e]), -0.5 * (rl[0][2] + rl[1][2]), 0.5 * (rl[0][1] + rl[1][1]), 0.,
                                 (rl[1][1] - rl[0][1]) / Lm, (rl[1][2] - rl[0][2]) / Lm};
            for (int k = 0; k < 6; k++) T[k] = (k < 3 ? S.F[3 * e + k] : S.M[3 * e + k - 3]) + D[k] * g[k];
        } else if (i == 0) {
            T[3] = S.M[3 * e] + D[3] * ((rl[1][0] - rl[0][0]) / Lm);
        }
        const double s = i == 0 ? 0. : (i == 1 ? h * T[2] : -h * T[1]);
        m[0][i] = (s - T[3 + i]) * on[i];
        m[1][i] = (s + T[3 + i]) * on[3 + i];
        const double Cd = D[3 + i] / Lm, one = on[i], two = on[3 + i], both = one * two;
        const double sv = Sd[i] > 0. ? 0.25 / Sd[i] : 0., cv = Cd > 0. ? 0.25 / Cd : 0.;
        const double q = Sd[i] + Cd > 0. ? 1. / (Sd[i] + Cd) : 0.;
        const double a = both * (sv + cv), b = both * (sv - cv);
        rl[0][i] = rl[0][i] - ((a + (one - both) * q) * m[0][i] + b * m[1][i]);
        rl[1][i] = rl[1][i] - (b * m[0][i] + (a + (two - both) * q) * m[1][i]);
    }
    turn_x(ch, -sh, rl[0]);
    turn_x(ch, -sh, rl[1]);
}

// beam_section: forces and moments, plastic strain, removal and energies of the increments g.
// Parameters:
//   Lm  length at the middle of the increment
// Notes:
//   Elastic predictor, mean axial strain of finite twist, radial return on the resultants with the rate
//   factor, plastic strain from the plastic work, Johnson-Cook damage, progressive removal (factor 0.8
//   per increment down to 0.1), trapezoidal internal energy. Returns the activity before the increment.
// References:
//   beam.py, Beam._section_forces, _total_rate, _rate_factor (torch reference).
FEX_HD inline bool beam_section(const BeamParams& P, const BeamArrays& S, const BeamState& Z, int e, double dt, double Lm,
                                const double* g) {
    const bool act = S.active[e];
    const double E = P.c.E, G = P.c.G, A = S.A[e], de = g[0];
    const double* dk = g + 3;
    double *Fs = S.F + 3 * e, *Ms = S.M + 3 * e;
    double Sy, Sz;
    beam_shear(P, S, e, Lm, Sy, Sz);
    const double st[3] = {G * S.Ixx[e], E * S.Iyy[e], E * S.Izz[e]};
    double F[3] = {E * A * de, Sz * g[1], Sy * g[2]}, M[3], Mt0[3] = {Ms[0], Ms[1], Ms[2]};
    double det = de, r2 = 0.;
    if (P.twist) {
        const double tw = Z.twist[e];
        r2 = (S.Iyy[e] + S.Izz[e]) / A;
        const double et = r2 * (tw + 0.5 * dk[0]) * dk[0];
        F[0] = F[0] + E * A * et;
        Mt0[0] = Ms[0] - r2 * tw * Fs[0];
        det = de + et;
        Z.twist[e] = tw + dk[0];
    }
    for (int i = 0; i < 3; i++) { F[i] = Fs[i] + F[i]; M[i] = Mt0[i] + st[i] * dk[i]; }
    if (P.plastic) {
        const double Is[3] = {S.Ixx[e], S.Iyy[e], S.Izz[e]};
        const double seq = sqrt(F[0] * F[0] + 3. * A * (M[0] * M[0] / Is[0] + M[1] * M[1] / Is[1] + M[2] * M[2] / Is[2])) / A;
        const double seqc = fexv::dmax(seq, 1e-300);
        const double rate = dt < DT0 ? 0. : fabs(Fs[0] * det + dot3(Mt0, dk)) / (A * seqc * dt);
        double sy, sy0 = P.ya + P.hb * pow(fexv::dmax(Z.epsp[e], 1e-300), P.hn);
        if (P.hc == 0.) {
            sy = sy0 = fexv::dmin(sy0, P.sig_max);
        } else {
            const double q = dt < DT0 ? 1. : 1. + P.hc * log(fexv::dmax(rate / P.eps_dot0, 1.));
            sy = fexv::dmin(sy0 * q, P.icc != 2 ? P.sig_max * q : P.sig_max);
        }
        const double rr = fexv::dmin(sy / seqc, 1.);
        F[0] = F[0] * rr;
        for (int i = 0; i < 3; i++) M[i] = M[i] * rr;
        double w = (Fs[0] + F[0]) * det, due = (F[0] * F[0] - Fs[0] * Fs[0]) / (E * A);
        w = w + ((Mt0[0] + M[0]) * dk[0] + (Mt0[1] + M[1]) * dk[1] + (Mt0[2] + M[2]) * dk[2]);
        due = due + ((M[0] * M[0] - Mt0[0] * Mt0[0]) / st[0] + (M[1] * M[1] - Mt0[1] * Mt0[1]) / st[1] +
                     (M[2] * M[2] - Mt0[2] * Mt0[2]) / st[2]);
        const double dp = fexv::dmax((0.5 * w - 0.5 * due) / (A * sy0), 0.);
        if (act) Z.epsp[e] = Z.epsp[e] + dp;
        bool dead = Z.epsp[e] >= P.eps_max;
        if (P.fail) {
            const double eq = fexv::dmax(fexv::dmin(seq, sy), 1e-300);
            double D;
            bool failed;
            fexv::jc_fail(P.fp, F[0] / A / (3. * eq), rate, dp, 0., act, Z.damage + e, &D, failed);
            Z.damage[e] = D;
            dead = dead || D >= 1.;
        }
        double off = S.off[e];
        off = off < 0.1 ? 0. : (off < 1. ? 0.8 * off : off);
        if (off == 1. && dead && act) off = 0.8;
        S.off[e] = off;
        S.active[e] = act && off > 0;
        if (act) S.edis[e] = S.edis[e] + Lm * A * sy0 * dp * off;
    }
    if (P.twist) M[0] = M[0] + r2 * Z.twist[e] * F[0];
    double wi = 0.;
    for (int i = 0; i < 3; i++) {
        F[i] = F[i] * S.off[e];
        M[i] = M[i] * S.off[e];
        wi = wi + ((Fs[i] + F[i]) * g[i] + (Ms[i] + M[i]) * dk[i]);
    }
    if (act) S.eint[e] = S.eint[e] + 0.5 * Lm * wi;
    for (int i = 0; i < 3; i++) { Fs[i] = F[i]; Ms[i] = M[i]; }
    return act;
}

// beam_element: one Beam: kinematics, releases, section forces, damping, nodal forces, time step.
// Notes: writes only the state and the rows of fe of element e.
// References:
//   beam.py, Beam.forces (torch reference).
FEX_HD inline void beam_element(const BeamParams& P, const BeamArrays& S, const BeamState& Z, int e, double dt) {
    double e1[3], qs[4], rl[2][3], g[6];
    const double L = beam_rotations(S, e, dt, e1, qs, rl);
    if (P.rel) beam_release(P, S, e, dt, L, Z.on + 6 * e, rl);
    const double Lm = beam_frame(S, e, L, e1, qs, rl, g);
    const double V0[2] = {S.F[3 * e + 1], S.F[3 * e + 2]};
    const bool act = beam_section(P, S, Z, e, dt, Lm, g);
    if (S.gam) beam_shear_strain(S, e, Lm, V0, S.F + 3 * e + 1, g, act);
    beam_finish(P.c, S, e, dt, L, Lm, g, act);
    S.dte[e] = beam_step(P, S, e, L);
}

// beam_dt: time step of a Beam on the current geometry, into dte.
// Notes: see beam_step.
// References:
//   beam.py, Beam.stable_dt_current (torch reference).
FEX_HD inline void beam_dt(const BeamParams& P, const BeamArrays& S, int e) {
    double d[3];
    S.dte[e] = beam_step(P, S, e, chord(S.X0, S.u, S.conn, e, d));
}

// ---------------------------------------------------------------------------------------
// FibreBeam: beam integrated over its section
// ---------------------------------------------------------------------------------------
// fibre_step: time step of a FibreBeam of length L.
// Notes:
//   Smallest of the damped steps of the axial, bending, torsion and the two shear modes of the free
//   element, times the coupling factor dtc; infinite for a removed element.
// References:
//   fibre_beam.py, FibreBeam._dt, _modes (torch reference).
FEX_HD inline double fibre_step(const FibreParams& P, const BeamArrays& S, const FibreState& Z, int e, double L) {
    if (!S.active[e]) return INFINITY;
    const double E = P.c.E, G = P.c.G, m = Z.m[e], I = Z.I[e], q = sqrt(2. * P.c.rho), dm = P.c.dm, df = P.c.df;
    const double bv = viscous_ratio(P.c, S, e, L) / Z.dtc[e];
    double w2[5], c[5];
    w2[0] = 2. * E * P.area / (L * m);  c[0] = dm * L * q / sqrt(E) + bv;
    w2[1] = 2. * E * P.Imc / (L * I);   c[1] = df * L * q / sqrt(E) + bv;
    w2[2] = 2. * G * P.J / (L * I);     c[2] = df * L * q / sqrt(G);
    for (int k = 0; k < 2; k++) {
        const double Sk = P.kGA[k] / (1. + P.rs[k] * L * L);
        w2[3 + k] = Sk * L * (2. / (m * L * L) + 0.5 / I);
        c[3 + k] = df * P.area * L * q * sqrt(E) / fexv::dmax(Sk, 1e-300);
    }
    if (P.bvs > 0. && bv > 0.)
        for (int k = 0; k < 5; k++) c[k] = c[k] + bv * (k < 2 ? P.bvs - 1. : P.bvs);
    double dt = INFINITY;
    for (int k = 0; k < 5; k++) dt = fexv::dmin(dt, mode_step(w2[k], c[k]));
    if (P.rad) {
        const double d = sqrt(2.) * fexv::dmax(dm, df) + P.c.b1;
        dt = fexv::dmin(dt, (sqrt(1. + d * d) - d) * L * sqrt(P.c.rho / E));
    }
    return Z.dtc[e] * dt;
}

// fibre_section: stresses of the points, section forces, failure and energies of the increments g.
// Parameters:
//   alpha  coefficient of the strain-rate filter;  L, Lm  length at the end and at the middle of the increment
// Notes:
//   One pass over the points, which fail one by one; the element is removed when the failed area
//   reaches ffrac or npf points have failed. The sums run over the points in their order. Returns the
//   activity after the increment.
// References:
//   fibre_beam.py, FibreBeam._section_forces, _points (torch reference).
FEX_HD inline bool fibre_section(const FibreParams& P, const BeamArrays& S, const FibreState& Z, int e, double dt,
                                 double alpha, double L, double Lm, const double* g) {
    const SolidMat& M = P.M;
    const bool act0 = S.active[e];
    const double E = P.c.E, G = P.c.G, kx = g[3];
    const double Sz = P.kGA[0] / (1. + P.rs[0] * Lm * Lm), Sy = P.kGA[1] / (1. + P.rs[1] * Lm * Lm);
    const double lam = P.nus != 0. ? pow(L / S.L0[e], -P.nus) : 1., lam2 = lam * lam;
    double tw0 = 0., tw = 0., ay = 0., az = 0.;
    if (P.twist) {
        tw0 = Z.twist[e];
        tw = tw0 + kx;
        Z.twist[e] = tw;
    }
    if (P.integ) { ay = sqrt(Sz / (G * P.area)); az = sqrt(Sy / (G * P.area)); }
    const bool cyc0 = dt < DT0, impl = P.plastic && implicit_rate(M) && !cyc0, therm = P.plastic && M.x.therm != 0;
    double N = 0., My = 0., Mz = 0., Mx = 0., Q1 = 0., Q2 = 0., Tw = 0., left = 0., dead = 0., wp = 0.;
    int nd = 0;
    for (int k = 0; k < P.np; k++) {
        const double* p = Z.pts + 6 * k;
        const int i = e * P.np + k;
        const double y = lam * p[0], z = lam * p[1], A = lam2 * p[2], ty = lam * p[3], tz = lam * p[4], rr = lam2 * p[5];
        double* sf = Z.sigf + 3 * i;
        double dep = g[0] + z * g[4] - y * g[5], g1 = ty * kx, g2 = tz * kx;
        if (P.twist) dep = dep + rr * ((tw0 + 0.5 * kx) * kx);
        if (P.integ) { g1 = g1 + ay * g[1]; g2 = g2 + az * g[2]; }
        double s = sf[0] + E * dep, t1 = sf[1] + G * g1, t2 = sf[2] + G * g2;
        bool live = Z.alive[i] && act0;
        if (P.plastic) {
            double* sv = Z.svf + 2 * i;
            double ep = sv[0], rate = sv[1];
            const double er = sqrt(dep * dep + (g1 * g1 + g2 * g2) / 3.);
            if (M.c != 0. && M.vp != 1 && !cyc0) rate = alpha * er / dt + (1. - alpha) * rate;
            double fs, ft, dp, sy;
            j2_uniaxial(M, Z.tab, s, t1 * t1 + t2 * t2, ep, fexv::rate_factor(M, impl ? 0. : rate), E, G, P.radial != 0,
                        impl ? dt : 0., therm, therm ? fexv::thermal_factor(M, Z.temp[i]) : 1., fs, ft, dp, sy);
            s = s * fs; t1 = t1 * ft; t2 = t2 * ft;
            if (!live) dp = 0.;
            ep = ep + dp;
            if (M.c != 0. && M.vp == 1 && !cyc0) rate = alpha * dp / dt + (1. - alpha) * rate;
            sv[0] = ep; sv[1] = rate;
            wp = wp + sy * dp * A;
            if (therm) Z.temp[i] = Z.temp[i] + M.x.heat * sy * dp;
            if (P.fail) {
                const double eq = fexv::dmax(sqrt(s * s + 3. * (t1 * t1 + t2 * t2)), 1e-300);
                double D;
                bool failed;
                fexv::jc_fail(P.fp, s / (3. * eq), cyc0 ? 0. : er / dt, dp, 0., live, Z.damage + i, &D, failed);
                Z.damage[i] = D;
                Z.alive[i] = Z.alive[i] && D < 1.;
            }
            if (P.check) {
                Z.alive[i] = Z.alive[i] && ep < M.eps_max;
                live = Z.alive[i] && act0;
            }
        }
        if (!Z.alive[i]) { dead = dead + p[2]; nd++; }
        if (live) left = left + p[2];
        else s = t1 = t2 = 0.;
        sf[0] = s; sf[1] = t1; sf[2] = t2;
        N = N + s * A;
        My = My + s * A * z;
        Mz = Mz - s * A * y;
        Mx = Mx + (t1 * A * ty + t2 * A * tz);
        Q1 = Q1 + t1 * A;
        Q2 = Q2 + t2 * A;
        Tw = Tw + s * A * rr;
    }
    bool act = act0;
    if (P.plastic) S.edis[e] = S.edis[e] + Lm * wp;
    if (P.plastic && P.check) act = act && dead / P.area < P.ffrac * (1. - 1e-12) && !(P.npf > 0 && nd >= P.npf);
    S.active[e] = act;
    left = left / P.area;
    if (P.twist) Mx = Mx + tw * Tw;
    double Vy, Vz;
    if (P.integ) {
        Vy = sqrt(P.kGA[0] / (1. + P.rs[0] * L * L) / (G * P.area)) * Q1;
        Vz = sqrt(P.kGA[1] / (1. + P.rs[1] * L * L) / (G * P.area)) * Q2;
    } else {
        double* Fl = Z.Fel + 2 * e;
        Fl[0] = Fl[0] + Sz * (g[1] - P.zs * kx);
        Fl[1] = Fl[1] + Sy * (g[2] + P.ys * kx);
        Vy = Fl[0] * left;
        Vz = Fl[1] * left;
        Mx = Mx + P.ys * Vz - P.zs * Vy;
    }
    if (P.Jel != 0.) {
        Z.Mel[e] = Z.Mel[e] + G * P.Jel * kx;
        Mx = Mx + Z.Mel[e] * left;
    }
    const double F1[3] = {act ? N : 0., act ? Vy : 0., act ? Vz : 0.}, M1[3] = {act ? Mx : 0., act ? My : 0., act ? Mz : 0.};
    double *F = S.F + 3 * e, *Mm = S.M + 3 * e, w = 0.;
    for (int i = 0; i < 3; i++) {
        w = w + ((F[i] + F1[i]) * g[i] + (Mm[i] + M1[i]) * g[3 + i]);
        F[i] = F1[i];
        Mm[i] = M1[i];
    }
    S.eint[e] = S.eint[e] + 0.5 * Lm * w;
    S.off[e] = act ? 1. : 0.;
    return act;
}

// fibre_element: one FibreBeam: kinematics, section forces, damping, nodal forces, time step.
// Notes: writes only the state and the rows of fe of element e.
// References:
//   fibre_beam.py, FibreBeam.forces (torch reference).
FEX_HD inline void fibre_element(const FibreParams& P, const BeamArrays& S, const FibreState& Z, int e, double dt,
                                 double alpha) {
    double e1[3], qs[4], rl[2][3], g[6];
    const double L = beam_rotations(S, e, dt, e1, qs, rl);
    const double Lm = beam_frame(S, e, L, e1, qs, rl, g);
    const double V0[2] = {S.F[3 * e + 1], S.F[3 * e + 2]};
    const bool act = fibre_section(P, S, Z, e, dt, alpha, L, Lm, g);
    if (S.gam) beam_shear_strain(S, e, Lm, V0, S.F + 3 * e + 1, g, act);
    beam_finish(P.c, S, e, dt, L, Lm, g, act);
    S.dte[e] = fibre_step(P, S, Z, e, L);
}

// fibre_dt: time step of a FibreBeam on the current geometry, into dte.
// Notes: see fibre_step.
// References:
//   fibre_beam.py, FibreBeam.stable_dt_current (torch reference).
FEX_HD inline void fibre_dt(const FibreParams& P, const BeamArrays& S, const FibreState& Z, int e) {
    double d[3];
    S.dte[e] = fibre_step(P, S, Z, e, chord(S.X0, S.u, S.conn, e, d));
}

// ---------------------------------------------------------------------------------------
// springs
// ---------------------------------------------------------------------------------------
// Law of one direction (SpringLaw.normalised): linear 1: f = K x; else curve 1 with the flag H and the
// unloading stiffness Ku. Curve k: n[k] abscissae from tab[o[k]], then the ordinates (n 0: no curve)
struct SpringDof {
    int linear, H, n[3], o[3];
    double K, C, A, B, D, E, F, As, dmin, dmax, Ku;
};
// nd 1: Spring4, 6: Spring13. mass m, inertia J; time step: kt, ct of the translations, kr + ks L^2,
// cr + cs L^2 of the rotations
struct SpringParams {
    int ne, nd;
    double m, J, kt, ct, kr, ks, cr, cs;
    SpringDof q[6];
};
// f, fep, dp, dp2, d (ne, nd) state of the laws; ey (ne, 3) y axis (Spring13); xl0 (ne,) L0 with ileng, or 1
struct SpringArrays {
    const int32_t *conn, *nlist, *nptr, *nadj;
    int nb;
    const double *L0, *xl0, *tab;
    double *f, *fep, *dp, *dp2, *d, *ey, *eint;
    bool* active;
    double *fe, *dte;
    const double *X0, *u, *v, *w;
    double *fint, *mint;
};

// spring_curve: value of curve k of a law at x.
// Notes: linear between the points, extrapolated by the end segments.
// References:
//   spring.py, _interp (torch reference).
FEX_HD inline double spring_curve(const SpringDof& q, const double* tab, int k, double x) {
    const int n = q.n[k];
    const double *xs = tab + q.o[k], *ys = xs + n;
    int i = 0;
    while (i < n && xs[i] < x) i++;
    i = i < 1 ? 1 : (i > n - 1 ? n - 1 : i);
    return ys[i - 1] + (ys[i] - ys[i - 1]) / (xs[i] - xs[i - 1]) * (x - xs[i - 1]);
}

// spring_law: force of one direction for the deformation x (end) and xo (start of the increment).
// Parameters:
//   still         v = 0 (elongation in cycle 0, see spring_element)
//   fep, dp, dp2  in/out, elastic-plastic force and plastic offsets
// Notes:
//   Elastic-plastic part by the hardening flag H (0, 1, 2, 4, 7), times the rate factor
//   A + B ln max(1, |v / D|) + E g(v / F), plus the damping C v, with v = (x - xo) / dt.
// References:
//   spring.py, _Law.update; SpringLaw (torch reference and the literature).
FEX_HD inline double spring_law(const SpringDof& q, const double* tab, double x, double xo, double dt, bool still,
                                double& fep, double& dp, double& dp2) {
    const double dx = x - xo, v = still ? 0. : dx / dt, Ku = q.Ku;
    double fe;
    if (q.linear) {
        fe = q.K * x;
    } else if (q.H == 0) {
        fe = spring_curve(q, tab, 0, x / q.As);
    } else if (q.H == 1) {
        const double tr = fep + Ku * dx;
        const bool pos = tr >= 0;
        const double y = spring_curve(q, tab, 0, ((pos ? dp : -dp) + tr / Ku) / q.As);
        const bool out = pos ? tr > y : tr < y;
        if (out) dp = dp + fabs(tr - y) / Ku;
        fe = out ? y : tr;
    } else if (q.H == 2) {
        const double y = spring_curve(q, tab, 0, x / q.As);
        fe = 0.;
        if (x > dp) {
            fe = fexv::dmin(Ku * (x - dp), y);
            dp = x - fe / Ku;
        } else if (x < dp2) {
            fe = fexv::dmax(Ku * (x - dp2), y);
            dp2 = x - fe / Ku;
        }
    } else {
        const double tr = fep + Ku * dx, y1 = spring_curve(q, tab, 0, x / q.As), y3 = spring_curve(q, tab, 2, x / q.As);
        if (q.H == 4) fe = fexv::dmax(fexv::dmin(tr, y1), y3);
        else if (x >= 0) fe = x >= xo ? fexv::dmin(tr, y1) : fexv::dmax(tr, y3);
        else fe = x >= xo ? fexv::dmin(tr, y3) : fexv::dmax(tr, y1);
    }
    fep = fe;
    double fac = q.A;
    if (q.B != 0.) fac = fac + q.B * log(fexv::dmax(fabs(v / q.D), 1.));
    if (q.n[1] > 0 && q.E != 0.) fac = fac + q.E * spring_curve(q, tab, 1, v / q.F);
    return fac * fe + q.C * v;
}

// unit_or: unit vector r of a, or the axis k when the length n of a is at most 1e-15.
// Notes: r may alias a.
// References:
//   spring.py, Spring13.forces (torch reference).
FEX_HD inline void unit_or(const double* a, double n, int k, double* r) {
    for (int i = 0; i < 3; i++) r[i] = n <= 1e-15 ? (i == k ? 1. : 0.) : a[i] / n;
}

// spring_axis: old y axis yo made normal to ex and turned by th about ex, in y.
// Notes: y = unit(y' cos th + z sin th), z = unit(ex x yo), y' = z x ex.
// References:
//   spring.py, _frame_y (torch reference).
FEX_HD inline void spring_axis(const double* ex, const double* yo, double th, double* y) {
    double z[3], t[3];
    cross(ex, yo, z);
    double n = fexv::dmax(norm3(z), 1e-300);
    for (int i = 0; i < 3; i++) z[i] = z[i] / n;
    cross(z, ex, t);
    const double c = cos(th), s = sin(th);
    for (int i = 0; i < 3; i++) t[i] = t[i] * c + z[i] * s;
    n = fexv::dmax(norm3(t), 1e-300);
    for (int i = 0; i < 3; i++) y[i] = t[i] / n;
}

// spring_step: time step of a spring of length L.
// Notes: the smaller of the steps M / (sqrt(C^2 + M K) + C) of the translations and (Spring13) rotations.
// References:
//   spring.py, _crit_dt, Spring4.stable_dt, Spring13._dt (torch reference).
FEX_HD inline double spring_step(const SpringParams& P, const SpringArrays& S, int e, double L) {
    const double x = S.xl0[e], m = P.m * x, k = P.kt / x, c = P.ct / x;
    const double dt = m / fexv::dmax(sqrt(c * c + m * k) + c, 1e-15);
    if (P.nd == 1) return dt;
    const double J = P.J * x, kr = (P.kr + P.ks * L * L) / x, cr = (P.cr + P.cs * L * L) / x;
    return fexv::dmin(dt, J / fexv::dmax(sqrt(cr * cr + J * kr) + cr, 1e-15));
}

// spring_element: forces of one Spring4 (nd = 1) or Spring13 (nd = 6).
// Parameters:
//   dt  increment
// Notes:
//   Spring4: elongation along the line of the nodes. Spring13: elongation, and the shears, twist and bending
//   rotations integrated with the rates in the axes at mid-increment; forces in the axes at the end, with the
//   moments of the shears about the nodes. Failed springs (dmin, dmax) carry no force from the next
//   increment. Trapezoidal internal energy.
//   In cycle 0 of an initial state (dt below 1e-200) the elongation has no rate: the round-off of the length
//   over dt would give a force of 1e280. The other directions are integrated from the velocities, so their
//   rates, and the damping forces, hold there too.
// References:
//   spring.py, Spring4.forces, Spring13.forces (torch reference).
FEX_HD inline void spring_element(const SpringParams& P, const SpringArrays& S, int e, double dt) {
    const int nd = P.nd, a = 3 * S.conn[2 * e], b = 3 * S.conn[2 * e + 1];
    double d[3], ex[3], ey[3] = {0., 0., 0.}, ez[3] = {0., 0., 0.}, dn[6], f[6];
    const double L = chord(S.X0, S.u, S.conn, e, d), x0 = S.xl0[e];
    double* dof = S.d + nd * e;
    for (int j = 0; j < nd; j++) dn[j] = dof[j];
    dn[0] = L - S.L0[e];
    if (nd == 1) {
        for (int i = 0; i < 3; i++) ex[i] = d[i] / fexv::dmax(L, 1e-15);
    } else {
        double v21[3], wb[3], w21[3], dm[3], xm[3], ym[3], zm[3];
        for (int i = 0; i < 3; i++) {
            v21[i] = S.v[b + i] - S.v[a + i];
            wb[i] = 0.5 * (S.w[a + i] + S.w[b + i]);
            w21[i] = S.w[b + i] - S.w[a + i];
            dm[i] = d[i] - 0.5 * dt * v21[i];
        }
        const double Lm = norm3(dm);
        unit_or(d, L, 0, ex);
        unit_or(dm, Lm, 0, xm);
        double* yo = S.ey + 3 * e;
        const double th = dot3(wb, xm) * dt;
        if (Lm <= 1e-15) unit_or(dm, 0., 1, ym); else spring_axis(xm, yo, 0.5 * th, ym);
        if (L <= 1e-15) unit_or(d, 0., 1, ey); else spring_axis(ex, yo, th, ey);
        cross(xm, ym, zm);
        cross(ex, ey, ez);
        for (int i = 0; i < 3; i++) yo[i] = ey[i];
        dn[1] += (dot3(v21, ym) - Lm * dot3(wb, zm)) * dt;
        dn[2] += (dot3(v21, zm) + Lm * dot3(wb, ym)) * dt;
        dn[3] += dot3(w21, xm) * dt;
        dn[4] += dot3(w21, ym) * dt;
        dn[5] += dot3(w21, zm) * dt;
    }
    const bool act = S.active[e];
    bool ok = true;
    double w = 0.;
    for (int j = 0; j < nd; j++) {
        const int i = nd * e + j;
        const SpringDof& q = P.q[j];
        f[j] = spring_law(q, S.tab, dn[j] / x0, dof[j] / x0, dt, j == 0 && dt < DT0, S.fep[i], S.dp[i], S.dp2[i]);
        if (!act) f[j] = 0.;
        w = w + (dn[j] - dof[j]) * (f[j] + S.f[i]);
        // Spring4 compares the elongation itself with the limits, Spring13 the elongation over xl0
        const double r = nd == 1 ? dn[j] : dn[j] / x0;
        ok = ok && r <= q.dmax && r >= q.dmin;
        S.f[i] = f[j];
        dof[j] = dn[j];
    }
    S.eint[e] = S.eint[e] + w * 0.5;
    S.active[e] = act && ok;
    if (nd == 1) {
        double* fe = S.fe + 6 * e;
        for (int i = 0; i < 3; i++) { fe[i] = -(f[0] * ex[i]); fe[3 + i] = f[0] * ex[i]; }
    } else {
        double* fe = S.fe + 12 * e;
        const double h = 0.5 * L;
        for (int i = 0; i < 3; i++) {
            const double F = f[0] * ex[i] + f[1] * ey[i] + f[2] * ez[i];
            fe[i] = -F;
            fe[6 + i] = F;
            fe[3 + i] = -(f[3] * ex[i] + (f[4] - h * f[2]) * ey[i] + (f[5] + h * f[1]) * ez[i]);
            fe[9 + i] = f[3] * ex[i] + (f[4] + h * f[2]) * ey[i] + (f[5] - h * f[1]) * ez[i];
        }
    }
    S.dte[e] = spring_step(P, S, e, L);
}

// spring_dt: time step of a spring on the current geometry, into dte.
// Notes: see spring_step.
// References:
//   spring.py, Spring13.stable_dt_current (torch reference).
FEX_HD inline void spring_dt(const SpringParams& P, const SpringArrays& S, int e) {
    double d[3];
    S.dte[e] = spring_step(P, S, e, chord(S.X0, S.u, S.conn, e, d));
}

// gather_line: add the rows of fe acting on block node j to fint (and mint, nc = 6).
// Parameters:
//   nc  numbers per row of fe: 3 forces, or 6 with the moments
// Notes:
//   Fixed order of nadj, that of index_add_ over the flattened connectivity; no atomics.
// References:
//   beam.py, _BeamKinematics._damp_and_assemble; truss.py, Truss.forces (torch reference, index_add).
FEX_HD inline void gather_line(const int32_t* nlist, const int32_t* nptr, const int32_t* nadj, const double* fe, int nc,
                               double* fint, double* mint, int j) {
    const int n = nlist[j];
    for (int i = 0; i < nc; i++) {
        double* t = i < 3 ? fint + 3 * n + i : mint + 3 * n + i - 3;
        double f = *t;
        for (int k = nptr[j]; k < nptr[j + 1]; k++) f = f + fe[nc * nadj[k] + i];
        *t = f;
    }
}

}  // namespace fexl
