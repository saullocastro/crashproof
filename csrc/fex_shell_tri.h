// =======================================================================================
// fex_shell_tri.h: one increment and the time step of the three-node C0 shell (P.kind 2), one
// element per thread, host and device; included by its own units (fex_shell_tloops*.cpp,
// fex_shell_t*.cu), so that the kernels of the four-node blocks do not change with it.
//
// Port of the torch reference (theory and references in its docstrings):
//   crashproof/explicit/shell3.py   Shell3.geometry, shear_operator, _node_fractions, char_length,
//                                   frequency_ratio, stable_dt_of, forces
// The points through the thickness, the resultants and the erosion are resultants<LAY> of
// fex_shell.h, as for the four-node shells (Shell3.forces has the same stage). LAY: 0 point
// material, 2 layered section (any ply), 4 tabulated or heated J2 material and any
// FailureMaterial, 5 AnisotropicPlaneStress.
// Arrays used otherwise than by the four-node blocks: conn (ne, 3), fe (ne, 3, 6); kdr the
// initial thickness (Shell3.t0); mdr (ne, 3) the drilling moments (Shell3.taud), hgd (ne,) the
// stiffness of the drill penalty (Shell3._kdr); estab the time step on the initial geometry (per-element
// time-step deletion). dte is evaluated only with the time-step deletion on (P.dtdel, P.dtrel):
// otherwise the block keeps the time step of the initial geometry, as Shell3.
// =======================================================================================
#pragma once
#include "fex_shell.h"

namespace fexs {

// tri_geometry: Shell3.geometry (rows of R: e1, e2, n); returns the area
// Notes:
//   e1 along the side 1-2, n = (x2 - x1) x (x3 - x1) / |..|, e2 = n x e1; local coordinates from
//   node 1. bx_1 = (y2 - y3) / (2 A), by_1 = (x3 - x2) / (2 A), the others by cyclic permutation.
// References:
//   shell3.py, Shell3.geometry (torch reference); Belytschko, Lin and Tsay (1984).
FEX_HD inline double tri_geometry(const double xe[3][3], double R[3][3], double* bx, double* by, double* xl, double* yl) {
    double a[3], b[3], n3[3];
    for (int i = 0; i < 3; i++) { a[i] = xe[1][i] - xe[0][i]; b[i] = xe[2][i] - xe[0][i]; }
    double la = norm3(a);
    la = la < 1e-300 ? 1e-300 : la;
    cross3(a, b, n3);
    const double nn = norm3(n3), nc = nn < 1e-300 ? 1e-300 : nn;
    for (int i = 0; i < 3; i++) { R[0][i] = a[i] / la; R[2][i] = n3[i] / nc; }
    cross3(R[2], R[0], R[1]);
    for (int k = 0; k < 3; k++) {
        const double d[3] = {xe[k][0] - xe[0][0], xe[k][1] - xe[0][1], xe[k][2] - xe[0][2]};
        xl[k] = R[0][0] * d[0] + R[0][1] * d[1] + R[0][2] * d[2];
        yl[k] = R[1][0] * d[0] + R[1][1] * d[1] + R[1][2] * d[2];
    }
    const double A = 0.5 * nn, i2A = 0.5 / A;
    bx[0] = (yl[1] - yl[2]) * i2A; bx[1] = (yl[2] - yl[0]) * i2A; bx[2] = (yl[0] - yl[1]) * i2A;
    by[0] = (xl[2] - xl[1]) * i2A; by[1] = (xl[0] - xl[2]) * i2A; by[2] = (xl[1] - xl[0]) * i2A;
    return A;
}

// tri_shear: Shell3.shear_operator, the rotation part of the transverse shear strain rates
struct TriShear { double cxx[3], cxy[3], cyx[3], cyy[3]; };
// tri_shear: coefficients of the angular velocities in the transverse shear rates.
// Notes:
//   gxz = bx . vz + cxx . wx + cxy . wy, gyz = by . vz + cyx . wx + cyy . wy. The first terms are
//   the mean rotations (1/3 per node); the terms of each side (i, j), with the opposite node k,
//   subtract dx / 6, dy / 6 times the derivatives of node k.
// References:
//   shell3.py, Shell3.shear_operator (torch reference); Tessler and Hughes (1985).
FEX_HD inline void tri_shear(const double* bx, const double* by, const double* xl, const double* yl, TriShear& c) {
    for (int a = 0; a < 3; a++) { c.cxx[a] = 0.; c.cxy[a] = 1. / 3.; c.cyx[a] = -(1. / 3.); c.cyy[a] = 0.; }
    for (int i = 0; i < 3; i++) {   // side (i, j), opposite node k
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        const double dx = (xl[j] - xl[i]) / 6., dy = (yl[j] - yl[i]) / 6.;
        c.cxy[j] -= bx[k] * dx; c.cxy[i] += bx[k] * dx; c.cxx[j] += bx[k] * dy; c.cxx[i] -= bx[k] * dy;
        c.cyy[j] -= by[k] * dx; c.cyy[i] += by[k] * dx; c.cyx[j] += by[k] * dy; c.cyx[i] -= by[k] * dy;
    }
}

// tri_charlen: smallest height 2 A / l_max (Shell3.char_length)
// Notes: l_max the longest side.
// References:
//   shell3.py, Shell3.char_length (torch reference).
FEX_HD inline double tri_charlen(const double xe[3][3], double A) {
    double lm = 0.;
    for (int i = 0; i < 3; i++) {
        const int j = (i + 1) % 3;
        const double d[3] = {xe[j][0] - xe[i][0], xe[j][1] - xe[i][1], xe[j][2] - xe[i][2]};
        lm = dmax(lm, norm3(d));
    }
    return 2. * fabs(A) / lm;
}

// sym_eig_max: largest eigenvalue of a symmetric matrix (cyclic Jacobi rotations; S overwritten)
// Notes: at most 30 sweeps; stops when the off-diagonal sum of squares is below 1e-34 of the
// diagonal one.
// References: none (elementary algorithm).
template <int N>
FEX_HD inline double sym_eig_max(double S[N][N]) {
    for (int sweep = 0; sweep < 30; sweep++) {
        double off = 0., dg = 0.;
        for (int i = 0; i < N; i++) {
            dg += S[i][i] * S[i][i];
            for (int j = i + 1; j < N; j++) off += S[i][j] * S[i][j];
        }
        if (!(off > 1e-34 * dg)) break;
        for (int p = 0; p < N; p++)
            for (int q = p + 1; q < N; q++) {
                if (S[p][q] == 0.) continue;
                const double th = (S[q][q] - S[p][p]) / (2. * S[p][q]);
                const double t = (th >= 0. ? 1. : -1.) / (fabs(th) + sqrt(th * th + 1.));
                const double c = 1. / sqrt(t * t + 1.), s = t * c;
                for (int k = 0; k < N; k++) {
                    const double a = S[k][p], b = S[k][q];
                    S[k][p] = c * a - s * b;
                    S[k][q] = s * a + c * b;
                }
                for (int k = 0; k < N; k++) {
                    const double a = S[p][k], b = S[q][k];
                    S[p][k] = c * a - s * b;
                    S[q][k] = s * a + c * b;
                }
            }
    }
    double m = S[0][0];
    for (int i = 1; i < N; i++) m = dmax(m, S[i][i]);
    return m;
}

// tri_stiffness: scaled stiffness of the free element, Sm (membrane) and Sb (bending, transverse shear), with
// E = rho = 1, for the nodal masses m and rotary inertias I. The nonzero eigenvalues of M^-1/2 K M^-1/2,
// K = B^T S B, are those of S^1/2 B M^-1 B^T S^1/2: 3 x 3 for the membrane (three strains), 5 x 5 for
// the bending with the transverse shear (three curvatures, two shear strains); S^1/2 is the Cholesky
// factor of the section stiffness (rows scaled below).
// Notes: the squares of the natural frequencies are the eigenvalues of Sm and Sb.
// References:
//   shell3.py, Shell3._scaled_stiffness (torch reference, with the 6 x 6 and 9 x 9 matrices).
FEX_HD inline void tri_stiffness(const ShellParams& P, double t, double A, const double* bx, const double* by,
                                 const double* xl, const double* yl, const double* m, const double* I, double Sm[3][3],
                                 double Sb[5][5]) {
    const double nu = P.m.nu, D = 1. / (1. - nu * nu), G = 1. / (2. * (1. + nu));
    TriShear c;
    tri_shear(bx, by, xl, yl, c);
    // D^1/2: e -> sqrt(D) (e1 + nu e2, sqrt(1 - nu^2) e2, sqrt((1 - nu) / 2) e3)
    const double d0 = sqrt(D), d1 = sqrt(D * (1. - nu * nu)), d2 = sqrt(D * 0.5 * (1. - nu));
    double Bm[3][6], Bb[5][9];
    const double fm = sqrt(A * t), fb = sqrt(A * (t * t * t) / 12.), fs = sqrt(A * P.kshear * G * t);
    for (int a = 0; a < 3; a++) {
        const double im = 1. / sqrt(m[a]), ir = 1. / sqrt(I[a]);
        Bm[0][a] = fm * d0 * bx[a] * im; Bm[0][3 + a] = fm * d0 * nu * by[a] * im;
        Bm[1][a] = 0.;                   Bm[1][3 + a] = fm * d1 * by[a] * im;
        Bm[2][a] = fm * d2 * by[a] * im; Bm[2][3 + a] = fm * d2 * bx[a] * im;
        // dofs w, wx, wy: k11 = bx.wy, k22 = -by.wx, k12 = by.wy - bx.wx
        for (int r = 0; r < 3; r++) Bb[r][a] = 0.;
        Bb[0][3 + a] = -fb * d0 * nu * by[a] * ir; Bb[0][6 + a] = fb * d0 * bx[a] * ir;
        Bb[1][3 + a] = -fb * d1 * by[a] * ir;      Bb[1][6 + a] = 0.;
        Bb[2][3 + a] = -fb * d2 * bx[a] * ir;      Bb[2][6 + a] = fb * d2 * by[a] * ir;
        Bb[3][a] = fs * bx[a] * im; Bb[3][3 + a] = fs * c.cxx[a] * ir; Bb[3][6 + a] = fs * c.cxy[a] * ir;
        Bb[4][a] = fs * by[a] * im; Bb[4][3 + a] = fs * c.cyx[a] * ir; Bb[4][6 + a] = fs * c.cyy[a] * ir;
    }
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            Sm[i][j] = 0.;
            for (int k = 0; k < 6; k++) Sm[i][j] += Bm[i][k] * Bm[j][k];
        }
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < 5; j++) {
            Sb[i][j] = 0.;
            for (int k = 0; k < 9; k++) Sb[i][j] += Bb[i][k] * Bb[j][k];
        }
}

// tri_freq_ratio: Shell3.frequency_ratio with E = rho = 1.
// Notes:
//   r = omega L_c / (2 c), omega the highest natural frequency of the free element with its lumped
//   masses m_a = p_a rho t A and rotary inertias m_a (2 A / 9 + t^2 / 12); p_a the node fractions
//   (corner angle / pi, or 1/3). r does not depend on E and rho.
// References:
//   shell3.py, Shell3.frequency_ratio and Shell3._node_fractions (torch reference).
FEX_HD inline double tri_freq_ratio(const ShellParams& P, const double xe[3][3], double t, double A, const double* bx,
                                    const double* by, const double* xl, const double* yl) {
    double p[3];                     // Shell3._node_fractions
    for (int i = 0; i < 3; i++) {
        if (P.frame == 1) { p[i] = 1. / 3.; continue; }
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        const double a[3] = {xe[j][0] - xe[i][0], xe[j][1] - xe[i][1], xe[j][2] - xe[i][2]};
        const double b[3] = {xe[k][0] - xe[i][0], xe[k][1] - xe[i][1], xe[k][2] - xe[i][2]};
        double cs = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (norm3(a) * norm3(b));
        cs = cs > 1. ? 1. : (cs < -1. ? -1. : cs);
        p[i] = acos(cs) / 3.14159265358979323846;
    }
    const double me = t * A, ie = me * (2. * A / 9. + t * t / 12.);
    double m[3], I[3], Sm[3][3], Sb[5][5];
    for (int a = 0; a < 3; a++) { m[a] = me * p[a]; I[a] = ie * p[a]; }
    tri_stiffness(P, t, A, bx, by, xl, yl, m, I, Sm, Sb);
    const double w2 = dmax(sym_eig_max<3>(Sm), sym_eig_max<5>(Sb));
    return sqrt(w2 < 0. ? 0. : w2) * tri_charlen(xe, A) / 2.;
}

// tri_dt_of: Shell3.stable_dt_of on the positions xe
// Notes: dt = L_c / c min(1, r_0 / r), r_0 the ratio of the equilateral triangle (P.dn).
// References:
//   shell3.py, Shell3.stable_dt_of (torch reference).
FEX_HD inline double tri_dt_of(const ShellParams& P, const ShellArrays& S, int e, const double xe[3][3], double A,
                               const double* bx, const double* by, const double* xl, const double* yl) {
    const double f = P.dn / tri_freq_ratio(P, xe, S.kdr[e], A, bx, by, xl, yl);
    const double dt = tri_charlen(xe, A) / P.wave * (f > 1. ? 1. : f);
    return S.dtf ? dt * S.dtf[e] : dt;
}

// sq_norm: Frobenius norm of S S, whose square root is not below the largest eigenvalue of S.
// Notes: none.
// References: none (elementary algebra).
template <int N>
FEX_HD inline double sq_norm(const double S[N][N]) {
    double q = 0.;
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            double a = 0.;
            for (int k = 0; k < N; k++) a += S[i][k] * S[k][j];
            q += a * a;
        }
    return sqrt(q);
}

// tri_dt_fallen: Shell3._stable_dt_fallen on the positions xe, S.hgv (5 per element): the first step, the nodal
// masses and the ratio of the rotary inertias of the start, for rho = 1
// Notes: dt = min(dt_0, 2 r_0 / (c omega)), omega with the current geometry and thickness and the masses of the start. The
// eigenvalues are needed only where the bound sqrt(|S S|) of the largest one does not exclude a fall.
// References:
//   shell3.py, Shell3._stable_dt_fallen (torch reference).
FEX_HD inline double tri_dt_fallen(const ShellParams& P, const ShellArrays& S, int e, double A, const double* bx,
                                   const double* by, const double* xl, const double* yl) {
    const double* s = S.hgv + 5 * e;
    const double m[3] = {s[1], s[2], s[3]}, I[3] = {s[1] * s[4], s[2] * s[4], s[3] * s[4]};
    double Sm[3][3], Sb[5][5];
    tri_stiffness(P, S.thk[e], A, bx, by, xl, yl, m, I, Sm, Sb);
    const double c = S.dtf ? P.wave / S.dtf[e] : P.wave;         // the first step has the factor of the section
    const double w0 = 2. * P.dn / (c * s[0]);
    if (sqrt(sq_norm<3>(Sm)) <= w0 * w0 && sqrt(sq_norm<5>(Sb)) <= w0 * w0) return s[0];
    const double w2m = sym_eig_max<3>(Sm), w2b = sym_eig_max<5>(Sb);
    if (!(w2m < INFINITY && w2b < INFINITY)) return 0.;          // no area
    const double d = 2. * P.dn / (c * sqrt(dmax(w2m, w2b)));
    return d < s[0] * (1. - 1e-12) ? d : s[0];
}

// tri_drill: drill penalty of the nodes (Shell3._drilling), called after the resultants: updates mdr, edrill and eint, returns
// the in-plane nodal forces and the moments about the normal (element axes)
// Notes: drill_term of fex_shell.h for three nodes; the first one has twice the stiffness, as in S3R of Abaqus.
// References:
//   shell3.py, Shell3._drilling and Shell3.drilling_stiffness (torch reference).
FEX_HD inline void tri_drill(const ShellArrays& S, int e, double fa, const double vl[3][3], const double wl[3][3],
                             const double* bx, const double* by, double dt, double* fx, double* fy, double* mz) {
    double sb = 0., sa = 0.;
    for (int a = 0; a < 3; a++) { sb += bx[a] * vl[a][1]; sa += by[a] * vl[a][0]; }
    const double spin = 0.5 * (sb - sa), off = S.off[e], k = S.hgd[e];
    double* m = S.mdr + 3 * e;
    double de = 0., sum = 0.;
    for (int a = 0; a < 3; a++) {
        const double dd = (wl[a][2] - spin) * dt * fa, old = m[a];
        m[a] = (old + (a == 0 ? 2. * k : k) * dd) * fa;
        de += 0.5 * (old + m[a]) * dd;
        mz[a] = m[a] * off;
        sum += mz[a];
    }
    de = de * off;
    S.edrill[e] = S.edrill[e] + de;
    S.eint[e] = S.eint[e] + de;
    for (int a = 0; a < 3; a++) { fx[a] = 0.5 * sum * by[a]; fy[a] = -0.5 * sum * bx[a]; }
}

// tri_element: one increment of element e (Shell3.forces)
// Notes:
//   Constant membrane strains and curvatures; displacement-gradient increments H = grad v dt. The
//   terms 1/2 vz,x^2, 1/2 vz,y^2 and vz,x vz,y of the increment are subtracted from the membrane
//   strains, and further quadratic terms for ish3n 2. Nodal forces A B^T (N, M, Q); the moment
//   about the normal is that of the drill penalty (P.drill), else zero.
// References:
//   shell3.py, Shell3.forces (torch reference); Belytschko, Lin and Tsay (1984).
template <int LAY>
FEX_HD inline void tri_element(const ShellParams& P, const ShellArrays& S, int e, double dt, double alpha) {
    double xe[3][3], vl[3][3], wl[3][3], R[3][3], bx[3], by[3], xl[3], yl[3];
    for (int a = 0; a < 3; a++) {
        const int nd = S.conn[3 * e + a];
        for (int i = 0; i < 3; i++) xe[a][i] = S.X0[3 * nd + i] + S.u[3 * nd + i];
    }
    const double A = tri_geometry(xe, R, bx, by, xl, yl);
    TriShear c;
    tri_shear(bx, by, xl, yl, c);
    for (int a = 0; a < 3; a++) {
        const double *v = S.v + 3 * S.conn[3 * e + a], *w = S.w + 3 * S.conn[3 * e + a];
        for (int i = 0; i < 3; i++) {
            vl[a][i] = R[i][0] * v[0] + R[i][1] * v[1] + R[i][2] * v[2];
            wl[a][i] = R[i][0] * w[0] + R[i][1] * w[1] + R[i][2] * w[2];
        }
    }
    double hxx = 0., hxy = 0., hyx = 0., hyy = 0., hzx = 0., hzy = 0.;
    double kxx = 0., kyy = 0., kxy = 0., sx = 0., sy = 0.;
    for (int a = 0; a < 3; a++) {
        const double wx = wl[a][0], wy = wl[a][1];
        hxx += bx[a] * vl[a][0]; hxy += by[a] * vl[a][0];
        hyx += bx[a] * vl[a][1]; hyy += by[a] * vl[a][1];
        hzx += bx[a] * vl[a][2]; hzy += by[a] * vl[a][2];
        kxx += bx[a] * wy; kyy += by[a] * wx; kxy += by[a] * wy - bx[a] * wx;
        sx += c.cxx[a] * wx + c.cxy[a] * wy;
        sy += c.cyx[a] * wx + c.cyy[a] * wy;
    }
    hxx *= dt; hxy *= dt; hyx *= dt; hyy *= dt; hzx *= dt; hzy *= dt;
    double de[3] = {hxx - 0.5 * hzx * hzx, hyy - 0.5 * hzy * hzy, hxy + hyx - hzx * hzy};
    if (P.ishell == 2) {   // ish3n
        de[0] = de[0] - 0.5 * (hyx * hyx);
        de[1] = de[1] - 0.5 * (hxy * hxy);
        de[2] = de[2] - 0.5 * (hxx * hxy + hyy * hyx);
    }
    double dk[3] = {kxx * dt, -kyy * dt, kxy * dt};
    double dg[2] = {hzx + sx * dt, hzy + sy * dt};
    double Nn[3], Mn[3], Qn[2];
    PlasticFactors pf;
    const bool act = resultants<LAY>(P, S, e, de, dk, dg, A, dt, alpha, Nn, Mn, Qn, pf, 0, tri_charlen(xe, A));
    const double fa = act ? 1. : 0.;
    if (S.kbv) {
        double n, m;
        bulk_viscosity<3>(S, e, xl, yl, A, dt, de, dk, n, m);
        Nn[0] += n; Nn[1] += n; Mn[0] += m; Mn[1] += m;
    }
    double dfx[3] = {0., 0., 0.}, dfy[3] = {0., 0., 0.}, dmz[3] = {0., 0., 0.};
    if (P.drill > 0.) tri_drill(S, e, fa, vl, wl, bx, by, dt, dfx, dfy, dmz);
    double* f = S.fe + 18 * e;
    for (int a = 0; a < 3; a++) {   // A B^T (N, M, Q), to global axes
        const double fx = (A * (Nn[0] * bx[a] + Nn[2] * by[a]) + dfx[a]) * fa;
        const double fy = (A * (Nn[2] * bx[a] + Nn[1] * by[a]) + dfy[a]) * fa;
        const double fz = A * (Qn[0] * bx[a] + Qn[1] * by[a]) * fa;
        const double mx = A * (-Mn[1] * by[a] - Mn[2] * bx[a] + Qn[0] * c.cxx[a] + Qn[1] * c.cyx[a]) * fa;
        const double my = A * (Mn[0] * bx[a] + Mn[2] * by[a] + Qn[0] * c.cxy[a] + Qn[1] * c.cyy[a]) * fa;
        for (int i = 0; i < 3; i++) {
            f[6 * a + i] = R[0][i] * fx + R[1][i] * fy + R[2][i] * fz;
            f[6 * a + 3 + i] = R[0][i] * mx + R[1][i] * my + R[2][i] * (dmz[a] * fa);
        }
    }
    if (P.dtdel > 0. || P.dtrel > 0.) {   // time-step deletion (Shell4._delete_small_dt)
        double dte = act ? tri_dt_of(P, S, e, xe, A, bx, by, xl, yl) : INFINITY;
        del_small_dt(S, e, act, P.dtrel > 0. ? dmax(P.dtdel, P.dtrel * S.estab[e]) : P.dtdel, dte);
        S.dte[e] = dte;
    } else if (S.hgv) {
        S.dte[e] = act ? tri_dt_fallen(P, S, e, A, bx, by, xl, yl) : S.hgv[5 * e];
    }
}

// tri_dt: element time step on the current geometry (Shell3._stable_dt_current_opt, Shell3._stable_dt_fallen)
// Notes: a deleted element has INFINITY with the time-step options and its first step without them.
// References:
//   shell3.py, Shell3._stable_dt_current_opt, Shell3._stable_dt_fallen (torch reference).
FEX_HD inline void tri_dt(const ShellParams& P, const ShellArrays& S, int e) {
    double xe[3][3], R[3][3], bx[3], by[3], xl[3], yl[3];
    for (int a = 0; a < 3; a++) {
        const int nd = S.conn[3 * e + a];
        for (int i = 0; i < 3; i++) xe[a][i] = S.X0[3 * nd + i] + S.u[3 * nd + i];
    }
    const double A = tri_geometry(xe, R, bx, by, xl, yl);
    if (S.hgv) S.dte[e] = S.active[e] ? tri_dt_fallen(P, S, e, A, bx, by, xl, yl) : S.hgv[5 * e];
    else S.dte[e] = S.active[e] ? tri_dt_of(P, S, e, xe, A, bx, by, xl, yl) : INFINITY;
}

}  // namespace fexs
