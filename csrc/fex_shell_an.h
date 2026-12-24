// =======================================================================================
// fex_shell_an.h: anisotropic sheet plasticity in plane stress (template instance LAY = 5 of
// fex_shell.h, alone or in a FailureMaterial; included by fex_shell_fm.h).
//
// Port of the torch reference (theory and references in its docstrings):
//   crashproof/explicit/anisotropic.py  AnisotropicPlaneStress.update / _rate / _return_hill /
//                                       _return_general / _return_nested / _inner, HillYield,
//                                       Barlat89Yield, Yld2000Yield, _pair, SwiftHardening,
//                                       SwiftVoceHardening
// one point per call, so the loops over the unconverged points of the batch are plain loops here.
// The torch gradients and Hessians of Barlat 1989 and Yld2000-2d come from automatic
// differentiation; here they are the closed forms at an_derivatives. Both returns converge to the
// same tolerance (tol, 1e-12 relative), so the results agree to that and not to the last bits.
// =======================================================================================
#pragma once
#include "fex_solid.h"

namespace fexs {

// Settings of an AnisotropicPlaneStress (in ShellMat, device buffer of the block).
//   yk       0 HillYield, 1 Barlat89Yield / Yld2000Yield;  gen  1: general return
//            (return_map 'general' or not Hill)
//   hk       hardening: 0 Johnson-Cook or tabulated (SolidMat of the ShellMat), 1 SwiftHardening,
//            2 SwiftVoceHardening;  hbn  1: the hardening has b, n and icc (Johnson-Cook), whose
//            slope the QEPH hourglass control takes at ep + 1e-7
//   rk       rate: 0 'element', 1 'principal', 2 'max_component', 3 'plastic'
//   tens     1: tension softening, eps_t, eps_m
//   ce, er   modulus k = 1 - (1 - er)(1 - exp(-ce ep)), er = e_inf / E (ce 0: constant)
//   A11, A22, A1122, A12   Hill coefficients;  B, Bi, lam  eigenbasis of the Hill return
//            (rows of _B, _Binv; _lam)
//   m        exponent; the other yield functions in the common form
//            2 phi^m = ca pair(c, u_a) + cb (4 u_b)^(m/2),  c = k0 s11 + k1 s22,
//            u = (w0 s11 + w1 s22)^2 + (w2 s12)^2 with w = wa, wb;  pair(c, u) =
//            |c + sqrt(u)|^m + |c - sqrt(u)|^m;  b2, b4, b6  binomial coefficients of its series
//   rho      YieldFunction.rho_max (bracket of the nested return)
//   h        Swift: A, eps0, n, sig_max, m, eps_dot0;  Swift-Voce: al, A, eps0, n, K0, Q, beta, rate
//            dependent (0/1), 1/p, c
struct AnMat {
    int yk, gen, hk, hbn, rk, tens, maxit;
    double eps_t, eps_m, ce, er, eps_max, tol;
    double A11, A22, A1122, A12, B[9], Bi[9], lam[3];
    double m, ca, cb, k0, k1, wa[3], wb[3], b2, b4, b6, rho;
    double h[10];
};
constexpr int NANMAT = 7 + 6 + 4 + 9 + 9 + 3 + 15 + 10;   // its entries of the settings vector, in this order

// an_rate_factor: strain-rate factor q of the flow stress (rate_factor of the hardening classes).
// Notes:
//   hk 0: that of the Johnson-Cook or tabulated hardening. hk 1 (Swift): q = max(rate, eps_dot0)^m,
//   1 for m = 0. hk 2 (Swift-Voce): q = 1 + (max(rate, 0) / c)^(1/p). Rates in 1/time.
// References:
//   anisotropic.py, SwiftHardening.rate_factor and SwiftVoceHardening.rate_factor (torch
//   reference); Cowper and Symonds for the factor of hk 2.
FEX_HD inline double an_rate_factor(const AnMat& Y, const fexv::SolidMat& M, double rate) {
    const double* h = Y.h;
    if (Y.hk == 0) return fexv::rate_factor(M, rate);
    if (Y.hk == 1) return h[4] == 0. ? 1. : pow(rate < h[5] ? h[5] : rate, h[4]);
    return h[7] == 0. ? 1. : 1. + pow((rate < 0. ? 0. : rate) / h[9], h[8]);
}
// an_hard: flow stress s and slope H = ds/dep at the plastic strain ep and the rate factor q.
// Notes:
//   hk 1: s = A (ep + eps0)^n q, limited to sig_max (then H = 0); ep + eps0 is clamped at 1e-12.
//   hk 2: s = [al A (ep + eps0)^n + (1 - al)(K0 + Q (1 - exp(-beta ep)))] q.
// References:
//   anisotropic.py, SwiftHardening.flow and SwiftVoceHardening.flow (torch reference); Swift
//   (1952).
FEX_HD inline void an_hard(const AnMat& Y, const fexv::SolidMat& M, const double* tab, double ep, double q,
                           double& s, double& H) {
    const double* h = Y.h;
    if (Y.hk == 0) {
        fexv::flow(M, tab, ep, q, s, H);
    } else if (Y.hk == 1) {
        const double e = ep + h[1] < 1e-12 ? 1e-12 : ep + h[1];
        s = h[0] * pow(e, h[2]) * q;
        H = h[2] * h[0] * q * pow(e, h[2] - 1.);
        if (s >= h[3]) { s = h[3]; H = 0.; }
    } else {
        const double e = ep + h[2];
        const double sw = e > 0. ? h[1] * pow(e, h[3]) : 0., dsw = e > 0. ? h[3] * h[1] * pow(e, h[3] - 1.) : 0.;
        const double ex = exp(-h[6] * ep);
        s = (h[0] * sw + (1. - h[0]) * (h[4] + h[5] * (1. - ex))) * q;
        H = (h[0] * dsw + (1. - h[0]) * h[5] * h[6] * ex) * q;
    }
}
// an_flow: flow stress and slope of an_hard times the factor fac of the tension softening.
// Notes: s is not below 1e-20, so the divisions of the returns stay finite.
// References:
//   anisotropic.py, AnisotropicPlaneStress._flow (torch reference).
FEX_HD inline void an_flow(const AnMat& Y, const fexv::SolidMat& M, const double* tab, double ep, double q,
                           double fac, double& s, double& H) {   // AnisotropicPlaneStress._flow
    an_hard(Y, M, tab, ep, q, s, H);
    s = s * fac;
    H = H * fac;
    if (s < 1e-20) s = 1e-20;
}

// _pair and its derivatives with respect to c and u (all: values and derivatives, else value only)
struct AnPair { double P, c, u, cc, cu, uu; };
// an_pair: pair(c, u) = |c + sqrt(u)|^m + |c - sqrt(u)|^m; r out: value P and, with all, the
// derivatives c, u, cc, cu, uu.
// Notes:
//   For u < 1e-6 c^2 the odd powers of sqrt(u) cancel, and the even series
//   2 |c|^m (1 + b2 t + b4 t^2 + b6 t^3), t = u / c^2, avoids the loss of digits in the derivatives
//   with respect to u. Otherwise the derivatives are those of the two powers. u is clamped at
//   1e-280.
// References:
//   anisotropic.py, _pair (torch reference).
FEX_HD inline void an_pair(const AnMat& Y, double c, double u, bool all, AnPair& r) {
    const double a = Y.m;
    if (u < 1e-6 * c * c) {   // even series in sqrt(u) / c
        const double t = u / (c * c), ac = fabs(c), sg = c < 0. ? -1. : 1.;
        const double S = 1. + Y.b2 * t + Y.b4 * (t * t) + Y.b6 * (t * t * t);
        r.P = 2. * pow(ac, a) * S;
        if (!all) return;
        const double S1 = Y.b2 + 2. * Y.b4 * t + 3. * Y.b6 * (t * t), S2 = 2. * Y.b4 + 6. * Y.b6 * t;
        const double p2 = 2. * pow(ac, a - 2.);
        const double g = a * S - 2. * t * S1, dg = (a - 2.) * S1 - 2. * t * S2;
        r.c = p2 * c * g;
        r.u = p2 * S1;
        r.cc = p2 * ((a - 1.) * g - 2. * t * dg);
        r.cu = p2 * sg / ac * dg;
        r.uu = p2 / (c * c) * S2;
        return;
    }
    const double ud = u < 1e-280 ? 1e-280 : u, R = sqrt(ud);
    const double x = c + R, y = c - R, ax = fabs(x), ay = fabs(y);
    r.P = pow(ax, a) + pow(ay, a);
    if (!all) return;
    const double x2 = pow(ax, a - 2.), y2 = pow(ay, a - 2.);
    const double x1 = x2 * x, y1 = y2 * y;
    r.c = a * (x1 + y1);
    r.cc = a * (a - 1.) * (x2 + y2);
    if (u < 1e-280) { r.u = 0.; r.cu = 0.; r.uu = 0.; return; }   // clamped: no dependence on u
    const double pR = a * (x1 - y1);
    r.u = pR / (2. * R);
    r.cu = a * (a - 1.) * (x2 - y2) / (2. * R);
    r.uu = (r.cc - pR / R) / (4. * ud);
}

// an_quad: quadratic form (w0 s11 + w1 s22)^2 + (w2 s12)^2 of the yield functions.
// Notes: the argument u of an_pair, for w = wa, wb (AnMat).
// References:
//   anisotropic.py, Barlat89Yield.phi and Yld2000Yield.phi (torch reference).
FEX_HD inline double an_quad(const double* w, const double* s) {
    const double p = w[0] * s[0] + w[1] * s[1], t = w[2] * s[2];
    return p * p + t * t;
}
// an_phi: equivalent stress phi(s) of the yield function (YieldFunction.phi).
// Notes:
//   Hill: phi^2 = A11 s11^2 + A22 s22^2 - A1122 s11 s22 + A12 s12^2.
//   Barlat 1989, Yld2000-2d: 2 phi^m = ca pair(c, u_a) + cb (4 u_b)^(m/2) (AnMat).
// References:
//   anisotropic.py, HillYield.phi, Barlat89Yield.phi, Yld2000Yield.phi (torch reference); Hill
//   (1948); Barlat and Lian (1989); Barlat et al. (2003).
FEX_HD inline double an_phi(const AnMat& Y, const double* s) {
    if (Y.yk == 0) {
        const double f = Y.A11 * (s[0] * s[0]) + Y.A22 * (s[1] * s[1]) - Y.A1122 * s[0] * s[1] + Y.A12 * (s[2] * s[2]);
        return sqrt(f < 0. ? 0. : f);
    }
    AnPair r;
    an_pair(Y, Y.k0 * s[0] + Y.k1 * s[1], an_quad(Y.wa, s), false, r);
    const double u4 = 4. * an_quad(Y.wb, s);
    return pow(0.5 * (Y.ca * r.P + Y.cb * pow(u4 < 1e-280 ? 1e-280 : u4, 0.5 * Y.m)), 1. / Y.m);
}

// an_derivatives: equivalent stress f, gradient g (3) and Hessian H (6: 11 22 33 12 13 23) at s.
// Barlat 1989 and Yld2000-2d at x = s / sc, sc = max |s_i|, as YieldFunction.derivatives. With
// F = ca P(c, u_a) + cb (4 u_b)^(m/2) and phi = (F/2)^(1/m):
//   grad phi = phi / (m F) grad F
//   hess phi = phi / (m F) (hess F + (1/m - 1) / F grad F grad F^T)
//   grad F = ca (P_c k + P_u grad u_a) + cb C' grad u_b,  C = (4 u_b)^(m/2)
//   hess F = ca (P_cc k k^T + P_cu (k grad u_a^T + grad u_a k^T) + P_uu grad u_a grad u_a^T + P_u hess u_a)
//            + cb (C'' grad u_b grad u_b^T + C' hess u_b)
// Notes:
//   Hill, with P the matrix of phi^2 = s . P s: g = P s / phi, H = (P - g g^T) / phi. The scaling
//   by sc keeps the powers of the other functions in range: phi is homogeneous of degree 1, so g
//   does not change and H is divided by sc.
// References:
//   anisotropic.py, YieldFunction.derivatives and HillYield.derivatives (torch reference).
FEX_HD inline void an_derivatives(const AnMat& Y, const double* s, double& f, double* g, double* H) {
    if (Y.yk == 0) {
        const double P01 = -0.5 * Y.A1122;
        const double p[3] = {s[0] * Y.A11 + s[1] * P01, s[0] * P01 + s[1] * Y.A22, s[2] * Y.A12};
        const double q = p[0] * s[0] + p[1] * s[1] + p[2] * s[2];
        f = sqrt(q < 1e-300 ? 1e-300 : q);
        for (int i = 0; i < 3; i++) g[i] = p[i] / f;
        H[0] = (Y.A11 - g[0] * g[0]) / f; H[1] = (Y.A22 - g[1] * g[1]) / f; H[2] = (Y.A12 - g[2] * g[2]) / f;
        H[3] = (P01 - g[0] * g[1]) / f; H[4] = -g[0] * g[2] / f; H[5] = -g[1] * g[2] / f;
        return;
    }
    const double m = Y.m;
    double sc = fabs(s[0]);
    for (int i = 1; i < 3; i++) sc = fabs(s[i]) > sc ? fabs(s[i]) : sc;
    if (sc < 1e-300) sc = 1e-300;
    const double x[3] = {s[0] / sc, s[1] / sc, s[2] / sc};
    const double *a = Y.wa, *b = Y.wb;
    const double pa = a[0] * x[0] + a[1] * x[1], pb = b[0] * x[0] + b[1] * x[1];
    const double ga[3] = {2. * pa * a[0], 2. * pa * a[1], 2. * (a[2] * a[2]) * x[2]};
    const double gb[3] = {2. * pb * b[0], 2. * pb * b[1], 2. * (b[2] * b[2]) * x[2]};
    const double ha[4] = {2. * a[0] * a[0], 2. * a[1] * a[1], 2. * a[2] * a[2], 2. * a[0] * a[1]};
    const double hb[4] = {2. * b[0] * b[0], 2. * b[1] * b[1], 2. * b[2] * b[2], 2. * b[0] * b[1]};
    const double k[3] = {Y.k0, Y.k1, 0.};
    AnPair r;
    an_pair(Y, k[0] * x[0] + k[1] * x[1], an_quad(a, x), true, r);
    const double u4 = 4. * an_quad(b, x);
    const bool on = u4 >= 1e-280;
    const double C = pow(on ? u4 : 1e-280, 0.5 * m);
    const double C1 = on ? 2. * m * C / u4 : 0., C2 = on ? 8. * m * (0.5 * m - 1.) * C / u4 / u4 : 0.;
    const double F = Y.ca * r.P + Y.cb * C;
    double G[3];
    for (int i = 0; i < 3; i++) G[i] = Y.ca * (r.c * k[i] + r.u * ga[i]) + Y.cb * C1 * gb[i];
    f = pow(0.5 * F, 1. / m);
    const double c0 = f / (m * F), c1 = (1. / m - 1.) / F;
    const int I[6] = {0, 1, 2, 0, 0, 1}, J[6] = {0, 1, 2, 1, 2, 2};
    for (int n = 0; n < 6; n++) {
        const int i = I[n], j = J[n];
        double h = Y.ca * (r.cc * k[i] * k[j] + r.cu * (k[i] * ga[j] + ga[i] * k[j]) + r.uu * ga[i] * ga[j])
                   + Y.cb * C2 * gb[i] * gb[j];
        if (n < 4) h += Y.ca * r.u * ha[n] + Y.cb * C1 * hb[n];
        H[n] = c0 * (h + c1 * G[i] * G[j]) / sc;
    }
    for (int i = 0; i < 3; i++) g[i] = c0 * G[i];
    f = f * sc;
}

// Elasticity of the increment (modulus factor k): C v, C^-1 v
struct AnEl { double A, nu, G, E; };
// an_C: elastic stress r = C v of the strain v (11, 22, 12, engineering shear).
// Notes: plane stress, r = (A (v1 + nu v2), A (nu v1 + v2), G v3), A = E / (1 - nu^2).
// References:
//   anisotropic.py, AnisotropicPlaneStress._Capply (torch reference).
FEX_HD inline void an_C(const AnEl& e, const double* v, double* r) {
    const double a = e.A * (v[0] + e.nu * v[1]), b = e.A * (e.nu * v[0] + v[1]);
    r[0] = a; r[1] = b; r[2] = e.G * v[2];
}
// an_Ci: elastic strain r = C^-1 v of the stress v (11, 22, 12).
// Notes: r = ((v1 - nu v2) / E, (v2 - nu v1) / E, v3 / G).
// References:
//   anisotropic.py, AnisotropicPlaneStress._Cinv (torch reference).
FEX_HD inline void an_Ci(const AnEl& e, const double* v, double* r) {
    const double a = (v[0] - e.nu * v[1]) / e.E, b = (v[1] - e.nu * v[0]) / e.E;
    r[0] = a; r[1] = b; r[2] = v[2] / e.G;
}
// dot3: scalar product of two vectors.
// Notes: summed from the first to the last component.
// References: none (elementary algebra).
FEX_HD inline double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// lin_solve: A x = b in place (n <= 4, Gaussian elimination with partial pivoting; x in b)
// Notes: A is overwritten; no check of a singular matrix (the division then gives inf or NaN).
// References: none (elementary algebra).
template <int N>
FEX_HD inline void lin_solve(double A[N][N], double* b) {
    for (int c = 0; c < N; c++) {
        int p = c;
        for (int i = c + 1; i < N; i++) if (fabs(A[i][c]) > fabs(A[p][c])) p = i;
        if (p != c) {
            for (int j = c; j < N; j++) { const double t = A[c][j]; A[c][j] = A[p][j]; A[p][j] = t; }
            const double t = b[c]; b[c] = b[p]; b[p] = t;
        }
        for (int i = c + 1; i < N; i++) {
            const double l = A[i][c] / A[c][c];
            for (int j = c + 1; j < N; j++) A[i][j] -= l * A[c][j];
            b[i] -= l * b[c];
        }
    }
    for (int i = N - 1; i >= 0; i--) {
        for (int j = i + 1; j < N; j++) b[i] -= A[i][j] * b[j];
        b[i] /= A[i][i];
    }
}

// an_jac: matrix J = I + dl C H (H the Hessian in the order of an_derivatives).
// Notes: Jacobian with respect to s of the residual s - s_t + dl C grad phi(s).
// References:
//   anisotropic.py, AnisotropicPlaneStress._inner (torch reference).
FEX_HD inline void an_jac(const AnEl& e, double dl, const double* H, double J[3][3]) {
    const double hc[3][3] = {{H[0], H[3], H[4]}, {H[3], H[1], H[5]}, {H[4], H[5], H[2]}};
    for (int j = 0; j < 3; j++) {
        const double v[3] = {hc[0][j], hc[1][j], hc[2][j]};
        double r[3];
        an_C(e, v, r);
        for (int i = 0; i < 3; i++) J[i][j] = (i == j ? 1. : 0.) + dl * r[i];
    }
}

// Return point data: trial stress, plastic strain, rate factor, tension factor, flow stress and slope
// of the start, phi of the trial stress
struct AnRet {
    const double* st;
    double ep, q, fac, sy0, H0, ftr;
};

// _return_hill: stress sig, plastic strain increment dep, in-plane trace trp, flow stress syn
// Notes:
//   In the eigenbasis of the return (y = B^-1 s_t) the stress is y_i / (1 + x k lam_i),
//   x = dep / phi, so phi^2(x) = sum lam_i y_i^2 / (1 + x k lam_i)^2 and one scalar equation
//   phi(x) = sigma_y(ep + x phi(x)) remains. Newton safeguarded by bisection on the bracket
//   0 .. (phi_t / sy0 - 1) / (k lam_min), widened when the flow stress falls (tension softening).
// References:
//   anisotropic.py, AnisotropicPlaneStress._return_hill (torch reference); Simo and Taylor (1986).
FEX_HD inline void an_return_hill(const AnMat& Y, const fexv::SolidMat& M, const double* tab, const AnEl& e, double k,
                                  const AnRet& R, double* sig, double& dep, double& trp, double& syn) {
    const double P01 = -0.5 * Y.A1122;
    double y[3], y2[3], kl[3], g[3], Cg[3];
    for (int i = 0; i < 3; i++) {
        y[i] = dot3(Y.Bi + 3 * i, R.st);
        y2[i] = y[i] * y[i];
        kl[i] = k * Y.lam[i];
    }
    g[0] = (R.st[0] * Y.A11 + R.st[1] * P01) / R.ftr;
    g[1] = (R.st[0] * P01 + R.st[1] * Y.A22) / R.ftr;
    g[2] = R.st[2] * Y.A12 / R.ftr;
    an_C(e, g, Cg);
    const double lmin = dmin(Y.lam[0], dmin(Y.lam[1], Y.lam[2]));
    double lo = 0., hi = (R.ftr / R.sy0 - 1.) / (k * lmin);
    double x = (R.ftr - R.sy0) / (dot3(g, Cg) + (R.H0 < 0. ? 0. : R.H0)) / R.sy0;
    x = x > 0.5 * hi ? 0.5 * hi : x;
    for (int it = 0; it < Y.maxit; it++) {
        double a = 0., b = 0., sy, Hs;
        for (int i = 0; i < 3; i++) {
            const double d = 1. + x * kl[i];
            a += Y.lam[i] * y2[i] / (d * d);
            b += Y.lam[i] * kl[i] * y2[i] / (d * d * d);
        }
        const double f = sqrt(a), df = -b / f;
        an_flow(Y, M, tab, R.ep + x * f, R.q, R.fac, sy, Hs);
        const double res = f - sy;
        if (!(fabs(res) > Y.tol * sy)) break;
        if (res > 0.) lo = x;
        if (res < 0.) hi = x;
        if (res > 0. && x >= hi) hi = 2. * hi + 1e-30;   // softening beyond the bracket
        double xn = x - res / (df - Hs * (f + x * df));
        if (!((xn > lo) && (xn < hi))) xn = 0.5 * (lo + hi);
        x = xn;
    }
    double a = 0., z[3];
    for (int i = 0; i < 3; i++) {
        const double d = 1. + x * kl[i];
        z[i] = y[i] / d;
        a += Y.lam[i] * y2[i] / (d * d);
    }
    for (int i = 0; i < 3; i++) sig[i] = dot3(Y.B + 3 * i, z);
    const double f = sqrt(a);
    dep = x * f;
    trp = x * ((sig[0] * Y.A11 + sig[1] * P01) + (sig[0] * P01 + sig[1] * Y.A22));
    syn = f;
}

// _inner: stress minimising Psi for the plastic multiplier dl, from sig (in place)
// Notes:
//   Psi(s) = 1/2 (s - s_t) . C^-1 (s - s_t) + dl phi(s), convex for a convex phi. Newton on
//   r = s - s_t + dl C grad phi = 0, |r| <= 1e-13 |s_t|, with a line search: sufficient decrease of
//   Psi (1e-4) and phi at most halved per step.
// References:
//   anisotropic.py, AnisotropicPlaneStress._inner (torch reference).
FEX_HD inline void an_inner(const AnMat& Y, const AnEl& e, const double* st, double dl, double* sig) {
    double stm = fabs(st[0]);
    for (int i = 1; i < 3; i++) stm = fabs(st[i]) > stm ? fabs(st[i]) : stm;
    if (stm < 1e-300) stm = 1e-300;
    for (int it = 0; it < Y.maxit; it++) {
        double f, g[3], H[6], Cg[3], r[3], d[3], J[3][3], v[3], w[3];
        an_derivatives(Y, sig, f, g, H);
        an_C(e, g, Cg);
        double rm = 0.;
        for (int i = 0; i < 3; i++) {
            r[i] = sig[i] - st[i] + dl * Cg[i];
            rm = fabs(r[i]) > rm ? fabs(r[i]) : rm;
        }
        if (!(rm > 1e-13 * stm)) return;
        an_jac(e, dl, H, J);
        for (int i = 0; i < 3; i++) d[i] = r[i];
        lin_solve<3>(J, d);
        for (int i = 0; i < 3; i++) { d[i] = -d[i]; v[i] = sig[i] - st[i]; }
        an_Ci(e, v, w);
        const double psi0 = 0.5 * dot3(v, w) + dl * f;
        an_Ci(e, r, w);
        const double slope = dot3(w, d);
        double step = 1., tr[3];
        bool ok = false;
        for (int j = 0; j < 40; j++) {   // sufficient decrease, phi at most halved per step
            for (int i = 0; i < 3; i++) { tr[i] = sig[i] + step * d[i]; v[i] = tr[i] - st[i]; }
            const double ft = an_phi(Y, tr);
            an_Ci(e, v, w);
            const double pt = 0.5 * dot3(v, w) + dl * ft;
            ok = (pt <= psi0 + 1e-4 * step * slope) && (ft >= 0.5 * f);
            if (ok) break;
            step = 0.5 * step;
        }
        if (!ok) return;                 // round-off floor
        for (int i = 0; i < 3; i++) sig[i] = tr[i];
    }
}

// _return_nested: Newton safeguarded by bisection on the multiplier, an_inner for the stress
// Notes:
//   Outer equation phi(s(dl)) - sigma_y(ep + dl) = 0, slope -g . (I + dl C H)^-1 C g - H'.
//   Bracket 0 .. (phi_t - sy0) rho^2 / G, widened when the flow stress falls.
// References:
//   anisotropic.py, AnisotropicPlaneStress._return_nested (torch reference).
FEX_HD inline void an_return_nested(const AnMat& Y, const fexv::SolidMat& M, const double* tab, const AnEl& e,
                                    const AnRet& R, double* sig, double& dl) {
    double f, g[3], H[6], Cg[3];
    double lo = 0., hi = (R.ftr - R.sy0) * (Y.rho * Y.rho) / e.G;
    an_derivatives(Y, R.st, f, g, H);
    an_C(e, g, Cg);
    dl = (R.ftr - R.sy0) / (dot3(g, Cg) + (R.H0 < 0. ? 0. : R.H0));
    dl = dl > 0.5 * hi ? 0.5 * hi : dl;
    for (int i = 0; i < 3; i++) sig[i] = R.st[i];
    for (int it = 0; it < Y.maxit; it++) {
        double sy, Hs, J[3][3];
        an_inner(Y, e, R.st, dl, sig);
        an_derivatives(Y, sig, f, g, H);
        an_flow(Y, M, tab, R.ep + dl, R.q, R.fac, sy, Hs);
        const double res = f - sy;
        if (!(fabs(res) > Y.tol * sy)) return;
        if (res > 0.) lo = dl;
        if (res < 0.) hi = dl;
        if (res > 0. && dl >= hi) hi = 2. * hi + 1e-30;
        an_jac(e, dl, H, J);
        an_C(e, g, Cg);
        lin_solve<3>(J, Cg);
        const double dres = -dot3(g, Cg) - Hs;
        double dn = dl - res / dres;
        if (!((dn > lo) && (dn < hi))) dn = 0.5 * (lo + hi);
        dl = dn;
    }
    an_inner(Y, e, R.st, dl, sig);
}

// residuals of _return_general at the stress S and the multiplier D (resid)
struct AnRes { double r1[3], r2, mer, f, g[3], H[6], sy, Hs; };
// an_resid: residuals of an_return_general at the stress S and the multiplier D (resid).
// Notes:
//   r1 = C^-1 (S - s_t) + D grad phi, r2 = phi - sigma_y(ep + D); the merit function is
//   mer = |w1 r1|^2 + (r2 / sy0)^2, w1 = E / sy0.
// References:
//   anisotropic.py, AnisotropicPlaneStress._return_general (torch reference).
FEX_HD inline void an_resid(const AnMat& Y, const fexv::SolidMat& M, const double* tab, const AnEl& e, const AnRet& R,
                            double w1, const double* S, double D, AnRes& o) {
    an_derivatives(Y, S, o.f, o.g, o.H);
    an_flow(Y, M, tab, R.ep + D, R.q, R.fac, o.sy, o.Hs);
    const double v[3] = {S[0] - R.st[0], S[1] - R.st[1], S[2] - R.st[2]};
    an_Ci(e, v, o.r1);
    o.mer = 0.;
    for (int i = 0; i < 3; i++) { o.r1[i] = o.r1[i] + D * o.g[i]; o.mer += (w1 * o.r1[i]) * (w1 * o.r1[i]); }
    o.r2 = o.f - o.sy;
    o.mer += (o.r2 / R.sy0) * (o.r2 / R.sy0);
}

// _return_general: Newton on (stress, multiplier) with a line search, else the nested iteration
// Notes:
//   Closest-point projection. Start: the trial stress scaled to the flow stress. The Newton matrix
//   is [[C^-1 + dl H, g], [g^T, -H']]; a step is halved until the merit function decreases and phi
//   stays above 0.1 sy0. trp = dl (g1 + g2).
// References:
//   anisotropic.py, AnisotropicPlaneStress._return_general (torch reference); Simo and Taylor
//   (1986).
FEX_HD inline void an_return_general(const AnMat& Y, const fexv::SolidMat& M, const double* tab, const AnEl& e,
                                     const AnRet& R, double* sig, double& dep, double& trp, double& syn) {
    double f, g[3], H[6], Cg[3];
    for (int i = 0; i < 3; i++) sig[i] = R.st[i] * (R.sy0 / R.ftr);
    an_derivatives(Y, sig, f, g, H);
    an_C(e, g, Cg);
    double dl = (R.ftr - R.sy0) / (dot3(g, Cg) + (R.H0 < 0. ? 0. : R.H0));
    const double w1 = e.E / R.sy0;
    const double c00 = 1. / e.E, c01 = -e.nu / e.E, c22 = 1. / e.G;
    bool done = false;
    AnRes o;
    an_resid(Y, M, tab, e, R, w1, sig, dl, o);
    for (int it = 0; it < Y.maxit; it++) {
        double rm = 0.;
        for (int i = 0; i < 3; i++) rm = fabs(w1 * o.r1[i]) > rm ? fabs(w1 * o.r1[i]) : rm;
        done = fabs(o.r2) <= Y.tol * o.sy && rm <= 10. * Y.tol;
        if (done) break;
        double J[4][4] = {{c00 + dl * o.H[0], c01 + dl * o.H[3], dl * o.H[4], o.g[0]},
                          {c01 + dl * o.H[3], c00 + dl * o.H[1], dl * o.H[5], o.g[1]},
                          {dl * o.H[4], dl * o.H[5], c22 + dl * o.H[2], o.g[2]},
                          {o.g[0], o.g[1], o.g[2], -o.Hs}};
        double d[4] = {o.r1[0], o.r1[1], o.r1[2], o.r2};
        lin_solve<4>(J, d);
        const double mer0 = o.mer;
        double step = 1., Sn[3], Dn = 0.;
        bool ok = false;
        for (int j = 0; j < 30; j++) {
            for (int i = 0; i < 3; i++) Sn[i] = sig[i] - step * d[i];
            Dn = dl - step * d[3];
            Dn = Dn < 0. ? 0. : Dn;
            an_resid(Y, M, tab, e, R, w1, Sn, Dn, o);
            ok = (o.mer < (1. - 1e-4 * step) * mer0) && (o.f > 0.1 * R.sy0);
            if (ok) break;
            step = 0.5 * step;
        }
        if (!ok) break;
        for (int i = 0; i < 3; i++) sig[i] = Sn[i];
        dl = Dn;
    }
    if (!done) an_return_nested(Y, M, tab, e, R, sig, dl);
    an_derivatives(Y, sig, f, g, H);
    dep = dl;
    trp = dl * (g[0] + g[1]);
    syn = f;
}

// an_update: AnisotropicPlaneStress.update of one point, arguments as ps_update; c, sn cosine and
// sine of the angle of the rolling direction; sv, sv1 (6,)
// Notes:
//   Increment and stress are rotated to the orthotropy axes and the new stress back. The elastic
//   constants are multiplied by k = 1 - (1 - er)(1 - exp(-ce ep)). Tension softening:
//   fac = (eps_m - e1) / (eps_m - eps_t) in [0, 1], e1 the largest principal total strain.
//   de33 = (-nu (d11 + d22) - (1 - 2 nu) trp) / (1 - nu), trp the in-plane trace of the plastic
//   strain increment. dener = 1/2 (s_o + s) . (d - C^-1 ds). Without flow stress left the stress is
//   set to 0 (_return_zero).
// References:
//   anisotropic.py, AnisotropicPlaneStress.update and _rate (torch reference).
FEX_HD inline void an_update(const PSMat& M, const AnMat& Y, const fexv::SolidMat& Hd, const double* tab,
                             const double* d, const double* sg, double c, double sn, const double* sv, double dt,
                             double epsd, double alpha, double* s, double* sv1, double& dener, double& de33,
                             bool& yld) {
    const double nu = M.nu, cs = c * sn, c2 = c * c, s2 = sn * sn;
    // rotate_strain, rotate_stress to the orthotropy axes
    const double dl[3] = {c2 * d[0] + s2 * d[1] + cs * d[2], s2 * d[0] + c2 * d[1] - cs * d[2],
                          2. * cs * (d[1] - d[0]) + (c2 - s2) * d[2]};
    const double so[3] = {c2 * sg[0] + s2 * sg[1] + 2. * cs * sg[2], s2 * sg[0] + c2 * sg[1] - 2. * cs * sg[2],
                          cs * (sg[1] - sg[0]) + (c2 - s2) * sg[2]};
    const double ep = sv[0];
    double rate;
    if (Y.rk == 3) {
        rate = sv[1];
    } else if (Y.rk == 2) {
        rate = dmax(dmax(fabs(d[0]), fabs(d[1])), 0.5 * fabs(d[2])) / dt;
    } else if (Y.rk == 1) {
        rate = 0.5 * (fabs(dl[0] + dl[1]) + sqrt((dl[0] - dl[1]) * (dl[0] - dl[1]) + dl[2] * dl[2])) / dt;
    } else {
        rate = alpha * epsd + (1. - alpha) * sv[1];
    }
    const double q = an_rate_factor(Y, Hd, rate);
    const double k = Y.ce != 0. && ep > 0. ? 1. - (1. - Y.er) * (1. - exp(-Y.ce * ep)) : 1.;
    for (int i = 0; i < 3; i++) sv1[3 + i] = sv[3 + i] + dl[i];
    double fac = 1.;
    if (Y.tens) {
        const double* e = sv1 + 3;
        const double e1 = 0.5 * (e[0] + e[1] + sqrt((e[0] - e[1]) * (e[0] - e[1]) + e[2] * e[2]));
        fac = (Y.eps_m - e1) / (Y.eps_m - Y.eps_t);
        fac = fac < 0. ? 0. : (fac > 1. ? 1. : fac);
    }
    const AnEl el = {M.A11 * k, nu, M.G * k, M.E * k};
    double st[3], sig[3];
    an_C(el, dl, st);
    for (int i = 0; i < 3; i++) { st[i] = so[i] + st[i]; sig[i] = st[i]; }
    AnRet R;
    R.st = st; R.ep = ep; R.q = q; R.fac = fac;
    an_flow(Y, Hd, tab, ep, q, fac, R.sy0, R.H0);
    R.ftr = an_phi(Y, st);
    yld = (R.ftr > R.sy0) && (ep < Y.eps_max);
    double dep = 0., trp = 0., syn = R.sy0;
    if (yld) {
        if (Y.gen && (R.sy0 < 1e-12 * Hd.a || R.sy0 <= 1e-20)) {   // _return_zero: no flow stress left
            double e[3];
            an_Ci(el, st, e);
            dep = dot3(st, e) / R.ftr;
            trp = e[0] + e[1];
            for (int i = 0; i < 3; i++) sig[i] = 0.;
        } else if (Y.gen) an_return_general(Y, Hd, tab, el, R, sig, dep, trp, syn);
        else an_return_hill(Y, Hd, tab, el, k, R, sig, dep, trp, syn);
    }
    de33 = (-nu * (dl[0] + dl[1]) - (1. - 2. * nu) * trp) / (1. - nu);
    double ds[3] = {sig[0] - so[0], sig[1] - so[1], sig[2] - so[2]}, dp[3];
    an_Ci(el, ds, dp);
    dener = 0.;
    for (int i = 0; i < 3; i++) dener += (so[i] + sig[i]) * (dl[i] - dp[i]);
    dener = 0.5 * dener;
    sv1[0] = ep + dep;
    sv1[1] = Y.rk == 3 ? alpha * dep / dt + (1. - alpha) * sv[1] : rate;
    sv1[2] = syn;
    s[0] = c2 * sig[0] + s2 * sig[1] - 2. * cs * sig[2];
    s[1] = s2 * sig[0] + c2 * sig[1] + 2. * cs * sig[2];
    s[2] = cs * (sig[0] - sig[1]) + (c2 - s2) * sig[2];
}

}  // namespace fexs
