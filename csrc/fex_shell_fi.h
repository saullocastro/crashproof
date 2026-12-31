// =======================================================================================
// fex_shell_fi.h: one increment and the time step of the fully integrated four-node shell (P.kind 3),
// for one element (T = double: CUDA, one element per thread) or for the lanes of a vector (CPU).
//
// Port of the torch reference (theory and references in its docstrings):
//   crashproof/explicit/shell4fi.py   Shell4FI._kinematics, char_length, forces, _resultants, _drilling
//   crashproof/explicit/plane_stress.py   J2JohnsonCookPlaneStress.update (fi_j2: ps_update of fex_shell.h)
// Included inside a namespace of the unit (FEX_FI_NS), after fex_shell.h and fex_simd.h.
//
// The bilinear fields are kept as their modes instead of nodal operators: a nodal field q_I with the signs
// xi_I, eta_I, h_I = xi_I eta_I is q(xi, eta) = q0 + xi qx + eta qy + xi eta qh, qx = sum xi_I q_I / 4 and so
// on, so that q,xi = qx + eta qh and q,eta = qy + xi qh. The products of the torch code with the
// operators a, c, d, e (ne, 5, 4, 3) become sums of three dyads, the nodal forces the transpose.
//
// Settings with another meaning than in the other kinds: ishell inplane_shear (0 'membrane', 1 'both', 2
// 'full'), frame gauss_axes (0 'element', 1 'g1'), rotcorr 0 'none', 1 'full', proj shear_sampling
// (0 'centre', 1 'mean'), hm shear_field (0 'assumed', 1 'centre'), dn the numerical damping, drill the drilling factor.
// Arrays: sig (ne, 4, N, 3), sv (ne, 4, N, nsv), tau (ne, 4, 2), fe (ne, 4, 6), those of FiArrays.
// MAT: 0 ElasticPlaneStress, 1 J2JohnsonCookPlaneStress, 2 the point materials of LAY 4 (tabulated or
// heated J2 material, FailureMaterial; fm_point, one point after the other), 3 TabulatedJ2PlaneStress with the
// converged return, without tension failure and heating.
// =======================================================================================

constexpr double FI_G = 0.57735026918962576;                    // 1 / sqrt(3)
// coordinates of the point g: the Gauss points 0 to 3, the centre 4 (no arrays: they are not visible in device code)
// fi_xi: first coordinate of the point g.
// Notes: order of the Gauss points as _PTS of shell4fi.py.
// References:
//   shell4fi.py, _PTS (torch reference).
FEX_HD inline double fi_xi(int g) { return g == 4 ? 0. : (g == 1 || g == 2 ? FI_G : -FI_G); }
// fi_eta: second coordinate of the point g.
// Notes: see fi_xi.
// References:
//   shell4fi.py, _PTS (torch reference).
FEX_HD inline double fi_eta(int g) { return g == 4 ? 0. : (g >= 2 ? FI_G : -FI_G); }

// dot: scalar product of two vectors.
// Notes: summed from the first component on.
// References: none (elementary algebra).
template <class T> FEX_HD inline T dot(const T* a, const T* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
// cross: c = a x b.
// Notes: c must not alias a or b.
// References: none (elementary algebra).
template <class T> FEX_HD inline void cross(const T* a, const T* b, T* c) {
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

// modes: q0, qx, qy, qh of the nodal field a (4, 3).
// Notes: qx = sum xi_I a_I / 4 and so on; h_I = xi_I eta_I = 1, -1, 1, -1.
// References: none (Hadamard transform of the bilinear shape functions).
template <class T> FEX_HD inline void modes(const T a[4][3], T m[4][3]) {
    for (int i = 0; i < 3; i++) {
        const T s = a[0][i] + a[2][i], d = a[2][i] - a[0][i], p = a[1][i] + a[3][i], q = a[1][i] - a[3][i];
        m[0][i] = 0.25 * (s + p); m[1][i] = 0.25 * (d + q); m[2][i] = 0.25 * (d - q); m[3][i] = 0.25 * (s - p);
    }
}
// add_modes: transpose of modes; nodal forces a += the forces conjugate to the four modes.
// Notes: a_I += (m0 + xi_I mx + eta_I my + h_I mh) / 4.
// References: none (elementary algebra).
template <class T> FEX_HD inline void add_modes(const T m[4][3], T a[4][3]) {
    for (int i = 0; i < 3; i++) {
        const T s = 0.25 * (m[0][i] + m[3][i]), d = 0.25 * (m[1][i] + m[2][i]);
        const T p = 0.25 * (m[0][i] - m[3][i]), q = 0.25 * (m[1][i] - m[2][i]);
        a[0][i] = a[0][i] + (s - d); a[2][i] = a[2][i] + (s + d);
        a[1][i] = a[1][i] + (p + q); a[3][i] = a[3][i] + (p - q);
    }
}

// fi_centre_shear: transverse shear rates of the sides A, C (gamma_xi), D, B (gamma_eta) for shear_field 'centre', in place.
// Notes: the means stay; the variations a = (C - A) / 2, b = (B - D) / 2 become s (a + b) +- r (a - b), s^2 = 1/8, r^2 = 1/2000. The matrix is
//   symmetric, so the same function takes the generalised forces of the sides back.
// References: shell4fi.py, _centre_shear and Notes of Shell4FI (torch reference).
template <class T> FEX_HD inline void fi_centre_shear(T g[4]) {
    constexpr double s = 0.35355339059327376, r = 0.022360679774997897;
    const T m0 = 0.5 * (g[0] + g[1]), m1 = 0.5 * (g[2] + g[3]), a = 0.5 * (g[1] - g[0]), b = 0.5 * (g[3] - g[2]);
    const T p = s * (a + b), q = r * (a - b), c = p + q, d = p - q;
    g[0] = m0 - c; g[1] = m0 + c;
    g[2] = m1 - d; g[3] = m1 + d;
}

// fi_frame: element axes R (rows e1, e2, n: Shell4.local_frame, 'bisector') and nodal positions x in them,
// from their mean.
// Notes: n along the product of the mid-lines g1, g2; e1 the bisector of g1 and g2 x n.
// References:
//   shell4.py, Shell4.local_frame (torch reference).
template <class T> FEX_HD inline void fi_frame(const T xe[4][3], T R[3][3], T x[4][3]) {
    T g1[3], g2[3], n3[3], c[3];
    for (int i = 0; i < 3; i++) {
        g1[i] = xe[1][i] + xe[2][i] - xe[0][i] - xe[3][i];
        g2[i] = xe[2][i] + xe[3][i] - xe[0][i] - xe[1][i];
    }
    const T tiny = T{} + 1e-300;
    cross(g1, g2, n3);
    const T in = 1. / vmax(vsqrt(dot(n3, n3)), tiny);
    for (int i = 0; i < 3; i++) R[2][i] = n3[i] * in;
    const T r = vsqrt(dot(g1, g1)) / vmax(vsqrt(dot(g2, g2)), tiny);
    cross(g2, R[2], c);
    for (int i = 0; i < 3; i++) R[0][i] = g1[i] + r * c[i];
    const T i1 = 1. / vmax(vsqrt(dot(R[0], R[0])), tiny);
    for (int i = 0; i < 3; i++) R[0][i] = R[0][i] * i1;
    cross(R[2], R[0], R[1]);
    T d[4][3];
    for (int i = 0; i < 3; i++) {
        const T m = 0.25 * (xe[0][i] + xe[1][i] + xe[2][i] + xe[3][i]);
        for (int a = 0; a < 4; a++) d[a][i] = xe[a][i] - m;
    }
    for (int a = 0; a < 4; a++)
        for (int i = 0; i < 3; i++) x[a][i] = dot(R[i], d[a]);
}

// fi_charlen: length of the time step, nodal positions x in the element axes.
// Notes: as qeph_charlen (fex_shell.h) with 4/3 in place of 5/4.
// References:
//   shell4fi.py, Shell4FI.char_length (torch reference).
template <class T> FEX_HD inline T fi_charlen(const T x[4][3]) {
    const T A = 0.5 * ((x[2][0] - x[0][0]) * (x[3][1] - x[1][1]) - (x[3][0] - x[1][0]) * (x[2][1] - x[0][1]));
    const T rx = (x[1][0] + x[2][0]) - (x[0][0] + x[3][0]), ry = (x[1][1] + x[2][1]) - (x[0][1] + x[3][1]);
    const T sx = (x[2][0] + x[3][0]) - (x[0][0] + x[1][0]), sy = (x[2][1] + x[3][1]) - (x[0][1] + x[1][1]);
    const T c1 = vsqrt(rx * rx + ry * ry), c2 = vsqrt(sx * sx + sy * sy);
    const T f1 = 1. + vmin(0.25 * (vmax(c1, c2) / vmin(c1, c2) - 1.), T{} + 0.5);
    T f2 = 3.413 * vmax(4. * A / (c1 * c2) - 0.7071, T{});
    f2 = 0.78 + 0.22 * (f2 * f2 * f2);
    const T hs = vmax(vabs(x[1][0] * x[3][1] - x[1][1] * x[3][0]), vabs(x[0][0] * x[2][1] - x[0][1] * x[2][0])) / A;
    const T ax = x[0][0] - x[2][0], ay = x[0][1] - x[2][1], bx = x[1][0] - x[3][0], by = x[1][1] - x[3][1];
    const T ll = 0.25 * vmax(ax * ax + ay * ay, bx * bx + by * by);
    return A / vmax(vsqrt(2. * f1 * f2 * (4. / 3. + hs) * ll), T{} + 1e-10);
}

// Geometry of a point of the surface in the axes t1, t2, t3 of the point.
//   t     rows t1, t2, t3 in element axes; j the area Jacobian; idn = 1 / |d|
//   ga, gb, gc   components 1, 2 of the rows G^1, G^2, G^3 of F0^-1
//   C     C[i][k] = G^i . d,k (k = xi, eta)
template <class T> struct FiPoint { T t[3][3], j, idn, ga[2], gb[2], gc[2], C[3][2]; };

// fi_point: geometry at (xi, eta) from the modes of the positions (X) and of the nodal normals (D).
// Notes: F0 = [g1, g2, d], its inverse from the cross products of the columns.
// References:
//   shell4fi.py, Shell4FI._kinematics (torch reference).
template <class T>
FEX_HD inline void fi_point(const ShellParams& P, const T X[4][3], const T D[4][3], double xi, double eta, FiPoint<T>& p) {
    T g1[3], g2[3], d[3], d1[3], d2[3], G[3][3];
    for (int i = 0; i < 3; i++) {
        g1[i] = X[1][i] + eta * X[3][i];
        g2[i] = X[2][i] + xi * X[3][i];
        d1[i] = D[1][i] + eta * D[3][i];
        d2[i] = D[2][i] + xi * D[3][i];
        d[i] = D[0][i] + xi * D[1][i] + eta * d2[i];
    }
    cross(g2, d, G[0]); cross(d, g1, G[1]); cross(g1, g2, G[2]);
    const T dt = dot(G[2], d), id = 1. / dt;
    p.idn = 1. / vsqrt(dot(d, d));
    p.j = dt * p.idn;                                          // (g1 x g2) . t3
    for (int i = 0; i < 3; i++) p.t[2][i] = d[i] * p.idn;
    const T* t3 = p.t[2];
    T* t1 = p.t[0];
    if (P.frame == 0) {                                        // e1 projected on the tangent plane
        t1[0] = 1. - t3[0] * t3[0]; t1[1] = -(t3[0] * t3[1]); t1[2] = -(t3[0] * t3[2]);
    } else {
        const T q = dot(g1, t3);
        for (int i = 0; i < 3; i++) t1[i] = g1[i] - q * t3[i];
    }
    const T i1 = 1. / vsqrt(dot(t1, t1));
    for (int i = 0; i < 3; i++) t1[i] = t1[i] * i1;
    cross(t3, t1, p.t[1]);
    for (int k = 0; k < 3; k++) {
        for (int i = 0; i < 3; i++) G[k][i] = G[k][i] * id;
        p.C[k][0] = dot(G[k], d1);
        p.C[k][1] = dot(G[k], d2);
    }
    for (int b = 0; b < 2; b++) {
        p.ga[b] = dot(p.t[b], G[0]); p.gb[b] = dot(p.t[b], G[1]); p.gc[b] = dot(p.t[b], G[2]);
    }
}

// fi_rates: gradients at the point, axes of the point: L0 (3, 2) = t_a . L0 t_b; with bend L1 (2, 2).
// Notes: L0 = v,xi G^1 + v,eta G^2 + beta G^3 (dyads); L1 = sum_k (beta,k - C1k v,xi - C2k v,eta - C3k beta) G^k.
// References:
//   shell4fi.py, Shell4FI.forces (torch reference).
template <class T>
FEX_HD inline void fi_rates(const FiPoint<T>& p, const T U[4][3], const T B[4][3], double xi, double eta, bool bend,
                            T L0[3][2], T L1[2][2]) {
    T v1[3], v2[3], b[3], b1[3], b2[3];
    for (int i = 0; i < 3; i++) {
        v1[i] = U[1][i] + eta * U[3][i];
        v2[i] = U[2][i] + xi * U[3][i];
        b1[i] = B[1][i] + eta * B[3][i];
        b2[i] = B[2][i] + xi * B[3][i];
        b[i] = B[0][i] + xi * B[1][i] + eta * b2[i];
    }
    for (int a = 0; a < 3; a++) {
        const T p1 = dot(p.t[a], v1), p2 = dot(p.t[a], v2), p3 = dot(p.t[a], b);
        for (int k = 0; k < 2; k++) L0[a][k] = p1 * p.ga[k] + p2 * p.gb[k] + p3 * p.gc[k];
        if (bend && a < 2) {
            const T k1 = dot(p.t[a], b1) - (p.C[0][0] * p1 + p.C[1][0] * p2 + p.C[2][0] * p3);
            const T k2 = dot(p.t[a], b2) - (p.C[0][1] * p1 + p.C[1][1] * p2 + p.C[2][1] * p3);
            for (int k = 0; k < 2; k++) L1[a][k] = k1 * p.ga[k] + k2 * p.gb[k];
        }
    }
}

// fi_add_forces: transpose of fi_rates; the forces conjugate to the modes of v (FV) and beta (FB) from the
// generalised stresses S0 (conjugate to L0[a][b], a < 2) and, with bend, S1 (to L1).
// Notes: S0 is not symmetric with the drilling stress.
// References:
//   shell4fi.py, Shell4FI.forces (torch reference).
template <class T>
FEX_HD inline void fi_add_forces(const FiPoint<T>& p, const T S0[2][2], const T S1[2][2], double xi, double eta,
                                 bool bend, T FV[4][3], T FB[4][3]) {
    T f1[2], f2[2], f3[2], h1[2], h2[2];
    for (int a = 0; a < 2; a++) {
        f1[a] = S0[a][0] * p.ga[0] + S0[a][1] * p.ga[1];
        f2[a] = S0[a][0] * p.gb[0] + S0[a][1] * p.gb[1];
        f3[a] = S0[a][0] * p.gc[0] + S0[a][1] * p.gc[1];
        h1[a] = T{}; h2[a] = T{};
        if (bend) {
            h1[a] = S1[a][0] * p.ga[0] + S1[a][1] * p.ga[1];
            h2[a] = S1[a][0] * p.gb[0] + S1[a][1] * p.gb[1];
            f1[a] = f1[a] - (p.C[0][0] * h1[a] + p.C[0][1] * h2[a]);
            f2[a] = f2[a] - (p.C[1][0] * h1[a] + p.C[1][1] * h2[a]);
            f3[a] = f3[a] - (p.C[2][0] * h1[a] + p.C[2][1] * h2[a]);
        }
    }
    for (int i = 0; i < 3; i++) {
        const T a = p.t[0][i] * f1[0] + p.t[1][i] * f1[1], b = p.t[0][i] * f2[0] + p.t[1][i] * f2[1];
        const T c = p.t[0][i] * f3[0] + p.t[1][i] * f3[1];
        FV[1][i] = FV[1][i] + a; FV[2][i] = FV[2][i] + b; FV[3][i] = FV[3][i] + (eta * a + xi * b);
        T h = T{}, g = T{};
        if (bend) { h = p.t[0][i] * h1[0] + p.t[1][i] * h1[1]; g = p.t[0][i] * h2[0] + p.t[1][i] * h2[1]; }
        FB[0][i] = FB[0][i] + c;
        FB[1][i] = FB[1][i] + (xi * c + h);
        FB[2][i] = FB[2][i] + (eta * c + g);
        FB[3][i] = FB[3][i] + (xi * eta * c + eta * h + xi * g);
    }
}

// fi_slope: hardening slope of the Johnson-Cook law, n b q max(ep, 1e-12)^(n - 1), from pn = ep^n.
// Notes: one power serves the stress and the slope: ep^(n - 1) = pn / ep above 1e-12.
// References:
//   plane_stress.py, JohnsonCookHardening.flow (torch reference); Johnson and Cook (1985).
template <class T> FEX_HD inline T fi_slope(const PSMat& M, T ep, T pn, T q) {
    typedef typename Lanes<T>::Mask Mask;
    if (M.n == 1.) return M.b * q;
    const Mask low = ep <= 1e-12;
    T w = pn / vmax(ep, T{} + 1e-12);
    if (any(low)) w = sel(low, T{} + pow(1e-12, M.n - 1.), w);
    return M.n * M.b * q * w;
}

// fi_curve: value y and slope d at x of the hardening curve k[l] of each lane.
// Notes: as interp_curve of fex_solid.h: linear, the end segments extended. The segment is searched lane by lane.
// References:
//   tabulated.py, interp_linear (torch reference).
template <class T>
FEX_HD inline void fi_curve(const fexv::SolidMat& C, const double* tab, const int* k, T x, T& y, T& d) {
    T x0 = T{}, x1 = T{}, y0 = T{}, y1 = T{};
    for (int l = 0; l < Lanes<T>::W; l++) {
        const int m = (C.off[k[l] + 1] - C.off[k[l]]) / 2;
        const double *xs = tab + C.off[k[l]], *ys = xs + m, xl = lane(x, l);
        int i = 0;                                             // last point not above x, within the segments
        while (i < m - 2 && xs[i + 1] <= xl) i++;
        set_lane(x0, l, xs[i]); set_lane(x1, l, xs[i + 1]); set_lane(y0, l, ys[i]); set_lane(y1, l, ys[i + 1]);
    }
    d = (y1 - y0) / (x1 - x0);
    y = y0 + d * (x - x0);
}

// Hardening of the points of a Gauss point: rate factor or, with curves (TAB), the pair of curves around the rate and
// the position fr between them (tab_flow of fex_solid.h).
template <class T> struct FiRate { T q, fr; int k[Lanes<T>::W], k1[Lanes<T>::W]; };
// fi_rate: h of the strain rate.
// Notes: q = 1 + c ln(max(rate, eps_dot0) / eps_dot0); fr linear or (logi) logarithmic in the rate.
// References:
//   plane_stress.py, JohnsonCookHardening.rate_factor; tabulated.py, TabulatedHardening.flow (torch reference).
template <class T, bool TAB>
FEX_HD inline void fi_rate(const PSMat& M, const fexv::SolidMat* C, T rate, FiRate<T>& h) {
    if (!TAB) {
        h.q = T{} + 1.;
        if (M.c != 0.) h.q = 1. + M.c * vlog(vmax(rate, T{} + M.eps_dot0) * (1. / M.eps_dot0));
        return;
    }
    T r1 = T{}, r2 = T{};
    for (int l = 0; l < Lanes<T>::W; l++) {
        int j = 0;
        while (j < C->nrate - 2 && C->rates[j + 1] <= lane(rate, l)) j++;
        h.k[l] = j;
        if (C->nrate > 1) { h.k1[l] = j + 1; set_lane(r1, l, C->rates[j]); set_lane(r2, l, C->rates[j + 1]); }
    }
    if (C->nrate == 1) return;
    if (C->logi) {
        const T lo = T{} + 1e-20, r = vmax(r1, lo);
        h.fr = vlog(vmax(rate, lo) / r) / vlog(r2 / r);
    } else {
        h.fr = (rate - r1) / (r2 - r1);
    }
}

// fi_flow: flow stress s and hardening slope H at the plastic strain ep.
// Notes: jc_flow of fex_shell.h, with curves tab_flow of fex_solid.h.
// References:
//   plane_stress.py, JohnsonCookHardening.flow; tabulated.py, TabulatedHardening.flow (torch reference).
template <class T, bool TAB>
FEX_HD inline void fi_flow(const PSMat& M, const fexv::SolidMat* C, const double* tab, T ep, const FiRate<T>& h, T& s, T& H) {
    if (TAB) {
        fi_curve(*C, tab, h.k, ep, s, H);
        if (C->nrate > 1) {
            T s2, H2;
            fi_curve(*C, tab, h.k1, ep, s2, H2);
            s = s + h.fr * (s2 - s);
            H = H + h.fr * (H2 - H);
        }
        s = vmax(s, T{} + 1e-20);
        return;
    }
    const T smax = M.icc == 1 ? M.sig_max * h.q : T{} + M.sig_max;
    const T e = M.n == 1. ? ep : vmax(ep, T{}), pn = M.n == 1. ? ep : vpow(e, M.n);
    s = (M.a + M.b * pn) * h.q;
    const typename Lanes<T>::Mask cap = s >= smax;
    s = sel(cap, smax, s);
    H = sel(cap, T{}, fi_slope(M, e, pn, h.q));
}

// fi_j2: stress update of the J2 material (equations and arguments of ps_update; TAB: hardening curves, only the
// converged return, as sm_update)
// Notes: a point below the flow stress needs one power (none before the first yield) and no iteration; the
//   return runs only when a lane yields, and a lane that has converged keeps its value.
// References:
//   plane_stress.py, J2JohnsonCookPlaneStress.update; tabulated.py, TabulatedJ2PlaneStress.update (torch
//   reference); Simo and Taylor (1986), plane-stress return mapping.
template <class T, bool TAB>
FEX_HD inline void fi_j2(const PSMat& M, const fexv::SolidMat* C, const double* tab, const T* d, const T* so, const T* sv,
                         T idt, const FiRate<T>& h, T rate, T alpha, T* s, T* sv1, T& dener, T& ezz,
                         typename Lanes<T>::Mask* flows = nullptr) {
    typedef typename Lanes<T>::Mask Mask;
    const double E = M.E, nu = M.nu, G = M.G, A11 = M.A11;
    const T st0 = so[0] + A11 * (d[0] + nu * d[1]), st1 = so[1] + A11 * (d[1] + nu * d[0]), tt = so[2] + G * d[2];
    const T S1t = st0 + st1, S2t = st0 - st1;
    const T A = 0.25 * (S1t * S1t), B = 0.75 * (S2t * S2t) + 3. * (tt * tt), sbt = vsqrt(A + B);
    const T ep = sv[0];
    T smax = T{}, pn0 = T{}, sy0, H0 = T{};
    if (TAB) {
        fi_flow<T, TAB>(M, C, tab, ep, h, sy0, H0);
    } else {
        smax = M.icc == 1 ? M.sig_max * h.q : T{} + M.sig_max;
        pn0 = M.n == 1. ? ep : (any(ep > 0.) ? vpow(vmax(ep, T{}), M.n) : T{} + (M.n == 0. ? 1. : 0.));
        sy0 = vmin((M.a + M.b * pn0) * h.q, smax);
    }
    const Mask yld = (sbt > sy0) & (ep < M.eps_max);
    if (flows) *flows = yld;
    s[0] = st0; s[1] = st1; s[2] = tt;
    T dep = T{}, syn = sy0;
    ezz = T{};
    if (any(yld)) {
        if (!TAB && M.iplas == 0) {
            const T r = sel(yld, sy0 / vmax(sbt, T{} + 1e-300), T{} + 1.);
            s[0] = st0 * r; s[1] = st1 * r; s[2] = tt * r;
            dep = sel(yld, (sbt - sy0) / E, T{});
            ezz = dep * 0.5 * (s[0] + s[1]) / sy0;
        } else {
            T p, ss, x, Y;
            const double al = E / (2. * (1. - nu)), be = 3. * G;
            if (!TAB && M.rmap == 1) { // two Newton updates with the slope of the start
                T Hs = M.n != 1. ? M.n * M.b * h.q * vpow(ep + 1e-7, M.n - 1.) : M.b * h.q;
                Hs = sel(sy0 >= smax, T{}, Hs);
                const double c1 = 1. / (1. - nu), c2 = 3. / (1. + nu);
                dep = sel(yld, (sbt - sy0) / (3. * G + Hs), T{});
                T hh;
                for (int it = 0; it < 2; it++) {
                    fi_flow<T, TAB>(M, C, tab, ep + dep, h, Y, hh);
                    const T r = 0.5 * E * dep / Y;
                    p = 1. / (1. + c1 * r); ss = 1. / (1. + c2 * r);
                    const T f = A * p * p + B * ss * ss - Y * Y;
                    const T df = -(A * c1 * (p * p * p) + B * c2 * (ss * ss * ss)) * (E - 2. * r * Hs) / Y - 2. * Hs * Y;
                    dep = sel(dep > 0., vmax(dep - f / df, T{}), T{});
                }
                fi_flow<T, TAB>(M, C, tab, ep + dep, h, Y, hh);
                x = dep / Y;
            } else {                   // Newton safeguarded by bisection on x = dep / sigma_bar
                T sy, H;
                if (!TAB) H0 = sel(sy0 >= smax, T{}, fi_slope(M, vmax(ep, T{}), pn0, h.q));
                T lo = T{}, hi = sel(yld, (sbt / sy0 - 1.) / al, T{});
                x = sel(yld, vmin((sbt - sy0) / (be + H0) / sy0, 0.5 * hi), T{});
                Mask act = yld;
                for (int it = 0; it < M.maxit; it++) {
                    p = 1. / (1. + al * x); ss = 1. / (1. + be * x);
                    const T sb = vsqrt(A * p * p + B * ss * ss);
                    const T dsb = -(A * al * (p * p * p) + B * be * (ss * ss * ss)) / vmax(sb, T{} + 1e-300);
                    fi_flow<T, TAB>(M, C, tab, ep + x * sb, h, sy, H);
                    const T res = sb - sy;
                    act = act & (vabs(res) > M.tol * sy);
                    if (!any(act)) break;
                    lo = sel(act & (res > 0.), x, lo);
                    hi = sel(act & (res < 0.), x, hi);
                    const T xn = x - res / (dsb - H * (sb + x * dsb));
                    x = sel(act, sel((xn > lo) & (xn < hi), xn, 0.5 * (lo + hi)), x);
                }
            }
            p = 1. / (1. + al * x); ss = 1. / (1. + be * x);
            const T S1 = S1t * p, S2 = S2t * ss;
            s[0] = sel(yld, 0.5 * (S1 + S2), st0); s[1] = sel(yld, 0.5 * (S1 - S2), st1); s[2] = sel(yld, tt * ss, tt);
            if (TAB || M.rmap != 1) { Y = vsqrt(A * p * p + B * ss * ss); dep = sel(yld, x * Y, T{}); }
            ezz = sel(yld, 0.5 * x * S1, T{});
            syn = sel(yld, Y, sy0);
        }
    }
    const double iE = 1. / E;
    const T ds0 = s[0] - so[0], ds1 = s[1] - so[1], ds2 = s[2] - so[2];
    dener = 0.5 * ((so[0] + s[0]) * (d[0] - (ds0 - nu * ds1) * iE) + (so[1] + s[1]) * (d[1] - (ds1 - nu * ds0) * iE)
                   + (so[2] + s[2]) * (d[2] - ds2 / G));
    sv1[0] = ep + dep;
    sv1[1] = M.vp == 1 ? alpha * dep * idt + (1. - alpha) * sv[1] : rate;
    sv1[2] = syn;
}

// fi_get: values of the lanes of a batch, one array entry per element at the distance st.
// Notes: a short batch (nl < W) fills its lanes with the last element.
// References: none (array access).
template <class T> FEX_HD inline T fi_get(const double* a, long st, int nl) {
    T r = T{};
    for (int l = 0; l < Lanes<T>::W; l++) set_lane(r, l, a[st * (l < nl ? l : nl - 1)]);
    return r;
}
// fi_put: write the lanes of a batch, the counterpart of fi_get.
// Notes: only the nl lanes that belong to an element.
// References: none (array access).
template <class T> FEX_HD inline void fi_put(double* a, long st, int nl, T v) {
    for (int l = 0; l < nl; l++) a[st * l] = lane(v, l);
}

#include "fex_shell_fi_bv.h"   // fi_viscosity
#include "fex_shell_fi_s4.h"   // s4_strains, s4_shear, s4_forces

// fi_nodal_drill: penalty between the rotation of each node about the normal and the mean in-plane rotation of the element
// (drill_model 'nodal'), called after the resultants. Updates taud (here the moments of the nodes) and edrill; returns the energy
// of the increment and, in element axes, the in-plane forces fx, fy and the moments mz.
// Notes: drill_term of fex_shell.h for a batch; the stiffness S.kdr is that of the initial geometry.
// References:
//   shell4fi.py, Shell4FI._nodal_drilling (torch reference).
template <class T>
FEX_HD inline T fi_nodal_drill(const ShellArrays& S, const FiArrays& F, int e, int nl, const T x[4][3], const T vl[4][3],
                               const T wl[4][3], T dt, T fa, T off, T* fx, T* fy, T* mz) {
    const T x31 = x[2][0] - x[0][0], x42 = x[3][0] - x[1][0], y31 = x[2][1] - x[0][1], y42 = x[3][1] - x[1][1];
    const T i2 = 1. / (x31 * y42 - x42 * y31), k = fi_get<T>(S.kdr + e, 1, nl);
    const T bx[4] = {T{} - y42 * i2, y31 * i2, y42 * i2, T{} - y31 * i2}, by[4] = {x42 * i2, T{} - x31 * i2, T{} - x42 * i2, x31 * i2};
    T sp = T{}, de = T{}, M = T{};
    for (int a = 0; a < 4; a++) sp = sp + bx[a] * vl[a][1] - by[a] * vl[a][0];
    sp = 0.5 * sp;
    for (int a = 0; a < 4; a++) {
        const T dd = (wl[a][2] - sp) * dt * fa, old = fi_get<T>(F.taud + 4L * e + a, 4, nl), m = (old + k * dd) * fa;
        fi_put(F.taud + 4L * e + a, 4, nl, m);
        de = de + 0.5 * (old + m) * dd;
        mz[a] = m * off;
        M = M + mz[a];
    }
    de = de * off;
    fi_put(S.edrill + e, 1, nl, fi_get<T>(S.edrill + e, 1, nl) + de);
    for (int a = 0; a < 4; a++) { fx[a] = 0.5 * M * by[a]; fy[a] = -0.5 * M * bx[a]; }
    return de;
}

// fi_batch: one increment of the elements e .. e + nl - 1.
// Notes: writes only the rows of these elements; the nodal sums are in gather_node.
// References:
//   shell4fi.py, Shell4FI.forces, _resultants, _drilling and _nodal_drilling (torch reference).
template <class T, int MAT>
FEX_HD inline void fi_batch(const ShellParams& P, const ShellArrays& S, const FiArrays& F, int e, int nl, double dt0,
                            double alpha0) {
    typedef typename Lanes<T>::Mask Mask;
    constexpr int W = Lanes<T>::W;
    constexpr bool TAB = MAT == 3;
    const PSMat& M = P.m;
    const fexv::SolidMat* C = MAT >= 2 ? &P.sm->h : nullptr;    // hardening curves, tables of the criteria
    const int N = P.N, nsv = P.nsv;
    T xe[4][3], ve[4][3], we[4][3], R[3][3], x[4][3], vl[4][3], wl[4][3], dt = T{}, alpha = T{}, fa = T{}, off = T{};
    for (int l = 0; l < W; l++) {
        const int el = e + (l < nl ? l : nl - 1);
        const bool on = S.active[el];                          // an eroded element keeps its initial geometry
        for (int a = 0; a < 4; a++) {
            const int nd = 3 * S.conn[4 * el + a];
            for (int i = 0; i < 3; i++) {
                set_lane(xe[a][i], l, on ? S.X0[nd + i] + S.u[nd + i] : S.X0[nd + i]);
                set_lane(ve[a][i], l, S.v[nd + i]);
                set_lane(we[a][i], l, S.w[nd + i]);
            }
        }
        set_lane(dt, l, fexb::inc_of<2>(S, S.dtv, el, 0, dt0));
        set_lane(alpha, l, fexb::inc_of<2>(S, S.dtv, el, 1, alpha0));
        const double o0 = S.off[el], o1 = o0 < 0.1 ? 0. : (o0 < 1. ? 0.8 * o0 : o0);
        set_lane(off, l, o1);
        set_lane(fa, l, on && o1 > 0. ? 1. : 0.);
    }
    const T idt = 1. / dt;
    fi_frame(xe, R, x);
    const bool s4 = F.s4 != nullptr;                           // kinematics 's4': strains, shear and forces of fex_shell_fi_s4.h
    T nI[4][3], be[4][3];
    for (int a = 0; a < 4; a++) {
        const int b = (a + 1) & 3, c = (a + 3) & 3;
        T p[3], q[3];
        for (int i = 0; i < 3; i++) {
            p[i] = x[b][i] - x[a][i]; q[i] = x[c][i] - x[a][i];
            vl[a][i] = dot(R[i], ve[a]); wl[a][i] = dot(R[i], we[a]);
        }
        if (s4) continue;
        cross(p, q, nI[a]);
        const T in = 1. / vmax(vsqrt(dot(nI[a], nI[a])), T{} + 1e-300);
        for (int i = 0; i < 3; i++) nI[a][i] = nI[a][i] * in;
        cross(wl[a], nI[a], be[a]);
    }
    T X[4][3], D[4][3], U[4][3], B[4][3], Wm[4][3];
    modes(x, X); modes(vl, U);
    if (!s4) { modes(nI, D); modes(be, B); }
    // drilling: stresses at the Gauss points, or with S.kdr the penalty of the nodes (drill_model 'nodal')
    const bool nodal = P.drill > 0. && S.kdr, point = P.drill > 0. && !S.kdr;
    if (point) modes(wl, Wm);
    // assumed transverse shear: the rates at the mid-sides A (nodes 1, 2), C (4, 3) of gamma_xi, D (1, 4), B (2, 3) of
    // gamma_eta, half the difference of v on the mean normal and the mean beta on half the side
    constexpr int TI[4] = {0, 3, 0, 1}, TJ[4] = {1, 2, 3, 2};
    T td[4][3], tg[4][3], gt[4];
    for (int k = 0; k < 4 && !s4; k++) {
        const int i0 = TI[k], j0 = TJ[k];
        gt[k] = T{};
        for (int i = 0; i < 3; i++) {
            td[k][i] = 0.5 * (nI[i0][i] + nI[j0][i]);
            tg[k][i] = 0.5 * (x[j0][i] - x[i0][i]);
            gt[k] = gt[k] + 0.5 * ((vl[j0][i] - vl[i0][i]) * td[k][i] + (be[i0][i] + be[j0][i]) * tg[k][i]);
        }
    }
    const bool centre = P.hm > 0. && !s4;                             // shear_field 'centre', see fi_centre_shear
    if (centre) fi_centre_shear(gt);
    // strain increments at the Gauss points; the in-plane shear of the centre
    const bool cm = P.ishell <= 1, cb = P.ishell == 1, full = P.rotcorr == 1;
    FiPoint<T> p[5];
    T de[5][3], dk[5][3], dg[4][2], skew[4];
    S4State<T> Q4;
    if (s4) {
        modes(wl, Wm);
        for (int a = 1; a < 4; a++) for (int i = 0; i < 3; i++) { U[a][i] = dt * U[a][i]; Wm[a][i] = dt * Wm[a][i]; }
        s4_strains(X, U, Wm, F.s4 + 44L * e, nl, Q4, de, dk);
        for (int g = 0; g < 4; g++) p[g].j = Q4.p[g].j;
    }
    for (int g = 0; g < 5; g++) {
        if (s4) break;
        if (g == 4 && !(cm && P.proj == 0)) break;
        const double xi = fi_xi(g), eta = fi_eta(g);
        T H[3][2], L1[2][2];
        fi_point(P, X, D, xi, eta, p[g]);
        fi_rates(p[g], U, B, xi, eta, g < 4 || cb, H, L1);
        if (g < 4) skew[g] = 0.5 * (H[1][0] - H[0][1]);
        for (int a = 0; a < 3; a++) for (int b = 0; b < 2; b++) H[a][b] = dt * H[a][b];
        de[g][0] = H[0][0]; de[g][1] = H[1][1]; de[g][2] = H[0][1] + H[1][0];
        if (full) {
            de[g][0] = de[g][0] - 0.5 * (H[0][0] * H[0][0] + H[1][0] * H[1][0] + H[2][0] * H[2][0]);
            de[g][1] = de[g][1] - 0.5 * (H[0][1] * H[0][1] + H[1][1] * H[1][1] + H[2][1] * H[2][1]);
            de[g][2] = de[g][2] - (H[0][0] * H[0][1] + H[1][0] * H[1][1] + H[2][0] * H[2][1]);
        }
        if (g < 4 || cb) {
            dk[g][0] = dt * L1[0][0]; dk[g][1] = dt * L1[1][1]; dk[g][2] = dt * (L1[0][1] + L1[1][0]);
        }
        if (g < 4) {                                           // interpolated covariant shear
            const T gx = 0.5 * ((1. - eta) * gt[0] + (1. + eta) * gt[1]) * p[g].idn;
            const T ge = 0.5 * ((1. - xi) * gt[2] + (1. + xi) * gt[3]) * p[g].idn;
            for (int a = 0; a < 2; a++) dg[g][a] = dt * (p[g].ga[a] * gx + p[g].gb[a] * ge) * fa;
        }
    }
    const T A = p[0].j + p[1].j + p[2].j + p[3].j, iA = 1. / A;
    if (cm && !s4) {
        T c = P.proj ? T{} : de[4][2], k = cb && !P.proj ? dk[4][2] : T{};
        if (P.proj == 1) {
            c = (p[0].j * de[0][2] + p[1].j * de[1][2] + p[2].j * de[2][2] + p[3].j * de[3][2]) * iA;
            if (cb) k = (p[0].j * dk[0][2] + p[1].j * dk[1][2] + p[2].j * dk[2][2] + p[3].j * dk[3][2]) * iA;
        }
        for (int g = 0; g < 4; g++) { de[g][2] = c; if (cb) dk[g][2] = k; }
    }
    // material points, resultants and energies (Shell4FI._resultants)
    const T t = fi_get<T>(S.thk + e, 1, nl);
    const bool epsd_on = MAT != 0 && M.vp == 2, visc = P.dn > 0.;
    T s33 = T{}, sden = T{}, dE = T{}, dV = T{}, Nm[4][3], Mm[4][3], Qm[4][2], sN[4][3], sM[4][3];
    bool failed[W];
    for (int l = 0; l < W; l++) failed[l] = false;
    const T lcf = MAT == 2 ? (P.sm->area ? vsqrt(vabs(A)) : fi_charlen(x)) : T{};
    const long s1 = 12L * N, s2 = 4L * N * nsv;
    for (int g = 0; g < 4; g++) {
        T rate = T{}, g33 = T{}, gden = T{};
        for (int i = 0; i < 3; i++) {
            de[g][i] = de[g][i] * fa; dk[g][i] = dk[g][i] * fa;
            sN[g][i] = T{}; sM[g][i] = T{};
        }
        const T *a = de[g], *k = dk[g];
        T epsd = T{};
        if (epsd_on)
            epsd = vsqrt((4. / 3.) * (a[0] * a[0] + a[1] * a[1] + a[0] * a[1] + 0.25 * (a[2] * a[2]))
                         + (k[0] * k[0] + k[1] * k[1] + k[0] * k[1] + 0.25 * (k[2] * k[2])) * (t * t) * (1. / 9.)) * idt;
        FiRate<T> hr;
        const bool one = (MAT == 1 || TAB) && M.vp == 2 && F.nofilter;  // one rate and rate factor for all points of g
        if (one) {
            rate = epsd;
            fi_rate<T, TAB>(M, C, rate, hr);
        }
        double fwf[W][MAT == 2 ? fexv::MAXCRIT : 1], fcf[W][MAT == 2 ? fexv::MAXCRIT : 1];
        if (MAT == 2) for (int l = 0; l < W; l++) for (int c = 0; c < fexv::MAXCRIT; c++) { fwf[l][c] = 0.; fcf[l][c] = 0.; }
        for (int n = 0; n < N; n++) {
            const T zt = P.zeta[n] * t;
            const T d[3] = {a[0] + zt * k[0], a[1] + zt * k[1], a[2] + zt * k[2]};
            double* sg = S.sig + s1 * e + 3 * (N * g + n);
            double* sv = S.sv ? S.sv + s2 * e + nsv * (N * g + n) : nullptr;
            T sn[3], dener = T{}, ezz = T{};
            if (MAT != 2) {
                T so[3];
                for (int i = 0; i < 3; i++) so[i] = fi_get<T>(sg + i, s1, nl);
                if (MAT == 0) {
                    sn[0] = so[0] + M.A11 * (d[0] + M.nu * d[1]);
                    sn[1] = so[1] + M.A11 * (d[1] + M.nu * d[0]);
                    sn[2] = so[2] + M.G * d[2];
                } else {
                    T sv0[3], sv1[3];
                    for (int i = 0; i < 3; i++) sv0[i] = fi_get<T>(sv + i, s2, nl);
                    if (!one) {                                // rate of the point, filtered
                        if (M.vp == 1) {
                            rate = sv0[1];
                        } else {
                            T r = epsd;
                            if (M.vp != 2) {
                                const T av = (d[0] + d[1]) * (1. / 3.), e1 = d[0] - av, e2 = d[1] - av, e4 = 0.5 * d[2];
                                r = vsqrt((2. / 3.) * (e1 * e1 + e2 * e2 + av * av + 2. * (e4 * e4))) * idt;
                            }
                            rate = alpha * r + (1. - alpha) * sv0[1];
                        }
                        fi_rate<T, TAB>(M, C, rate, hr);
                    }
                    fi_j2<T, TAB>(M, C, S.fld, d, so, sv0, idt, hr, rate, alpha, sn, sv1, dener, ezz);
                    for (int i = 0; i < 3; i++) fi_put(sv + i, s2, nl, sv1[i]);
                    const Mask fl = TAB ? sv1[0] > M.eps_max : sv1[0] >= M.eps_max;
                    if (any(fl)) for (int l = 0; l < nl; l++) failed[l] = failed[l] || lane(sel(fl, T{} + 1., T{}), l) > 0.;
                }
                for (int i = 0; i < 3; i++) fi_put(sg + i, s1, nl, sn[i]);
                g33 = g33 + P.wN[n] * ((-M.nu * (d[0] + d[1]) - (1. - 2. * M.nu) * ezz) * (1. / (1. - M.nu)));
            } else {
                T d33 = T{};
                for (int l = 0; l < nl; l++) {
                    const double dl[3] = {lane(d[0], l), lane(d[1], l), lane(d[2], l)};
                    double* sl = sg + s1 * l;
                    double *svl = sv + s2 * l, so[3] = {sl[0], sl[1], sl[2]}, den, dmd, e33;
                    bool yld;
                    fm_point<false>(M, *P.sm, S.fld, dl, so, 1., 0., svl, lane(dt, l), lane(epsd, l), lane(alpha, l),
                                    lane(lcf, l), N % 2 == 1 && n == N / 2, P.sm->fw[n], sl, den, dmd, e33, yld, fwf[l], fcf[l]);
                    for (int i = 0; i < 3; i++) set_lane(sn[i], l, sl[i]);
                    set_lane(dener, l, den);
                    set_lane(d33, l, e33);
                    if (pt_delete<false>(M, *P.sm, svl)) failed[l] = true;
                }
                g33 = g33 + P.wN[n] * d33;
            }
            gden = gden + P.wN[n] * dener;
            for (int i = 0; i < 3; i++) { sN[g][i] = sN[g][i] + P.wN[n] * sn[i]; sM[g][i] = sM[g][i] + P.wM[n] * sn[i]; }
        }
        if (MAT == 2) {                                        // FailureMaterial.element_failed, per Gauss point
            const fexv::MatExt& Xm = P.sm->h.x;
            for (int l = 0; l < nl; l++)
                for (int c = 0; Xm.fm && c < Xm.ncrit; c++)
                    failed[l] = failed[l] || (P.sm->fp[c] > 0. ? fwf[l][c] >= P.sm->fp[c] : fcf[l][c] / N >= -P.sm->fp[c]);
        }
        s33 = s33 + p[g].j * g33;
        sden = sden + p[g].j * gden;
    }
    const T tnew = P.ithick ? t + t * (s33 * iA) * fa : t;
    if (P.ithick) fi_put(S.thk + e, 1, nl, tnew);
    if (MAT != 0) fi_put(S.edis + e, 1, nl, fi_get<T>(S.edis + e, 1, nl) + t * sden * fa);
    for (int l = 0; l < nl; l++) {
        double o = lane(off, l) * lane(fa, l);
        if (failed[l] && o == 1.) o = MAT == 2 && P.sm->imm ? 0. : 0.8;
        set_lane(off, l, o);
        S.off[e + l] = o;
        S.active[e + l] = lane(fa, l) > 0.;
    }
    const T eta = visc ? sel(dt > 0., P.dn / sqrt(2.) * M.rho * P.wave * vsqrt(vabs(A)) * idt, T{}) : T{};
    const double kG = P.kshear * M.G;
    const T tt = t * t;
    const T it4 = 1. / tnew;
    T d4[4][3], h4[4][3], P4[4], q4[2], dE4 = T{};             // directors, half sides, forces of the sides
    if (s4) {
        dE4 = 0.5 * off * s4_shear(F.s4 + 44L * e, nl, xe, we, Q4.j0, t, dt, fa, d4, h4, P4, q4);
        const T c = 0.25 * off / Q4.j0, u = X[1][0] * q4[0] + X[2][0] * q4[1], v = X[1][1] * q4[0] + X[2][1] * q4[1];
        q4[0] = c * u; q4[1] = c * v;                          // section force in the axes of the element
    }
    T Nr[3] = {T{}, T{}, T{}}, Mr[3] = {T{}, T{}, T{}}, Qr[2] = {T{}, T{}};
    for (int g = 0; g < 4; g++) {
        const long r3 = 12, r2 = 8;                            // (ne, 4, 3) and (ne, 4, 2)
        const T w = p[g].j * iA;
        T eN = T{}, eQ = T{}, ev = T{}, nv[3] = {T{}, T{}, T{}};
        if (visc) {
            const T c = t * eta;
            nv[0] = c * (de[g][0] + M.nu * de[g][1]);
            nv[1] = c * (de[g][1] + M.nu * de[g][0]);
            nv[2] = c * (de[g][2] / (2. * (1. + M.nu)));
        }
        for (int i = 0; i < 3; i++) {
            double *No = F.Nel + 12L * e + 3 * g + i, *Mo = F.Mg + 12L * e + 3 * g + i;
            const T n = t * sN[g][i] * off, m = tt * sM[g][i] * off;
            eN = eN + ((fi_get<T>(No, r3, nl) + n) * de[g][i] + (fi_get<T>(Mo, r3, nl) + m) * dk[g][i]);
            fi_put(No, r3, nl, n);
            fi_put(Mo, r3, nl, m);
            Mm[g][i] = m;
            Nm[g][i] = n + nv[i] * off;
            ev = ev + nv[i] * off * de[g][i];
            if (visc) fi_put(F.Ng + 12L * e + 3 * g + i, r3, nl, Nm[g][i]);
            Nr[i] = Nr[i] + w * Nm[g][i];
            Mr[i] = Mr[i] + w * m;
        }
        if (s4) for (int i = 0; i < 2; i++) {
            fi_put(S.tau + 8L * e + 2 * g + i, r2, nl, q4[i] * it4);
            fi_put(F.Qg + 8L * e + 2 * g + i, r2, nl, q4[i]);
            Qr[i] = q4[i];
        }
        for (int i = 0; i < 2 && !s4; i++) {
            double *ta = S.tau + 8L * e + 2 * g + i, *Qo = F.Qg + 8L * e + 2 * g + i;
            const T tn = fi_get<T>(ta, r2, nl) + kG * dg[g][i], qn = t * tn * off;
            eQ = eQ + (fi_get<T>(Qo, r2, nl) + qn) * dg[g][i];
            fi_put(ta, r2, nl, tn);
            fi_put(Qo, r2, nl, qn);
            Qm[g][i] = qn;
            Qr[i] = Qr[i] + w * qn;
        }
        dE = dE + p[g].j * (0.5 * (eN + eQ) + ev);
        dV = dV + p[g].j * ev;
    }
    for (int i = 0; i < 3; i++) { fi_put(S.Nres + 3L * e + i, 3, nl, Nr[i]); fi_put(S.Mres + 3L * e + i, 3, nl, Mr[i]); }
    for (int i = 0; i < 2; i++) fi_put(S.Qres + 2L * e + i, 2, nl, Qr[i]);
    if (visc) fi_put(F.edamp + e, 1, nl, fi_get<T>(F.edamp + e, 1, nl) + dV);
    if (S.kbv) dE = dE + fi_viscosity(S, e, nl, x, p, A, dt, de, dk, Nm, Mm, s4 ? 1. : 0.71 * 0.71);
    dE = dE + dE4;
    // internal forces: transpose of the strain increments
    T FV[4][3], FB[4][3], S0[2][2], S1[2][2], n12 = T{}, m12 = T{}, PT[4] = {T{}, T{}, T{}, T{}}, Md[4][3];
    for (int a = 0; a < 4; a++) for (int i = 0; i < 3; i++) { FV[a][i] = T{}; FB[a][i] = T{}; Md[a][i] = T{}; }
    for (int g = 0; g < 4; g++) {
        n12 = n12 + p[g].j * Nm[g][2];
        m12 = m12 + p[g].j * Mm[g][2];
    }
    for (int g = 0; g < 5 && !s4; g++) {
        if (g == 4 && !(cm && P.proj == 0)) break;
        const double xi = fi_xi(g), eta_ = fi_eta(g);
        const T j = p[g].j;
        const bool mean = P.proj == 1;
        if (g < 4) {
            S0[0][0] = j * Nm[g][0]; S0[1][1] = j * Nm[g][1];
            S1[0][0] = j * Mm[g][0]; S1[1][1] = j * Mm[g][1];
            S0[0][1] = cm ? (mean ? n12 * j * iA : T{}) : j * Nm[g][2];
            S1[0][1] = cb ? (mean ? m12 * j * iA : T{}) : j * Mm[g][2];
        } else {
            S0[0][0] = T{}; S0[1][1] = T{}; S0[0][1] = n12;
            S1[0][0] = T{}; S1[1][1] = T{}; S1[0][1] = m12;
        }
        S0[1][0] = S0[0][1]; S1[1][0] = S1[0][1];
        if (g < 4) {
            const T c = j * p[g].idn;
            const T px = 0.5 * c * (Qm[g][0] * p[g].ga[0] + Qm[g][1] * p[g].ga[1]);
            const T pe = 0.5 * c * (Qm[g][0] * p[g].gb[0] + Qm[g][1] * p[g].gb[1]);
            PT[0] = PT[0] + (1. - eta_) * px; PT[1] = PT[1] + (1. + eta_) * px;
            PT[2] = PT[2] + (1. - xi) * pe;   PT[3] = PT[3] + (1. + xi) * pe;
            if (point) {                                       // Shell4FI._drilling
                T wn = T{};
                for (int i = 0; i < 3; i++)
                    wn = wn + (Wm[0][i] + xi * Wm[1][i] + eta_ * Wm[2][i] + xi * eta_ * Wm[3][i]) * p[g].t[2][i];
                const T rt = wn - skew[g], old = fi_get<T>(F.taud + 4L * e + g, 4, nl);
                const T tn = old + P.drill * M.G * dt * rt * fa, jw = j * off;
                fi_put(F.taud + 4L * e + g, 4, nl, tn);
                const T tc = P.ithick ? fi_get<T>(S.thk + e, 1, nl) : t;
                dE = dE + tc * (jw * 0.5 * (old + tn) * rt * dt);
                const T Pd = tc * jw * tn;
                S0[0][1] = S0[0][1] + 0.5 * Pd; S0[1][0] = S0[1][0] - 0.5 * Pd;
                for (int i = 0; i < 3; i++) {
                    const T mt = Pd * p[g].t[2][i];
                    Md[0][i] = Md[0][i] + mt; Md[1][i] = Md[1][i] + xi * mt; Md[2][i] = Md[2][i] + eta_ * mt;
                    Md[3][i] = Md[3][i] + xi * eta_ * mt;
                }
            }
        }
        fi_add_forces(p[g], S0, S1, xi, eta_, g < 4 || cb, FV, FB);
    }
    T dfx[4], dfy[4], dmz[4];
    if (nodal) dE = dE + fi_nodal_drill(S, F, e, nl, x, vl, wl, dt, fa, off, dfx, dfy, dmz);
    fi_put(S.eint + e, 1, nl, fi_get<T>(S.eint + e, 1, nl) + dE);
    if (centre) fi_centre_shear(PT);                           // symmetric: its own transpose
    T fv[4][3], fb[4][3], mo[4][3];
    for (int a = 0; a < 4; a++) for (int i = 0; i < 3; i++) { fv[a][i] = T{}; fb[a][i] = T{}; }
    if (!s4) { add_modes(FV, fv); add_modes(FB, fb); }
    for (int k = 0; k < 4 && !s4; k++) {
        const int i0 = TI[k], j0 = TJ[k];
        for (int i = 0; i < 3; i++) {
            const T a = 0.5 * PT[k] * td[k][i], b = 0.5 * PT[k] * tg[k][i];
            fv[j0][i] = fv[j0][i] + a; fv[i0][i] = fv[i0][i] - a;
            fb[j0][i] = fb[j0][i] + b; fb[i0][i] = fb[i0][i] + b;
        }
    }
    if (s4) {
        for (int a = 0; a < 4; a++) for (int i = 0; i < 3; i++) mo[a][i] = T{};
        s4_forces(Q4, Nm, Mm, fv, mo);
    } else {
        for (int a = 0; a < 4; a++) cross(nI[a], fb[a], mo[a]);
    }
    if (point) add_modes(Md, mo);
    if (nodal) for (int a = 0; a < 4; a++) {
        fv[a][0] = fv[a][0] + dfx[a]; fv[a][1] = fv[a][1] + dfy[a]; mo[a][2] = mo[a][2] + dmz[a];
    }
    T fg[4][6];
    for (int a = 0; a < 4; a++)
        for (int i = 0; i < 3; i++) {
            fg[a][i] = R[0][i] * fv[a][0] + R[1][i] * fv[a][1] + R[2][i] * fv[a][2];
            fg[a][3 + i] = R[0][i] * mo[a][0] + R[1][i] * mo[a][1] + R[2][i] * mo[a][2];
        }
    for (int k = 0; k < 4 && s4; k++) {                        // transverse shear, global axes
        T m[3];
        cross(d4[k], h4[k], m);
        const T c = 0.5 * off * P4[k];
        for (int i = 0; i < 3; i++) {
            fg[TI[k]][i] = fg[TI[k]][i] - c * d4[k][i]; fg[TJ[k]][i] = fg[TJ[k]][i] + c * d4[k][i];
            fg[TI[k]][3 + i] = fg[TI[k]][3 + i] + c * m[i]; fg[TJ[k]][3 + i] = fg[TJ[k]][3 + i] + c * m[i];
        }
    }
    for (int a = 0; a < 4; a++) for (int i = 0; i < 6; i++) fi_put(S.fe + 24L * e + 6 * a + i, 24, nl, fg[a][i]);
    // time step of the geometry of the increment, time-step deletion (Shell4._delete_small_dt)
    const T dte = fi_charlen(x) * (sqrt(1. + P.dn * P.dn) - P.dn) / P.wave;
    for (int l = 0; l < nl; l++) {
        double d = lane(fa, l) > 0. ? (S.dtf ? lane(dte, l) * S.dtf[e + l] : lane(dte, l)) : INFINITY;
        if (P.dtdel > 0. || P.dtrel > 0.)
            del_small_dt(S, e + l, lane(fa, l) > 0., P.dtrel > 0. ? dmax(P.dtdel, P.dtrel * S.estab[e + l]) : P.dtdel, d);
        S.dte[e + l] = d;
    }
}

// fi_dt: time steps of the elements e .. e + nl - 1 on the current geometry.
// Notes: INFINITY for a deleted element.
// References:
//   shell4fi.py, Shell4FI.stable_dt_current (torch reference).
template <class T>
FEX_HD inline void fi_dt(const ShellParams& P, const ShellArrays& S, int e, int nl) {
    T xe[4][3], R[3][3], x[4][3];
    for (int l = 0; l < Lanes<T>::W; l++) {
        const int el = e + (l < nl ? l : nl - 1);
        for (int a = 0; a < 4; a++) {
            const int nd = 3 * S.conn[4 * el + a];
            for (int i = 0; i < 3; i++) set_lane(xe[a][i], l, S.X0[nd + i] + S.u[nd + i]);
        }
    }
    fi_frame(xe, R, x);
    const T dte = fi_charlen(x) * (sqrt(1. + P.dn * P.dn) - P.dn) / P.wave;
    for (int l = 0; l < nl; l++) S.dte[e + l] = S.active[e + l] ? (S.dtf ? lane(dte, l) * S.dtf[e + l] : lane(dte, l)) : INFINITY;
}
