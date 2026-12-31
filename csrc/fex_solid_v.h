// =======================================================================================
// fex_solid_v.h: one increment of the one-point hexahedron Hex8R for the lanes of a vector (CPU).
//
// The same mechanics as hex_element and hex_dt of fex_solid.h (theory and references there and in crashproof/explicit/hex8r.py, the torch
// reference), equal to them to round-off, for the settings of hex_v_ok: elastic or Johnson-Cook J2 points without failure
// model and heating. What differs:
//   - the mean gradients come from the closed form of the integrals (hex_grad), not from 2 x 2 x 2 points: 390 operations instead of 2600;
//   - pow, log and exp of fex_simd.h: those of glibc 2.17 take a multi-precision path for arguments next to one, as the scaling
//     factor of a converged polar decomposition is;
//   - the time step of the new geometry is written with the forces, so that the geometry is not built again for it.
// Included inside a namespace of the unit (FEX_HV_NS), after fex_solid.h and fex_simd.h, with FEX_VL.
// =======================================================================================

// vget, vput: the lanes of a batch from and to an array with one row of st entries per element.
// Notes: a short batch (nl < W) fills its lanes with the last element and writes nl of them.
// References: none (array access).
inline V vget(const double* a, long st, int nl) {
    V r;
    for (int l = 0; l < FEX_VL; l++) r[l] = a[st * (l < nl ? l : nl - 1)];
    return r;
}
inline void vput(double* a, long st, int nl, V v) {
    for (int l = 0; l < nl; l++) a[st * l] = v[l];
}
inline V vdot(const V* a, const V* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// hex_grad: b_a = int grad N_a dV over the hexahedron and its volume V, exact.
// Notes:
//   With x, y, z in cyclic order and the nodes n of row a of the table T,
//     12 b_ax = y_n0 ((z_n4 - z_n1) - (z_n2 - z_n3)) + y_n1 (z_n0 - z_n2) + y_n2 ((z_n1 - z_n5) - (z_n3 - z_n0))
//             + y_n3 ((z_n5 - z_n4) - (z_n0 - z_n2)) + y_n4 (z_n3 - z_n0) + y_n5 (z_n2 - z_n3),
//   and V = sum_a x_a b_ax. Positions relative to node 0 (the sum of the b_a is zero).
// References:
//   Flanagan, D. P. and Belytschko, T., A uniform strain hexahedron and quadrilateral with orthogonal hourglass control,
//   Int. J. Numer. Methods Eng. 17(5), 679-706, 1981.
inline V hex_grad(const V xa[8][3], V b[8][3]) {
    static const int T[8][6] = {{1, 2, 3, 4, 5, 7}, {2, 3, 0, 5, 6, 4}, {3, 0, 1, 6, 7, 5}, {0, 1, 2, 7, 4, 6},
                                {7, 6, 5, 0, 3, 1}, {4, 7, 6, 1, 0, 2}, {5, 4, 7, 2, 1, 3}, {6, 5, 4, 3, 2, 0}};
    V x[8][3];
    for (int a = 0; a < 8; a++) for (int i = 0; i < 3; i++) x[a][i] = xa[a][i] - xa[0][i];
    for (int i = 0; i < 3; i++) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        for (int a = 0; a < 8; a++) {
            const int* n = T[a];
            const V z02 = x[n[0]][k] - x[n[2]][k], z23 = x[n[2]][k] - x[n[3]][k], z30 = x[n[3]][k] - x[n[0]][k];
            b[a][i] = (x[n[0]][j] * ((x[n[4]][k] - x[n[1]][k]) - z23) + x[n[1]][j] * z02 + x[n[2]][j] * ((x[n[1]][k] - x[n[5]][k]) - z30)
                       + x[n[3]][j] * ((x[n[5]][k] - x[n[4]][k]) - z02) + x[n[4]][j] * z30 + x[n[5]][j] * z23) * (1. / 12.);
        }
    }
    V vol = V{};
    for (int a = 1; a < 8; a++) vol += x[a][0] * b[a][0];
    return vol;
}

// inv3v: inverse and determinant (inv3).
inline V inv3v(const V* A, V* C) {
    C[0] = A[4] * A[8] - A[5] * A[7]; C[1] = A[2] * A[7] - A[1] * A[8]; C[2] = A[1] * A[5] - A[2] * A[4];
    C[3] = A[5] * A[6] - A[3] * A[8]; C[4] = A[0] * A[8] - A[2] * A[6]; C[5] = A[2] * A[3] - A[0] * A[5];
    C[6] = A[3] * A[7] - A[4] * A[6]; C[7] = A[1] * A[6] - A[0] * A[7]; C[8] = A[0] * A[4] - A[1] * A[3];
    const V det = A[0] * C[0] + A[1] * C[3] + A[2] * C[6], r = 1. / det;
    for (int k = 0; k < 9; k++) C[k] = C[k] * r;
    return det;
}
// mul3v: C = A B (matmul3).
inline void mul3v(const V* A, const V* B, V* C) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) C[3 * i + j] = A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j];
}
// rot3v: C = Q A Q^T for a symmetric A of 6 components 11 22 33 12 23 13 (rotate_t), in the same order.
inline void rot3v(const V* Q, const V* s, V* o) {
    const V A[9] = {s[0], s[3], s[5], s[3], s[1], s[4], s[5], s[4], s[2]};
    V B[9];
    mul3v(Q, A, B);
    static const int I[6] = {0, 1, 2, 0, 1, 0}, J[6] = {0, 1, 2, 1, 2, 2};
    for (int k = 0; k < 6; k++) o[k] = vdot(B + 3 * I[k], Q + 3 * J[k]);
}

// polar_v: rotation of the polar decomposition (polar_rotation), at most 8 iterations.
// Notes: each lane keeps its value once it has converged, whatever its neighbours do. The iteration converges quadratically: a singular value
//   1 + d goes to 1 + d^2 / 2, so a lane that has moved by less than 1e-9 is within 1e-17 of the limit and takes no further iteration. To wait for
//   a step of zero costs up to four more, because round-off keeps moving the last bit.
// References: Higham, N. J., Computing the polar decomposition, with applications, SIAM J. Sci. Stat. Comput. 7(4), 1160-1174, 1986.
inline void polar_v(const V* F, V* R) {
    for (int k = 0; k < 9; k++) R[k] = F[k];
    VI live = ~VI{};
    for (int it = 0; it < 8 && any(live); it++) {
        V C[9], N[9];
        const V g = vexp((-1. / 3.) * vlog(vmax(vabs(inv3v(R, C)), V{} + 1e-300))), p = 0.5 * g, h = 0.5 / g;
        VI moved = VI{};
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                const int k = 3 * i + j;
                N[k] = p * R[k] + h * C[3 * j + i];
                moved |= vabs(N[k] - R[k]) > 1e-9;
            }
        for (int k = 0; k < 9; k++) R[k] = sel(live, N[k], R[k]);
        live &= moved;
    }
}

// charlen_v: characteristic length of the element (hex_char_length).
inline V charlen_v(int len, const V x[8][3], const V b[8][3], V vol) {
    if (len == 0) {
        V s = V{};
        for (int a = 0; a < 8; a++) s += vdot(b[a], b[a]);
        return vol / vsqrt(2. * s);
    }
    static const int F[6][4] = {{0, 1, 2, 3}, {4, 7, 6, 5}, {0, 4, 5, 1}, {1, 5, 6, 2}, {2, 6, 7, 3}, {3, 7, 4, 0}};
    V m = V{};
    for (int f = 0; f < 6; f++) {
        V p[3], q[3];
        for (int i = 0; i < 3; i++) { p[i] = x[F[f][2]][i] - x[F[f][0]][i]; q[i] = x[F[f][3]][i] - x[F[f][1]][i]; }
        const V c[3] = {p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]};
        m = vmax(m, vdot(c, c));
    }
    return vol / (0.5 * vsqrt(m));
}

// jc_v: flow stress s and slope H of the Johnson-Cook hardening (jc_flow).
inline void jc_v(const SolidMat& M, V ep, V q, V& s, V& H) {
    const V smax = M.icc == 1 ? M.sig_max * q : V{} + M.sig_max;
    if (M.n == 1.) {
        s = (M.a + M.b * ep) * q;
        H = M.b * q;
    } else {
        const V p = vpow(vmax(ep, V{}), M.n);
        s = (M.a + M.b * p) * q;
        H = M.n * M.b * q * sel(ep > 1e-12, p / vmax(ep, V{} + 1e-12), V{} + pow(1e-12, M.n - 1.));
    }
    const VI cap = s >= smax;
    s = sel(cap, smax, s);
    H = sel(cap, V{}, H);
}

// j2_v: update of a J2 point (solid_update, type 1); sv, sv1 the four state variables.
inline void j2_v(const SolidMat& M, const V* d, const V* so0, const V* sv, V dt, V alpha, V* sig, V* sv1, V& dener) {
    const double G = M.G;
    const V ep = sv[0], tr = d[0] + d[1] + d[2], po = (so0[0] + so0[1] + so0[2]) * (1. / 3.);
    V de[6], so[6], st[6];
    for (int i = 0; i < 6; i++) {
        de[i] = i < 3 ? d[i] - tr * (1. / 3.) : 0.5 * d[i];
        so[i] = i < 3 ? so0[i] - po : so0[i];
        st[i] = so[i] + 2. * G * de[i];
    }
    const V sbt = vsqrt(1.5 * (vdot(st, st) + 2. * vdot(st + 3, st + 3)));
    V rate = sv[1];
    if (M.vp != 1) {
        const V e2 = M.vp == 2 ? vdot(d, d) + 0.5 * vdot(d + 3, d + 3) : (2. / 3.) * (vdot(de, de) + 2. * vdot(de + 3, de + 3));
        rate = alpha * vsqrt(e2) / dt + (1. - alpha) * sv[1];
    }
    const V q = M.c == 0. ? V{} + 1. : 1. + M.c * vlog(vmax(rate, V{} + M.eps_dot0) / M.eps_dot0);
    V sy0, H0;
    jc_v(M, ep, q, sy0, H0);
    const VI fail = ep > M.eps_max;
    sy0 = sel(fail, V{}, sy0);
    H0 = sel(fail, V{}, H0);
    const VI yld = sbt > sy0;
    const double G3 = 3. * G;
    V dep = V{}, syn = sy0, fac = V{} + 1.;
    if (any(yld)) {
        if (M.rm == 1) {
            dep = sel(yld, (sbt - sy0) / (G3 + H0), V{});
            syn = sy0 + H0 * dep;
        } else {                                        // Newton safeguarded by bisection, each lane until it has converged
            V lo = V{}, hi = sel(yld, (sbt - sy0) / G3, V{}), x = sel(yld, (sbt - sy0) / (G3 + H0), V{});
            VI act = yld & ~fail;
            for (int it = 0; it < M.maxit && any(act); it++) {
                V sy, Hs;
                jc_v(M, ep + x, q, sy, Hs);
                const V res = sbt - G3 * x - sy;
                act &= vabs(res) > M.tol * vmax(sy, V{} + 1e-300);
                if (!any(act)) break;
                lo = sel(act & (res > 0.), x, lo);
                hi = sel(act & (res < 0.), x, hi);
                const V xn = x + res / (G3 + Hs);
                x = sel(act, sel((xn > lo) & (xn < hi), xn, 0.5 * (lo + hi)), x);
            }
            dep = sel(fail & yld, (sbt - sy0) / G3, x);
            syn = sel(fail, V{}, sel(yld, sbt - G3 * dep, sy0));
        }
        fac = sel(yld, syn / vmax(sbt, V{} + 1e-300), fac);
    }
    const V lv = sv[3] + tr;
    V pn = -po - M.K * tr;
    if (M.pres == 0) for (int l = 0; l < FEX_VL; l++) pn[l] = M.K * expm1(-lv[l]);
    V acc = V{};
    for (int i = 0; i < 6; i++) {
        const V s = st[i] * fac;
        acc += (so[i] + s) * (de[i] - (s - so[i]) * (1. / (2. * G))) * (i < 3 ? 1. : 2.);
        sig[i] = i < 3 ? s - pn : s;
    }
    dener = 0.5 * acc;
    sv1[0] = ep + dep;
    sv1[1] = M.vp == 1 ? alpha * dep / dt + (1. - alpha) * sv[1] : rate;
    sv1[2] = syn;
    sv1[3] = lv;
}

// phys_v: matrix of the physical hourglass stabilisation applied to y (phys_M).
inline void phys_v(const HexParams& P, const V* a, const V y[3][4], V o[3][4]) {
    const V p = a[0] * a[1] * a[2] * (8. / 3.), ia[3] = {1. / a[0], 1. / a[1], 1. / a[2]};
    const double nu = P.m.nu, n1 = P.icpre ? 4. / 3. : 2. / (1. - nu), n2 = P.icpre ? -2. / 3. : 2. * nu / (1. - nu),
                 n3 = P.icpre ? 4. / 9. : 2. * (1. + nu) / 3.;
    V h[3][3];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) h[i][j] = p * ia[i] * ia[j];
    for (int i = 0; i < 3; i++) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        o[i][i] = (h[j][j] + h[k][k]) * y[i][i] + h[i][j] * y[j][j] + h[i][k] * y[k][k];
        o[i][j] = n1 * h[i][i] * y[i][j] + n2 * h[i][j] * y[j][i];
        o[i][k] = n1 * h[i][i] * y[i][k] + n2 * h[i][k] * y[k][i];
        o[i][3] = n3 * h[i][i] * y[i][3];
    }
}

// frame_v: element frame (hex_frame), E0 where the mask on does not hold.
inline void frame_v(const HexArrays& S, int e, int nl, VI on, const V x[8][3], V* E) {
    V J[9], C[9], F[9], R[9];
    for (int i = 0; i < 3; i++) {
        const V p = x[6][i] - x[0][i], q = x[2][i] - x[4][i], r = x[1][i] - x[7][i], s = x[5][i] - x[3][i];
        J[3 * i] = (p + q + r + s) * 0.125;
        J[3 * i + 1] = (p + q - r - s) * 0.125;
        J[3 * i + 2] = (p - q - r + s) * 0.125;
    }
    for (int k = 0; k < 9; k++) C[k] = vget(S.J0ci + 9L * e + k, 9, nl);
    mul3v(J, C, F);
    for (int k = 0; k < 9; k++) F[k] = sel(on, F[k], V{} + (k % 4 == 0 ? 1. : 0.));
    polar_v(F, R);
    for (int k = 0; k < 9; k++) C[k] = vget(S.E0 + 9L * e + k, 9, nl);
    mul3v(R, C, E);
}

inline V sb_cbrt(V a) { return vexp((1. / 3.) * vlog(a)); }
#include "fex_step_bound.h"
// sb_lam_v: Lame constant of the bound of the time step for NG points per element (sb_lam).
inline V sb_lam_v(const SolidMat& M, const double* sv, int nsv, int NG, int nl) {
    V lam = V{} + M.lam;
    if (M.type == 1) {
        V e = V{};
        if (M.pres == 0) for (int g = 0; g < NG; g++) e = vmin(e, vget(sv + nsv * g + 3, (long)nsv * NG, nl));
        lam = M.K * vexp(-e) - 2. * M.G / 3.;
    }
    return vmax(lam, V{});
}

// dt_v: time steps of the elements on their geometry (hex_dt), before the safety factor.
inline V dt_v(const HexParams& P, const HexArrays& S, int e, int nl, const V x[8][3], const V v[8][3], const V b[8][3], V L, V Vs) {
    V tv = V{};
    for (int a = 0; a < 8; a++) tv += vdot(v[a], b[a]);
    if (P.sb) {
        const SbHg H = {P.hg, P.icpre, P.h, P.hq, P.hs, P.dn, P.m.nu, P.m.wave, P.cs};
        const V V0 = vget(S.V0 + e, 1, nl), ad = vmax(-(tv / Vs), V{});
        const V kv = P.m.rho * V0 / Vs * L * (P.b_lin * P.cs + P.b_quad * P.b_quad * L * ad);
        V a0[3];
        for (int i = 0; i < 3; i++) a0[i] = vget(S.a0 + 3L * e + i, 3, nl);
        return sb_hex<V>(H, x, v, b, Vs, V0, a0, sb_lam_v(P.m, S.sv + (long)P.nsv * e, P.nsv, 1, nl), P.m.G, P.m.rho, kv);
    }
    const V Lc = L / vsqrt(P.m.wave * Vs / (P.m.rho * vget(S.V0 + e, 1, nl)));
    const V xi = P.b_lin + P.b_quad * P.b_quad * Lc * vmax(-(tv / Vs), V{});
    return Lc * (vsqrt(1. + xi * xi) - xi);
}

// hex_dt_batch: time steps of the elements e .. e + nl - 1 on the current geometry, the bits that hex_batch writes with the forces.
// References: hex8r.py, Hex8R._stable_dt_current (torch reference).
inline void hex_dt_batch(const HexParams& P, const HexArrays& S, int e, int nl) {
    V v[8][3], x[8][3], b[8][3];
    for (int l = 0; l < FEX_VL; l++) {
        const int32_t* cn = S.conn + 8L * (e + (l < nl ? l : nl - 1));
        for (int a = 0; a < 8; a++)
            for (int i = 0; i < 3; i++) {
                const long n = 3L * cn[a] + i;
                v[a][i][l] = S.v[n];
                x[a][i][l] = S.X0[n] + S.u[n];
            }
    }
    const V vol = hex_grad(x, b), Vs = sel(vol > 0., vol, V{} + 1.), dte = dt_v(P, S, e, nl, x, v, b, charlen_v(P.len, x, b, Vs), Vs);
    for (int l = 0; l < nl; l++) S.dte[e + l] = S.active[e + l] && vol[l] > 0. ? dte[l] : INFINITY;
}

// hex_batch: one increment of the elements e .. e + nl - 1 (hex_element), and their time step (hex_dt) for the velocities S.v.
// Notes: MAT 0 elastic, 1 J2. Writes only the rows of these elements.
// References: hex8r.py, Hex8R.forces, _hourglass, _stable_dt_current (torch reference).
template <int MAT>
inline void hex_batch(const HexParams& P, const HexArrays& S, int e, int nl, double dt0, double alpha0) {
    const SolidMat& M = P.m;
    V v[8][3], x1[8][3], xm[8][3], dt, alpha, act;
    for (int l = 0; l < FEX_VL; l++) {
        const int el = e + (l < nl ? l : nl - 1);
        dt[l] = fexb::inc_of<2>(S, S.dtv, el, 0, dt0);
        alpha[l] = fexb::inc_of<2>(S, S.dtv, el, 1, alpha0);
        act[l] = S.active[el] ? 1. : 0.;
        const int32_t* cn = S.conn + 8L * el;
        for (int a = 0; a < 8; a++)
            for (int i = 0; i < 3; i++) {
                const long n = 3L * cn[a] + i;
                v[a][i][l] = S.v[n];
                x1[a][i][l] = S.X0[n] + S.u[n];
            }
    }
    for (int a = 0; a < 8; a++) for (int i = 0; i < 3; i++) xm[a][i] = x1[a][i] - 0.5 * (dt * v[a][i]);
    V bm[8][3], b[8][3];
    const V Vm = hex_grad(xm, bm), V1 = hex_grad(x1, b), one = V{} + 1.;
    const VI on = (act > 0.) & (Vm > 0.) & (V1 > 0.);
    const V f = sel(on, one, V{}), Vs = sel(on, V1, one), iVm = f * dt / sel(on, Vm, one);
    V H[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            V s = v[0][i] * bm[0][j];
            for (int a = 1; a < 8; a++) s += v[a][i] * bm[a][j];
            H[3 * i + j] = s * iVm;
        }
    V E1[9], d[6], so[6], sn[6];
    frame_v(S, e, nl, on, x1, E1);
    double *sig = S.sig + 6L * e, *slo = S.sig_loc + 6L * e;
    if (P.su == 0) {                                    // Em^T H Em, stress in the element axes
        V Em[9], A[9], Hl[9];
        frame_v(S, e, nl, on, xm, Em);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) A[3 * i + j] = Em[i] * H[j] + Em[3 + i] * H[3 + j] + Em[6 + i] * H[6 + j];
        mul3v(A, Em, Hl);
        for (int k = 0; k < 9; k++) A[k] = Hl[k];
        d[0] = A[0]; d[1] = A[4]; d[2] = A[8]; d[3] = A[1] + A[3]; d[4] = A[5] + A[7]; d[5] = A[2] + A[6];
        for (int i = 0; i < 6; i++) so[i] = vget(slo + i, 6, nl);
    } else {                                            // Hughes-Winget rotation of the stress
        V A[9], B[9], C[9], T[6];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                const V w = 0.25 * (H[3 * i + j] - H[3 * j + i]);
                A[3 * i + j] = (i == j ? 1. : 0.) - w;
                B[3 * i + j] = (i == j ? 1. : 0.) + w;
            }
        inv3v(A, C);
        mul3v(C, B, A);
        for (int i = 0; i < 6; i++) T[i] = vget(sig + i, 6, nl);
        rot3v(A, T, so);
        d[0] = H[0]; d[1] = H[4]; d[2] = H[8]; d[3] = H[1] + H[3]; d[4] = H[5] + H[7]; d[5] = H[2] + H[6];
    }
    V dener = V{};
    VI failed = VI{};
    if (MAT == 0) {
        const V tr = M.lam * (d[0] + d[1] + d[2]);
        for (int i = 0; i < 6; i++) sn[i] = i < 3 ? so[i] + (tr + 2. * M.G * d[i]) : so[i] + M.G * d[i];
    } else {
        V sv[4], sv1[4];
        double* s = S.sv + (long)P.nsv * e;
        for (int k = 0; k < 4; k++) sv[k] = vget(s + k, P.nsv, nl);
        j2_v(M, d, so, sv, dt, alpha, sn, sv1, dener);
        failed = sv1[0] > M.eps_max;
        for (int k = 0; k < 4; k++) vput(s + k, P.nsv, nl, sel(on, sv1[k], sv[k]));
    }
    V acc = V{}, Sg[6];
    for (int i = 0; i < 6; i++) {
        sn[i] = sel(on, sn[i], so[i]);
        acc += (so[i] + sn[i]) * d[i];
    }
    dener = dener * f;
    const V dW = Vm * 0.5 * acc * f;
    if (MAT) vput(S.edis + e, 1, nl, vget(S.edis + e, 1, nl) + Vm * dener);
    if (P.su == 0) {
        for (int i = 0; i < 6; i++) vput(slo + i, 6, nl, sn[i]);
        rot3v(E1, sn, Sg);
    } else {
        for (int i = 0; i < 6; i++) Sg[i] = sn[i];
    }
    for (int i = 0; i < 6; i++) vput(sig + i, 6, nl, sel(on, Sg[i], vget(sig + i, 6, nl)));
    // bulk viscosity
    const V rho = M.rho * vget(S.V0 + e, 1, nl) / Vs, ev = (H[0] + H[4] + H[8]) / dt, L = sel(on, charlen_v(P.len, x1, b, Vs), one);
    const double cs = P.cs;
    V q;
    if ((P.bvf & 1) == 0) {
        const V ad = vmax(-ev, V{});
        q = rho * ad * L * (P.b_quad * P.b_quad * ad * L + P.b_lin * cs);
    } else {
        const V r = P.b_quad * L * ev;
        q = -P.b_lin * rho * cs * L * ev + sel(ev < 0., rho * (r * r), V{});
    }
    q = q * f;
    V w = -q * ev * dt * Vm * f;
    if (P.bvf >= 2) {
        double* qo = S.evd + P.ne + e;
        w = -0.5 * (vget(qo, 1, nl) + q) * ev * dt * Vm * f;
        vput(qo, 1, nl, q);
    }
    vput(S.evd + e, 1, nl, vget(S.evd + e, 1, nl) + w);
    const V St[9] = {Sg[0] - q, Sg[3], Sg[5], Sg[3], Sg[1] - q, Sg[4], Sg[5], Sg[4], Sg[2] - q};
    V fe[8][3], dEh = V{};
    for (int a = 0; a < 8; a++) for (int i = 0; i < 3; i++) fe[a][i] = vdot(St + 3 * i, b[a]);
    if (P.hg != 3) {
        V Ghg = V{} + M.G;
        if (P.hgpl == 1 && MAT) {                       // hg_modulus
            const V tr = (d[0] + d[1] + d[2]) * (1. / 3.), dm = ((sn[0] - so[0]) + (sn[1] - so[1]) + (sn[2] - so[2])) * (1. / 3.);
            V num = V{}, den = V{}, wk = V{};
            for (int i = 0; i < 6; i++) {
                const V de = i < 3 ? d[i] - tr : 0.5 * d[i], ds = i < 3 ? (sn[i] - so[i]) - dm : sn[i] - so[i];
                num += ds * de * (i < 3 ? 1. : 2.);
                den += de * de * (i < 3 ? 1. : 2.);
                wk += 0.5 * (so[i] + sn[i]) * d[i];
            }
            const VI pl = (dener > 1e-8 * vabs(wk)) & (den > 0.) & on;
            Ghg = sel(pl, vmin(vmax(0.5 * num / sel(pl, den, one), V{} + P.hgmin * M.G), Ghg), Ghg);
        }
        static const double G8[4][8] = {{1, 1, -1, -1, -1, -1, 1, 1}, {1, -1, -1, 1, -1, 1, 1, -1}, {1, -1, 1, -1, 1, -1, 1, -1},
                                        {-1, 1, -1, 1, 1, -1, 1, -1}};       // eta zeta, xi zeta, xi eta, xi eta zeta
        V gam[4][8], qd[3][4], vl[8][3], Q[3][4];
        const V iV = 1. / Vs;
        for (int a = 0; a < 8; a++)
            for (int i = 0; i < 3; i++) vl[a][i] = E1[i] * v[a][0] + E1[3 + i] * v[a][1] + E1[6 + i] * v[a][2];
        for (int k = 0; k < 4; k++) {
            V g[3];
            for (int i = 0; i < 3; i++) {
                g[i] = V{};
                for (int a = 0; a < 8; a++) g[i] += G8[k][a] * (x1[a][i] - x1[0][i]);
                g[i] = g[i] * iV;
            }
            for (int a = 0; a < 8; a++) gam[k][a] = G8[k][a] - vdot(g, b[a]);
            for (int i = 0; i < 3; i++) {
                V s = V{};
                for (int a = 0; a < 8; a++) s += gam[k][a] * vl[a][i];
                qd[i][k] = s * f;
            }
        }
        double* hg = S.hgs + 12L * e;
        const V c3 = vexp((1. / 3.) * vlog(Vs));        // V^(1/3)
        if (P.hg <= 1) {
            const V cv = (P.h / 4.) * rho * (c3 * c3), ks = (P.hs / 4.) * M.wave * c3 * (P.hgpl == 1 ? Ghg / M.G : one) * dt * f;
            for (int i = 0; i < 3; i++)
                for (int k = 0; k < 4; k++) {
                    const V Qv = cv * (cs + P.hq * P.h / 4. * vabs(qd[i][k])) * qd[i][k], ho = vget(hg + 4 * i + k, 12, nl);
                    const V hn = P.hg == 1 ? ho + ks * qd[i][k] : ho;
                    vput(hg + 4 * i + k, 12, nl, hn);
                    Q[i][k] = Qv + hn;
                    dEh += (Qv + 0.5 * (ho + hn)) * qd[i][k];
                }
        } else {
            const V cd = P.dn * rho * cs * c3 / 200., kd = Ghg * dt * f;
            V y[3][4], ym[3][4], Qm[3][4], a0[3];
            for (int i = 0; i < 3; i++) a0[i] = vget(S.a0 + 3L * e + i, 3, nl);
            for (int i = 0; i < 3; i++)
                for (int k = 0; k < 4; k++) {
                    const V r = qd[i][k] * 0.125, ho = vget(hg + 4 * i + k, 12, nl), hn = ho + kd * r;
                    vput(hg + 4 * i + k, 12, nl, hn);
                    y[i][k] = hn + cd * r;
                    ym[i][k] = 0.5 * (ho + hn) + cd * r;
                }
            phys_v(P, a0, y, Q);
            phys_v(P, a0, ym, Qm);
            for (int i = 0; i < 3; i++)
                for (int k = 0; k < 4; k++) {
                    dEh += Qm[i][k] * (qd[i][k] * 0.125);
                    Q[i][k] = Q[i][k] * 0.125;
                }
        }
        for (int a = 0; a < 8; a++) {
            V fl[3];
            for (int i = 0; i < 3; i++) fl[i] = Q[i][0] * gam[0][a] + Q[i][1] * gam[1][a] + Q[i][2] * gam[2][a] + Q[i][3] * gam[3][a];
            for (int i = 0; i < 3; i++) fe[a][i] += vdot(E1 + 3 * i, fl) * f;
        }
        dEh = dEh * dt * f;
        vput(S.ehg + e, 1, nl, vget(S.ehg + e, 1, nl) + dEh);
    }
    vput(S.eint + e, 1, nl, vget(S.eint + e, 1, nl) + dW + w + dEh);
    vput(S.V + e, 1, nl, sel(on, V1, vget(S.V + e, 1, nl)));
    double* fo = S.fe + 24L * e;
    for (int l = 0; l < nl; l++)
        for (int a = 0; a < 8; a++)
            for (int i = 0; i < 3; i++) fo[24 * l + 3 * a + i] = fe[a][i][l] * f[l];
    const V dte = dt_v(P, S, e, nl, x1, v, b, L, Vs);
    for (int l = 0; l < nl; l++) {
        const bool a = on[l] && !failed[l];
        S.active[e + l] = a;
        S.dte[e + l] = a ? dte[l] : INFINITY;
    }
}
