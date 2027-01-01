// =======================================================================================
// fex_solid_v.h: one increment of the one-point hexahedron Hex8R for the lanes of a vector (CPU).
//
// The same mechanics as hex_element and hex_dt of fex_solid.h (theory and references there and in crashproof/explicit/hex8r.py, the torch
// reference), equal to them to round-off. Elastic points and J2 points with Johnson-Cook or tabulated hardening are vectors too; every other
// material is updated lane by lane by the functions of fex_solid.h inside the vector element (lane_update). What differs:
//   - all sums over the nodes are taken over the modes of the hexahedron (hex_modes), in which the mean gradients (closed form of the integrals,
//     hex_grad), the frame and the hourglass vectors have a few terms each: 140 operations for the gradients instead of 2600;
//   - rows of the arrays are read and written by transposition (vgetn, vputn, node_get);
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
    if (st == 1 && nl == FEX_VL) { memcpy(&r, a, sizeof(V)); return r; }
    for (int l = 0; l < FEX_VL; l++) r[l] = a[st * (l < nl ? l : nl - 1)];
    return r;
}
inline void vput(double* a, long st, int nl, V v) {
    if (st == 1 && nl == FEX_VL) { memcpy(a, &v, sizeof(V)); return; }
    for (int l = 0; l < nl; l++) a[st * l] = v[l];
}

// FEX_VTR: rows of entries that lie next to each other in memory are turned into lanes by transposition, W log2(W) shuffles for W x W numbers
// instead of one per number. Without it (two lanes, or a compiler without __builtin_shufflevector) the entries go one by one.
#if FEX_VL > 2 && defined(__x86_64__) && (defined(__clang__) || __GNUC__ >= 12)
#define FEX_VTR
// row_get, row_put: k <= W entries at a, the others zero or not written.
// References: none (array access).
#if FEX_VL == 8
inline V row_get(const double* a, int k) { return (V)_mm512_maskz_loadu_pd((__mmask8)((1u << k) - 1), a); }
inline void row_put(double* a, int k, V v) { _mm512_mask_storeu_pd(a, (__mmask8)((1u << k) - 1), (__m512d)v); }
#else
inline __m256i row_mask(int k) { return _mm256_cmpgt_epi64(_mm256_set1_epi64x(k), _mm256_setr_epi64x(0, 1, 2, 3)); }
inline V row_get(const double* a, int k) { return (V)_mm256_maskload_pd(a, row_mask(k)); }
inline void row_put(double* a, int k, V v) { _mm256_maskstore_pd(a, row_mask(k), (__m256d)v); }
#endif
// transpose: the W x W numbers of the rows r exchanged with their columns.
// Notes: a step interleaves the rows i and i + W / 2; log2(W) equal steps are the transposition.
// References: none (elementary algebra).
inline void transpose(V* r) {
    V t[FEX_VL];
    for (int s = 1; s < FEX_VL; s *= 2) {
        for (int i = 0; i < FEX_VL / 2; i++) {
#if FEX_VL == 8
            t[2 * i] = __builtin_shufflevector(r[i], r[i + 4], 0, 8, 1, 9, 2, 10, 3, 11);
            t[2 * i + 1] = __builtin_shufflevector(r[i], r[i + 4], 4, 12, 5, 13, 6, 14, 7, 15);
#else
            t[2 * i] = __builtin_shufflevector(r[i], r[i + 2], 0, 4, 1, 5);
            t[2 * i + 1] = __builtin_shufflevector(r[i], r[i + 2], 2, 6, 3, 7);
#endif
        }
        for (int i = 0; i < FEX_VL; i++) r[i] = t[i];
    }
}
#endif

// vgetn, vputn: N entries next to each other in the rows of st entries per element, as vget and vput of each.
// References: none (array access).
template <int N>
inline void vgetn(const double* a, long st, int nl, V* o) {
#ifdef FEX_VTR
    for (int k = 0; k < N; k += FEX_VL) {
        const int m = N - k < FEX_VL ? N - k : FEX_VL;
        V r[FEX_VL];
        for (int l = 0; l < FEX_VL; l++) r[l] = row_get(a + k + st * (l < nl ? l : nl - 1), m);
        transpose(r);
        for (int i = 0; i < m; i++) o[k + i] = r[i];
    }
#else
    for (int i = 0; i < N; i++) o[i] = vget(a + i, st, nl);
#endif
}
template <int N>
inline void vputn(double* a, long st, int nl, const V* v) {
#ifdef FEX_VTR
    for (int k = 0; k < N; k += FEX_VL) {
        const int m = N - k < FEX_VL ? N - k : FEX_VL;
        V r[FEX_VL];
        for (int i = 0; i < FEX_VL; i++) r[i] = i < m ? v[k + i] : V{};
        transpose(r);
        for (int l = 0; l < nl; l++) row_put(a + k + st * l, m, r[l]);
    }
#else
    for (int i = 0; i < N; i++) vput(a + i, st, nl, v[i]);
#endif
}

// node_get: v and X0 + u of the NEN nodes of the elements e .. e + nl - 1.
// References: none (array access).
template <int NEN, class Arrays>
inline void node_get(const Arrays& S, int e, int nl, V v[NEN][3], V x[NEN][3]) {
    long n[FEX_VL][NEN];
    for (int l = 0; l < FEX_VL; l++)
        for (int a = 0; a < NEN; a++) n[l][a] = 3L * S.conn[(long)NEN * (e + (l < nl ? l : nl - 1)) + a];
    for (int a = 0; a < NEN; a++) {
#if defined(FEX_VTR) && FEX_VL == 8
        // two nodes per register, then the 4 x 4 transposition of both halves, without the fourth column
        const auto two = [&](const double* p, int l) {
            return _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_maskz_loadu_pd(7, p + n[l][a])), _mm256_maskz_loadu_pd(7, p + n[l + 4][a]), 1);
        };
        const auto turn = [](const __m512d* r, V* o) {
            const __m512d p = _mm512_unpacklo_pd(r[0], r[1]), q = _mm512_unpacklo_pd(r[2], r[3]);
            const __m512i lo = _mm512_setr_epi64(0, 1, 8, 9, 4, 5, 12, 13), hi = _mm512_setr_epi64(2, 3, 10, 11, 6, 7, 14, 15);
            o[0] = (V)_mm512_permutex2var_pd(p, lo, q);
            o[1] = (V)_mm512_permutex2var_pd(_mm512_unpackhi_pd(r[0], r[1]), lo, _mm512_unpackhi_pd(r[2], r[3]));
            o[2] = (V)_mm512_permutex2var_pd(p, hi, q);
        };
        __m512d r[4], w[4];
        for (int l = 0; l < 4; l++) {
            r[l] = _mm512_add_pd(two(S.X0, l), two(S.u, l));
            w[l] = two(S.v, l);
        }
        turn(r, x[a]);
        turn(w, v[a]);
#elif defined(FEX_VTR)
        V r[4], w[4];
        for (int l = 0; l < 4; l++) {
            r[l] = row_get(S.X0 + n[l][a], 3) + row_get(S.u + n[l][a], 3);
            w[l] = row_get(S.v + n[l][a], 3);
        }
        transpose(r);
        transpose(w);
        for (int i = 0; i < 3; i++) { x[a][i] = r[i]; v[a][i] = w[i]; }
#else
        for (int l = 0; l < FEX_VL; l++)
            for (int i = 0; i < 3; i++) {
                v[a][i][l] = S.v[n[l][a] + i];
                x[a][i][l] = S.X0[n[l][a] + i] + S.u[n[l][a] + i];
            }
#endif
    }
}
inline V vdot(const V* a, const V* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// Modes of the hexahedron: a field x_a at the nodes has the sums X_k = sum_a G_k(a) x_a with the signs G_k of xi, eta, zeta, eta zeta, xi zeta,
// xi eta, xi eta zeta (k = 0 .. 6) at the nodes, and x_a = (X_const + sum_k G_k(a) X_k) / 8. The last four are the hourglass base vectors.

// hex_modes: the seven sums X_k of the nodal vectors x, three additions of pairs instead of eight products each.
// References: none (elementary algebra).
inline void hex_modes(const V x[8][3], V X[7][3]) {
    for (int i = 0; i < 3; i++) {
        const V a0 = x[1][i] + x[0][i], a1 = x[2][i] + x[3][i], a2 = x[5][i] + x[4][i], a3 = x[6][i] + x[7][i],
                d0 = x[1][i] - x[0][i], d1 = x[2][i] - x[3][i], d2 = x[5][i] - x[4][i], d3 = x[6][i] - x[7][i];
        const V p = a1 + a0, q = a1 - a0, r = a3 + a2, s = a3 - a2, pd = d1 + d0, qd = d1 - d0, rd = d3 + d2, sd = d3 - d2;
        X[0][i] = rd + pd; X[1][i] = s + q; X[2][i] = r - p;
        X[3][i] = s - q; X[4][i] = rd - pd; X[5][i] = sd + qd; X[6][i] = sd - qd;
    }
}
// hex_nodes: f_a = sum_k G_k(a) F_k, the transposed operation: nodal forces of the forces on the modes, nodal gradients of theirs.
// References: none (elementary algebra).
inline void hex_nodes(const V F[7][3], V f[8][3]) {
    for (int i = 0; i < 3; i++) {
        const V p = F[2][i] + F[1][i], m = F[2][i] - F[1][i], P = F[4][i] + F[5][i], M = F[4][i] - F[5][i], q = F[0][i] + F[6][i], n = F[0][i] - F[6][i];
        const V a0 = F[3][i] - p, a1 = -m - F[3][i], a2 = m - F[3][i], a3 = F[3][i] + p;     // eta, zeta: - -, + -, - +, + +
        const V d0 = q - P, d1 = n - M, d2 = n + M, d3 = q + P;
        f[0][i] = a0 - d0; f[1][i] = a0 + d0; f[2][i] = a1 + d1; f[3][i] = a1 - d1;
        f[4][i] = a2 - d2; f[5][i] = a2 + d2; f[6][i] = a3 + d3; f[7][i] = a3 - d3;
    }
}
inline void cross_v(const V* a, const V* b, V* c) {
    for (int i = 0; i < 3; i++) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        c[i] = a[j] * b[k] - a[k] * b[j];
    }
}
// hex_grad: gradients of the volume with respect to the modes, B_k = dV / dX_k (b_a = sum_k G_k(a) B_k), and the volume V.
// Notes:
//   With [a, b, c] = a . (b x c), the integral of the Jacobian over the element is
//     V = [X0, X1, X2] / 64 + ([X4, X3, X2] + [X5, X1, X3] + [X0, X5, X4]) / 192:
//   the monomials of the other products are odd or have two equal vectors, so X6 does not enter and B_6 = 0. b_a is the exact integral of grad N_a
//   (grad = 0). The gradient of the centre (grad = 1) is the first term alone. V = sum_k X_kx B_kx, since V is linear in each component.
// References:
//   Flanagan, D. P. and Belytschko, T., A uniform strain hexahedron and quadrilateral with orthogonal hourglass control,
//   Int. J. Numer. Methods Eng. 17(5), 679-706, 1981 (the integral, in another form).
inline V hex_grad(int grad, const V X[7][3], V B[6][3]) {
    for (int k = 0; k < 3; k++) {
        V p[3];
        cross_v(X[(k + 1) % 3], X[(k + 2) % 3], p);
        for (int i = 0; i < 3; i++) B[k][i] = p[i] * (1. / 64.);
    }
    if (grad == 0) {
        for (int k = 0; k < 3; k++) {
            const int m = (k + 1) % 3, n = (k + 2) % 3;
            V p[3], q[3], r[3];
            cross_v(X[3 + n], X[3 + m], p);              // B_0: X5 x X4, B_1: X3 x X5, B_2: X4 x X3
            cross_v(X[n], X[3 + m], q);                  // B_3: X2 x X4 + X5 x X1, and cyclic
            cross_v(X[3 + n], X[m], r);
            for (int i = 0; i < 3; i++) {
                B[k][i] += p[i] * (1. / 192.);
                B[3 + k][i] = (q[i] + r[i]) * (1. / 192.);
            }
        }
    } else {
        for (int k = 3; k < 6; k++) for (int i = 0; i < 3; i++) B[k][i] = V{};
    }
    V vol = X[0][0] * B[0][0];
    for (int k = 1; k < 6; k++) vol += X[k][0] * B[k][0];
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
//   The scaling g = |det R|^(-1/3) only sets the way to the limit. For a determinant near one it is the first terms of its series, for the others
//   the power (evaluated when a lane needs it).
// References: Higham, N. J., Computing the polar decomposition, with applications, SIAM J. Sci. Stat. Comput. 7(4), 1160-1174, 1986.
inline void polar_v(const V* F, V* R) {
    for (int k = 0; k < 9; k++) R[k] = F[k];
    VI live = ~VI{};
    for (int it = 0; it < 8 && any(live); it++) {
        V C[9], N[9];
        const V det = inv3v(R, C), d = det - 1.;
        const VI far = ~(vabs(d) < 0.2);
        V g = 1. + d * (-1. / 3. + d * (2. / 9. - d * (14. / 81.)));
        if (any(live & far)) g = sel(far, vexp((-1. / 3.) * vlog(vmax(vabs(det), V{} + 1e-300))), g);
        const V p = 0.5 * g, h = 0.5 / g;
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

// charlen_v: characteristic length of the element (hex_char_length), B the gradients of the modes.
// Notes: sum_a |b_a|^2 = 8 sum_k |B_k|^2, since the sign vectors G_k are orthogonal with the square 8.
inline V charlen_v(int len, const V x[8][3], const V B[6][3], V vol) {
    if (len == 0) {
        V s = V{};
        for (int k = 0; k < 6; k++) s += vdot(B[k], B[k]);
        return vol / vsqrt(16. * s);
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
        const VI pos = ep > 1e-12;                      // the slope at zero with the power of the library only where a lane asks for it
        H = M.n * M.b * q * sel(pos, p / vmax(ep, V{} + 1e-12), V{} + (any(~pos) ? pow(1e-12, M.n - 1.) : 0.));
    }
    const VI cap = s >= smax;
    s = sel(cap, smax, s);
    H = sel(cap, V{}, H);
}

// curve_v: value y and slope d at x of the hardening curve k (interp_curve).
// Notes: the entries <= x are counted for all lanes at once.
inline void curve_v(const SolidMat& M, const double* tab, int k, V x, V& y, V& d) {
    const int m = (M.off[k + 1] - M.off[k]) / 2;
    const double *xs = tab + M.off[k], *ys = xs + m;
    VI c = VI{};
    for (int i = 1; i < m - 1; i++) c -= x >= xs[i];
    V x0, x1, y0, y1;
    for (int l = 0; l < FEX_VL; l++) { const long i = c[l]; x0[l] = xs[i]; x1[l] = xs[i + 1]; y0[l] = ys[i]; y1[l] = ys[i + 1]; }
    d = (y1 - y0) / (x1 - x0);
    y = y0 + d * (x - x0);
}
// flow_v: flow stress s and slope H (flow): Johnson-Cook with the factor q, or tabulated at the strain rate q (tab_flow).
inline void flow_v(const SolidMat& M, const double* tab, V ep, V q, V& s, V& H) {
    if (M.htype == 0) return jc_v(M, ep, q, s, H);
    if (M.nrate == 1) {
        curve_v(M, tab, 0, ep, s, H);
        s = sel(s < 1e-20, V{} + 1e-20, s);
    } else {
        for (int l = 0; l < FEX_VL; l++) {
            double y, h;
            tab_flow(M, tab, ep[l], q[l], y, h);
            s[l] = y;
            H[l] = h;
        }
    }
}

// j2_v: update of a J2 point (solid_update, type 1); sv, sv1 the four state variables, tab the curves of a tabulated hardening.
inline void j2_v(const SolidMat& M, const double* tab, const V* d, const V* so0, const V* sv, V dt, V alpha, V* sig, V* sv1, V& dener) {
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
    const V q = M.htype ? rate : M.c == 0. ? V{} + 1. : 1. + M.c * vlog(vmax(rate, V{} + M.eps_dot0) / M.eps_dot0);
    V sy0, H0;
    flow_v(M, tab, ep, q, sy0, H0);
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
                flow_v(M, tab, ep + x, q, sy, Hs);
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
    if (M.pres == 0) pn = M.K * vexpm1(-lv);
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

// hg_modulus_v: shear modulus of the increment of the hourglass stiffness (hg_modulus), G where the point is elastic or the mask on does not hold.
// Parameters: d, so, sn strain increment, stresses at its start and end; dener dissipated energy density.
inline V hg_modulus_v(double G, double hgmin, const V* d, const V* so, const V* sn, V dener, VI on) {
    const V tr = (d[0] + d[1] + d[2]) * (1. / 3.), dm = ((sn[0] - so[0]) + (sn[1] - so[1]) + (sn[2] - so[2])) * (1. / 3.);
    V num = V{}, den = V{}, wk = V{};
    for (int i = 0; i < 6; i++) {
        const V de = i < 3 ? d[i] - tr : 0.5 * d[i], ds = i < 3 ? (sn[i] - so[i]) - dm : sn[i] - so[i];
        num += ds * de * (i < 3 ? 1. : 2.);
        den += de * de * (i < 3 ? 1. : 2.);
        wk += 0.5 * (so[i] + sn[i]) * d[i];
    }
    const VI pl = (dener > 1e-8 * vabs(wk)) & (den > 0.) & on;
    return sel(pl, vmin(vmax(0.5 * num / sel(pl, den, V{} + 1.), V{} + hgmin * G), V{} + G), V{} + G);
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

// frame_v: element frame (hex_frame) from the modes X, the identity turned by E0 where the mask on does not hold.
// Notes: the Jacobian at the centre has the columns X_0, X_1, X_2 divided by 8; J0i and E0 are the rows of the element in S.J0ci and S.E0.
inline void frame_v(const V* J0i, const V* E0, VI on, const V X[7][3], V* E) {
    V J[9], F[9], R[9];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) J[3 * i + j] = X[j][i] * 0.125;
    mul3v(J, J0i, F);
    for (int k = 0; k < 9; k++) F[k] = sel(on, F[k], V{} + (k % 4 == 0 ? 1. : 0.));
    polar_v(F, R);
    mul3v(R, E0, E);
}

inline V sb_cbrt(V a) { return vexp((1. / 3.) * vlog(a)); }
#include "fex_hex_hg.h"
#include "fex_c3d10m.h"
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
// Parameters: B gradients of the modes, tv = sum_a v_a . b_a the rate of the volume.
inline V dt_v(const HexParams& P, const HexArrays& S, int e, int nl, const V x[8][3], const V v[8][3], const V B[6][3], V tv, V L, V Vs) {
    const V V0 = vget(S.V0 + e, 1, nl), ad = vmax(-(tv / Vs), V{});
    if (P.sb) {
        const SbHg H = {P.hg, P.icpre, P.h, P.hq, P.hs, P.dn, P.m.nu, P.m.wave, P.cs};
        const V kv = P.m.rho * V0 / Vs * L * (P.b_lin * P.cs + P.b_quad * P.b_quad * L * ad);
        V a0[3], F[7][3], b[8][3];
        vgetn<3>(S.a0 + 3L * e, 3, nl, a0);
        for (int k = 0; k < 7; k++) for (int i = 0; i < 3; i++) F[k][i] = k < 6 ? B[k][i] : V{};
        hex_nodes(F, b);
        return sb_hex<V>(H, x, v, b, Vs, V0, a0, sb_lam_v(P.m, S.sv + (long)P.nsv * e, P.nsv, 1, nl), P.m.G, P.m.rho, kv);
    }
    V wave = V{} + P.m.wave;
    if (P.m.type == 2) for (int l = 0; l < FEX_VL; l++) wave[l] = hyper_wave(P.m, S.sv + (long)P.nsv * (e + (l < nl ? l : nl - 1)));
    const V Lc = L / vsqrt(wave * Vs / (P.m.rho * V0));
    const V xi = P.b_lin + P.b_quad * P.b_quad * Lc * ad;
    return Lc * (vsqrt(1. + xi * xi) - xi);
}

// hex_dt_batch: time steps of the elements e .. e + nl - 1 on the current geometry, the bits that hex_batch writes with the forces.
// References: hex8r.py, Hex8R._stable_dt_current (torch reference).
inline void hex_dt_batch(const HexParams& P, const HexArrays& S, int e, int nl) {
    V v[8][3], x[8][3], X[7][3], W[7][3], B[6][3], tv = V{};
    node_get<8>(S, e, nl, v, x);
    V xr[8][3];
    for (int a = 0; a < 8; a++) for (int i = 0; i < 3; i++) xr[a][i] = x[a][i] - x[0][i];
    hex_modes(xr, X);
    hex_modes(v, W);
    const V vol = hex_grad(P.grad, X, B), Vs = sel(vol > 0., vol, V{} + 1.);
    for (int i = 0; i < 3; i++) {                       // the order of the sums of hex_batch
        V t = W[0][i] * B[0][i];
        for (int k = 1; k < 6; k++) t += W[k][i] * B[k][i];
        tv = i ? tv + t : t;
    }
    const V dte = dt_v(P, S, e, nl, x, v, B, tv, charlen_v(P.len, x, B, Vs), Vs);
    for (int l = 0; l < nl; l++) S.dte[e + l] = S.active[e + l] && vol[l] > 0. ? dte[l] : INFINITY;
}

// lane_update: one material point in each lane, for the materials without a vector form: d, so, sn, F and the other values of the lane l in,
// mat_update or foam_point of the element el, its state sv written where the lane is on.
// Notes: out sn, dener, dmd and the mask of the failed points. The functions are those of the loop for one element at a time.
// References: fex_solid.h, mat_update; fex_solid_foam.h, foam_point.
struct PtUpdate { V dener, dmd; VI failed; };
inline PtUpdate lane_update(const SolidMat& M, const double* tab, double* sv, long st, int nsv, const int* el, int nl, VI on, const V* d, const V* so,
                            V dt, V alpha, V clen, const V* F, V* sn) {
    PtUpdate r = {V{}, V{}, VI{}};
    if (M.x.fm && M.type == 1 && !M.x.therm) {
        // failure criteria on a J2 material: its update for all lanes, the criteria lane by lane
        V s0[6], sg[6], sm[4], sm1[4], den;
        double s0l[FEX_VL][6];
        bool fo[FEX_VL];
        for (int l = 0; l < FEX_VL; l++) {
            const int q = l < nl ? l : nl - 1;
            double sl[6];
            for (int i = 0; i < 6; i++) sl[i] = so[i][q];
            fo[l] = fail_start(M.x, sl, sv + st * q, s0l[l]);
            for (int i = 0; i < 6; i++) s0[i][l] = s0l[l][i];
        }
        vgetn<4>(sv, st, nl, sm);
        j2_v(M, tab, d, s0, sm, dt, alpha, sg, sm1, den);
        for (int i = 0; i < 6; i++) sn[i] = so[i];
        for (int l = 0; l < nl; l++) {
            double* s = sv + st * l;
            if (on[l]) {
                double dl[6], sl[6], svm[4], out[6], sv1[MAXSVS], de, dmd;
                for (int i = 0; i < 6; i++) { dl[i] = d[i][l]; sl[i] = sg[i][l]; }
                for (int k = 0; k < 4; k++) svm[k] = sm1[k][l];
                fail_finish(M, tab, dl, s0l[l], fo[l], sl, svm, den[l], s, dt[l], clen[l], out, sv1, de, dmd);
                for (int k = 0; k < nsv; k++) s[k] = sv1[k];
                for (int i = 0; i < 6; i++) sn[i][l] = out[i];
                r.dener[l] = de;
                r.dmd[l] = dmd;
            }
            r.failed[l] = mat_delete(M, s) ? -1 : 0;
        }
        return r;
    }
    for (int i = 0; i < 6; i++) sn[i] = so[i];
    for (int l = 0; l < nl; l++) {
        if (!on[l]) {
            if (nsv) r.failed[l] = (M.type >= 4 ? foam_delete(M, sv + st * l) : mat_delete(M, sv + st * l)) ? -1 : 0;
            continue;
        }
        double dl[6], sl[6], out[6], sv1[MAXSVS], z[4] = {0., 0., 0., 0.}, Fl[9], *s = sv + st * l, den, dmd = 0.;
        for (int i = 0; i < 6; i++) { dl[i] = d[i][l]; sl[i] = so[i][l]; }
        if (M.type >= 4) {
            foam_point(M, tab, el[l], dl, sl, s, dt[l], alpha[l], out, sv1, den);
            r.failed[l] = foam_delete(M, sv1) ? -1 : 0;
        } else {
            if (M.type == 2) for (int k = 0; k < 9; k++) Fl[k] = F[k][l];
            mat_update(M, tab, dl, sl, nsv ? s : z, dt[l], alpha[l], clen[l], out, sv1, den, dmd, Fl);
            r.failed[l] = nsv && mat_delete(M, sv1) ? -1 : 0;
        }
        for (int k = 0; k < nsv; k++) s[k] = sv1[k];
        for (int i = 0; i < 6; i++) sn[i][l] = out[i];
        r.dener[l] = den;
        r.dmd[l] = dmd;
    }
    return r;
}

// hex_defgrad_v: deformation gradient of the centre from the start of the analysis (hex_defgrad), in the element axes for su = 0.
inline void hex_defgrad_v(const HexParams& P, const HexArrays& S, int e, int nl, const V x[8][3], const V X[7][3], const V* J0i, const V* E, V* F) {
    V G[9];
    if (P.grad == 0) {
        V b0[24];
        vgetn<24>(S.b0V + 24L * e, 24, nl, b0);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                V s = V{};
                for (int a = 0; a < 8; a++) s += x[a][i] * b0[3 * a + j];
                G[3 * i + j] = s;
            }
    } else {
        V J[9];
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) J[3 * i + j] = X[j][i] * 0.125;
        mul3v(J, J0i, G);
    }
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) F[3 * i + j] = P.su == 0 ? E[i] * G[j] + E[3 + i] * G[3 + j] + E[6 + i] * G[6 + j] : G[3 * i + j];
}

// hex_batch: one increment of the elements e .. e + nl - 1 (hex_element), and their time step (hex_dt) for the velocities S.v.
// Notes:
//   MAT 0 elastic, 1 J2 (Johnson-Cook or tabulated hardening), 2 every other material, lane by lane (lane_update). Writes only the rows of these elements.
//   The sums over the nodes are taken over the modes of the hexahedron: with v_a and b_a in their terms sum_a v_a b_a = sum_k W_k B_k, W the modes of v.
//   The orthogonal hourglass vectors gamma_k = G_k - b (X_3+k) / V give the rates W_3+k - H X_3+k / V with H = sum_a v_a b_a, and the forces
//   Q_k gamma_k(a) = Q_k G_k(a) - (Q_k X_3+k / V) b_a: the first part goes to the mode 3 + k, the second to the stress.
// References: hex8r.py, Hex8R.forces, _hourglass, _stable_dt_current (torch reference).
template <int MAT>
inline void hex_batch(const HexParams& P, const HexArrays& S, int e, int nl, double dt0, double alpha0) {
    const SolidMat& M = P.m;
    V v[8][3], x1[8][3], dt, alpha, act;
    int el[FEX_VL];
    for (int l = 0; l < FEX_VL; l++) {
        el[l] = e + (l < nl ? l : nl - 1);
        dt[l] = fexb::inc_of<2>(S, S.dtv, el[l], 0, dt0);
        alpha[l] = fexb::inc_of<2>(S, S.dtv, el[l], 1, alpha0);
        act[l] = S.active[el[l]] ? 1. : 0.;
    }
    node_get<8>(S, e, nl, v, x1);
    const V one = V{} + 1.;
    V xr[8][3], X[7][3], Xm[7][3], W[7][3], Bm[6][3], B[6][3];
    for (int a = 0; a < 8; a++) for (int i = 0; i < 3; i++) xr[a][i] = x1[a][i] - x1[0][i];
    hex_modes(xr, X);
    hex_modes(v, W);
    for (int k = 0; k < 7; k++) for (int i = 0; i < 3; i++) Xm[k][i] = X[k][i] - 0.5 * (dt * W[k][i]);
    const V Vm = hex_grad(P.grad, Xm, Bm), V1 = hex_grad(P.grad, X, B);
    const VI on = (act > 0.) & (Vm > 0.) & (V1 > 0.);
    const V f = sel(on, one, V{}), Vs = sel(on, V1, one), iV = 1. / Vs, iVm = f * dt / sel(on, Vm, one);
    V H[9], H1[9];                                      // strain increment of the middle, velocity gradient x V of the end
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            V s = W[0][i] * Bm[0][j], t = W[0][i] * B[0][j];
            for (int k = 1; k < 6; k++) { s += W[k][i] * Bm[k][j]; t += W[k][i] * B[k][j]; }
            H[3 * i + j] = s * iVm;
            H1[3 * i + j] = t;
        }
    V E1[9], J0i[9], E0[9], d[6], so[6], sn[6];
    const bool frame = P.su == 0 || (P.hg != 3 && P.hg != 6);
    if (frame) {
        vgetn<9>(S.J0ci + 9L * e, 9, nl, J0i);
        vgetn<9>(S.E0 + 9L * e, 9, nl, E0);
        frame_v(J0i, E0, on, X, E1);
    } else if (M.type == 2) vgetn<9>(S.J0ci + 9L * e, 9, nl, J0i);
    double *sig = S.sig + 6L * e, *slo = S.sig_loc + 6L * e;
    V sig0[6];
    vgetn<6>(sig, 6, nl, sig0);
    if (P.su == 0) {                                    // Em^T H Em, stress in the element axes
        V Em[9], A[9], Hl[9];
        frame_v(J0i, E0, on, Xm, Em);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) A[3 * i + j] = Em[i] * H[j] + Em[3 + i] * H[3 + j] + Em[6 + i] * H[6 + j];
        mul3v(A, Em, Hl);
        d[0] = Hl[0]; d[1] = Hl[4]; d[2] = Hl[8]; d[3] = Hl[1] + Hl[3]; d[4] = Hl[5] + Hl[7]; d[5] = Hl[2] + Hl[6];
        vgetn<6>(slo, 6, nl, so);
    } else {                                            // Hughes-Winget rotation of the stress
        V A[9], C[9], Q[9];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                const V w = 0.25 * (H[3 * i + j] - H[3 * j + i]);
                A[3 * i + j] = (i == j ? 1. : 0.) - w;
                C[3 * i + j] = (i == j ? 1. : 0.) + w;
            }
        V Ai[9];
        inv3v(A, Ai);
        mul3v(Ai, C, Q);
        rot3v(Q, sig0, so);
        if (MAT == 2 && M.type == 3)
            for (int l = 0; l < nl; l++) {
                double q[9];
                for (int k = 0; k < 9; k++) q[k] = Q[k][l];
                rotate_sv(M, q, S.sv + (long)P.nsv * (e + l));
            }
        d[0] = H[0]; d[1] = H[4]; d[2] = H[8]; d[3] = H[1] + H[3]; d[4] = H[5] + H[7]; d[5] = H[2] + H[6];
    }
    V dener = V{};
    VI failed = VI{};
    if (MAT == 0) {
        const V tr = M.lam * (d[0] + d[1] + d[2]);
        for (int i = 0; i < 6; i++) sn[i] = i < 3 ? so[i] + (tr + 2. * M.G * d[i]) : so[i] + M.G * d[i];
    } else if (MAT == 1) {
        V sv[4], sv1[4];
        double* s = S.sv + (long)P.nsv * e;
        vgetn<4>(s, P.nsv, nl, sv);
        j2_v(M, S.tab, d, so, sv, dt, alpha, sn, sv1, dener);
        failed = sv1[0] > M.eps_max;
        for (int k = 0; k < 4; k++) sv1[k] = sel(on, sv1[k], sv[k]);
        vputn<4>(s, P.nsv, nl, sv1);
    } else {
        V F[9], clen = V{} - 1.;
        if (M.type == 2) hex_defgrad_v(P, S, e, nl, x1, X, J0i, E1, F);
        if (M.x.fm && M.x.csrc == 1) for (int l = 0; l < nl; l++) clen[l] = pow(Vs[l], 1. / 3.);
        const PtUpdate r = lane_update(M, S.tab, S.sv + (long)P.nsv * e, P.nsv, P.nsv, el, nl, on, d, so, dt, alpha, clen, F, sn);
        dener = r.dener;
        failed = r.failed;
        if (M.x.fm) vput(S.edmd + e, 1, nl, vget(S.edmd + e, 1, nl) + Vm * r.dmd * f);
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
        vputn<6>(slo, 6, nl, sn);
        rot3v(E1, sn, Sg);
    } else {
        for (int i = 0; i < 6; i++) Sg[i] = sn[i];
    }
    V sig1[6];
    for (int i = 0; i < 6; i++) sig1[i] = sel(on, Sg[i], sig0[i]);
    vputn<6>(sig, 6, nl, sig1);
    // bulk viscosity
    const V rho = M.rho * vget(S.V0 + e, 1, nl) * iV, ev = (H[0] + H[4] + H[8]) / dt, L = sel(on, charlen_v(P.len, x1, B, Vs), one);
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
    V St[9] = {Sg[0] - q, Sg[3], Sg[5], Sg[3], Sg[1] - q, Sg[4], Sg[5], Sg[4], Sg[2] - q};
    V F[7][3], dEh = V{};                               // forces on the modes
    if (P.hg != 3) {
        V Ghg = V{} + M.G;
        const int nh = P.hg >= 4 ? (P.hg == 6 ? 25 : 37) : 12;
        double* hg = S.hgs + (long)nh * e;
        if (P.hg >= 4) {
            V x0[1], x[1];
            vgetn<1>(hg + nh - 1, nh, nl, x0);
            const V m = MAT ? hh_modulus<V>(M.G, d, so, sn) : one;
            if (P.hg == 6) {
                V ep = V{}, H = V{};
                if (MAT && M.type == 1) {
                    V s[2];
                    vgetn<2>(S.sv + (long)P.nsv * e, P.nsv, nl, s);
                    ep = s[0];
                    if (MAT == 1) {
                        V y;
                        flow_v(M, S.tab, ep, M.htype ? s[1] : M.c == 0. ? one : 1. + M.c * vlog(vmax(s[1], V{} + M.eps_dot0) / M.eps_dot0), y, H);
                    } else for (int l = 0; l < FEX_VL; l++) H[l] = hard_slope(M, S.tab, S.sv + (long)P.nsv * (e + (l < nl ? l : nl - 1)));
                }
                x[0] = hh_hard<V>(M.E, M.G, H, ep, m, x0[0], MAT && M.type == 1 && M.htype == 1);
            } else x[0] = hh_flow<V>(m, x0[0]);
            x[0] = sel(on, x[0], x0[0]);
            vputn<1>(hg + nh - 1, nh, nl, x);
            Ghg = M.G * (P.hg == 6 ? vmax(x[0], V{} + HH_FLOOR_ENHANCED) : x[0]);
        } else if (P.hgpl == 1 && MAT) Ghg = hg_modulus_v(M.G, P.hgmin, d, so, sn, dener, on);
        V qd[12], Q[12], ho[12], hn[12];                // [4 i + k]: axis i of the frame, mode k
        for (int k = 0; k < 4; k++) {
            V g[3], r[3];
            for (int i = 0; i < 3; i++) g[i] = X[3 + k][i] * iV;
            for (int i = 0; i < 3; i++) r[i] = W[3 + k][i] - vdot(H1 + 3 * i, g);
            if (P.hg == 6) for (int i = 0; i < 3; i++) qd[4 * i + k] = r[i] * f;                // global axes
            else for (int i = 0; i < 3; i++) qd[4 * i + k] = (E1[i] * r[0] + E1[3 + i] * r[1] + E1[6 + i] * r[2]) * f;
        }
        const V c3 = P.hg < 3 ? vexp((1. / 3.) * vlog(Vs)) : one;       // V^(1/3)
        V ax[9], a3[3];
        if (P.hg != 0) vgetn<12>(hg, nh, nl, ho);
        if (nh == 37) {
            V r[24], p[12], bb = V{};                   // relaxing forces, their work
            vgetn<24>(hg + 12, nh, nl, r);
            for (int k = 0; k < 6; k++) for (int i = 0; i < 3; i++) bb += B[k][i] * B[k][i];
            for (int n = 0; n < 12; n++) {
                p[n] = qd[n] * dt;
                hn[n] = ho[n];
            }
            dEh = hh_relax<V>(E1, HH_CONTROL * M.G * (8. * bb) * iV, Ghg / M.G, HH_NOISE * M.G * Vs, sel(on, V{} + HH_DECAY, one), P.hg == 4, p, hn, r, r + 12) / dt;
            for (int n = 0; n < 12; n++) Q[n] = hn[n];
            vputn<24>(hg + 12, nh, nl, r);
        } else if (P.hg == 6) {
            V q[12], o[12], w[12];
            vgetn<12>(hg + 12, nh, nl, w);
            for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) ax[3 * i + j] = sel(on, 0.125 * X[j][i], V{} + (i == j ? 1. : 0.));
            for (int j = 0; j < 3; j++) a3[j] = vsqrt(ax[j] * ax[j] + ax[3 + j] * ax[3 + j] + ax[6 + j] * ax[6 + j]);
            for (int j = 0; j < 3; j++) {
                const V ia = dt / a3[j];
                for (int k = 0; k < 4; k++) q[4 * j + k] = (ax[j] * qd[k] + ax[3 + j] * qd[4 + k] + ax[6 + j] * qd[8 + k]) * ia;
            }
            hh_enhanced<V>(M.G, M.nu, Ghg / M.G, a3, Vs, q, o);
            for (int n = 0; n < 12; n++) {
                hn[n] = ho[n] + o[n] / a3[n / 4];
                hh_work<V>(ho[n], hn[n], a3[n / 4] * q[n], HH_NOISE * M.G * Vs, w[n]);
                dEh += 0.5 * (ho[n] + hn[n]) * a3[n / 4] * q[n] / dt;
            }
            for (int i = 0; i < 3; i++) for (int k = 0; k < 4; k++) Q[4 * i + k] = ax[3 * i] * hn[k] + ax[3 * i + 1] * hn[4 + k] + ax[3 * i + 2] * hn[8 + k];
            vputn<12>(hg + 12, nh, nl, w);
        } else if (P.hg <= 1) {
            const V cv = (P.h / 4.) * rho * (c3 * c3), ks = (P.hs / 4.) * M.wave * c3 * (P.hgpl == 1 ? Ghg / M.G : one) * dt * f;
            for (int n = 0; n < 12; n++) {
                const V Qv = cv * (cs + P.hq * P.h / 4. * vabs(qd[n])) * qd[n];
                if (P.hg == 0) {
                    Q[n] = Qv;
                    dEh += Qv * qd[n];
                } else {
                    hn[n] = ho[n] + ks * qd[n];
                    Q[n] = Qv + hn[n];
                    dEh += (Qv + 0.5 * (ho[n] + hn[n])) * qd[n];
                }
            }
        } else {
            const V cd = P.dn * rho * cs * c3 / 200., kd = Ghg * dt * f;
            V y[3][4], ym[3][4], Q1[3][4], Qm[3][4], a0[3];
            vgetn<3>(S.a0 + 3L * e, 3, nl, a0);
            for (int i = 0; i < 3; i++)
                for (int k = 0; k < 4; k++) {
                    const int n = 4 * i + k;
                    const V r = qd[n] * 0.125;
                    hn[n] = ho[n] + kd * r;
                    y[i][k] = hn[n] + cd * r;
                    ym[i][k] = 0.5 * (ho[n] + hn[n]) + cd * r;
                }
            phys_v(P, a0, y, Q1);
            phys_v(P, a0, ym, Qm);
            for (int i = 0; i < 3; i++)
                for (int k = 0; k < 4; k++) {
                    dEh += Qm[i][k] * (qd[4 * i + k] * 0.125);
                    Q[4 * i + k] = Q1[i][k] * 0.125;
                }
        }
        if (P.hg != 0) vputn<12>(hg, nh, nl, hn);
        for (int k = 0; k < 4; k++) {
            const V ql[3] = {Q[k], Q[4 + k], Q[8 + k]};
            for (int i = 0; i < 3; i++) {
                const V r = (P.hg == 6 ? ql[i] : vdot(E1 + 3 * i, ql)) * f;
                F[3 + k][i] = r;
                for (int j = 0; j < 3; j++) St[3 * i + j] -= r * (X[3 + k][j] * iV);
            }
        }
        dEh = dEh * dt * f;
        vput(S.ehg + e, 1, nl, vget(S.ehg + e, 1, nl) + dEh);
    } else {
        for (int k = 3; k < 7; k++) for (int i = 0; i < 3; i++) F[k][i] = V{};
    }
    for (int k = 0; k < 6; k++)
        for (int i = 0; i < 3; i++) F[k][i] = k < 3 ? vdot(St + 3 * i, B[k]) : F[k][i] + vdot(St + 3 * i, B[k]);
    V fe[8][3];
    hex_nodes(F, fe);
    for (int a = 0; a < 8; a++) for (int i = 0; i < 3; i++) fe[a][i] = fe[a][i] * f;
    vputn<24>(S.fe + 24L * e, 24, nl, fe[0]);
    vput(S.eint + e, 1, nl, vget(S.eint + e, 1, nl) + dW + w + dEh);
    vput(S.V + e, 1, nl, sel(on, V1, vget(S.V + e, 1, nl)));
    const V dte = dt_v(P, S, e, nl, x1, v, B, H1[0] + H1[4] + H1[8], L, Vs);
    for (int l = 0; l < nl; l++) {
        const bool a = on[l] && !failed[l];
        S.active[e + l] = a;
        S.dte[e + l] = a ? dte[l] : INFINITY;
    }
}
