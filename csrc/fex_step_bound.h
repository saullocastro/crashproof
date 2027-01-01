// =======================================================================================
// fex_step_bound.h: time step of a solid element from a bound of its own largest frequency (dt_bound = 'element').
//
// The equations, their proofs and the references are in crashproof/explicit/step_bound.py, the torch reference. Templates over the number
// type T of fex_simd.h: double (one element, host and CUDA) or a vector of the CPU. Included after fex_simd.h, in the same namespace.
// Lame constants: lam >= 0 here (a negative one is replaced by zero, which only raises the bound). rho: initial density, the masses being
// rho mf_I with the lumped volumes mf_I.
// =======================================================================================

// sb_root: largest eigenvalue of (lam 1 1^T + 2 mu I) diag(g), g the eigenvalues of the symmetric matrix G = {11, 22, 33, 12, 23, 13}.
// Notes:
//   x^3 - (lam + 2 mu) I1 x^2 + 4 mu (lam + mu) I2 x - 4 mu^2 (3 lam + 2 mu) I3 = 0 with the invariants of G has three real roots. The start
//   a/3 + 2/3 sqrt(a^2 - 3 b) is not below the largest one, and from there Newton's iteration falls towards it and never passes it.
// References: step_bound.py, one_point.
template <class T>
FEX_HD inline T sb_root(const T* G, T lam, double mu) {
    const T I1 = G[0] + G[1] + G[2];
    const T I2 = (G[0] * G[1] - G[3] * G[3]) + (G[1] * G[2] - G[4] * G[4]) + (G[0] * G[2] - G[5] * G[5]);
    const T I3 = G[0] * (G[1] * G[2] - G[4] * G[4]) - G[3] * (G[3] * G[2] - G[4] * G[5]) + G[5] * (G[3] * G[4] - G[1] * G[5]);
    const T a = (lam + 2. * mu) * I1, b = 4. * mu * (lam + mu) * I2, c = 4. * mu * mu * (3. * lam + 2. * mu) * I3;
    T x = a * (1. / 3.) + (2. / 3.) * vsqrt(vmax(a * a - 3. * b, 0. * a));
    for (int it = 0; it < 4; it++) {
        const T p = ((x - a) * x + b) * x - c, d = (3. * x - 2. * a) * x + b;
        x = sel((p > 0. * a) & (d > 1e-12 * a * a), x - p / d, x);
    }
    return x;
}

// sb_step: step 2 / (h + sqrt(h^2 + w2)), h = beta / 2, for the bounds w2 of the stiffness and beta of the damping.
// References: step_bound.py, step.
template <class T>
FEX_HD inline T sb_step(T w2, T beta) {
    const T h = 0.5 * beta;
    return 2. / (h + vsqrt(h * h + w2));
}

// sb_norm8: (trace A^8)^(1/8) of a symmetric positive semi-definite matrix, at least its largest eigenvalue, at most N^(1/8) times it.
// Notes: A is destroyed. Divided by its trace first, so that the powers neither overflow nor vanish.
// References: step_bound.py, trace_norm.
template <class T, int N>
FEX_HD inline T sb_norm8(T A[N][N]) {
    T tr = A[0][0], B[N][N];
    for (int i = 1; i < N; i++) tr = tr + A[i][i];
    const T r = 1. / tr;
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) A[i][j] = A[i][j] * r;
    for (int i = 0; i < N; i++)
        for (int j = i; j < N; j++) {
            T s = A[i][0] * A[j][0];
            for (int k = 1; k < N; k++) s = s + A[i][k] * A[j][k];
            B[i][j] = s; B[j][i] = s;
        }
    T q = 0. * tr;
    for (int i = 0; i < N; i++)
        for (int j = i; j < N; j++) {
            T s = B[i][0] * B[j][0];
            for (int k = 1; k < N; k++) s = s + B[i][k] * B[j][k];
            q = q + (i == j ? 1. : 2.) * s * s;
        }
    return tr * vsqrt(vsqrt(vsqrt(q)));
}

// sb_points: step of an element with NG points: w2 = (lam d + 2 mu f) / rho, beta = kv d / rho.
// Parameters:
//   A    (NG, NEN, 3) B_gI / sqrt(W_g mf_I), the gradient vectors by weight and lumped volume
//   kv   viscosity of the volume: q = -kv ev
// Notes: d and f are sb_norm8 of the matrices of the divergence (NG) and of the gradient of one component (3 NG).
// References: step_bound.py, point_solid.
template <class T, int NEN, int NG>
FEX_HD inline T sb_points(const T A[NG][NEN][3], T lam, double mu, double rho, T kv) {
    T D[NG][NG], F[3 * NG][3 * NG];
    for (int g = 0; g < NG; g++)
        for (int h = g; h < NG; h++) {
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    T s = A[g][0][i] * A[h][0][j];
                    for (int I = 1; I < NEN; I++) s = s + A[g][I][i] * A[h][I][j];
                    F[3 * g + i][3 * h + j] = s;
                    F[3 * h + j][3 * g + i] = s;
                }
            D[g][h] = F[3 * g][3 * h] + F[3 * g + 1][3 * h + 1] + F[3 * g + 2][3 * h + 2];
            D[h][g] = D[g][h];
        }
    const T d = sb_norm8<T, NG>(D), f = sb_norm8<T, 3 * NG>(F);
    return sb_step((lam * d + 2. * mu * f) / rho, kv * d / rho);
}

// sb_one: the same for Tet4, with the exact largest frequency of the element (sb_root).
// References: step_bound.py, point_solid.
template <class T, int NEN>
FEX_HD inline T sb_one(const T A[NEN][3], T lam, double mu, double rho, T kv) {
    static_assert(NEN == 4, "one point");
    T G[6];
    for (int k = 0; k < 6; k++) {
        const int i = k < 3 ? k : (k == 4 ? 1 : 0), j = k < 3 ? k : (k == 3 ? 1 : 2);
        G[k] = A[0][i] * A[0][j];
        for (int I = 1; I < NEN; I++) G[k] = G[k] + A[I][i] * A[I][j];
    }
    return sb_step(sb_root(G, lam, mu) / rho, kv * (G[0] + G[1] + G[2]) / rho);
}

// SbHg: hourglass control of a Hex8R block: kind (HexParams.hg), h, hq, hs, dn, icpre of HexParams, nu, wave modulus.
struct SbHg {
    int kind, icpre;
    double h, hq, hs, dn, nu, wave, cs;
};

// sb_hourglass: bounds ks and cv of the stiffness and viscosity of the hourglass control (kind 0 to 2) on an hourglass vector and direction.
// Parameters: qd largest square of gamma_k . v; ax (3, 3) the natural axes as columns, bb the sum of the squares of b (kinds 4 to 6); the others as in sb_hex.
// Notes: for the physical control the largest row sum of its matrix takes the place of the matrix.
// References: step_bound.py, hourglass_bounds.
template <class T>
FEX_HD inline void sb_hourglass(const SbHg& P, T qd, T V, T V0, const T* a, double mu, double rho, T& ks, T& cv, const T* ax, T bb) {
    const T c3 = sb_cbrt(V), rh = rho * V0 / V;
    ks = 0. * V;
    cv = 0. * V;
    if (P.kind >= 4) {
        ks = hh_bound(P.kind, mu, P.nu, ax, V, bb);
    } else if (P.kind <= 1) {
        cv = (P.h / 4.) * rh * (c3 * c3) * (P.cs + P.hq * P.h / 4. * vsqrt(qd));
        if (P.kind == 1) ks = (P.hs / 4.) * P.wave * c3;
    } else {
        const double n1 = P.icpre ? 4. / 3. : 2. / (1. - P.nu), n2 = P.icpre ? 2. / 3. : 2. * fabs(P.nu) / (1. - P.nu),
                     n3 = P.icpre ? 4. / 9. : 2. * (1. + P.nu) / 3.;
        const T p = a[0] * a[1] * a[2] * (8. / 3.), ia[3] = {1. / a[0], 1. / a[1], 1. / a[2]}, si = ia[0] + ia[1] + ia[2];
        T m = 0. * V;                                   // largest row sum of phys_M
        for (int i = 0; i < 3; i++) {
            m = vmax(m, ia[(i + 1) % 3] * ia[(i + 1) % 3] + ia[(i + 2) % 3] * ia[(i + 2) % 3] + ia[i] * (si - ia[i]));
            for (int j = 0; j < 3; j++) if (j != i) m = vmax(m, n1 * ia[i] * ia[i] + n2 * ia[i] * ia[j]);
            m = vmax(m, n3 * ia[i] * ia[i]);
        }
        ks = mu * p * m * (1. / 64.);
        cv = P.dn * rh * P.cs * c3 * (1. / 200.) * p * m * (1. / 64.);
    }
}

// sb_hex: step of a Hex8R element on the positions x, with its hourglass control.
// Parameters:
//   x, v  (8, 3) positions and velocities;  b  (8, 3) mean gradients times the volume V;  V0  initial volume
//   a     (3,) half lengths of the element axes (physical control)
// Notes: step_bound.py, hexahedron: the step t of the point alone (sb_root) divided by max(1, phi(t)), phi the bound of the point and the
//   hourglass modes together.
// References: step_bound.py, hexahedron.
template <class T>
FEX_HD inline T sb_hex(const SbHg& P, const T x[8][3], const T v[8][3], const T b[8][3], T V, T V0, const T* a, T lam, double mu, double rho,
                       T kv) {
    const T im = 8. / (rho * V0);                       // 1 / nodal mass
    T G[9], X2 = 0. * V, S = 0. * V, g[4][3], hb[4][3], X[4][3], bv[3][3], qd = 0. * V;
    for (int i = 0; i < 3; i++)
        for (int j = i; j < 3; j++) {
            T s = b[0][i] * b[0][j];
            for (int I = 1; I < 8; I++) s = s + b[I][i] * b[I][j];
            G[3 * i + j] = s;
            G[3 * j + i] = s;
        }
    const T sc = im / V, tr = G[0] + G[4] + G[8], G6[6] = {G[0], G[4], G[8], G[1], G[5], G[2]};
    const T t = sb_step(sb_root(G6, lam, mu) * sc, kv * tr * sc);
    if (P.kind == 3) return t;
    // gamma_k = h_k - sum_i g_ki b_i with the signs h_k and g_k = h_k . x / V: all products follow from sums with signs
    const T iV = 1. / V;
    const bool vis = P.kind <= 1 && P.hq != 0.;
    if (vis)
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                T s = b[0][i] * v[0][j];
                for (int I = 1; I < 8; I++) s = s + b[I][i] * v[I][j];
                bv[i][j] = s;
            }
    for (int k = 0; k < 4; k++) {
        for (int i = 0; i < 3; i++) { g[k][i] = 0. * V; hb[k][i] = 0. * V; X[k][i] = 0. * V; }
        for (int I = 0; I < 8; I++) {                   // signs eta zeta, xi zeta, xi eta, xi eta zeta
            const int xi = ((I + 1) >> 1) & 1, eta = (I >> 1) & 1, zeta = I >> 2;
            const double h = (k == 0 ? eta ^ zeta : (k == 1 ? xi ^ zeta : (k == 2 ? xi ^ eta : 1 ^ xi ^ eta ^ zeta))) ? -1. : 1.;
            for (int i = 0; i < 3; i++) {
                g[k][i] = g[k][i] + h * (x[I][i] - x[0][i]);
                hb[k][i] = hb[k][i] + h * b[I][i];
                if (vis) X[k][i] = X[k][i] + h * v[I][i];
            }
        }
        T w = 0. * V;
        for (int i = 0; i < 3; i++) g[k][i] = g[k][i] * iV;
        if (vis)                                        // gamma_k . v
            for (int i = 0; i < 3; i++) {
                const T q = X[k][i] - (g[k][0] * bv[0][i] + g[k][1] * bv[1][i] + g[k][2] * bv[2][i]);
                w = w + q * q;
            }
        qd = vmax(qd, w);
        for (int i = 0; i < 3; i++) {                   // gamma_k . b_i
            X[k][i] = hb[k][i] - (G[3 * i] * g[k][0] + G[3 * i + 1] * g[k][1] + G[3 * i + 2] * g[k][2]);
            X2 = X2 + X[k][i] * X[k][i];
        }
    }
    for (int k = 0; k < 4; k++) {                       // largest row sum of gamma gamma^T = 8 - g_l . hb_k - g_k . (gamma_l . b)
        T r = 0. * V;
        for (int l = 0; l < 4; l++) {
            T s = 0. * V + (k == l ? 8. : 0.);
            for (int i = 0; i < 3; i++) s = s - g[l][i] * hb[k][i] - g[k][i] * X[l][i];
            r = r + vabs(s);
        }
        S = vmax(S, r);
    }
    T ks, cv, ax[9];
    for (int i = 0; i < 3 && P.kind >= 4; i++) {
        ax[3 * i] = 0.125 * ((x[1][i] - x[0][i]) + (x[2][i] - x[3][i]) + (x[5][i] - x[4][i]) + (x[6][i] - x[7][i]));
        ax[3 * i + 1] = 0.125 * ((x[3][i] - x[0][i]) + (x[2][i] - x[1][i]) + (x[7][i] - x[4][i]) + (x[6][i] - x[5][i]));
        ax[3 * i + 2] = 0.125 * ((x[4][i] - x[0][i]) + (x[5][i] - x[1][i]) + (x[6][i] - x[2][i]) + (x[7][i] - x[3][i]));
    }
    sb_hourglass(P, qd, V, V0, a, mu, rho, ks, cv, ax, tr);
    const T u = (0.25 * t * t * ks + 0.5 * t * cv) * im, be = u * S;
    const T c2 = u * (0.25 * t * t * (3. * lam + 2. * mu) + 1.5 * t * kv) * X2 * sc;
    const T phi = 0.5 * (1. + be) + vsqrt(0.25 * (1. - be) * (1. - be) + c2);
    return t / vmax(phi, 0. * V + 1.);
}
