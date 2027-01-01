// =======================================================================================
// fex_global_step_v.h: the assembled matrix A(t) of crashproof/explicit/global_step.py (class GlobalStep: theory, bounds and references) for the
// vector loops: its parts per element stored, its products with a vector, and the bound of its drift.
//
// Record of an element, SoA in groups of 8 elements (gs_at), the same for every instruction set, scaled so that A = sum of
//   lam' (sum_I y_I . B_I)^2 + mu' / 2 |L + L^T|^2 + h' sum_k |gamma_k . y|^2,   L = sum_I y_I (x) B_I:
//   Hex8R         B_k / sqrt(V) of the modes 0 .. 5 (18; hex_grad), sqrt(V) g_k of the hourglass vectors (12; gamma_k = h_k - sum_i g_ki b_i, h_k the
//                 modes 3 .. 6, g_k = X_k / V), lam', mu', h'
//   point solids  B_gI / sqrt(W_g) (3 NEN NG), lam', mu', 0
// Zero for deleted and inverted elements.
// =======================================================================================

// gs_at: record of the element e in the array a, nd numbers per element.
// Notes: the numbers of an element lie 8 apart, so that V loads those of its lanes.
// References: none (array access).
inline double* gs_at(double* a, int nd, int e) { return a + (long)(e / 8) * 8 * nd + e % 8; }
// gs_get: number k of the records at a.
// References: none (array access).
inline V gs_get(const double* a, int k) { V v; memcpy(&v, a + 8 * k, sizeof v); return v; }
// gs_put: the same written.
// References: none (array access).
inline void gs_put(double* a, int k, V v) { memcpy(a + 8 * k, &v, sizeof v); }

// gs_coef: lam', mu', h' at the increment t.
inline void gs_coef(double t, V lam, double mu, V kv, V ks, V cv, V c[3]) {
    c[0] = 0.25 * t * t * lam + 0.5 * t * kv; c[1] = V{} + 0.25 * t * t * mu; c[2] = 0.25 * t * t * ks + 0.5 * t * cv;
}

// gs_growth: largest ratio of a coefficient to that of the record, where there is one.
inline V gs_growth(const V c[3], const double* r, int k) {
    V g = V{} + 1.;
    for (int i = 0; i < 3; i++) {
        const V o = gs_get(r, k + i);
        g = vmax(g, sel(o > 0., c[i] / sel(o > 0., o, V{} + 1.), V{} + 1.));
    }
    return g;
}

// gs_end: maxima of the drift over the elements that are left.
inline void gs_end(const bool* active, V d2, V g, VI ok, int nl, double* m) {
    for (int l = 0; l < nl; l++)
        if (active[l] && ok[l]) { m[0] = dmax(m[0], d2[l]); m[1] = dmax(m[1], g[l]); }
}

// gs_hex: record (store) of the elements e .. e + nl - 1 at the increment t, or the maxima m = {delta^2, g} of its drift.
inline void gs_hex(const HexParams& P, const HexArrays& S, int e, int nl, double* rec, double t, bool store, double* m) {
    V v[8][3], x[8][3], xr[8][3], X[7][3], W[7][3], B[6][3], a0[3], g[4][3], L[3][3], tv = V{}, qd = V{}, c[3], ks = V{}, cv = V{};
    node_get<8>(S, e, nl, v, x);
    for (int a = 0; a < 8; a++) for (int i = 0; i < 3; i++) xr[a][i] = x[a][i] - x[0][i];
    hex_modes(xr, X);
    hex_modes(v, W);
    const V vol = hex_grad(P.grad, X, B), Vs = sel(vol > 0., vol, V{} + 1.), V0 = vget(S.V0 + e, 1, nl);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            L[i][j] = W[0][i] * B[0][j];
            for (int k = 1; k < 6; k++) L[i][j] += W[k][i] * B[k][j];
        }
    for (int i = 0; i < 3; i++) tv += L[i][i];
    for (int k = 0; k < 4; k++) {
        V w = V{};
        for (int i = 0; i < 3; i++) g[k][i] = X[3 + k][i] / Vs;
        for (int i = 0; i < 3; i++) {
            const V q = W[3 + k][i] - (g[k][0] * L[i][0] + g[k][1] * L[i][1] + g[k][2] * L[i][2]);
            w += q * q;
        }
        qd = vmax(qd, w);
    }
    const V ad = vmax(-(tv / Vs), V{}), Lc = charlen_v(P.len, x, B, Vs);
    const V kv = P.m.rho * V0 / Vs * Lc * (P.b_lin * P.cs + P.b_quad * P.b_quad * Lc * ad);
    const SbHg H = {P.hg, P.icpre, P.h, P.hq, P.hs, P.dn, P.m.nu, P.m.wave, P.cs};
    vgetn<3>(S.a0 + 3L * e, 3, nl, a0);
    V ax[9], bb = V{};
    for (int i = 0; i < 3; i++) for (int k = 0; k < 3; k++) ax[3 * i + k] = 0.125 * X[k][i];
    for (int k = 0; k < 6; k++) for (int i = 0; i < 3; i++) bb += 8. * (B[k][i] * B[k][i]);
    if (P.hg != 3) sb_hourglass(H, qd, Vs, V0, a0, P.m.G, P.m.rho, ks, cv, ax, bb);
    gs_coef(t, sb_lam_v(P.m, S.sv + (long)P.nsv * e, P.nsv, 1, nl), P.m.G, kv, ks, cv, c);
    V on = V{};
    for (int l = 0; l < nl; l++) on[l] = S.active[e + l] && vol[l] > 0. ? 1. : 0.;
    const V s = vsqrt(Vs);
    double* r = gs_at(rec, 33, e);
    if (store) {
        for (int i = 0; i < 3; i++) {
            for (int k = 0; k < 6; k++) gs_put(r, 3 * k + i, on * (B[k][i] / s));
            for (int k = 0; k < 4; k++) gs_put(r, 18 + 3 * k + i, on * (g[k][i] * s));
            gs_put(r, 30 + i, i == 2 ? on * c[i] : c[i]);
        }
        return;
    }
    V d = V{}, h = V{}, D[6][3], O[6][3];
    for (int k = 0; k < 6; k++)
        for (int i = 0; i < 3; i++) {
            O[k][i] = gs_get(r, 3 * k + i); D[k][i] = B[k][i] / s;
            d += (D[k][i] - O[k][i]) * (D[k][i] - O[k][i]);
        }
    for (int k = 0; k < 4; k++)
        for (int n = 0; n < 6; n++) {
            V q = V{};
            for (int i = 0; i < 3; i++) q += g[k][i] * s * D[n][i] - gs_get(r, 18 + 3 * k + i) * O[n][i];
            h += q * q;
        }
    const V im = 8. / (P.m.rho * V0);                   // the sum over the nodes of a sum over the modes: 8 times the squares
    gs_end(S.active + e, 8. * im * ((gs_get(r, 30) + 2. * gs_get(r, 31)) * d + gs_get(r, 32) * h), gs_growth(c, r, 30), vol > 0., nl, m);
}

// gs_hex_times: forces fe of the elements for the nodal values y = S.v.
inline void gs_hex_times(const HexArrays& S, int e, int nl, double* rec) {
    V y[8][3], x[8][3], Y[7][3], B[6][3], g[4][3], L[3][3], s[3][3], F[7][3], f[8][3];
    node_get<8>(S, e, nl, y, x);
    hex_modes(y, Y);
    const double* r = gs_at(rec, 33, e);
    for (int k = 0; k < 6; k++) for (int i = 0; i < 3; i++) B[k][i] = gs_get(r, 3 * k + i);
    for (int k = 0; k < 4; k++) for (int i = 0; i < 3; i++) g[k][i] = gs_get(r, 18 + 3 * k + i);
    const V lam = gs_get(r, 30), mu = gs_get(r, 31), h = gs_get(r, 32);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            L[i][j] = Y[0][i] * B[0][j];
            for (int k = 1; k < 6; k++) L[i][j] += Y[k][i] * B[k][j];
        }
    const V p = lam * (L[0][0] + L[1][1] + L[2][2]);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) s[i][j] = mu * (L[i][j] + L[j][i]) + (i == j ? p : V{});
    for (int i = 0; i < 3; i++) for (int k = 0; k < 7; k++) F[k][i] = V{};
    for (int k = 0; k < 4; k++)
        for (int i = 0; i < 3; i++) {
            const V q = h * (Y[3 + k][i] - (g[k][0] * L[i][0] + g[k][1] * L[i][1] + g[k][2] * L[i][2]));
            F[3 + k][i] += q;
            for (int j = 0; j < 3; j++) s[i][j] -= q * g[k][j];
        }
    for (int k = 0; k < 6; k++) for (int i = 0; i < 3; i++) F[k][i] += s[i][0] * B[k][0] + s[i][1] * B[k][1] + s[i][2] * B[k][2];
    hex_nodes(F, f);
    vputn<24>(S.fe + 24L * e, 24, nl, f[0]);
}

// gs_pt: as gs_hex for the point solids.
template <int NEN, int NG>
inline void gs_pt(const PtParams& P, const PtArrays& S, int e, int nl, double* rec, double t, bool store, double* m) {
    V x[NEN][3], v[NEN][3], mf[NEN], tv = V{}, c[3], d = V{};
    TetGeo<NEN, NG> G;
    tet_nodes<NEN>(S, e, nl, v, x);
    tet_geo(S.gt, x, G);
    vgetn<NEN>(S.mfrac + (long)NEN * e, NEN, nl, mf);
    const V L = tet_len_v(G, mf), V1 = sel(G.ok, G.vol, V{} + 1.);
    for (int a = 0; a < NG; a++) for (int I = 0; I < NEN; I++) tv += vdot(v[I], G.P[a][I]);
    const V ad = vmax(-(tv / V1), V{}), kv = P.m.rho * vget(S.V0 + e, 1, nl) / V1 * L * (P.b_lin * P.cs + P.b_quad * P.b_quad * L * ad);
    gs_coef(t, sb_lam_v(P.m, S.sv + (long)P.nsv * NG * e, P.nsv, NG, nl), P.m.G, kv, V{}, V{}, c);
    V on = V{};
    for (int l = 0; l < nl; l++) on[l] = S.active[e + l] && G.ok[l] ? 1. : 0.;
    constexpr int ND = 3 * NG * NEN;
    double* r = gs_at(rec, ND + 3, e);
    for (int g = 0; g < NG; g++) {
        const V w = vsqrt(sel(G.ok, G.W[g], V{} + 1.));
        for (int I = 0; I < NEN; I++)
            for (int i = 0; i < 3; i++) {
                V s = G.C[g][G.OWN ? g : 0] * G.P[G.OWN ? g : 0][I][i];
                if (!G.OWN) for (int a = 1; a < NG; a++) s += G.C[g][a] * G.P[a][I][i];
                const int k = 3 * (NEN * g + I) + i;
                if (store) gs_put(r, k, on * (s * w));
                else { const V q = s * w - gs_get(r, k); d += q * q / mf[I]; }
            }
    }
    if (store) for (int i = 0; i < 3; i++) gs_put(r, ND + i, c[i]);
    else gs_end(S.active + e, (gs_get(r, ND) + 2. * gs_get(r, ND + 1)) * d / P.m.rho, gs_growth(c, r, ND), G.ok, nl, m);
}

// gs_pt_times: as gs_hex_times for the point solids.
template <int NEN, int NG>
inline void gs_pt_times(const PtArrays& S, int e, int nl, double* rec) {
    V y[NEN][3], x[NEN][3], f[NEN][3];
    node_get<NEN>(S, e, nl, y, x);
    constexpr int ND = 3 * NG * NEN;
    const double* r = gs_at(rec, ND + 3, e);
    const V lam = gs_get(r, ND), mu = gs_get(r, ND + 1);
    for (int I = 0; I < NEN; I++) for (int i = 0; i < 3; i++) f[I][i] = V{};
    for (int g = 0; g < NG; g++) {
        V B[NEN][3], L[3][3], s[3][3];
        for (int I = 0; I < NEN; I++) for (int i = 0; i < 3; i++) B[I][i] = gs_get(r, 3 * (NEN * g + I) + i);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                L[i][j] = V{};
                for (int I = 0; I < NEN; I++) L[i][j] += y[I][i] * B[I][j];
            }
        const V p = lam * (L[0][0] + L[1][1] + L[2][2]);
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) s[i][j] = mu * (L[i][j] + L[j][i]) + (i == j ? p : V{});
        for (int I = 0; I < NEN; I++) for (int i = 0; i < 3; i++) f[I][i] += s[i][0] * B[I][0] + s[i][1] * B[I][1] + s[i][2] * B[I][2];
    }
    vputn<3 * NEN>(S.fe + 3L * NEN * e, 3 * NEN, nl, f[0]);
}

// gs_loop: el(e, nl, m) for all batches, m the maxima of the thread; m0 receives those of all.
template <class El>
inline void gs_loop(int ne, double* m0, const El& el) {
#pragma omp parallel
    {
        double m[2] = {0., 1.};
#pragma omp for schedule(static)
        for (int b = 0; b < (ne + FEX_VL - 1) / FEX_VL; b++) el(b * FEX_VL, ne - b * FEX_VL < FEX_VL ? ne - b * FEX_VL : FEX_VL, m);
#pragma omp critical
        { m0[0] = dmax(m0[0], m[0]); m0[1] = dmax(m0[1], m[1]); }
    }
}
