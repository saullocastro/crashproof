// =======================================================================================
// fex_solid_pt_v.h: one increment of the tetrahedra Tet4 (both pressures) and Tet10M for the lanes of a vector (CPU).
//
// The same mechanics as tet_element (fex_solid.h) and pt_element, pt_nodal_pressure, pt_dt (fex_solid_pt.h; theory and references there and
// in crashproof/explicit/tetpenta.py, the torch reference), equal to them to round-off, for the settings of pt_v_ok: elastic or
// Johnson-Cook J2 points without failure model and heating. What differs:
//   - the gradient vectors of the points stay in the factors B_gI = W_g sum_a C_ga P_aI (tet_geo): strains, forces and lengths take
//     the sums over the nodes I once for each of the four functions a, not for each point and function;
//   - the 4 x 4 matrices are symmetric and positive definite, so that they are inverted without pivots;
//   - the time step of the new geometry is written with the forces, so that the geometry is not built again for it;
//   - the second pass of the nodal pressure takes volume and strains of the middle of the increment from the first.
// Included after fex_solid_v.h, in the same namespace.
// =======================================================================================

// TetGeo: geometry of NG points: B_gI = W_g sum_a C_ga P_aI, the weights W_g, their sum V and ok (all volumes positive).
// Notes: Tet4 has one function: P_I = b_I, C = 1 / V, W = V. sum_g B_gI = sum_a P_aI, since sum_g W_g C_ga = 1.
template <int NEN, int NG>
struct TetGeo {
    V P[NG][NEN][3], C[NG][NG], W[NG], vol;
    VI ok;
};

// tet_geom_v: gradient vectors b_I = V grad N_I and volume of a linear tetrahedron (tet_geom).
inline V tet_geom_v(const V* x0, const V* x1, const V* x2, const V* x3, V b[4][3]) {
    V p[3], q[3], r[3];
    for (int i = 0; i < 3; i++) { p[i] = x1[i] - x0[i]; q[i] = x2[i] - x0[i]; r[i] = x3[i] - x0[i]; }
    for (int i = 0; i < 3; i++) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        b[1][i] = (q[j] * r[k] - q[k] * r[j]) * (1. / 6.);
        b[2][i] = (r[j] * p[k] - r[k] * p[j]) * (1. / 6.);
        b[3][i] = (p[j] * q[k] - p[k] * q[j]) * (1. / 6.);
        b[0][i] = -((b[1][i] + b[2][i]) + b[3][i]);
    }
    return vdot(p, b[1]);
}

// spd_inv4: inverse of a symmetric positive definite 4 x 4 matrix, by Gauss-Jordan elimination without pivots.
// References: none (elementary algebra).
inline void spd_inv4(V A[4][4]) {
    for (int c = 0; c < 4; c++) {
        const V p = 1. / A[c][c];
        A[c][c] = V{} + 1.;
        for (int k = 0; k < 4; k++) A[c][k] = A[c][k] * p;
        for (int r = 0; r < 4; r++) {
            if (r == c) continue;
            const V f = A[r][c];
            A[r][c] = V{};
            for (int k = 0; k < 4; k++) A[r][k] -= f * A[c][k];
        }
    }
}

// tet_geo: geometry of Tet4 (pt_geom<4, 1>).
inline void tet_geo(const double*, const V x[4][3], TetGeo<4, 1>& G) {
    G.vol = tet_geom_v(x[0], x[1], x[2], x[3], G.P[0]);
    G.ok = G.vol > 0.;
    G.W[0] = sel(G.ok, G.vol, V{} + 1.);
    G.C[0][0] = 1. / G.W[0];
}

// tet_geo: geometry of Tet10M (tet10_geom).
// Notes:
//   P_aI = sum_s rs_sa b^s_I over the twelve sub-tetrahedra, the centre node folded on the mid-edge nodes; C = lam M^-1. The table lam has
//   lam_gg = p and else q with p + 3 q = 1: lam X = (p - q) X + q sum X, and its inverse is (1 - q sum) / (p - q).
// References: tetpenta.py, Tet10M._geom (torch reference).
inline void tet_geo(const double* gt, const V x[10][3], TetGeo<10, 4>& G) {
    static const int ST[12][4] = {{0, 4, 6, 7}, {1, 5, 4, 8}, {2, 6, 5, 9}, {3, 8, 7, 9}, {4, 6, 7, 10}, {4, 8, 5, 10}, {6, 5, 9, 10},
                                  {7, 9, 8, 10}, {4, 5, 6, 10}, {4, 7, 8, 10}, {6, 9, 7, 10}, {5, 8, 9, 10}};
    const double *msab = gt, *rs = gt + 192, p = gt[240], q = gt[241];
    V xc[3], Q[4][3], M[4][4], rhs[4];
    for (int i = 0; i < 3; i++) xc[i] = (x[4][i] + x[5][i] + x[6][i] + x[7][i] + x[8][i] + x[9][i]) * (1. / 6.);
    for (int a = 0; a < 4; a++) {
        for (int b = 0; b < 4; b++) M[a][b] = V{};
        for (int n = 0; n < 10; n++) for (int i = 0; i < 3; i++) G.P[a][n][i] = V{};
        for (int i = 0; i < 3; i++) Q[a][i] = V{};
    }
    G.ok = ~VI{};
    for (int s = 0; s < 12; s++) {
        const int* n = ST[s];
        V b[4][3];
        const V Vs = tet_geom_v(x[n[0]], x[n[1]], x[n[2]], n[3] == 10 ? xc : x[n[3]], b);
        G.ok &= Vs > 0.;
        for (int a = 0; a < 4; a++) {
            for (int c = a; c < 4; c++) M[a][c] += Vs * msab[16 * s + 4 * a + c];
            const double r = rs[4 * s + a];
            for (int k = 0; k < 4; k++) {
                V* o = n[k] == 10 ? Q[a] : G.P[a][n[k]];
                for (int i = 0; i < 3; i++) o[i] += r * b[k][i];
            }
        }
    }
    for (int a = 0; a < 4; a++) {
        for (int n = 4; n < 10; n++) for (int i = 0; i < 3; i++) G.P[a][n][i] += Q[a][i] * (1. / 6.);
        for (int c = a; c < 4; c++) M[a][c] = M[c][a] = sel(G.ok, M[a][c], V{} + (a == c ? 1. : 0.));
    }
    for (int a = 0; a < 4; a++) rhs[a] = ((M[a][0] + M[a][1]) + M[a][2]) + M[a][3];
    const V sum = ((rhs[0] + rhs[1]) + rhs[2]) + rhs[3];
    spd_inv4(M);
    G.vol = V{};
    for (int g = 0; g < 4; g++) {
        const V w = (rhs[g] - q * sum) * (1. / (p - q));
        G.ok &= w > 0.;
        G.W[g] = w;
    }
    for (int a = 0; a < 4; a++) {
        const V c = q * (((M[0][a] + M[1][a]) + M[2][a]) + M[3][a]);
        for (int g = 0; g < 4; g++) G.C[g][a] = (p - q) * M[g][a] + c;
        G.W[a] = sel(G.ok, G.W[a], V{} + 1.);
        G.vol += G.W[a];
    }
}

// tet_len_v: characteristic length of the element (pt_char_length).
// Notes: sum_g |B_gI|^2 / W_g = sum_ab Z_ab P_aI . P_bI with Z_ab = sum_g W_g C_ga C_gb.
template <int NEN, int NG>
inline V tet_len_v(const TetGeo<NEN, NG>& G, const V* mf) {
    V im[NEN], s = V{};
    for (int I = 0; I < NEN; I++) im[I] = 1. / mf[I];
    for (int a = 0; a < NG; a++)
        for (int b = a; b < NG; b++) {
            V z = V{}, p = V{};
            for (int g = 0; g < NG; g++) z += G.W[g] * G.C[g][a] * G.C[g][b];
            for (int I = 0; I < NEN; I++) p += vdot(G.P[a][I], G.P[b][I]) * im[I];
            s += (a == b ? 1. : 2.) * z * p;
        }
    return 2. / vsqrt(s);
}

// tet_frame_v: rotation of the corotational frame (pt_frame).
template <int NEN>
inline void tet_frame_v(const PtArrays& S, int e, int nl, const V x[NEN][3], V* R) {
    V C[9], J[9], F[9];
    for (int i = 0; i < 3; i++) for (int k = 0; k < 3; k++) C[3 * i + k] = x[k + 1][i] - x[0][i];
    for (int k = 0; k < 9; k++) J[k] = vget(S.J0i + 9L * e + k, 9, nl);
    mul3v(C, J, F);
    polar_v(F, R);
}

// tet_nodes: velocities and current positions of the nodes of the elements e .. e + nl - 1.
template <int NEN>
inline void tet_nodes(const PtArrays& S, int e, int nl, V v[NEN][3], V x[NEN][3]) {
    for (int l = 0; l < FEX_VL; l++) {
        const int32_t* cn = S.conn + (long)NEN * (e + (l < nl ? l : nl - 1));
        for (int a = 0; a < NEN; a++)
            for (int i = 0; i < 3; i++) {
                const long n = 3L * cn[a] + i;
                v[a][i][l] = S.v[n];
                x[a][i][l] = S.X0[n] + S.u[n];
            }
    }
}

// tet_put_dt: time steps of the elements, infinite for those that are eroded or inverted.
// Parameters: v (NEN, 3) velocities, read with dt_bound = 'element' only.
template <int NEN, int NG>
inline void tet_put_dt(const PtParams& P, const PtArrays& S, int e, int nl, const TetGeo<NEN, NG>& G, const V* mf, const V v[NEN][3], V L,
                       VI ok) {
    V d = L / P.cs * P.dtf;
    if (P.sb) {                                         // A_gI = B_gI / sqrt(W_g m_I) = sqrt(W_g / m_I) sum_a C_ga P_aI
        V A[NG][NEN][3], im[NEN], tv = V{};
        const V one = V{} + 1., V1 = sel(ok, G.vol, one);
        for (int I = 0; I < NEN; I++) im[I] = 1. / vsqrt(mf[I]);
        for (int a = 0; a < NG; a++) for (int I = 0; I < NEN; I++) tv += vdot(v[I], G.P[a][I]);
        for (int g = 0; g < NG; g++) {
            const V w = vsqrt(G.W[g]);
            for (int I = 0; I < NEN; I++)
                for (int i = 0; i < 3; i++) {
                    V s = G.C[g][0] * G.P[0][I][i];
                    for (int a = 1; a < NG; a++) s += G.C[g][a] * G.P[a][I][i];
                    A[g][I][i] = s * (w * im[I]);
                }
        }
        const V ad = vmax(-(tv / V1), V{}), kv = P.m.rho * vget(S.V0 + e, 1, nl) / V1 * L * (P.b_lin * P.cs + P.b_quad * P.b_quad * L * ad);
        const V lam = sb_lam_v(P.m, S.sv + (long)P.nsv * NG * e, P.nsv, NG, nl);
        if constexpr (NG == 1) d = sb_one<V, NEN>(A[0], lam, P.m.G, P.m.rho, kv);
        else d = sb_points<V, NEN, NG>(A, lam, P.m.G, P.m.rho, kv);
    }
    for (int l = 0; l < nl; l++) S.dte[e + l] = S.active[e + l] && ok[l] ? d[l] : INFINITY;
}

// tet_dt_batch: time steps of the elements e .. e + nl - 1 on the current geometry (pt_dt), the bits that tet_batch writes.
// References: tetpenta.py, _PointSolid.stable_dt_current (torch reference).
template <int NEN, int NG>
inline void tet_dt_batch(const PtParams& P, const PtArrays& S, int e, int nl) {
    V x[NEN][3], v[NEN][3], mf[NEN];
    TetGeo<NEN, NG> G;
    tet_nodes<NEN>(S, e, nl, v, x);
    tet_geo(S.gt, x, G);
    for (int a = 0; a < NEN; a++) mf[a] = vget(S.mfrac + (long)NEN * e + a, NEN, nl);
    tet_put_dt(P, S, e, nl, G, mf, v, tet_len_v(G, mf), G.ok);
}

// tet_batch: one increment of the elements e .. e + nl - 1 (pt_element) and their time steps (pt_dt).
// Parameters:
//   MAT    0 elastic, 1 J2
//   phase  0 the whole element; 1, 2 before and after the averages of the nodal pressure
// Notes: writes only the rows of these elements. The work array wk of the nodal pressure has the layout of pt_element, but the
//   entry 21, there a copy of entry 19 (symmetric stress), holds the volume of the middle of the increment, 0 for an inactive element.
// References: tetpenta.py, _PointSolid.forces, Tet4, Tet10M (torch reference).
template <int NEN, int NG, int MAT>
inline void tet_batch(const PtParams& P, const PtArrays& S, int e, int nl, double dt0, double alpha0, int phase) {
    const SolidMat& M = P.m;
    const V one = V{} + 1.;
    V x1[NEN][3], v[NEN][3], du[NEN][3], dt, alpha, act;
    tet_nodes<NEN>(S, e, nl, v, x1);
    for (int l = 0; l < FEX_VL; l++) {
        const int el = e + (l < nl ? l : nl - 1);
        dt[l] = fexb::inc_of<2>(S, S.dtv, el, 0, dt0);
        alpha[l] = fexb::inc_of<2>(S, S.dtv, el, 1, alpha0);
        act[l] = S.active[el] ? 1. : 0.;
    }
    for (int a = 0; a < NEN; a++) for (int i = 0; i < 3; i++) du[a][i] = dt * v[a][i];
    TetGeo<NEN, NG> G;
    tet_geo(S.gt, x1, G);
    V Wm[NG], Vm, so[NG][6], sn[NG][6], de[NG][6], Sg[NG][6];
    VI on, fl[NG];
    if (phase == 2) {
        for (int g = 0; g < NG; g++) {
            const double* w = S.wk + (long)PTWK * (NG * e + g);
            static const int K[6] = {18, 22, 26, 19, 23, 20};
            for (int i = 0; i < 6; i++) {
                so[g][i] = vget(w + i, PTWK * NG, nl);
                sn[g][i] = vget(w + 6 + i, PTWK * NG, nl);
                de[g][i] = vget(w + 12 + i, PTWK * NG, nl);
                Sg[g][i] = vget(w + K[i], PTWK * NG, nl);
            }
            Wm[g] = vget(w + 21, PTWK * NG, nl);
            for (int l = 0; l < FEX_VL; l++) fl[g][l] = S.failed[NG * (e + (l < nl ? l : nl - 1)) + g] ? -1 : 0;
        }
        on = Wm[0] > 0.;
        Vm = V{};
        for (int g = 0; g < NG; g++) { Wm[g] = sel(on, Wm[g], one); Vm += Wm[g]; }
    } else {
        V xm[NEN][3], h[NG][9];
        TetGeo<NEN, NG> Gm;
        for (int a = 0; a < NEN; a++) for (int i = 0; i < 3; i++) xm[a][i] = x1[a][i] - 0.5 * du[a][i];
        tet_geo(S.gt, xm, Gm);
        on = (act > 0.) & Gm.ok & G.ok;
        Vm = V{};
        for (int g = 0; g < NG; g++) { Wm[g] = sel(on, Gm.W[g], one); Vm += Wm[g]; }
        for (int a = 0; a < NG; a++)
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    V s = du[0][i] * Gm.P[a][0][j];
                    for (int I = 1; I < NEN; I++) s += du[I][i] * Gm.P[a][I][j];
                    h[a][3 * i + j] = s;
                }
        V trb = V{};
        for (int a = 0; a < NG; a++) trb += h[a][0] + h[a][4] + h[a][8];
        trb = trb / Vm;
        V Em[9], E1[9], ded = V{};
        if (P.su == 0) {
            tet_frame_v<NEN>(S, e, nl, xm, Em);
            tet_frame_v<NEN>(S, e, nl, x1, E1);
        }
        for (int g = 0; g < NG; g++) {
            const long r = (long)NG * e + g;
            double *sig = S.sig + 6 * r, *slo = S.sig_loc + 6 * r;
            V H[9], A[9], Hl[9];
            for (int k = 0; k < 9; k++) {
                V s = Gm.C[g][0] * h[0][k];
                for (int a = 1; a < NG; a++) s += Gm.C[g][a] * h[a][k];
                H[k] = s;
            }
            if (P.vol == 1) {
                const V c = (trb - ((H[0] + H[4]) + H[8])) * (1. / 3.);
                H[0] += c; H[4] += c; H[8] += c;
            }
            for (int k = 0; k < 9; k++) H[k] = sel(on, H[k], V{});
            V* d = de[g];
            if (P.su == 0) {                            // Em^T H Em, stress in the element axes
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) A[3 * i + j] = Em[i] * H[j] + Em[3 + i] * H[3 + j] + Em[6 + i] * H[6 + j];
                mul3v(A, Em, Hl);
                for (int i = 0; i < 6; i++) so[g][i] = vget(slo + i, 6 * NG, nl);
            } else {                                    // Hughes-Winget rotation of the stress
                V B[9], C[9], T[6];
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) {
                        const V w = 0.25 * (H[3 * i + j] - H[3 * j + i]);
                        A[3 * i + j] = (i == j ? 1. : 0.) - w;
                        B[3 * i + j] = (i == j ? 1. : 0.) + w;
                    }
                inv3v(A, C);
                mul3v(C, B, A);
                for (int i = 0; i < 6; i++) T[i] = vget(sig + i, 6 * NG, nl);
                rot3v(A, T, so[g]);
                for (int k = 0; k < 9; k++) Hl[k] = H[k];
            }
            d[0] = Hl[0]; d[1] = Hl[4]; d[2] = Hl[8]; d[3] = Hl[1] + Hl[3]; d[4] = Hl[5] + Hl[7]; d[5] = Hl[2] + Hl[6];
            fl[g] = VI{};
            if (MAT == 0) {
                const V tr = M.lam * (d[0] + d[1] + d[2]);
                for (int i = 0; i < 6; i++) sn[g][i] = i < 3 ? so[g][i] + (tr + 2. * M.G * d[i]) : so[g][i] + M.G * d[i];
            } else {
                V sv[4], sv1[4], dener;
                double* s = S.sv + (long)P.nsv * r;
                for (int k = 0; k < 4; k++) sv[k] = vget(s + k, P.nsv * NG, nl);
                j2_v(M, d, so[g], sv, dt, alpha, sn[g], sv1, dener);
                for (int k = 0; k < 4; k++) {
                    sv1[k] = sel(on, sv1[k], sv[k]);
                    vput(s + k, P.nsv * NG, nl, sv1[k]);
                }
                fl[g] = sv1[0] > M.eps_max;
                ded += sel(on, Wm[g] * dener, V{});
            }
            for (int l = 0; l < nl; l++) S.failed[NG * (e + l) + g] = fl[g][l] != 0;
            for (int i = 0; i < 6; i++) sn[g][i] = sel(on, sn[g][i], so[g][i]);
            if (P.su == 0) {
                for (int i = 0; i < 6; i++) vput(slo + i, 6 * NG, nl, sn[g][i]);
                rot3v(E1, sn[g], Sg[g]);
            } else {
                for (int i = 0; i < 6; i++) Sg[g][i] = sn[g][i];
            }
            for (int i = 0; i < 6; i++) vput(sig + i, 6 * NG, nl, sel(on, Sg[g][i], vget(sig + i, 6 * NG, nl)));
        }
        if (MAT) vput(S.edis + e, 1, nl, vget(S.edis + e, 1, nl) + ded);
        if (phase == 1) {
            static const int K[9] = {0, 3, 5, 3, 1, 4, 5, 4, 2};
            for (int g = 0; g < NG; g++) {
                double* w = S.wk + (long)PTWK * (NG * e + g);
                for (int i = 0; i < 6; i++) {
                    vput(w + i, PTWK * NG, nl, so[g][i]);
                    vput(w + 6 + i, PTWK * NG, nl, sn[g][i]);
                    vput(w + 12 + i, PTWK * NG, nl, de[g][i]);
                }
                for (int k = 0; k < 9; k++) vput(w + 18 + k, PTWK * NG, nl, k == 3 ? sel(on, Wm[g], V{}) : Sg[g][K[k]]);
            }
            const V Vn = sel(on, G.W[0], V{});
            vput(S.pv + e, 1, nl, ((Sg[0][0] + Sg[0][1]) + Sg[0][2]) * (1. / 3.) * Vn);
            vput(S.vv + e, 1, nl, Vn);
            return;
        }
    }
    // pressure used in the forces: an isotropic shift dp of the material stress
    const V V1 = sel(on, G.vol, one);
    V p[NG], pf[NG], dp[NG], dW = V{}, ev = V{}, pm = V{};
    for (int g = 0; g < NG; g++) pf[g] = p[g] = ((Sg[g][0] + Sg[g][1]) + Sg[g][2]) * (1. / 3.);
    if (P.nodal) {
        for (int l = 0; l < FEX_VL; l++) {
            const int32_t* cn = S.conn + (long)NEN * (e + (l < nl ? l : nl - 1));
            double s = 0.;
            for (int a = 0; a < NEN; a++) s += S.pa[cn[a]];
            pm[l] = s / NEN;
        }
        for (int g = 0; g < NG; g++) pf[g] = pm;
    }
    if (P.vol == 1) {
        pm = V{};
        for (int g = 0; g < NG; g++) pm += G.W[g] * pf[g];
        for (int g = 0; g < NG; g++) pf[g] = pm / V1;
    }
    for (int g = 0; g < NG; g++) {
        double* o = S.dp + (long)NG * e + g;
        const V dpo = vget(o, NG, nl), *d = de[g];
        dp[g] = sel(on, pf[g] - p[g], dpo);
        vput(o, NG, nl, dp[g]);
        V acc = V{};
        for (int i = 0; i < 3; i++) acc += 0.5 * ((so[g][i] + dpo) + (sn[g][i] + dp[g])) * d[i];
        for (int i = 3; i < 6; i++) acc += 0.5 * (so[g][i] + sn[g][i]) * d[i];
        dW += Wm[g] * acc;
        ev += Wm[g] * ((d[0] + d[1]) + d[2]);
    }
    dW = sel(on, dW, V{});
    // bulk viscosity on the mean volumetric rate
    V mf[NEN], q;
    for (int a = 0; a < NEN; a++) mf[a] = vget(S.mfrac + (long)NEN * e + a, NEN, nl);
    ev = ev / Vm / dt;
    const V rho = M.rho * vget(S.V0 + e, 1, nl) / V1, L = tet_len_v(G, mf);
    if ((P.bvf & 1) == 0) {
        const V ad = vmax(-ev, V{});
        q = rho * ad * L * (P.b_quad * P.b_quad * ad * L + P.b_lin * P.cs);
    } else {
        const V r = P.b_quad * L * ev;
        q = -P.b_lin * rho * P.cs * L * ev + sel(ev < 0., rho * (r * r), V{});
    }
    q = sel(on, q, V{});
    V qw = -q;
    if (P.bvf >= 2) {
        double* qo = S.evd + P.ne + e;
        qw = -0.5 * (vget(qo, 1, nl) + q);
        vput(qo, 1, nl, q);
    }
    const V dvd = sel(on, qw * ev * dt * Vm, V{});
    vput(S.evd + e, 1, nl, vget(S.evd + e, 1, nl) + dvd);
    // forces f_I = sum_a R_a P_aI, R_a = sum_g W_g C_ga (sig_g + dp_g 1) - q 1
    V f[NEN][3];
    for (int I = 0; I < NEN; I++) for (int i = 0; i < 3; i++) f[I][i] = V{};
    for (int a = 0; a < NG; a++) {
        V R[6];
        for (int i = 0; i < 6; i++) R[i] = i < 3 ? -q : V{};
        for (int g = 0; g < NG; g++) {
            const V w = NG == 1 ? one : G.W[g] * G.C[g][a];
            for (int i = 0; i < 3; i++) R[i] += w * (Sg[g][i] + dp[g]);
            for (int i = 3; i < 6; i++) R[i] += w * Sg[g][i];
        }
        const V St[9] = {R[0], R[3], R[5], R[3], R[1], R[4], R[5], R[4], R[2]};
        for (int I = 0; I < NEN; I++) for (int i = 0; i < 3; i++) f[I][i] += vdot(St + 3 * i, G.P[a][I]);
    }
    double* fo = S.fe + 3L * NEN * e;
    for (int I = 0; I < NEN; I++) for (int i = 0; i < 3; i++) vput(fo + 3 * I + i, 3 * NEN, nl, sel(on, f[I][i], V{}));
    vput(S.eint + e, 1, nl, vget(S.eint + e, 1, nl) + dW + dvd);
    vput(S.V + e, 1, nl, sel(on, V1, vget(S.V + e, 1, nl)));
    VI dead = P.ero == 0 ? VI{} : ~VI{};
    for (int g = 0; g < NG; g++) dead = P.ero == 0 ? dead | fl[g] : dead & fl[g];
    for (int l = 0; l < nl; l++) S.active[e + l] = on[l] && !dead[l];
    tet_put_dt(P, S, e, nl, G, mf, v, L, on);
}
