// =======================================================================================
// fex_solid_tsh_v.h: one increment of the solid-shell TShell8 for the lanes of a vector (CPU).
//
// The same mechanics as tsh_element and tsh_dt of fex_solid.h (theory and references there and in crashproof/explicit/tshell.py, the
// torch reference), equal to them to round-off, with the sums over the nodes taken over the modes of the hexahedron as in fex_solid_v.h, and
// the time step of the new geometry written with the forces. Points as there: vectors or lane by lane.
// Included after fex_solid_v.h, in the same namespace.
// =======================================================================================

// TshGeoV: gradients B of the modes, volume V, volumes Vk of the points, rows Ji of the inverse Jacobian at the centre.
struct TshGeoV { V B[6][3], vol, Vk[MAXNT], Ji[9]; VI ok; };

// tsh_geo_v: geometry from the modes X of the positions (tsh_geom).
// Notes: with the cofactors C_j of the centre the determinant along the axis is d0 + zeta (C_0 . X_4 + C_1 . X_3) / 8 (grad = 1).
// References: tshell.py, TShell8._geometry (torch reference).
inline void tsh_geo_v(const TshParams& P, const V X[7][3], TshGeoV& g) {
    V C[3][3];
    for (int j = 0; j < 3; j++) {
        cross_v(X[(j + 1) % 3], X[(j + 2) % 3], C[j]);
        for (int i = 0; i < 3; i++) C[j][i] = C[j][i] * (1. / 64.);
    }
    g.vol = hex_grad(P.grad, X, g.B);
    const V d0 = vdot(X[0], C[0]) * 0.125, d1 = P.grad == 1 ? (vdot(C[0], X[4]) + vdot(C[1], X[3])) * 0.125 : V{};
    g.ok = g.vol > 0.;
    for (int k = 0; k < P.N; k++) {
        g.Vk[k] = 0.5 * P.w[k] * (g.vol + 8. * d1 * P.zeta[k]);
        g.ok &= g.Vk[k] > 0.;
    }
    const V r = 1. / sel(d0 > 0., d0, V{} + 1.);
    for (int j = 0; j < 3; j++) for (int i = 0; i < 3; i++) g.Ji[3 * j + i] = C[j][i] * r;
}

// tsh_rates_v: rates r[4 i + k] = gamma_k . (velocity along the axis i of E) / 8 of the four modes, and the gradients ge, gxi of eta and xi in the
// plane of E for the bending strain (tsh_bending).
// Parameters: L = sum_a v_a b_a, W modes of the velocities, X of the positions, iV = 1 / V.
inline void tsh_rates_v(const V* E, const V* L, const V W[7][3], const V X[7][3], V iV, const V* Ji, V* r, V* ge, V* gxi) {
    for (int k = 0; k < 4; k++) {
        V g[3], q[3];
        for (int i = 0; i < 3; i++) g[i] = X[3 + k][i] * iV;
        for (int i = 0; i < 3; i++) q[i] = W[3 + k][i] - vdot(L + 3 * i, g);
        for (int i = 0; i < 3; i++) r[4 * i + k] = (E[i] * q[0] + E[3 + i] * q[1] + E[6 + i] * q[2]) * 0.125;
    }
    for (int j = 0; j < 2; j++) {
        gxi[j] = Ji[0] * E[j] + Ji[1] * E[3 + j] + Ji[2] * E[6 + j];
        ge[j] = Ji[3] * E[j] + Ji[4] * E[3 + j] + Ji[5] * E[6 + j];
    }
}

// tsh_M_v: matrix of the stabilisation applied to y (tsh_M).
inline void tsh_M_v(const TshParams& P, const V* a, const V y[3][4], V o[3][4]) {
    const V p = a[0] * a[1] * a[2] * (8. / 3.), ia[3] = {1. / a[0], 1. / a[1], 1. / a[2]};
    const double nu = P.m.nu, n1 = 2. / (1. - nu), n2 = 2. * nu / (1. - nu), n3 = 2. * (1. + nu) / 3., c = 1. - P.cap;
    V h[3][3];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) h[i][j] = p * ia[i] * ia[j];
    o[0][0] = (h[2][2] + c * h[1][1]) * y[0][0] + c * h[0][1] * y[1][1] + h[0][2] * y[2][2];
    o[1][1] = (h[2][2] + c * h[0][0]) * y[1][1] + c * h[0][1] * y[0][0] + h[1][2] * y[2][2];
    o[2][2] = (h[0][0] + h[1][1]) * y[2][2] + h[0][2] * y[0][0] + h[1][2] * y[1][1];
    for (int i = 0; i < 3; i++) {
        for (int m = 0; m < 3; m++) if (i != m) o[i][m] = (i + m == 1 ? c : 1.) * (n1 * h[i][i] * y[i][m] + n2 * h[i][m] * y[m][i]);
        o[i][3] = n3 * h[i][i] * y[i][3];
    }
}

// tsh_dt_batch: time steps of the elements e .. e + nl - 1 on the current geometry (tsh_dt), the bits that tsh_batch writes.
// References: tshell.py, TShell8.stable_dt_current (torch reference).
inline void tsh_dt_batch(const TshParams& P, const TshArrays& S, int e, int nl) {
    V v[8][3], x[8][3], xr[8][3], X[7][3], B[6][3];
    node_get<8>(S, e, nl, v, x);
    for (int a = 0; a < 8; a++) for (int i = 0; i < 3; i++) xr[a][i] = x[a][i] - x[0][i];
    hex_modes(xr, X);
    const V vol = hex_grad(P.grad, X, B), d = charlen_v(P.len, x, B, vol) / P.cs * P.dtf;
    for (int l = 0; l < nl; l++) S.dte[e + l] = S.active[e + l] ? d[l] : INFINITY;
}

// tsh_batch: one increment of the elements e .. e + nl - 1 (tsh_element) and their time steps (tsh_dt).
// Parameters: MAT  0 elastic, 1 J2 (Johnson-Cook or tabulated hardening), 2 every other material, lane by lane
// Notes: writes only the rows of these elements.
// References: tshell.py, TShell8.forces (torch reference).
template <int MAT>
inline void tsh_batch(const TshParams& P, const TshArrays& S, int e, int nl, double dt0, double alpha0) {
    const SolidMat& M = P.m;
    const int N = P.N;
    const V one = V{} + 1.;
    V v[8][3], x1[8][3], xr[8][3], X[7][3], Xm[7][3], W[7][3], dt, alpha, act;
    int el[FEX_VL];
    for (int l = 0; l < FEX_VL; l++) {
        el[l] = e + (l < nl ? l : nl - 1);
        dt[l] = fexb::inc_of<2>(S, S.dtv, el[l], 0, dt0);
        alpha[l] = fexb::inc_of<2>(S, S.dtv, el[l], 1, alpha0);
        act[l] = S.active[el[l]] ? 1. : 0.;
    }
    node_get<8>(S, e, nl, v, x1);
    for (int a = 0; a < 8; a++) for (int i = 0; i < 3; i++) xr[a][i] = x1[a][i] - x1[0][i];
    hex_modes(xr, X);
    hex_modes(v, W);
    for (int k = 0; k < 7; k++) for (int i = 0; i < 3; i++) Xm[k][i] = X[k][i] - 0.5 * (dt * W[k][i]);
    TshGeoV gm, g1;
    tsh_geo_v(P, Xm, gm);
    tsh_geo_v(P, X, g1);
    const VI on = (act > 0.) & gm.ok & g1.ok;
    const V f = sel(on, one, V{}), Vs = sel(on, g1.vol, one), iV = 1. / Vs, iVm = 1. / sel(on, gm.vol, one);
    V Hm[9], H1[9], H[9], J0i[9], E0[9], Em[9], E1[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            V s = W[0][i] * gm.B[0][j], t = W[0][i] * g1.B[0][j];
            for (int k = 1; k < 6; k++) { s += W[k][i] * gm.B[k][j]; t += W[k][i] * g1.B[k][j]; }
            Hm[3 * i + j] = s;
            H1[3 * i + j] = t;
            H[3 * i + j] = s * iVm * dt * f;
        }
    vgetn<9>(S.J0ci + 9L * e, 9, nl, J0i);
    vgetn<9>(S.E0 + 9L * e, 9, nl, E0);
    frame_v(J0i, E0, on, Xm, Em);
    frame_v(J0i, E0, on, X, E1);
    V A[9], Hl[9], r[12], ge[2], gxi[2], Lh[2][2];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) A[3 * i + j] = Em[i] * H[j] + Em[3 + i] * H[3 + j] + Em[6 + i] * H[6 + j];
    mul3v(A, Em, Hl);
    tsh_rates_v(Em, Hm, W, Xm, iVm, gm.Ji, r, ge, gxi);
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) Lh[i][j] = (r[4 * i] * ge[j] + r[4 * i + 1] * gxi[j]) * dt * f;
    const V dc[6] = {Hl[0], Hl[4], Hl[8], Hl[1] + Hl[3], Hl[5] + Hl[7], Hl[2] + Hl[6]};
    const V dh[4] = {Lh[0][0], Lh[1][1], -P.nub * (Lh[0][0] + Lh[1][1]), Lh[0][1] + Lh[1][0]};
    const V L = sel(on, charlen_v(P.len, x1, g1.B, Vs), one);
    V clen = V{} - 1.;
    if (MAT == 2 && M.x.fm && M.x.csrc == 1) for (int l = 0; l < nl; l++) clen[l] = pow(Vs[l], 1. / 3.);
    else if (MAT == 2 && M.x.fm && M.x.csrc == 2) clen = charlen_v(P.len, x1, g1.B, Vs);
    else if (MAT == 2 && M.x.fm && M.x.csrc == 3) {     // area of the mid-surface: 4 |J_0 x J_1|
        V c[3];
        cross_v(X[0], X[1], c);
        clen = vsqrt(vsqrt(vdot(c, c)) * (1. / 16.));
    }
    V dW = V{}, ded = V{}, gsum = V{}, sbar[6], Mb[3] = {V{}, V{}, V{}};
    double wsum = 0.;
    VI anyp = VI{}, any1 = VI{}, all1 = ~VI{}, fl[MAXNT];
    for (int i = 0; i < 6; i++) sbar[i] = V{};
    for (int k = 0; k < N; k++) {
        const long q = (long)N * e + k;
        V d[6], so[6], sn[6], Sg[6], sig[6], dener = V{};
        for (int i = 0; i < 6; i++) d[i] = i < 4 ? dc[i] + P.zeta[k] * dh[i] : dc[i];
        vgetn<6>(S.sig_loc + 6 * q, 6L * N, nl, so);
        fl[k] = VI{};
        if (MAT == 0) {
            const V tr = M.lam * (d[0] + d[1] + d[2]);
            for (int i = 0; i < 6; i++) sn[i] = i < 3 ? so[i] + (tr + 2. * M.G * d[i]) : so[i] + M.G * d[i];
        } else if (MAT == 1) {
            V sv[4], sv1[4];
            double* s = S.sv + (long)P.nsv * q;
            vgetn<4>(s, (long)P.nsv * N, nl, sv);
            j2_v(M, S.tab, d, so, sv, dt, alpha, sn, sv1, dener);
            for (int j = 0; j < 4; j++) sv1[j] = sel(on, sv1[j], sv[j]);
            vputn<4>(s, (long)P.nsv * N, nl, sv1);
            fl[k] = sv1[0] > M.eps_max;
        } else {
            const PtUpdate u = lane_update(M, S.tab, S.sv + (long)P.nsv * q, (long)P.nsv * N, P.nsv, el, nl, on, d, so, dt, alpha, clen, nullptr, sn);
            dener = u.dener;
            fl[k] = u.failed;
        }
        any1 |= fl[k];
        for (int i = 0; i < 6; i++) sn[i] = sel(on, sn[i], so[i]);
        if (P.hgpl == 1) {                              // mean through the thickness of the moduli of the points
            const V Gk = MAT ? hg_modulus_v(M.G, P.hgmin, d, so, sn, dener, on) : V{} + M.G;
            anyp |= Gk != M.G;
            gsum += Gk * P.w[k];
            wsum += P.w[k];
        }
        const V Vm = gm.Vk[k] * f, V1 = g1.Vk[k];
        V acc = V{};
        for (int i = 0; i < 6; i++) {
            acc += (so[i] + sn[i]) * d[i];
            sbar[i] += V1 * sn[i];
        }
        dW += Vm * 0.5 * acc;
        ded += Vm * dener;
        const V c = V1 * P.zeta[k];
        Mb[0] += c * (sn[0] - P.nub * sn[2]);
        Mb[1] += c * (sn[1] - P.nub * sn[2]);
        Mb[2] += c * sn[3];
        vputn<6>(S.sig_loc + 6 * q, 6L * N, nl, sn);
        rot3v(E1, sn, Sg);
        vgetn<6>(S.sig + 6 * q, 6L * N, nl, sig);
        for (int i = 0; i < 6; i++) sig[i] = sel(on, Sg[i], sig[i]);
        vputn<6>(S.sig + 6 * q, 6L * N, nl, sig);
    }
    if (MAT) vput(S.edis + e, 1, nl, vget(S.edis + e, 1, nl) + ded);
    for (int k = 0; k < N; k++) {
        if (M.x.fm && M.x.npts > 1) fl[k] = any1;       // the same decision at all points
        all1 &= fl[k];
        for (int l = 0; l < nl; l++) S.failed[N * (e + l) + k] = fl[k][l] != 0;
    }
    // bulk viscosity
    const V rho = M.rho * vget(S.V0 + e, 1, nl) * iV, ev = (H[0] + H[4] + H[8]) / dt, ad = vmax(-ev, V{});
    const V q = rho * ad * L * (P.b_quad * P.b_quad * ad * L + P.b_lin * P.cs) * f;
    V w = -q * ev * dt * gm.vol * f;
    if (P.ero >= 2) {
        double* qo = S.evd + P.ne + e;
        w = -0.5 * (vget(qo, 1, nl) + q) * ev * dt * gm.vol * f;
        vput(qo, 1, nl, q);
    }
    vput(S.evd + e, 1, nl, vget(S.evd + e, 1, nl) + w);
    V Sg[6], F[7][3];
    for (int i = 0; i < 6; i++) sbar[i] = sbar[i] * iV;
    rot3v(E1, sbar, Sg);
    V St[9] = {Sg[0] - q, Sg[3], Sg[5], Sg[3], Sg[1] - q, Sg[4], Sg[5], Sg[4], Sg[2] - q};
    // bending moments and stabilisation: forces Q on the modes 3 + k along the axes of the element
    V a0[3], ho[12], hn[12], y[3][4], ym[3][4], Q[3][4], Qm[3][4], dEh = V{};
    tsh_rates_v(E1, H1, W, X, iV, g1.Ji, r, ge, gxi);
    vgetn<3>(S.a0 + 3L * e, 3, nl, a0);
    vgetn<12>(S.hgs + 12L * e, 12, nl, ho);
    const V cd = P.dn * rho * P.cs * vexp((1. / 3.) * vlog(Vs)) / 200., Ghg = sel(anyp, gsum / (wsum > 0. ? wsum : 1.), V{} + M.G), kd = Ghg * dt * f;
    for (int i = 0; i < 3; i++)
        for (int k = 0; k < 4; k++) {
            const int n = 4 * i + k;
            r[n] = r[n] * f;
            hn[n] = ho[n] + kd * r[n];
            y[i][k] = hn[n] + cd * r[n];
            ym[i][k] = 0.5 * (ho[n] + hn[n]) + cd * r[n];
        }
    vputn<12>(S.hgs + 12L * e, 12, nl, hn);
    tsh_M_v(P, a0, y, Q);
    tsh_M_v(P, a0, ym, Qm);
    for (int i = 0; i < 3; i++) for (int k = 0; k < 4; k++) dEh += Qm[i][k] * r[4 * i + k];
    dEh = dEh * dt * f;
    Q[0][0] += Mb[0] * ge[0] + Mb[2] * ge[1];
    Q[1][0] += Mb[2] * ge[0] + Mb[1] * ge[1];
    Q[0][1] += Mb[0] * gxi[0] + Mb[2] * gxi[1];
    Q[1][1] += Mb[2] * gxi[0] + Mb[1] * gxi[1];
    for (int k = 0; k < 4; k++) {
        const V ql[3] = {Q[0][k], Q[1][k], Q[2][k]};
        for (int i = 0; i < 3; i++) {
            const V t = vdot(E1 + 3 * i, ql) * 0.125 * f;
            F[3 + k][i] = t;
            for (int j = 0; j < 3; j++) St[3 * i + j] -= t * (X[3 + k][j] * iV);
        }
    }
    for (int k = 0; k < 6; k++)
        for (int i = 0; i < 3; i++) F[k][i] = k < 3 ? vdot(St + 3 * i, g1.B[k]) : F[k][i] + vdot(St + 3 * i, g1.B[k]);
    V fe[8][3];
    hex_nodes(F, fe);
    for (int a = 0; a < 8; a++) for (int i = 0; i < 3; i++) fe[a][i] = fe[a][i] * f;
    vputn<24>(S.fe + 24L * e, 24, nl, fe[0]);
    vput(S.ehg + e, 1, nl, vget(S.ehg + e, 1, nl) + dEh);
    vput(S.eint + e, 1, nl, vget(S.eint + e, 1, nl) + dW + w + dEh);
    vput(S.V + e, 1, nl, sel(on, g1.vol, vget(S.V + e, 1, nl)));
    VI dead = VI{};
    for (int k = 0; k < N; k++) dead |= fl[k];
    if (P.ero & 1) dead = all1;
    const V dte = L / P.cs * P.dtf;
    for (int l = 0; l < nl; l++) {
        const bool a = on[l] && !dead[l];
        S.active[e + l] = a;
        S.dte[e + l] = a ? dte[l] : INFINITY;
    }
}
