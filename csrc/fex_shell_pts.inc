// fex_shell_pts.inc: loop over the points for one instruction set (FEX_FI_NS, FEX_VL), see fex_shell_pts.h
namespace fexs {
namespace FEX_FI_NS {
#include "fex_simd.h"
#include "fex_shell_fi.h"
// points: update of the N points of each of ng consecutive elements and their sums (resultants of fex_shell.h).
// Notes: a lane holds one point, and a register the points of one or more elements. The sums run over the points of an element in their order,
//   whatever the number of lanes and elements.
// References: plane_stress.py, J2JohnsonCookPlaneStress.update; shell4.py, ShellQEPH._plastic_factors (torch reference).
void points(const PSMat& M, int ng, int N, int nsv, const double* zeta, const double* wN, const double* wM, const PointsIn* I,
            double* sig, double* sv, bool dopf, PointSums* R) {
    constexpr int W = FEX_VL;
    const int np = ng * N;
    double D[3][PTS_GROUP * MAXN], Q[3][PTS_GROUP * MAXN];       // strain increments; 1 / dt, element strain rate, alpha
    for (int g = 0, j = 0; g < ng; g++) {
        const PointsIn& p = I[g];
        const double idt = 1. / p.dt;
        R[g] = PointSums();
        for (int k = 0; k < N; k++, j++) {
            const double zt = zeta[k] * p.t;
            for (int i = 0; i < 3; i++) D[i][j] = p.de[i] + zt * p.dk[i];
            Q[0][j] = idt; Q[1][j] = p.epsd; Q[2][j] = p.alpha;
        }
    }
    int g = 0, k = 0;                                   // element and point of the next lane in the sums
    for (int b = 0; b < np; b += W) {
        const int nl = np - b < W ? np - b : W;
        const V d[3] = {fi_get<V>(D[0] + b, 1, nl), fi_get<V>(D[1] + b, 1, nl), fi_get<V>(D[2] + b, 1, nl)};
        const V idt = fi_get<V>(Q[0] + b, 1, nl), epsd = fi_get<V>(Q[1] + b, 1, nl), va = fi_get<V>(Q[2] + b, 1, nl);
        double *sg = sig + 3 * b, *s0 = sv + nsv * b;
        V so[3], sv0[3], sv1[3], sn[3], dener = V{}, ezz = V{}, rate;
        VI yld;
        for (int i = 0; i < 3; i++) { so[i] = fi_get<V>(sg + i, 3, nl); sv0[i] = fi_get<V>(s0 + i, nsv, nl); }
        if (M.vp == 1) {
            rate = sv0[1];
        } else {
            V r = epsd;
            if (M.vp != 2) {
                const V av = (d[0] + d[1]) * (1. / 3.), e1 = d[0] - av, e2 = d[1] - av, e4 = 0.5 * d[2];
                r = vsqrt((2. / 3.) * (e1 * e1 + e2 * e2 + av * av + 2. * (e4 * e4))) * idt;
            }
            rate = va * r + (1. - va) * sv0[1];
        }
        FiRate<V> h;
        fi_rate<V, false>(M, nullptr, rate, h);
        fi_j2<V, false>(M, nullptr, nullptr, d, so, sv0, idt, h, rate, va, sn, sv1, dener, ezz, &yld);
        const V e33 = (-M.nu * (d[0] + d[1]) - (1. - 2. * M.nu) * ezz) * (1. / (1. - M.nu));
        for (int i = 0; i < 3; i++) { fi_put(sg + i, 3, nl, sn[i]); fi_put(s0 + i, nsv, nl, sv1[i]); }
        V sy = V{}, H = V{};
        if (dopf) {                                     // flow stress and slope at the start of the increment
            FiRate<V> h0;
            fi_rate<V, false>(M, nullptr, sv0[1], h0);
            const V ep = sv0[0], x = vmax(ep, V{} + EP_SLOPE);
            const V pn = M.n == 1. ? ep : vpow(vmax(ep, V{}), M.n), px = M.n == 1. ? x : vpow(x, M.n);
            const V smax = M.icc == 1 ? M.sig_max * h0.q : V{} + M.sig_max;
            const V s1 = (M.a + M.b * pn) * h0.q, sx = (M.a + M.b * px) * h0.q;
            sy = vmin(s1, smax);
            H = sel(sx >= smax, V{}, M.n == 1. ? M.b * h0.q : M.n * M.b * h0.q * px / x);
        }
        for (int l = 0; l < nl; l++) {
            PointSums& r = R[g];
            r.s33 += wN[k] * e33[l];
            r.sden += wN[k] * dener[l];
            for (int i = 0; i < 3; i++) { r.sN[i] += wN[k] * sn[i][l]; r.sM[i] += wM[k] * sn[i][l]; }
            if (sv1[0][l] >= M.eps_max) r.failed = true;
            if (dopf) {
                const bool y = yld[l] != 0;
                const double Hp = H[l] > 0. ? H[l] : 0.;
                r.lsum += y ? Hp / (Hp + M.E) : 1.;
                r.ysum += sy[l];
                r.flowing = r.flowing || y;
            }
            if (++k == N) { k = 0; g++; }
        }
    }
}

// tmaxv, tminv: tmax and tmin of fex_shell.h lane by lane: NaN when one of the two is NaN.
// Notes: the comparisons in the order of the scalar functions, so that the bits are the same.
// References: none (elementary algebra).
inline V tmaxv(V a, V b) { return sel((a != a) | (b != b), V{} + NAN, sel(a > b, a, b)); }
inline V tminv(V a, V b) { return sel((a != a) | (b != b), V{} + NAN, sel(a < b, a, b)); }
// pdv_select, pdv_effective, pdv_stress, pdv_signs, pdv_exposure: the functions pd_* of fex_shell.h lane by lane, see there.
inline void pdv_select(const PlyMat& M, const V* d, VI t1, VI t2, V& df, V& dm, V& ds) {
    const V mx = V{} + M.dmax;
    df = tminv(sel(t1, d[0], d[1]), mx);
    dm = tminv(sel(t2, d[2], d[3]), mx);
    ds = tminv(1. - (1. - d[0]) * (1. - d[1]) * (1. - d[2]) * (1. - d[3]), mx);
}
inline void pdv_effective(const PlyMat& M, const V* e, V df, V dm, V* s) {
    const V D = 1. - (1. - df) * (1. - dm) * M.nu12 * M.nu21;
    s[0] = M.E1 * (e[0] + (1. - dm) * M.nu21 * e[1]) / D;
    s[1] = M.E2 * ((1. - df) * M.nu12 * e[0] + e[1]) / D;
    s[2] = M.G12 * e[2];
}
inline void pdv_stress(const PlyMat& M, const V* e, V df, V dm, V ds, V* s) {
    const V D = 1. - (1. - df) * (1. - dm) * M.nu12 * M.nu21;
    const V a = (1. - df) * (1. - dm) * M.nu21 * M.E1;
    s[0] = ((1. - df) * M.E1 * e[0] + a * e[1]) / D;
    s[1] = (a * e[0] + (1. - dm) * M.E2 * e[1]) / D;
    s[2] = (1. - ds) * M.G12 * e[2];
}
inline void pdv_signs(const PlyMat& M, const V* e, const V* d, VI& t1, VI& t2, V* s) {
    V s0[3], df, dm, ds;
    const V z = V{} + tmin(0., M.dmax);
    pdv_effective(M, e, z, z, s0);
    pdv_select(M, d, s0[0] >= 0., s0[1] >= 0., df, dm, ds);
    pdv_effective(M, e, df, dm, s);
    t1 = s[0] >= 0.;
    t2 = s[1] >= 0.;
}
inline void pdv_exposure(const PlyMat& M, const V* s, V* f, V& th, V& md) {
    const V s1 = s[0], s2 = s[1], t = s[2], z = V{};
    if (M.crit == 0) {
        const V x = t / M.SL, q = x * x, a = s1 / M.XT, b2 = s2 / M.YT, b3 = s2 / M.ST2;
        f[0] = sel(s1 >= 0., vsqrt(a * a + M.alpha * q), z);
        f[1] = sel(s1 < 0., -s1 / M.XC, z);
        f[2] = sel(s2 >= 0., vsqrt(b2 * b2 + q), z);
        const V b = b3 * b3 + q, c = M.kmc * s2 / M.YC;
        f[3] = sel(s2 < 0., 0.5 * (c + vsqrt(c * c + 4. * b)), z);
        return;
    }
    const double R = M.SL, Rp = M.YT, Rc = M.YC;
    f[0] = sel(s1 >= 0., s1 / M.XT, z);
    f[1] = sel(s1 < 0., -s1 / M.XC, z);
    const V tR = t / R, kp = M.kA * s2 / Rp, pc = M.ppc * s2, tc = t / M.cC;
    const V fA = vsqrt(tR * tR + kp * kp) + M.ppt * s2 / R;
    const V fB = (vsqrt(t * t + pc * pc) + M.ppc * s2) / R;
    const VI neg = s2 < 0.;
    const V sn = sel(neg, s2, V{} - 1.), sc = sn / Rc;
    const V fC = (tc * tc + sc * sc) * Rc / (-sn);
    const VI isB = neg & (vabs(s2) * M.tau21c <= M.RppA * vabs(t)), isC = neg & ~isB;
    const V fi = sel(isC, fC, sel(isB, fB, fA));
    const V rr = M.RppA * t / (R * sn), cth = vsqrt(tminv((rr * rr + 1.) / M.c2, V{} + 1.));
    th = z;
    for (int l = 0; l < FEX_VL; l++) if (isC[l]) th[l] = acos(cth[l]);
    md = sel(isC, V{} + 3., sel(isB, V{} + 2., V{} + 1.));
    f[2] = sel(s2 >= 0., fi, z);
    f[3] = sel(s2 < 0., fi, z);
}
// transpose: the FEX_VL x FEX_VL block of FEX_VL registers, rows and columns exchanged.
// Notes: only for the loads and stores below; the registers are read in full.
// References: none (shuffles of the instruction set).
#if FEX_VL == 8
inline void transpose(V* r) {
    __m512d t[8], q[8];
    for (int i = 0; i < 8; i += 2) {
        t[i] = _mm512_unpacklo_pd((__m512d)r[i], (__m512d)r[i + 1]);
        t[i + 1] = _mm512_unpackhi_pd((__m512d)r[i], (__m512d)r[i + 1]);
    }
    for (int i = 0; i < 2; i++) for (int k = 0; k < 8; k += 4) {
        q[k + i] = _mm512_shuffle_f64x2(t[k + i], t[k + 2 + i], 0x88);
        q[k + 2 + i] = _mm512_shuffle_f64x2(t[k + i], t[k + 2 + i], 0xdd);
    }
    for (int i = 0; i < 4; i++) {
        r[i] = (V)_mm512_shuffle_f64x2(q[i], q[4 + i], 0x88);
        r[4 + i] = (V)_mm512_shuffle_f64x2(q[i], q[4 + i], 0xdd);
    }
}
#elif FEX_VL == 4
inline void transpose(V* r) {
    const __m256d a = _mm256_unpacklo_pd((__m256d)r[0], (__m256d)r[1]), b = _mm256_unpackhi_pd((__m256d)r[0], (__m256d)r[1]);
    const __m256d c = _mm256_unpacklo_pd((__m256d)r[2], (__m256d)r[3]), d = _mm256_unpackhi_pd((__m256d)r[2], (__m256d)r[3]);
    r[0] = (V)_mm256_permute2f128_pd(a, c, 0x20);
    r[1] = (V)_mm256_permute2f128_pd(b, d, 0x20);
    r[2] = (V)_mm256_permute2f128_pd(a, c, 0x31);
    r[3] = (V)_mm256_permute2f128_pd(b, d, 0x31);
}
#else
inline void transpose(V* r) {
    for (int i = 0; i < FEX_VL; i++) for (int k = 0; k < i; k++) { const double x = r[i][k]; r[i][k] = r[k][i]; r[k][i] = x; }
}
#endif
// rows_get, rows_put: fi_get and fi_put of m neighbouring variables of each point, by transposed blocks.
// Notes: most of the time of a ply went into these moves when each lane was filled on its own.
// References: none (array access).
inline void rows_get(const double* a, long st, int nl, int m, V* v) {
    int i = 0;
    for (; i + FEX_VL <= m; i += FEX_VL) {
        for (int l = 0; l < FEX_VL; l++) memcpy(v + i + l, a + st * (l < nl ? l : nl - 1) + i, sizeof(V));
        transpose(v + i);
    }
    for (; i < m; i++) v[i] = fi_get<V>(a + i, st, nl);
}
inline void rows_put(double* a, long st, int nl, int m, V* v) {
    int i = 0;
    for (; i + FEX_VL <= m; i += FEX_VL) {
        transpose(v + i);
        for (int l = 0; l < nl; l++) memcpy(a + st * l + i, v + i + l, sizeof(V));
    }
    for (; i < m; i++) fi_put(a + i, st, nl, v[i]);
}
// plies: update of n consecutive points of one PlyDamage material (rot_strain, rot_stress, pd_update and ply_fail_count of fex_shell.h)
// and their sums.
// Notes: the operations of the scalar functions in the same order, and the sums over the points in their order: the same bits. The divider of
//   the processors takes as long for the lanes of a vector as for single numbers, and a point has some forty divisions: a mode that
//   has not started in any lane, and the stress when no damage has grown, are not evaluated a second time.
// References: ply_damage.py, PlyDamage.update; composite.py, LayeredSection.update (torch reference); Lapczyk and Hurtado (2007).
void plies(const PlyMat& M, int n, int nsv, const double* zeta, const double* wN, const double* wM, double t, const double* de,
           const double* dk, const double* cs, const double* sn, double* sig, double* sv, double dt, double lc, PlySums& R) {
    constexpr int W = FEX_VL, NS = 27;
    const V z = V{}, one = V{} + 1.;
    for (int b = 0; b < n; b += W) {
        const int nl = n - b < W ? n - b : W;
        double *sg = sig + 3 * b, *s0 = sv + (long)nsv * b;
        const V zt = fi_get<V>(zeta + b, 1, nl) * t, c = fi_get<V>(cs + b, 1, nl), s = fi_get<V>(sn + b, 1, nl);
        const V d0_ = de[0] + zt * dk[0], d1_ = de[1] + zt * dk[1], d2_ = de[2] + zt * dk[2];
        const V cc = c * c, ss = s * s, cp = c * s;
        const V d[3] = {cc * d0_ + ss * d1_ + cp * d2_, ss * d0_ + cc * d1_ - cp * d2_, 2. * cp * (d1_ - d0_) + (cc - ss) * d2_};
        const V g0 = fi_get<V>(sg, 3, nl), g1 = fi_get<V>(sg + 1, 3, nl), g2 = fi_get<V>(sg + 2, 3, nl);
        const V so[3] = {cc * g0 + ss * g1 + 2. * cp * g2, ss * g0 + cc * g1 - 2. * cp * g2, cp * (g1 - g0) + (cc - ss) * g2};
        V a[NS];
        rows_get(s0, nsv, nl, NS, a);
        const V *eo = a + 20, *dv_old = a + 16;
        const V e[3] = {eo[0] + d[0], eo[1] + d[1], eo[2] + d[2]};
        VI t1, t2;
        V seff[3], df, dm, ds, st[3], f[4], th = a[24], md = a[25], thn = z, mdn = z;
        pdv_signs(M, e, dv_old, t1, t2, seff);
        const VI act[4] = {t1, ~t1, t2, ~t2};
        pdv_select(M, dv_old, t1, t2, df, dm, ds);
        pdv_stress(M, e, df, dm, ds, st);
        pdv_exposure(M, seff, f, thn, mdn);
        V out[NS], dv[4];
        VI newm[4];
        for (int i = 0; i < 4; i++) {
            f[i] = sel(act[i], f[i], z);
            const VI started = a[i] >= 1.;
            newm[i] = act[i] & (f[i] >= 1.) & ~started;
            V di = a[4 + i], dfin = a[8 + i], dd = a[12 + i];
            if (any(act[i] & (started | newm[i]))) {        // else the mode keeps its state: no division spent on it
                const int j = i / 2;                        // pd_equivalent: strain and stress of the sign of the mode
                const V ei = tmaxv(i % 2 ? -e[j] : e[j], z), si = tmaxv(i % 2 ? -st[j] : st[j], z), g = M.tshear ? 0.5 * e[2] : e[2], tg = st[2] * g;
                const V q = i == 0 ? vsqrt(ei * ei + M.alft * g * g) : (i == 1 ? ei : vsqrt(ei * ei + g * g));
                const V w = i == 0 ? si * ei + M.alft * tg : (i == 1 ? si * ei : si * ei + tg);
                const V dq = lc * q, seq = sel(q > 0., w / q, z);
                const V fs = sel(newm[i], f[i], one);
                di = sel(newm[i], dq / fs, di);
                const V sm = tmaxv(seq / fs, V{} + 1e-300);
                dfin = sel(newm[i], tmaxv(2. * M.Gc[i] / sm, di), dfin);
                const VI on = act[i] & (started | newm[i]) & (dq > di) & (dfin <= DBL_MAX);
                const V span = dfin - di;
                V dn = sel(span > 0., dfin * (dq - di) / (sel(dq > 0., dq, one) * sel(span > 0., span, one)), one);
                dn = tminv(tmaxv(dn, z), one);
                dd = sel(on, tmaxv(dd, dn), dd);
            }
            const V v = M.visc ? (M.eta[i] * dv_old[i] + dt * dd) / (M.eta[i] + dt) : dd;
            dv[i] = tmaxv(v, dv_old[i]);
            out[i] = tmaxv(a[i], f[i]);
            out[4 + i] = di; out[8 + i] = dfin; out[12 + i] = dd; out[16 + i] = dv[i];
        }
        V sx[3], sp[3] = {st[0], st[1], st[2]};
        if (any((dv[0] != dv_old[0]) | (dv[1] != dv_old[1]) | (dv[2] != dv_old[2]) | (dv[3] != dv_old[3]))) {    // else the same stress again
            pdv_signs(M, e, dv, t1, t2, sx);
            pdv_select(M, dv, t1, t2, df, dm, ds);
            pdv_stress(M, e, df, dm, ds, sp);
        }
        const double dlim = M.dmax * (1. - 1e-12);
        VI failed = (a[23] > 0.5) | (tmaxv(dv[0], dv[1]) >= dlim);
        if (M.failm) failed = failed | (tmaxv(dv[2], dv[3]) >= dlim);
        const V dener = (0.5 * (so[0] + sp[0]) * d[0] + 0.5 * (so[1] + sp[1]) * d[1] + 0.5 * (so[2] + sp[2]) * d[2])
                        - 0.5 * ((sp[0] * e[0] + sp[1] * e[1] + sp[2] * e[2]) - (so[0] * eo[0] + so[1] * eo[1] + so[2] * eo[2]));
        if (M.crit == 1) { const VI k = newm[2] | newm[3]; th = sel(k, thn, th); md = sel(k, mdn, md); }
        for (int i = 0; i < 3; i++) out[20 + i] = e[i];
        out[23] = sel(failed, one, z);
        out[24] = th; out[25] = md;
        out[26] = a[26] + dener;
        const V d33 = -M.nu13 * (sp[0] - so[0]) / M.E1 - M.nu23 * (sp[1] - so[1]) / M.E2;
        const V sm = -s, cm = c * sm;                       // rot_stress back into the element axes
        const V sl[3] = {cc * sp[0] + ss * sp[1] + 2. * cm * sp[2], ss * sp[0] + cc * sp[1] - 2. * cm * sp[2], cm * (sp[1] - sp[0]) + (cc - ss) * sp[2]};
        for (int i = 0; i < 3; i++) fi_put(sg + i, 3, nl, sl[i]);
        rows_put(s0, nsv, nl, NS, out);
        for (int l = 0; l < nl; l++) {
            const double wn = wN[b + l], wm = wM[b + l];
            R.s33 += wn * d33[l];
            R.sden += wn * dener[l];
            for (int i = 0; i < 3; i++) { R.sN[i] += wn * sl[i][l]; R.sM[i] += wm * sl[i][l]; }
            if (failed[l]) { R.npf += 1; R.wpf += wn; }
        }
    }
}
}  // namespace FEX_FI_NS
}  // namespace fexs
