// =======================================================================================
// fex_contact7.h: TYPE7 penalty contact of the general explicit solver (nodes against segments,
// non-linear penalty), one secondary node per thread, written once for the host (OpenMP) and the
// device (CUDA).
//
// Contents: the blended projection of a node on a segment (blend_segment), the penetration and
// the force of one pair (t7_pair, t7_force), the narrow phase of one secondary node
// (t7_secondary) and the node gather (t7_gather). The broad phase and the closest-point kernels
// are those of fex_contact.h (t25_broad with the gap rule gap7).
//
// Each routine is a port of the vectorised torch reference crashproof/explicit/contact.py, which
// holds the theory in its docstrings: blended_projection, _Interface._narrow, _import_offset,
// _combine, _mu, _friction_incremental, Type7._pair_gap, Type7._pass_forces, _pair_contribs,
// _add_stiffness and _assemble. Wrapped by FusedType7 of crashproof/explicit/fused_contact.py.
// All arithmetic in fp64.
//
// Pairs and sums. With the projection of OpenRadioss every segment within the gap acts on the
// node (multi), otherwise the closest one. So the results that the nodes need are kept per
// candidate pair: on (ncand,) and rows (ncand, NR7). The thread of a secondary node writes the rows
// of its own candidates and its row of `out`, with sums over its pairs in the columns of
// fex_contact.h (O_EEL ... O_SEL). The gather adds the rows of a node in the order of the torch
// segmented sum (candidate pair, slot), without atomic operations: the result does not depend on
// the thread schedule.
// =======================================================================================
#pragma once
#include "fex_contact.h"

namespace fexc {

// columns of rows
constexpr int R7_F = 0;      // pair force F = Fn n + Ft on the secondary side (3)
constexpr int R7_W = 3;      // force weights of the four main nodes
constexpr int R7_KN = 7;     // nodal stiffness of the pair
constexpr int NR7 = 8;
// column of out used by TYPE7 only: sum of the normal forces Fn of the pairs of the node
constexpr int O7_FNS = 0;
// with a coupled cohesive interface: 1 for a node released in this increment, and its largest penetration
constexpr int O7_REL = 1;
constexpr int O7_PREL = 2;

// Interface settings (constant over a run), Type7 attributes of the same names. iform 1 viscous, 2
// incremental friction; blend: projection of OpenRadioss; multi: every pair within the gap acts.
struct T7Params : T25Params {
    double vis_f;
    int iform, blend, multi;
};

// Arrays of the TYPE7 pass beside PassArrays
struct Pass7 {
    double* pimp = nullptr;          // (nsec,) offset of the penetration from a hand-over, 0: none
    const bool* own = nullptr;       // (nsec,) decomposed run: nodes that this process evaluates; null: all
    int32_t* on = nullptr;           // (ncand,) 1: the pair carries a force
    double* rows = nullptr;          // (ncand, NR7)
    // coupled cohesive interfaces, null without: bit l of a node is set while interface l bonds it on its secondary
    // (lbs) or main side (lbm)
    const int32_t *lbs = nullptr, *lbm = nullptr;     // (nn,)
    double* pc = nullptr;            // (nsec,) penetration offset of a released node; null: no offset
    int8_t* cbond = nullptr;         // (nsec,) 1: bonded in the last increment, 2: no increment yet
};

// Geometry of one pair: distance d, gap, penetration p, reduced initial penetration p0n, normal n, weights of the main nodes
// for the velocity (hv) and for the force (hf)
struct Pair7 {
    double d, gap, pen, p0n, n[3], hv[4], hf[4];
    bool valid;
};

// blend_segment: penetration, normal and weights of a point on a segment, blended over its four
// sub-triangles.
// Parameters:
//   p    (3,) point [length]
//   xs   (4, 3) segment nodes [length]
//   tri  the segment is a triangle
//   gap  gap of the pair [length]
//   n    out, (3,) unit normal [-]
//   hv   out, (4,) weights of the nodes for the velocity, sum 1 [-]
//   hf   out, (4,) weights of the nodes for the force, sum 1 [-]
// Returns:
//   penetration, 0 without contact [length]
// Notes:
//   With the closest point c_k of sub-triangle k, d_k = |x - c_k|, r_k = x - c_k and p_k =
//   max(0, g - d_k): the penetration is max p_k, the normal the direction of sum p_k r_k / d_k, and
//   hv = sum p_k h_k / sum p_k. hf is hv without its alternating component h0 = -(h1 - h2 + h3 - h4) / 4,
//   limited so that no weight becomes negative. A triangle has one closest point.
// References:
//   contact.py, blended_projection (torch reference).
FEX_HD inline double blend_segment(const double* p, const double (*xs)[3], bool tri, double gap, double* n, double* hv,
                                   double* hf) {
    double ctr[3];
    for (int c = 0; c < 3; c++)
        ctr[c] = 0.25 * xs[0][c] + 0.25 * xs[1][c] + 0.25 * xs[2][c] + 0.25 * xs[3][c];
    double pen = 0., ps = 0., ns[3] = {0., 0., 0.}, hs[4] = {0., 0., 0., 0.}, h0[4];
    for (int k = 0; k < (tri ? 1 : 4); k++) {
        const double* a = tri ? xs[0] : xs[k];
        const double* b = tri ? xs[1] : xs[(k + 1) % 4];
        const double* c = tri ? xs[2] : ctr;
        double W[3], r[3], h[4];
        cp_triangle(p, a, b, c, W);
        for (int q = 0; q < 3; q++) r[q] = p[q] - (W[0] * a[q] + W[1] * b[q] + W[2] * c[q]);
        double d = norm3(r);
        double pk = dmax(gap - d, 0.);
        if (tri) {
            h[0] = W[0]; h[1] = W[1]; h[2] = W[2]; h[3] = 0.;
        } else {
            for (int q = 0; q < 4; q++) {
                double w0 = (q == k) ? 1. : 0., w1 = (q == (k + 1) % 4) ? 1. : 0.;
                h[q] = W[0] * w0 + W[1] * w1 + W[2] * 0.25;
            }
        }
        pen = dmax(pk, pen);
        ps = ps + pk;
        for (int q = 0; q < 3; q++) ns[q] = ns[q] + pk * r[q] / dmax(d, TINY);
        for (int q = 0; q < 4; q++) {
            hs[q] = hs[q] + pk * h[q];
            if (k == 0) h0[q] = h[q];
        }
    }
    double nn = norm3(ns);
    if (nn > TINY) {
        n[0] = ns[0] / nn; n[1] = ns[1] / nn; n[2] = ns[2] / nn;
    } else {
        seg_normal(xs, n);
    }
    for (int q = 0; q < 4; q++) hv[q] = ps > 0 ? hs[q] / dmax(ps, TINY) : h0[q];
    double a0 = tri ? 0. : -0.25 * (hv[0] - hv[1] + hv[2] - hv[3]);
    if (!tri) a0 = dmin(dmax(a0, dmax(-hv[0], -hv[2])), dmin(hv[1], hv[3]));
    hf[0] = hv[0] + a0; hf[1] = hv[1] - a0; hf[2] = hv[2] + a0; hf[3] = hv[3] - a0;
    return pen;
}

// t7_pair: geometry and penetration of the pair of secondary node i and main segment j.
// Parameters:
//   P, A, E, N  interface settings, pass and solver arrays
//   xp          (3,) position of the secondary node [length]
//   pc          offset of a node released by a cohesive interface, subtracted from p and g [length]; negative: return p and
//               the validity before the offsets of the history (pc, p0)
//   g           out
// Notes:
//   Closest projection: d the distance to the closest point, n the direction from it to the node, p = g -
//   d. Blended projection: n and the weights of blend_segment, d = g - p. An offset p_imp of a hand-over
//   is added to p (blended: its positive part extends the gap, its negative part is added).
//   inacti 5, 6: p0n = min(p0, 0.95 p0 + 0.05 p') and at least 0, with p' = p (5) or p + 0.05 (g -
//   p) (6); then p and g are both reduced by p0n. The pair is valid while p > 0. A pair is skipped while a coupled cohesive
//   interface bonds one of its sides on the secondary and the other on the main side.
// References:
//   contact.py, _Interface._narrow, _cohesive_excl, _Interface._import_offset, Type7._release_offset and
//   Type7._pass_forces (torch reference).
FEX_HD inline void t7_pair(const T7Params& P, const PassArrays& A, const Pass7& E, const NodeArrays& N, int i, int j,
                           const double* xp, double pc, Pair7& g) {
    const int32_t* m = A.main + 4 * j;
    const bool tri = m[2] == m[3];
    double xs[4][3];
    seg_coords(N, m, xs, false);
    const double pim = E.pimp[i];
    double gap = gap7(A, i, j), pen;
    if (P.blend) {
        double pb = blend_segment(xp, xs, tri, gap + dmax(pim, 0.), g.n, g.hv, g.hf);
        g.d = gap - pb;
        pen = (gap - g.d) + dmin(pim, 0.);
    } else {
        double xc[3], B[3], r[3];
        int kk;
        cp_segment(xp, xs, tri, g.hv, xc, kk, B);
        sub3(xp, xc, r);
        g.d = norm3(r);
        if (g.d > 1e-12 * dmax(gap, TINY)) {
            double l = dmax(g.d, TINY);
            g.n[0] = r[0] / l; g.n[1] = r[1] / l; g.n[2] = r[2] / l;
        } else {
            seg_normal(xs, g.n);
        }
        for (int q = 0; q < 4; q++) g.hf[q] = g.hv[q];
        pen = (gap - g.d) + pim;
    }
    g.valid = pen > 0 && !A.off[i] && !A.moff[j] && !A.dsec[i] && !A.dmain[j];
    if (E.lbs) {
        const int sn = A.sec[i];
        const int32_t s = E.lbs[m[0]] | E.lbs[m[1]] | E.lbs[m[2]] | E.lbs[m[3]], b = E.lbm[m[0]] | E.lbm[m[1]] | E.lbm[m[2]] | E.lbm[m[3]];
        g.valid = g.valid && !((E.lbs[sn] & b) | (E.lbm[sn] & s));
    }
    g.p0n = 0.;
    g.pen = pen;
    if (pc < 0.) return;
    if (pc > 0.) {
        pen = pen - pc;
        gap = gap - pc;
        g.valid = g.valid && pen > 0;
    }
    if (P.inacti == 5 || P.inacti == 6) {
        const double p0 = A.p0[i];
        double p0n = p0;
        if (g.valid) {
            double q = P.inacti == 5 ? pen : pen + 0.05 * (gap - pen);
            p0n = dmax(dmin(p0, 0.95 * p0 + 0.05 * q), 0.);
        }
        g.p0n = p0n;
        pen = pen - p0n;
        gap = gap - p0n;
        g.valid = g.valid && pen > 0;
    }
    g.pen = pen;
    g.gap = gap;
}

// t7_force: force of one pair; adds to the output row o of the secondary node and writes the row of the pair.
// Parameters:
//   P, A, N    interface settings, pass and solver arrays; writes the friction history ft of node i
//   i, j       secondary node and main segment
//   g          geometry of the pair (t7_pair)
//   dt, alpha  time increment [time], factor of the friction filter [-]
//   o          in/out, (NOUT,) sums over the pairs of the node
//   row        out, (NR7,) row of the pair
// Notes:
//   k0 = K / 2, s = (g - p) / g, secant stiffness ks = k0 / s, tangent kt = k0 / s^2:
//   Fn = ks p - c vn, elastic energy k0 g^2 (s - 1 - ln s),
//   c = vis_s sqrt(2 ks ms / sa) + 0.32 ms max(-vn, 0) / (g - p), sa = s when approaching, else 1.
//   Friction, iform 1: Ft = -min(mu |Fn|, C |vt|) vt / |vt| with C = vis_f sqrt(2 ks ms / sa), filtered with
//   alpha; iform 2: Ft = ft - alpha K v dt on the tangent plane, returned to mu |Fn|, dissipation
//   (ft - Ft) . Ft / K. O_FTV holds Ft . vt.
//   Time step 2 sqrt(mh / kt), when approaching also (g - p) / (2 |vn|). Nodal stiffness kt + c / dt, with
//   iform 1 at least vis_f sqrt(2 ks ms / sa) / dt.
// References:
//   contact.py, Type7._pass_forces and the Notes of Type7 (torch reference), which cite the Radioss
//   Theory Manual, interface TYPE7.
FEX_HD inline void t7_force(const T7Params& P, const PassArrays& A, const NodeArrays& N, int i, int j, const Pair7& g,
                            double dt, double alpha, double* o, double* row) {
    const int sn = A.sec[i];
    const int32_t* mn = A.main + 4 * j;
    const double *n = g.n, pen = g.pen, gap = g.gap;
    const double ms = N.mass[sn];
    double mm = 0., vm[3] = {0., 0., 0.};
    for (int q = 0; q < 4; q++) {
        mm = (q == 0) ? g.hv[0] * N.mass[mn[0]] : mm + g.hv[q] * N.mass[mn[q]];
        for (int c = 0; c < 3; c++) vm[c] = (q == 0) ? g.hv[0] * N.v[3 * mn[0] + c] : vm[c] + g.hv[q] * N.v[3 * mn[q] + c];
    }
    double vrel[3] = {N.v[3 * sn] - vm[0], N.v[3 * sn + 1] - vm[1], N.v[3 * sn + 2] - vm[2]};
    const double K = combine_K(P, P.stfac * A.km[j], A.ks[i]);
    const double k0 = 0.5 * K;
    const double s = dmax((gap - pen) / gap, 1e-10);
    const double ksec = k0 / s;
    const double vn = dot3(vrel, n);
    const double sa = vn < 0 ? s : 1.;
    const double vis2 = 2. * ksec * ms / sa;
    double c = 0.;
    if (P.vis_s > 0) c = P.vis_s * sqrt(vis2) + 0.32 * ms * dmax(-vn, 0.) / dmax(gap - pen, 1e-10 * gap);
    const double Fn = ksec * pen - c * vn;
    double Ft[3] = {0., 0., 0.};
    double diss = 0., ftv = 0.;
    if (P.has_fric) {
        double vt[3] = {vrel[0] - vn * n[0], vrel[1] - vn * n[1], vrel[2] - vn * n[2]};
        const double mu = fric_mu(P, fabs(Fn), norm3(vt), A.area ? A.area[i] : 0.);
        if (P.iform == 1) {
            const double cf2 = P.vis_f * P.vis_f * vis2;
            const double f2 = cf2 * dot3(vt, vt);
            const double fm = mu * Fn;
            const double aa = sqrt(dmin(f2, fm * fm) / dmax(f2, TINY) * cf2);
            for (int q = 0; q < 3; q++) Ft[q] = alpha * (-aa * vt[q]) + (1. - alpha) * A.ft[3 * i + q];
        } else {
            const double aK = alpha * K;
            double ft[3], dif[3];
            for (int q = 0; q < 3; q++) ft[q] = A.ft[3 * i + q] - aK * vrel[q] * dt;
            const double fn_ = dot3(ft, n);
            for (int q = 0; q < 3; q++) ft[q] = ft[q] - fn_ * n[q];
            const double ftn = norm3(ft);
            const double lim = mu * fabs(Fn);
            const double beta = ftn > lim ? lim / dmax(ftn, TINY) : 1.;
            for (int q = 0; q < 3; q++) {
                Ft[q] = ft[q] * beta;
                dif[q] = ft[q] - Ft[q];
            }
            diss = dot3(dif, Ft) / dmax(K, TINY);
        }
        ftv = dot3(Ft, vt);
    }
    const double kt = k0 / (s * s);
    const double mh = 1. / (1. / dmax(ms, TINY) + 1. / dmax(mm, TINY));
    double dtc = 2. * sqrt(mh / kt);
    if (vn < 0) dtc = dmin(dtc, 0.5 * (gap - pen) / dmax(-vn, TINY));
    double kn = kt + c / dt;
    if (P.has_fric && P.iform == 1) kn = dmax(kn, P.vis_f * sqrt(vis2) / dt);
    for (int q = 0; q < 3; q++) {
        A.ft[3 * i + q] = Ft[q];
        o[O_FN + q] = o[O_FN + q] + Fn * n[q];
        o[O_FT + q] = o[O_FT + q] + Ft[q];
        row[R7_F + q] = Fn * n[q] + Ft[q];
    }
    for (int q = 0; q < 4; q++) row[R7_W + q] = g.hf[q];
    row[R7_KN] = kn;
    o[O7_FNS] = o[O7_FNS] + Fn;
    o[O_EEL] = o[O_EEL] + k0 * (gap * gap) * (s - 1. - log(s));
    o[O_CVV] = o[O_CVV] + c * vn * vn;
    o[O_DISS] = o[O_DISS] + diss;
    o[O_FTV] = o[O_FTV] + ftv;
    o[O_DTC] = dmin(o[O_DTC], dtc);
    o[O_SEL] = o[O_SEL] + 1.;
}

// t7_secondary: narrow phase over the candidates of secondary node i, history update and pair forces.
// Parameters:
//   P, A, E, N  interface settings, pass and solver arrays
//   i           secondary node
//   dt, alpha   see t7_force
// Notes:
//   multi: every valid pair acts; otherwise the valid pair of smallest d, the first one on ties. sel is the
//   candidate that acts (multi: the first one), -1 without contact. A node without contact forgets its friction
//   force, its initial penetration (inacti 5, 6) and the offset of a hand-over. With a coupled cohesive interface a first
//   loop finds the largest penetration pm of the node; its offset is pm in the increment of its release, afterwards
//   min(pc, pm). A node of another
//   process (own) gets an empty row of out; the rows of its pairs are left for the received ones.
// References:
//   contact.py, Type7._pass_forces and Type7._release_offset (torch reference).
FEX_HD inline void t7_secondary(const T7Params& P, const PassArrays& A, const Pass7& E, const NodeArrays& N, int i,
                                double dt, double alpha) {
    double o[NOUT];
    for (int q = 0; q < NOUT; q++) o[q] = 0.;
    o[O_DTC] = INFINITY;
    int kbest = -1;
    if (!E.own || E.own[i]) {
        const int k0 = A.cptr[i], k1 = A.cptr[i + 1];
        double xp[3];
        xnode(N, A.sec[i], xp);
        Pair7 best, g;
        best.d = INFINITY;
        best.p0n = 0.;
        double pc = 0.;
        if (E.pc) {
            double pm = 0.;
            for (int k = k0; k < k1; k++) {
                t7_pair(P, A, E, N, i, A.cj[k], xp, -1., g);
                if (g.valid) pm = dmax(pm, g.pen);
            }
            const bool bonded = (E.lbs[A.sec[i]] | E.lbm[A.sec[i]]) != 0, fresh = E.cbond[i] == 1 && !bonded;
            pc = fresh ? pm : dmin(E.pc[i], pm);
            E.pc[i] = pc;
            E.cbond[i] = bonded;
            if (fresh) {
                o[O7_REL] = 1.;
                o[O7_PREL] = pm;
            }
        }
        for (int k = k0; k < k1; k++) {
            E.on[k] = 0;
            t7_pair(P, A, E, N, i, A.cj[k], xp, pc, g);
            if (!g.valid) continue;
            if (P.multi) {
                t7_force(P, A, N, i, A.cj[k], g, dt, alpha, o, E.rows + (int64_t)NR7 * k);
                E.on[k] = 1;
                if (kbest < 0) kbest = k;
            } else if (kbest < 0 || g.d < best.d) {
                best = g;
                kbest = k;
            }
        }
        if (kbest >= 0 && !P.multi) {
            t7_force(P, A, N, i, A.cj[kbest], best, dt, alpha, o, E.rows + (int64_t)NR7 * kbest);
            E.on[kbest] = 1;
        }
        if (P.inacti == 5 || P.inacti == 6) A.p0[i] = kbest >= 0 ? best.p0n : 0.;
        if (kbest < 0) {
            E.pimp[i] = 0.;
            for (int q = 0; q < 3; q++) A.ft[3 * i + q] = 0.;
        }
    }
    A.sel[i] = kbest;
    double* out = A.out + (int64_t)NOUT * i;
    for (int q = 0; q < NOUT; q++) out[q] = o[q];
}

// t7_gather: contact force and interface stiffness of model node nd.
// Parameters:
//   G   CSR list of the entries of each node: slot 0 the secondary node ent_a (all its candidates in
//       turn), slot 1 + q the main node q of candidate ent_a
//   A   pass arrays; reads cptr
//   E   pair results; reads on, rows
//   N   solver arrays; writes f and stifn of the node
//   nd  model node
// Notes:
//   f = sum F on the secondary side and - sum hf F on the main side, stifn = sum |w| kn, in the order
//   (candidate pair, slot): fixed, so the sum does not depend on the thread schedule.
// References:
//   contact.py, _Interface._pair_contribs, _add_stiffness and _assemble (torch reference).
FEX_HD inline void t7_gather(const GatherArrays& G, const PassArrays& A, const Pass7& E, const NodeArrays& N, int nd) {
    double f[3] = {0., 0., 0.}, st = 0.;
    for (int e = G.nptr[nd]; e < G.nptr[nd + 1]; e++) {
        const int a = G.ent_a[e], slot = G.ent_b[e] & 7;
        const int k0 = slot ? a : A.cptr[a], k1 = slot ? a + 1 : A.cptr[a + 1];
        for (int k = k0; k < k1; k++) {
            if (!E.on[k]) continue;
            const double* r = E.rows + (int64_t)NR7 * k;
            const double w = slot ? -r[R7_W + slot - 1] : 1.;
            for (int c = 0; c < 3; c++) f[c] = f[c] + w * r[R7_F + c];
            st = st + fabs(w) * r[R7_KN];
        }
    }
    for (int c = 0; c < 3; c++) N.f[3 * nd + c] = f[c];
    N.stifn[nd] = st;
}

}  // namespace fexc
