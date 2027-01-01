// =======================================================================================
// fex_edge.h: contact between edges with a memory per pair of edges, one function per pair and stage, for CPU (OpenMP loops in
// fex_edge_loops.cpp) and CUDA (fex_edge_k.cu). All arithmetic in fp64.
//
// References: crashproof/explicit/edge_contact.py, EdgeContact (torch reference; the law is in its Notes).
//   V. J. Lumelsky, On fast computation of distance between line segments, Inf. Process. Lett. 21 (1985) 55-61,
//   doi:10.1016/0020-0190(85)90032-8 (closest points).
//
// Stages of an increment, each a loop over the candidate pairs or the nodes, no atomic operations:
//   1 e_geometry  closest points, side, normal; does the pair count; did it end
//   2 e_receiver  an ended pair chooses the nearest pair that takes its energy
//   3 e_force     energy of the donors, elastic penetration, forces, new state
//   4 e_gather    forces and stiffnesses of a node from the sorted list of its (pair, slot) entries
//   5 e_step      bound of omega^2 of a pair
// Before the sharing of the stiffnesses (increment_penalty.py) the stages 1 to 3 and
//   6 e_announce  a pair that gets a force and had none goes to the state with the stiffness of a pair alone; its first column is 2, or 3 if it was tracked
//
// Arrays (row-major): X0, u, v, f (nn, 3), mass, stifn, sk (nn,)
//   edge (ne, 2) nodes, h, ke, len (ne,), round, level (ne,), seg (ne, 4) segment of the shell normal
//   ci, cj (m,) edges of the pairs; S, Snew (m, 12) state; o (m, 19) results; g (m, 11) geometry; recv (m,)
//   count (ne, 2): edges that take part at the two nodes; 1 at the free end of a line
//   group (m, 4), gptr, gpair, flip (m, 4), gflip: pairs with the same node of both edges
//   nptr (nn + 1,), ent (4 m,): 4 pair + slot of the entries of a node
// =======================================================================================
#pragma once
#include <cmath>
#include <cstdint>
#include "fex_contact.h"

namespace fexe {
using fexc::cross3; using fexc::dmax; using fexc::dmin; using fexc::dot3; using fexc::clampd; using fexc::TINY;

constexpr int NS = 12, NO = 19, NG = 11;
constexpr double LATERAL = 0.01, PARALLEL = 1e-6;

struct Arrays {
    int nn, m;
    const double *X0, *u, *v, *mass, *h, *ke, *len;
    const int32_t *edge, *round, *level, *seg, *ci, *cj, *group, *gptr, *gpair, *flip, *gflip, *count, *nptr, *ent;
    const double* S;
    double *Snew, *o, *g, *f, *stifn, *sk;
    int32_t* recv;
    double fric, vis, stfac, mdt[2];
};
// columns of g: n (3), signed distance, distance, s, t, then flags
enum { G_SIG = 3, G_D = 4, G_S = 5, G_T = 6, G_GEO = 7, G_END = 8, G_BALL = 9, G_PASS = 10 };

FEX_HD inline void pos(const Arrays& A, int n, double* x) {
    for (int c = 0; c < 3; c++) x[c] = A.X0[3 * n + c] + A.u[3 * n + c];
}

// slip: relative displacement of the increment at the positions s, t of a pair [length]
FEX_HD inline void slip(const Arrays& A, const int32_t* a, const int32_t* b, double s, double t, double dt, double* d) {
    for (int c = 0; c < 3; c++)
        d[c] = (((1. - s) * A.v[3 * a[0] + c] + s * A.v[3 * a[1] + c]) - ((1. - t) * A.v[3 * b[0] + c] + t * A.v[3 * b[1] + c])) * dt;
}

// extent: half thickness of edge i along n [length]; a border reaches h |n . a|, a the normal of its segment.
FEX_HD inline double extent(const Arrays& A, int i, const double* n) {
    if (A.round[i]) return A.h[i];
    double xs[4][3], a[3];
    for (int q = 0; q < 4; q++) pos(A, A.seg[4 * i + q], xs[q]);
    fexc::seg_normal(xs, a);
    return A.h[i] * fabs(dot3(n, a));
}

// energy of the previous increment that an elastic pair brings: k e0 (e0 + c0) / 2
FEX_HD inline double own_energy(const Arrays& A, int k, double dt) {
    const double* S = A.S + NS * k;
    double d[3];
    slip(A, A.edge + 2 * A.ci[k], A.edge + 2 * A.cj[k], S[7], S[8], dt, d);
    return 0.5 * S[2] * S[1] * (S[1] - dot3(S + 4, d));
}

FEX_HD inline void e_geometry(const Arrays& A, int k, double dt) {
    const int i = A.ci[k], j = A.cj[k];
    const int32_t *ea = A.edge + 2 * i, *eb = A.edge + 2 * j;
    const double* S = A.S + NS * k;
    double* g = A.g + NG * k;
    double a[3], b[3], c[3], d2[3], d1[3], r0[3], r[3];
    pos(A, ea[0], a); pos(A, ea[1], b); pos(A, eb[0], c); pos(A, eb[1], d2);
    for (int q = 0; q < 3; q++) { d1[q] = b[q] - a[q]; d2[q] -= c[q]; r0[q] = a[q] - c[q]; }
    // closest points (EdgeContact._closest)
    const double AA = dmax(dot3(d1, d1), TINY), E = dmax(dot3(d2, d2), TINY), B = dot3(d1, d2), cc = dot3(d1, r0), ff = dot3(d2, r0);
    const double den = AA * E - B * B, s0 = -cc / AA, s1 = (B - cc) / AA;
    const bool par = den <= PARALLEL * AA * E;
    const double lo = dmax(dmin(s0, s1), 0.), hi = dmin(dmax(s0, s1), 1.);
    double s = par ? clampd(0.5 * (lo + hi), 0., 1.) : clampd((B * ff - cc * E) / den, 0., 1.);
    double t = (B * s + ff) / E;
    if (t < 0) s = clampd(s0, 0., 1.);
    else if (t > 1) s = clampd(s1, 0., 1.);
    t = clampd(t, 0., 1.);
    for (int q = 0; q < 3; q++) r[q] = (a[q] + s * d1[q]) - (c[q] + t * d2[q]);
    const double d = sqrt(dot3(r, r));
    // common normal and side
    const bool on = S[0] == 1. || S[0] == 3.;
    double nx[3], dl[3];
    slip(A, ea, eb, s, t, dt, dl);
    if (par) {
        const double z = dot3(r, d1) / AA;
        for (int q = 0; q < 3; q++) nx[q] = r[q] - z * d1[q];
        const double l = dmax(sqrt(dot3(nx, nx)), TINY);
        for (int q = 0; q < 3; q++) nx[q] = on ? S[4 + q] : nx[q] / l;
    } else {
        cross3(d1, d2, nx);
        const double l = dmax(sqrt(dot3(nx, nx)), TINY);
        for (int q = 0; q < 3; q++) nx[q] /= l;
    }
    const double q = dot3(r, nx);
    const double dl2 = dot3(dl, dl), tie = -1e-10 * sqrt(dl2);   // edges in one plane, or that just meet: the side is not one of round-off
    const bool up = q >= tie;
    const bool passed = !on && !par && (up != (q - dot3(dl, nx) >= tie)) && (d * d <= dl2);
    const double sg = on ? (dot3(S + 4, nx) >= 0 ? 1. : -1.) : (up != passed ? 1. : -1.);
    double sig = q * sg;
    const int32_t *oi = A.count + 2 * i, *oj = A.count + 2 * j;    // 1: the free end of a line
    const bool end = (s <= 0 && oi[0] == 1) || (s >= 1 && oi[1] == 1) || (t <= 0 && oj[0] == 1) || (t >= 1 && oj[1] == 1);
    const bool ball = A.round[i] && A.round[j] && (end || (par && hi > lo)) && (!on || sig > 0) && d > 0;
    for (int w = 0; w < 3; w++) g[w] = ball ? r[w] / dmax(d, TINY) : nx[w] * sg;
    if (ball) sig = d;
    const double lat = sqrt(dmax(d * d - q * q, 0.));
    double near = LATERAL * dmin(A.len[i], A.len[j]);
    if (on) near = dmax(near, 0.5 * fabs(q));
    const int li = A.level[i], lj = A.level[j];
    const bool there = li > 0 && lj > 0 && (li == 1 || lj == 1);
    const bool geo = there && (ball || (lat <= near && (on || !par)));
    g[G_SIG] = sig; g[G_D] = d; g[G_S] = s; g[G_T] = t;
    g[G_GEO] = geo; g[G_BALL] = ball; g[G_PASS] = passed ? -tie : 0.;      // G_PASS: the penetration from which it counts, below zero
    g[G_END] = (on && S[0] < 2. && S[1] > 0 && !geo) ? (there ? 1. : 2.) : 0.;      // 2: an edge has gone
}

FEX_HD inline void e_receiver(const Arrays& A, int k) {
    A.recv[k] = -1;
    if (A.g[NG * k + G_END] != 1.) return;
    double best = INFINITY;
    int l = -1;
    for (int a = 0; a < 4; a++) {
        const int w = A.group[4 * k + a];
        for (int q = A.gptr[w]; q < A.gptr[w + 1]; q++) {
            const int c = A.gpair[q];
            const double d = A.g[NG * c + G_D];
            if (c != k && A.g[NG * c + G_GEO] > 0 && (d < best || (d == best && c < l))) { best = d; l = c; }
        }
    }
    A.recv[k] = l;
}

FEX_HD inline void e_force(const Arrays& A, int k, double dt) {
    const int i = A.ci[k], j = A.cj[k];
    const int32_t *ea = A.edge + 2 * i, *eb = A.edge + 2 * j;
    const double* S = A.S + NS * k;
    const double* g = A.g + NG * k;
    double *w = A.Snew + NS * k, *o = A.o + NO * k;
    for (int q = 0; q < NS; q++) w[q] = 0.;
    for (int q = 0; q < NO; q++) o[q] = 0.;
    const bool on = S[0] == 1. || S[0] == 3., begins = S[0] >= 2., geo = g[G_GEO] > 0;      // begins: announced, a new pair with the stiffness S[2]
    if (g[G_END] == 2.) o[16] = 0.5 * S[2] * S[1] * S[1];
    else if (g[G_END] == 1. && A.recv[k] < 0) o[16] = dmax(own_energy(A, k, dt), 0.);
    if (!geo) return;
    double n[3] = {g[0], g[1], g[2]}, sig = g[G_SIG], F0[3] = {S[9], S[10], S[11]};
    // energy and friction force of the pairs that ended and chose this one
    double D = 0.;
    bool take = false;
    int first = -1;
    double sgn = 1.;
    for (int a = 0; a < 4; a++) {
        const int c = A.group[4 * k + a];
        for (int q = A.gptr[c]; q < A.gptr[c + 1]; q++) {
            const int d = A.gpair[q];
            if (d == k || A.recv[d] != k) continue;
            bool seen = false;
            for (int b = 0; b < a; b++)
                for (int e = 0; e < 4; e++) seen = seen || A.group[4 * k + b] == A.group[4 * d + e];
            if (seen) continue;
            const double z = A.flip[4 * k + a] == A.gflip[q] ? 1. : -1.;
            D += own_energy(A, d, dt);
            take = true;
            for (int e = 0; e < 3; e++) F0[e] += z * A.S[NS * d + 9 + e];
            if (first < 0 || d < first) { first = d; sgn = z; }
        }
    }
    take = take && D != 0;
    if (first >= 0 && !on && !(g[G_BALL] > 0) && dot3(A.S + NS * first + 4, n) * sgn < 0) {
        for (int q = 0; q < 3; q++) n[q] = -n[q];
        sig = -sig;
    }
    const double pen = extent(A, i, n) + extent(A, j, n) - sig;
    const bool old = on && S[1] > 0 && !begins;
    if (!(on || take || pen > -g[G_PASS])) return;
    const bool inc = A.mdt[0] <= 0.;          // ke follows the increment (increment_penalty.py): the smaller one
    double kk = A.stfac * (inc ? dmin(A.ke[i], A.ke[j]) : A.ke[i] * A.ke[j] / dmax(A.ke[i] + A.ke[j], TINY));
    const double s = g[G_S], t = g[G_T];
    const double w2 = (1. - s) * (1. - s) / dmax(A.mass[ea[0]], TINY) + s * s / dmax(A.mass[ea[1]], TINY) +
                      (1. - t) * (1. - t) / dmax(A.mass[eb[0]], TINY) + t * t / dmax(A.mass[eb[1]], TINY);
    // at a node all its edges touch, and the stiffnesses of their pairs add up
    const int32_t *oi = A.count + 2 * i, *oj = A.count + 2 * j;
    const int ni = s <= LATERAL ? oi[0] : s >= 1. - LATERAL ? oi[1] : 1, nj = t <= LATERAL ? oj[0] : t >= 1. - LATERAL ? oj[1] : 1;
    kk = old || begins ? S[2] : inc ? kk / (ni * nj) : dmin(kk, A.mdt[A.round[i] || A.round[j]] / (w2 * dt * dt * ni * nj));
    double dl[3];
    slip(A, ea, eb, s, t, dt, dl);
    const double c1 = -dot3(dl, n);
    double e;
    if (old || take) {
        const double rad = 0.25 * c1 * c1 + 2. * ((old ? own_energy(A, k, dt) : 0.) + D) / dmax(kk, TINY);
        e = rad > 0 ? 0.5 * c1 + sqrt(rad) : 0.;
    } else {
        e = dmin(pen - (on ? S[3] : 0.), dmax(c1, 0.));
    }
    const double cap = A.h[i] + A.h[j];
    if (pen - e < -cap) e = pen + cap;
    const bool f = e > 1e-10 * dmax(cap, 1e-3 * dmin(A.len[i], A.len[j]));
    if (!(f || pen > -g[G_PASS])) return;
    if (!on && g[G_PASS] > 0) o[17] = 1.;
    w[0] = 1.;
    w[3] = f ? pen - e : pen;
    for (int q = 0; q < 3; q++) w[4 + q] = n[q];
    w[7] = s; w[8] = t;
    if (!f) return;
    w[1] = e; w[2] = kk;
    const double ms = (1. - s) * A.mass[ea[0]] + s * A.mass[ea[1]], mm = (1. - t) * A.mass[eb[0]] + t * A.mass[eb[1]];
    const double c = A.vis * sqrt(2. * kk * (inc ? dmin(ms, mm) : ms * mm / dmax(ms + mm, TINY))), vn = dot3(dl, n) / dt, fn = kk * e - c * vn;
    double FT[3] = {0., 0., 0.}, cvt = 0.;
    if (A.fric > 0 && inc) {
        o[6] = fexc::stick_slip(F0, dl, n, kk, c, A.fric * kk * e, dt, FT, cvt);
        o[7] = dot3(FT, dl) / dt;
    } else if (A.fric > 0) {
        const double K = 2. * kk;
        double ft[3], dif[3];
        for (int q = 0; q < 3; q++) ft[q] = F0[q] - K * dl[q];
        const double a = dot3(ft, n);
        for (int q = 0; q < 3; q++) ft[q] -= a * n[q];
        const double l = sqrt(dot3(ft, ft)), lim = A.fric * fabs(fn), b = l > lim ? lim / dmax(l, TINY) : 1.;
        for (int q = 0; q < 3; q++) { FT[q] = ft[q] * b; dif[q] = ft[q] - FT[q]; }
        o[6] = dot3(dif, FT) / dmax(K, TINY);
        o[7] = dot3(FT, dl) / dt;
    }
    for (int q = 0; q < 3; q++) {
        w[9 + q] = inc && A.fric > 0 ? F0[q] : FT[q];
        o[q] = fn * n[q] + FT[q]; o[8 + q] = fn * n[q]; o[11 + q] = FT[q];
    }
    o[3] = kk + c / dt; o[4] = 0.5 * kk * e * e; o[5] = c * vn * vn + cvt; o[14] = kk; o[15] = 1.;
}

// S: the state A.S, to be written (EdgeContact._announce)
FEX_HD inline void e_announce(const Arrays& A, double* S, int k) {
    const double* w = A.Snew + NS * k;
    double* s = S + NS * k;
    if (!(w[1] > 0) || s[1] > 0) return;
    s[0] = 2. + s[0];
    s[1] = w[1]; s[2] = w[2];
    for (int q = 4; q < 9; q++) s[q] = w[q];
}

FEX_HD inline double weight(const Arrays& A, int k, int q) {
    const double s = A.Snew[NS * k + (q < 2 ? 7 : 8)];
    return (q & 1) ? s : 1. - s;
}

FEX_HD inline void e_gather(const Arrays& A, int nd) {
    double f[3] = {0., 0., 0.}, st = 0., sk = 0.;
    for (int e = A.nptr[nd]; e < A.nptr[nd + 1]; e++) {
        const int k = A.ent[e] / 4, q = A.ent[e] % 4;
        const double* o = A.o + NO * k;
        if (!(o[15] > 0)) continue;
        const double w = weight(A, k, q), z = q < 2 ? w : -w;
        for (int c = 0; c < 3; c++) f[c] += z * o[c];
        st += w * o[3]; sk += w * o[14];
    }
    for (int c = 0; c < 3; c++) A.f[3 * nd + c] = f[c];
    A.stifn[nd] = st; A.sk[nd] = sk;
}

FEX_HD inline void e_step(const Arrays& A, int k) {
    double* o = A.o + NO * k;
    if (!(o[15] > 0)) return;
    double w2 = 0.;
    for (int q = 0; q < 4; q++) {
        const int nd = q < 2 ? A.edge[2 * A.ci[k] + q] : A.edge[2 * A.cj[k] + q - 2];
        w2 += weight(A, k, q) * A.sk[nd] / dmax(A.mass[nd], TINY);
    }
    o[18] = w2;
}
}  // namespace fexe
