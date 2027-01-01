// =======================================================================================
// fex_contact.h: TYPE25 and TYPE24 penalty contact of the general explicit solver (node-to-segment and
// edge-to-edge passes), one secondary entity per thread, written once for the host (OpenMP)
// and the device (CUDA).
//
// Contents: the geometric kernels (closest point on a triangle and on a 4-node segment,
// segment normal, closest points of two edges), the broad phase of one pass (t25_broad: the
// candidate main entities of one secondary entity from a uniform grid of the main entities),
// the narrow phase and forces of one secondary node (t25_ns) or edge (t25_ee), and the
// deterministic node gather of the pair forces and stiffnesses (t25_gather).
//
// Each routine is a port of the vectorised torch reference crashproof/explicit/contact.py,
// which holds the theory and the references in its docstrings:
//   closest_point_triangle, closest_point_segment, segment_normal, closest_points_edges,
//   _Interface._narrow, _Interface._combine, _Interface._mu, _Interface._friction_incremental,
//   Type25._penetration, Type25._pass_forces, _Interface._pair_contribs, _add_stiffness,
//   _Interface._assemble (segmented_sum).
// The order of the floating-point operations follows the torch expressions, so that the CPU
// build equals the reference to round-off. Wrapped by crashproof/explicit/fused_contact.py;
// bindings fex_contact_cpu.cpp and fex_contact_cuda.cpp. All arithmetic in fp64. TYPE24 differs from
// TYPE25 in the remembered solid face only: template argument KEEP of t25_broad, ns_pair and
// t25_secondary. TYPE7 (fex_contact7.h) uses the geometry and the broad phase of this file.
//
// Thread layout and sums. The narrow phase runs one thread per secondary entity over its
// candidate list (CSR cptr/cj, increasing main index, the order of the torch candidates): the
// thread evaluates every candidate, keeps the valid pair of smallest distance (first on ties,
// as _scatter_first_min), updates the history of its secondary entity (friction force, side,
// segment, initial penetration, previous penetration and stiffness) and writes the pair force,
// weights and scalar terms into its own row of `out`. The gather runs one thread per model
// node over a CSR list of the (pass, secondary or candidate, slot) entries that can act on the
// node, built at each candidate rebuild in the order of the torch segmented sum (pass, secondary
// index, slot), and adds the entries of the selected pairs. No atomic operations: the result
// does not depend on the thread schedule.
//
// Flat array conventions (row-major, C-contiguous; nn model nodes):
//   X0, u, v (nn, 3), mass (nn,)        solver arrays; x = X0 + u (current configuration)
//   f (nn, 3), stifn (nn,)              gather outputs: contact forces of the increment and
//                                       interface nodal stiffness
// One pass (PassArrays; nsec secondary entities, nm main entities):
//   kind 0 node-to-segment ('ns'): sec (nsec,) nodes, main (nm, 4) segment nodes (a triangle
//        repeats its third node)
//   kind 1 edge-to-edge ('ee'): sec (nsec, 2), main (nm, 2) edge nodes
//   gs, ks, area (nsec,) gm, km (nm,)  gaps, stiffnesses, secondary area (ns only, may be null)
//   solid, depth, sef (nm,), (nm,), (nm, 4)   ns: solid face, one-sided depth, free borders (shell)
//        or borders of the surface, free or sharp convex (solid)
//   mfree (nm,), mseg (nm, 4)          ee: main edge on a free border, its first segment
//   off, dsec (nsec,), moff, dmain (nm,)       switched-off entities (bool)
//   excl (nsec,), piece (nn,)          self-contact exclusion radius and connected piece; has_excl 2: radius 2 (gs + gm) of the pair
//   skey, mkey (nsec,), (nm,), s_in_m, m_in_s  ee self-contact: each unordered pair once
//   p0, pold, kold, side, pshift, kimp (nsec,) ft (nsec, 3) hseg (nsec,) int64   history, in/out
//   cptr (nsec + 1,), cj, ci (ncand,)  candidates: main index and secondary index of each
//   sel (nsec,) int32                  selected candidate of each secondary (-1: none), out
//   out (nsec, NOUT)                   per-secondary results of the increment, out (layout
//                                      below)
// =======================================================================================
#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define FEX_HD __host__ __device__
#else
#define FEX_HD
#endif
#include "fex_design.h"   // DesignRows: a time increment per design of a batch

namespace fexc {

constexpr double TINY = 1e-30;
constexpr int MAXPASS = 4;
// columns of out
constexpr int O_F = 0;       // pair force F = Fn n + Ft on the secondary side (3)
constexpr int O_W = 3;       // weights: ws0, ws1, wm0, wm1, wm2, wm3 (6)
constexpr int O_KN = 9;      // nodal stiffness of the pair k + c / dt
constexpr int O_EEL = 10;    // elastic energy 0.5 k p^2
constexpr int O_CVV = 11;    // c vn vn (damping power)
constexpr int O_DISS = 12;   // friction dissipation of the increment
constexpr int O_FTV = 13;    // Ft . vrel
constexpr int O_FN = 14;     // Fn n (3)
constexpr int O_FT = 17;     // Ft (3)
constexpr int O_DTC = 20;    // contact time step 2 sqrt(mh / k) (+inf without contact)
constexpr int O_SEL = 21;    // 1 if the secondary entity is in contact
constexpr int NOUT = 22;

// Interface settings (constant over a run), Type25 attributes of the same names.
//   istf 0/1000 main stiffness, 1 Stfac, 2 mean, 3 max, 4 min, 5 series, 7 stability based,
//   8 min of km, ks that the caller keeps up to date with the increment (increment_penalty.py)
//   ifric 0 Coulomb, 1 generalised viscous, 4 exponential decay; has_fric: fric > 0 or ifric != 0
//   inacti 0 or 5; ishape 1 square, 2 round; pen_jump: penetration_jump (0 off, 1 the stiffness
//   law, 2 'shift': energy-conserving shift of the penetration reference, Type25._jump_shift)
struct T25Params {
    int istf;
    double stfac, stmin, stmax, stfac_mdt;
    int ifric, has_fric;
    double fric, C1, C2, C3, C4, C5;
    double vis_s;
    int inacti, ishape, pen_jump;
    int crossing;                      // rule for nodes behind a mid-surface: 0 'normal', 1 'passage'
};

struct PassArrays : fexb::DesignRows {
    int kind, nsec, nm, nss, nms;      // nss, nms: nodes per secondary / main entity
    int has_excl, has_piece, has_dedupe;
    const int32_t* sec;
    const int32_t* main;
    const double *gs, *ks, *area, *gm, *km;
    const bool* solid;
    const double* depth;
    const bool* sef;
    const bool* mfree;
    const int32_t* mseg;
    const bool *off, *dsec, *moff, *dmain;
    const double* excl;
    const int32_t* piece;
    const int32_t *skey, *mkey;
    const bool *s_in_m, *m_in_s;
    double *p0, *pold, *kold, *ft, *side, *pshift, *kimp;
    double* last;                      // pen_jump 2 or istf 8: n, ws (2), wm (4) of the previous pair (nsec, 9), or null
    double xcap;                       // largest gap extension of pen_jump 2
    const double* xcapd = nullptr;     // the same per design of a batch (row des), or null: xcap
    int64_t* hseg;
    const int32_t *cptr, *cj, *ci;
    int32_t* sel;
    double* out;
    // gap rule of TYPE7 (fex_contact7.h, gap7); igap < 0: TYPE25 and TYPE24, g = gs + gm
    int igap = -1;
    double grule[4] = {0., 1., INFINITY, 0.};      // smallest gap, scale, largest gap, mesh fraction
    const double* gruled = nullptr;   // (n, 4) the same per design of a batch (row des), or null: grule
    const double *lms = nullptr, *lmm = nullptr;   // smallest edges of the secondary and main entities (igap 3)
    // contact points of the nodes of a shell border (border_points.py), kind 0 only: nodes and weights (nsec, 4), or null: at the node
    const int32_t* host = nullptr;
    const double* hw = nullptr;
};

struct NodeArrays {
    const double *X0, *u, *v, *mass;
    double *f, *stifn;
};

// sec_point: contact point of the secondary node i of a node-to-segment pass, for a nodal vector a (nn, 3), plus the vector b if given.
// Notes: the node itself, or sum_q w_q a_q over the nodes of the facet that holds the point (weights >= 0, sum 1).
// References: contact.py, _Pass.points (torch reference).
FEX_HD inline void sec_point(const PassArrays& A, const double* a, const double* b, int i, double* p) {
    if (!A.host) {
        const int s = A.sec[i];
        for (int c = 0; c < 3; c++) p[c] = b ? a[3 * s + c] + b[3 * s + c] : a[3 * s + c];
        return;
    }
    const int32_t* h = A.host + 4 * i;
    const double* w = A.hw + 4 * i;
    for (int c = 0; c < 3; c++) {
        p[c] = 0.;
        for (int q = 0; q < 4; q++) p[c] += w[q] * (b ? a[3 * h[q] + c] + b[3 * h[q] + c] : a[3 * h[q] + c]);
    }
}

// xcap_of: largest gap extension of pen_jump 2 for the secondary entity i.
// Notes: one value per pass, in a batch the value of the design of the entity.
// References: none (indexing).
FEX_HD inline double xcap_of(const PassArrays& A, int i) { return A.xcapd ? A.xcapd[A.des[i]] : A.xcap; }

// ------------------------------------------------------------------------------------------
// small vector helpers (sums left to right, as torch's (a * b).sum(-1) over 3 entries)
// ------------------------------------------------------------------------------------------
// dot3: scalar product a . b of two 3-vectors.
// Notes:
//   a0 b0 + a1 b1 + a2 b2, summed left to right as torch does, so that the CPU build repeats
//   the reference to round-off.
// References: none (elementary algebra).
FEX_HD inline double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
// norm3: Euclidean length |a| of a 3-vector.
// Notes: sqrt(a . a), no scaling against overflow.
// References: none (elementary algebra).
FEX_HD inline double norm3(const double* a) { return sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }
// sub3: difference c = a - b of two 3-vectors (c out).
// Notes: c may alias a or b.
// References: none (elementary algebra).
FEX_HD inline void sub3(const double* a, const double* b, double* c) {
    c[0] = a[0] - b[0]; c[1] = a[1] - b[1]; c[2] = a[2] - b[2];
}
// cross3: vector product c = a x b of two 3-vectors (c out).
// Notes: c must not alias a or b.
// References: none (elementary algebra).
FEX_HD inline void cross3(const double* a, const double* b, double* c) {
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}
// dmin: smaller of two numbers.
// Notes: torch.minimum propagates NaN, this need not; the inputs here are finite.
// References: none.
FEX_HD inline double dmin(double a, double b) { return a < b ? a : b; }
// dmax: larger of two numbers.
// Notes: torch.maximum propagates NaN, this need not; the inputs here are finite.
// References: none.
FEX_HD inline double dmax(double a, double b) { return a > b ? a : b; }
// clampd: x limited to [lo, hi].
// Notes: torch.clamp propagates NaN, and so does this one (both comparisons are false).
// References: none.
FEX_HD inline double clampd(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }
// xnode: current position of node n.
// Parameters:
//   N  solver arrays; reads X0, u
//   n  node index
//   x  out, (3,) position [length]
// Notes: x = X0 + u.
// References: none.
FEX_HD inline void xnode(const NodeArrays& N, int n, double* x) {
    for (int c = 0; c < 3; c++) x[c] = N.X0[3 * n + c] + N.u[3 * n + c];
}

// closest_point_triangle: barycentric weights W of the closest point of triangle abc to p
// (Voronoi regions selected in the reverse priority order of the torch.where chain).
// Parameters:
//   p        (3,) point [length]
//   a, b, c  (3,) vertices [length]
//   W        out, (3,) weights of a, b, c, sum 1 [-]
// Notes:
//   The plane is divided into the regions closest to a vertex, to an edge and to the interior,
//   told apart by the signs of d1 = ab.ap, d2 = ac.ap, d3 = ab.bp, d4 = ac.bp, d5 = ab.cp,
//   d6 = ac.cp and of the unscaled weights va = d3 d6 - d5 d4, vb = d5 d2 - d1 d6,
//   vc = d1 d4 - d3 d2. In the interior W = (va, vb, vc) / (va + vb + vc); on an edge the weight
//   is the projection on the edge. A vanishing denominator is replaced by 1 (degenerate
//   triangle).
// References:
//   contact.py, closest_point_triangle (torch reference).
//   C. Ericson, Real-Time Collision Detection, Morgan Kaufmann, 2005, section 5.1.5.
FEX_HD inline void cp_triangle(const double* p, const double* a, const double* b, const double* c, double* W) {
    double ab[3], ac[3], ap[3], bp[3], cp[3];
    sub3(b, a, ab); sub3(c, a, ac); sub3(p, a, ap); sub3(p, b, bp); sub3(p, c, cp);
    double d1 = dot3(ab, ap), d2 = dot3(ac, ap), d3 = dot3(ab, bp), d4 = dot3(ac, bp);
    double d5 = dot3(ab, cp), d6 = dot3(ac, cp);
    double va = d3 * d6 - d5 * d4, vb = d5 * d2 - d1 * d6, vc = d1 * d4 - d3 * d2;
    auto sdiv = [](double x, double y) { return x / (fabs(y) > TINY ? y : 1.); };
    // vertex A, vertex B, edge AB, vertex C, edge AC, edge BC, interior (first match wins)
    if (d1 <= 0 && d2 <= 0) { W[0] = 1.; W[1] = 0.; W[2] = 0.; return; }
    if (d3 >= 0 && d4 <= d3) { W[0] = 0.; W[1] = 1.; W[2] = 0.; return; }
    if (vc <= 0 && d1 >= 0 && d3 <= 0) {
        double t = sdiv(d1, d1 - d3);
        W[0] = 1. - t; W[1] = t; W[2] = 0.; return;
    }
    if (d6 >= 0 && d5 <= d6) { W[0] = 0.; W[1] = 0.; W[2] = 1.; return; }
    if (vb <= 0 && d2 >= 0 && d6 <= 0) {
        double t = sdiv(d2, d2 - d6);
        W[0] = 1. - t; W[1] = 0.; W[2] = t; return;
    }
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
        double t = sdiv(d4 - d3, (d4 - d3) + (d5 - d6));
        W[0] = 0.; W[1] = 1. - t; W[2] = t; return;
    }
    double den = va + vb + vc;
    double v = sdiv(vb, den), w = sdiv(vc, den);
    W[0] = 1. - v - w; W[1] = v; W[2] = w;
}

// closest_point_segment (sub=True): weights h (4) of the closest point xc of the 4-node
// segment xs (4, 3) to p, sub-triangle k and its barycentric weights B.
// Quadrilateral: triangles (node k, node k+1, centre); triangle (x4 = x3): itself, 4 times.
// Parameters:
//   p    (3,) point [length]
//   xs   (4, 3) segment nodes [length]
//   tri  the segment is a triangle
//   h    out, (4,) weights of the nodes, sum 1 [-]
//   xc   out, (3,) closest point [length]
//   kk   out, sub-triangle of the closest point, 0..3
//   Bk   out, (3,) barycentric weights in the sub-triangle [-]
// Notes:
//   The centre is the mean of the four nodes, so its weight goes to them in equal parts:
//   h_n = B0 (n = kk) + B1 (n = kk + 1) + B2 / 4. Then sum h_n = 1 and sum h_n x_n = xc, and a
//   force distributed with h balances the force at xc in force and moment. The first
//   sub-triangle wins on ties.
// References:
//   contact.py, closest_point_segment (torch reference).
FEX_HD inline void cp_segment(const double* p, const double (*xs)[3], bool tri, double* h, double* xc, int& kk,
                              double* Bk) {
    double ctr[3];
    for (int c = 0; c < 3; c++)
        ctr[c] = 0.25 * xs[0][c] + 0.25 * xs[1][c] + 0.25 * xs[2][c] + 0.25 * xs[3][c];
    double best = 0.;
    kk = 0;
    for (int k = 0; k < (tri ? 1 : 4); k++) {
        const double* a = tri ? xs[0] : xs[k];
        const double* b = tri ? xs[1] : xs[(k + 1) % 4];
        const double* c = tri ? xs[2] : ctr;
        double W[3], x[3];
        cp_triangle(p, a, b, c, W);
        for (int d = 0; d < 3; d++) x[d] = W[0] * a[d] + W[1] * b[d] + W[2] * c[d];
        double r[3];
        sub3(p, x, r);
        double d2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
        if (k == 0 || d2 < best) {
            best = d2; kk = k;
            Bk[0] = W[0]; Bk[1] = W[1]; Bk[2] = W[2];
            xc[0] = x[0]; xc[1] = x[1]; xc[2] = x[2];
        }
    }
    if (tri) {
        h[0] = Bk[0]; h[1] = Bk[1]; h[2] = Bk[2]; h[3] = 0.;
    } else {
        // h_n = B0 W0n + B1 W1n + B2 W2n with W0 = e_k, W1 = e_{k+1}, W2 = 1/4
        for (int n = 0; n < 4; n++) {
            double w0 = (n == kk) ? 1. : 0., w1 = (n == (kk + 1) % 4) ? 1. : 0.;
            h[n] = Bk[0] * w0 + Bk[1] * w1 + Bk[2] * 0.25;
        }
    }
}

// segment_normal: unit (x3 - x1) x (x4 - x2)
// Parameters:
//   xs  (4, 3) segment nodes [length]
//   n   out, (3,) unit normal [-]
// Notes:
//   The product of the diagonals; for a triangle (x4 = x3) it is (x2 - x1) x (x3 - x1). The
//   length is bounded below by TINY, so a degenerate segment gives a normal near zero.
// References:
//   contact.py, segment_normal (torch reference).
FEX_HD inline void seg_normal(const double (*xs)[3], double* n) {
    double a[3], b[3];
    sub3(xs[2], xs[0], a); sub3(xs[3], xs[1], b);
    cross3(a, b, n);
    double l = dmax(norm3(n), TINY);
    n[0] /= l; n[1] /= l; n[2] /= l;
}

// closest_points_edges: parameters s, t of the closest points of edges ab and cd (Lumelsky)
// Parameters:
//   a, b  (3,) end points of the first edge [length]
//   c, d  (3,) end points of the second edge [length]
//   s, t  out, positions a + s (b - a) and c + t (d - c), in [0, 1] [-]
// Notes:
//   Minimum of |a + s d1 - c - t d2|^2 over the unit square, d1 = b - a, d2 = d - c, r = a - c:
//   s = ((d1.d2)(d2.r) - (d1.r)(d2.d2)) / ((d1.d1)(d2.d2) - (d1.d2)^2) clamped, then
//   t = ((d1.d2) s + d2.r) / (d2.d2); if t leaves [0, 1] it is clamped and s computed again.
//   Parallel edges (determinant below 1e-12 of its first term) take s = 0.
// References:
//   contact.py, closest_points_edges (torch reference).
//   V. J. Lumelsky, On fast computation of distance between line segments, Inf. Process. Lett.
//   21 (1985) 55-61, doi:10.1016/0020-0190(85)90032-8.
FEX_HD inline void cp_edges(const double* a, const double* b, const double* c, const double* d, double& s,
                            double& t) {
    double d1[3], d2[3], r[3];
    sub3(b, a, d1); sub3(d, c, d2); sub3(a, c, r);
    double A = dot3(d1, d1), E = dot3(d2, d2), f = dot3(d2, r), cc = dot3(d1, r), bb = dot3(d1, d2);
    double den = A * E - bb * bb;
    bool ok = den > 1e-12 * A * E;
    s = ok ? clampd((bb * f - cc * E) / den, 0., 1.) : 0.;
    t = (bb * s + f) / dmax(E, TINY);
    double s1 = s;
    if (t < 0) s1 = clampd(-cc / dmax(A, TINY), 0., 1.);
    if (t > 1) s1 = clampd((bb - cc) / dmax(A, TINY), 0., 1.);
    s = s1;
    t = clampd(t, 0., 1.);
}

// seg_coords: positions of the four nodes of a segment.
// Parameters:
//   N     solver arrays; reads X0, u
//   m     (4,) node indices of the segment
//   xs    out, (4, 3) positions [length]
//   init  true: initial positions X0; false: current positions
// Notes: x = X0 + u.
// References: none.
FEX_HD inline void seg_coords(const NodeArrays& N, const int32_t* m, double (*xs)[3], bool init) {
    for (int q = 0; q < 4; q++)
        for (int c = 0; c < 3; c++)
            xs[q][c] = init ? N.X0[3 * m[q] + c] : N.X0[3 * m[q] + c] + N.u[3 * m[q] + c];
}

// pair_dist: distance of secondary entity i to main entity j.
// Parameters:
//   A, N  pass and solver arrays
//   i, j  secondary and main entity
//   init  true: at X0; false: at X0 + u
// Returns:
//   distance [length], >= 0
// Notes:
//   Node-to-segment pass (kind 0): |x_s - xc| with xc of cp_segment. Edge-to-edge pass
//   (kind 1): distance of the two closest points of cp_edges.
// References:
//   contact.py, _Interface._narrow and _Interface._broad (torch reference).
FEX_HD inline double pair_dist(const PassArrays& A, const NodeArrays& N, int i, int j, bool init) {
    if (A.kind == 0) {
        double xs[4][3], p[3], h[4], xc[3], B[3];
        const int32_t* m = A.main + 4 * j;
        seg_coords(N, m, xs, init);
        if (init) {                    // the initial distance of an exclusion is that of the node
            for (int c = 0; c < 3; c++) p[c] = N.X0[3 * A.sec[i] + c];
        } else {
            sec_point(A, N.X0, N.u, i, p);
        }
        int kk;
        cp_segment(p, xs, m[2] == m[3], h, xc, kk, B);
        double r[3];
        sub3(p, xc, r);
        return norm3(r);
    }
    double e[4][3];
    int nd[4] = {A.sec[2 * i], A.sec[2 * i + 1], A.main[2 * j], A.main[2 * j + 1]};
    for (int q = 0; q < 4; q++)
        for (int c = 0; c < 3; c++) e[q][c] = init ? N.X0[3 * nd[q] + c] : N.X0[3 * nd[q] + c] + N.u[3 * nd[q] + c];
    double s, t;
    cp_edges(e[0], e[1], e[2], e[3], s, t);
    double r[3];
    for (int c = 0; c < 3; c++) r[c] = (e[0][c] + s * (e[1][c] - e[0][c])) - (e[2][c] + t * (e[3][c] - e[2][c]));
    return norm3(r);
}

// ------------------------------------------------------------------------------------------
// broad phase
// ------------------------------------------------------------------------------------------
// Uniform grid of the main entities (not the large ones): cell size h, lower corner lo, dims,
// keys (ix dims1 + iy) dims2 + iz of the cell of the centre of the main bounding box, sorted
// (skeys) with the main indices (sidx); large main entities (bounding box larger than the
// cell allows) are listed in large and tested by every secondary entity.
struct Grid {
    double lo[3], h, margin, slack;
    int64_t dims[3];
    int nsm, nlarge;
    const int64_t* skeys;
    const int32_t* sidx;
    const int32_t* large;
};

// entity_box: axis-aligned bounding box of the k nodes nd in the current configuration.
// Parameters:
//   N       solver arrays; reads X0, u
//   nd      (k,) node indices
//   k       number of nodes
//   lo, hi  out, (3,) lower and upper corner [length]
// Notes: componentwise minimum and maximum of X0 + u.
// References: none.
FEX_HD inline void entity_box(const NodeArrays& N, const int32_t* nd, int k, double* lo, double* hi) {
    for (int c = 0; c < 3; c++) {
        lo[c] = INFINITY; hi[c] = -INFINITY;
    }
    for (int q = 0; q < k; q++)
        for (int c = 0; c < 3; c++) {
            double x = N.X0[3 * nd[q] + c] + N.u[3 * nd[q] + c];
            lo[c] = dmin(lo[c], x); hi[c] = dmax(hi[c], x);
        }
}

// sec_box: bounding box of secondary entity i in the current configuration, (3,) corners [length].
// Notes: of the contact point for a node-to-segment pass (sec_point).
// References: none.
FEX_HD inline void sec_box(const PassArrays& A, const NodeArrays& N, int i, double* lo, double* hi) {
    if (!A.host) {
        entity_box(N, A.sec + A.nss * i, A.nss, lo, hi);
        return;
    }
    sec_point(A, N.X0, N.u, i, lo);
    for (int c = 0; c < 3; c++) hi[c] = lo[c];
}

// shift_ext: gap extension of secondary entity i with pen_jump 2 [length].
// Notes:
//   min(max(-s, 0), xcap), with s = pshift the shift of the penetration reference (see
//   pair_forces). It is positive only after a drop of the penetration (s < 0), and keeps the
//   pair in contact until the elastic penetration falls to zero by normal motion.
// References:
//   contact.py, Type25._shift_ext and Type25._jump_shift (torch reference).
FEX_HD inline double shift_ext(const PassArrays& A, int i) {
    return dmin(dmax(-A.pshift[i], 0.), xcap_of(A, i));
}

// pair_gap: contact gap of the pair (i, j) [length].
// Notes: g = gs + gm, plus shift_ext with pen_jump 2.
// References:
//   contact.py, Type25._pair_gap (torch reference).
FEX_HD inline double pair_gap(const T25Params& P, const PassArrays& A, int i, int j) {
    double g = A.gs[i] + A.gm[j];
    if (P.pen_jump == 2) g = g + shift_ext(A, i);
    return g;
}

// gap7: contact gap of a TYPE7 pair (i, j) [length].
// Notes:
//   With the rule (gmin, gscale, gcap, gmesh) of the contact, or of the design of node i in a batch:
//   igap 0, 1000 (0 here): gmin. 1: max(gs + gm, gmin). 2: gscale (gs + gm), at most gcap, at least
//   gmin. 3: as 2, also at most gmesh (lms + lmm).
// References:
//   contact.py, Type7._pair_gap (torch reference).
FEX_HD inline double gap7(const PassArrays& A, int i, int j) {
    const double* r = A.gruled ? A.gruled + 4 * A.des[i] : A.grule;
    const double gmin = r[0];
    if (A.igap == 0) return gmin;
    double g = A.gs[i] + A.gm[j];
    if (A.igap == 1) return dmax(g, gmin);
    g = dmin(r[1] * g, r[2]);
    if (A.igap == 3) g = dmin(g, r[3] * (A.lms[i] + A.lmm[j]));
    return dmax(g, gmin);
}

// pair_reach: largest distance at which the pair (i, j) can be valid [length].
// Notes:
//   TYPE7: the gap of gap7. Otherwise:
//   Shell segment or edge: the gap g = gs + gm. Solid face: max(g, depth), as its one-sided
//   contact range is -depth < s < g with s the signed distance along the outward normal. The
//   extension of pen_jump 2 is not included; the caller has it in the margin of the grid.
// References:
//   contact.py, _Interface._broad (torch reference).
FEX_HD inline double pair_reach(const PassArrays& A, int i, int j) {
    if (A.igap >= 0) return gap7(A, i, j);
    double g = A.gs[i] + A.gm[j];
    if (A.kind == 0 && A.solid[j]) g = dmax(g, A.depth[j]);
    return g;
}

// t25_test: is main entity j a candidate of secondary entity i (sbox: box of i)?
// The filters of Type25._broad (own segment / shared node, each unordered edge pair once,
// initial-distance exclusion within a connected piece) and the distance at the rebuild below
// the reach plus the margin (see fused_contact.FusedType25._rebuild for the safety argument).
// Parameters:
//   A, N, G   pass arrays, solver arrays, grid
//   i, j      secondary and main entity
//   slo, shi  (3,) bounding box of i [length]
// Returns:
//   whether j is a candidate of i
// Notes:
//   With R = reach + margin the boxes are compared first, then the filters, and last
//   dist < R (1 + slack), the small slack covering the round-off of the distance.
// References:
//   contact.py, _Interface._broad (torch reference).
FEX_HD inline bool t25_test(const PassArrays& A, const NodeArrays& N, const Grid& G, int i, int j, const double* slo,
                            const double* shi) {
    double R = pair_reach(A, i, j) + G.margin;
    double mlo[3], mhi[3];
    const int32_t* m = A.main + A.nms * j;
    entity_box(N, m, A.nms, mlo, mhi);
    for (int c = 0; c < 3; c++)
        if (slo[c] > mhi[c] + R || shi[c] < mlo[c] - R) return false;
    const int32_t* s = A.sec + A.nss * i;
    for (int a = 0; a < A.nss; a++)
        for (int q = 0; q < A.nms; q++)
            if (m[q] == s[a]) return false;
    if (A.has_dedupe && A.skey[i] > A.mkey[j] && A.s_in_m[i] && A.m_in_s[j]) return false;
    if (A.has_excl) {
        bool other = A.has_piece && (A.piece[s[0]] != A.piece[m[0]]);
        if (!other && !(pair_dist(A, N, i, j, true) >= (A.has_excl == 2 ? 2. * (A.gs[i] + A.gm[j]) : A.excl[i]))) return false;
    }
    return pair_dist(A, N, i, j, false) < R * (1. + G.slack);
}

// lower_key: first position k with keys[k] >= key in the sorted array keys[0, n).
// Notes: bisection; returns n when all keys are smaller.
// References: none (elementary algorithm).
FEX_HD inline int lower_key(const int64_t* keys, int n, int64_t key) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (keys[mid] < key) lo = mid + 1; else hi = mid;
    }
    return lo;
}

// t25_broad: candidates of secondary entity i. mode 0: count into cnt[i]; mode 1: write them
// into cj[cptr[i] ...] in increasing main index (insertion sort of the short list).
// Parameters:
//   A, N, G  pass arrays, solver arrays, grid
//   i        secondary entity
//   mode     0 count, 1 write
//   cnt      out of mode 0, (nsec,) number of candidates
//   cptr     mode 1: (nsec + 1,) CSR offsets, the running sum of cnt
//   cj       out of mode 1, (ncand,) main entities
// Notes:
//   The cell of the centre of i and its 26 neighbours are searched (binary search of the sorted
//   cell keys), then the list of large main entities. The cell size is chosen by the caller such
//   that no pair within the reach is missed. The two calls give the same number of candidates.
//   KEEP (TYPE24): the solid face that the node remembers (hseg) is a candidate at any distance.
// References:
//   contact.py, _Interface._broad (torch reference; same candidates, other search).
//   contact_extra.py, Type24._broad (KEEP).
template <bool KEEP = false>
FEX_HD inline void t25_broad(const PassArrays& A, const NodeArrays& N, const Grid& G, int i, int mode,
                             int32_t* cnt, const int32_t* cptr, int32_t* cj) {
    double slo[3], shi[3], ctr[3];
    sec_box(A, N, i, slo, shi);
    int64_t ic[3];
    for (int c = 0; c < 3; c++) {
        ctr[c] = 0.5 * (slo[c] + shi[c]);
        ic[c] = (int64_t)floor((ctr[c] - G.lo[c]) / G.h);
    }
    int n = 0;
    int base = mode ? cptr[i] : 0;
    // KEEP: main entity hold is added at the end, so the search skips it
    int64_t hold = -1;
    if (KEEP && A.kind == 0 && A.hseg[i] >= 0 && A.solid[A.hseg[i]]) hold = A.hseg[i];
    for (int64_t dx = -1; dx <= 1; dx++) {
        int64_t ix = ic[0] + dx;
        if (ix < 0 || ix >= G.dims[0]) continue;
        for (int64_t dy = -1; dy <= 1; dy++) {
            int64_t iy = ic[1] + dy;
            if (iy < 0 || iy >= G.dims[1]) continue;
            for (int64_t dz = -1; dz <= 1; dz++) {
                int64_t iz = ic[2] + dz;
                if (iz < 0 || iz >= G.dims[2]) continue;
                int64_t key = (ix * G.dims[1] + iy) * G.dims[2] + iz;
                for (int k = lower_key(G.skeys, G.nsm, key); k < G.nsm && G.skeys[k] == key; k++) {
                    int j = G.sidx[k];
                    if (!(KEEP && j == hold) && t25_test(A, N, G, i, j, slo, shi)) {
                        if (mode) cj[base + n] = j;
                        n++;
                    }
                }
            }
        }
    }
    for (int k = 0; k < G.nlarge; k++) {
        int j = G.large[k];
        if (!(KEEP && j == hold) && t25_test(A, N, G, i, j, slo, shi)) {
            if (mode) cj[base + n] = j;
            n++;
        }
    }
    if (KEEP && hold >= 0) {
        if (mode) cj[base + n] = (int32_t)hold;
        n++;
    }
    if (!mode) {
        cnt[i] = n;
        return;
    }
    for (int a = 1; a < n; a++) {
        int32_t v = cj[base + a];
        int b = a - 1;
        while (b >= 0 && cj[base + b] > v) {
            cj[base + b + 1] = cj[base + b];
            b--;
        }
        cj[base + b + 1] = v;
    }
}

// ------------------------------------------------------------------------------------------
// narrow phase and forces
// ------------------------------------------------------------------------------------------
// combine_K: full stiffness K from the scaled stiffnesses km, ks of a pair [force/length].
// Notes: the rules istf 0 to 5 and 1000 of pair_K.
// References:
//   contact.py, _Interface._combine (torch reference).
FEX_HD inline double combine_K(const T25Params& P, double km, double ks) {
    if (P.istf == 1) return P.stfac;
    if (P.istf == 0 || P.istf == 1000) return km;
    double k;
    if (P.istf == 2) k = 0.5 * (km + ks);
    else if (P.istf == 3) k = dmax(km, ks);
    else if (P.istf == 4 || P.istf == 8) k = dmin(km, ks);
    else k = km * ks / dmax(km + ks, TINY);
    return clampd(k, P.stmin, P.stmax);
}

// pair_K: full stiffness K of a pair [force/length].
// Parameters:
//   P       interface settings (istf, stfac, stmin, stmax, stfac_mdt)
//   km, ks  main and secondary stiffness [force/length]
//   ms, mm  masses of the secondary and main point of the pair [mass]
//   dtK     time step of the stability-based stiffness [time]
// Notes:
//   With km, ks times stfac: istf 0, 1000: K = km; 1: K = stfac; 2: (km + ks) / 2;
//   3: max(km, ks); 4: min(km, ks); 5: km ks / (km + ks); 2 to 5 limited to [stmin, stmax].
//   istf 7: K = stfac_mdt ms mm / (ms + mm) / dtK^2.
// References:
//   contact.py, _Interface._combine and Type25._pass_forces (torch reference).
FEX_HD inline double pair_K(const T25Params& P, double km, double ks, double ms, double mm, double dtK) {
    if (P.istf == 7) return P.stfac_mdt * ms * mm / dmax(ms + mm, TINY) / (dtK * dtK);
    return combine_K(P, P.stfac * km, P.stfac * ks);
}

// fric_mu: friction coefficient of a pair [-].
// Parameters:
//   P     interface settings (ifric, fric, C1..C5)
//   fn    size of the normal force [force]
//   vt    size of the tangential velocity [length/time]
//   area  secondary area, for the pressure p = fn / area [length^2]
// Notes:
//   ifric 0: fric. ifric 1: fric + C1 p + C2 v + C3 p v + C4 p^2 + C5 v^2.
//   ifric 4: C1 + (fric - C1) exp(-C2 v).
// References:
//   contact.py, _Interface._mu (torch reference).
FEX_HD inline double fric_mu(const T25Params& P, double fn, double vt, double area) {
    double mu = P.fric;
    if (P.ifric == 1) {
        double p = fn / dmax(area, TINY);
        mu = mu + P.C1 * p + P.C2 * vt + P.C3 * p * vt + P.C4 * p * p + P.C5 * vt * vt;
    } else if (P.ifric == 4) {
        mu = P.C1 + (P.fric - P.C1) * exp(-P.C2 * vt);
    }
    return mu;
}

// stick_slip: friction force of a pair of the general contact of Abaqus decks (increment_penalty.py).
// Parameters:
//   old     elastic friction force of the pair, 3 entries, replaced by the new one [force]
//   dl, n   relative displacement of the increment [length] and normal
//   k, c    normal stiffness [force/length] and damping coefficient [force time/length] of the pair
//   lim     friction coefficient times the elastic normal force k p [force]
//   dt      increment [time]
//   Ft      friction force with its damping (out) [force]
//   cvv     power of this damping (out) [power]
// Returns: dissipation of the slip [energy]
// Notes: old, in the tangent plane, minus k dl, returned to lim; on top, without limit, the damping c times the rate of the elastic slip, which counts
//   from old returned to lim.
// References: increment_penalty.py, stick_slip (torch reference; what is documented and what is observed).
FEX_HD inline double stick_slip(double* old, const double* dl, const double* n, double k, double c, double lim, double dt, double* Ft, double& cvv) {
    double a[3], tr[3];
    const double on = dot3(old, n), dn = dot3(dl, n);
    for (int q = 0; q < 3; q++) a[q] = old[q] - on * n[q];
    const double la = norm3(a), sa = la > lim ? lim / dmax(la, TINY) : 1.;
    for (int q = 0; q < 3; q++) tr[q] = a[q] - k * (dl[q] - dn * n[q]);
    const double lt = norm3(tr), st = lt > lim ? lim / dmax(lt, TINY) : 1.;
    const double kk = dmax(k, TINY);
    double work = 0., p = 0.;
    for (int q = 0; q < 3; q++) {
        const double e = tr[q] * st, d = c * (e - a[q] * sa) / (kk * dt);
        work += (tr[q] - e) * e;
        p -= d * (dl[q] - dn * n[q]);
        old[q] = e;
        Ft[q] = e + d;
    }
    cvv = p / dt;
    return work / kk;
}

// Geometry and penetration of one candidate pair (the selected one is recomputed by the
// caller from the stored values).
struct PairGeo {
    double d, pen, gap, p0n, n[3], w[6], side;
    bool valid;
};

constexpr double BEYOND = 1e-12;            // (distance beyond the border / half thickness)^2 above which a point has left the facet (border_points.py)

// pull_back: closest point of a shell facet that ends the half thickness gm inside its free borders (border_points.pull_back)
//   xs corners, nseg normal, sef (4,) free edges, xc closest point of the whole facet (in, out). Returns whether it moved.
FEX_HD inline bool pull_back(const double xs[4][3], const double* nseg, bool tri, const bool* sef, double gm, double* xc) {
    bool moved = false;
    if (!(gm > 0.)) return false;
    for (int a = 0; a < 8; a++) {               // twice: at a corner that is not square the second edge moves the point along the first one
        const int k = a & 3, l = (k + 1) & 3;
        if (!sef[k] || (tri && k == 2)) continue;
        double t[3], m[3], q[3];
        sub3(xs[l], xs[k], t);
        cross3(nseg, t, m);                     // towards the inside: the normal is that of the sense of the corners
        const double z = dmax(norm3(m), TINY);
        sub3(xc, xs[k], q);
        const double need = gm - dot3(q, m) / z;
        if (need > 0.) {
            for (int c = 0; c < 3; c++) xc[c] += need * m[c] / z;
            moved = true;
        }
    }
    return moved;
}

// square gap along a main free border (Type25._penetration, ishape 1)
// Parameters:
//   r    (3,) vector from the closest point to the secondary point [length]
//   nA   (3,) unit normal of the main segment
//   gap  gap gs + gm of the pair [length]
//   gmj  main gap gm [length]
//   g    in/out; writes n, pen and valid
// Notes:
//   The main gap is the thickness segment xc +- gm nA of the border, with the round secondary
//   gap gs = gap - gm around it: with r_t the part of r in the segment plane,
//   p = gs - sqrt(max(|r.nA| - gm, 0)^2 + |r_t|^2). The normal points from the closest point of
//   the thickness segment to the secondary point.
// References:
//   contact.py, Type25._penetration and the Notes of Type25 (torch reference).
FEX_HD inline void square_border(const double* r, const double* nA, double gap, double gmj, PairGeo& g) {
    double rn = dot3(r, nA);
    double rt[3] = {r[0] - rn * nA[0], r[1] - rn * nA[1], r[2] - rn * nA[2]};
    double rl = norm3(rt);
    double e = dmax(fabs(rn) - gmj, 0.);
    double dist = sqrt(e * e + rl * rl);
    double gsec = gap - gmj;
    double rc = clampd(rn, -gmj, gmj);
    double q[3] = {r[0] - rc * nA[0], r[1] - rc * nA[1], r[2] - rc * nA[2]};
    if (dist > 1e-12 * dmax(gap, TINY)) {
        double l = dmax(dist, TINY);
        g.n[0] = q[0] / l; g.n[1] = q[1] / l; g.n[2] = q[2] / l;
    }
    g.pen = gsec - dist;
    g.valid = g.valid && (dist < gsec);
}

// finish_pen: initial penetration and validity of a pair.
// Parameters:
//   P   interface settings (inacti)
//   p0  initial penetration kept by the secondary entity [length]
//   g   in/out; writes p0n, pen and valid
// Notes:
//   The force acts on p - p0. With inacti 5 a valid pair relaxes p0 towards the present
//   penetration when that is smaller: p0n = max(min(p0, 0.95 p0 + 0.05 p), 0). The pair stays
//   valid if p - p0n > 0.
// References:
//   contact.py, Type25._pass_forces (torch reference).
FEX_HD inline void finish_pen(const T25Params& P, double p0, PairGeo& g) {
    double p0n = p0;
    if (P.inacti == 5 && g.valid) p0n = dmax(dmin(p0, 0.95 * p0 + 0.05 * g.pen), 0.);
    g.p0n = p0n;
    g.pen = g.pen - p0n;
    g.valid = g.valid && (g.pen > 0);
}

// on_edges: is the closest point on a flagged edge of its segment?
// Parameters:
//   B     (3,) weights in the sub-triangle, from cp_segment
//   kk    sub-triangle
//   tri   the segment is a triangle
//   flag  (4,) flagged edges (edge k = nodes k, k + 1); null: any edge
// Notes:
//   Triangle: the weight opposite to the edge vanishes (edges 0, 1, 3; edge 2 has no length).
//   Quadrilateral: sub-triangle kk holds edge kk, met when the weight of the centre vanishes;
//   at an end node the neighbouring edge counts too. Tolerance 1e-12.
// References:
//   contact.py, _Interface._on_edges (torch reference).
FEX_HD inline bool on_edges(const double* B, int kk, bool tri, const bool* flag) {
    const double eps = 1e-12;
    if (tri)
        return (B[2] <= eps && (!flag || flag[0])) || (B[0] <= eps && (!flag || flag[1])) ||
               (B[1] <= eps && (!flag || flag[3]));
    return (B[2] <= eps && (!flag || flag[kk])) || (B[0] >= 1 - eps && (!flag || flag[(kk + 3) % 4])) ||
           (B[1] >= 1 - eps && (!flag || flag[(kk + 1) % 4]));
}

// in_front: a node below the plane of a solid face (sd < 0) has the face in front of it
constexpr double BESIDE_TOL = 0.02;
// in_front: does a node below the plane of a solid face have the face in front of it?
// Parameters:
//   sd       distance to the plane along the outward normal, < 0 [length]
//   d        distance to the closest point [length]
//   lateral  the closest point is on an edge of the segment
//   border   that edge is a border of the surface
//   depth    one-sided depth of the face [length]
// Notes:
//   With the lateral distance r_t = sqrt(d^2 - sd^2): true when the closest point is inside the
//   segment, when r_t <= BESIDE_TOL depth, or, away from a border, when r_t <= |sd|. A node
//   beside the border of the surface is therefore not in contact.
// References:
//   contact.py, in_front (torch reference).
FEX_HD inline bool in_front(double sd, double d, bool lateral, bool border, double depth) {
    if (!lateral) return true;
    double rt = sqrt(dmax(d * d - sd * sd, 0.));
    return rt <= BESIDE_TOL * depth || (!border && rt <= fabs(sd));
}

// ns_pair: geometry and penetration of a node-to-segment pair.
// Parameters:
//   P, A, N  interface settings, pass and solver arrays
//   i, j     secondary entity and main segment
//   xp       (3,) position of the secondary node [length]
//   has      the node remembers a side (side_i, nh)
//   side_i   remembered side, +-1
//   nh       (3,) unit normal of the remembered segment
//   dt       time increment [time], for P.crossing 1
//   g        out, distance, penetration, gap, normal, weights, side and validity
// Notes:
//   With d the distance to the closest point, s the signed distance and g the gap:
//   shell: p = g - d for d < g. A node on the other side than the remembered one (carried to
//   this segment by the sign of the product of the two normals) has crossed the mid-surface and
//   gets p = g + d and the normal of the remembered side, so it is pushed back. A segment without a
//   node of the last one (a sheet on the other side, the other wall of a fold) gets the side only from a
//   node that is behind the last one; any other node starts there with the side on which it is.
//   With P.crossing 1 a node counts as crossed only after it passed the segment: it changed the side in
//   the increment at a distance not above its relative displacement, or was behind before (side_i = +-2);
//   then p = g + |s|.
//   solid: one sided, p = g - s for -depth < s < g, if in_front holds. s is +-d, or the distance
//   to the plane for a node below it beside an edge. The normal is the one of the segment once
//   s <= 0.
//   ishape 1: square_border at the free borders of shells.
//   KEEP (TYPE24): the solid face that the node remembers (hseg) holds it at any depth d >= depth
//   below the plane while it is in front of the node, or while the node is deeper than depth and beyond an
//   edge shared with a neighbour. Then p = g - s, and the face wins the selection (d = -1).
// References:
//   contact.py, _Interface._narrow, Type25._penetration and the Notes of Type25 (torch
//   reference).
//   contact_extra.py, Type24._penetration (KEEP).
template <bool KEEP = false>
FEX_HD inline void ns_pair(const T25Params& P, const PassArrays& A, const NodeArrays& N, int i, int j,
                           const double* xp, bool has, double side_i, const double* nh, double dt, PairGeo& g) {
    const int32_t* m = A.main + 4 * j;
    bool tri = m[2] == m[3];
    double xs[4][3], h[4], xc[3], B[3];
    seg_coords(N, m, xs, false);
    int kk;
    cp_segment(xp, xs, tri, h, xc, kk, B);
    double r[3];
    sub3(xp, xc, r);
    double d = norm3(r);
    double nseg[3];
    seg_normal(xs, nseg);
    // closest point on a free border of the segment (solid: on a border of the surface)
    bool border = on_edges(B, kk, tri, A.sef + 4 * j);
    // Type25 border='inside': a point beyond a free border touches the bar inside it, as in EdgeContact
    if (A.host && border && !A.solid[j]) {
        double xi[3] = {xc[0], xc[1], xc[2]}, z = dot3(r, nseg);
        if (d * d - z * z > BEYOND * A.gm[j] * A.gm[j] && pull_back(xs, nseg, tri, A.sef + 4 * j, A.gm[j], xi)) {
            cp_segment(xi, xs, tri, h, xc, kk, B);
            sub3(xp, xc, r);
            d = norm3(r);
            border = false;
        }
    }
    double gap = pair_gap(P, A, i, j);
    g.gap = gap;
    g.d = d;
    double nrm[3];
    if (d > 1e-12 * dmax(gap, TINY)) {
        double l = dmax(d, TINY);
        nrm[0] = r[0] / l; nrm[1] = r[1] / l; nrm[2] = r[2] / l;
    } else {
        nrm[0] = nseg[0]; nrm[1] = nseg[1]; nrm[2] = nseg[2];
    }
    double sd = dot3(r, nseg);
    bool on = !A.off[i] && !A.dsec[i] && !A.dmain[j];
    bool valid = (d < gap) && on && !A.moff[j];
    // _penetration: one-sided solid faces
    bool solid = A.solid[j];
    double ssd = sd >= 0 ? d : -d;
    double pen;
    if (solid) {
        bool front = true;
        if (sd < 0) {
            bool lateral = on_edges(B, kk, tri, nullptr);
            front = in_front(sd, d, lateral, border, A.depth[j]);
            if (lateral) {
                ssd = sd;
                g.d = d + 1e-6 * (d + sd);      // selection: the face with the nearer normal
            }
        }
        pen = gap - ssd;
        valid = front && (ssd < gap) && (sd >= 0 || d < A.depth[j]) && on;   // d: within pair_reach
    } else {
        pen = gap - d;
    }
    double n[3] = {nrm[0], nrm[1], nrm[2]};
    if (solid && ssd <= 0) { n[0] = nseg[0]; n[1] = nseg[1]; n[2] = nseg[2]; }
    // shells: remembered side
    double side_now = sd >= 0 ? 1. : -1.;
    double side_ref = side_now;
    if (has) {
        double c = dot3(nh, nseg);
        double sg = c > 0 ? 1. : (c < 0 ? -1. : 0.);
        side_ref = side_i * sg;
        if (side_ref == 0) side_ref = side_now;
        if (side_ref != side_now && P.crossing == 0 && !solid) {
            // another sheet, or the other wall of a fold (no common node): the side goes there only
            // with a node that is behind its last segment
            const int32_t* m0 = A.main + 4 * A.hseg[i];
            bool apart = true;
            for (int a = 0; a < 4; a++)
                for (int b = 0; b < 4; b++) apart = apart && m0[a] != m[b];
            if (apart) {
                double x0[4][3], s0 = 0.;
                seg_coords(N, m0, x0, false);
                for (int c = 0; c < 3; c++) s0 += (xp[c] - 0.25 * (x0[0][c] + x0[1][c] + x0[2][c] + x0[3][c])) * nh[c];
                if (s0 * side_i >= 0) side_ref = side_now;
            }
        }
    }
    bool border2 = (P.ishape == 1) && border && !solid;
    if (P.crossing == 1 && has && !solid) {
        // Type25._passed: behind the mid-surface only after a passage; side +-2 marks these nodes
        bool behind;
        if (fabs(side_i) > 1.5) behind = (side_ref > 0 ? 1. : -1.) != side_now;
        else {
            double dl[3], vs[3];
            sec_point(A, N.v, nullptr, i, vs);
            for (int c = 0; c < 3; c++) {
                double vm = h[0] * N.v[3 * m[0] + c];
                for (int q = 1; q < 4; q++) vm = vm + h[q] * N.v[3 * m[q] + c];
                dl[c] = (vs[c] - vm) * dt;
            }
            behind = ((sd >= 0) != (sd - dot3(dl, nseg) >= 0)) && d <= norm3(dl);
        }
        side_ref = behind ? -side_now : side_now;
    }
    bool crossed = !solid && (side_ref != side_now) && !border2;
    if (crossed) {
        pen = gap + (P.crossing == 1 ? fabs(sd) : d);
        n[0] = side_ref * nseg[0]; n[1] = side_ref * nseg[1]; n[2] = side_ref * nseg[2];
    }
    g.side = solid ? 1. : (P.crossing == 1 ? (crossed ? 2. * side_ref : side_now) : side_ref);
    g.pen = pen;
    g.valid = valid;
    g.n[0] = n[0]; g.n[1] = n[1]; g.n[2] = n[2];
    if (border2) square_border(r, nseg, gap, A.gm[j], g);
    if (KEEP && solid && A.hseg[i] == j && sd < 0 && g.d >= A.depth[j] && on) {
        bool lateral = on_edges(B, kk, tri, nullptr);
        if (in_front(sd, g.d, lateral, border, A.depth[j]) || (!border && sd <= -A.depth[j])) {
            g.pen = gap - sd;
            g.n[0] = nseg[0]; g.n[1] = nseg[1]; g.n[2] = nseg[2];
            g.valid = true;
            g.d = -1.;
        }
    }
    g.w[0] = 1.; g.w[1] = 0.;
    for (int q = 0; q < 4; q++) g.w[2 + q] = h[q];
}

// ee_pair: geometry and penetration of an edge-to-edge pair.
// Parameters:
//   P, A, N  interface settings, pass and solver arrays
//   i, j     secondary and main edge
//   a, b     (3,) end points of the secondary edge [length]
//   g        out, distance, penetration, gap, normal, weights and validity
// Notes:
//   p = g - d for d < g, with d the distance of the closest points of cp_edges, both of which
//   must be inside their edges (0 < s, t < 1). The normal is r / d, or the product of the edge
//   directions when the edges meet. With ishape 1 a main edge on a free border uses
//   square_border with the normal of its first segment.
// References:
//   contact.py, _Interface._narrow and Type25._penetration (torch reference).
FEX_HD inline void ee_pair(const T25Params& P, const PassArrays& A, const NodeArrays& N, int i, int j,
                           const double* a, const double* b, PairGeo& g) {
    double c[3], dd[3];
    xnode(N, A.main[2 * j], c);
    xnode(N, A.main[2 * j + 1], dd);
    double s, t;
    cp_edges(a, b, c, dd, s, t);
    double xp[3], xc[3], r[3];
    for (int q = 0; q < 3; q++) {
        xp[q] = a[q] + s * (b[q] - a[q]);
        xc[q] = c[q] + t * (dd[q] - c[q]);
        r[q] = xp[q] - xc[q];
    }
    double d = norm3(r);
    double ba[3], dc[3], nseg[3];
    sub3(b, a, ba); sub3(dd, c, dc);
    cross3(ba, dc, nseg);
    double l = dmax(norm3(nseg), TINY);
    nseg[0] /= l; nseg[1] /= l; nseg[2] /= l;
    double gap = pair_gap(P, A, i, j);
    g.gap = gap;
    g.d = d;
    if (d > 1e-12 * dmax(gap, TINY)) {
        double ld = dmax(d, TINY);
        g.n[0] = r[0] / ld; g.n[1] = r[1] / ld; g.n[2] = r[2] / ld;
    } else {
        g.n[0] = nseg[0]; g.n[1] = nseg[1]; g.n[2] = nseg[2];
    }
    bool inner = (s > 0.) && (s < 1.) && (t > 0.) && (t < 1.);
    g.valid = (d < gap) && !A.off[i] && !A.moff[j] && !A.dsec[i] && !A.dmain[j] && inner;
    g.pen = gap - d;
    g.side = 0.;
    if (P.ishape == 1 && A.mfree[j]) {
        double xs[4][3], nA[3];
        seg_coords(N, A.mseg + 4 * j, xs, false);
        seg_normal(xs, nA);
        square_border(r, nA, gap, A.gm[j], g);
    }
    g.w[0] = 1. - s; g.w[1] = s; g.w[2] = 1. - t; g.w[3] = t; g.w[4] = 0.; g.w[5] = 0.;
}

// pair_forces: force of the selected pair of secondary entity i, and its history.
// Parameters:
//   P, A, N  interface settings, pass and solver arrays; writes the row i of out and the
//            history pold, kold, pshift, ft, side, hseg (and sel when the pair has no force)
//   i, j     secondary and main entity
//   g        geometry of the pair after finish_pen
//   dt       time increment [time]
//   alpha    factor of the tangential stiffness alpha K [-]
//   dtK      time step of the stability-based stiffness [time]
// Notes:
//   Normal force Fn = k p - c vn along n, with k = K / 2 (pair_K), vn = vrel . n,
//   c = vis_s sqrt(2 k mh) and mh = ms mm / (ms + mm); istf 8: min(ms, mm) in place of mh in c.
//   pen_jump 1: k is kept from the previous increment (a new pair takes K / 2, at most kimp);
//   if p grew by more than the closing motion dp = max(-vn dt, 0), k = (k_old p_old + k dp) / p,
//   so a jump of p adds no force.
//   pen_jump 2: a jump goes into the shift s of the penetration reference, and the force acts
//   on e = p - s; k is kept as well. e follows from the energy balance of the increment,
//   e = c1 / 2 + sqrt(c1^2 / 4 + e_old (e_old + c0)), with the closing displacements c0 along the
//   previous pair and c1 along this one. Without e > 0 the pair has no force.
//   Friction: ft = ft_old - alpha K vrel dt, projected on the tangent plane and reduced to
//   mu |Fn| when larger; the dissipation is (ft - Ft) . Ft / K. istf 8: stick_slip, and ft is
//   the elastic part of the friction force.
//   Contact time step 2 sqrt(mh / k); stiffness sent to the nodes k + c / dt.
// References:
//   contact.py, Type25._pass_forces, Type25._jump_shift and _Interface._friction_incremental
//   (torch reference).
//   D. J. Benson, J. O. Hallquist, A single surface contact algorithm for the post-buckling
//   analysis of shell structures, Comput. Methods Appl. Mech. Eng. 78 (1990) 141-163,
//   doi:10.1016/0045-7825(90)90098-7 (penalty contact).
//   begin    stiffness of an announced pair (t25_announce), negative: none
FEX_HD inline void pair_forces(const T25Params& P, const PassArrays& A, const NodeArrays& N, int i, int j,
                               const PairGeo& g, double dt, double alpha, double dtK, double begin = -1.) {
    const int32_t* sn = A.sec + A.nss * i;
    const int32_t* mn = A.main + A.nms * j;
    double* o = A.out + (int64_t)NOUT * i;
    const double* ws = g.w;
    const double* wm = g.w + 2;
    // masses and relative velocity
    double ms = 0., mm = 0., vs[3] = {0., 0., 0.}, vm[3] = {0., 0., 0.};
    for (int a = 0; a < A.nss; a++) {
        ms = (a == 0) ? ws[0] * N.mass[sn[0]] : ms + ws[a] * N.mass[sn[a]];
        for (int c = 0; c < 3; c++) vs[c] = (a == 0) ? ws[0] * N.v[3 * sn[0] + c] : vs[c] + ws[a] * N.v[3 * sn[a] + c];
    }
    if (A.host) sec_point(A, N.v, nullptr, i, vs);       // the mass stays that of the node
    for (int q = 0; q < A.nms; q++) {
        mm = (q == 0) ? wm[0] * N.mass[mn[0]] : mm + wm[q] * N.mass[mn[q]];
        for (int c = 0; c < 3; c++) vm[c] = (q == 0) ? wm[0] * N.v[3 * mn[0] + c] : vm[c] + wm[q] * N.v[3 * mn[q] + c];
    }
    double vrel[3] = {vs[0] - vm[0], vs[1] - vm[1], vs[2] - vm[2]};
    const double* n = g.n;
    double pen = g.pen;
    double K = pair_K(P, A.km[j], A.ks[i], ms, mm, dtK);
    double k = begin >= 0. ? begin : 0.5 * K;
    double vn = dot3(vrel, n);
    if (P.pen_jump == 2) {
        // Type25._jump_shift: the elastic penetration e = q - s changes by the work of the force
        double s = A.pshift[i];
        double qr = pen - shift_ext(A, i);
        double pold = A.pold[i], kold = A.kold[i];
        bool fresh = pold <= 0;
        double e = qr - s;
        double tol = 1e-10 * dmax(g.gap, TINY);
        double dk = -vn * dt;                   // a fresh pair has pold = 0: at most the closing motion
        double hi = pold + dmax(dk, 0.), lo = pold + dmin(dk, 0.);
        e = (e > hi + tol) ? hi : ((e < lo - tol) ? lo : e);
        if (!fresh) {
            const double* a = A.last + 9 * i;
            const int64_t j0 = A.hseg[i];
            double c0 = dk;                     // no record of the previous pair (older restart file, hand-over)
            if (j0 >= 0 && dot3(a, a) > 0.5) {
                const int32_t* m0 = A.main + A.nms * j0;
                double d0[3];
                for (int c = 0; c < 3; c++) {
                    double us = A.host ? vs[c] : a[3] * N.v[3 * sn[0] + c], um = a[5] * N.v[3 * m0[0] + c];
                    for (int q = 1; q < A.nss; q++) us = us + a[3 + q] * N.v[3 * sn[q] + c];
                    for (int q = 1; q < A.nms; q++) um = um + a[5 + q] * N.v[3 * m0[q] + c];
                    d0[c] = us - um;
                }
                c0 = -dot3(a, d0) * dt;
            }
            const double rad = 0.25 * dk * dk + pold * (pold + c0);
            e = rad > 0 ? 0.5 * dk + sqrt(rad) : 0.;
            k = kold;
        }
        double snew = qr - e;
        const double xcap = xcap_of(A, i);
        bool cap = snew < -xcap;
        if (cap) {
            e = qr + xcap;
            snew = -xcap;
        }
        if (!(e > tol)) {
            // selected pair without elastic penetration: no force, reference at q
            A.pshift[i] = dmax(qr, 0.);
            A.sel[i] = -1;
            A.side[i] = 0.;             // no side memory without force
            A.hseg[i] = -1;
            A.pold[i] = 0.;
            A.kold[i] = 0.;
            for (int q = 0; q < 3; q++) A.ft[3 * i + q] = 0.;
            for (int q = 0; q < NOUT; q++) o[q] = 0.;
            o[O_DTC] = INFINITY;
            return;
        }
        A.pshift[i] = snew;
        pen = e;
        A.hseg[i] = j;
    } else if (P.pen_jump) {
        double dpen = dmax(-vn * dt, 0.);
        double pold = A.pold[i], kold = A.kold[i];
        bool fresh = pold <= 0;
        bool jump = pen > pold + dpen + 1e-10 * dmax(g.gap, TINY);
        k = dmin(k, A.kimp[i]);        // hand-over with a reduced stiffness: kept until the pair opens
        double kj = (kold * pold + k * dpen) / dmax(pen, TINY);
        k = jump ? kj : (fresh ? k : kold);
    }
    A.pold[i] = pen;
    A.kold[i] = k;
    if (A.last) {
        double* a = A.last + 9 * i;
        for (int c = 0; c < 3; c++) a[c] = n[c];
        for (int q = 0; q < 6; q++) a[3 + q] = g.w[q];
    }
    if (A.kind == 0) {
        A.side[i] = g.side;
        A.hseg[i] = j;
    }
    double mh = ms * mm / dmax(ms + mm, TINY);
    double c = P.vis_s * sqrt(2. * k * (P.istf == 8 ? dmin(ms, mm) : mh));
    double Fn = k * pen - c * vn;
    double Ft[3] = {0., 0., 0.};
    double diss = 0., ftv = 0., cvt = 0.;
    if (P.has_fric && P.istf == 8) {
        double area = A.area ? A.area[i] : 0., dl[3], vt[3], fe = k * pen;
        for (int q = 0; q < 3; q++) { dl[q] = vrel[q] * dt; vt[q] = vrel[q] - vn * n[q]; }
        diss = stick_slip(A.ft + 3 * i, dl, n, k, c, fric_mu(P, fe, norm3(vt), area) * fe, dt, Ft, cvt);
        ftv = dot3(Ft, vrel);
    } else if (P.has_fric) {
        double vt[3] = {vrel[0] - vn * n[0], vrel[1] - vn * n[1], vrel[2] - vn * n[2]};
        double area = A.area ? A.area[i] : 0.;
        double mu = fric_mu(P, fabs(Fn), norm3(vt), area);
        double aK = alpha * K;
        double ft[3];
        for (int q = 0; q < 3; q++) ft[q] = A.ft[3 * i + q] - aK * vrel[q] * dt;
        double fn_ = dot3(ft, n);
        for (int q = 0; q < 3; q++) ft[q] = ft[q] - fn_ * n[q];
        double ftn = norm3(ft);
        double lim = mu * fabs(Fn);
        double beta = ftn > lim ? lim / dmax(ftn, TINY) : 1.;
        double dif[3];
        for (int q = 0; q < 3; q++) {
            Ft[q] = ft[q] * beta;
            dif[q] = ft[q] - Ft[q];
        }
        diss = dot3(dif, Ft) / dmax(K, TINY);
        ftv = dot3(Ft, vrel);
    }
    for (int q = 0; q < 3; q++) {
        if (P.istf != 8 || !P.has_fric) A.ft[3 * i + q] = Ft[q];
        o[O_FN + q] = Fn * n[q];
        o[O_FT + q] = Ft[q];
        o[O_F + q] = Fn * n[q] + Ft[q];
    }
    for (int q = 0; q < 6; q++) o[O_W + q] = g.w[q];
    o[O_KN] = k + c / dt;
    o[O_EEL] = 0.5 * k * (pen * pen);
    o[O_CVV] = c * vn * vn + cvt;
    o[O_DISS] = diss;
    o[O_FTV] = ftv;
    o[O_DTC] = 2. * sqrt(mh / dmax(k, TINY));
    o[O_SEL] = 1.;
}

// no_contact: results and history of secondary entity i without a valid pair.
// Notes:
//   The output row is zero with an infinite contact time step, and the whole history is
//   reset: p0, pold, kold, pshift, side and ft to 0, kimp to infinity, hseg and sel to -1.
// References:
//   contact.py, Type25._pass_forces (torch reference).
FEX_HD inline void no_contact(const PassArrays& A, int i) {
    double* o = A.out + (int64_t)NOUT * i;
    for (int q = 0; q < NOUT; q++) o[q] = 0.;
    o[O_DTC] = INFINITY;
    A.sel[i] = -1;
    A.p0[i] = 0.;
    A.pold[i] = 0.;
    A.kold[i] = 0.;
    A.pshift[i] = 0.;
    A.kimp[i] = INFINITY;
    A.side[i] = 0.;
    A.hseg[i] = -1;
    for (int q = 0; q < 3; q++) A.ft[3 * i + q] = 0.;
}

// AllPairs: the filter of t25_secondary that leaves out no candidate.
struct AllPairs {
    FEX_HD bool operator()(int) const { return true; }
};

// t25_secondary: narrow phase over the candidates of secondary entity i, selection of the
// closest valid pair, history update and pair force.
// Parameters:
//   P, A, N         interface settings, pass and solver arrays
//   i               secondary entity
//   dt, alpha, dtK  see pair_forces
//   near            near(k): false for a candidate k that is known to be too far away (fex_contact_near.h)
// Notes:
//   Every candidate goes through ns_pair or ee_pair and finish_pen; the valid pair of smallest
//   g.d is kept, the first one on ties. For shells the side and the segment of the previous
//   contact are read first. Without a valid pair no_contact resets the history.
// References:
//   contact.py, Type25._pass_forces (torch reference).
template <bool KEEP = false, class Near = AllPairs>
FEX_HD inline void t25_secondary(const T25Params& P, const PassArrays& A, const NodeArrays& N, int i, double dt,
                                 double alpha, double dtK, Near&& near = Near()) {
    int k0 = A.cptr[i], k1 = A.cptr[i + 1];
    double p0 = A.p0[i], begin = -1.;
    if (A.kimp[i] < 0.) {                   // announced: a new pair with the stiffness kold
        begin = A.kold[i];
        A.pold[i] = A.kold[i] = 0.;
        A.hseg[i] = -1;
        A.kimp[i] = INFINITY;
    }
    PairGeo best, g;
    int kbest = -1;
    best.d = INFINITY;
    if (A.kind == 0) {
        double xp[3], nh[3] = {0., 0., 0.};
        sec_point(A, N.X0, N.u, i, xp);
        double side_i = A.side[i];
        int64_t hs = A.hseg[i];
        bool has = (side_i != 0) && (hs >= 0);
        if (has) {
            double xs[4][3];
            seg_coords(N, A.main + 4 * hs, xs, false);
            seg_normal(xs, nh);
        }
        for (int k = k0; k < k1; k++) {
            if (!near(k)) continue;
            ns_pair<KEEP>(P, A, N, i, A.cj[k], xp, has, side_i, nh, dt, g);
            finish_pen(P, p0, g);
            if (g.valid && (kbest < 0 || g.d < best.d)) {
                best = g; kbest = k;
            }
        }
    } else {
        double a[3], b[3];
        xnode(N, A.sec[2 * i], a);
        xnode(N, A.sec[2 * i + 1], b);
        for (int k = k0; k < k1; k++) {
            if (!near(k)) continue;
            ee_pair(P, A, N, i, A.cj[k], a, b, g);
            finish_pen(P, p0, g);
            if (g.valid && (kbest < 0 || g.d < best.d)) {
                best = g; kbest = k;
            }
        }
    }
    if (kbest < 0) {
        no_contact(A, i);
        return;
    }
    A.sel[i] = kbest;
    A.p0[i] = best.p0n;
    pair_forces(P, A, N, i, A.cj[kbest], best, dt, alpha, dtK, begin);
}

// t25_announce: if secondary entity i gets a force in this increment and had none, its pair with the stiffness of a pair alone goes to the
//   history (pold, kold, hseg, last), and kimp = -1 marks it: the sharing of the stiffnesses counts it, and t25_secondary takes the
//   shared one for a new pair. Nothing else is written. Parameters as t25_secondary; needs A.last. Returns true if the entity has no
//   valid pair: t25_secondary would only reset it (no_contact).
// References:
//   contact.py, _Interface._announce (torch reference).
template <bool KEEP = false, class Near = AllPairs>
FEX_HD inline bool t25_announce(const T25Params& P, const PassArrays& A, const NodeArrays& N, int i, double dt, double alpha, double dtK,
                                Near&& near = Near()) {
    if (A.pold[i] > 0.) return false;
    double p0 = A.p0[i], pold = A.pold[i], kold = A.kold[i], side = A.side[i], pshift = A.pshift[i], kimp = A.kimp[i], ft[3], last[9], out[NOUT];
    int64_t hseg = A.hseg[i];
    decltype(+A.sel[0]) sel = -1;
    for (int q = 0; q < 3; q++) ft[q] = A.ft[3 * i + q];
    for (int q = 0; q < 9; q++) last[q] = A.last[9 * i + q];
    PassArrays B = A;                       // the row i of the history is this copy
    const int64_t r = i;
    B.p0 = &p0 - r; B.pold = &pold - r; B.kold = &kold - r; B.side = &side - r; B.pshift = &pshift - r; B.kimp = &kimp - r;
    B.hseg = &hseg - r; B.sel = &sel - r; B.ft = ft - 3 * r; B.last = last - 9 * r; B.out = out - NOUT * r;
    t25_secondary<KEEP>(P, B, N, i, dt, alpha, dtK, near);
    if (!(pold > 0.)) return sel < 0;
    A.pold[i] = pold;
    A.kold[i] = kold;
    A.hseg[i] = hseg;
    A.kimp[i] = -1.;
    for (int q = 0; q < 9; q++) A.last[9 * i + q] = last[q];
    return false;
}

// ------------------------------------------------------------------------------------------
// gather
// ------------------------------------------------------------------------------------------
// Entries acting on node n: ent[nptr[n] .. nptr[n + 1]), ent_a the secondary index (slot <
// nss) or the candidate index (slot >= nss), ent_b = 8 pass + slot, in the order (pass,
// secondary, slot) of the torch segmented sum; only the selected pairs contribute. The nodes 1 to 3 of a
// contact point inside a border (host) have the slots 5 to 7 and the secondary index.
struct GatherArrays {
    int nn, npass;
    const int32_t *nptr, *ent_a, *ent_b;
};

// t25_gather: contact force and interface stiffness of model node nd.
// Parameters:
//   G       CSR list of the entries of each node
//   passes  (npass,) pass arrays; reads sel, out, ci
//   N       solver arrays; writes f and stifn of the node
//   nd      model node
// Notes:
//   f = sum of w F, stifn = sum of |w| (k + c / dt) over the selected pairs, with the weight
//   w = ws on the secondary side and w = -wm on the main side. The sum has a fixed order, so
//   it does not depend on the thread schedule.
// References:
//   contact.py, _Interface._pair_contribs, _add_stiffness and _assemble (torch reference).
FEX_HD inline void t25_gather(const GatherArrays& G, const PassArrays* passes, const NodeArrays& N, int nd) {
    double f[3] = {0., 0., 0.}, st = 0.;
    for (int e = G.nptr[nd]; e < G.nptr[nd + 1]; e++) {
        int a = G.ent_a[e], b = G.ent_b[e];
        const PassArrays& A = passes[b >> 3];
        int slot = b & 7;
        int i;
        double w;
        if (A.host && (slot == 0 || slot > 4)) {
            i = a;
            if (A.sel[i] < 0) continue;
            w = A.hw[4 * i + (slot ? slot - 4 : 0)];
        } else if (slot < A.nss) {
            i = a;
            if (A.sel[i] < 0) continue;
            w = A.out[(int64_t)NOUT * i + O_W + slot];
        } else {
            i = A.ci[a];
            if (A.sel[i] != a) continue;
            w = -A.out[(int64_t)NOUT * i + O_W + 2 + slot - A.nss];
        }
        const double* o = A.out + (int64_t)NOUT * i;
        for (int c = 0; c < 3; c++) f[c] = f[c] + w * o[O_F + c];
        st = st + fabs(w) * o[O_KN];
    }
    for (int c = 0; c < 3; c++) N.f[3 * nd + c] = f[c];
    N.stifn[nd] = st;
}

// the passes of one interface, by value in the parameter block of the CUDA gather kernel
struct PassSet {
    PassArrays p[MAXPASS];
};

}  // namespace fexc
