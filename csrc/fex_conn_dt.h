// =======================================================================================
// fex_conn_dt.h: time step of the connectors (fex_connector.h) with the masses that carry their ends, written once for the host
// (OpenMP) and the device (CUDA).
//
// Port of the vectorised torch reference, which holds the theory and the references:
//   crashproof/explicit/connector.py   Connectors._compliance, _parts, joint_part, stable_dt_current
// Part of the line extension (fex_joint_bind.h, crashproof/explicit/fused_joint.py); the couplings use the sums of fex_rbe3.h.
//
// Passes: 1. per coupling   compliance A^-1 T A^-1 of its reference node, T = sum G^T W M^-1 W G
//         2. per connector  bounds lam (largest value so far) and mu of the connector alone
//         3. per node       sums of lam and mu over the connectors that it carries
//         4. per connector  time step from the largest nodal bounds (after the time steps of the elements)
// Every sum has a fixed order; no atomic operations. All arithmetic in fp64.
// =======================================================================================
#pragma once
#include "fex_connector.h"
#include "fex_rbe3.h"

namespace fexl {

// sums of a coupling: moments of Wt (15), arms, Wt M^-1 Wt (6: xx yy zz xy yz xz), its moments (15), Wr I^-1 Wr (6)
constexpr int NCOMP = 43;

// ConnDt: tables and results of the time step. Ends in the order (connector, side); kind 0: node, 1: rigid body, 2: coupling idx.
struct ConnDt {
    int nc, ne, nq;                               // couplings, their entries, nodes that carry connectors
    const int32_t *kind, *idx;                    // (ne, 2)
    const double* body;                           // (ne, 2, 5): 1/M, 1/J, offset of the centre; idx is the node of the centre
    const int32_t *cptr, *cnodes, *cref;          // entries and reference nodes of the couplings
    const double* wi;                             // (entries, 2) weights if all are multiples of the unit matrix, else null
    const double *Wt, *Wr, *St, *Sr;              // weights (entries, 3, 3) and their sums (couplings, 3, 3)
    const int32_t *rptr, *rnodes;                 // nodes that carry each connector
    const int32_t *nlist, *nptr, *nadj;           // connectors of each of these nodes, increasing
    double *C;                                    // (nc, 6, 6) compliance of the reference nodes
    double *lam, *mu, *lamn, *mun, *dte;          // (connectors), (nn), (connectors)
    const double *mass, *Ir;
    const bool* presc;
};

// inverse mass (c < 3) or inertia of component c of node n: zero if prescribed or without mass
FEX_HD inline double inverse_mass(const ConnDt& D, int64_t n, int c) {
    const double m = c < 3 ? D.mass[n] : D.Ir[n];
    return D.presc[6 * n + c] || !(m > 0.) ? 0. : 1. / m;
}

// weighted: s (6: xx yy zz xy yz xz) of the symmetric W diag(d) W^T, and the full matrix in S
FEX_HD inline void weighted(const double* W, const double* d, double* S) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) S[3 * i + j] = W[3 * i] * d[0] * W[3 * j] + W[3 * i + 1] * d[1] * W[3 * j + 1] + W[3 * i + 2] * d[2] * W[3 * j + 2];
}
FEX_HD inline void add_sym(const double* S, double* s) {
    s[0] += S[0]; s[1] += S[4]; s[2] += S[8]; s[3] += S[1]; s[4] += S[5]; s[5] += S[2];
}
FEX_HD inline void full_sym(const double* s, double* S) {
    S[0] = s[0]; S[4] = s[1]; S[8] = s[2]; S[1] = S[3] = s[3]; S[5] = S[7] = s[4]; S[2] = S[6] = s[5];
}

// comp_terms: s (NCOMP) += terms of entry e of coupling c.
// Notes: the weights are symmetric, W^T M^-1 W = W M^-1 W^T.
// References:
//   connector.py, Connectors._compliance (torch reference).
FEX_HD inline void comp_terms(const ConnDt& D, const ConnArrays& A, int c, int e, double* s) {
    const int n = D.cnodes[e];
    double r[3], dt[3], dr[3], S[9];
    fexk::arm(A.X0, A.u, n, D.cref[c], r);
    for (int i = 0; i < 3; i++) { dt[i] = inverse_mass(D, n, i); dr[i] = inverse_mass(D, n, 3 + i); }
    s[15] += sqrt(dot3(r, r));
    if (D.wi) {                                                // the same sums without their zeros
        const double w = D.wi[2 * (int64_t)e], v = D.wi[2 * (int64_t)e + 1], x = r[0] * r[0], y = r[1] * r[1], z = r[2] * r[2];
        const double q[2][3] = {{w, w, w}, {w * dt[0] * w, w * dt[1] * w, w * dt[2] * w}};
        for (int k = 0; k < 2; k++) {
            const double* p = q[k];
            double* t = s + 22 * k;
            t[1] += r[2] * p[0]; t[2] -= r[1] * p[0]; t[3] -= r[2] * p[1]; t[5] += r[0] * p[1]; t[6] += r[1] * p[2]; t[7] -= r[0] * p[2];
            t[9] += y * p[2] + z * p[1]; t[10] += z * p[0] + x * p[2]; t[11] += x * p[1] + y * p[0];
            t[12] -= r[0] * r[1] * p[2]; t[13] -= r[1] * r[2] * p[0]; t[14] -= r[0] * r[2] * p[1];
        }
        for (int i = 0; i < 3; i++) { s[16 + i] += q[1][i]; s[37 + i] += v * dr[i] * v; }
        return;
    }
    fexk::moments(D.Wt + 9 * (int64_t)e, r, s);
    weighted(D.Wt + 9 * (int64_t)e, dt, S);
    add_sym(S, s + 16);
    fexk::moments(S, r, s + 22);
    weighted(D.Wr + 9 * (int64_t)e, dr, S);
    add_sym(S, s + 37);
}

// comp_close: compliance of the reference node of coupling c from its sums.
FEX_HD inline void comp_close(const ConnDt& D, int c, const double* s) {
    const double L = s[15] / (D.cptr[c + 1] - D.cptr[c]), L2 = L * L;
    double A[36], M[36], T[36], S[9], R[9];
    fexk::assemble(D.St + 9 * (int64_t)c, D.Sr + 9 * (int64_t)c, L2, s, A);
    full_sym(s + 16, S);
    full_sym(s + 37, R);
    fexk::assemble(S, R, L2 * L2, s + 22, T);
    for (int k = 0; k < 2; k++) {                              // T symmetric: X = A^-1 T, then A^-1 X^T
        for (int i = 0; i < 36; i++) M[i] = A[i];
        fexk::solve6(M, T, 6);
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < i; j++) { const double t = T[6 * i + j]; T[6 * i + j] = T[6 * j + i]; T[6 * j + i] = t; }
    }
    for (int i = 0; i < 36; i++) D.C[36 * (int64_t)c + i] = T[i];
}

FEX_HD inline void hat3(const double* v, double* H) {
    H[0] = 0.; H[1] = -v[2]; H[2] = v[1]; H[3] = v[2]; H[4] = 0.; H[5] = -v[0]; H[6] = -v[1]; H[7] = v[0]; H[8] = 0.;
}

// end_compliance: accelerations C (6, 6) of end k (0, 1) of connector e for unit forces and moments.
FEX_HD inline void end_compliance(const ConnDt& D, const ConnArrays& A, int e, int k, double* C) {
    const int i = 2 * e + k, n = A.conn[i];
    if (D.kind[i] == 2) {
        for (int j = 0; j < 36; j++) C[j] = D.C[36 * (int64_t)D.idx[i] + j];
        return;
    }
    for (int j = 0; j < 36; j++) C[j] = 0.;
    if (D.kind[i] == 0) {
        for (int c = 0; c < 6; c++) C[7 * c] = inverse_mass(D, n, c);
        return;
    }
    const double *b = D.body + 5 * (int64_t)i, im = b[0], j = b[1];
    double r[3], H[9], HH[9];
    fexk::arm(A.X0, A.u, n, D.idx[i], r);
    for (int c = 0; c < 3; c++) r[c] -= b[2 + c];
    hat3(r, H);
    mat3(H, H, false, HH);
    for (int p = 0; p < 3; p++)
        for (int q = 0; q < 3; q++) {
            C[6 * p + q] = (p == q ? im : 0.) - j * HH[3 * p + q];
            C[6 * p + 3 + q] = -j * H[3 * p + q];
            C[6 * (3 + p) + q] = j * H[3 * p + q];
            C[6 * (3 + p) + 3 + q] = p == q ? j : 0.;
        }
}

// relative: |T (Cb + G^T Ca G) T^T| (6, 6), the compliance of the relative motion in the axes E, G = [I, 0; hat(d), I].
FEX_HD inline void relative(const double* Ca, const double* Cb, const double* E, const double* d, double* R) {
    double H[9], X[36], Y[36];
    hat3(d, H);
    for (int i = 0; i < 6; i++)                                // X = Ca G
        for (int j = 0; j < 3; j++) {
            X[6 * i + j] = Ca[6 * i + j] + Ca[6 * i + 3] * H[j] + Ca[6 * i + 4] * H[3 + j] + Ca[6 * i + 5] * H[6 + j];
            X[6 * i + 3 + j] = Ca[6 * i + 3 + j];
        }
    for (int j = 0; j < 6; j++)                                // Y = Cb + G^T X
        for (int i = 0; i < 3; i++) {
            Y[6 * i + j] = Cb[6 * i + j] + X[6 * i + j] + H[i] * X[18 + j] + H[3 + i] * X[24 + j] + H[6 + i] * X[30 + j];
            Y[6 * (3 + i) + j] = Cb[6 * (3 + i) + j] + X[6 * (3 + i) + j];
        }
    for (int a = 0; a < 6; a += 3)
        for (int b = 0; b < 6; b += 3)
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    double x = 0.;
                    for (int p = 0; p < 3; p++)
                        for (int q = 0; q < 3; q++) x += E[3 * i + p] * Y[6 * (a + p) + b + q] * E[3 * j + q];
                    R[6 * (a + i) + b + j] = fabs(x);
                }
}

// row_bound: largest row sum of y_i R_ij y_j with y = sqrt(k), the rotational constants the largest one times grow.
FEX_HD inline double row_bound(const double* k, double grow, const double* R) {
    double y[6], best = 0.;
    const double kr = sqrt(fmax(k[3], fmax(k[4], k[5])) * grow);
    for (int i = 0; i < 3; i++) { y[i] = sqrt(k[i]); y[3 + i] = kr; }
    for (int i = 0; i < 6; i++) {
        double s = 0.;
        for (int j = 0; j < 6; j++) s += y[i] * R[6 * i + j] * y[j];
        best = fmax(best, s);
    }
    return best;
}

// connector_part: bounds lam (not below the last one) and mu of connector e alone.
// References:
//   connector.py, Connectors._parts (torch reference).
FEX_HD inline void connector_part(const ConnParams& P, const ConnArrays& A, const ConnDt& D, int e) {
    const double *E = A.E + 9 * (int64_t)e, *p = A.phi + 3 * (int64_t)e, *s0 = A.s0 + 3 * (int64_t)e;
    double Ca[36], Cb[36], R[36], d[3], a[3];
    end_compliance(D, A, e, 0, Ca);
    end_compliance(D, A, e, 1, Cb);
    fexk::arm(A.X0, A.u, A.conn[2 * e + 1], A.conn[2 * e], d);
    const bool equal = P.k[0] == P.k[1] && P.k[0] == P.k[2];
    for (int i = 0; i < 3; i++) a[i] = equal ? E[i] * s0[0] + E[3 + i] * s0[1] + E[6 + i] * s0[2] : d[i];
    double grow = 1.;
    if (P.kind == 1) grow = 1. / fmax(1. - fabs(sin(p[1])), 1e-12);
    if (P.kind == 2) {
        const double h = 0.5 * sqrt(dot3(p, p));
        if (h > 1e-6) grow = h / fmax(fabs(sin(h)), 1e-6);
        grow *= grow;
    }
    relative(Ca, Cb, E, a, R);
    double lam = row_bound(P.k, grow, R);
    const double qu = (Ca[0] + Ca[7] + Ca[14]) + (Cb[0] + Cb[7] + Cb[14]), qa = Ca[21] + Ca[28] + Ca[35], qb = Cb[21] + Cb[28] + Cb[35];
    const double *f = A.f + 3 * (int64_t)e, *m = A.mv + 3 * (int64_t)e, F = sqrt(dot3(f, f));
    lam += (equal ? F * sqrt(dot3(a, a)) * qa : F * (2. * sqrt(qu * qa) + sqrt(dot3(d, d)) * qa)) + sqrt(dot3(m, m)) * (qa + qb);
    D.lam[e] = !(lam <= D.lam[e]) ? lam : D.lam[e];            // a NaN stays visible
    double mu = 0.;
    for (int i = 0; i < 6; i++) mu = fmax(mu, P.c[i]);
    if (mu > 0.) {
        relative(Ca, Cb, E, d, R);
        mu = row_bound(P.c, grow, R);
    }
    D.mu[e] = mu;
}

// connector_node: sums of lam and mu at node j of nlist.
FEX_HD inline void connector_node(const ConnDt& D, int j) {
    double l = 0., m = 0.;
    for (int k = D.nptr[j]; k < D.nptr[j + 1]; k++) { l += D.lam[D.nadj[k]]; m += D.mu[D.nadj[k]]; }
    D.lamn[D.nlist[j]] = l;
    D.mun[D.nlist[j]] = m;
}

// connector_step: time step for the largest nodal bounds lam of the stiffness and mu of the damping.
FEX_HD inline double connector_step(double lam, double mu) {
    const double b = 0.5 * mu, den = sqrt(lam + b * b) + b;
    return den > 0. ? 2. / den : INFINITY;
}

// node_bound: largest (2 / dt)^2 of the elements of one block at node j, into lam; first: nothing was written there before.
// References:
//   fused_joint.py, NodeBounds (torch reference).
FEX_HD inline void node_bound(const double* dt, const int32_t* nodes, const int32_t* ptr, const int32_t* rows, double* lam, bool first, int j) {
    double best = first ? 0. : lam[nodes[j]];
    for (int k = ptr[j]; k < ptr[j + 1]; k++) {
        const double x = dt[rows[k]];
        if (!(x > 0.) || x - x != 0.) continue;                // infinite, zero or NaN
        const double q = 2. / fmax(x, 1e-300);
        best = fmax(best, q * q);
    }
    lam[nodes[j]] = best;
}

}  // namespace fexl
