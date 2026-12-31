// =======================================================================================
// fex_rbe3.h: interpolation elements (distributing couplings) of the general explicit solver as device code shared by the CPU and
// CUDA builds of the rigid extension (fex_rigid_cpu.cpp, fex_rigid_cuda.cpp) and, for the time step of connectors that stand on a
// coupling, of the line extension (fex_connector.h). All couplings of a group run in one call.
//
// Port of the vectorised torch reference, which holds the theory and the references:
//   crashproof/explicit/rbe.py   RBE3._matrices, _fit, update_velocity, update_acceleration, reactions
//
// With r = x_i - x_r, B = -hat(r), the 3x3 weights Wt, Wr of an entry (coupling, independent node) and the mean distance L, the
// blocks of the 6x6 matrices are written out:
//   A = [sum Wt, sum Wt B; (sum Wt B)^T, sum B^T Wt B + L^2 sum Wr],   b = [sum Wt d_t; sum r x (Wt d_t) + L^2 sum Wr d_r]
//   p_i = [Wt (c_t + c_r x r); L^2 Wr c_r],   A c = P
// sum Wt and sum Wr do not change. The sums run over the entries of a coupling in their order (CPU) or as a block reduction in a
// fixed order (CUDA), so they do not depend on the number of threads. No atomic operations.
//
// Order of an acceleration update, the same result as one coupling after the other:
//   1. per coupling   A, the force of the reference node, c = A^-1 P and the rows p
//   2. per node       a += (sum of its rows of one coupling) / m, one coupling after the other; acc of a row is the acceleration
//                     after its coupling
//   3. per coupling   fit of the rows acc at the reference node
// =======================================================================================
#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define FEX_HD __host__ __device__
#else
#define FEX_HD
#endif

namespace fexk {

constexpr int NGEO = 16;      // sums of the geometry: Wt B (9), B^T Wt B (6: xx yy zz xy yz xz), |r|
constexpr int NFIT = 9;       // sums of the right-hand side of a fit: Wt d_t, r x (Wt d_t), Wr d_r

// Rbe3Arrays: tables, weights and state of a group of couplings.
struct Rbe3Arrays {
    int nc, ne, nu;           // couplings, entries (coupling, independent node), distinct independent nodes
    const int32_t* ptr;       // (nc + 1) first entry of each coupling
    const int32_t* nodes;     // (ne) independent nodes
    const int32_t* own;       // (ne) coupling of each entry
    const int32_t* ref;       // (nc) reference nodes
    const int32_t* rotref;    // (nc) 1: the rotations of the reference node follow
    const int32_t* un;        // (nu) distinct independent nodes
    const int32_t* uptr;      // (nu + 1) start of each of them in uent
    const int32_t* uent;      // (ne) their entries, increasing
    const double *Wt, *Wr;    // (ne, 3, 3) weights of the translations and rotations
    const double* wi;         // (ne, 2) weights if all of them are multiples of the unit matrix (no skew, all or no components), else null
    const double *St, *Sr;    // (nc, 3, 3) their sums
    double *A, *L, *Fr;       // (nc, 6, 6), (nc), (nc, 6)
    double *p, *acc;          // (ne, 6) forces on the independent nodes, accelerations of the fit
    const double* tie;        // (nc, 6) forces and moments that ties move to the reference nodes, null: none
};

// Rbe3Nodes: nodal arrays of the solver.
struct Rbe3Nodes {
    const double *X0, *u;
    double *v, *w;
    const double *fext, *fcont, *fint, *fadd, *mext, *mcont, *mint, *mass, *Ir;
    const bool *rot, *presc;
    double *a, *wd, *rf, *rm;
};

FEX_HD inline void cross3(const double* a, const double* b, double* c) {
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}
FEX_HD inline void mul3(const double* M, const double* x, double* y) {
    for (int i = 0; i < 3; i++) y[i] = M[3 * i] * x[0] + M[3 * i + 1] * x[1] + M[3 * i + 2] * x[2];
}

// arm: r = x_i - x_r in the current geometry.
FEX_HD inline void arm(const double* X0, const double* u, int i, int ref, double* r) {
    for (int c = 0; c < 3; c++) r[c] = (X0[3 * (int64_t)i + c] + u[3 * (int64_t)i + c]) - (X0[3 * (int64_t)ref + c] + u[3 * (int64_t)ref + c]);
}

// moments: s[0..8] += S B, s[9..14] += B^T S B of a symmetric 3x3 matrix S, with B = -hat(r).
FEX_HD inline void moments(const double* S, const double* r, double* s) {
    double M[9];
    for (int i = 0; i < 3; i++) {                              // row i of S B = r x (row i of S)
        cross3(r, S + 3 * i, M + 3 * i);
        for (int j = 0; j < 3; j++) s[3 * i + j] += M[3 * i + j];
    }
    // B^T (S B) = hat(r) M
    s[9] += r[1] * M[6] - r[2] * M[3];
    s[10] += r[2] * M[1] - r[0] * M[7];
    s[11] += r[0] * M[5] - r[1] * M[2];
    s[12] += r[1] * M[7] - r[2] * M[4];
    s[13] += r[2] * M[2] - r[0] * M[8];
    s[14] += r[1] * M[8] - r[2] * M[5];
}

// assemble: 6x6 matrix [St, SB; SB^T, BSB + q Sr] from the sums of moments().
FEX_HD inline void assemble(const double* St, const double* Sr, double q, const double* s, double* A) {
    const double D[9] = {s[9], s[12], s[14], s[12], s[10], s[13], s[14], s[13], s[11]};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            A[6 * i + j] = St[3 * i + j];
            A[6 * i + 3 + j] = s[3 * i + j];
            A[6 * (3 + j) + i] = s[3 * i + j];
            A[6 * (3 + i) + 3 + j] = D[3 * i + j] + q * Sr[3 * i + j];
        }
}

// solve6: M x = b for m right-hand sides, Gaussian elimination with row pivoting; M (6, 6) is destroyed, b (6, m) becomes x.
FEX_HD inline void solve6(double* M, double* b, int m) {
    for (int k = 0; k < 6; k++) {
        int p = k;
        for (int i = k + 1; i < 6; i++) if (fabs(M[6 * i + k]) > fabs(M[6 * p + k])) p = i;
        if (p != k) {
            for (int j = k; j < 6; j++) { const double t = M[6 * k + j]; M[6 * k + j] = M[6 * p + j]; M[6 * p + j] = t; }
            for (int j = 0; j < m; j++) { const double t = b[m * k + j]; b[m * k + j] = b[m * p + j]; b[m * p + j] = t; }
        }
        for (int i = k + 1; i < 6; i++) {
            const double f = M[6 * i + k] / M[6 * k + k];
            for (int j = k + 1; j < 6; j++) M[6 * i + j] -= f * M[6 * k + j];
            for (int j = 0; j < m; j++) b[m * i + j] -= f * b[m * k + j];
        }
    }
    for (int k = 5; k >= 0; k--)
        for (int j = 0; j < m; j++) {
            double x = b[m * k + j];
            for (int i = k + 1; i < 6; i++) x -= M[6 * k + i] * b[m * i + j];
            b[m * k + j] = x / M[6 * k + k];
        }
}

// weigh: y = W x with the weights of the translations (k = 0) or rotations (k = 1) of entry e.
FEX_HD inline void weigh(const Rbe3Arrays& R, int e, int k, const double* x, double* y) {
    if (R.wi)
        for (int i = 0; i < 3; i++) y[i] = R.wi[2 * (int64_t)e + k] * x[i];
    else mul3((k ? R.Wr : R.Wt) + 9 * (int64_t)e, x, y);
}

// geo_terms: s (NGEO) += terms of the geometry of entry e with the arm r.
FEX_HD inline void geo_terms(const Rbe3Arrays& R, int e, const double* r, double* s) {
    if (R.wi) {                                                // moments() without its zeros
        const double w = R.wi[2 * (int64_t)e], a = r[0] * w, b = r[1] * w, c = r[2] * w;
        s[1] += c; s[2] -= b; s[3] -= c; s[5] += a; s[6] += b; s[7] -= a;
        s[9] += r[1] * b + r[2] * c; s[10] += r[2] * c + r[0] * a; s[11] += r[0] * a + r[1] * b;
        s[12] -= r[1] * a; s[13] -= r[2] * b; s[14] -= r[2] * a;
    } else moments(R.Wt + 9 * (int64_t)e, r, s);
    s[15] += sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
}

// fit_terms: s (NFIT) += terms of the right-hand side for the motion dt, dr of entry e.
FEX_HD inline void fit_terms(const Rbe3Arrays& R, int e, const double* r, const double* dt, const double* dr, double* s) {
    double f[3], m[3], g[3];
    weigh(R, e, 0, dt, f);
    cross3(r, f, m);
    weigh(R, e, 1, dr, g);
    for (int c = 0; c < 3; c++) { s[c] += f[c]; s[3 + c] += m[c]; s[6 + c] += g[c]; }
}

// close_geometry: L and A of coupling c from its sums s (NGEO).
FEX_HD inline void close_geometry(const Rbe3Arrays& R, int c, const double* s) {
    const int n = R.ptr[c + 1] - R.ptr[c];
    double L = s[15] / n;
    if (L == 0.) L = 1.;
    R.L[c] = L;
    assemble(R.St + 9 * (int64_t)c, R.Sr + 9 * (int64_t)c, L * L, s, R.A + 36 * (int64_t)c);
}

// solve_fit: motion of the reference node of coupling c from the sums s (NFIT), into the rows of the reference node of t and q.
FEX_HD inline void solve_fit(const Rbe3Arrays& R, int c, const double* s, double* t, double* q) {
    double M[36], b[6];
    const double L2 = R.L[c] * R.L[c];
    for (int i = 0; i < 36; i++) M[i] = R.A[36 * (int64_t)c + i];
    for (int i = 0; i < 3; i++) { b[i] = s[i]; b[3 + i] = s[3 + i] + L2 * s[6 + i]; }
    solve6(M, b, 1);
    const int64_t n = 3 * (int64_t)R.ref[c];
    for (int i = 0; i < 3; i++) t[n + i] = b[i];
    if (R.rotref[c])
        for (int i = 0; i < 3; i++) q[n + i] = b[3 + i];
}

// solve_force: force of the reference node of coupling c, into Fr, and c = A^-1 P, into h (6).
FEX_HD inline void solve_force(const Rbe3Arrays& R, const Rbe3Nodes& N, int c, double* h) {
    const int64_t n = 3 * (int64_t)R.ref[c];
    double M[36], *P = R.Fr + 6 * (int64_t)c;
    for (int i = 0; i < 3; i++) {
        P[i] = N.fext[n + i] + N.fcont[n + i] - N.fint[n + i] + N.fadd[n + i];
        P[3 + i] = R.rotref[c] ? N.mext[n + i] + N.mcont[n + i] - N.mint[n + i] : 0.;
        if (R.tie) {
            P[i] += R.tie[6 * (int64_t)c + i];
            if (R.rotref[c]) P[3 + i] += R.tie[6 * (int64_t)c + 3 + i];
        }
    }
    for (int i = 0; i < 6; i++) h[i] = P[i];
    for (int i = 0; i < 36; i++) M[i] = R.A[36 * (int64_t)c + i];
    solve6(M, h, 1);
}

// spread: row p of entry e of coupling c from h = A^-1 P.
FEX_HD inline void spread(const Rbe3Arrays& R, int c, int e, const double* r, const double* h) {
    double q[3], *p = R.p + 6 * (int64_t)e;
    const double L2 = R.L[c] * R.L[c];
    cross3(h + 3, r, q);
    for (int i = 0; i < 3; i++) q[i] += h[i];
    weigh(R, e, 0, q, p);
    weigh(R, e, 1, h + 3, q);
    for (int i = 0; i < 3; i++) p[3 + i] = L2 * q[i];
}

// add_node: the forces on the distinct node j to its accelerations, one coupling after the other (step 2).
FEX_HD inline void add_node(const Rbe3Arrays& R, const Rbe3Nodes& N, int j) {
    const int n = R.un[j];
    const double m = N.mass[n] > 0. ? N.mass[n] : 1., I = N.Ir[n] > 0. ? N.Ir[n] : 1.;
    double *a = N.a + 3 * (int64_t)n, *wd = N.wd + 3 * (int64_t)n;
    for (int k = R.uptr[j]; k < R.uptr[j + 1];) {
        const int first = k, c = R.own[R.uent[k]];
        double s[6] = {0., 0., 0., 0., 0., 0.};
        for (; k < R.uptr[j + 1] && R.own[R.uent[k]] == c; k++)
            for (int i = 0; i < 6; i++) s[i] += R.p[6 * (int64_t)R.uent[k] + i];
        for (int i = 0; i < 3; i++) {
            a[i] += s[i] / m;
            if (N.rot[n]) wd[i] += s[3 + i] / I;
        }
        for (int q = first; q < k; q++)
            for (int i = 0; i < 3; i++) {
                R.acc[6 * (int64_t)R.uent[q] + i] = a[i];
                R.acc[6 * (int64_t)R.uent[q] + 3 + i] = wd[i];
            }
    }
}

// react_node: the forces on the distinct node j out of its reactions at prescribed components.
FEX_HD inline void react_node(const Rbe3Arrays& R, const Rbe3Nodes& N, int j) {
    const int64_t n = R.un[j];
    double s[6] = {0., 0., 0., 0., 0., 0.};
    for (int k = R.uptr[j]; k < R.uptr[j + 1]; k++)
        for (int i = 0; i < 6; i++) s[i] += R.p[6 * (int64_t)R.uent[k] + i];
    for (int i = 0; i < 3; i++) {
        if (N.presc[6 * n + i]) N.rf[3 * n + i] -= s[i];
        if (N.presc[6 * n + 3 + i] && N.rot[n]) N.rm[3 * n + i] -= s[3 + i];
    }
}

}  // namespace fexk
