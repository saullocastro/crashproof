// fex_contact_near.cpp: loops of fex_contact_near.h (CPU, OpenMP)
#include "fex_contact_near.h"
#include <algorithm>
#include <cstring>

namespace fexc {
namespace {
// The filter of t25_secondary for the secondary entity i at the path `path`.
// Notes: a pair further apart than its reach sleeps until the path has grown by the difference, less a part of 1e-6 and 1e-9 of the
//   reach for round-off. ext: gap extension of the entity (pen_jump 2). TYPE24: the face that the node remembers holds it at any depth
//   and never sleeps.
template <bool KEEP>
struct Filter {
    const T25Params& P;
    const PassArrays& A;
    const NodeArrays& N;
    double* wake;
    int i;
    double path, ext, first = INFINITY;      // first: when the first of the sleeping pairs wakes
    bool near = false;                  // a pair within reach
    bool operator()(int k) {
        double& w = wake[k];
        if (w > path) {
            first = dmin(first, w);
            return false;
        }
        const int j = A.cj[k];
        if (w < 0. && w > -NEAR_AGAIN) {
            w -= 1.;
        } else if (!(KEEP && A.kind == 0 && A.hseg[i] == j)) {
            const double r = pair_reach(A, i, j) + ext;
            const double s = (pair_dist(A, N, i, j, false) - r) * (1. - 1e-6) - 1e-9 * (r + path);
            if (s > 0.) {
                w = path + s;
                first = dmin(first, w);
                return false;
            }
            w = -1.;
        }
        near = true;
        return true;
    }
};

// Entity of the row r: its pairs change their waking path with the gap extension, then the pairs that are awake are evaluated.
template <bool KEEP>
void row(const T25Params& P, const PassArrays& A, const NodeArrays& N, NearPass& Z, int r, double path, double dt, double alpha,
         double dtK) {
    const int i = Z.rows[r];
    const double ext = P.pen_jump == 2 ? shift_ext(A, i) : 0., more = ext - Z.rext[r];
    if (more != 0.) {
        for (int k = A.cptr[i]; k < A.cptr[i + 1]; k++)
            if (Z.wake[k] > 0.) Z.wake[k] = dmax(Z.wake[k] - more, 0.);
        Z.rext[r] = ext;
    }
    Filter<KEEP> f{P, A, N, Z.wake.data(), i, path, ext};
    t25_secondary<KEEP>(P, A, N, i, dt, alpha, dtK, f);
    Z.rwake[r] = f.near ? 0. : f.first;
}

// All rows of a pass that are awake; the list of the entities with a force
template <bool KEEP>
void secondary(const T25Params& P, const PassArrays& A, const NodeArrays& N, NearPass& Z, double path, double dt, double alpha, double dtK) {
    if (Z.all) {
        // first increment after a search: every entity, also those without candidates, whose history is reset once
        Z.rows.clear();
        for (int i = 0; i < A.nsec; i++)
            if (A.cptr[i + 1] > A.cptr[i]) Z.rows.push_back(i);
        Z.rwake.assign(Z.rows.size(), 0.);
        Z.rext.assign(Z.rows.size(), 0.);
        Z.wake.assign(A.nsec ? A.cptr[A.nsec] : 0, 0.);
#pragma omp parallel for schedule(static) if (A.nsec > NODES_PAR)
        for (int i = 0; i < A.nsec; i++)
            if (A.cptr[i + 1] == A.cptr[i]) no_contact(A, i);
        Z.all = false;
    }
    const int n = (int)Z.rows.size();
    Z.awake.clear();
    for (int r = 0; r < n; r++)
        if (!(Z.rwake[r] > path)) Z.awake.push_back(r);        // also when the path is not a number
    const int m = (int)Z.awake.size();
#pragma omp parallel for schedule(dynamic, 16) if (m > 64)
    for (int q = 0; q < m; q++) row<KEEP>(P, A, N, Z, Z.awake[q], path, dt, alpha, dtK);
    Z.active.clear();
    for (int q = 0; q < m; q++) {
        const int i = Z.rows[Z.awake[q]];
        if (A.sel[i] >= 0) Z.active.push_back(i);
    }
}

// Sums of the rows of the entities with a force, in blocks of a fixed size; S[NOUT]: smallest contact time step
void row_sums(const PassArrays& A, const std::vector<int32_t>& active, double* S) {
    const int m = (int)active.size(), nb = (m + RBLOCK - 1) / RBLOCK;
    std::vector<double> part((size_t)nb * (NOUT + 1), 0.);
#pragma omp parallel for schedule(static) if (nb > 8)
    for (int b = 0; b < nb; b++) {
        double* s = part.data() + (size_t)b * (NOUT + 1);
        s[NOUT] = INFINITY;
        for (int q = b * RBLOCK; q < std::min(m, (b + 1) * RBLOCK); q++) {
            const double* o = A.out + (int64_t)NOUT * active[q];
            for (int c = 0; c < NOUT; c++) s[c] += o[c];
            s[NOUT] = dmin(s[NOUT], o[O_DTC]);
        }
    }
    for (int c = 0; c < NOUT; c++) S[c] = 0.;
    S[NOUT] = INFINITY;
    for (int b = 0; b < nb; b++) {
        for (int c = 0; c < NOUT; c++) S[c] += part[(size_t)b * (NOUT + 1) + c];
        S[NOUT] = dmin(S[NOUT], part[(size_t)b * (NOUT + 1) + NOUT]);
    }
}
}  // namespace

// Smallest and largest components of u - w
void loop_box(const double* u, const double* w, const int32_t* list, int64_t n, double* lo, double* hi) {
    double l0 = INFINITY, l1 = INFINITY, l2 = INFINITY, h0 = -INFINITY, h1 = -INFINITY, h2 = -INFINITY;
#pragma omp parallel for schedule(static) reduction(min : l0, l1, l2) reduction(max : h0, h1, h2) if (n > NODES_PAR)
    for (int64_t q = 0; q < n; q++) {
        const int64_t i = 3 * (list ? (int64_t)list[q] : q);
        const double a = u[i] - w[i], b = u[i + 1] - w[i + 1], c = u[i + 2] - w[i + 2];
        l0 = a < l0 ? a : l0; l1 = b < l1 ? b : l1; l2 = c < l2 ? c : l2;
        h0 = a > h0 ? a : h0; h1 = b > h1 ? b : h1; h2 = c > h2 ? c : h2;
    }
    lo[0] = l0; lo[1] = l1; lo[2] = l2;
    hi[0] = h0; hi[1] = h1; hi[2] = h2;
}

// Largest length of u - w - c
double loop_far(const double* u, const double* w, const int32_t* list, int64_t n, const double* c) {
    double m = 0.;
#pragma omp parallel for schedule(static) reduction(max : m) if (n > NODES_PAR)
    for (int64_t q = 0; q < n; q++) {
        const int64_t i = 3 * (list ? (int64_t)list[q] : q);
        const double a = u[i] - w[i] - c[0], b = u[i + 1] - w[i + 1] - c[1], d = u[i + 2] - w[i + 2] - c[2];
        const double s = a * a + b * b + d * d;
        m = s > m ? s : m;
    }
    return sqrt(m);
}

// Copy in the static schedule of the other loops over the nodes
void loop_copy(const double* a, double* b, int64_t n) {
#pragma omp parallel for schedule(static) if (n > 3 * NODES_PAR)
    for (int64_t i = 0; i < n; i++) b[i] = a[i];
}

// Entities, sums over the rows, nodes: see fex_contact_near.h
double loop_near(const T25Params& P, const PassArrays* ps, const GatherArrays& G, const NodeArrays& N, const AssemblyArrays& B,
                 NearState& Z, double dt, double alpha, double dtK, bool keep, double* S) {
    const int nn = G.nn;
    const bool fresh = (int)Z.mark.size() != nn;        // f_prev and stifn may hold anything
    if (fresh) Z.mark.assign(nn, 0);
    uint8_t* mark = Z.mark.data();
    for (int p = 0; p < G.npass; p++) {
        const PassArrays& A = ps[p];
        NearPass& z = Z.p[p];
        if (keep) secondary<true>(P, A, N, z, Z.path, dt, alpha, dtK);
        else secondary<false>(P, A, N, z, Z.path, dt, alpha, dtK);
        row_sums(A, z.active, S + p * (NOUT + 1));
        const int m = (int)z.active.size();
        // several threads may mark the same node, with the same value
#pragma omp parallel for schedule(static) if (m > 1024)
        for (int q = 0; q < m; q++) {
            const int i = z.active[q], j = A.cj[A.sel[i]];
            for (int a = 0; a < A.nss; a++) __atomic_fetch_or(mark + A.sec[A.nss * i + a], 1, __ATOMIC_RELAXED);
            for (int a = 1; A.host && a < 4; a++) __atomic_fetch_or(mark + A.host[4 * i + a], 1, __ATOMIC_RELAXED);
            for (int a = 0; a < A.nms; a++) __atomic_fetch_or(mark + A.main[A.nms * j + a], 1, __ATOMIC_RELAXED);
        }
    }
    NodeArrays M = N;
    M.f = B.f_prev;
    const int nb = (nn + NBLOCK - 1) / NBLOCK;
    std::vector<double> work(nb, 0.);
#pragma omp parallel for schedule(static) if (nn > NODES_PAR)
    for (int b = 0; b < nb; b++) {
        const int n0 = b * NBLOCK, n1 = std::min(nn, n0 + NBLOCK);
        double w = 0.;
        for (int n = n0; n < n1; n++) {
            if (!mark[n] && !fresh) continue;
            const double g[3] = {B.f_prev[3 * n], B.f_prev[3 * n + 1], B.f_prev[3 * n + 2]};
            if (mark[n] & 1) t25_gather(G, ps, M, n);
            else {
                for (int c = 0; c < 3; c++) B.f_prev[3 * n + c] = 0.;
                N.stifn[n] = 0.;
            }
            for (int c = 0; c < 3; c++) {
                const int i = 3 * n + c;
                w += 0.5 * (g[c] + B.f_prev[i]) * (N.u[i] - B.u_prev[i]);
                B.fcont[i] += B.f_prev[i];
            }
            mark[n] = (mark[n] & 1) ? 2 : 0;
        }
        work[b] = w;
        std::memcpy(B.u_prev + 3 * n0, N.u + 3 * n0, sizeof(double) * 3 * (n1 - n0));
    }
    double w = 0.;
    for (double x : work) w += x;
    return w;
}

// The same blocks as in loop_near: only the entities with a force, in increasing order
void loop_sums(const PassArrays* ps, int npass, double* S) {
    std::vector<int32_t> active;
    for (int p = 0; p < npass; p++) {
        active.clear();
        for (int i = 0; i < ps[p].nsec; i++)
            if (ps[p].out[(int64_t)NOUT * i + O_SEL] != 0.) active.push_back(i);
        row_sums(ps[p], active, S + p * (NOUT + 1));
    }
}

// Assembly of given nodal forces, see fex_contact_near.h
double loop_assemble(int nn, const double* u, const double* f, const AssemblyArrays& B) {
    const int nb = (nn + NBLOCK - 1) / NBLOCK;
    std::vector<double> work(nb, 0.);
#pragma omp parallel for schedule(static) if (nn > NODES_PAR)
    for (int b = 0; b < nb; b++) {
        double w = 0.;
        for (int i = 3 * b * NBLOCK; i < 3 * std::min(nn, (b + 1) * NBLOCK); i++) {
            w += 0.5 * (B.f_prev[i] + f[i]) * (u[i] - B.u_prev[i]);
            B.fcont[i] += f[i];
            B.f_prev[i] = f[i];
            B.u_prev[i] = u[i];
        }
        work[b] = w;
    }
    double w = 0.;
    for (double x : work) w += x;
    return w;
}
}  // namespace fexc
