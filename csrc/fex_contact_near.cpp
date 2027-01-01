// fex_contact_near.cpp: loops of fex_contact_near.h (CPU, OpenMP)
#include "fex_contact_near.h"
#include <algorithm>
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif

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
// ANNOUNCE: t25_announce; true if the entity is done for this increment because no pair of it is valid.
template <bool KEEP, bool ANNOUNCE = false>
bool row(const T25Params& P, const PassArrays& A, const NodeArrays& N, NearPass& Z, int r, double path, double dt, double alpha,
         double dtK) {
    const int i = Z.rows[r];
    const double ext = P.pen_jump == 2 ? shift_ext(A, i) : 0., more = ext - Z.rext[r];
    if (more != 0.) {
        for (int k = A.cptr[i]; k < A.cptr[i + 1]; k++)
            if (Z.wake[k] > 0.) Z.wake[k] = dmax(Z.wake[k] - more, 0.);
        Z.rext[r] = ext;
    }
    Filter<KEEP> f{P, A, N, Z.wake.data(), i, path, ext};
    if (ANNOUNCE) {
        if (!t25_announce<KEEP>(P, A, N, i, dt, alpha, dtK, f)) return false;
        no_contact(A, i);
    } else {
        t25_secondary<KEEP>(P, A, N, i, dt, alpha, dtK, f);
    }
    Z.rwake[r] = f.near ? 0. : f.first;
    return true;
}

// The rows of a pass that are awake
void list_awake(const PassArrays& A, NearPass& Z, double path) {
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
    // the rows that are awake, increasing: each thread writes its part behind those of the threads before it
    Z.awake.resize(n);
    std::vector<int> at;
#pragma omp parallel if (n > 2 * NODES_PAR)
    {
        int t = 0, nt = 1;
#ifdef _OPENMP
        t = omp_get_thread_num();
        nt = omp_get_num_threads();
#endif
#pragma omp single
        at.assign(nt + 1, 0);
        const int r0 = (int)((int64_t)n * t / nt), r1 = (int)((int64_t)n * (t + 1) / nt);
        int c = 0;
        for (int r = r0; r < r1; r++) c += !(Z.rwake[r] > path);        // also when the path is not a number
        at[t + 1] = c;
#pragma omp barrier
#pragma omp single
        for (int k = 0; k < nt; k++) at[k + 1] += at[k];
        c = at[t];
        for (int r = r0; r < r1; r++)
            if (!(Z.rwake[r] > path)) Z.awake[c++] = r;
    }
    Z.awake.resize(at.back());
}

// The rows that are awake; the list of the entities with a force
template <bool KEEP>
void secondary(const T25Params& P, const PassArrays& A, const NodeArrays& N, NearPass& Z, double path, double dt, double alpha, double dtK) {
    const bool listed = Z.listed;
    if (!listed) list_awake(A, Z, path);
    Z.listed = false;
    const int m = (int)Z.awake.size();
#pragma omp parallel for schedule(dynamic, 16) if (m > 64)
    for (int q = 0; q < m; q++)
        if (!(listed && Z.done[q])) row<KEEP>(P, A, N, Z, Z.awake[q], path, dt, alpha, dtK);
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

void loop_announce(const T25Params& P, const PassArrays* ps, int npass, const NodeArrays& N, NearState& Z, double dt, double alpha, double dtK, bool keep) {
    for (int p = 0; p < npass; p++) {
        const PassArrays& A = ps[p];
        NearPass& z = Z.p[p];
        list_awake(A, z, Z.path);
        z.listed = true;
        const int m = (int)z.awake.size();
        z.done.assign(m, 0);
#pragma omp parallel for schedule(dynamic, 16) if (m > 64)
        for (int q = 0; q < m; q++) {
            if (A.pold[z.rows[z.awake[q]]] > 0.) continue;
            z.done[q] = keep ? row<true, true>(P, A, N, z, z.awake[q], Z.path, dt, alpha, dtK) : row<false, true>(P, A, N, z, z.awake[q], Z.path, dt, alpha, dtK);
        }
    }
}

// Entities, sums over the rows, nodes: see fex_contact_near.h
double loop_near(const T25Params& P, const PassArrays* ps, int npass, int nn, const NodeArrays& N, const AssemblyArrays& B,
                 NearState& Z, double dt, double alpha, double dtK, bool keep, double* S) {
    const bool fresh = (int)Z.mark.size() != nn;        // f_prev and stifn may hold anything
    if (fresh) {
        Z.mark.assign(nn, 0);
        Z.sum.resize(4 * (size_t)nn);
    }
    uint8_t* mark = Z.mark.data();
    Z.entry.clear();
    for (int p = 0; p < npass; p++) {
        const PassArrays& A = ps[p];
        NearPass& z = Z.p[p];
        if (keep) secondary<true>(P, A, N, z, Z.path, dt, alpha, dtK);
        else secondary<false>(P, A, N, z, Z.path, dt, alpha, dtK);
        row_sums(A, z.active, S + p * (NOUT + 1));
        const int m = (int)z.active.size(), ne = A.nss + A.nms + (A.host ? 3 : 0);
        const size_t first = Z.entry.size();
        Z.entry.resize(first + (size_t)m * ne);
        Entry* E = Z.entry.data() + first;
        // the slots in the order of the gather lists; several threads may mark the same node, with the same value
#pragma omp parallel for schedule(static) if (m > 1024)
        for (int q = 0; q < m; q++) {
            const int i = z.active[q], j = A.cj[A.sel[i]];
            const double* o = A.out + (int64_t)NOUT * i;
            Entry* e = E + (size_t)q * ne;
            for (int a = 0; a < A.nss; a++) *e++ = {A.sec[A.nss * i + a], A.host ? A.hw[4 * i] : o[O_W + a], o};
            for (int a = 0; a < A.nms; a++) *e++ = {A.main[A.nms * j + a], -o[O_W + 2 + a], o};
            for (int a = 1; A.host && a < 4; a++) *e++ = {A.host[4 * i + a], A.hw[4 * i + a], o};
            for (int a = 0; a < ne; a++) __atomic_fetch_or(mark + E[(size_t)q * ne + a].node, 1, __ATOMIC_RELAXED);
        }
    }
    const int nb = (nn + NBLOCK - 1) / NBLOCK;
    std::vector<double> work(nb, 0.);
#pragma omp parallel if (nn > NODES_PAR)
    {
        int b0 = 0, b1 = nb;                            // blocks of nodes of this thread
#ifdef _OPENMP
        const int nt = omp_get_num_threads(), t = omp_get_thread_num();
        b0 = (int)((int64_t)nb * t / nt);
        b1 = (int)((int64_t)nb * (t + 1) / nt);
#endif
        const int lo = b0 * NBLOCK, hi = std::min(nn, b1 * NBLOCK);
        double* sum = Z.sum.data();
        for (int n = lo; n < hi; n++)
            if (mark[n] & 1) std::fill_n(sum + 4 * (size_t)n, 4, 0.);
        for (const Entry& e : Z.entry) {
            if (e.node < lo || e.node >= hi) continue;
            double* s = sum + 4 * (size_t)e.node;
            for (int c = 0; c < 3; c++) s[c] = s[c] + e.w * e.o[O_F + c];
            s[3] = s[3] + fabs(e.w) * e.o[O_KN];
        }
        for (int b = b0; b < b1; b++) {
            const int n0 = b * NBLOCK, n1 = std::min(nn, n0 + NBLOCK);
            double w = 0.;
            for (int n = n0; n < n1; n++) {
                if (!mark[n] && !fresh) continue;
                static const double none[4] = {0., 0., 0., 0.};
                const double* s = (mark[n] & 1) ? sum + 4 * (size_t)n : none;
                for (int c = 0; c < 3; c++) {
                    const int i = 3 * n + c;
                    w += 0.5 * (B.f_prev[i] + s[c]) * (N.u[i] - B.u_prev[i]);
                    B.f_prev[i] = s[c];
                    B.fcont[i] += s[c];
                }
                N.stifn[n] = s[3];
                mark[n] = (mark[n] & 1) ? 2 : 0;
            }
            work[b] = w;
            std::memcpy(B.u_prev + 3 * n0, N.u + 3 * n0, sizeof(double) * 3 * (n1 - n0));
        }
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
