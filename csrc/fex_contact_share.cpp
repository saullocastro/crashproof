// fex_contact_share.cpp: loops of fex_contact_share.h (CPU, OpenMP)
#include "fex_contact_share.h"
#include <algorithm>
#include <cmath>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace fexs {
namespace {
constexpr int PAIRS_PAR = 256;          // fewer pairs, entities or nodes: one thread, a parallel region costs more
constexpr int64_t SCAN_PAR = 16384, NODES_PAR = 4096;
constexpr double TINY = 1e-300;
// columns of the state of a pair of edges (edge_contact.py)
enum { S_E = 1, S_K = 2, S_N = 4, S_S = 7, S_T = 8 };

inline double larger(const double* a, int na, int n, const double* over, const int64_t* nd) {
    double s = 0., m = 0.;
    for (int q = 0; q < na; q++) s += over ? a[q] * std::max(over[nd[q]], 1.) : a[q];
    for (int q = na; q < n; q++) m += over ? a[q] * std::max(over[nd[q]], 1.) : a[q];
    return std::max(std::max(s, m), TINY);
}

// compliances w / c of a pair at its n nodes and its stiffness alone, the first na nodes are one side
void alone(const Law& L, const Nodes& N, double dtk, int na, int n, const double* w, Pair& q) {
    double top = 0.;
    for (int j = 0; j < n; j++) top = std::max(top, N.w2[q.n[j]]);
    const double lam = std::max(L.top * top, 1. / (L.a * dtk * dtk));
    for (int j = 0; j < n; j++) {
        const double z = N.w2[q.n[j]] / lam;
        q.a[j] = w[j] / std::max(L.share * N.mass[q.n[j]] * lam * (1. - z) / (1. - 0.5 * z), TINY);
    }
    q.k = 1. / larger(q.a, na, n, nullptr, nullptr);
}

// area coordinates of the point with the weights b in the triangles 1-2-3 and 1-3-4 of a face
void triangle_weights(const double* b, const int64_t* f, double* t) {
    if (f[2] == f[3])
        for (int c = 0; c < 4; c++) t[c] = std::max(b[c], 0.);
    else {
        const double x = b[1] + b[2] - b[0] - b[3], y = b[2] + b[3] - b[0] - b[1];
        t[0] = std::max(0.5 * (1. - std::max(x, y)), 0.);
        t[1] = 0.5 * std::max(x - y, 0.);
        t[2] = std::max(0.5 * (1. + std::min(x, y)), 0.);
        t[3] = 0.5 * std::max(y - x, 0.);
    }
    const double s = std::max(t[0] + t[1] + t[2] + t[3], TINY);
    for (int c = 0; c < 4; c++) t[c] /= s;
}

// closing displacement dt v along the normal and at the points of the last increment (Type25._closing_before)
double closing(const Pass& A, int64_t i, const double* v, double dt) {
    const double* l = A.last + 9 * i;
    if (!(l[0] * l[0] + l[1] * l[1] + l[2] * l[2] > 0.5)) return 0.;
    const int64_t* f = A.main + 4 * A.hseg[i];
    double c0 = 0.;
    for (int c = 0; c < 3; c++) {
        double s = 0., m = 0.;
        if (A.host)
            for (int q = 0; q < 4; q++) s += A.hw[4 * i + q] * v[3 * A.host[4 * i + q] + c];
        else s = l[3] * v[3 * A.sec[i] + c];
        for (int q = 0; q < 4; q++) m += l[5 + q] * v[3 * f[q] + c];
        c0 += l[c] * (s - m);
    }
    return -c0 * dt;
}

// k0, e0 -> k and the penetration that keeps k e (e + c0), plus back; a pair that opens or changes by less than 0.1 % stays
void restiffen(double& k0, double& e0, double k, double c0, double back) {
    const double r = k0 * e0 * (e0 + c0) + back;
    if (!(r > 0. && std::fabs(k - k0) > 1e-3 * k0)) return;
    e0 = -0.5 * c0 + std::sqrt(0.25 * c0 * c0 + r / std::max(k, TINY));
    k0 = k;
}
}  // namespace

void Sharing::start(const Law& L, const std::vector<Pass>& P, const std::vector<Edges>& E, const Nodes& N, double* seen, bool fresh, double dtk, double* load) {
    faces.clear();
    edges.clear();
#ifdef _OPENMP
    found.resize(omp_get_max_threads());
#else
    found.resize(1);
#endif
    for (int p = 0; p < (int)P.size(); p++) {
        const Pass& A = P[p];
        for (auto& f : found) f.clear();
#pragma omp parallel if (A.nsec > SCAN_PAR)
        {
#ifdef _OPENMP
            auto& mine = found[omp_get_thread_num()];
#else
            auto& mine = found[0];
#endif
#pragma omp for schedule(static)
            for (int64_t i = 0; i < A.nsec; i++) {
                if (A.pold[i] > 0. && A.hseg[i] >= 0) mine.push_back(fresh || seen[i] == 0. ? -i - 1 : i);      // negative: a new pair
                else if (seen[i] != 0.) seen[i] = 0.;
            }
        }
        for (const auto& f : found)             // static schedule: the threads one after the other are the increasing order
            for (int64_t i : f) {
                Pair q;
                q.p = p;
                q.fresh = i < 0;
                q.i = i < 0 ? -i - 1 : i;
                faces.push_back(q);
                seen[q.i] = 1.;
            }
        seen += A.nsec;
    }
    const int nf = (int)faces.size();
#pragma omp parallel for schedule(static) if (nf > PAIRS_PAR)
    for (int r = 0; r < nf; r++) {
        Pair& q = faces[r];
        const Pass& A = P[q.p];
        const int64_t* f = A.main + 4 * A.hseg[q.i];
        double w[5];
        w[0] = 1.;
        q.n[0] = A.sec[q.i];
        for (int c = 0; c < 4; c++) q.n[c + 1] = f[c];
        triangle_weights(A.last + 9 * q.i + 5, f, w + 1);
        alone(L, N, dtk, 1, 5, w, q);
    }
    for (const Pair& q : faces)
        for (int c = 0; c < 5; c++) load[q.n[c]] += q.a[c] * q.k;
    for (int e = 0; e < (int)E.size(); e++) {
        const Edges& A = E[e];
        for (int64_t k = 0; k < A.m; k++) {
            const double* S = A.S + A.ns * k;
            if (!(S[S_E] > 0.)) continue;
            Pair q;
            const int64_t i = A.i[k], j = A.j[k];
            const double s = S[S_S], t = S[S_T], w[4] = {1. - s, s, 1. - t, t};
            auto at = [&](double x, const int64_t* c) { return x <= L.lateral ? (double)c[0] : x >= 1. - L.lateral ? (double)c[1] : 1.; };
            q.p = e;
            q.i = k;
            q.n[0] = A.sec[2 * i]; q.n[1] = A.sec[2 * i + 1]; q.n[2] = A.main[2 * j]; q.n[3] = A.main[2 * j + 1];
            q.at = at(s, A.count + 2 * i) * at(t, A.count + 2 * j);
            q.fresh = false;
            alone(L, N, dtk, 2, 4, w, q);
            q.k /= q.at;
            edges.push_back(q);
        }
    }
}

void Sharing::finish(const std::vector<Pass>& P, const std::vector<Edges>& E, const Nodes& N, double dt, double* load) {
    for (const Pair& q : edges)
        for (int c = 0; c < 4; c++) load[q.n[c]] += q.a[c] * q.k;
    const int nf = (int)faces.size();
#pragma omp parallel for schedule(static) if (nf > PAIRS_PAR)
    for (int r = 0; r < nf; r++) {
        const Pair& q = faces[r];
        const Pass& A = P[q.p];
        double &k0 = A.kold[q.i], &e = A.pold[q.i], back = 0.;
        const double k = 1. / larger(q.a, 1, 5, load, q.n);
        if (q.fresh && N.slip) back = std::max((k0 - k) * e * (closing(A, q.i, N.slip, 1.) - e), 0.);
        restiffen(k0, e, k, closing(A, q.i, N.v, dt), back);
    }
    for (const Pair& q : edges) {
        double* S = E[q.p].S + E[q.p].ns * q.i;
        const double s = S[S_S], t = S[S_T];
        double c0 = 0.;
        for (int c = 0; c < 3; c++) {
            const double *a = N.v + 3 * q.n[0], *b = N.v + 3 * q.n[1], *d = N.v + 3 * q.n[2], *g = N.v + 3 * q.n[3];
            c0 -= S[S_N + c] * ((((1. - s) * a[c] + s * b[c]) - ((1. - t) * d[c] + t * g[c])) * dt);
        }
        restiffen(S[S_K], S[S_E], std::min(1. / larger(q.a, 2, 4, load, q.n), q.k), c0, 0.);
    }
    for (const Pair& q : faces)
        for (int c = 0; c < 5; c++) load[q.n[c]] = 0.;
    for (const Pair& q : edges)
        for (int c = 0; c < 4; c++) load[q.n[c]] = 0.;
    if (!P.empty() && N.slip)
#pragma omp parallel for schedule(static) if (N.nn > NODES_PAR)
        for (int64_t n = 0; n < 3 * N.nn; n++) N.slip[n] = dt * N.v[n];
}
}  // namespace fexs
