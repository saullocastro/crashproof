// fex_edge_near.cpp: loops of fex_edge_near.h (CPU, OpenMP)
#include "fex_edge_near.h"

namespace fexe {
namespace {
constexpr int PAIRS_PAR = 512;      // fewer pairs: one thread
constexpr int NSUM = 18;

// f(k) for the numbers k of a list
template <class F>
void loop(const std::vector<int32_t>& list, F f) {
    const int m = (int)list.size();
#pragma omp parallel for schedule(static) if (m > PAIRS_PAR)
    for (int q = 0; q < m; q++) f(list[q]);
}

// path at which the pair k, without a side and without a force, may touch
double wakes(const Arrays& A, int k, double path) {
    const int i = A.ci[k], j = A.cj[k];
    const double lat = LATERAL * dmin(A.len[i], A.len[j]), h = A.h[i] + A.h[j], r = sqrt(h * h + lat * lat);
    const double s = (A.g[NG * k + G_D] - r) * (1. - 1e-6) - 1e-9 * (r + path);
    return s > 0. ? path + s : 0.;
}

// The pairs that can touch, their geometry, and the receivers of the pairs that ended
void geometry(const Arrays& A, double dt, double step, EdgeNear& Z) {
    if (Z.all) {
        Z.wake.assign(A.m, 0.);
        Z.mark.assign(A.nn, 0);
        Z.before.clear();
        for (int n = 0; n < A.nn; n++) {        // f, stifn may hold anything
            A.sk[n] = 0.;
            if (A.f[3 * n] != 0. || A.f[3 * n + 1] != 0. || A.f[3 * n + 2] != 0. || A.stifn[n] != 0.) Z.before.push_back(n);
        }
        for (int k = 0; k < A.m; k++) A.recv[k] = -1;
        Z.path = 0.;
        Z.all = false;
    }
    Z.path += step;
    const double ahead = Z.path + 1.01 * step;  // a passage needs d <= the slip of the increment
    Z.awake.clear();
    for (int k = 0; k < A.m; k++)
        if (!(Z.wake[k] > ahead)) Z.awake.push_back(k);
    loop(Z.awake, [&](int k) { e_geometry(A, k, dt); });
    bool ended = false;
    for (int k : Z.awake) ended = ended || A.g[NG * k + G_END] == 1.;
    if (ended && (int)Z.awake.size() < A.m) {
        std::vector<int32_t> rest;
        for (int k = 0; k < A.m; k++)
            if (Z.wake[k] > ahead) rest.push_back(k);
        loop(rest, [&](int k) { e_geometry(A, k, dt); });
        Z.awake.resize(A.m);
        for (int k = 0; k < A.m; k++) Z.awake[k] = k;
    }
    if (ended) loop(Z.awake, [&](int k) { e_receiver(A, k); });
}
}  // namespace

int announce_edges_near(const Arrays& A, double* S, double dt, double step, EdgeNear& Z) {
    geometry(A, dt, step, Z);
    Z.listed = true;
    loop(Z.awake, [&](int k) { e_force(A, k, dt); });
    loop(Z.awake, [&](int k) { e_announce(A, S, k); });
    return (int)Z.awake.size();
}

int run_edges_near(const Arrays& A, double dt, double step, EdgeNear& Z, const double* u_prev, double* fcont, double* res) {
    for (int c = 0; c < 2 + NSUM; c++) res[c] = 0.;
    if (!Z.listed) geometry(A, dt, step, Z);
    Z.listed = false;
    loop(Z.awake, [&](int k) { e_force(A, k, dt); });
    // nodes of the pairs with a force, and the pairs that go to sleep
    Z.nodes.clear();
    for (int k : Z.awake) {
        const double* o = A.o + NO * k;
        A.recv[k] = -1;
        for (int c = 0; c < NSUM; c++) res[2 + c] += o[c];
        if (o[15] > 0)
            for (int q = 0; q < 4; q++) {
                const int n = q < 2 ? A.edge[2 * A.ci[k] + q] : A.edge[2 * A.cj[k] + q - 2];
                if (!Z.mark[n]) { Z.mark[n] = 1; Z.nodes.push_back(n); }
            }
        const bool quiet = !(A.S[NS * k] > 0) && !(A.Snew[NS * k] > 0) && o[16] == 0. && o[17] == 0.;
        Z.wake[k] = quiet ? wakes(A, k, Z.path) : 0.;
    }
    double w = 0.;
    auto add = [&](int n, const double* old) {
        for (int c = 0; c < 3; c++) {
            const int i = 3 * n + c;
            w += 0.5 * (old[c] + A.f[i]) * (A.u[i] - u_prev[i]);
            fcont[i] += A.f[i];
        }
    };
    for (int n : Z.before)
        if (!Z.mark[n]) {
            const double old[3] = {A.f[3 * n], A.f[3 * n + 1], A.f[3 * n + 2]};
            for (int c = 0; c < 3; c++) A.f[3 * n + c] = 0.;
            A.stifn[n] = A.sk[n] = 0.;
            add(n, old);
        }
    for (int n : Z.nodes) {
        const double old[3] = {A.f[3 * n], A.f[3 * n + 1], A.f[3 * n + 2]};
        e_gather(A, n);
        add(n, old);
        Z.mark[n] = 0;
    }
    if (Z.nodes.size()) {
        loop(Z.awake, [&](int k) { e_step(A, k); });
        for (int k : Z.awake) res[1] = dmax(res[1], A.o[NO * k + 18]);
    }
    Z.before.swap(Z.nodes);
    res[0] = w;
    return (int)Z.awake.size();
}
}  // namespace fexe
