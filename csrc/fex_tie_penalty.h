// =======================================================================================
// fex_tie_penalty.h: springs that hold the second and further ties of a node, as device code shared by the CPU and CUDA builds of the
// rigid extension (fex_rigid_cpu.cpp, fex_rigid_cuda.cpp).
//
// Port of the torch reference, which holds the theory: crashproof/explicit/tie_groups.py, TiePenalty.forces and stable_dt_current.
//
// Order of an increment:
//   1. per spring   turn the target offset r, force f on the secondary node, moment m = r x f, energy
//   2. per node     the rows of the springs at it to fint and mint, in the order of the index_add calls of the reference: first as a secondary
//                   node, then as a main node, the springs increasing
// A thread writes only to its spring or its node, so the sums do not depend on the number of threads. No atomic operations.
// =======================================================================================
#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define FEX_HD __host__ __device__
#else
#define FEX_HD
#endif

namespace fexy {

// PenaltyArrays: tables, weights and state of one block.
struct PenaltyArrays {
    int ns, nk, nu;                 // springs, main nodes of each (width of the tables), distinct nodes
    double k;                       // stiffness of a spring
    const int32_t *sec, *seg;       // (ns), (ns, nk) secondary and main nodes
    const int32_t* len;             // (ns) main nodes in use, null: all
    const int32_t *un, *uptr;       // (nu) distinct nodes, (nu + 1) start of each in uent
    const int32_t* uent;            // rows: i < ns the secondary node of spring i, ns + nk i + j its main node j; increasing
    const double *H, *HR;           // (ns, nk) weights, and those of the rotations (0 at nodes without)
    double *r, *f, *m;              // (ns, 3) target offsets, forces on the secondary nodes, r x f
    double *eint, *dte;             // (ns) energies, time steps
};

// PenaltyNodes: nodal arrays of the solver.
struct PenaltyNodes {
    const double *X0, *u, *w, *mass;
    double *fint, *mint;
};

FEX_HD inline void cross(const double* a, const double* b, double* c) {
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

// sinc: sin(pi x) / (pi x), as torch.sinc.
FEX_HD inline double sinc(double x) {
    const double p = 3.14159265358979323846 * x;
    return p == 0. ? 1. : sin(p) / p;
}

// penalty_spring: state of spring i at the end of the increment dt.
FEX_HD inline void penalty_spring(const PenaltyArrays& P, const PenaltyNodes& N, int i, double dt) {
    constexpr double PI = 3.14159265358979323846;
    const int64_t s = 3 * (int64_t)P.sec[i], o = (int64_t)P.nk * i;
    const int n = P.len ? P.len[i] : P.nk;
    double th[3] = {0., 0., 0.}, x[3] = {0., 0., 0.}, t1[3], t2[3], ee = 0., *r = P.r + 3 * (int64_t)i, *f = P.f + 3 * (int64_t)i;
    for (int j = 0; j < n; j++) {
        const int64_t g = 3 * (int64_t)P.seg[o + j];
        for (int c = 0; c < 3; c++) {
            th[c] += P.HR[o + j] * N.w[g + c];
            x[c] += P.H[o + j] * (N.X0[g + c] + N.u[g + c]);
        }
    }
    for (int c = 0; c < 3; c++) th[c] = dt * th[c];
    const double a = sqrt(th[0] * th[0] + th[1] * th[1] + th[2] * th[2]), q = sinc(a / (2. * PI)), c1 = sinc(a / PI), c2 = 0.5 * (q * q);
    cross(th, r, t1);
    cross(th, t1, t2);
    for (int c = 0; c < 3; c++) {
        r[c] = r[c] + c1 * t1[c] + c2 * t2[c];
        const double e = ((N.X0[s + c] + N.u[s + c]) - x[c]) - r[c];
        f[c] = -P.k * e;
        ee += e * e;
    }
    P.eint[i] = 0.5 * P.k * ee;
    cross(r, f, P.m + 3 * (int64_t)i);
}

// penalty_node: the rows of the springs at the distinct node q to its internal force and moment.
FEX_HD inline void penalty_node(const PenaltyArrays& P, const PenaltyNodes& N, int q) {
    double *F = N.fint + 3 * (int64_t)P.un[q], *M = N.mint + 3 * (int64_t)P.un[q];
    double f[3] = {F[0], F[1], F[2]}, m[3] = {M[0], M[1], M[2]};
    for (int e = P.uptr[q]; e < P.uptr[q + 1]; e++) {
        const int row = P.uent[e];
        if (row < P.ns) {
            for (int c = 0; c < 3; c++) f[c] -= P.f[3 * (int64_t)row + c];
        } else {
            const int o = row - P.ns;
            const int64_t i = 3 * (int64_t)(o / P.nk);
            for (int c = 0; c < 3; c++) {
                f[c] += P.H[o] * P.f[i + c];
                m[c] += P.HR[o] * P.m[i + c];
            }
        }
    }
    for (int c = 0; c < 3; c++) { F[c] = f[c]; M[c] = m[c]; }
}

// penalty_dt: time step 2 / sqrt(k (1 / m_s + sum_j H_j^2 / m_j)) of spring i; a node without mass adds nothing.
FEX_HD inline void penalty_dt(const PenaltyArrays& P, const double* mass, int i) {
    const int64_t o = (int64_t)P.nk * i;
    const int n = P.len ? P.len[i] : P.nk;
    const double ms = mass[P.sec[i]];
    double h = 0.;
    for (int j = 0; j < n; j++) {
        const double m = mass[P.seg[o + j]], H = P.H[o + j];
        h += H * H * (m > 0. ? 1. / m : 0.);
    }
    const double lam = P.k * ((ms > 0. ? 1. / ms : 0.) + h);
    P.dte[i] = 2. / sqrt(lam > 1e-300 ? lam : 1e-300);
}

}  // namespace fexy
