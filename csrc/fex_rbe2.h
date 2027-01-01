// =======================================================================================
// fex_rbe2.h: rigid elements (RBE2, kinematic couplings) of the general explicit solver as device code shared by the CPU and CUDA
// builds of the rigid extension (fex_rigid_cpu.cpp, fex_rigid_cuda.cpp). All elements of a group run in one call.
//
// Port of the vectorised torch reference, which holds the theory and the references:
//   crashproof/explicit/rbe.py   RBE2.update_velocity, _collect, update_acceleration, _spread, follow_acceleration, reactions
//
// A node belongs to one element of a group only, as dependent or as independent node (fused_rbe2.py refuses others), so the elements
// do not depend on each other. The sums run over the dependent nodes of an element in their order (CPU) or as a block reduction in a
// fixed order (CUDA), so they do not depend on the number of threads. No atomic operations.
// The nodal arrays are those of the couplings (Rbe3Nodes of fex_rbe3.h).
// =======================================================================================
#pragma once
#include "fex_rbe3.h"

namespace fexk {

// Rbe2Arrays: tables, constants and state of a group of rigid elements.
struct Rbe2Arrays {
    int nc, ne;               // elements, dependent nodes of all elements
    const int32_t* ptr;       // (nc + 1) first dependent node of each element
    const int32_t* nodes;     // (ne) dependent nodes
    const int32_t* ind;       // (nc) independent nodes
    const int32_t* only;      // (nc) 1: the kinetic energy is that of the translation of the independent node
    const double *Pt, *Pr;    // (nc, 3, 3) projectors of the selected translations and rotations
    const double *M, *I;      // (nc) mass and inertia of the element
    double *F, *A, *R;        // (nc, 6) forces and moments, accelerations, reactions at prescribed components
    double* ke;               // (nc) kinetic energies
    const double *tf, *tm;    // (nn, 3) forces and moments that ties move to the nodes, null: none
    const double* ap;         // (nn, 6) prescribed accelerations, null: none
};

// chord_velocity: (exp(hat th) - 1) r / dt with th = dt w; w x r for dt <= 0.
FEX_HD inline void chord_velocity(const double* w, const double* r, double dt, double* y) {
    if (!(dt > 0.)) { cross3(w, r, y); return; }
    double th[3], p[3], q[3];
    for (int i = 0; i < 3; i++) th[i] = dt * w[i];
    const double f2 = th[0] * th[0] + th[1] * th[1] + th[2] * th[2];
    double c1, c2;
    if (f2 < 1e-8) {
        c1 = 1. - f2 / 6. + f2 * f2 / 120.;
        c2 = .5 - f2 / 24. + f2 * f2 / 720.;
    } else {
        const double f = sqrt(f2);
        c1 = sin(f) / f;
        c2 = (1. - cos(f)) / f2;
    }
    cross3(th, r, p);
    cross3(th, p, q);
    for (int i = 0; i < 3; i++) y[i] = (c1 * p[i] + c2 * q[i]) / dt;
}

// blend: x += P (y - x), the components of x selected by P become those of y.
FEX_HD inline void blend(const double* P, const double* y, double* x) {
    double d[3], q[3];
    for (int i = 0; i < 3; i++) d[i] = y[i] - x[i];
    mul3(P, d, q);
    for (int i = 0; i < 3; i++) x[i] += q[i];
}

// rbe2_velocity_node: half-step velocities of the dependent node e of element c.
FEX_HD inline void rbe2_velocity_node(const Rbe2Arrays& R, const Rbe3Nodes& N, int c, int e, double dt) {
    const int s = R.nodes[e], m = R.ind[c];
    const double *vm = N.v + 3 * (int64_t)m, *wm = N.w + 3 * (int64_t)m;
    double *w = N.w + 3 * (int64_t)s, r[3], y[3];
    arm(N.X0, N.u, s, m, r);
    chord_velocity(wm, r, dt, y);
    for (int i = 0; i < 3; i++) y[i] += vm[i];
    blend(R.Pt + 9 * (int64_t)c, y, N.v + 3 * (int64_t)s);
    blend(R.Pr + 9 * (int64_t)c, wm, w);
    if (!N.rot[s]) for (int i = 0; i < 3; i++) w[i] = 0.;
}

// net_force: force and moment (6) of node n, with those that ties move to it.
FEX_HD inline void net_force(const Rbe2Arrays& R, const Rbe3Nodes& N, int n, double* f) {
    const int64_t q = 3 * (int64_t)n;
    for (int i = 0; i < 3; i++) {
        f[i] = N.fext[q + i] + N.fcont[q + i] - N.fint[q + i] + N.fadd[q + i];
        f[3 + i] = N.mext[q + i] + N.mcont[q + i] - N.mint[q + i];
        if (R.tf) { f[i] += R.tf[q + i]; f[3 + i] += R.tm[q + i]; }
    }
}

// rbe2_force_terms: s (6) += force and moment that the dependent node e of element c gives to the independent node.
FEX_HD inline void rbe2_force_terms(const Rbe2Arrays& R, const Rbe3Nodes& N, int c, int e, double* s) {
    const int n = R.nodes[e];
    double f[6], r[3], p[3], q[3] = {0., 0., 0.}, x[3];
    net_force(R, N, n, f);
    arm(N.X0, N.u, n, R.ind[c], r);
    mul3(R.Pt + 9 * (int64_t)c, f, p);
    if (N.rot[n]) mul3(R.Pr + 9 * (int64_t)c, f + 3, q);
    cross3(r, p, x);
    for (int i = 0; i < 3; i++) { s[i] += p[i]; s[3 + i] += q[i] + x[i]; }
}

// rbe2_body: F, accelerations and reactions of element c from the sums s (6) of its dependent nodes.
FEX_HD inline void rbe2_body(const Rbe2Arrays& R, const Rbe3Nodes& N, int c, const double* s) {
    const int64_t m = R.ind[c];
    double f[6], *F = R.F + 6 * (int64_t)c, *A = R.A + 6 * (int64_t)c, *Q = R.R + 6 * (int64_t)c;
    net_force(R, N, (int)m, f);
    for (int i = 0; i < 6; i++) {
        const double J = i < 3 ? R.M[c] : R.I[c];
        const bool held = N.presc[6 * m + i];
        F[i] = f[i] + s[i];
        A[i] = held ? (R.ap ? R.ap[6 * m + i] : 0.) : J > 0. ? F[i] / J : 0.;
        Q[i] = held ? J * A[i] - F[i] : 0.;
    }
}

// rbe2_take: accelerations of element c that another hook has changed at the independent node; prescribed components stay.
FEX_HD inline void rbe2_take(const Rbe2Arrays& R, const Rbe3Nodes& N, int c) {
    const int64_t m = R.ind[c];
    for (int i = 0; i < 6; i++)
        if (!N.presc[6 * m + i]) R.A[6 * (int64_t)c + i] = (i < 3 ? N.a[3 * m + i] : N.wd[3 * m + i - 3]);
}

// rbe2_master: accelerations of element c to the independent node; returns its kinetic energy at the end of the increment.
FEX_HD inline double rbe2_master(const Rbe2Arrays& R, const Rbe3Nodes& N, int c, double dt) {
    const int64_t m = 3 * (int64_t)R.ind[c];
    double v2 = 0., w2 = 0.;
    for (int i = 0; i < 3; i++) {
        N.a[m + i] = R.A[6 * (int64_t)c + i];
        N.wd[m + i] = R.A[6 * (int64_t)c + 3 + i];
        const double v = N.v[m + i] + .5 * dt * N.a[m + i], w = N.w[m + i] + .5 * dt * N.wd[m + i];
        v2 += v * v;
        w2 += w * w;
    }
    return .5 * R.M[c] * v2 + (R.only[c] ? 0. : .5 * R.I[c] * w2);
}

// rbe2_accel_node: accelerations of the dependent node e of element c; returns the kinetic energy of its free components.
FEX_HD inline double rbe2_accel_node(const Rbe2Arrays& R, const Rbe3Nodes& N, int c, int e, double dt) {
    const int s = R.nodes[e], m = R.ind[c];
    const double *A = R.A + 6 * (int64_t)c, *wm = N.w + 3 * (int64_t)m, *Pt = R.Pt + 9 * (int64_t)c, *Pr = R.Pr + 9 * (int64_t)c;
    double *a = N.a + 3 * (int64_t)s, *wd = N.wd + 3 * (int64_t)s, r[3], x[3], y[3], z[3];
    arm(N.X0, N.u, s, m, r);
    cross3(A + 3, r, x);
    cross3(wm, r, y);
    cross3(wm, y, z);
    for (int i = 0; i < 3; i++) x[i] = A[i] + x[i] + z[i];
    blend(Pt, x, a);
    blend(Pr, A + 3, wd);
    if (!N.rot[s]) for (int i = 0; i < 3; i++) wd[i] = 0.;
    if (R.only[c]) return 0.;
    double v[3], w[3], ke = 0.;
    for (int i = 0; i < 3; i++) {
        v[i] = N.v[3 * (int64_t)s + i] + .5 * dt * a[i];
        w[i] = N.w[3 * (int64_t)s + i] + .5 * dt * wd[i];
    }
    mul3(Pt, v, x);
    mul3(Pr, w, y);
    for (int i = 0; i < 3; i++) {
        const double p = v[i] - x[i], q = N.rot[s] ? w[i] - y[i] : 0.;
        ke += .5 * N.mass[s] * p * p + .5 * N.Ir[s] * q * q;
    }
    return ke;
}

// rbe2_react: reactions of element c at the independent node.
FEX_HD inline void rbe2_react(const Rbe2Arrays& R, const Rbe3Nodes& N, int c) {
    const int64_t m = 3 * (int64_t)R.ind[c];
    for (int i = 0; i < 3; i++) { N.rf[m + i] = R.R[6 * (int64_t)c + i]; N.rm[m + i] = R.R[6 * (int64_t)c + 3 + i]; }
}

}  // namespace fexk
