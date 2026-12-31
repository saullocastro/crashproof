// =======================================================================================
// fex_connector.h: springs and dashpots between two nodes with axes that turn with the first node, one connector per thread,
// written once for the host (OpenMP) and the device (CUDA).
//
// Port of the vectorised torch reference, which holds the theory and the references:
//   crashproof/explicit/connector.py   Connectors.forces, _angles, _moment, _exp, _log
// Part of the line extension (fex_joint_bind.h, crashproof/explicit/fused_joint.py). All arithmetic in fp64.
//
// Flat array conventions as in fex_joint.h; the rows of the nodal forces are fe, me (ne, 2, 3): first node, second node.
// =======================================================================================
#pragma once
#include "fex_joint.h"

namespace fexl {

// ConnParams: settings of a block. kind: 0 no rotational components, 1 Cardan angles, 2 rotation vector.
struct ConnParams {
    int ne, kind;
    double k[6], c[6];
};
// ConnArrays: node arrays, tables and state of a block.
struct ConnArrays {
    const double *X0, *u, *w;
    double *fint, *mint;
    const int32_t *conn, *nlist, *nptr, *nadj;
    int nb;
    const double* s0;
    double *E, *Eb, *d, *phi, *f, *m, *mv, *eint, *ese, *fe, *me;
};

// rot_exp: rotation matrix R of the rotation vector t.
// Notes: Rodrigues formula, a series below 1e-4 rad.
// References:
//   connector.py, _exp (torch reference).
FEX_HD inline void rot_exp(const double* t, double* R) {
    const double p2 = dot3(t, t), p = sqrt(p2);
    const bool small = p2 < 1e-8;
    const double c1 = small ? 1. - p2 / 6. + p2 * p2 / 120. : sin(p) / p;
    const double c2 = small ? 0.5 - p2 / 24. + p2 * p2 / 720. : (1. - cos(p)) / p2;
    const double S[9] = {0., -t[2], t[1], t[2], 0., -t[0], -t[1], t[0], 0.};
    double S2[9];
    mat3(S, S, false, S2);
    for (int i = 0; i < 9; i++) R[i] = (i % 4 == 0 ? 1. : 0.) + c1 * S[i] + c2 * S2[i];
}

// rot_log: rotation vector v of the rotation matrix Q, of length at most pi.
// Notes: by the quaternion, from its largest component: exact to round-off also close to pi.
// References:
//   connector.py, _log (torch reference).
FEX_HD inline void rot_log(const double* Q, double* v) {
    const double tr = Q[0] + Q[4] + Q[8], d[4] = {Q[0], Q[4], Q[8], tr};
    const double a = Q[7] - Q[5], b = Q[2] - Q[6], c = Q[3] - Q[1], xy = Q[1] + Q[3], xz = Q[2] + Q[6], yz = Q[5] + Q[7];
    int k = 0;
    for (int i = 1; i < 4; i++) if (d[i] > d[k]) k = i;
    double q[4];
    if (k == 0) { q[0] = 1. + 2. * d[0] - tr; q[1] = xy; q[2] = xz; q[3] = a; }
    else if (k == 1) { q[0] = xy; q[1] = 1. + 2. * d[1] - tr; q[2] = yz; q[3] = b; }
    else if (k == 2) { q[0] = xz; q[1] = yz; q[2] = 1. + 2. * d[2] - tr; q[3] = c; }
    else { q[0] = a; q[1] = b; q[2] = c; q[3] = 1. + tr; }
    const double n = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]), g = (q[3] < 0. ? -1. : 1.) / n;
    for (int i = 0; i < 4; i++) q[i] = q[i] * g;
    const double s = sqrt(dot3(q, q)), f = s < 1e-8 ? 2. / q[3] : 2. * atan2(s, q[3]) / s;
    for (int i = 0; i < 3; i++) v[i] = q[i] * f;
}

// connector_angles: rotational components p of Q, continued from their last values old.
// Notes: whole turns are added so that the components do not jump.
// References:
//   connector.py, Connectors._angles (torch reference).
FEX_HD inline void connector_angles(int kind, const double* Q, const double* old, double* p) {
    const double turn = 2. * M_PI;
    if (kind == 1) {
        p[0] = atan2(-Q[5], Q[8]); p[1] = asin(fexv::dmin(fexv::dmax(Q[2], -1.), 1.)); p[2] = atan2(-Q[1], Q[0]);
        for (int i = 0; i < 3; i++) p[i] = p[i] + turn * rint((old[i] - p[i]) / turn);
        return;
    }
    rot_log(Q, p);
    const double a = sqrt(dot3(p, p)), o = fexv::dmax(sqrt(dot3(old, old)), 1e-9);
    double d[3];
    for (int i = 0; i < 3; i++) d[i] = a < 1e-9 ? old[i] / o : p[i] / a;
    const double n = rint((dot3(old, d) - a) / turn);
    for (int i = 0; i < 3; i++) p[i] = p[i] + turn * n * d[i];
}

// connector_moment: moment vector M in the axes of the connector from the moments m of the components at the angles p.
// Notes: see the notes of the torch class.
// References:
//   connector.py, Connectors._moment (torch reference).
FEX_HD inline void connector_moment(int kind, const double* p, const double* m, double* M) {
    if (kind == 1) {
        const double ca = cos(p[0]), sa = sin(p[0]), q = (m[2] - sin(p[1]) * m[0]) / cos(p[1]);
        M[0] = m[0]; M[1] = ca * m[1] - sa * q; M[2] = sa * m[1] + ca * q;
        return;
    }
    const double a2 = dot3(p, p), h = 0.5 * sqrt(a2);
    const double g = a2 < 1e-4 ? 1. / 12. + a2 / 720. + a2 * a2 / 30240. : (1. - h * cos(h) / sin(h)) / a2;
    double x[3], y[3];
    cross(p, m, x);
    cross(p, x, y);
    for (int i = 0; i < 3; i++) M[i] = m[i] - 0.5 * x[i] + g * y[i];
}

// connector_element: axes, relative motion, forces and energies of one connector over the increment dt.
// Notes:
//   dt <= 1e-200 (cycle 0 of the solver): the axes stay and the rates are zero. The state is updated in place.
// References:
//   connector.py, Connectors.forces (torch reference).
FEX_HD inline void connector_element(const ConnParams& P, const ConnArrays& S, int e, double dt) {
    const int a = S.conn[2 * e], b = S.conn[2 * e + 1];
    const bool on = dt > 1e-200;
    double *E = S.E + 9 * e, *Eb = S.Eb + 9 * e, *u = S.d + 3 * e, *f = S.f + 3 * e, *phi = S.phi + 3 * e;
    double E0[9], t[3], R[9], En[9], d[3], un[3], F[3], M[3] = {0., 0., 0.}, h[3], w = 0., ese = 0.;
    for (int i = 0; i < 9; i++) En[i] = E0[i] = E[i];
    // rows of E are the axes: E R^T, by the rows of R
    auto turn = [&](const double* A, int n, double* B) {
        for (int i = 0; i < 3; i++) t[i] = S.w[3 * n + i] * dt;
        rot_exp(t, R);
        for (int i = 0; i < 3; i++) mv3(R, A + 3 * i, false, B + 3 * i);
    };
    if (on) turn(E0, a, En);
    for (int i = 0; i < 3; i++) d[i] = (S.X0[3 * b + i] - S.X0[3 * a + i]) + (S.u[3 * b + i] - S.u[3 * a + i]);
    mv3(En, d, false, un);
    for (int i = 0; i < 3; i++) {
        un[i] = un[i] - S.s0[3 * e + i];
        const double fn = P.k[i] * un[i] + (on ? P.c[i] * ((un[i] - u[i]) / dt) : 0.);
        w = w + 0.5 * (fn + f[i]) * (un[i] - u[i]);
        ese = ese + 0.5 * P.k[i] * un[i] * un[i];
        u[i] = un[i]; f[i] = fn;
    }
    mv3(En, f, true, F);
    if (P.kind) {
        double B0[9], Q[9], p[3], m[3], mv[3], dw[3];
        for (int i = 0; i < 9; i++) B0[i] = Eb[i];
        if (on) turn(B0, b, Eb);
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) Q[3 * i + j] = dot3(En + 3 * i, Eb + 3 * j);
        connector_angles(P.kind, Q, phi, p);
        for (int i = 0; i < 3; i++) {
            m[i] = P.k[3 + i] * p[i] + (on ? P.c[3 + i] * ((p[i] - phi[i]) / dt) : 0.);
            ese = ese + 0.5 * P.k[3 + i] * p[i] * p[i];
            dw[i] = (S.w[3 * b + i] - S.w[3 * a + i]) * dt;
        }
        connector_moment(P.kind, p, m, mv);
        mv3(En, mv, true, M);
        double* mo = S.mv + 3 * e;
        for (int i = 0; i < 3; i++) {
            if (on) w = w + 0.5 * (mv[i] + mo[i]) * (0.5 * (dot3(En + 3 * i, dw) + dot3(E0 + 3 * i, dw)));
            mo[i] = mv[i]; phi[i] = p[i]; S.m[3 * e + i] = m[i];
        }
    }
    for (int i = 0; i < 9; i++) E[i] = En[i];
    S.eint[e] = S.eint[e] + w;
    S.ese[e] = ese;
    cross(d, F, h);
    for (int i = 0; i < 3; i++) {
        S.fe[6 * e + i] = -F[i]; S.fe[6 * e + 3 + i] = F[i];
        S.me[6 * e + i] = -(M[i] + h[i]); S.me[6 * e + 3 + i] = M[i];
    }
}

}  // namespace fexl
