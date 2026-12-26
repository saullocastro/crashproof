// =======================================================================================
// fex_cohcon.h: cohesive interface between two shell or solid surfaces of the general explicit solver
// (CohesiveContact), one pair (secondary node, main segment) per thread, written once for the host (OpenMP) and the
// device (CUDA).
//
// Contents: axes of a segment (quad_axes), rotation of an offset arm (rotate_arm), kinematics and force rows of a pair
// (cc_frame, cc_rows), forces of a pair with the traction-separation law and the release (cc_pair), the node gathers
// (cc_gather, cc_gather_m), the row sums of the time step (cc_sums, cc_lam, cc_lam_r) and the time step (cc_dt).
//
// Each routine is a port of the vectorised torch reference crashproof/explicit/cohesive_contact.py, which holds the
// theory in the Notes of CohesiveContact. The law (coh_law) and the forces from the rotation of the axes
// (coh_frame_forces) are those of Cohesive8 in fex_solid.h. Part of the line extension (fex_joint_bind.h,
// crashproof/explicit/fused_joint.py). All arithmetic in fp64.
//
// Flat array conventions as in fex_joint.h. The rows of a pair e are its Lf nodes tab[e] (secondary node, four main
// nodes, with normals also the 4 K nodes of the secondary and the 16 Km nodes of the main segments around them) and, for
// the rotations, the Ls + Lm nodes rtab[e] with the weights rw[e].
// =======================================================================================
#pragma once
#include "fex_line.h"

namespace fexl {

// Settings: ne pairs; Lf, Ls, Lr = Ls + Lm rows of a pair; K, Km segments around a node; normals: the arms follow the axes of
// these segments (offset = 'normals'); frame: frame_terms; kmax largest stiffness of the law
struct CcParams {
    int ne, Lf, Ls, Lr, K, Km, normals, frame;
    double kmax;
    fexv::CohParams law;
};

struct CcArrays {
    const double *X0, *u, *w, *mass, *Ir, *lam;
    double *fint, *mint;
    const int32_t *tab, *nlist, *nptr, *nadj, *rtab, *rlist, *rptr, *radj;
    int nb, nr;
    const double *H, *area, *cref, *rw, *wk, *q, *wm, *qm;
    double *ps, *pm, *delta, *trac, *kappa, *D, *eint, *ese;
    bool *failed, *active, *bond;
    double *fe, *mom, *lamt, *lamr, *dte;
};

// Kinematics of a pair: main nodes P, axes R (rows) of their segment, arm vector v from the interpolated main point to
// the secondary point
struct CcFrame {
    double P[4][3], R[9], v[3];
};

// cc_x: current position of node n.
// Notes: X0 + u, or X0 alone without u.
// References: none (elementary algebra).
FEX_HD inline void cc_x(const CcArrays& S, int n, double* x) {
    for (int i = 0; i < 3; i++) x[i] = S.u ? S.X0[3 * n + i] + S.u[3 * n + i] : S.X0[3 * n + i];
}

// quad_axes: rows e1, e2, e3 of the axes of the segment P (4, 3).
// Notes: e3 along the vector product of the diagonals, e1 along the projection of P1 + P2 - P0 - P3, e2 = e3 x e1.
// References:
//   cohesive_contact.py, _axes (torch reference).
FEX_HD inline void quad_axes(const double P[4][3], double* R) {
    double a[3], b[3], c[3], e1[3];
    for (int i = 0; i < 3; i++) {
        a[i] = P[2][i] - P[0][i];
        b[i] = P[3][i] - P[1][i];
        c[i] = P[1][i] + P[2][i] - P[0][i] - P[3][i];
    }
    cross(a, b, R + 6);
    const double n3 = norm3(R + 6);
    for (int i = 0; i < 3; i++) R[6 + i] = R[6 + i] / n3;
    const double an = dot3(c, R + 6);
    for (int i = 0; i < 3; i++) e1[i] = c[i] - an * R[6 + i];
    const double n1 = norm3(e1);
    for (int i = 0; i < 3; i++) R[i] = e1[i] / n1;
    cross(R + 6, R, R + 3);
}

// rotate_arm: turn the vector p by the rotation vector th, in place.
// Notes: Rodrigues' formula, with series of its factors below |th| = 1e-4.
// References:
//   cohesive_contact.py, _rotate (torch reference).
FEX_HD inline void rotate_arm(double* p, const double* th) {
    const double t2 = dot3(th, th);
    const bool small = t2 < 1e-8;
    const double t = small ? 1. : sqrt(t2);
    const double c1 = small ? 1. - t2 / 6. + t2 * t2 / 120. : sin(t) / t;
    const double c2 = small ? 0.5 - t2 / 24. + t2 * t2 / 720. : (1. - cos(t)) / t2;
    double a[3], b[3];
    cross(th, p, a);
    cross(th, a, b);
    for (int i = 0; i < 3; i++) p[i] = p[i] + c1 * a[i] + c2 * b[i];
}

// cc_arm: segment t (4,) and its arm R^T q in the current axes R of the segment.
// Parameters:
//   t  (4,) nodes;  q  (3,) arm in the axes;  Q, R, a  out: nodes (4, 3), axes, arm in global axes
// Notes: an arm of offset = 'normals' keeps its components in the axes of the segment.
// References:
//   cohesive_contact.py, _normals_grad (torch reference).
FEX_HD inline void cc_arm(const CcArrays& S, const int32_t* t, const double* q, double Q[4][3], double* R, double* a) {
    for (int j = 0; j < 4; j++) cc_x(S, t[j], Q[j]);
    quad_axes(Q, R);
    for (int i = 0; i < 3; i++) a[i] = R[i] * q[0] + R[3 + i] * q[1] + R[6 + i] * q[2];
}

// cc_frame: kinematics of pair e.
// Notes:
//   v = x_s + p_s - sum H_j x_j - p_m; with normals p_s = sum_k w_k R_k^T q_k over the secondary segments and p_m =
//   sum_j H_j sum_k w_jk R_jk^T q_jk over the main segments around each main node.
// References:
//   cohesive_contact.py, CohesiveContact._frame and _normals_grad (torch reference).
FEX_HD inline void cc_frame(const CcParams& P, const CcArrays& S, int e, CcFrame& F) {
    const int32_t* t = S.tab + (int64_t)P.Lf * e;
    const double* H = S.H + 4 * e;
    double xs[3], xc[3] = {0., 0., 0.}, ps[3], pm[3];
    cc_x(S, t[0], xs);
    for (int j = 0; j < 4; j++) {
        cc_x(S, t[1 + j], F.P[j]);
        for (int i = 0; i < 3; i++) xc[i] = xc[i] + H[j] * F.P[j][i];
    }
    quad_axes(F.P, F.R);
    if (P.normals) {
        double Q[4][3], R[9], a[3];
        for (int i = 0; i < 3; i++) ps[i] = pm[i] = 0.;
        for (int k = 0; k < P.K; k++) {
            const int64_t n = (int64_t)P.K * e + k;
            if (S.wk[n] == 0.) continue;
            cc_arm(S, t + 5 + 4 * k, S.q + 3 * n, Q, R, a);
            for (int i = 0; i < 3; i++) ps[i] = ps[i] + S.wk[n] * a[i];
        }
        for (int k = 0; k < 4 * P.Km; k++) {
            const int64_t n = (int64_t)4 * P.Km * e + k;
            const double hw = H[k / P.Km] * S.wm[n];
            if (hw == 0.) continue;
            cc_arm(S, t + 5 + 4 * (P.K + k), S.qm + 3 * n, Q, R, a);
            for (int i = 0; i < 3; i++) pm[i] = pm[i] + hw * a[i];
        }
    } else {
        for (int i = 0; i < 3; i++) { ps[i] = S.ps[3 * e + i]; pm[i] = S.pm[3 * e + i]; }
    }
    for (int i = 0; i < 3; i++) F.v[i] = xs[i] + ps[i] - xc[i] - pm[i];
}

// cc_rows: forces on the Lf nodes of pair e of the traction force tau on its secondary point.
// Parameters:
//   F      kinematics (cc_frame);  tau  (3,) force, global axes;  frame  with the forces from the rotation of the axes
//   f      out, (Lf, 3) rows
// Notes:
//   tau on the secondary node, -H_j tau on the main nodes and the forces of the moment tau x v that turns the axes
//   (coh_frame_forces); with normals also those of the moments w_k p_k x tau of the secondary and H_j w_jk tau x p_jk of
//   the main segments that carry the arms. With tau = R^T e_c the rows are the gradient of the separation c.
// References:
//   cohesive_contact.py, CohesiveContact.forces and _normals_grad (torch reference).
FEX_HD inline void cc_rows(const CcParams& P, const CcArrays& S, int e, const CcFrame& F, const double* tau, bool frame, double* f) {
    const double* H = S.H + 4 * e;
    for (int i = 0; i < 3; i++) f[i] = tau[i];
    for (int j = 0; j < 4; j++) for (int i = 0; i < 3; i++) f[3 + 3 * j + i] = -H[j] * tau[i];
    double m[3], g[4][3];
    if (frame) {
        cross(tau, F.v, m);
        fexv::coh_frame_forces(F.P, F.R, m, g);
        for (int j = 0; j < 4; j++) for (int i = 0; i < 3; i++) f[3 + 3 * j + i] = f[3 + 3 * j + i] + g[j][i];
    }
    if (!P.normals) return;
    const int32_t* t = S.tab + (int64_t)P.Lf * e;
    double Q[4][3], R[9], a[3];
    for (int k = 0; k < P.K + 4 * P.Km; k++) {
        const int c = k - P.K;
        const int64_t n = c < 0 ? (int64_t)P.K * e + k : (int64_t)4 * P.Km * e + c;
        const double w = c < 0 ? S.wk[n] : H[c / P.Km] * S.wm[n];
        double* r = f + 15 + 12 * k;
        if (w == 0.) {
            for (int i = 0; i < 12; i++) r[i] = 0.;
            continue;
        }
        cc_arm(S, t + 5 + 4 * k, (c < 0 ? S.q : S.qm) + 3 * n, Q, R, a);
        if (c < 0) cross(a, tau, m); else cross(tau, a, m);
        for (int i = 0; i < 3; i++) m[i] = w * m[i];
        fexv::coh_frame_forces(Q, R, m, g);
        for (int j = 0; j < 4; j++) for (int i = 0; i < 3; i++) r[3 * j + i] = g[j][i];
    }
}

// cc_pair: state, force rows and release of pair e in one increment.
// Notes:
//   The arms turn with the weighted rotation rates of their nodes over dt. Separation d = R v - c, tractions t of the
//   law, work A (t + t_old) . (d - d_old) / 2, whose normal part is t_n d_n / 2 before and after a change of the sign of d_n.
//   The rows of fe hold the forces of tau = A R^T t, mom the moments p_s x tau and tau x p_m of the two arms. A pair
//   that fails in this increment still gives these forces; its traction and energy are then zero and it is released.
// References:
//   cohesive_contact.py, CohesiveContact.forces and _release (torch reference).
FEX_HD inline void cc_pair(const CcParams& P, const CcArrays& S, int e, double dt) {
    double *ps = S.ps + 3 * e, *pm = S.pm + 3 * e;
    if (P.Lr && S.w && dt > 0.) {
        const int32_t* n = S.rtab + (int64_t)P.Lr * e;
        const double* w = S.rw + (int64_t)P.Lr * e;
        double a[3] = {0., 0., 0.}, b[3] = {0., 0., 0.};
        for (int l = 0; l < P.Lr; l++)
            for (int i = 0; i < 3; i++) (l < P.Ls ? a : b)[i] += w[l] * S.w[3 * n[l] + i];
        for (int i = 0; i < 3; i++) { a[i] = dt * a[i]; b[i] = dt * b[i]; }
        rotate_arm(ps, a);
        rotate_arm(pm, b);
    }
    double *f = S.fe + (int64_t)3 * P.Lf * e, *t0 = S.trac + 3 * e, *d0 = S.delta + 3 * e;
    if (!S.active[e]) {
        for (int i = 0; i < 3 * P.Lf; i++) f[i] = 0.;
        for (int i = 0; i < 3; i++) t0[i] = 0.;
        if (P.Lr) for (int i = 0; i < 6; i++) S.mom[6 * e + i] = 0.;
        return;
    }
    CcFrame F;
    cc_frame(P, S, e, F);
    const double A = S.area[e];
    double d[3], t[3], tau[3];
    for (int c = 0; c < 3; c++) d[c] = dot3(F.R + 3 * c, F.v) - S.cref[3 * e + c];
    bool failed;
    fexv::coh_law(P.law, d, S.kappa[e], S.D[e], t, failed);
    double dW = 0.5 * ((t0[0] + t[0]) * (d[0] - d0[0]) + (t0[1] + t[1]) * (d[1] - d0[1]));
    dW = dW + (d0[2] * d[2] < 0. ? 0.5 * (t[2] * d[2] - t0[2] * d0[2]) : 0.5 * (t0[2] + t[2]) * (d[2] - d0[2]));
    S.eint[e] = S.eint[e] + A * dW;
    S.ese[e] = failed ? 0. : A * 0.5 * dot3(t, d);
    S.failed[e] = failed;
    S.active[e] = !failed;
    for (int i = 0; i < 3; i++) {
        tau[i] = (F.R[i] * t[0] + F.R[3 + i] * t[1] + F.R[6 + i] * t[2]) * A;
        d0[i] = d[i];
        t0[i] = failed ? 0. : t[i];
    }
    cc_rows(P, S, e, F, tau, P.normals || P.frame, f);
    if (P.Lr) {
        cross(ps, tau, S.mom + 6 * e);
        cross(tau, pm, S.mom + 6 * e + 3);
    }
}

// cc_gather: add the force rows of block node j to fint and update its bonded flag.
// Notes:
//   Fixed order of nadj, no atomics. A node is bonded while it is the secondary node or a main node with a weight H other
//   than 0 of an active pair.
// References:
//   cohesive_contact.py, CohesiveContact.forces and _update_bond (torch reference).
FEX_HD inline void cc_gather(const CcParams& P, const CcArrays& S, int j) {
    double* t = S.fint + 3 * S.nlist[j];
    double f[3] = {t[0], t[1], t[2]};
    bool b = false;
    for (int k = S.nptr[j]; k < S.nptr[j + 1]; k++) {
        const int a = S.nadj[k], e = a / P.Lf, l = a % P.Lf;
        for (int i = 0; i < 3; i++) f[i] = f[i] + S.fe[3 * (int64_t)a + i];
        b = b || (S.active[e] && (l == 0 || (l < 5 && S.H[4 * e + l - 1] != 0.)));
    }
    for (int i = 0; i < 3; i++) t[i] = f[i];
    S.bond[S.nlist[j]] = b;
}

// cc_gather_m: add the moments of the arms on node j of the rotation lists to mint.
// Notes: weight of the node times the moment of the arm, in the fixed order of radj.
// References:
//   cohesive_contact.py, CohesiveContact.forces (torch reference).
FEX_HD inline void cc_gather_m(const CcParams& P, const CcArrays& S, int j) {
    double* t = S.mint + 3 * S.rlist[j];
    double f[3] = {t[0], t[1], t[2]};
    for (int k = S.rptr[j]; k < S.rptr[j + 1]; k++) {
        const int a = S.radj[k], e = a / P.Lr, s = a % P.Lr >= P.Ls;
        for (int i = 0; i < 3; i++) f[i] = f[i] + S.rw[a] * S.mom[6 * e + 3 * s + i];
    }
    for (int i = 0; i < 3; i++) t[i] = f[i];
}

// inv_root: 1 / sqrt(m), 0 for m = 0.
// Notes: a node without mass or inertia takes no part in the row sums.
// References:
//   cohesive_contact.py, CohesiveContact._row_sums (torch reference).
FEX_HD inline double inv_root(double m) { return m > 0. ? 1. / sqrt(m) : 0.; }

// cc_sums: row sums of the scaled stiffness of pair e.
// Parameters:
//   f, m  out, the rows of fe (Lf, 3) and mom (2, 3): sum_c |F_c| k r_c, without the root of the mass of the node
//   b     work, (Lf, 3)
// Notes:
//   Gershgorin bound of M^-1/2 K M^-1/2 with K = sum_c k F_c^T B_c, k = kmax A: B_c the gradient of the separation c over
//   the nodes and rotations of the pair, F_c the same without the rotation of the axes when frame_terms is off, and
//   r_c = sum |B_c| M^-1/2. A row of the gradient over the rotations of node n is w_n p x R_c.
// References:
//   cohesive_contact.py, CohesiveContact._row_sums, _sep_jacobian and _normals_jac_closed (torch reference).
FEX_HD inline void cc_sums(const CcParams& P, const CcArrays& S, int e, double* f, double* m) {
    const int32_t *t = S.tab + (int64_t)P.Lf * e, *n = S.rtab + (int64_t)P.Lr * e;
    const double *H = S.H + 4 * e, *w = S.rw + (int64_t)P.Lr * e;
    const int L = P.Lf;
    for (int i = 0; i < 3 * L; i++) f[i] = 0.;
    if (P.Lr) for (int i = 0; i < 6; i++) m[i] = 0.;
    if (!S.active[e]) return;
    const double k = P.kmax * S.area[e];
    double wr[2] = {0., 0.};
    for (int l = 0; l < P.Lr; l++) wr[l >= P.Ls] += fabs(w[l]) * inv_root(S.Ir[n[l]]);
    CcFrame F;
    cc_frame(P, S, e, F);
    CcParams Q = P;
    Q.normals = 0;                                             // the rows of the pair itself first
    double g[3][15], a[3][2][3], r[3];
    for (int c = 0; c < 3; c++) {
        const double* tau = F.R + 3 * c;
        cc_rows(Q, S, e, F, tau, true, g[c]);
        r[c] = 0.;
        for (int l = 0; l < 5; l++)
            r[c] = r[c] + (fabs(g[c][3 * l]) + fabs(g[c][3 * l + 1]) + fabs(g[c][3 * l + 2])) * inv_root(S.mass[t[l]]);
        for (int q = 0; q < 2 && P.Lr; q++) {
            cross((q ? S.pm : S.ps) + 3 * e, tau, a[c][q]);
            r[c] = r[c] + (fabs(a[c][q][0]) + fabs(a[c][q][1]) + fabs(a[c][q][2])) * wr[q];
        }
    }
    // the segments that carry the arms: first r, then their rows, which need it
    for (int pass = 0; pass < 2 && P.normals; pass++)
        for (int s = 0; s < P.K + 4 * P.Km; s++) {
            const int i0 = s - P.K;
            const int64_t z = i0 < 0 ? (int64_t)P.K * e + s : (int64_t)4 * P.Km * e + i0;
            const double ws = i0 < 0 ? S.wk[z] : H[i0 / P.Km] * S.wm[z];
            if (ws == 0.) continue;
            double X[4][3], R[9], p[3], mo[3], h[4][3];
            cc_arm(S, t + 5 + 4 * s, (i0 < 0 ? S.q : S.qm) + 3 * z, X, R, p);
            for (int c = 0; c < 3; c++) {
                cross(p, F.R + 3 * c, mo);
                for (int i = 0; i < 3; i++) mo[i] = ws * mo[i];
                fexv::coh_frame_forces(X, R, mo, h);
                for (int j = 0; j < 4; j++) {
                    if (pass == 0) r[c] = r[c] + (fabs(h[j][0]) + fabs(h[j][1]) + fabs(h[j][2])) * inv_root(S.mass[t[5 + 4 * s + j]]);
                    else for (int i = 0; i < 3; i++) f[15 + 12 * s + 3 * j + i] += fabs(h[j][i]) * (k * r[c]);
                }
            }
        }
    for (int c = 0; c < 3; c++) {
        const double kr = k * r[c], *tau = F.R + 3 * c;
        for (int l = 0; l < 5; l++)
            for (int i = 0; i < 3; i++) f[3 * l + i] += (P.normals || P.frame || !l ? fabs(g[c][3 * l + i]) : fabs(H[l - 1] * tau[i])) * kr;
        for (int q = 0; q < 2 && P.Lr; q++) for (int i = 0; i < 3; i++) m[3 * q + i] += fabs(a[c][q][i]) * kr;
    }
}

// cc_lam: largest row sum lamt over the three translations of block node j.
// Notes: sums in the fixed order of nadj.
// References:
//   cohesive_contact.py, CohesiveContact._row_sums (torch reference).
FEX_HD inline void cc_lam(const CcArrays& S, int j) {
    double f[3] = {0., 0., 0.};
    const int n = S.nlist[j];
    const double w = inv_root(S.mass[n]);
    for (int k = S.nptr[j]; k < S.nptr[j + 1]; k++)
        for (int i = 0; i < 3; i++) f[i] = f[i] + S.fe[3 * (int64_t)S.nadj[k] + i] * w;
    S.lamt[n] = fexv::dmax(f[0], fexv::dmax(f[1], f[2]));
}

// cc_lam_r: largest row sum lamr over the three rotations of node j of the rotation lists.
// Notes: sums in the fixed order of radj.
// References:
//   cohesive_contact.py, CohesiveContact._row_sums (torch reference).
FEX_HD inline void cc_lam_r(const CcParams& P, const CcArrays& S, int j) {
    double f[3] = {0., 0., 0.};
    const int n = S.rlist[j];
    const double w = inv_root(S.Ir[n]);
    for (int k = S.rptr[j]; k < S.rptr[j + 1]; k++) {
        const int a = S.radj[k], e = a / P.Lr, s = a % P.Lr >= P.Ls;
        for (int i = 0; i < 3; i++) f[i] = f[i] + fabs(S.rw[a]) * w * S.mom[6 * e + 3 * s + i];
    }
    S.lamr[n] = fexv::dmax(f[0], fexv::dmax(f[1], f[2]));
}

// cc_dt: time step dte of pair e.
// Notes: 2 / sqrt(lam) with the largest row sum plus element bound lam over the nodes of the pair; infinite once released.
// References:
//   cohesive_contact.py, CohesiveContact._dt_pairs (torch reference).
FEX_HD inline void cc_dt(const CcParams& P, const CcArrays& S, int e) {
    double q = 0.;
    if (S.active[e])
        for (int l = 0; l < P.Lf + P.Lr; l++) {
            const int n = l < P.Lf ? S.tab[(int64_t)P.Lf * e + l] : S.rtab[(int64_t)P.Lr * e + l - P.Lf];
            const double x = S.lam ? S.lam[n] : 0.;
            q = fexv::dmax(q, fexv::dmax(S.lamt[n] + x, S.lamr[n] + x));
        }
    S.dte[e] = q > 0. ? 2. / sqrt(q) : INFINITY;
}

}  // namespace fexl
