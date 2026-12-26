// =======================================================================================
// fex_joint.h: joints without mass between surfaces of the general explicit solver, one joint per thread,
// written once for the host (OpenMP) and the device (CUDA).
//
// Contents: small dense algebra (solve3, eig3_max), the penalty tie with rupture TiedType2Rupture (tie_element,
// tie_dt), the couplings of the point fasteners Fasteners (coupling_update, coupling_dt), their connectors
// (fastener_law, fastener_element, fastener_dt) and the node gather (gather_joint).
//
// Each routine is a port of the vectorised torch reference, which holds the theory and the references:
//   crashproof/explicit/tied_rupture.py   TiedType2Rupture.forces, stable_dt_current
//   crashproof/explicit/fastener.py       Fasteners.forces, _dt; FastenerLaw, connector_update
// Part of the line extension (fex_line_bind.h, crashproof/explicit/fused_joint.py). All arithmetic in fp64.
//
// Flat array conventions (row-major, C-contiguous): X0, u, v, fint (nn, 3), mass, lam (nn,) node arrays; nlist, nptr,
// nadj: the nodes of the block and the CSR lists of the force rows that act on each, in the order of the index_add_
// calls of the torch block. A state array has one row per joint.
// =======================================================================================
#pragma once
#include "fex_line.h"

namespace fexl {

// ---------------------------------------------------------------------------------------
// small dense algebra
// ---------------------------------------------------------------------------------------
// solve3: solution x of A x = b, A (3, 3).
// Notes: Gauss elimination with partial pivoting, as LAPACK getrf and getrs.
// References:
//   Golub, G. H. and Van Loan, C. F. (2013). Matrix Computations, 4th ed., section 3.4.
FEX_HD inline void solve3(const double* A, const double* b, double* x) {
    double M[3][4];
    for (int i = 0; i < 3; i++) { for (int j = 0; j < 3; j++) M[i][j] = A[3 * i + j]; M[i][3] = b[i]; }
    for (int k = 0; k < 3; k++) {
        int p = k;
        for (int i = k + 1; i < 3; i++) if (fabs(M[i][k]) > fabs(M[p][k])) p = i;
        if (p != k) for (int j = 0; j < 4; j++) { const double t = M[k][j]; M[k][j] = M[p][j]; M[p][j] = t; }
        for (int i = k + 1; i < 3; i++) {
            const double l = M[i][k] / M[k][k];
            for (int j = k + 1; j < 4; j++) M[i][j] = M[i][j] - l * M[k][j];
        }
    }
    x[2] = M[2][3] / M[2][2];
    x[1] = (M[1][3] - M[1][2] * x[2]) / M[1][1];
    x[0] = (M[0][3] - M[0][1] * x[1] - M[0][2] * x[2]) / M[0][0];
}

// eig3_max: largest eigenvalue of the symmetric matrix A (3, 3), whose lower triangle is read.
// Notes:
//   Cyclic Jacobi rotations until the off-diagonal terms are below 1e-17 of the diagonal, at most 12 sweeps. Double
//   eigenvalues, as those of a symmetric cloud of nodes, are found to round-off, which a closed form would not do.
// References:
//   Golub, G. H. and Van Loan, C. F. (2013). Matrix Computations, 4th ed., section 8.5.
FEX_HD inline double eig3_max(const double* A) {
    double a[3][3];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) a[i][j] = i >= j ? A[3 * i + j] : A[3 * j + i];
    for (int s = 0; s < 12; s++) {
        const double off = fabs(a[1][0]) + fabs(a[2][0]) + fabs(a[2][1]);
        if (!(off > 1e-17 * (fabs(a[0][0]) + fabs(a[1][1]) + fabs(a[2][2])))) break;
        for (int p = 0; p < 2; p++)
            for (int q = p + 1; q < 3; q++) {
                if (a[p][q] == 0.) continue;
                const double th = (a[q][q] - a[p][p]) / (2. * a[p][q]);
                const double t = (th >= 0. ? 1. : -1.) / (fabs(th) + sqrt(th * th + 1.)), c = 1. / sqrt(t * t + 1.), n = t * c;
                const int r = 3 - p - q;
                const double x = a[p][q], arp = a[r][p], arq = a[r][q];
                a[p][p] = a[p][p] - t * x;
                a[q][q] = a[q][q] + t * x;
                a[p][q] = a[q][p] = 0.;
                a[r][p] = a[p][r] = c * arp - n * arq;
                a[r][q] = a[q][r] = n * arp + c * arq;
            }
    }
    return fexv::dmax(a[0][0], fexv::dmax(a[1][1], a[2][2]));
}

// gather_joint: add s times the force rows fe (., 3) acting on block node j to fint.
// Notes: fixed order of nadj, no atomics.
// References:
//   determinism.py, index_add (torch reference).
FEX_HD inline void gather_joint(const int32_t* nlist, const int32_t* nptr, const int32_t* nadj, const double* fe, double s,
                                double* fint, int j) {
    for (int i = 0; i < 3; i++) {
        double* t = fint + 3 * nlist[j] + i;
        double f = *t;
        for (int k = nptr[j]; k < nptr[j + 1]; k++) f = f + s * fe[3 * nadj[k] + i];
        *t = f;
    }
}

// ---------------------------------------------------------------------------------------
// tie with rupture (TiedType2Rupture)
// ---------------------------------------------------------------------------------------
// n[3], o[3]: number of points and offset in tab of the curves sn, st, sr (n 0: no curve): abscissae, then ordinates
struct TieParams {
    int ns, rupt, isym, ifiltr, n[3], o[3];
    double dn_max, dt_max, alpha, ss, sr, sd;
};
// sec (ns,), seg (ns, 4); H (ns, 4) weights; A area; k stiffness; d0 (ns, 3) offset; side sign of the offset or 0;
// f, delta (ns, 3), dn, dtg, sig_n, sig_t, sig_eq, eint, active, t_fail, fn_old (ns, 4, 3), fs_old (ns, 3) state;
// fe (ns, 5, 3) rows of the secondary node and the four main nodes; dte (ns,)
struct TieArrays {
    const int32_t *sec, *seg, *nlist, *nptr, *nadj;
    int nb;
    const double *H, *A, *k, *d0, *side, *tab;
    double *f, *delta, *dn, *dtg, *sig_n, *sig_t, *sig_eq, *eint;
    bool* active;
    double *t_fail, *fn_old, *fs_old, *fe, *dte;
    const double *X0, *u, *v, *mass;
    double* fint;
};

// tie_curve: value at x of the curve q, constant beyond its ends.
// Notes: linear between the points; one point: a constant.
// References:
//   tied_rupture.py, _interp (torch reference).
FEX_HD inline double tie_curve(const TieParams& P, const double* tab, int q, double x) {
    const int n = P.n[q];
    const double *xs = tab + P.o[q], *ys = xs + n;
    if (n == 1) return ys[0];
    const double v = fexv::dmin(fexv::dmax(x, xs[0]), xs[n - 1]);
    int i = 0;
    while (i < n && xs[i] <= v) i++;
    i = i < 1 ? 1 : (i > n - 1 ? n - 1 : i);
    const double d = xs[i] - xs[i - 1];
    return ys[i - 1] + (v - xs[i - 1]) / (d > 0. ? d : 1.) * (ys[i] - ys[i - 1]);
}

// tie_element: force of one tie, its limits and its rupture.
// Parameters:
//   dt, t1  increment and time at its end
// Notes:
//   Trial force f - k d(delta), split along the normal of the main segment; each part is scaled by
//   min(smax^2 / s^2, 1). A tie that meets the criterion carries no force from this increment on. The work of the forces
//   on the nodes is trapezoidal.
// References:
//   tied_rupture.py, TiedType2Rupture.forces (torch reference and the literature).
FEX_HD inline void tie_element(const TieParams& P, const TieArrays& S, int e, double dt, double t1) {
    const int s = 3 * S.sec[e];
    const int32_t* g = S.seg + 4 * e;
    const double* H = S.H + 4 * e;
    double x[4][3], de[3], a[3], b[3], n[3], fr[3], ft[3], f[3];
    for (int j = 0; j < 4; j++) for (int i = 0; i < 3; i++) x[j][i] = S.X0[3 * g[j] + i] + S.u[3 * g[j] + i];
    for (int i = 0; i < 3; i++) {
        const double xm = H[0] * x[0][i] + H[1] * x[1][i] + H[2] * x[2][i] + H[3] * x[3][i];
        de[i] = (S.X0[s + i] + S.u[s + i] - xm) - S.d0[3 * e + i];
        a[i] = x[2][i] - x[0][i];
        b[i] = x[3][i] - x[1][i];
    }
    cross(a, b, n);
    const double ln = fexv::dmax(norm3(n), 1e-300), sd = S.side[e], sg = sd != 0. ? sd : 1.;
    for (int i = 0; i < 3; i++) {
        n[i] = n[i] / ln * sg;
        fr[i] = S.f[3 * e + i] - S.k[e] * (de[i] - S.delta[3 * e + i]);
    }
    const bool act = S.active[e];
    const double A = S.A[e], fn = dot3(fr, n);
    for (int i = 0; i < 3; i++) ft[i] = fr[i] - fn * n[i];
    double sn = fabs(fn) / A, st = norm3(ft) / A;
    if (P.ifiltr) {
        sn = P.alpha * sn + (1. - P.alpha) * S.sig_n[e];
        st = P.alpha * st + (1. - P.alpha) * S.sig_t[e];
    }
    const double seq = sqrt(sn * sn + st * st), dn = dot3(de, n), dna = sd != 0. ? dn : fabs(dn);
    double t[3];
    for (int i = 0; i < 3; i++) t[i] = de[i] - dn * n[i];
    const double dtg = norm3(t), dr = P.isym ? fexv::dmax(dna, 0.) : fabs(dna);
    double fs = P.ss;
    if (P.n[2] > 0 && dt > 0.) fs = fs * tie_curve(P, S.tab, 2, fabs(seq - S.sig_eq[e]) / dt / P.sr);
    const double mn = fs * tie_curve(P, S.tab, 0, dr / P.sd), mt = fs * tie_curve(P, S.tab, 1, dtg / P.sd);
    double cn = fexv::dmin(mn * mn / fexv::dmax(sn * sn, 1e-20), 1.), ct = fexv::dmin(mt * mt / fexv::dmax(st * st, 1e-20), 1.);
    if (P.isym && fn > 0.) cn = 1.;                       // compression is not limited
    const double r = dr / P.dn_max, q = dtg / P.dt_max;
    const bool crit = P.rupt == 1 ? r * r + q * q >= 1. : (dr >= P.dn_max || dtg >= P.dt_max), broke = act && crit;
    for (int i = 0; i < 3; i++) f[i] = act && !broke ? cn * fn * n[i] + ct * ft[i] : 0.;
    if (broke) S.t_fail[e] = t1;
    S.active[e] = act && !broke;
    const double gn = dot3(f, n);
    for (int i = 0; i < 3; i++) t[i] = f[i] - gn * n[i];
    S.sig_n[e] = fabs(gn) / A;
    S.sig_t[e] = norm3(t) / A;
    S.sig_eq[e] = seq;
    S.dn[e] = dn;
    S.dtg[e] = dtg;
    double* fe = S.fe + 15 * e;
    double ws = 0., wm = 0.;
    for (int i = 0; i < 3; i++) {
        S.f[3 * e + i] = f[i];
        S.delta[3 * e + i] = de[i];
        fe[i] = -f[i];
        if (dt > 0.) ws = ws + (f[i] + S.fs_old[3 * e + i]) * (S.v[s + i] * dt);
        S.fs_old[3 * e + i] = f[i];
        for (int j = 0; j < 4; j++) {
            const double F = -H[j] * f[i];
            if (dt > 0.) wm = wm + (F + S.fn_old[12 * e + 3 * j + i]) * (S.v[3 * g[j] + i] * dt);
            S.fn_old[12 * e + 3 * j + i] = F;
            fe[3 + 3 * j + i] = -F;
        }
    }
    if (dt > 0.) S.eint[e] = S.eint[e] - (0.5 * ws + 0.5 * wm);
}

// tie_dt: time step 2 / sqrt(k (1 / m_s + sum_j H_j^2 / m_j)) of one tie, infinite once it is broken.
// Notes: a node without mass adds nothing.
// References:
//   tied_rupture.py, TiedType2Rupture.stable_dt_current (torch reference).
FEX_HD inline void tie_dt(const TieArrays& S, int e) {
    const double ms = S.mass[S.sec[e]];
    double c = ms > 0. ? 1. / ms : 0., h = 0.;
    for (int j = 0; j < 4; j++) {
        const double m = S.mass[S.seg[4 * e + j]], H = S.H[4 * e + j];
        h = h + H * H * (m > 0. ? 1. / m : 0.);
    }
    const double lam = S.k[e] * (c + h);
    S.dte[e] = S.active[e] && lam > 0. ? 2. / sqrt(fexv::dmax(lam, 1e-300)) : (double)INFINITY;
}

// ---------------------------------------------------------------------------------------
// point fasteners (Fasteners)
// ---------------------------------------------------------------------------------------
// evo: 0 linear, 1 exponential, 2 energy, 3 none. mot[6]: how often a component is in the equivalent motion;
// aff[6]: 1 for the components that the damage degrades
struct FastParams {
    int nc, nk, ne, evo, removes, fails, pd;
    double k[6], fmax[4], ex[4], du, alpha, G, mot[6], aff[6];
};
// couplings: cn, cw (nc, nk) nodes and weights, rF0 (nc, 3), R (nc, 3, 3), xprev (nc, nk, 3), nconn (nc,), cg (nc, 15): centre,
// fastening point and inertia T, or for the time step: fastening point, translational and rotational compliance, |r_F| and the largest
// element bound. Connectors: ca, cb (ne,), E0 (ne, 3, 3), d0l (ne, 3), the state of Fasteners, Fn (ne, 2, nk, 3) nodal forces, dte
struct FastArrays {
    const int32_t *cn, *ca, *cb, *nlist, *nptr, *nadj;
    int nb;
    const double *cw, *rF0, *nconn, *E0, *d0l;
    double *R, *xprev, *cg, *f, *m, *u, *phi, *d, *crit, *ubar0, *ubar_max, *F0, *eint, *edis, *ese, *t_fail, *Fn, *pd_old, *f3_old, *dte;
    bool *initiated, *active;
    const double *X0, *uu, *v, *mass, *lam, *pd;
    double* fint;
};

// inertia_add: add the term w ((r.r) I - r r) of the point r to T (3, 3).
// Notes: sum over the points of a cloud, then inertia_end.
// References:
//   fastener.py, Fasteners._inertia (torch reference).
FEX_HD inline void inertia_add(double w, const double* r, double* T) {
    const double rr = w * dot3(r, r);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) T[3 * i + j] = T[3 * i + j] + ((i == j ? rr : 0.) - w * r[i] * r[j]);
}
// inertia_end: add 1e-12 of the trace of T to its diagonal.
// Notes: a cloud on a line has no stiffness about it; the small term keeps T regular.
// References:
//   fastener.py, Fasteners._inertia (torch reference).
FEX_HD inline void inertia_end(double* T) {
    const double e = 1e-12 * (T[0] + T[4] + T[8]) + 1e-300;
    T[0] = T[0] + e; T[4] = T[4] + e; T[8] = T[8] + e;
}

// mat3: C = A B, or A^T B with ta, of (3, 3) matrices.
// Notes: C may not alias A or B.
// References: none.
FEX_HD inline void mat3(const double* A, const double* B, bool ta, double* C) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double s = 0.;
            for (int k = 0; k < 3; k++) s = s + (ta ? A[3 * k + i] : A[3 * i + k]) * B[3 * k + j];
            C[3 * i + j] = s;
        }
}
// mv3: y = A x, or A^T x with ta, of a (3, 3) matrix.
// Notes: y may not alias x.
// References: none.
FEX_HD inline void mv3(const double* A, const double* x, bool ta, double* y) {
    for (int i = 0; i < 3; i++) y[i] = ta ? A[i] * x[0] + A[3 + i] * x[1] + A[6 + i] * x[2] : A[3 * i] * x[0] + A[3 * i + 1] * x[1] + A[3 * i + 2] * x[2];
}

// coupling_update: rotation of one coupling over the increment, its centre, fastening point and inertia.
// Notes:
//   Mid-increment spin of the cloud of nodes about its weighted centre and the Hughes-Winget rotation.
// References:
//   fastener.py, Fasteners._update_rotations, _cayley (torch reference and the literature).
FEX_HD inline void coupling_update(const FastParams& P, const FastArrays& S, int c) {
    const int nk = P.nk;
    const int32_t* cn = S.cn + nk * c;
    const double* w = S.cw + nk * c;
    double *xp = S.xprev + 3 * nk * c, *R = S.R + 9 * c, *G = S.cg + 15 * c;
    double b0[3] = {0., 0., 0.}, b1[3] = {0., 0., 0.}, J[9] = {0.}, T[9] = {0.}, mo[3] = {0., 0., 0.}, th[3];
    for (int k = 0; k < nk; k++)
        for (int i = 0; i < 3; i++) {
            b0[i] = b0[i] + w[k] * xp[3 * k + i];
            b1[i] = b1[i] + w[k] * (S.X0[3 * cn[k] + i] + S.uu[3 * cn[k] + i]);
        }
    for (int k = 0; k < nk; k++) {
        double r1[3], dr[3], rc[3], q[3];
        for (int i = 0; i < 3; i++) {
            const double x = S.X0[3 * cn[k] + i] + S.uu[3 * cn[k] + i], r0 = xp[3 * k + i] - b0[i];
            r1[i] = x - b1[i];
            dr[i] = r1[i] - r0;
            rc[i] = r0 + 0.5 * dr[i];
            xp[3 * k + i] = x;
        }
        inertia_add(w[k], rc, J);
        inertia_add(w[k], r1, T);
        cross(rc, dr, q);
        for (int i = 0; i < 3; i++) mo[i] = mo[i] + w[k] * q[i];
    }
    inertia_end(J);
    inertia_end(T);
    solve3(J, mo, th);
    double a[3] = {0.5 * th[0], 0.5 * th[1], 0.5 * th[2]};
    const double A[9] = {0., -a[2], a[1], a[2], 0., -a[0], -a[1], a[0], 0.}, q = 2. / (1. + dot3(a, a));
    double A2[9], D[9], Rn[9], rF[3];
    mat3(A, A, false, A2);
    for (int i = 0; i < 9; i++) D[i] = (i % 4 == 0 ? 1. : 0.) + q * (A[i] + A2[i]);
    mat3(D, R, false, Rn);
    for (int i = 0; i < 9; i++) { R[i] = Rn[i]; G[6 + i] = T[i]; }
    mv3(R, S.rF0 + 3 * c, false, rF);
    for (int i = 0; i < 3; i++) { G[i] = b1[i]; G[3 + i] = b1[i] + rF[i]; }
}

// rotation_vector: rotation vector v of the rotation matrix Q.
// Notes: th / (2 sin th) times the skew part, a series below sin th = 1e-6.
// References:
//   fastener.py, _logm (torch reference).
FEX_HD inline void rotation_vector(const double* Q, double* v) {
    const double c = fexv::dmin(fexv::dmax(0.5 * (Q[0] + Q[4] + Q[8] - 1.), -1.), 1.), th = acos(c), s = sin(th);
    const double fac = s < 1e-6 ? 0.5 + th * th / 12. : th / (2. * s);
    v[0] = (Q[7] - Q[5]) * fac; v[1] = (Q[2] - Q[6]) * fac; v[2] = (Q[3] - Q[1]) * fac;
}

// fastener_law: damage and forces of one connector for the motion q (u, phi) in its axes; forces in F[6].
// Parameters:
//   t1  time at the end of the increment
// Notes:
//   Elastic forces; initiation by the sum of the normal, shear, bending and torsion terms; damage from the largest
//   equivalent motion after it; removal at d = 1 if all components with a stiffness are affected.
// References:
//   fastener.py, FastenerLaw, connector_update (torch reference and the literature).
FEX_HD inline void fastener_law(const FastParams& P, const FastArrays& S, int e, const double* q, double t1, double* F) {
    double fe[6], psi[6];
    for (int i = 0; i < 6; i++) { fe[i] = q[i] * P.k[i]; psi[i] = 0.5 * q[i] * fe[i]; }
    const bool act = S.active[e];
    bool on = act;
    double d = S.d[e];
    if (P.fails) {
        const double d0 = d;
        double ub = 0., pm = 0., c = 0., pa = 0.;
        for (int i = 0; i < 6; i++) { ub = ub + P.mot[i] * q[i] * q[i]; pm = pm + P.mot[i] * psi[i]; pa = pa + psi[i] * P.aff[i]; }
        ub = sqrt(ub);
        if (P.fmax[0] < INFINITY) c = c + pow(fexv::dmax(fe[2], 0.) / P.fmax[0], P.ex[0]);
        if (P.fmax[1] < INFINITY) c = c + pow(hypot(fe[0], fe[1]) / P.fmax[1], P.ex[1]);
        if (P.fmax[2] < INFINITY) c = c + pow(hypot(fe[3], fe[4]) / P.fmax[2], P.ex[2]);
        if (P.fmax[3] < INFINITY) c = c + pow(fabs(fe[5]) / P.fmax[3], P.ex[3]);
        if (act && !S.initiated[e] && c >= 1.) {
            S.ubar0[e] = ub;
            S.F0[e] = 2. * pm / fexv::dmax(ub, 1e-300);
            S.initiated[e] = true;
        }
        const bool ini = S.initiated[e];
        S.crit[e] = ini ? 1. : c;
        if (ini) S.ubar_max[e] = fexv::dmax(S.ubar_max[e], ub);
        if (ini && act) {
            double dn = 1.;
            if (P.evo != 3) {
                const double du = P.evo == 2 ? 2. * P.G / fexv::dmax(S.F0[e], 1e-300) : P.du;
                const double s = du > 0. ? fexv::dmin(fexv::dmax((S.ubar_max[e] - S.ubar0[e]) / du, 0.), 1.) : 1.;
                const double D = P.evo == 1 ? (1. - exp(-P.alpha * s)) / (1. - exp(-P.alpha)) : s;
                dn = 1. - S.ubar0[e] / fexv::dmax(S.ubar_max[e], 1e-300) * (1. - D);
            }
            d = fexv::dmax(d0, fexv::dmin(fexv::dmax(dn, 0.), 1.));
        }
        const bool full = act && d >= 1. - 1e-12;
        if (full) d = 1.;
        const bool failed = full && d0 < 1. && P.removes;
        if (act) S.edis[e] = S.edis[e] + pa * (d - d0);
        if (failed) S.t_fail[e] = t1;
        on = act && !failed;
        S.active[e] = on;
        S.d[e] = d;
    }
    double es = 0.;
    for (int i = 0; i < 6; i++) {
        const double keep = on ? 1. - d * P.aff[i] : 0.;
        F[i] = fe[i] * keep;
        es = es + psi[i] * keep;
        (i < 3 ? S.u + 3 * e : S.phi + 3 * e - 3)[i] = q[i];
        (i < 3 ? S.f + 3 * e : S.m + 3 * e - 3)[i] = F[i];
    }
    S.ese[e] = es;
}

// fastener_element: motion, forces and work of one connector, its forces on the nodes of its two couplings into Fn.
// Parameters:
//   dt, t1  increment and time at its end
// Notes:
//   Axes that turn with the first coupling; the moment (x_b - x_a) x F on the first coupling balances the lever arm.
//   Forces and moments are distributed as those of a bolt pattern. The work is that of the nodal forces, trapezoidal; the
//   adjustment pd of a pretension adds the work of f3.
// References:
//   fastener.py, Fasteners.forces, _distribute (torch reference and the literature).
FEX_HD inline void fastener_element(const FastParams& P, const FastArrays& S, int e, double dt, double t1) {
    const int nk = P.nk, ca = S.ca[e], cb = S.cb[e];
    const double *Ra = S.R + 9 * ca, *Rb = S.R + 9 * cb, *E0 = S.E0 + 9 * e, *Ga = S.cg + 15 * ca, *Gb = S.cg + 15 * cb;
    double E[9], Q[9], dv[3], q[6], v[3], F[6], Fg[3], Mg[3];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) E[3 * i + j] = E0[3 * i] * Ra[3 * j] + E0[3 * i + 1] * Ra[3 * j + 1] + E0[3 * i + 2] * Ra[3 * j + 2];
    for (int i = 0; i < 3; i++) dv[i] = Gb[3 + i] - Ga[3 + i];
    mv3(E, dv, false, q);
    for (int i = 0; i < 3; i++) q[i] = q[i] - S.d0l[3 * e + i];
    mat3(Ra, Rb, true, Q);
    rotation_vector(Q, v);
    mv3(E0, v, false, q + 3);
    if (P.pd) q[2] = q[2] + S.pd[e];
    fastener_law(P, S, e, q, t1, F);
    mv3(E, F, true, Fg);
    mv3(E, F + 3, true, Mg);
    double w = 0., lev[3];
    cross(dv, Fg, lev);
    for (int s = 0; s < 2; s++) {
        const int c = s ? cb : ca;
        const double *G = s ? Gb : Ga, *cw = S.cw + nk * c;
        const int32_t* cn = S.cn + nk * c;
        double Fs[3], M[3], a[3], om[3];
        for (int i = 0; i < 3; i++) { Fs[i] = s ? -Fg[i] : Fg[i]; a[i] = G[3 + i] - G[i]; }
        cross(a, Fs, M);
        for (int i = 0; i < 3; i++) M[i] = (s ? -Mg[i] : Mg[i] + lev[i]) + M[i];
        solve3(G + 6, M, om);
        for (int k = 0; k < nk; k++) {
            double r[3], t[3], *Fn = S.Fn + 3 * (nk * (2 * e + s) + k);
            for (int i = 0; i < 3; i++) r[i] = S.X0[3 * cn[k] + i] + S.uu[3 * cn[k] + i] - G[i];
            cross(om, r, t);
            for (int i = 0; i < 3; i++) {
                const double f = cw[k] * (Fs[i] + t[i]);
                if (dt > 1e-200) w = w + (f + Fn[i]) * (S.v[3 * cn[k] + i] * dt);
                Fn[i] = f;
            }
        }
    }
    S.eint[e] = S.eint[e] - 0.5 * w;
    if (P.pd) {
        if (S.pd_old[e] == S.pd_old[e]) S.eint[e] = S.eint[e] + 0.5 * (F[2] + S.f3_old[e]) * (S.pd[e] - S.pd_old[e]);  // not in the first call
        S.pd_old[e] = S.pd[e];
        S.f3_old[e] = F[2];
    }
}

// coupling_dt: fastening point, compliances and largest element bound of one coupling into cg (0-2, 3, 4, 5, 6).
// Notes:
//   Compliances sum w^2 / m of a force and, as the largest eigenvalue of T^-1 S T^-1, of a moment. A node without mass makes them
//   infinite. The element bounds lam are left out when lam is null.
// References:
//   fastener.py, Fasteners._compliance, _dt (torch reference).
FEX_HD inline void coupling_dt(const FastParams& P, const FastArrays& S, int c) {
    const int nk = P.nk;
    const int32_t* cn = S.cn + nk * c;
    const double* w = S.cw + nk * c;
    double b[3] = {0., 0., 0.}, T[9] = {0.}, Z[9] = {0.}, ct = 0., le = 0., *G = S.cg + 15 * c;
    for (int k = 0; k < nk; k++) for (int i = 0; i < 3; i++) b[i] = b[i] + w[k] * (S.X0[3 * cn[k] + i] + S.uu[3 * cn[k] + i]);
    for (int k = 0; k < nk; k++) {
        double r[3];
        for (int i = 0; i < 3; i++) r[i] = S.X0[3 * cn[k] + i] + S.uu[3 * cn[k] + i] - b[i];
        const double m = S.mass[cn[k]], q = w[k] > 0. ? (m > 0. ? w[k] * w[k] / fexv::dmax(m, 1e-300) : (double)INFINITY) : 0.;
        ct = ct + q;
        inertia_add(w[k], r, T);
        inertia_add(q < INFINITY ? q : 0., r, Z);
        if (S.lam && w[k] > 0.) le = fexv::dmax(le, S.lam[cn[k]]);
    }
    inertia_end(T);
    inertia_end(Z);
    double lam = INFINITY, rF[3];
    if (ct < INFINITY) {
        double I[9], A[9], B[9];
        for (int j = 0; j < 3; j++) {                      // inverse by columns
            const double y[3] = {j == 0 ? 1. : 0., j == 1 ? 1. : 0., j == 2 ? 1. : 0.};
            double x[3];
            solve3(T, y, x);
            for (int i = 0; i < 3; i++) I[3 * i + j] = x[i];
        }
        mat3(I, Z, false, A);
        mat3(A, I, false, B);
        lam = eig3_max(B);
    }
    mv3(S.R + 9 * c, S.rF0 + 3 * c, false, rF);
    for (int i = 0; i < 3; i++) G[i] = b[i] + rF[i];
    G[3] = ct; G[4] = lam; G[5] = norm3(rF); G[6] = le;
}

// fastener_dt: time step of one connector from the values of coupling_dt, infinite once it has failed.
// Notes: bound of the largest eigenvalue, see Fasteners (Time step).
// References:
//   fastener.py, Fasteners._dt (torch reference).
FEX_HD inline void fastener_dt(const FastParams& P, const FastArrays& S, int e) {
    const double *a = S.cg + 15 * S.ca[e], *b = S.cg + 15 * S.cb[e], na = S.nconn[S.ca[e]], nb = S.nconn[S.cb[e]];
    const double d[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, h = norm3(d);
    const double km = fexv::dmax(P.k[2], P.k[0]), kr = fexv::dmax(P.k[3], P.k[5]);
    double om = km * (na * a[3] + nb * b[3] + a[4] * ((a[5] + h) * (a[5] + h)) + b[4] * (b[5] * b[5])) + kr * (na * a[4] + nb * b[4]);
    if (S.lam) om = om + fexv::dmax(a[6], b[6]);
    S.dte[e] = S.active[e] && om > 0. ? 2. / sqrt(fexv::dmax(om, 1e-300)) : (double)INFINITY;
}

}  // namespace fexl
