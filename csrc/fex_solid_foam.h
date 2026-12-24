// =======================================================================================
// fex_solid_foam.h: foams and honeycombs of the solid blocks (SolidMat type 4 TabulatedFoam, 5
// Honeycomb), included by fex_solid.h; used only by the instances FO = true of hex_element and
// tet_element, so the kernels of the other materials do not contain this code.
//
// Port of the torch reference (theory and references in its docstrings):
//   crashproof/explicit/foam.py  CurveTable, TabulatedFoam.update, Honeycomb.update, _small_increment
// All settings are in the table array tab of the block (host order of fused_solid._foam_buffer):
//   curve table at o: nr, nx, x (nx), r (nr), y (nr nx, one row per rate)
//   type 4: 0 iflag 1 shape 2 hys 3 fcut (not read, the filter coefficient is alpha) 4 strain 'small'
//           5 E0 6 Emax 7 eps_ref 8 a 9 y_ref 10 nu, offsets 11 load 12 unload (-1: none) 13 static
//   type 5: 0-5 moduli 6-11 scale 12-17 eps_max 18-19 iflag 20 small_strain 21 strain 'small'
//           22-27 offsets of the curves (-1: none) 28 offset of the axes A (ne, 3, 3) (-1: element axes)
// =======================================================================================
#pragma once

namespace fexv {

FEX_HD inline void tensor_of(const double* s, double* T);
FEX_HD inline void rotate_t(const double* Q, const double* T, double* out);

// CurveTable._lin: segment (index of its upper end) and weight of x, extended linearly at the ends
FEX_HD inline int seg_lin(const double* xg, int n, double x, double& w) {
    int i = 0;
    while (i < n && xg[i] < x) i++;
    i = i < 1 ? 1 : (i > n - 1 ? n - 1 : i);
    w = (x - xg[i - 1]) / (xg[i] - xg[i - 1]);
    return i;
}
// CurveTable.__call__
FEX_HD inline double curve_table(const double* t, double x, double r) {
    const int nr = (int)t[0], nx = (int)t[1];
    const double *xg = t + 2, *rg = xg + nx, *y = rg + nr;
    double w, u;
    const int i = seg_lin(xg, nx, x, w);
    if (nr == 1) return y[i - 1] * (1. - w) + y[i] * w;
    const int j = seg_lin(rg, nr, r, u);
    const double *y0 = y + (j - 1) * nx, *y1 = y + j * nx;
    return (y0[i - 1] * (1. - w) + y0[i] * w) * (1. - u) + (y1[i - 1] * (1. - w) + y1[i] * w) * u;
}

FEX_HD inline double norm_strain6(const double* e) {
    double s = 0.;
    for (int i = 0; i < 6; i++) s += e[i] * e[i] * (i < 3 ? 1. : 0.5);
    return sqrt(s);
}
FEX_HD inline double norm_stress6(const double* s) {
    return sqrt((s[0] * s[0] + s[1] * s[1] + s[2] * s[2]) + 2. * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]));
}

// _small_increment: sym(H U) with U = 1 + eps + d / 2, 8 fixed-point iterations; d replaced
FEX_HD inline void small_increment(double* d, const double* eps) {
    const double h[6] = {d[0], d[1], d[2], 0.5 * d[3], 0.5 * d[4], 0.5 * d[5]};
    const double e[6] = {eps[0], eps[1], eps[2], 0.5 * eps[3], 0.5 * eps[4], 0.5 * eps[5]};
    double Ht[9], U0[9], D[9];
    tensor_of(h, Ht);
    tensor_of(e, U0);
    for (int k = 0; k < 9; k += 4) U0[k] = U0[k] + 1.;
    for (int k = 0; k < 9; k++) D[k] = Ht[k];
    for (int it = 0; it < 8; it++) {
        double U[9], P[9];
        for (int k = 0; k < 9; k++) U[k] = U0[k] + 0.5 * D[k];
        matmul3(Ht, U, P);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) D[3 * i + j] = 0.5 * (P[3 * i + j] + P[3 * j + i]);
    }
    d[0] = D[0]; d[1] = D[4]; d[2] = D[8];
    d[3] = D[1] + D[3]; d[4] = D[5] + D[7]; d[5] = D[2] + D[6];
}

// TabulatedFoam._dir: isotropic stiffness of unit modulus times the strain
FEX_HD inline void foam_dir(double nu, const double* e, double* s) {
    const double a1 = (1. - nu) / ((1. + nu) * (1. - 2. * nu)), a2 = a1 * nu / (1. - nu), g = 0.5 / (1. + nu);
    const double tr = e[0] + e[1] + e[2];
    for (int i = 0; i < 3; i++) s[i] = (a1 - a2) * e[i] + a2 * tr;
    for (int i = 3; i < 6; i++) s[i] = g * e[i];
}

// TabulatedFoam.update (15 state variables)
FEX_HD inline void foam_update(const double* t, const double* d0, const double* so, const double* sv, double dt,
                               double alpha, double* sig, double* sv1) {
    const int iflag = (int)t[0];
    const double Em = t[6], er = t[7], nu = t[10];
    const int ou = (int)t[12];
    double d[6], eps[6], S[6];
    for (int i = 0; i < 6; i++) d[i] = d0[i];
    if (t[4] != 0.) small_increment(d, sv);
    for (int i = 0; i < 6; i++) eps[i] = sv[i] + d[i];
    const double et = norm_strain6(eps);
    double rate = norm_strain6(d) / dt;
    if (t[3] > 0.) rate = alpha * rate + (1. - alpha) * sv[11];
    const double ext = Em * (et - er < 0. ? 0. : et - er);
    const double ys = et >= er ? t[9] + Em * (et - er) : curve_table(t + (int)t[13], et, 0.);
    const double xc = et > er ? er : et;
    const double ymax = curve_table(t + (int)t[11], xc, rate) + ext;
    double ymin = ymax;
    if (ou >= 0) ymin = curve_table(t + ou, t[ou] == 1. ? et : xc, rate) + ext;
    const double delta = et - sv[7];
    const bool loading = delta >= 0.;
    const double iload0 = sv[12], Eo = sv[6];
    double y = loading || iflag != 0 ? ymax : ymin;
    double epss = et - y / Eo;
    epss = epss < 0. ? 0. : epss;
    const double dE = t[8] * (epss - sv[14]);
    double E, epsn;
    if (loading) {
        E = iload0 == -1. ? Eo : Eo + (dE < 0. ? 0. : dE);
        epsn = dmax(sv[14], epss);
    } else {
        E = iload0 == 1. ? Eo : Eo + (dE > 0. ? 0. : dE);
        epsn = dmin(sv[14], epss);
    }
    E = E > Em ? Em : E;
    E = E < t[5] ? t[5] : E;
    double iload = loading ? 1. : -1., W = sv[8], Wm = sv[9];
    if (iflag == 0) {
        double ds[6], tr[6];
        foam_dir(nu, d, ds);
        for (int i = 0; i < 6; i++) { ds[i] = E * ds[i]; tr[i] = so[i] + ds[i]; }
        const double nd = norm_stress6(ds), ntr = norm_stress6(tr);
        const bool jump = nd > ymin && nd > ntr;
        if (loading) y = dmin(ymax, ntr);
        else y = jump ? ymin : dmin(dmax(ymin, ntr), sv[13]);
        if (!loading && !jump && iload0 != iload) { iload = iload0; epsn = sv[14]; }
    } else {
        y = ymax;
        W = W + 0.5 * (ys + sv[10]) * delta;
        W = W < 0. ? 0. : W;
        Wm = dmax(Wm, W);
    }
    foam_dir(nu, eps, S);
    const double ns = norm_stress6(S), f = y / (ns < 1e-20 ? 1e-20 : ns);
    for (int i = 0; i < 6; i++) sig[i] = S[i] * f;
    if (iflag != 0) {
        double R = 1.;
        if (iflag <= 2) {
            if (!loading) R = ymin / (ys < 1e-20 ? 1e-20 : ys);
        } else if (!loading && Wm != 0.) {
            R = 1. - (1. - t[2]) * (1. - pow(W / Wm, t[1]));
        }
        if (iflag == 1 || iflag == 3) {
            const double p = (sig[0] + sig[1] + sig[2]) / 3.;
            for (int i = 0; i < 3; i++) sig[i] = (sig[i] - p) * R + p;
            for (int i = 3; i < 6; i++) sig[i] = sig[i] * R;
        } else {
            for (int i = 0; i < 6; i++) sig[i] = sig[i] * R;
        }
    }
    for (int i = 0; i < 6; i++) sv1[i] = eps[i];
    sv1[6] = E; sv1[7] = et; sv1[8] = W; sv1[9] = Wm; sv1[10] = ys; sv1[11] = rate; sv1[12] = iload;
    sv1[13] = y; sv1[14] = epsn;
}

// Honeycomb.update (8 state variables); A row-major axes of the element (null: element axes)
FEX_HD inline void honeycomb_update(const double* t, const double* A, const double* d0, const double* so0,
                                    const double* sv, double* sig, double* sv1, double& dener) {
    double de[6], so[6], T[9], R[9], At[9];
    for (int i = 0; i < 6; i++) { de[i] = d0[i]; so[i] = so0[i]; }
    if (A) {
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) At[3 * i + j] = A[3 * j + i];
        const double h[6] = {d0[0], d0[1], d0[2], 0.5 * d0[3], 0.5 * d0[4], 0.5 * d0[5]};
        tensor_of(h, T);
        rotate_t(At, T, R);
        de[0] = R[0]; de[1] = R[4]; de[2] = R[8]; de[3] = R[1] + R[3]; de[4] = R[5] + R[7]; de[5] = R[2] + R[6];
        tensor_of(so0, T);
        rotate_t(At, T, R);
        so[0] = R[0]; so[1] = R[4]; so[2] = R[8]; so[3] = R[1]; so[4] = R[5]; so[5] = R[2];
    }
    const double lnv = sv[6] + (de[0] + de[1] + de[2]);
    if (t[21] != 0.) small_increment(de, sv);
    double eps[6], s[6];
    for (int i = 0; i < 6; i++) eps[i] = sv[i] + de[i];
    const double mu = t[20] != 0. ? -(eps[0] + eps[1] + eps[2]) : expm1(-lnv);
    bool fail = false;
    dener = 0.;
    for (int i = 0; i < 6; i++) {
        const double st = so[i] + t[i] * de[i];
        s[i] = st;
        const int o = (int)t[22 + i];
        if (o >= 0) {
            const int fl = (int)t[i < 3 ? 18 : 19];
            const double x = fl == 0 ? mu : (fl == 1 ? eps[i] : -eps[i]);
            const double lim = curve_table(t + o, x, 0.) * t[6 + i];
            s[i] = (st > 0. ? 1. : (st < 0. ? -1. : 0.)) * dmin(fabs(st), lim);
        }
        fail = fail || (i < 3 ? eps[i] : fabs(0.5 * eps[i])) > t[12 + i];
        dener += (so[i] + s[i]) * (de[i] - (s[i] - so[i]) / t[i]);
    }
    dener = 0.5 * dener;
    for (int i = 0; i < 6; i++) sv1[i] = eps[i];
    sv1[6] = lnv;
    sv1[7] = fail ? 1. : sv[7];
    if (A) {
        tensor_of(s, T);
        rotate_t(A, T, R);
        s[0] = R[0]; s[1] = R[4]; s[2] = R[8]; s[3] = R[1]; s[4] = R[5]; s[5] = R[2];
    }
    for (int i = 0; i < 6; i++) sig[i] = s[i];
}

// update and deletion flag of the point of element e by the foam or honeycomb of the block
FEX_HD inline void foam_point(const SolidMat& M, const double* t, int e, const double* d, const double* so,
                              const double* sv, double dt, double alpha, double* sig, double* sv1, double& dener) {
    dener = 0.;
    if (M.type == 4) {
        foam_update(t, d, so, sv, dt, alpha, sig, sv1);
    } else {
        const int o = (int)t[28];
        honeycomb_update(t, o >= 0 ? t + o + 9 * e : nullptr, d, so, sv, sig, sv1, dener);
    }
}
FEX_HD inline bool foam_delete(const SolidMat& M, const double* sv1) { return M.type == 5 && sv1[7] > 0.5; }

}  // namespace fexv
