// =======================================================================================
// fex_solid_foam.h: foams and honeycombs of the solid blocks (SolidMat type 4 TabulatedFoam, 5
// Honeycomb), included by fex_solid.h; used only by the instances FO = true of hex_element and
// tet_element, so the kernels of the other materials do not contain this code.
//
// Port of the torch reference (theory and references in its docstrings):
//   crashproof/explicit/foam.py  CurveTable, TabulatedFoam.update, Honeycomb.update, _small_increment
// All settings are in the table array tab of the block (host order of fused_solid._foam_buffer):
//   curve table at o: nr, nx, x (nx), r (nr), y (nr nx, one row per rate)
//   type 4: 0 iflag 1 shape 2 hys 3 fcut (> 0: rate filter, coefficient alpha) 4 strain 'small'
//           5 E0 6 Emax 7 eps_ref 8 a 9 y_ref 10 nu, offsets 11 load 12 unload (-1: none) 13 static
//   type 5: 0-5 moduli 6-11 scale 12-17 eps_max 18-19 iflag 20 small_strain 21 strain 'small'
//           22-27 offsets of the curves (-1: none) 28 offset of the axes A (ne, 3, 3) (-1: element axes)
// =======================================================================================
#pragma once

namespace fexv {

FEX_HD inline void tensor_of(const double* s, double* T);
FEX_HD inline void rotate_t(const double* Q, const double* T, double* out);

// seg_lin: segment of x on the grid xg and its weight; returns the index of the upper end.
// Parameters:
//   xg  (n,) increasing abscissae, n >= 2
//   x   abscissa
//   w   out, weight of the upper end
// Notes:
//   i = the first point with xg[i] >= x, bounded to [1, n - 1];
//   w = (x - xg[i-1]) / (xg[i] - xg[i-1]). Outside the grid w < 0 or w > 1, so the end segments
//   are extended linearly.
// References:
//   foam.py, CurveTable._lin (torch reference).
FEX_HD inline int seg_lin(const double* xg, int n, double x, double& w) {
    int i = 0;
    while (i < n && xg[i] < x) i++;
    i = i < 1 ? 1 : (i > n - 1 ? n - 1 : i);
    w = (x - xg[i - 1]) / (xg[i] - xg[i - 1]);
    return i;
}
// curve_table: value of the curve table t at the abscissa x and the second argument r.
// Parameters:
//   t  table nr, nx, x (nx), r (nr), y (nr nx, one row per rate)
//   x  abscissa (strain)
//   r  second argument (strain rate, 1/s); not used with one row
// Notes:
//   Linear interpolation in x, then in r, with the end segments extended linearly in both.
// References:
//   foam.py, CurveTable.__call__ (torch reference).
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

// norm_strain6: norm sqrt(eps : eps) of a strain 11 22 33 12 23 13 with engineering shear.
// Notes: gamma = 2 eps_ij, so each shear term is gamma^2 / 2.
// References:
//   foam.py, _norm_strain (torch reference).
FEX_HD inline double norm_strain6(const double* e) {
    double s = 0.;
    for (int i = 0; i < 6; i++) s += e[i] * e[i] * (i < 3 ? 1. : 0.5);
    return sqrt(s);
}
// norm_stress6: norm sqrt(sig : sig) of a stress 11 22 33 12 23 13.
// Notes: each shear component counts twice.
// References:
//   foam.py, _norm_stress (torch reference).
FEX_HD inline double norm_stress6(const double* s) {
    return sqrt((s[0] * s[0] + s[1] * s[1] + s[2] * s[2]) + 2. * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]));
}

// small_increment: increment of the small strain on the initial configuration.
// Parameters:
//   d    in/out, (6,) strain increment on the mid-increment configuration (engineering shear),
//        replaced by the increment of the small strain
//   eps  (6,) small strain at the start of the increment (engineering shear)
// Notes:
//   D = sym(H U), U = 1 + eps + D / 2, with H the tensor of the given increment: 8 fixed-point
//   iterations from D = H, without a convergence test. For a stretch along fixed axes the sum of
//   the increments is the engineering strain.
// References:
//   foam.py, _small_increment (torch reference).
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

// foam_dir: isotropic stiffness of unit Young's modulus times the strain e.
// Parameters:
//   nu  Poisson's ratio
//   e   (6,) strain, engineering shear
//   s   out, (6,) stress for E = 1
// Notes:
//   s_ii = (a1 - a2) e_ii + a2 tr e, s_ij = g gamma_ij, with
//   a1 = (1 - nu) / ((1 + nu)(1 - 2 nu)), a2 = a1 nu / (1 - nu), g = 1 / (2 (1 + nu)).
// References:
//   foam.py, TabulatedFoam._dir (torch reference).
FEX_HD inline void foam_dir(double nu, const double* e, double* s) {
    const double a1 = (1. - nu) / ((1. + nu) * (1. - 2. * nu)), a2 = a1 * nu / (1. - nu), g = 0.5 / (1. + nu);
    const double tr = e[0] + e[1] + e[2];
    for (int i = 0; i < 3; i++) s[i] = (a1 - a2) * e[i] + a2 * tr;
    for (int i = 3; i < 6; i++) s[i] = g * e[i];
}

// foam_update: stress update of one point of the tabulated foam (TabulatedFoam.update).
// Parameters:
//   t      settings and curves of type 4 (layout in the file header)
//   d0     (6,) strain increment, engineering shear
//   so     (6,) stress at the start of the increment
//   sv     (15,) state: 0-5 total strain, 6 modulus E, 7 equivalent strain et, 8 energy W,
//          9 its maximum Wm, 10 quasi-static stress ys, 11 strain rate, 12 loading state
//          (1 loading, -1 unloading), 13 stress magnitude y, 14 strain offset epss
//   dt     increment;  alpha  coefficient of the strain-rate filter (used with fcut > 0)
//   sig    out, (6,) stress;  sv1  out, (15,) state
// Notes:
//   The stress has the direction of the isotropic elastic stress of the total strain and the
//   magnitude y: sig = y (C_nu : eps) / |C_nu : eps|, the norm not below 1e-20. With
//   et = |eps| and <x> = max(x, 0):
//     loading curve    ymax = L(min(et, eps_ref), rate) + Emax <et - eps_ref>
//     unloading curve  ymin likewise (a single unloading curve is read at et itself); equal to
//                      ymax without an unloading curve
//   Loading is et >= et of the last increment.
//   Modulus: epss = <et - y / E>, dE = a (change of epss), only increasing on loading and only
//   decreasing on unloading, bounded to [E0, Emax]; not changed when the stored loading state is
//   the opposite one.
//   iflag 0: loading y = min(ymax, |so + E C_nu : d|); unloading
//   y = min(max(ymin, |so + E C_nu : d|), y of the last increment), or y = ymin when
//   |E C_nu : d| exceeds both ymin and the trial norm. An unloading increment of the first form
//   after loading keeps the stored loading state and epss.
//   iflag 1, 2: y = ymax, on unloading times R = ymin / ys.
//   iflag 3, 4: y = ymax, on unloading times R = 1 - (1 - hys)(1 - (W / Wm)^shape), with
//   W += (ys + ys_old) / 2 (et - et_old), kept >= 0. R acts on the deviator for iflag 1, 3 and on
//   the whole tensor for 2, 4.
//   No dissipation density is computed (foam_point returns 0).
// References:
//   foam.py, TabulatedFoam.update (torch reference).
//   L. J. Gibson and M. F. Ashby, Cellular Solids: Structure and Properties, 2nd edition,
//   Cambridge University Press, 1997.
//   Altair Engineering, Radioss Reference Guide, /MAT/LAW70.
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

// honeycomb_update: stress update of one point of the honeycomb (Honeycomb.update).
// Parameters:
//   t      settings and curves of type 5 (layout in the file header)
//   A      (9,) row-major, material axes of the element as columns, in the element frame;
//          null: the element axes
//   d0     (6,) strain increment, engineering shear, element frame
//   so0    (6,) stress at the start of the increment, element frame
//   sv     (8,) state: 0-5 total strain in the material axes, 6 sum of the volumetric strain
//          increments ln(V / V0), 7 flag, 1 once failed
//   sig    out, (6,) stress, element frame;  sv1  out, (8,) state
//   dener  out, dissipated energy density of the increment
// Notes:
//   In the material axes every component is elastic with its own modulus and limited by its
//   curve, with no coupling between components:
//     st_i = so_i + E_i de_i,  s_i = sign(st_i) min(|st_i|, f_i Y_i(x_i)).
//   The abscissa x_i is mu (iflag 0), eps_i (1) or -eps_i (-1), with mu = rho / rho0 - 1 =
//   expm1(-ln(V / V0)), or mu = -tr eps with small_strain. A component without a curve is
//   elastic. The point is flagged when eps_ii > eps_max,ii or |gamma_ij| / 2 > eps_max,ij.
//   dener = sum_i (so_i + s_i) / 2 (de_i - (s_i - so_i) / E_i).
// References:
//   foam.py, Honeycomb.update (torch reference).
//   L. J. Gibson and M. F. Ashby, Cellular Solids: Structure and Properties, 2nd edition,
//   Cambridge University Press, 1997.
//   Altair Engineering, Radioss Reference Guide, /MAT/LAW28.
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

// foam_point: update of the point of element e by the foam or honeycomb of the block.
// Parameters:
//   t      table array tab of the block;  e  element (its axes A are at t + t[28] + 9 e)
//   d, so  (6,) strain increment (engineering shear) and stress at the start
//   sv     state at the start (15 foam, 8 honeycomb);  sig, sv1  out, stress and state
//   dener  out, dissipated energy density (0 for the foam)
// Notes: type 4 calls foam_update, any other type honeycomb_update.
// References:
//   foam.py, TabulatedFoam.update, Honeycomb.update (torch reference).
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
// foam_delete: deletion flag of a foam or honeycomb point (state sv1).
// Notes: true for a honeycomb whose failure flag (state 7) is set; a foam is never deleted.
// References:
//   foam.py, Honeycomb.delete_flag, TabulatedFoam.delete_flag (torch reference).
FEX_HD inline bool foam_delete(const SolidMat& M, const double* sv1) { return M.type == 5 && sv1[7] > 0.5; }

}  // namespace fexv
