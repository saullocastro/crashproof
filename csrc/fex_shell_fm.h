// =======================================================================================
// fex_shell_fm.h: plane-stress J2 materials with tabulated hardening, tension failure or adiabatic
// heating, and the general FailureMaterial of the shell blocks (template instance LAY = 4 of
// fex_shell.h, included there after ps_update).
//
// Line-by-line port of the torch reference (theory and references in its docstrings):
//   crashproof/explicit/plane_stress.py  J2JohnsonCookPlaneStress.update with thermal
//   crashproof/explicit/tabulated.py     TabulatedJ2PlaneStress.update / _return_radioss /
//                                        _update_ip0 / delete_flag
//   crashproof/explicit/failure.py       FailureMaterial.update / element_failed, the criteria
//   crashproof/explicit/ductile.py       DuctileDamage.evaluate / energy_split
// The hardening curves, the heating and the failure criteria are those of the solid blocks
// (namespace fexv, fex_solid.h): they read the settings of a fexv::SolidMat and the tables of the
// block, and take the plane stress as the 3D stress (s11, s22, 0, s12, 0, 0). Written here for
// plane stress: the triaxiality, the Cockcroft-Latham criterion (largest in-plane principal
// stress), the elastic energy and the forming limit diagram.
// =======================================================================================
#pragma once
#include "fex_solid.h"
#include "fex_shell_an.h"   // AnMat, an_update: Hill, Barlat 1989, Yld2000-2d (LAY 5)

namespace fexs {

// Point material of LAY 4 (one per block, in the device buffer ShellBlockBase::mats).
//   h        hardening (htype, a .. vp, nrate, logi, rates, off), heating (x.therm, tm, t_ref,
//            t_melt, heat) and failure criteria (x.fm, k0, i_eps, ..., ncrit, ctype, cic, cpoff),
//            as for the solids; ctype 5 is an FLDFailure (Ifail_sh, then its curve m, xs, ys);
//            curves and tables in ShellArrays::fld
//   tens, et1, et2, ef   TabulatedJ2PlaneStress: tension failure strains (tens 0: none)
//   area     1: element length sqrt(A) (charlen_source 'area'), else that of the time step
//   imm      1: erosion = 'immediate' (the factor of a failed element goes to 0 at once)
//   fp       effective pthk of each criterion (FailureMaterial._pthk_eff);  fw  thickness weights
//   an       LAY 5: the AnisotropicPlaneStress in place of the J2 material (its Johnson-Cook or
//            tabulated hardening in h)
struct ShellMat {
    fexv::SolidMat h;
    int tens, area, imm;
    double et1, et2, ef;
    double fp[fexv::MAXCRIT];
    double fw[MAXN];
    AnMat an;
};

// Flow stress and slope with the damage factor fac of the tension failure (1 without)
// Notes: with tension failure s and H are multiplied by fac and s is not below 1e-20.
// References:
//   tabulated.py, TabulatedJ2PlaneStress.update; plane_stress.py, JohnsonCookHardening.flow (torch
//   reference).
FEX_HD inline void sm_flow(const ShellMat& F, const double* tab, double ep, double q, double fac, double& s,
                           double& H) {
    fexv::flow(F.h, tab, ep, q, s, H);
    if (F.tens) {
        s = s * fac;
        H = H * fac;
        if (s < 1e-20) s = 1e-20;
    }
}

// TabulatedJ2PlaneStress._eps1: largest principal value of the strains 11, 22, 12
// Notes: eps1 = 1/2 (e11 + e22 + sqrt((e11 - e22)^2 + g12^2)), g12 the engineering shear.
// References:
//   tabulated.py, TabulatedJ2PlaneStress._eps1 (torch reference).
FEX_HD inline double sm_eps1(const double* e) {
    return 0.5 * (e[0] + e[1] + sqrt((e[0] - e[1]) * (e[0] - e[1]) + e[2] * e[2]));
}

// sm_update: stress update of one point, arguments as ps_update; sv, sv1 the state of the J2
// material (3, 4 with the temperature, 6 with the tension failure strains)
// Notes:
//   The equations of ps_update with the flow stress of fexv::flow (Johnson-Cook or curves), the
//   thermal factor and the tension factor fac = (et2 - eps1) / (et2 - et1) in [1e-20, 1]. The
//   tabulated returns differ: iplas 0 divides by 3 G + H in place of E, and rmap 1 takes three
//   updates with linear hardening in the increment. Heating: T += heat dener.
// References:
//   tabulated.py, TabulatedJ2PlaneStress.update; plane_stress.py, J2JohnsonCookPlaneStress.update
//   (torch reference); Simo and Taylor (1986).
FEX_HD inline void sm_update(const PSMat& M, const ShellMat& F, const double* tab, const double* d,
                             const double* so, const double* sv, double dt, double epsd, double alpha, double* s,
                             double* sv1, double& dener, double& de33, bool& yld) {
    const double E = M.E, nu = M.nu, G = M.G, A11 = M.A11;
    const fexv::SolidMat& Hd = F.h;
    const bool tb = Hd.htype == 1;
    double fac = 1.;
    if (F.tens) {
        for (int i = 0; i < 3; i++) sv1[3 + i] = sv[3 + i] + d[i];
        if (!isinf(F.et1) && !isinf(F.et2)) {   // else no reduction (Eps_t, Eps_m not both given)
            fac = (F.et2 - sm_eps1(sv1 + 3)) / (F.et2 - F.et1);
            fac = fac < 1e-20 ? 1e-20 : (fac > 1. ? 1. : fac);
        }
    }
    const double ep = sv[0];
    double rate;
    if (M.vp == 1) {
        rate = sv[1];
    } else {
        double e;
        if (M.vp == 2) {
            e = epsd;
        } else {
            double dav = (d[0] + d[1]) / 3.;
            double e1 = d[0] - dav, e2 = d[1] - dav, e3 = -dav, e4 = 0.5 * d[2];
            e = sqrt((2. / 3.) * (e1 * e1 + e2 * e2 + e3 * e3 + 2. * (e4 * e4))) / dt;
        }
        rate = alpha * e + (1. - alpha) * sv[1];
    }
    double q = fexv::rate_factor(Hd, rate);
    if (Hd.x.therm) q = q * fexv::thermal_factor(Hd, sv[3]);
    double st[3];
    st[0] = so[0] + A11 * (d[0] + nu * d[1]);
    st[1] = so[1] + A11 * (d[1] + nu * d[0]);
    st[2] = so[2] + G * d[2];
    const double S1t = st[0] + st[1], S2t = st[0] - st[1], tt = st[2];
    const double A = 0.25 * (S1t * S1t), B = 0.75 * (S2t * S2t) + 3. * (tt * tt);
    double sbt = sqrt(A + B);
    double sy0, H0;
    sm_flow(F, tab, ep, q, fac, sy0, H0);
    yld = (sbt > sy0) && (ep < M.eps_max);
    double dep, ezz, syn;
    if (M.iplas == 0) {
        if (tb) {   // _update_ip0: no limit on the plastic strain, 3 G + H in place of E
            sbt = sqrt(st[0] * st[0] + st[1] * st[1] - st[0] * st[1] + 3. * (tt * tt));
            yld = sbt > sy0;
        }
        const double r = yld ? sy0 / (sbt < 1e-300 ? 1e-300 : sbt) : 1.;
        s[0] = st[0] * r; s[1] = st[1] * r; s[2] = st[2] * r;
        dep = yld ? (sbt - sy0) / (tb ? 3. * G + H0 : E) : 0.;
        ezz = dep * 0.5 * (s[0] + s[1]) / sy0;
        syn = sy0;
    } else if (M.rmap == 1) {
        const double c1 = 1. / (1. - nu), c2 = 3. / (1. + nu);
        double Y, p, ss;
        if (tb) {   // TabulatedJ2PlaneStress._return_radioss: linear hardening in the increment
            const double H = H0 < 0. ? 0. : H0;
            double r;
            const auto scaled = [&]() {   // flow stress and the factors of S1, S2 after dep
                Y = sy0 + H * dep;
                r = 0.5 * E * dep / Y;
                p = 1. / (1. + c1 * r);
                ss = 1. / (1. + c2 * r);
            };
            dep = yld ? (sbt - sy0) / (3. * G + H) : 0.;
            for (int it = 0; it < 2; it++) {
                scaled();
                const double f = A * p * p + B * ss * ss - Y * Y;
                const double df = -(A * c1 * (p * p * p) + B * c2 * (ss * ss * ss)) * (E - 2. * r * H) / Y
                                  - 2. * H * Y;   // negative: E - 2 r H = E sy0 / Y > 0
                if (dep > 0.) {
                    const double dn = dep - f / df;
                    dep = dn < 0. ? 0. : dn;
                } else {
                    dep = 0.;
                }
            }
            scaled();
            ezz = yld ? r * (S1t * p) / E : 0.;
        } else {    // J2JohnsonCookPlaneStress._return_radioss
            const double smax = Hd.icc == 1 ? Hd.sig_max * q : Hd.sig_max;
            double Hs = Hd.n != 1. ? Hd.n * Hd.b * q * pow(ep + 1e-7, Hd.n - 1.) : Hd.b * q, hh;
            if (sy0 >= smax) Hs = 0.;
            dep = yld ? (sbt - sy0) / (3. * G + Hs) : 0.;
            for (int it = 0; it < 2; it++) {
                sm_flow(F, tab, ep + dep, q, fac, Y, hh);
                const double r = 0.5 * E * dep / Y;
                p = 1. / (1. + c1 * r);
                ss = 1. / (1. + c2 * r);
                const double f = A * p * p + B * ss * ss - Y * Y;
                const double df = -(A * c1 * (p * p * p) + B * c2 * (ss * ss * ss)) * (E - 2. * r * Hs) / Y
                                  - 2. * Hs * Y;
                if (dep > 0.) {
                    const double dn = dep - f / df;
                    dep = dn < 0. ? 0. : dn;
                } else {
                    dep = 0.;
                }
            }
            sm_flow(F, tab, ep + dep, q, fac, Y, hh);
            const double x = dep / Y;
            p = 1. / (1. + 0.5 * E * c1 * x);
            ss = 1. / (1. + 0.5 * E * c2 * x);
            ezz = yld ? 0.5 * x * (S1t * p) : 0.;
        }
        if (yld) {
            const double S1 = S1t * p, S2 = S2t * ss;
            s[0] = 0.5 * (S1 + S2); s[1] = 0.5 * (S1 - S2); s[2] = tt * ss;
        } else {
            s[0] = st[0]; s[1] = st[1]; s[2] = st[2];
        }
        syn = yld ? Y : sy0;
    } else {
        // converged plane-stress return: Newton safeguarded by bisection on x = dep / sigma_bar
        const double al = E / (2. * (1. - nu)), be = 3. * G;
        double lo = 0., hi = yld ? (sbt / sy0 - 1.) / al : 0.;
        const double x0 = (sbt - sy0) / (be + H0) / sy0;
        double x = yld ? (x0 > 0.5 * hi ? 0.5 * hi : x0) : 0.;
        bool act = yld;
        for (int it = 0; act && it < M.maxit; it++) {
            const double p = 1. / (1. + al * x), ss = 1. / (1. + be * x);
            const double sb = sqrt(A * p * p + B * ss * ss);
            const double dsb = -(A * al * (p * p * p) + B * be * (ss * ss * ss)) / (sb < 1e-300 ? 1e-300 : sb);
            double sy, Hs;
            sm_flow(F, tab, ep + x * sb, q, fac, sy, Hs);
            const double res = sb - sy;
            act = fabs(res) > M.tol * sy;
            if (!act) break;
            if (res > 0.) lo = x;
            if (res < 0.) hi = x;
            const double dres = dsb - Hs * (sb + x * dsb);
            double xn = x - res / dres;
            if (!((xn > lo) && (xn < hi))) xn = 0.5 * (lo + hi);
            x = xn;
        }
        const double p = 1. / (1. + al * x), ss = 1. / (1. + be * x);
        const double S1 = S1t * p, S2 = S2t * ss;
        s[0] = 0.5 * (S1 + S2); s[1] = 0.5 * (S1 - S2); s[2] = tt * ss;
        const double sb = sqrt(A * p * p + B * ss * ss);
        dep = yld ? x * sb : 0.;
        ezz = 0.5 * x * S1;
        syn = yld ? sb : sy0;
    }
    de33 = (-nu * (d[0] + d[1]) - (1. - 2. * nu) * ezz) / (1. - nu);
    const double ds0 = s[0] - so[0], ds1 = s[1] - so[1], ds2 = s[2] - so[2];
    const double dp0 = d[0] - (ds0 - nu * ds1) / E;
    const double dp1 = d[1] - (ds1 - nu * ds0) / E;
    const double dp2 = d[2] - ds2 / G;
    dener = 0.5 * ((so[0] + s[0]) * dp0 + (so[1] + s[1]) * dp1 + (so[2] + s[2]) * dp2);
    sv1[0] = ep + dep;
    sv1[1] = M.vp == 1 ? alpha * dep / dt + (1. - alpha) * sv[1] : rate;
    sv1[2] = syn;
    if (Hd.x.therm) sv1[3] = sv[3] + Hd.x.heat * dener;
}

// delete_flag of the J2 material: ep >= eps_max (Johnson-Cook), ep > eps_max or eps_1 > eps_f
// (tabulated)
// Notes: ep the plastic strain, eps_1 the largest principal total strain.
// References:
//   tabulated.py, TabulatedJ2PlaneStress.delete_flag; plane_stress.py,
//   J2JohnsonCookPlaneStress.delete_flag (torch reference).
FEX_HD inline bool sm_delete(const PSMat& M, const ShellMat& F, const double* sv) {
    if (F.h.htype != 1) return sv[0] >= M.eps_max;
    return sv[0] > M.eps_max || (F.tens && sm_eps1(sv + 3) > F.ef);
}

// CockcroftLathamFailure.evaluate in plane stress (p: c0, alpha); eps the total strain
// Notes:
//   W += max(s1, 0) de, failure for W >= |c0|. s1 is the largest in-plane principal stress,
//   filtered by alpha: s1 = alpha s1 + (1 - alpha) s1_old. de is the plastic strain increment, or
//   for c0 < 0 the growth of the equivalent total strain. State: strain, W, s1.
// References:
//   failure.py, CockcroftLathamFailure.evaluate (torch reference); Cockcroft and Latham (1968).
FEX_HD inline void cl_fail_ps(const double* p, const double* s, const double* e, double dpla, bool live,
                              const double* v, double* out, bool& failed) {
    const double c0 = p[0], al = p[1];
    const double E0 = v[0], W = v[1], S1o = v[2];
    double de, En;
    if (c0 < 0) {
        const double h = (e[0] + e[1]) / 3.;
        const double e2 = (e[0] - h) * (e[0] - h) + (e[1] - h) * (e[1] - h) + h * h + 2. * ((0.5 * e[2]) * (0.5 * e[2]));
        En = sqrt(2. / 3.) * sqrt(e2);
        de = En - E0;
        de = de < 0. ? 0. : de;
    } else {
        de = dpla;
        En = E0 + dpla;
    }
    const double hd = 0.5 * (s[0] - s[1]);
    double s1 = 0.5 * (s[0] + s[1]) + sqrt(hd * hd + s[2] * s[2]);
    s1 = al * s1 + (1. - al) * S1o;
    const double Wn = W + (s1 < 0. ? 0. : s1) * de;
    out[0] = live ? En : E0;
    out[1] = live ? Wn : W;
    out[2] = live ? s1 : S1o;
    const double ac = c0 < 0 ? -c0 : c0;
    failed = live && out[1] / (ac > 1e-20 ? ac : 1e-20) >= 1.;
}

// FLDFailure.evaluate (p: Ifail_sh, then the curve m, xs, ys); mid: mid-surface point
// Notes:
//   emaj, emin the principal in-plane total strains, em = FLC(emin); damage emaj / em, failure for
//   emaj >= em. Ifail_sh 3: only the mid-surface point fails.
// References:
//   failure.py, FLDFailure.evaluate (torch reference); Radioss Reference Guide, /FAIL/FLD.
FEX_HD inline void fld_fail(const double* p, const double* e, bool mid, bool live, const double* v, double* out,
                            bool& failed) {
    const double s1 = 0.5 * (e[0] + e[1]), s2 = 0.5 * (e[0] - e[1]), h = 0.5 * e[2];
    const double q = sqrt(s2 * s2 + h * h);
    const double emaj = s1 + q, emin = s1 - q;
    const double em = fexv::interp_tab(p + 1, emin);
    out[0] = live ? emaj / em : v[0];
    failed = live && (p[0] < 3. || mid) && emaj >= em;
}

// ductile.py _elastic_energy in plane stress
// Notes: w = (s11^2 + s22^2 - 2 nu s11 s22) / (2 E) + s12^2 / (2 G), energy per volume.
// References:
//   ductile.py, _elastic_energy (torch reference).
FEX_HD inline double sm_elastic_energy(const PSMat& M, const double* s) {
    const double G = M.E / (2. * (1. + M.nu));
    return (s[0] * s[0] + s[1] * s[1] - 2. * M.nu * s[0] * s[1]) / (2. * M.E) + s[2] * s[2] / (2. * G);
}

// pt_update: the point material of LAY 4 (AN false) or LAY 5 (AN true; ca, sa the cosine and sine
// of the angle of the rolling direction).
// Notes: dispatch to sm_update or an_update at compile time; arguments as ps_update.
// References: none (dispatch).
template <bool AN>
FEX_HD inline void pt_update(const PSMat& M, const ShellMat& F, const double* tab, const double* d, const double* so,
                             double ca, double sa, const double* sv, double dt, double epsd, double alpha, double* s,
                             double* sv1, double& dener, double& de33, bool& yld) {
    if constexpr (AN) an_update(M, F.an, F.h, tab, d, so, ca, sa, sv, dt, epsd, alpha, s, sv1, dener, de33, yld);
    else sm_update(M, F, tab, d, so, sv, dt, epsd, alpha, s, sv1, dener, de33, yld);
}
// fm_flow: flow stress sy and slope H of the point material at its state sv (ShellQEPH._plastic_factors);
// yld: the point flows, H is used.
// Notes: plastic strain sv[0] (not below EP_SLOPE for H), rate factor of the rate sv[1], thermal factor
//   of the temperature sv[3].
// References: shell4.py, ShellQEPH._plastic_factors (torch reference).
template <bool AN>
FEX_HD inline void fm_flow(const ShellMat& F, const double* tab, const double* sv, bool yld, double& sy,
                           double& H) {
    const bool low = yld && sv[0] < EP_SLOPE;
    double s;
    if constexpr (AN) {
        const double q = an_rate_factor(F.an, F.h, sv[1]);
        an_hard(F.an, F.h, tab, sv[0], q, sy, H);
        if (low) an_hard(F.an, F.h, tab, EP_SLOPE, q, s, H);
    } else {
        double q = fexv::rate_factor(F.h, sv[1]);
        if (F.h.x.therm) q = q * fexv::thermal_factor(F.h, sv[3]);
        fexv::flow(F.h, tab, sv[0], q, sy, H);
        if (low) fexv::flow(F.h, tab, EP_SLOPE, q, s, H);
    }
}
// pt_nsv: number of state variables of the point material.
// Notes: 6 anisotropic or with tension failure, 4 with the temperature, else 3.
// References: none.
template <bool AN>
FEX_HD inline int pt_nsv(const ShellMat& F) {
    if constexpr (AN) return 6;
    else return F.tens ? 6 : (F.h.x.therm ? 4 : 3);
}
// pt_delete: delete_flag of the point material (state sv).
// Notes: AnisotropicPlaneStress: ep >= eps_max; the J2 materials: sm_delete.
// References:
//   anisotropic.py, AnisotropicPlaneStress.delete_flag (torch reference).
template <bool AN>
FEX_HD inline bool pt_delete(const PSMat& M, const ShellMat& F, const double* sv) {
    if constexpr (AN) return sv[0] >= F.an.eps_max;
    else return sm_delete(M, F, sv);
}

// fm_point: FailureMaterial.update of one point (or, without criteria, the point material alone).
//   so_in   stress of the start (returned by the last increment); sv (nsv,) state, updated in place
//   lcf     element length; mid  mid-surface point; w its thickness weight
//   sg      out stress after failure and softening; dener, dmd out dissipation density and its
//           damage part (last_dmd); fwf, fcf  weight and number of the points failed by each
//           criterion (added)
// Notes:
//   A point that has failed restarts from zero stress and gives zero stress. The undamaged stress
//   is kept in the state when a criterion softens (fsoft); the returned stress is it times the
//   product of the factors of the criteria. Ductile damage D: of the undamaged dissipation dener
//   the part (1 - (D0 + D1) / 2) dener is plastic; the damage part is the mean undamaged elastic
//   energy of both ends times D1 - D0. Heating takes the plastic part only.
// References:
//   failure.py, FailureMaterial.update; ductile.py, DuctileDamage.evaluate and energy_split (torch
//   reference).
template <bool AN>
FEX_HD inline void fm_point(const PSMat& M, const ShellMat& F, const double* tab, const double* d,
                            const double* so_in, double ca, double sa, double* sv, double dt, double epsd,
                            double alpha, double lcf,
                            bool mid, double w, double* sg, double& dener, double& dmd, double& de33, bool& yld,
                            double* fwf, double* fcf) {
    const fexv::MatExt& X = F.h.x;
    double svo[6], svm[6];
    const int k0 = pt_nsv<AN>(F);
    for (int j = 0; j < k0; j++) svo[j] = sv[j];
    dmd = 0.;
    if (!X.fm) {
        pt_update<AN>(M, F, tab, d, so_in, ca, sa, svo, dt, epsd, alpha, sg, svm, dener, de33, yld);
        for (int j = 0; j < k0; j++) sv[j] = svm[j];
        return;
    }
    bool fo = false;
    for (int c = 0; c < X.ncrit; c++) fo = fo || sv[X.cic[c]] > 0.5;
    double so[3], s[3];
    for (int i = 0; i < 3; i++) so[i] = fo ? 0. : (X.fsoft ? sv[X.i_sig + i] : so_in[i]);
    pt_update<AN>(M, F, tab, d, so, ca, sa, svo, dt, epsd, alpha, s, svm, dener, de33, yld);
    double dpla = svm[0] - svo[0];
    dpla = dpla < 0. ? 0. : dpla;
    for (int j = 0; j < k0; j++) sv[j] = svm[j];
    double* eps = sv + X.i_eps;
    for (int i = 0; i < 3; i++) eps[i] = eps[i] + d[i];
    double lc = sv[X.i_lc];
    lc = X.ccur ? lcf : (lc > 0. ? lc : lcf);
    sv[X.i_lc] = lc;
    const double rate = svm[1];
    const bool hasT = X.ti >= 0;
    const double T = hasT ? svm[X.ti] : 0.;
    double vm2 = s[0] * s[0] + s[1] * s[1] - s[0] * s[1] + 3. * (s[2] * s[2]);
    const double vm = sqrt(vm2 < 0. ? 0. : vm2);
    const double tx = (s[0] + s[1]) / 3. / (vm < 1e-20 ? 1e-20 : vm);
    const double s6[6] = {s[0], s[1], 0., s[2], 0., 0.};
    double scale = 1., D0 = 0., D1 = 0.;
    bool have = false, failed = false;
    for (int c = 0; c < X.ncrit; c++) {
        const int ic = X.cic[c];
        const double* p = tab + X.cpoff[c];
        const bool live = sv[ic] < 0.5 && !fo;
        double* out = sv + ic + 1;
        double v[4 * fexv::MAXMECH + 2];
        bool fnew = false, hs = false;
        double sc = 1.;
        switch (X.ctype[c]) {
        case 0:
            for (int j = 0; j <= X.i_W; j++) v[j] = out[j];
            fexv::ductile_eval(X, tab, s6, dpla, lc, dt, hasT, T, live, v, out, fnew, sc);
            hs = true;
            D0 = v[X.i_D];
            D1 = out[X.i_D];
            break;
        case 1:
            v[0] = out[0];
            fexv::jc_fail(p, tx, rate, dpla, T, live, v, out, fnew);
            break;
        case 2:
            for (int j = 0; j < (p[6] != 0. ? 3 : 1); j++) v[j] = out[j];
            fexv::tab_fail(p, tx, rate, dpla, lc, live, v, out, fnew, sc, hs);
            break;
        case 3:
            v[0] = out[0];
            fexv::biquad_fail(p, tx, dpla, lc, live, v, out, fnew, sc, hs);
            break;
        case 4:
            for (int j = 0; j < 3; j++) v[j] = out[j];
            cl_fail_ps(p, s, eps, dpla, live, v, out, fnew);
            break;
        default:
            v[0] = out[0];
            fld_fail(p, eps, mid, live, v, out, fnew);
        }
        if (fnew) sv[ic] = 1.;
        if (sv[ic] > 0.5) {
            failed = true;
            fwf[c] += w;
            fcf[c] += 1.;
        }
        if (hs) {
            scale = have ? scale * sc : sc;
            have = true;
        }
    }
    for (int i = 0; i < 3; i++) {
        const double si = failed ? 0. : s[i];
        if (X.fsoft) sv[X.i_sig + i] = si;
        sg[i] = have ? si * scale : si;
    }
    if (X.nmech > 0) {   // DuctileDamage.energy_split, heating by the plastic part
        const int cv = X.i_crit + 1;
        const double dwp = (1. - 0.5 * (D0 + D1)) * dener;
        const double dwd = 0.5 * (sm_elastic_energy(M, so) + sm_elastic_energy(M, s)) * (D1 - D0);
        if (X.hsplit) sv[X.ti] = svo[X.ti] + X.heat * dwp;
        sv[cv + X.i_W] = sv[cv + X.i_W] + dwd;
        dmd = fo ? 0. : dwd;
        dener = dwp + dmd;
    }
    if (fo) dener = 0.;
}

}  // namespace fexs
