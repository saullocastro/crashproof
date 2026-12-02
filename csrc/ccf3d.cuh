// ccf3d (v0.9) material point, scalar C++11 for host (g++) and device (nvcc).
// Port of ccfcore + VUMAT wrapper of ~/2026_paper_Humberto_graph_NN/scripts/umat/ccf3d_vumat.f
// (non-packaging call, afix = -1). Expressions keep the Fortran order of operations;
// on the host (no -ffast-math, no FMA contraction) the result is bit-identical to gfortran
// -O2 up to libm; nvcc contracts a*b+c into FMA by default (use -fmad=false for the
// Fortran rounding).
// Order 11,22,33,12,13,23, engineering shear. SDV 1-24 as ccfcore, 25-30 total strain,
// 31 deletion flag (1 active, 0 once SDV 24 >= 0.5). PROPS 1-23 as the UMAT.
#ifndef FEX_CCF3D_CUH
#define FEX_CCF3D_CUH

#include <math.h>

#ifdef __CUDACC__
#define FEX_HD __host__ __device__
#else
#define FEX_HD
#endif

#define CCF3D_NGRID 182   // plane-search grid k = -1..180 (index k + 1)

struct CCF3DProps {
    double e1, e2, e3, v12, v13, v23, g12, g13, g23, xt, xc, yt, yc, sl;
    double gf1p, gf1m, gf2p, gf2m, gf6, a0, eta, dmax, lovr;
    double pi, h, etat, stt, etal, phic, phi0, sp, cp, cc_ss, sl2;
    double m11, m22, m33, c12, c13, c23;   // effstr: m12 = c12 q2, m21 = c12 q1, ...
    int isnap_add, bound_ok;
    // trig of the grid angles k*h and of alpha0: cos 2a, sin 2a, cos a, sin a
    double c2a[CCF3D_NGRID], s2a[CCF3D_NGRID], ca[CCF3D_NGRID], sa[CCF3D_NGRID];
    double a0c2, a0s2, a0c, a0s;
};

FEX_HD inline void ccf3d_init(const double props[23], CCF3DProps& p)
{
    p.e1 = props[0]; p.e2 = props[1]; p.e3 = props[2];
    p.v12 = props[3]; p.v13 = props[4]; p.v23 = props[5];
    p.g12 = props[6]; p.g13 = props[7]; p.g23 = props[8];
    p.xt = props[9]; p.xc = props[10]; p.yt = props[11]; p.yc = props[12];
    p.sl = props[13];
    p.gf1p = props[14]; p.gf1m = props[15]; p.gf2p = props[16]; p.gf2m = props[17];
    p.gf6 = props[18];
    double pi = 4.0*atan(1.0);
    p.pi = pi;
    double a0 = props[19]*pi/180.0;
    p.a0 = a0;
    p.eta = props[20];
    p.dmax = props[21];
    if (p.dmax <= 0.0) p.dmax = 0.999;
    p.lovr = props[22];
    p.etat = -1.0/tan(2.0*a0);
    p.stt = p.yc*cos(a0)*(sin(a0) + cos(a0)/tan(2.0*a0));
    p.etal = p.etat*p.sl/p.stt;
    double tmp = p.sl/p.xc + p.etal;
    double disc = 1.0 - 4.0*tmp*p.sl/p.xc;
    p.isnap_add = 0;
    if (disc < 0.0) { disc = 0.0; p.isnap_add = 10; }
    p.phic = atan((1.0 - sqrt(disc))/(2.0*tmp));
    p.phi0 = p.phic - p.phic*p.xc/p.g12;
    p.sp = sin(p.phic);
    p.cp = cos(p.phic);
    p.cc_ss = p.cp*p.cp - p.sp*p.sp;
    p.sl2 = p.sl*p.sl;
    p.bound_ok = (p.etat >= 0.0 && p.etal >= 0.0) ? 1 : 0;
    p.m11 = 1.0/p.e1; p.m22 = 1.0/p.e2; p.m33 = 1.0/p.e3;
    p.c12 = -p.v12/p.e1; p.c13 = -p.v13/p.e1; p.c23 = -p.v23/p.e2;
    p.h = pi/180.0;
    for (int k = -1; k <= 180; ++k) {
        double a = (double)k*p.h;
        p.c2a[k + 1] = cos(2.0*a); p.s2a[k + 1] = sin(2.0*a);
        p.ca[k + 1] = cos(a);      p.sa[k + 1] = sin(a);
    }
    p.a0c2 = cos(2.0*a0); p.a0s2 = sin(2.0*a0); p.a0c = cos(a0); p.a0s = sin(a0);
}

// subroutine plane with the trig of the angle given
FEX_HD inline double ccf3d_plane(const CCF3DProps& p, const double st[6], double c2, double s2,
                                 double c1, double s1, double& sn)
{
    sn = 0.5*(st[1] + st[2]) + 0.5*(st[1] - st[2])*c2 + st[5]*s2;
    double tt = -(0.5*(st[1] - st[2])*s2) + st[5]*c2;
    double tl = st[3]*c1 + st[4]*s1;
    double f;
    if (sn >= 0.0) {
        double x = sn/p.yt, y = tt/p.stt, z = tl/p.sl;
        f = sqrt(x*x + y*y + z*z);
    } else {
        double th = atan2(fabs(tl), fabs(tt));
        double tte = fmax(0.0, fabs(tt) + p.etat*sn*cos(th));
        double tle = fmax(0.0, fabs(tl) + p.etal*sn*sin(th));
        double x = tte/p.stt, y = tle/p.sl;
        f = sqrt(x*x + y*y);
    }
    return f;
}

FEX_HD inline double ccf3d_plane_a(const CCF3DProps& p, const double st[6], double a, double& sn)
{
    return ccf3d_plane(p, st, cos(2.0*a), sin(2.0*a), cos(a), sin(a), sn);
}

// subroutine matphi
FEX_HD inline void ccf3d_matphi(const CCF3DProps& p, const double st[6], double& f,
                                double& alp, double& sn)
{
    f = -1.0;
    int kb = 0;
    alp = 0.0;
    sn = 0.0;
    for (int k = 0; k < 180; ++k) {
        double sna;
        double fa = ccf3d_plane(p, st, p.c2a[k + 1], p.s2a[k + 1], p.ca[k + 1], p.sa[k + 1], sna);
        if (fa > f) { f = fa; alp = (double)k*p.h; sn = sna; kb = k; }
    }
    double sna, fb, snb;
    double fm = ccf3d_plane(p, st, p.c2a[kb], p.s2a[kb], p.ca[kb], p.sa[kb], sna);
    double fp = ccf3d_plane(p, st, p.c2a[kb + 2], p.s2a[kb + 2], p.ca[kb + 2], p.sa[kb + 2], sna);
    double den = fm - 2.0*f + fp;
    if (den < 0.0) {
        double da = 0.5*(fm - fp)/den*p.h;
        fb = ccf3d_plane_a(p, st, alp + da, snb);
        if (fb > f) { f = fb; alp = alp + da; sn = snb; }
    }
    fb = ccf3d_plane(p, st, p.a0c2, p.a0s2, p.a0c, p.a0s, snb);
    if (fb > f) { f = fb; alp = p.a0; sn = snb; }
    if (alp < 0.0) alp = alp + p.pi;
    if (alp >= p.pi) alp = alp - p.pi;
}

FEX_HD inline double ccf3d_rvisc(double rold, double phi, double eta, double dt)
{
    double r = rold;
    if (phi > rold) r = (eta > 0.0) ? (eta*rold + dt*phi)/(eta + dt) : phi;
    return r;
}

FEX_HD inline double ccf3d_dlaw(double r, double a, double dmax)
{
    double d = 0.0;
    if (r > 1.0) {
        double arg = fmax(a*(1.0 - r), -700.0);
        d = fmin(1.0 - exp(arg)/r, dmax);
    }
    return d;
}

FEX_HD inline double ccf3d_aparm(double x, double e, double g, double el, int& isnap)
{
    double den = 2.0*e*g - el*x*x;
    if (den <= 0.0) {
        if (isnap % 10 == 0) isnap = isnap + 1;
        return 1.0e6;
    }
    return 2.0*el*x*x/den;
}

// ccfcore(afix = -1): e0, de, s0 in; sv[24] in/out; sig out
FEX_HD inline void ccf3d_core(const CCF3DProps& p, const double e0[6], const double de[6],
                              const double s0[6], double* sv, double dt, double celent,
                              double sig[6])
{
    const double pi = p.pi;
    double el = celent;
    if (p.lovr > 0.0) el = p.lovr;
    double eps[6], st[6];
    for (int i = 0; i < 6; ++i) eps[i] = e0[i] + de[i];
    {   // effstr
        double q1 = 1.0 - fmin(fmax(sv[4], 0.0), 0.999999);
        double q2 = 1.0 - fmin(fmax(sv[5], 0.0), 0.999999);
        double q3 = 1.0 - fmin(fmax(sv[6], 0.0), 0.999999);
        double m11 = p.m11, m22 = p.m22, m33 = p.m33;
        double m12 = p.c12*q2, m13 = p.c13*q3, m21 = p.c12*q1;
        double m23 = p.c23*q3, m31 = p.c13*q1, m32 = p.c23*q2;
        double a11 = m22*m33 - m23*m32, a12 = m13*m32 - m12*m33, a13 = m12*m23 - m13*m22;
        double a21 = m23*m31 - m21*m33, a22 = m11*m33 - m13*m31, a23 = m13*m21 - m11*m23;
        double a31 = m21*m32 - m22*m31, a32 = m12*m31 - m11*m32, a33 = m11*m22 - m12*m21;
        double det = m11*a11 + m12*a21 + m13*a31;
        st[0] = a11*eps[0]/det + a12*eps[1]/det + a13*eps[2]/det;
        st[1] = a21*eps[0]/det + a22*eps[1]/det + a23*eps[2]/det;
        st[2] = a31*eps[0]/det + a32*eps[1]/det + a33*eps[2]/det;
        st[3] = p.g12*eps[3];
        st[4] = p.g13*eps[4];
        st[5] = p.g23*eps[5];
    }
    int isnap = (int)(sv[20] + 0.5) + p.isnap_add;

    // fibre modes, frozen kink plane (E12)
    int ifpsi = (sv[1] > 1.0) ? 1 : 0;
    double f1p = 0.0, f1m = 0.0, psi = 0.0;
    if (ifpsi == 1) psi = sv[16]*pi/180.0;
    if (st[0] >= 0.0) {
        f1p = fmax(0.0, st[0]/p.xt);
    } else {   // kinkphi
        if (ifpsi != 1) {
            double x = 0.5*(st[1] - st[2]);
            double rr = sqrt(x*x + st[5]*st[5]);
            double sm = fabs(st[0]) + fabs(st[1]) + fabs(st[2]) + fabs(st[3]) + fabs(st[4])
                        + fabs(st[5]);
            if (rr > 1.0e-6*sm) psi = 0.5*atan2(2.0*st[5], st[1] - st[2]);
            else psi = atan2(st[4], st[3]);
        }
        double s2psi = 0.5*(st[1] + st[2]) + 0.5*(st[1] - st[2])*cos(2.0*psi)
                       + st[5]*sin(2.0*psi);
        double t12psi = fabs(st[3]*cos(psi) + st[4]*sin(psi));
        double sp = p.sp, cp = p.cp;
        double s2m = st[0]*sp*sp + s2psi*cp*cp - 2.0*t12psi*sp*cp;
        double t12m = (s2psi - st[0])*sp*cp + t12psi*p.cc_ss;
        f1m = fmax(0.0, fabs(t12m) + p.etal*s2m)/p.sl;
        f1m = fmin(f1m, fmax(0.0, (p.etal - 1.0)*st[0]/(2.0*p.sl)));
    }

    // matrix: bound of v0.9, else plane search
    double f2, alp, sn;
    {
        double tmp = 0.5*(st[1] + st[2]);
        double x = 0.5*(st[1] - st[2]);
        double disc = sqrt(x*x + st[5]*st[5]);
        double y = fmax(tmp + disc, 0.0)/p.yt, z = disc/p.stt;
        double w = sqrt(y*y + z*z + (st[3]*st[3] + st[4]*st[4])/p.sl2);
        if (p.bound_ok && w <= fmin(fmax(1.0, sv[2]), fmax(1.0, sv[3]))) {
            f2 = w;
            alp = sv[15]*pi/180.0;
            sn = tmp;
        } else {
            ccf3d_matphi(p, st, f2, alp, sn);
        }
    }
    double f2p = 0.0, f2m = 0.0;
    if (sn >= 0.0) f2p = f2; else f2m = f2;

    double r1p = fmax(1.0, sv[0]), r1m = fmax(1.0, sv[1]);
    double r2p = fmax(1.0, sv[2]), r2m = fmax(1.0, sv[3]);
    r1m = ccf3d_rvisc(r1m, f1m, p.eta, dt);
    r1p = fmax(ccf3d_rvisc(r1p, f1p, p.eta, dt), r1m);
    r2m = ccf3d_rvisc(r2m, f2m, p.eta, dt);
    r2p = fmax(ccf3d_rvisc(r2p, f2p, p.eta, dt), r2m);

    double a1p = ccf3d_aparm(p.xt, p.e1, p.gf1p, el, isnap);
    double a1m = ccf3d_aparm(p.xc, p.e1, p.gf1m, el, isnap);
    double a2p = ccf3d_aparm(p.yt, p.e2, p.gf2p, el, isnap);
    double a2m = ccf3d_aparm(p.yc, p.e2, p.gf2m, el, isnap);
    double a6 = ccf3d_aparm(p.sl, p.g12, p.gf6, el, isnap);

    double d1p = ccf3d_dlaw(r1p, a1p, p.dmax);
    double d1m = ccf3d_dlaw(r1m, a1m, p.dmax);
    double d2p = ccf3d_dlaw(r2p, a2p, p.dmax);
    double d2m = ccf3d_dlaw(r2m, a2m, p.dmax);
    double d6r = ccf3d_dlaw(r2p, a6, p.dmax);
    double d6 = fmin(1.0 - (1.0 - d6r)*(1.0 - d1p), p.dmax);
    double d1 = (st[0] >= 0.0) ? d1p : d1m;
    double d2 = (st[1] >= 0.0) ? d2p : d2m;
    double d3 = (st[2] >= 0.0) ? d2p : d2m;

    sig[0] = (1.0 - d1)*st[0];
    sig[1] = (1.0 - d2)*st[1];
    sig[2] = (1.0 - d3)*st[2];
    sig[3] = (1.0 - d6)*st[3];
    sig[4] = (1.0 - d6)*st[4];
    sig[5] = (1.0 - d6)*st[5];

    double w = sv[17];
    for (int i = 0; i < 6; ++i) w = w + 0.5*(s0[i] + sig[i])*de[i];
    double ue = 0.0;
    for (int i = 0; i < 6; ++i) ue = ue + 0.5*sig[i]*eps[i];

    sv[0] = r1p; sv[1] = r1m; sv[2] = r2p; sv[3] = r2m;
    sv[4] = d1; sv[5] = d2; sv[6] = d3; sv[7] = d6;
    sv[8] = d1p; sv[9] = d1m; sv[10] = d2p; sv[11] = d2m;
    sv[12] = f1p; sv[13] = f1m; sv[14] = f2;
    sv[15] = alp*180.0/pi;
    sv[16] = psi*180.0/pi;
    sv[17] = w;
    sv[18] = w - ue;
    sv[19] = el;
    sv[20] = (double)isnap;
    sv[21] = p.phic*180.0/pi;
    sv[22] = p.phi0*180.0/pi;
    sv[23] = (d1 >= 0.99) ? 1.0 : 0.0;
}

// VUMAT wrapper (stepTime > 0), ccfcore order: start strain = SDV 25-30
FEX_HD inline void ccf3d_vumat(const CCF3DProps& p, const double de[6], const double s0[6],
                               double sv[31], double dt, double charlen, double s1[6])
{
    double e0[6];
    for (int i = 0; i < 6; ++i) e0[i] = sv[24 + i];
    ccf3d_core(p, e0, de, s0, sv, dt, charlen, s1);
    for (int i = 0; i < 6; ++i) sv[24 + i] = e0[i] + de[i];
    sv[30] = (sv[23] >= 0.5) ? 0.0 : 1.0;
}

#endif
