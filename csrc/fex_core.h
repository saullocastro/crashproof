// Fused explicit increment of C3D8 meshes: element, node predictor and node force routines,
// written once for host (g++, CPU tests) and device (nvcc). Mirrors fextorch/solver.py
// (the torch reference): mean-dilatation C3D8, GN / Jaumann frames, bulk viscosity,
// element deletion, materials iso elastic, J2 perfectly plastic, orthotropic, ccf3d.
#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define FEX_HD __host__ __device__
#else
#define FEX_HD
#endif

#ifdef FEX_HAVE_CCF3D
#include "ccf3d.cuh"
#endif

namespace fex {

constexpr int NS = 31;          // state variables per point (max over materials)
constexpr int MAXMAT = 4;

enum MatType : int { ISO = 0, J2 = 1, ORTHO = 2, CCF = 3 };

struct MatSlot {
    int type;
    int gn;                     // 1: Green-Naghdi frame, 0: Jaumann
    double lam, mu, sy;
    double C[36];               // orthotropic, VUMAT order, engineering shear in the strain
#ifdef FEX_HAVE_CCF3D
    CCF3DProps ccf;
#endif
};

struct Mats {
    MatSlot m[MAXMAT];
};

struct Arrays {
    // nodes
    const double* X0; double* u; double* du; double* v; double* a; double* rf; double* fint;
    const double* mass; const double* pval; const uint8_t* presc; double* wk;
    const int32_t* node_ptr; const int32_t* node_adj;
    // elements
    const int32_t* conn; const double* Q; const int32_t* emat; const double* rho_s; const double* cd;
    double* stress; double* le; double* sdv; double* Tj; double* ener;
    uint8_t* ipact; uint8_t* eact; double* fe; double* eie; double* evd;
    int ne, nn;
    double b1, b2;
    int del_any;
    const double* detJ0; double jdel; int del_inv;   // deletion of elements with an inverted point
};

FEX_HD inline void shape_deriv(int g, int a, double d[3]) {
    const double gp = 0.57735026918962576451;     // 1/sqrt(3)
    const double NX[8] = {-1., 1., 1., -1., -1., 1., 1., -1.};
    const double NY[8] = {-1., -1., 1., 1., -1., -1., 1., 1.};
    const double NZ[8] = {-1., -1., -1., -1., 1., 1., 1., 1.};
    double xi = (g % 2 == 1) ? gp : -gp;
    double eta = ((g / 2) % 2 == 1) ? gp : -gp;
    double zeta = (g >= 4) ? gp : -gp;
    d[0] = NX[a] * (1. + NY[a] * eta) * (1. + NZ[a] * zeta) / 8.;
    d[1] = NY[a] * (1. + NX[a] * xi) * (1. + NZ[a] * zeta) / 8.;
    d[2] = NZ[a] * (1. + NX[a] * xi) * (1. + NY[a] * eta) / 8.;
}

FEX_HD inline double inv3(const double* A, double* Ai) {
    double c00 = A[4] * A[8] - A[5] * A[7];
    double c01 = A[2] * A[7] - A[1] * A[8];
    double c02 = A[1] * A[5] - A[2] * A[4];
    double c10 = A[5] * A[6] - A[3] * A[8];
    double c11 = A[0] * A[8] - A[2] * A[6];
    double c12 = A[2] * A[3] - A[0] * A[5];
    double c20 = A[3] * A[7] - A[4] * A[6];
    double c21 = A[1] * A[6] - A[0] * A[7];
    double c22 = A[0] * A[4] - A[1] * A[3];
    double det = A[0] * c00 + A[1] * c10 + A[2] * c20;
    Ai[0] = c00 / det; Ai[1] = c01 / det; Ai[2] = c02 / det;
    Ai[3] = c10 / det; Ai[4] = c11 / det; Ai[5] = c12 / det;
    Ai[6] = c20 / det; Ai[7] = c21 / det; Ai[8] = c22 / det;
    return det;
}

FEX_HD inline void matmul3(const double* A, const double* B, double* C) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            C[3 * i + j] = A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j];
}

// scaled Newton polar rotation, 8 fixed iterations (as hex8.polar_rotation)
FEX_HD inline void polar_rotation(const double* F, double* R) {
    double Ri[9], Rn[9];
    for (int i = 0; i < 9; i++) R[i] = F[i];
    for (int it = 0; it < 8; it++) {
        double det = inv3(R, Ri);
        double gam = pow(fabs(det), -1.0 / 3.0);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                Rn[3 * i + j] = 0.5 * (gam * R[3 * i + j] + Ri[3 * j + i] / gam);
        for (int i = 0; i < 9; i++) R[i] = Rn[i];
    }
}

// gradients dN/dx (8 x 3) at Gauss point g for nodal coordinates x (8 x 3); returns det J
FEX_HD inline double gradients(const double* x, int g, double* dNdx) {
    double J[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, Ji[9], d[3];
    for (int a = 0; a < 8; a++) {
        shape_deriv(g, a, d);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) J[3 * i + j] += x[3 * a + i] * d[j];
    }
    double det = inv3(J, Ji);
    for (int a = 0; a < 8; a++) {
        shape_deriv(g, a, d);
        for (int i = 0; i < 3; i++)
            dNdx[3 * a + i] = d[0] * Ji[0 * 3 + i] + d[1] * Ji[1 * 3 + i] + d[2] * Ji[2 * 3 + i];
    }
    return det;
}

// material update in the corotational material frame, VUMAT order, tensor shear de
FEX_HD inline void material(const MatSlot& M, const double* de, const double* s0, double* sv, double dt,
                            double charlen, double* s1, double& ener) {
    if (M.type == ISO || M.type == J2) {
        double tr = de[0] + de[1] + de[2];
        double st[6];
        for (int i = 0; i < 6; i++) st[i] = s0[i] + 2. * M.mu * de[i];
        for (int i = 0; i < 3; i++) st[i] += M.lam * tr;
        if (M.type == ISO) {
            for (int i = 0; i < 6; i++) s1[i] = st[i];
            ener = 0.;
            return;
        }
        double p = (st[0] + st[1] + st[2]) / 3.;
        double s[6];
        for (int i = 0; i < 6; i++) s[i] = st[i];
        for (int i = 0; i < 3; i++) s[i] -= p;
        double q = sqrt(1.5 * (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + 2. * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5])));
        double fac = 1., dep = 0.;
        if (q > M.sy) {
            fac = M.sy / (q > 1e-300 ? q : 1e-300);
            dep = (q - M.sy) / (3. * M.mu);
        }
        for (int i = 0; i < 6; i++) s1[i] = s[i] * fac;
        for (int i = 0; i < 3; i++) s1[i] += p;
        sv[0] += dep;
        sv[1] += M.sy * dep;
        ener = sv[1];
        return;
    }
    if (M.type == ORTHO) {
        double ee[6];
        for (int i = 0; i < 6; i++) ee[i] = de[i] * (i < 3 ? 1. : 2.);
        for (int i = 0; i < 6; i++) {
            double acc = s0[i];
            for (int j = 0; j < 6; j++) acc += M.C[6 * i + j] * ee[j];
            s1[i] = acc;
        }
        ener = 0.;
        return;
    }
#ifdef FEX_HAVE_CCF3D
    if (M.type == CCF) {
        // solver (VUMAT) order 11,22,33,12,23,31 tensor shear -> ccfcore 11,22,33,12,13,23 engineering
        const int MAP[6] = {0, 1, 2, 3, 5, 4};
        double dec[6], s0c[6], s1c[6];
        for (int i = 0; i < 6; i++) {
            dec[i] = de[MAP[i]] * (i < 3 ? 1. : 2.);
            s0c[i] = s0[MAP[i]];
        }
        ccf3d_vumat(M.ccf, dec, s0c, sv, dt, charlen, s1c);
        for (int i = 0; i < 6; i++) s1[MAP[i]] = s1c[i];
        ener = sv[18];
        return;
    }
#endif
    for (int i = 0; i < 6; i++) s1[i] = s0[i];
    ener = 0.;
}

// ---------------------------------------------------------------------------------------
// node predictor: v(n+1/2), du, u(n+1)
FEX_HD inline void node_predict(const Arrays& A, int n, double dt, double dtavg, double amp) {
    for (int i = 0; i < 3; i++) {
        int d = 3 * n + i;
        double v = A.presc[d] ? (amp * A.pval[d] - A.u[d]) / dt : A.v[d] + dtavg * A.a[d];
        A.v[d] = v;
        A.du[d] = dt * v;
        A.u[d] += A.du[d];
    }
}

// node forces: fint (gathered in a fixed order), accelerations, reactions, external work
FEX_HD inline void node_force(const Arrays& A, int n, double ampdd) {
    double wk = 0.;
    for (int i = 0; i < 3; i++) {
        int d = 3 * n + i;
        double f = 0.;
        for (int k = A.node_ptr[n]; k < A.node_ptr[n + 1]; k++) f += A.fe[A.node_adj[k] + i];
        A.fint[d] = f;
        double acc, rf;
        if (A.presc[d]) {
            acc = ampdd * A.pval[d];
            rf = f + A.mass[n] * acc;
        } else {
            acc = -f / A.mass[n];
            rf = 0.;
        }
        wk += 0.5 * (rf + A.rf[d]) * A.du[d];
        A.a[d] = acc;
        A.rf[d] = rf;
    }
    A.wk[n] += wk;
}

// ---------------------------------------------------------------------------------------
FEX_HD inline void element(const Arrays& A, const Mats& MS, int e, double dt) {
    double* fe = A.fe + 24 * e;
    if (!A.eact[e]) {
        for (int k = 0; k < 24; k++) fe[k] = 0.;
        return;
    }
    const MatSlot& M = MS.m[A.emat[e]];
    double X[24], x[24], xm[24], dd[24];
    for (int a = 0; a < 8; a++) {
        int n = A.conn[8 * e + a];
        for (int i = 0; i < 3; i++) {
            X[3 * a + i] = A.X0[3 * n + i];
            dd[3 * a + i] = A.du[3 * n + i];
            x[3 * a + i] = X[3 * a + i] + A.u[3 * n + i];
            xm[3 * a + i] = x[3 * a + i] - 0.5 * dd[3 * a + i];
        }
    }
    double dNe[8 * 24], detE[8], dNm[24], detM[8];
    double VE = 0., VM = 0., trbar = 0.;
    double trg[8];
    double G[8][9];
    for (int g = 0; g < 8; g++) {
        detE[g] = gradients(x, g, dNe + 24 * g);
        VE += detE[g];
        detM[g] = gradients(xm, g, dNm);
        VM += detM[g];
        for (int k = 0; k < 9; k++) G[g][k] = 0.;
        for (int a = 0; a < 8; a++)
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) G[g][3 * i + j] += dd[3 * a + i] * dNm[3 * a + j];
        trg[g] = G[g][0] + G[g][4] + G[g][8];
        trbar += trg[g] * detM[g];
    }
    trbar /= VM;
    double dNbE[24];
    for (int k = 0; k < 24; k++) {
        double acc = 0.;
        for (int g = 0; g < 8; g++) acc += dNe[24 * g + k] * detE[g];
        dNbE[k] = acc / VE;
    }
    double Lc = cbrt(fabs(VE));
    const double* Qe = A.Q + 9 * e;
    double T[8][9], em[8][6], sold[8][6];
    double* st = A.stress + 48 * e;
    for (int g = 0; g < 8; g++) {
        double eps[9];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) eps[3 * i + j] = 0.5 * (G[g][3 * i + j] + G[g][3 * j + i]);
        double corr = (trbar - trg[g]) / 3.;
        eps[0] += corr; eps[4] += corr; eps[8] += corr;
        double* Tg = T[g];
        if (M.gn) {
            // F = dx/dX; Finv = dX/dx = sum_a X_a (x) dN_a/dx
            double Finv[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, F[9], R[9];
            for (int a = 0; a < 8; a++)
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) Finv[3 * i + j] += X[3 * a + i] * dNe[24 * g + 3 * a + j];
            inv3(Finv, F);
            polar_rotation(F, R);
            matmul3(R, Qe, Tg);
        } else {
            double W[9], Am[9], Ai[9], Bm[9], dR[9];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) W[3 * i + j] = 0.5 * (G[g][3 * i + j] - G[g][3 * j + i]);
            for (int k = 0; k < 9; k++) {
                double I = (k % 4 == 0) ? 1. : 0.;
                Am[k] = I - 0.5 * W[k];
                Bm[k] = I + 0.5 * W[k];
            }
            inv3(Am, Ai);
            matmul3(Ai, Bm, dR);
            double* Tj = A.Tj + 72 * e + 9 * g;
            matmul3(dR, Tj, Tg);
            for (int k = 0; k < 9; k++) Tj[k] = Tg[k];
        }
        // em = T^T eps T
        double tmp[9], m[9];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                tmp[3 * i + j] = eps[3 * i] * Tg[j] + eps[3 * i + 1] * Tg[3 + j] + eps[3 * i + 2] * Tg[6 + j];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                m[3 * i + j] = Tg[i] * tmp[j] + Tg[3 + i] * tmp[3 + j] + Tg[6 + i] * tmp[6 + j];
        em[g][0] = m[0]; em[g][1] = m[4]; em[g][2] = m[8];
        em[g][3] = m[1]; em[g][4] = m[5]; em[g][5] = m[2];
        double s1[6], en;
        for (int k = 0; k < 6; k++) sold[g][k] = st[6 * g + k];
        double* sv = A.sdv + (size_t)NS * (8 * e + g);
        material(M, em[g], sold[g], sv, dt, Lc, s1, en);
        for (int k = 0; k < 6; k++) {
            st[6 * g + k] = s1[k];
            A.le[48 * e + 6 * g + k] += em[g][k];
        }
        A.ener[8 * e + g] = en;
        if (M.type == CCF && !(sv[30] > 0.)) A.ipact[8 * e + g] = 0;
    }
    // deletion
    int nact = 0;
    for (int g = 0; g < 8; g++) nact += A.ipact[8 * e + g];
    if (A.del_any ? (nact < 8) : (nact == 0)) A.eact[e] = 0;
    if (A.del_inv)
        for (int g = 0; g < 8; g++)
            if (!(detE[g] > A.jdel * A.detJ0[8 * e + g])) A.eact[e] = 0;
    int ea = A.eact[e];
    for (int g = 0; g < 8; g++)
        if (!(A.ipact[8 * e + g] && ea))
            for (int k = 0; k < 6; k++) st[6 * g + k] = 0.;
    // internal energy increment
    double dW = 0.;
    for (int g = 0; g < 8; g++) {
        double acc = 0.;
        for (int k = 0; k < 6; k++) acc += (k < 3 ? 1. : 2.) * 0.5 * (sold[g][k] + st[6 * g + k]) * em[g][k];
        dW += acc * detM[g];
    }
    // bulk viscosity on the current length
    double sb = 0.;
    for (int k = 0; k < 24; k++) sb += (dNbE[k] * VE) * (dNbE[k] * VE);
    double Le = VE / sqrt(2. * sb);
    double edot = trbar / dt;
    double pbv = A.b1 * A.rho_s[e] * A.cd[e] * Le * edot;
    if (edot < 0.) pbv -= A.rho_s[e] * (A.b2 * Le * edot) * (A.b2 * Le * edot);
    if (!ea) pbv = 0.;
    A.eie[e] += dW;
    A.evd[e] += pbv * trbar * VM;
    if (!ea) {
        for (int k = 0; k < 24; k++) fe[k] = 0.;
        return;
    }
    double f[24];
    for (int k = 0; k < 24; k++) f[k] = 0.;
    for (int g = 0; g < 8; g++) {
        const double* s = st + 6 * g;
        double sm[9] = {s[0], s[3], s[5], s[3], s[1], s[4], s[5], s[4], s[2]};
        const double* Tg = T[g];
        double tmp[9], sg[9];
        // sg = T sm T^T
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                tmp[3 * i + j] = sm[3 * i] * Tg[3 * j] + sm[3 * i + 1] * Tg[3 * j + 1] + sm[3 * i + 2] * Tg[3 * j + 2];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                sg[3 * i + j] = Tg[3 * i] * tmp[j] + Tg[3 * i + 1] * tmp[3 + j] + Tg[3 * i + 2] * tmp[6 + j];
        sg[0] += pbv; sg[4] += pbv; sg[8] += pbv;
        double pm = (sg[0] + sg[4] + sg[8]) / 3.;
        const double* dn = dNe + 24 * g;
        for (int a = 0; a < 8; a++)
            for (int i = 0; i < 3; i++)
                f[3 * a + i] += (sg[3 * i] * dn[3 * a] + sg[3 * i + 1] * dn[3 * a + 1] + sg[3 * i + 2] * dn[3 * a + 2]
                                 - pm * dn[3 * a + i] + pm * dNbE[3 * a + i]) * detE[g];
    }
    for (int k = 0; k < 24; k++) fe[k] = f[k];
}

FEX_HD inline void smooth_step(double t, double T, double& amp, double& ampdd) {
    double s = t / T;
    if (s <= 0.) { amp = 0.; ampdd = 0.; return; }
    if (s >= 1.) { amp = 1.; ampdd = 0.; return; }
    amp = s * s * s * (10. - 15. * s + 6. * s * s);
    ampdd = (60. * s - 180. * s * s + 120. * s * s * s) / (T * T);
}

}  // namespace fex
