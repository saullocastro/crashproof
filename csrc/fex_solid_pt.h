// =======================================================================================
// fex_solid_pt.h: the point solids of crashproof/explicit/tetpenta.py (_PointSolid.forces,
// stable_dt_current) for the compiled path, one element per thread: Tet4 with the average
// nodal pressure (pressure = 'nodal'), the composite ten-node tetrahedron Tet10M and the
// six-node wedge Penta6, with both stress updates, the mean dilatation (volumetric = 'mean'),
// erosion 'any' / 'all' and the point materials of fex_solid.h (mat_update).
//
// Line-by-line port of the torch reference (the theory and references are in the docstrings
// of Tet4, Tet10M, Penta6 and _PointSolid); the order of the operations follows the torch
// expressions. Differences of round-off size: the sums inside einsum, the 4 x 4 inverse and
// solve of Tet10M (LU in torch, Gauss-Jordan here), the Jaumann rotation (solve in torch,
// adjugate here) and the mean of the four nodal pressures.
//
// The average nodal pressure needs the pressures of the neighbouring elements, so a Tet4
// block with pressure = 'nodal' runs in three passes: pt_element(phase 1) updates the
// material and stores p V and V per element; pt_nodal_pressure sums them at the nodes (the
// fixed order of index_add_ over the flattened connectivity, from zero); pt_element(phase 2)
// finishes the element with the averaged pressure. Other blocks run pt_element(phase 0).
//
// Flat arrays (PtArrays), ne elements, ng points, nen nodes per element:
//   conn (ne, nen) int32; nlist, nptr, nadj: CSR rows nen e + a of each block node
//   sig, sig_loc (ne, ng, 6); sv (ne, ng, nsv); dp (ne, ng) (_dp); eint, evd (2 ne: bv_work), edis, edmd,
//   V (ne,); active (ne,), failed (ne, ng) bool;  V0 (ne,), J0i (ne, 3, 3), mfrac (ne, nen)
//   set-up values; tab  hardening / damage tables (SolidMat); gt  element tables:
//     Tet10M  msab (12, 4, 4), rs (12, 4), lam (4, 4) (tetpenta._tet10_tables)
//     Penta6  dNg (6, 6, 3), dN0 (6, 3) (Penta6._tables)
//   fe (ne, nen, 3), dte (ne,)  out;  wk (ne, ng, 27), pv, vv (ne,), pa (nn,)  work of the
//   nodal pressure;  gradX (ne, ng, nen, 3) reference gradients (hyperelastic materials)
// =======================================================================================
#pragma once

namespace fexv {

// Point-solid settings.
//   kind  0 Tet4, 1 Tet10M, 2 Penta6, 3 C3D10M (wk: its hourglass state (ne, 4, 7));  nen, ng  nodes and points per element
//   su  0 'corotational', 1 'jaumann';  bvf  0 'radioss', 1 'abaqus', + 2 for bv_energy
//   'trapezoid';  ero  0 'any', 1 'all'
//   vol  0 'point', 1 'mean';  nodal  1: Tet4 pressure = 'nodal'
//   b_lin, b_quad, cs, dtf  bulk viscosity, sqrt(wave_modulus / rho), sqrt(1 + b_lin^2) - b_lin
struct PtParams {
    int ne, nsv, kind, nen, ng, su, bvf, ero, vol, nodal, sb;   // sb 1: dt_bound = 'element' (fex_step_bound.h)
    double b_lin, b_quad, cs, dtf;
    SolidMat m;
};

struct PtArrays : fexb::DesignRows {
    const double *X0, *u, *v;
    double* fint;
    const int32_t* conn;
    const int32_t *nlist, *nptr, *nadj;
    int nb;
    double *sig, *sig_loc, *sv, *dp, *eint, *evd, *edis, *edmd, *V;
    bool *active, *failed;
    const double *V0, *J0i, *mfrac, *tab, *gt;
    double *fe, *dte, *wk, *pv, *vv, *pa;
    const double* gradX;    // (ne, ng, nen, 3) reference gradients of the points (hyperelastic)
};

// pt_F: deformation gradient of point g of element e (_PointSolid.deformation_gradient).
// Parameters:
//   x   (NEN, 3) current nodal positions, global axes
//   V1  current volume of the element (read with vol = 1)
//   E1  (9,) axes of the corotational frame, read in the corotational update only
//   F   out, (9,) row-major
// Notes:
//   F = sum_a x_a (x) gradX_a with the reference gradients of the point. With the mean dilatation
//   (vol = 1) F is multiplied by (Jb / det F)^(1/3), Jb = V1 / V0 (factor 1 for det F <= 0): the
//   finite-strain form of the mean dilatation. In the corotational update the result is E1^T F.
// References:
//   tetpenta.py, _PointSolid.deformation_gradient (torch reference).
//   de Souza Neto, Peric, Dutko and Owen 1996 (cited there).
template <int NEN, int NG>
FEX_HD inline void pt_F(const PtParams& P, const PtArrays& S, int e, int g, const double x[NEN][3], double V1,
                        const double* E1, double* F) {
    const double* gX = S.gradX + 3 * NEN * (NG * e + g);
    double G[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double s = 0.;
            for (int a = 0; a < NEN; a++) s += x[a][i] * gX[3 * a + j];
            G[3 * i + j] = s;
        }
    if (P.vol == 1) {
        double J = det3(G);
        double Jb = V1 / S.V0[e];
        double r = J > 0 ? Jb / J : 1.;
        double c = pow(r, 1. / 3.);
        for (int k = 0; k < 9; k++) G[k] = G[k] * c;
    }
    if (P.su == 0) {
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) F[3 * i + j] = E1[i] * G[j] + E1[3 + i] * G[3 + j] + E1[6 + i] * G[6 + j];
    } else {
        for (int k = 0; k < 9; k++) F[k] = G[k];
    }
}

constexpr int PTWK = 27;        // work entries per point of the nodal pressure

// solve4: solution of A X = B by Gauss-Jordan elimination with partial pivoting.
// Parameters:
//   A   in, (4, 4) row-major; destroyed
//   B   in/out, (4, nb) row-major right-hand sides, overwritten by X
//   nb  number of right-hand sides
// Notes: no check of a zero pivot (a singular matrix gives inf or nan).
// References: none (elementary algebra).
FEX_HD inline void solve4(double* A, double* B, int nb) {
    for (int c = 0; c < 4; c++) {
        int p = c;
        double best = fabs(A[4 * c + c]);
        for (int r = c + 1; r < 4; r++)
            if (fabs(A[4 * r + c]) > best) { best = fabs(A[4 * r + c]); p = r; }
        if (p != c) {
            for (int k = 0; k < 4; k++) { double t = A[4 * c + k]; A[4 * c + k] = A[4 * p + k]; A[4 * p + k] = t; }
            for (int k = 0; k < nb; k++) { double t = B[nb * c + k]; B[nb * c + k] = B[nb * p + k]; B[nb * p + k] = t; }
        }
        double piv = A[4 * c + c];
        for (int r = 0; r < 4; r++) {
            if (r == c) continue;
            double f = A[4 * r + c] / piv;
            if (f == 0.) continue;
            for (int k = c; k < 4; k++) A[4 * r + k] -= f * A[4 * c + k];
            for (int k = 0; k < nb; k++) B[nb * r + k] -= f * B[nb * c + k];
        }
    }
    for (int r = 0; r < 4; r++)
        for (int k = 0; k < nb; k++) B[nb * r + k] /= A[4 * r + r];
}

// tet10_geom: point gradient vectors and weights of the composite tetrahedron (Tet10M._geom).
// Parameters:
//   gt  tables msab (12, 4, 4), rs (12, 4), lam (4, 4)
//   x   (10, 3) nodal positions, corners first, then the mid-edge nodes
//   B   out, (4, 10, 3) gradient vectors B_gI = W_g grad N_I [length^2]
//   W   out, (4,) point weights [length^3]
//   returns false when a sub-tetrahedron volume or a weight is not positive
// Notes:
//   An eleventh node at the mean of the six mid-edge nodes splits the element into the twelve
//   linear sub-tetrahedra ST, with volumes V_s and gradient vectors b^s. Their constant
//   gradients are projected in L2 on the fields linear in the barycentric coordinates lambda_a:
//     M_ab = sum_s V_s msab[s][a][b],  msab the means of lambda_a lambda_b, rs those of lambda_a
//     C = lam M^-1,  A_gs = sum_a C_ga rs_sa,  B_gI = W_g sum_s A_gs b^s_I
//   with lam[g][a] = lambda_a at point g. The weights solve sum_g W_g lam[g][a] = sum_b M_ab.
//   The share of the eleventh node goes to the mid-edge nodes, one sixth each. M is replaced by
//   the identity when a sub-tetrahedron is not positive.
// References:
//   tetpenta.py, Tet10M._geom (torch reference).
//   Thoutireddy, P., Molinari, J. F., Repetto, E. A. and Ortiz, M., Tetrahedral composite finite
//   elements, Int. J. Numer. Methods Eng. 53(6), 1337-1351, 2002.
FEX_HD inline bool tet10_geom(const double* gt, const double x[10][3], double B[4][10][3], double W[4]) {
    const int ST[12][4] = {{0, 4, 6, 7}, {1, 5, 4, 8}, {2, 6, 5, 9}, {3, 8, 7, 9},
                           {4, 6, 7, 10}, {4, 8, 5, 10}, {6, 5, 9, 10}, {7, 9, 8, 10},
                           {4, 5, 6, 10}, {4, 7, 8, 10}, {6, 9, 7, 10}, {5, 8, 9, 10}};
    const double* msab = gt;
    const double* rs = gt + 192;
    const double* lam = gt + 240;
    double xc[3];
    for (int i = 0; i < 3; i++) {
        double s = 0.;
        for (int a = 4; a < 10; a++) s += x[a][i];
        xc[i] = s / 6.;
    }
    double Vs[12], bs[12][4][3];
    bool ok = true;
    for (int s = 0; s < 12; s++) {
        double P[4][3];
        for (int k = 0; k < 4; k++)
            for (int i = 0; i < 3; i++) P[k][i] = ST[s][k] == 10 ? xc[i] : x[ST[s][k]][i];
        Vs[s] = tet_geom(P, bs[s]);
        ok = ok && Vs[s] > 0;
    }
    double M[16], rhs[4];
    for (int a = 0; a < 4; a++)
        for (int b = 0; b < 4; b++) {
            double t = 0.;
            for (int s = 0; s < 12; s++) t += Vs[s] * msab[16 * s + 4 * a + b];
            M[4 * a + b] = ok ? t : (a == b ? 1. : 0.);
        }
    for (int a = 0; a < 4; a++) rhs[a] = ((M[4 * a] + M[4 * a + 1]) + M[4 * a + 2]) + M[4 * a + 3];
    // C = lam M^-1: solve M^T C^T = lam^T
    double MT[16], CT[16];
    for (int a = 0; a < 4; a++)
        for (int b = 0; b < 4; b++) { MT[4 * a + b] = M[4 * b + a]; CT[4 * a + b] = lam[4 * b + a]; }
    solve4(MT, CT, 4);
    // W: lam^T W = rhs
    double LT[16];
    for (int a = 0; a < 4; a++)
        for (int g = 0; g < 4; g++) LT[4 * a + g] = lam[4 * g + a];
    solve4(LT, rhs, 1);
    for (int g = 0; g < 4; g++) { W[g] = rhs[g]; ok = ok && W[g] > 0; }
    // A[g][s] = sum_a C[g][a] rs[s][a]; T[g][n] = sum_s A[g][s] b^s_n (11 nodes)
    for (int g = 0; g < 4; g++) {
        double T[11][3];
        for (int n = 0; n < 11; n++) T[n][0] = T[n][1] = T[n][2] = 0.;
        for (int s = 0; s < 12; s++) {
            double A = 0.;
            for (int a = 0; a < 4; a++) A += CT[4 * a + g] * rs[4 * s + a];
            for (int k = 0; k < 4; k++)
                for (int i = 0; i < 3; i++) T[ST[s][k]][i] += A * bs[s][k][i];
        }
        for (int m = 0; m < 10; m++)
            for (int i = 0; i < 3; i++) B[g][m][i] = W[g] * (m >= 4 ? T[m][i] + T[10][i] * (1. / 6.) : T[m][i]);
    }
    return ok;
}

// penta_geom: point gradient vectors and weights of the wedge (Penta6._geom).
// Parameters:
//   gt  table dNg (6, 6, 3), shape derivatives at the six points
//   x   (6, 3) nodal positions
//   B   out, (6, 6, 3) gradient vectors B_gI = W_g grad N_I [length^2]
//   W   out, (6,) point weights [length^3]
//   returns false when a Jacobian determinant is not positive
// Notes: W_g = det J_g / 6 and B_gI = adj(J_g)^T dN_I / 6 at the 3 x 2 points of the wedge.
// References:
//   tetpenta.py, Penta6._geom (torch reference).
FEX_HD inline bool penta_geom(const double* gt, const double x[6][3], double B[6][6][3], double W[6]) {
    bool ok = true;
    for (int g = 0; g < 6; g++) {
        const double* dN = gt + 18 * g;
        double J[9], adj[9];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                double s = 0.;
                for (int a = 0; a < 6; a++) s += x[a][i] * dN[3 * a + j];
                J[3 * i + j] = s;
            }
        double det = det3(J);
        adjugate(J, adj);
        for (int a = 0; a < 6; a++)
            for (int i = 0; i < 3; i++)
                B[g][a][i] = (dN[3 * a] * adj[i] + dN[3 * a + 1] * adj[3 + i] + dN[3 * a + 2] * adj[6 + i]) / 6.;
        W[g] = det / 6.;
        ok = ok && det > 0;
    }
    return ok;
}

template <int NEN, int NG>
FEX_HD inline bool pt_geom(int kind, const double* gt, const double x[NEN][3], double B[NG][NEN][3], double W[NG]);

// pt_geom<4, 1>: gradient vectors and volume of Tet4 (tet_geom); false for W <= 0.
// Notes: kind and gt are not used.
// References:
//   tetpenta.py, Tet4._geom (torch reference).
template <>
FEX_HD inline bool pt_geom<4, 1>(int kind, const double* gt, const double x[4][3], double B[1][4][3], double W[1]) {
    W[0] = tet_geom(x, B[0]);
    return W[0] > 0;
}

// pt_geom<10, 4>: gradient vectors and weights of Tet10M (tet10_geom).
// Notes: kind is not used.
// References:
//   tetpenta.py, Tet10M._geom (torch reference).
template <>
FEX_HD inline bool pt_geom<10, 4>(int kind, const double* gt, const double x[10][3], double B[4][10][3],
                                  double W[4]) {
    return tet10_geom(gt, x, B, W);
}

// pt_geom<6, 6>: gradient vectors and weights of Penta6 (penta_geom).
// Notes: kind is not used.
// References:
//   tetpenta.py, Penta6._geom (torch reference).
template <>
FEX_HD inline bool pt_geom<6, 6>(int kind, const double* gt, const double x[6][3], double B[6][6][3], double W[6]) {
    return penta_geom(gt, x, B, W);
}

// pt_geom<11, 4>: C3D10M (fex_c3d10m.h).
// Notes: kind and gt are not used.
// References:
//   c3d10m.py, C3D10M._geom (torch reference).
template <>
FEX_HD inline bool pt_geom<11, 4>(int kind, const double* gt, const double x[11][3], double B[4][11][3], double W[4]) {
    sb::qt_geo<double>(x, B, W);
    return W[0] > 0 && W[1] > 0 && W[2] > 0 && W[3] > 0;
}

// pt_frame: rotation R of the corotational frame of element e (_PointSolid._frame).
// Parameters:
//   act  false: the unit matrix, the shape of a deleted element may have no rotation (hex_frame)
//   x  (NEN, 3) nodal positions
//   R  out, (9,) row-major, frame axes as columns
// Notes:
//   R = rotation of the polar decomposition of C J0^-1. C is the corner Jacobian: the columns
//   x_k - x_0 (Tet4, Tet10M) or the Jacobian of the table dN0 at the centre (Penta6).
// References:
//   tetpenta.py, _PointSolid._frame, _corner_jacobian (torch reference).
template <int NEN>
FEX_HD inline void pt_frame(const PtParams& P, const PtArrays& S, int e, bool act, const double x[NEN][3], double R[9]) {
    double C[9], F[9];
    if (P.kind == 2) {
        const double* dN0 = S.gt + 108;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                double s = 0.;
                for (int a = 0; a < NEN; a++) s += x[a][i] * dN0[3 * a + j];
                C[3 * i + j] = s;
            }
    } else {
        for (int i = 0; i < 3; i++)
            for (int k = 0; k < 3; k++) C[3 * i + k] = x[k + 1][i] - x[0][i];
    }
    matmul3(C, S.J0i + 9 * e, F);
    if (!act) for (int k = 0; k < 9; k++) F[k] = k % 4 == 0 ? 1. : 0.;
    polar_rotation(F, R);
}

// pt_char_length: characteristic length of an element with NG points (_PointSolid.char_length).
// Parameters:
//   B   (NG, NEN, 3) point gradient vectors [length^2];  W  (NG,) point volumes [length^3]
//   mf  (NEN,) lumped masses per unit density [length^3]
// Notes:
//   L = 2 / sqrt(sum_g sum_I |B_gI|^2 / (W_g m_I)), from a bound of the largest frequency of the
//   element: omega_max <= 2 c / L. A point with W_g <= 0 adds nothing to the sum.
// References:
//   tetpenta.py, _PointSolid.char_length, Notes of Tet4 (torch reference).
template <int NEN, int NG>
FEX_HD inline double pt_char_length(const double B[NG][NEN][3], const double* W, const double* mf) {
    double s = 0.;
    for (int g = 0; g < NG; g++) {
        double Wc = W[g] > 0 ? W[g] : INFINITY;
        for (int a = 0; a < NEN; a++)
            s += (B[g][a][0] * B[g][a][0] + B[g][a][1] * B[g][a][1] + B[g][a][2] * B[g][a][2]) / (Wc * mf[a]);
    }
    return 2. / sqrt(s);
}

// pt_element: forces, stresses, state and energies of element e (_PointSolid.forces).
// Parameters:
//   dt, alpha  increment and coefficient of the strain-rate filter
//   phase      0: the whole element; Tet4 nodal pressure: 1 up to the material pressure (state,
//              work, p V and V), 2 the rest with the averaged pressure S.pa
// Notes:
//   1. Geometry at the middle and the end of the increment, xm = x1 - dt v / 2. The element is
//      active if it was and all the point volumes are positive.
//   2. H_g = sum_I du_I (x) B_gI / W_g at mid-increment. Mean dilatation (vol = 1): tr H_g is
//      replaced by sum_I du_I . sum_g B_gI / V.
//   3. Strain increment sym(Em^T H Em) and local stress (corotational), or sym(H) and the
//      stress rotated by dR = (1 - w/2)^-1 (1 + w/2), w = skew(H) (Jaumann).
//   4. Material update of every point (mat_update). An inactive element keeps stress and state.
//   5. Pressure of the forces: that of the point, the mean of the nodal pressures (nodal) and
//      its volume mean (vol = 1), applied as an isotropic shift dp of the material stress.
//   6. Bulk viscosity pressure q from the mean volumetric rate ev, the current density and L:
//      q = rho ad L (b_quad^2 ad L + b_lin c), ad = max(0, -ev) (radioss), or
//      q = -b_lin rho c L ev + rho (b_quad L ev)^2 [ev < 0] (abaqus).
//   7. Forces f_I = sum_g (sig_g + dp_g 1) B_gI - q sum_g B_gI on the end geometry.
//   8. Internal energy: trapezoidal work of the stresses of the forces on the mid-increment
//      volumes, plus the bulk viscosity work (bv_work).
//   9. Deletion when any (ero 0) or all (ero 1) of the points are flagged.
//   The element length of the failure criteria is V0^(1/3).
// References:
//   tetpenta.py, _PointSolid.forces, Tet4, Tet10M, Penta6 (torch reference).
//   Bonet, J. and Burton, A. J., A simple average nodal pressure tetrahedral element for
//   incompressible and nearly incompressible dynamic explicit applications, Commun. Numer.
//   Methods Eng. 14(5), 437-449, 1998 (nodal pressure).
//   Hughes, T. J. R., Generalization of selective integration procedures to anisotropic and
//   nonlinear media, Int. J. Numer. Methods Eng. 15(9), 1413-1418, 1980 (mean dilatation).
//   Hughes, T. J. R. and Winget, J., Finite rotation effects in numerical integration of rate
//   constitutive equations arising in large-deformation analysis, Int. J. Numer. Methods Eng.
//   15(12), 1862-1867, 1980 (Jaumann update).
template <int NEN, int NG>
FEX_HD inline void pt_element(const PtParams& P, const PtArrays& S, int e, double dt, double alpha, int phase) {
    const int32_t* cn = S.conn + NEN * e;
    double ve[NEN][3], x1[NEN][3], du[NEN][3], xm[NEN][3];
    for (int a = 0; a < NEN; a++) {
        int n = cn[a];
        for (int i = 0; i < 3; i++) {
            ve[a][i] = S.v[3 * n + i];
            x1[a][i] = S.X0[3 * n + i] + S.u[3 * n + i];
            du[a][i] = dt * ve[a][i];
            xm[a][i] = x1[a][i] - 0.5 * du[a][i];
        }
    }
    double Bm[NG][NEN][3], B1[NG][NEN][3], Wm0[NG], W10[NG];
    bool okm = pt_geom<NEN, NG>(P.kind, S.gt, xm, Bm, Wm0);
    bool ok1 = pt_geom<NEN, NG>(P.kind, S.gt, x1, B1, W10);
    bool act = S.active[e] && okm && ok1;
    double actf = act ? 1. : 0.;
    double Wm[NG], W1[NG], Vm = 0., V1 = 0.;
    for (int g = 0; g < NG; g++) {
        Wm[g] = act ? Wm0[g] : 1.;
        W1[g] = act ? W10[g] : 1.;
        Vm += Wm[g];
        V1 += W1[g];
    }
    double H[NG][9];
    for (int g = 0; g < NG; g++)
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                double s = 0.;
                for (int a = 0; a < NEN; a++) s += du[a][i] * Bm[g][a][j];
                H[g][3 * i + j] = s / Wm[g];
            }
    if (P.vol == 1) {
        double trb = 0.;
        for (int a = 0; a < NEN; a++)
            for (int i = 0; i < 3; i++) {
                double bb = 0.;
                for (int g = 0; g < NG; g++) bb += Bm[g][a][i];
                trb += du[a][i] * bb;
            }
        trb = trb / Vm;
        for (int g = 0; g < NG; g++) {
            double trg = (H[g][0] + H[g][4]) + H[g][8];
            double c = (trb - trg) / 3.;
            H[g][0] += c; H[g][4] += c; H[g][8] += c;
        }
    }
    for (int g = 0; g < NG; g++)
        for (int k = 0; k < 9; k++) H[g][k] = H[g][k] * actf;
    const SolidMat& M = P.m;
    const int ns = P.nsv;
    double sold[NG][6], snew[NG][6], deps[NG][6], Sg[NG][9];
    bool fl[NG];
    if (phase == 2) {
        for (int g = 0; g < NG; g++) {
            const double* w = S.wk + PTWK * (NG * e + g);
            for (int i = 0; i < 6; i++) { sold[g][i] = w[i]; snew[g][i] = w[6 + i]; deps[g][i] = w[12 + i]; }
            for (int k = 0; k < 9; k++) Sg[g][k] = w[18 + k];
            fl[g] = S.failed[NG * e + g];
        }
    } else {
        double Em[9], E1[9];
        if (P.su == 0) {
            pt_frame<NEN>(P, S, e, act, xm, Em);
            pt_frame<NEN>(P, S, e, act, x1, E1);
        }
        for (int g = 0; g < NG; g++) {
            double* sg = S.sig + 6 * (NG * e + g);
            double* sl = S.sig_loc + 6 * (NG * e + g);
            if (P.su == 0) {
                double T1[9], Hl[9];
                const double* Hg = H[g];
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++)
                        T1[3 * i + j] = Em[i] * Hg[j] + Em[3 + i] * Hg[3 + j] + Em[6 + i] * Hg[6 + j];
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++)
                        Hl[3 * i + j] = T1[3 * i] * Em[j] + T1[3 * i + 1] * Em[3 + j] + T1[3 * i + 2] * Em[6 + j];
                voigt_sym(Hl, deps[g]);
                for (int i = 0; i < 6; i++) sold[g][i] = sl[i];
            } else {
                double A[9], Bq[9], Ai[9], dR[9], T[9], Sr[9];
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) {
                        double w = 0.5 * (H[g][3 * i + j] - H[g][3 * j + i]);
                        double I = i == j ? 1. : 0.;
                        A[3 * i + j] = I - 0.5 * w;
                        Bq[3 * i + j] = I + 0.5 * w;
                    }
                inv3(A, Ai);
                matmul3(Ai, Bq, dR);
                if (M.type == 3) rotate_sv(M, dR, S.sv + ns * (NG * e + g));
                tensor_of(sg, T);
                rotate_t(dR, T, Sr);
                sold[g][0] = Sr[0]; sold[g][1] = Sr[4]; sold[g][2] = Sr[8];
                sold[g][3] = Sr[1]; sold[g][4] = Sr[5]; sold[g][5] = Sr[2];
                voigt_sym(H[g], deps[g]);
            }
        }
        double clen = (M.x.fm && M.x.csrc == 1) ? pow(S.V0[e], 1. / 3.) : -1.;
        double ded = 0., dmdsum = 0.;
        for (int g = 0; g < NG; g++) {
            double* sv = S.sv + ns * (NG * e + g);
            double svz[4] = {0., 0., 0., 0.}, sv1[MAXSVS], dener, dmd;
            double F[9] = {1., 0., 0., 0., 1., 0., 0., 0., 1.};
            if (M.type == 2 && act) pt_F<NEN, NG>(P, S, e, g, x1, V1, E1, F);
            mat_update(M, S.tab, deps[g], sold[g], ns ? sv : svz, dt, alpha, clen, snew[g], sv1, dener, dmd, F);
            if (!act) {
                for (int i = 0; i < 6; i++) snew[g][i] = sold[g][i];
            } else {
                for (int k = 0; k < ns; k++) sv[k] = sv1[k];
            }
            fl[g] = ns ? mat_delete(M, sv) : false;
            ded += Wm[g] * dener * actf;
            dmdsum += Wm[g] * dmd * actf;
        }
        if (M.x.fm && M.x.npts > 1) {     // FailureMaterial with npts = ng: element decision
            bool any = false;
            for (int g = 0; g < NG; g++) any = any || fl[g];
            for (int g = 0; g < NG; g++) fl[g] = any;
        }
        for (int g = 0; g < NG; g++) S.failed[NG * e + g] = fl[g];
        S.edis[e] = S.edis[e] + ded;
        if (M.x.fm) S.edmd[e] = S.edmd[e] + dmdsum;
        for (int g = 0; g < NG; g++) {
            double Ts[9];
            tensor_of(snew[g], Ts);
            if (P.su == 0) {
                double* sl = S.sig_loc + 6 * (NG * e + g);
                for (int i = 0; i < 6; i++) sl[i] = snew[g][i];
                rotate_t(E1, Ts, Sg[g]);
            } else {
                for (int k = 0; k < 9; k++) Sg[g][k] = Ts[k];
            }
            if (act) {
                double* sg = S.sig + 6 * (NG * e + g);
                sg[0] = Sg[g][0]; sg[1] = Sg[g][4]; sg[2] = Sg[g][8];
                sg[3] = Sg[g][1]; sg[4] = Sg[g][5]; sg[5] = Sg[g][2];
            }
        }
        if (phase == 1) {
            for (int g = 0; g < NG; g++) {
                double* w = S.wk + PTWK * (NG * e + g);
                for (int i = 0; i < 6; i++) { w[i] = sold[g][i]; w[6 + i] = snew[g][i]; w[12 + i] = deps[g][i]; }
                for (int k = 0; k < 9; k++) w[18 + k] = Sg[g][k];
            }
            double p = (Sg[0][0] + Sg[0][4] + Sg[0][8]) / 3.;
            double Vn = W1[0] * actf;
            S.pv[e] = p * Vn;
            S.vv[e] = Vn;
            return;
        }
    }
    // pressure used in the forces: an isotropic shift dp of the material stress
    double p[NG], pf[NG], dp[NG];
    for (int g = 0; g < NG; g++) {
        p[g] = (Sg[g][0] + Sg[g][4] + Sg[g][8]) / 3.;
        pf[g] = p[g];
    }
    if (P.nodal) {
        double s = 0.;
        for (int a = 0; a < NEN; a++) s += S.pa[cn[a]];
        for (int g = 0; g < NG; g++) pf[g] = s / (double)NEN;
    }
    if (P.vol == 1) {
        double s = 0.;
        for (int g = 0; g < NG; g++) s += W1[g] * pf[g];
        s = s / V1;
        for (int g = 0; g < NG; g++) pf[g] = s;
    }
    double dW = 0.;
    for (int g = 0; g < NG; g++) {
        double dpo = S.dp[NG * e + g];
        dp[g] = act ? pf[g] - p[g] : dpo;
        double acc = 0.;
        for (int i = 0; i < 6; i++) {
            double w = i < 3 ? 1. : 0.;
            double sou = sold[g][i] + dpo * w, snu = snew[g][i] + dp[g] * w;
            acc += 0.5 * (sou + snu) * deps[g][i];
        }
        dW += Wm[g] * acc;
    }
    dW = dW * actf;
    for (int g = 0; g < NG; g++) S.dp[NG * e + g] = dp[g];
    // bulk viscosity on the mean volumetric rate
    double rho = M.rho * S.V0[e] / V1;
    double ev = 0.;
    for (int g = 0; g < NG; g++) ev += Wm[g] * ((H[g][0] + H[g][4]) + H[g][8]);
    ev = ev / Vm / dt;
    double L = act ? pt_char_length<NEN, NG>(B1, W1, S.mfrac + NEN * e) : 1.;
    double cs = P.cs, q;
    if ((P.bvf & 1) == 0) {
        double ad = -ev > 0. ? -ev : 0.;
        q = rho * ad * L * (P.b_quad * P.b_quad * ad * L + P.b_lin * cs);
    } else {
        q = -P.b_lin * rho * cs * L * ev + rho * sq(P.b_quad * L * ev) * (ev < 0 ? 1. : 0.);
    }
    q = q * actf;
    double dvd = bv_work(P.bvf >= 2, S.evd, P.ne, e, q, ev, dt, Vm, actf);
    S.evd[e] = S.evd[e] + dvd;
    double* fo = S.fe + 3 * NEN * e;
    for (int a = 0; a < NEN; a++)
        for (int i = 0; i < 3; i++) {
            double f = 0., bb = 0.;
            for (int g = 0; g < NG; g++) {
                const double* Sgg = Sg[g];
                f += (Sgg[3 * i] + (i == 0 ? dp[g] : 0.)) * B1[g][a][0]
                     + (Sgg[3 * i + 1] + (i == 1 ? dp[g] : 0.)) * B1[g][a][1]
                     + (Sgg[3 * i + 2] + (i == 2 ? dp[g] : 0.)) * B1[g][a][2];
                bb += B1[g][a][i];
            }
            fo[3 * a + i] = (f - q * bb) * actf;
        }
    double dEh = 0.;
    if constexpr (NEN == 11) {                          // hourglass control of C3D10M
        const bool J2 = M.type == 1;
        for (int g = 0; g < NG && act; g++) {
            double* st = S.wk + sb::QT_HG * (long)e + 7 * g;
            const double* sv = S.sv + ns * (NG * (long)e + g);
            if (ns) st[6] = sb::hh_hard<double>(M.E, M.G, J2 ? hard_slope(M, S.tab, sv) : 0., sv[0], sb::hh_modulus<double>(M.G, deps[g], sold[g], snew[g]), st[6], J2 && M.htype == 1);
            dEh += sb::qt_hourglass<double>(S.gt, g, x1, ve, B1[g], W1[g], M.G / 216. * fmax(st[6], sb::HH_FLOOR_ENHANCED), sb::HH_NOISE * M.G * V1, dt, st, (double (*)[3])fo);
        }
    }
    S.eint[e] = S.eint[e] + dW + dvd + dEh;
    if (act) S.V[e] = V1;
    bool dead = P.ero == 0 ? false : true;
    for (int g = 0; g < NG; g++) dead = P.ero == 0 ? (dead || fl[g]) : (dead && fl[g]);
    S.active[e] = act && !dead;
}

// pt_nodal_pressure: average pressure at the block node j (Tet4._pressure_for_forces).
// Parameters:
//   nen  nodes per element, to get the element of a row of nadj
//   j    index in nlist;  S.pv, S.vv in, p V and V of the elements;  S.pa out
// Notes:
//   p_a = sum_e V_e p_e / sum_e V_e over the elements of the node, in the fixed order of nadj;
//   inactive elements have V = 0. A node without active elements gets 0.
// References:
//   tetpenta.py, Tet4._pressure_for_forces (torch reference).
//   Bonet, J. and Burton, A. J., A simple average nodal pressure tetrahedral element for
//   incompressible and nearly incompressible dynamic explicit applications, Commun. Numer.
//   Methods Eng. 14(5), 437-449, 1998.
FEX_HD inline void pt_nodal_pressure(const PtArrays& S, int nen, int j) {
    double num = 0., den = 0.;
    for (int k = S.nptr[j]; k < S.nptr[j + 1]; k++) {
        int el = S.nadj[k] / nen;
        num = num + S.pv[el];
        den = den + S.vv[el];
    }
    S.pa[S.nlist[j]] = num / (den > 0 ? den : 1.);
}

// pt_dt: time step of element e on the current geometry (_PointSolid.stable_dt_current).
// Notes:
//   dt_e = L / c (sqrt(1 + b_lin^2) - b_lin), before the safety factor, with L of pt_char_length
//   and c = sqrt(wave_modulus / rho). A hyperelastic material scales it by sqrt(wave / Mx), Mx the
//   largest modulus of the points (hyper_wave). Eroded or inverted elements give +inf.
// References:
//   tetpenta.py, _PointSolid.stable_dt_current (torch reference).
template <int NEN, int NG>
FEX_HD inline void pt_dt(const PtParams& P, const PtArrays& S, int e) {
    const int32_t* cn = S.conn + NEN * e;
    double x[NEN][3], B[NG][NEN][3], W[NG];
    for (int a = 0; a < NEN; a++)
        for (int i = 0; i < 3; i++) x[a][i] = S.X0[3 * cn[a] + i] + S.u[3 * cn[a] + i];
    bool ok = pt_geom<NEN, NG>(P.kind, S.gt, x, B, W);
    double d = pt_char_length<NEN, NG>(B, W, S.mfrac + NEN * e) / P.cs * P.dtf;
    if (P.m.type == 2) {      // current tangent of the hyperelastic material (wave_modulus_points)
        double Mx = 0.;
        for (int g = 0; g < NG; g++) {
            double m = hyper_wave(P.m, S.sv + P.nsv * (NG * e + g));
            Mx = g == 0 ? m : (m > Mx ? m : Mx);
        }
        d = d * sqrt(P.m.wave / Mx);
    }
    if (P.sb && ok) {
        double A[NG][NEN][3], V = 0., tv = 0.;
        const double L = pt_char_length<NEN, NG>(B, W, S.mfrac + NEN * e);
        for (int g = 0; g < NG; g++) {
            V += W[g];
            for (int a = 0; a < NEN; a++)
                for (int i = 0; i < 3; i++) {
                    A[g][a][i] = B[g][a][i] / sqrt(W[g] * S.mfrac[NEN * e + a]);
                    tv += S.v[3 * cn[a] + i] * B[g][a][i];
                }
        }
        const double ad = tv < 0. ? -tv / V : 0., kv = P.m.rho * S.V0[e] / V * L * (P.b_lin * P.cs + P.b_quad * P.b_quad * L * ad);
        const double lam = sb_lam(P.m, S.sv + (long)P.nsv * NG * e, P.nsv, NG);
        if constexpr (NG == 1) d = sb::sb_one<double, NEN>(A[0], lam, P.m.G, P.m.rho, kv);
        else d = sb::sb_points<double, NEN, NG>(A, lam, P.m.G, P.m.rho, kv);
    }
    S.dte[e] = (S.active[e] && ok) ? d : INFINITY;
}

// pt_element_any: pt_element of the element kind P.kind (0 Tet4, 1 Tet10M, 2 Penta6).
// Notes: dispatch only; arguments as pt_element.
// References:
//   tetpenta.py, _PointSolid.forces (torch reference).
FEX_HD inline void pt_element_any(const PtParams& P, const PtArrays& S, int e, double dt, double alpha, int phase) {
    if (P.kind == 0) pt_element<4, 1>(P, S, e, dt, alpha, phase);
    else if (P.kind == 1) pt_element<10, 4>(P, S, e, dt, alpha, phase);
    else if (P.kind == 3) pt_element<11, 4>(P, S, e, dt, alpha, phase);
    else pt_element<6, 6>(P, S, e, dt, alpha, phase);
}

// pt_dt_any: pt_dt of the element kind P.kind (0 Tet4, 1 Tet10M, 2 Penta6).
// Notes: dispatch only.
// References:
//   tetpenta.py, _PointSolid.stable_dt_current (torch reference).
FEX_HD inline void pt_dt_any(const PtParams& P, const PtArrays& S, int e) {
    if (P.kind == 0) pt_dt<4, 1>(P, S, e);
    else if (P.kind == 1) pt_dt<10, 4>(P, S, e);
    else if (P.kind == 3) pt_dt<11, 4>(P, S, e);
    else pt_dt<6, 6>(P, S, e);
}

}  // namespace fexv
