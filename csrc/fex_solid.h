// =======================================================================================
// fex_solid.h: internal forces of the solid blocks of the general explicit solver, one
// element per thread, written once for the host (OpenMP) and the device (CUDA).
//
// Contents: the point materials of the solids (ElasticSolid, J2JohnsonCookSolid with or
// without adiabatic heating and TabulatedJ2Solid: SolidMat, solid_update; the FailureMaterial
// with a DuctileDamage criterion: MatExt, fail_update; mat_update dispatches), the
// one-point hexahedron Hex8R (hex_element:
// uniform-strain gradients, corotational or Jaumann update, bulk viscosity, viscous /
// stiffness / physical hourglass control, erosion), the eight-node cohesive element Cohesive8
// with the bilinear traction-separation law (coh_element, coh_rows, coh_dt), the deterministic
// node gathers (gather3, gather1), TShell8 and Tet4 (element pressure); the point solids
// (Tet4 nodal pressure, Tet10M, Penta6) are in fex_solid_pt.h.
//
// Each routine is a line-by-line port of the vectorised torch reference, which holds the
// theory and the references in its docstrings:
//   crashproof/explicit/hex8r.py            Hex8R.gradients, char_length, _frame, forces,
//                                         _hourglass, _phys_M; ElasticSolid.update
//   crashproof/hex8.py                      inv3, det3, polar_rotation, shape_tables
//   crashproof/explicit/solid_materials.py  J2JohnsonCookSolid.update (return_mapping
//                                         'newton' and 'linearised', pressure 'radioss'
//                                         and 'hypo', vp 1, 2, 3)
//   crashproof/explicit/plane_stress.py     JohnsonCookHardening.flow / rate_factor
//   crashproof/explicit/tabulated.py        interp_linear, TabulatedHardening.flow
//   crashproof/explicit/failure.py          FailureMaterial.update, element_failed
//   crashproof/explicit/ductile.py          DuctileDamage.evaluate, energy_split, initiation
//                                         criteria, DamageEvolution.damage
//   crashproof/explicit/hyperelastic.py     _Hyperelastic.update / kirchhoff / _track, the
//                                         polynomial, Ogden and Arruda-Boyce forms,
//                                         Viscoelastic (finite and linear), Mullins
//   crashproof/explicit/cohesive.py         Cohesive8.geometry / forces / _row_sums /
//                                         _dt_of_mass, frame_forces,
//                                         BilinearTractionSeparation.update
// The order of the floating-point operations follows the torch expressions, so that the CPU
// build equals the reference to round-off (the sums inside torch einsum / bmm may run in
// another order). Wrapped by crashproof/explicit/fused_solid.py; bindings fex_solid_cpu.cpp
// and fex_solid_cuda.cpp (CUDA kernels in fex_solid_k3d.cu, fex_solid_kpt*.cu). All arithmetic in fp64.
//
// Flat array conventions (row-major, C-contiguous; ne elements, nn nodes):
//   X0, u, v, fint (nn, 3)          solver node arrays (global axes)
//   conn        (ne, 8)   int32 node indices
//   nlist (nb,), nptr (nb + 1,), nadj (8 ne,): the nb nodes of the block, CSR lists of the
//                         rows 8 e + a of fe that act on each, in increasing order (the
//                         order of index_add_ over the flattened connectivity)
//   fe          (ne, 8, 3) element nodal forces, global axes                 out
// Hex8R (HexArrays):
//   sig, sig_loc (ne, 6)  global and corotational stress 11 22 33 12 23 13    in/out
//   sv          (ne, nsv) material state                                      in/out
//   hgs         (ne, 3, 4) elastic hourglass forces / stresses                in/out
//   eint, ehg, evd, edis, V (ne,)                                             in/out
//                         (bv_energy = 'trapezoid', all solid blocks: evd is (2, ne), the
//                         energy and then the viscous pressure q^n, see bv_work)
//   active      (ne,)     bool                                                in/out
//   V0 (ne,), J0ci (ne, 3, 3), E0 (ne, 3, 3), a0 (ne, 3)   set-up values (Hex8R.setup)
//   tab         tabulated hardening curves (layout in SolidMat)
// Cohesive8 (CohArrays):
//   dref (ne, 4, 3), A0g (ne, 4)    initial local gaps and area weights
//   delta, trac (ne, 4, 3), kappa, D (ne, 4), failed (ne, 4) bool, active (ne,) bool,
//   eint, ese (ne,)                                                           in/out
//   wa (ne, 8)            2 kmax int N_a dA (Cohesive8._wa)
//   rows (ne, 8)          work: row-sum contributions of the time step
//   S (nn,)               nodal stiffness row sums (Cohesive8.S)          out (block nodes)
//   mass (nn,)            nodal masses of the model; dte (ne,) element time steps   out
// =======================================================================================
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define FEX_HD __host__ __device__
#else
#define FEX_HD
#endif
#include "fex_design.h"   // DesignRows: a time increment per design of a batch

namespace fexv {

constexpr int MAXSVS = 120;     // state variables of the solid materials (J2: 4, thermal 5,
                                // with ductile damage (FailureMaterial) up to 5 + 13 + 15;
                                // finite-strain Prony series 15 + 10 np, linear 7 + 7 np)
constexpr int MAXRATE = 16;     // curves of a tabulated hardening
constexpr int MAXMECH = 3;      // mechanisms of a DuctileDamage criterion
constexpr int MAXCRIT = 6;      // criteria of a FailureMaterial
constexpr int MAXHT = 10;       // terms of a hyperelastic strain energy (C_ij; Ogden mu_i, alpha_i)
constexpr int MAXHD = 6;        // volumetric terms D_i of a hyperelastic material
constexpr int MAXPRONY = 10;    // Prony terms of a Viscoelastic material

// Extension of the point material (MatExt, in SolidMat): adiabatic heating and the
// FailureMaterial wrapper with one DuctileDamage criterion (crashproof/explicit/failure.py,
// ductile.py).
//   therm    1: J2JohnsonCookSolid with thermal (temperature = sv[4]);  tm, t_ref, t_melt
//            the temperature term of the hardening (m, t_ref, t_melt);  heat  eta / (rho cp)
//   fm       1: FailureMaterial;  k0 state variables of the wrapped material;  nsv  all;
//            i_eps, i_lc, i_sig, i_crit  offsets of the total strain, length, stress before
//            softening and criterion (flag, then its variables);  ccur  charlen_current;
//            npts  points per element of the deletion rule;  ti  temperature index (-1: none);
//            hsplit  1: heating by the plastic part of the dissipation (thermal material);
//            csrc  length passed by the block (charlen_source): 0 none, 1 'volume',
//            2 'timestep', 3 'area'
//   nmech, comb (0 'maximum', 1 'multiplicative'), del, dmax, visc, i_D, i_W   DuctileDamage
//   per mechanism k: ini (0 ductile, 1 shear, 2 Johnson-Cook), evo (0 none, 1 evolution),
//            kind (0 displacement, 1 energy), soft (0 linear, 1 exponential), ftoff (offset
//            of the tabulated limit in tab: nrate, rates, then per rate m, xs (m), ys (m)),
//            ks, d[5], jtm, jtr, jed0 (JC t_melt, t_ref, eps_dot0), val, alpha
//   c10, c01, d1   Neo-Hooke / Mooney-Rivlin coefficients (no longer read: the hyperelastic
//            entries below carry them)
// Hyperelastic materials (hyperelastic.py; SolidMat type 2, and type 3 for the Prony series):
//   hb       base: 0 PolynomialHyperelastic, 1 OgdenHyperelastic, 2 ArrudaBoyceHyperelastic
//   hw       wrapper: 0 none, 1 Viscoelastic (finite strain), 2 Mullins
//   nt; hti, htj, tc, t1, t2 (nt terms)   polynomial: i, j, C_ij;  Ogden: tc = 2 mu / alpha,
//            t1 = alpha, t2 = 2 mu / alpha^2;  Arruda-Boyce: tc = k_i (_k), t1 = (i + 1) k_i
//   hvol     volumetric: 0 sum_i (J - 1)^(2i) / D_i (nd terms: dex = i, dc1 = 2 i / D_i,
//            dc2 = 2 i (2 i - 1) / D_i, dD = D_i, the D_i > 0), 1 'log' hK (J - 1 - ln J),
//            2 Arruda-Boyce ((J^2 - 1) / 2 - ln J) / hDab
//   np, ptau, pg, pk   Prony terms (tau_i, g_i, k_i);  pdf  dissipation_form 0 'balance',
//            1 'rate';  pg2, pk2 = g_i / (2 G tau_i), k_i / (K tau_i);  pg4, pk4 = g_i / (4 G),
//            k_i / (2 K);  omg, omk = 1 - sum g_i, 1 - sum k_i
//   mr, mm, mbeta, mrsp   Mullins r, m, beta and r sqrt(pi)
//   ncrit    criteria of the FailureMaterial (in its order);  fsoft  1: a criterion softens
//            (stress before softening stored at i_sig);  fmode  stress of a failed point
//            (FailureMaterial._failed_stress: 1 zero, 2 the pressure, 3 a compressive pressure)
//   per criterion c: ctype (0 DuctileDamage, with the fields above and i_crit; 1
//            JohnsonCookFailure, 2 TabulatedFailure, 3 BiquadFailure, 4 CockcroftLathamFailure),
//            cic  offset of its flag (variables after it), cdel  1: a failed point deletes the
//            element (ifail_so = 1), cpoff  offset of its parameters and tables in tab
//            (layout above tpow)
struct MatExt {
    int therm;
    double tm, t_ref, t_melt, heat;
    int fm, k0, nsv, i_eps, i_lc, i_sig, i_crit, ccur, npts, ti, hsplit, csrc;
    int nmech, comb, del, i_D, i_W;
    double dmax, visc;
    int ini[MAXMECH], evo[MAXMECH], kind[MAXMECH], soft[MAXMECH], ftoff[MAXMECH];
    double ks[MAXMECH], d[MAXMECH][5], jtm[MAXMECH], jtr[MAXMECH], jed0[MAXMECH], val[MAXMECH],
        alpha[MAXMECH];
    double c10, c01, d1;     // PolynomialHyperelastic (Neo-Hooke, Mooney-Rivlin): type 2
    int hb, hw, nt, hvol, nd, np, pdf;
    int hti[MAXHT], htj[MAXHT], dex[MAXHD];
    double tc[MAXHT], t1[MAXHT], t2[MAXHT], dc1[MAXHD], dc2[MAXHD], dD[MAXHD], hK, hDab;
    double ptau[MAXPRONY], pg[MAXPRONY], pk[MAXPRONY], pg2[MAXPRONY], pk2[MAXPRONY], pg4[MAXPRONY],
        pk4[MAXPRONY], omg, omk;
    double mr, mm, mbeta, mrsp;
    int ncrit, fsoft, fmode;  // FailureMaterial criteria
    int ctype[MAXCRIT], cic[MAXCRIT], cdel[MAXCRIT], cpoff[MAXCRIT];
};

// Point material of the solid elements.
//   type     0 ElasticSolid, 1 J2JohnsonCookSolid / TabulatedJ2Solid, 2 hyperelastic
//            (PolynomialHyperelastic, OgdenHyperelastic, ArrudaBoyceHyperelastic, alone or in
//            a Viscoelastic or Mullins; MatExt hb, hw, ...; state 0, 1: the effective moduli
//            K, mu of the last increment), 3 Viscoelastic on ElasticSolid (MatExt np, ...),
//            4 TabulatedFoam, 5 Honeycomb (Hex8R and Tet4 only; settings in tab, fex_solid_foam.h)
//   E, nu, rho, G, K, lam, wave   elastic constants (lam = K - 2 G / 3, wave = wave_modulus)
//   pres     0 'radioss', 1 'hypo';  rm  0 'newton', 1 'linearised';  tol, maxit (newton)
//   htype    0 JohnsonCookHardening, 1 TabulatedHardening
//   a, b, n, eps_max, sig_max, c, eps_dot0, icc, vp   JohnsonCookHardening (eps_max and vp
//            also of TabulatedHardening)
//   nrate, logi, rates, off   TabulatedHardening: number of curves, log_interp, the rates of
//            the curves and the offsets of the curves in the tab array: curve k has
//            m_k = (off[k + 1] - off[k]) / 2 points, abscissae tab[off[k] .. off[k] + m_k),
//            scaled ordinates (scales[k] * y) after them
struct SolidMat {
    int type;
    double E, nu, rho, G, K, lam, wave;
    int pres, rm, maxit;
    double tol;
    int htype;
    double a, b, n, eps_max, sig_max, c, eps_dot0;
    int icc, vp, nrate, logi;
    double rates[MAXRATE];
    int off[MAXRATE + 1];
    MatExt x;
};

// Hex8R settings (constant over a run).
//   hg       0 'viscous', 1 'stiffness', 2 'physical', 3 'none', 4 'abaqus', 5 'abaqus_stiffness', 6 'enhanced' (fex_hex_hg.h)
//   su       0 'corotational', 1 'jaumann';  grad  0 'fb', 1 'centre'
//   bvf      0 'radioss', 1 'abaqus', + 2 for bv_energy 'trapezoid';  len  0 'fb', 1 'radioss'
//   h, hq, hs, dn, icpre   hourglass coefficients;  b_lin, b_quad  bulk viscosity
//   cs       sqrt(wave_modulus / rho) (Hex8R._c)
//   hgpl     0 hg_plastic 'elastic', 1 'tangent';  hgmin  hg_min
struct HexParams {
    int sb;                             // 1: dt_bound = 'element' (fex_step_bound.h)
    int ne, nsv, hg, su, grad, bvf, len, icpre, hgpl;
    double h, hq, hs, dn, b_lin, b_quad, cs, hgmin;
    SolidMat m;
};

struct HexArrays : fexb::DesignRows {
    const double *X0, *u, *v;
    double* fint;
    const int32_t* conn;
    const int32_t *nlist, *nptr, *nadj;
    int nb;
    double *sig, *sig_loc, *sv, *hgs, *eint, *ehg, *evd, *edis, *V;
    bool* active;
    const double *V0, *J0ci, *E0, *a0, *tab;
    double* fe;
    double* dte;        // (ne,) element time steps of hex_dt (time_step = 'current')
    double* edmd;       // (ne,) damage dissipation (FailureMaterial with ductile damage)
    const double* b0V;  // (ne, 8, 3) initial gradients / V0 (hyperelastic materials, 'fb')
};

// Cohesive8 with BilinearTractionSeparation.
//   EN, ES, TN, TS, GIC, GIIC, d0n, d0s   law constants;  mixed 0 'bk', 1 'power'; eta, alpha
//   ndel     failed points that delete an element;  areai  1: area = 'initial'
//   frame    1: frame_terms
struct CohParams {
    int ne, mixed, ndel, areai, frame;
    double EN, ES, GIC, GIIC, d0n, d0s, eta, alpha;
};

struct CohArrays {
    const double *X0, *u, *mass;
    double* fint;
    const int32_t* conn;
    const int32_t *nlist, *nptr, *nadj;
    int nb;
    const double *dref, *A0g, *wa;
    double *delta, *trac, *kappa, *D, *eint, *ese, *fe, *rows, *S, *dte;
    bool *failed, *active;
};

// sq: square of x.
// Notes: x * x.
// References: none (elementary algebra).
FEX_HD inline double sq(double x) { return x * x; }

// bv_work: work of the bulk viscosity of element e in the increment (added to eint and evd).
// Parameters:
//   trap  false: bv_energy 'end'; true: 'trapezoid'
//   evd   (ne,) energies, or (2 ne,) with trap: q^n of element e in evd[ne + e], replaced here by
//         q^{n+1}
//   q     bulk viscosity pressure q^{n+1};  ev  volumetric strain rate;  dt  increment
//   V     volume at mid-increment;  actf  1 for active elements, else 0
// Notes:
//   -q^{n+1} ev dt V ('end') or -(q^n + q^{n+1}) / 2 ev dt V ('trapezoid'), the latter being the
//   trapezoidal work of the nodal forces of q. Energies only, the motion does not change.
// References:
//   hex8r.py, Hex8R.forces and Notes of Hex8R, Bulk viscosity (torch reference).
FEX_HD inline double bv_work(bool trap, double* evd, int ne, int e, double q, double ev, double dt, double V,
                             double actf) {
    if (!trap) return -q * ev * dt * V * actf;
    double* qo = evd + ne + e;
    double w = -0.5 * (*qo + q) * ev * dt * V * actf;
    *qo = q;
    return w;
}
// dmax: larger of a and b.
// Notes: returns b when a is nan.
// References: none (elementary algebra).
FEX_HD inline double dmax(double a, double b) { return a > b ? a : b; }
// dmin: smaller of a and b.
// Notes: returns b when a is nan.
// References: none (elementary algebra).
FEX_HD inline double dmin(double a, double b) { return a < b ? a : b; }

// nat: natural coordinate j (0 xi, 1 eta, 2 zeta) of node a of the hexahedron, +1 or -1.
// Notes: the columns NXI, NETA, NZETA of crashproof.hex8.
// References:
//   hex8.py, NXI, NETA, NZETA (torch reference).
FEX_HD inline double nat(int a, int j) {
    if (j == 0) return (a == 1 || a == 2 || a == 5 || a == 6) ? 1. : -1.;
    if (j == 1) return (a == 2 || a == 3 || a == 6 || a == 7) ? 1. : -1.;
    return a >= 4 ? 1. : -1.;
}

// shape_d: derivative dN_a/dxi_j of the trilinear shape functions at Gauss point g.
// Parameters:
//   g  point 0-7 of the 2 x 2 x 2 rule, xi fastest;  a  node 0-7;  j  0 xi, 1 eta, 2 zeta
// Notes:
//   N_a = (1 + X xi)(1 + Y eta)(1 + Z zeta) / 8 with the nodal coordinates X, Y, Z (nat) and
//   the points at +-1/sqrt(3); the same expression as the table dN of the reference.
// References:
//   hex8.py, shape_tables (torch reference).
FEX_HD inline double shape_d(int g, int a, int j) {
    const double gp = 1.0 / sqrt(3.0);
    double xi = (g % 2 == 1) ? gp : -gp, eta = ((g / 2) % 2 == 1) ? gp : -gp, zeta = g >= 4 ? gp : -gp;
    double X = nat(a, 0), Y = nat(a, 1), Z = nat(a, 2);
    if (j == 0) return X * (1 + Y * eta) * (1 + Z * zeta) / 8.;
    if (j == 1) return Y * (1 + X * xi) * (1 + Z * zeta) / 8.;
    return Z * (1 + X * xi) * (1 + Y * eta) / 8.;
}

// det3: determinant of a 3 x 3 matrix A (row-major, (9,)).
// Notes: cofactor expansion along the first row.
// References:
//   hex8.py, det3 (torch reference).
FEX_HD inline double det3(const double* A) {
    return A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6])
           + A[2] * (A[3] * A[7] - A[4] * A[6]);
}

// adjugate: adjugate C of a 3 x 3 matrix A (row-major, (9,)), C A = det(A) 1.
// Notes: C may alias A.
// References:
//   hex8r.py, _adjugate (torch reference).
FEX_HD inline void adjugate(const double* A, double* C) {
    double a = A[0], b = A[1], c = A[2], d = A[3], e = A[4], f = A[5], g = A[6], h = A[7], i = A[8];
    C[0] = e * i - f * h; C[1] = c * h - b * i; C[2] = b * f - c * e;
    C[3] = f * g - d * i; C[4] = a * i - c * g; C[5] = c * d - a * f;
    C[6] = d * h - e * g; C[7] = b * g - a * h; C[8] = a * e - b * d;
}

// inv3: inverse Ai of a 3 x 3 matrix A (row-major, (9,)); returns the determinant.
// Notes: Ai = adj(A) / det, det = a c00 + b c10 + c c20, without a check of det = 0.
// References:
//   hex8.py, inv3 (torch reference).
FEX_HD inline double inv3(const double* A, double* Ai) {
    double C[9];
    adjugate(A, C);
    double det = A[0] * C[0] + A[1] * C[3] + A[2] * C[6];
    for (int k = 0; k < 9; k++) Ai[k] = C[k] / det;
    return det;
}

// matmul3: matrix product C = A B (row-major, (9,)).
// Notes: C must not alias A or B.
// References: none (elementary algebra).
FEX_HD inline void matmul3(const double* A, const double* B, double* C) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) C[3 * i + j] = A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j];
}

#ifndef __CUDA_ARCH__
// same9: the nine entries bitwise equal (+0 and -0 differ, as they may in the next iteration)
inline bool same9(const double* a, const double* b) { return memcmp(a, b, 9 * sizeof(double)) == 0; }
#endif

// polar_rotation: rotation R of the polar decomposition F = R U (row-major, (9,)).
// Notes:
//   8 scaled Newton iterations from R = F, without a convergence test:
//     R <- (g R + R^-T / g) / 2,  g = |det R|^(-1/3).
//   With det F > 0 the limit is the proper rotation.
//   Host build: the iteration is a fixed map R_{k+1} = f(R_k), so once R_{k+1} equals R_k bitwise
//   the remaining iterations reproduce it, and once R_{k+1} equals R_{k-1} they alternate; the
//   loop then returns R_8 directly (bitwise the result of the 8 iterations). This skips the calls
//   of pow(|det|, -1/3) with det next to 1 of the converged iterations, which take the slow
//   multi-precision path of glibc 2.17 (verif/crash/fused/profile_hex.py). For ||det R| - 1| < 1e-3 the
//   host build takes the binomial series of (1 + d)^(-1/3) to d^5 (remainder 0.11 d^6 < 2e-19) for the same reason.
//   The device build runs the 8 iterations with pow.
// References:
//   hex8.py, polar_rotation (torch reference).
//   Higham, N. J., Computing the polar decomposition, with applications, SIAM Journal on
//   Scientific and Statistical Computing, 7(4), 1160-1174, 1986.
FEX_HD inline void polar_rotation(const double* F, double* R) {
    for (int k = 0; k < 9; k++) R[k] = F[k];
#ifndef __CUDA_ARCH__
    double Rp[9];   // R_{k-1}
#endif
    for (int it = 0; it < 8; it++) {
        double Ri[9];
        double det = inv3(R, Ri);
#ifndef __CUDA_ARCH__
        const double d = fabs(det) - 1.;
        double gam = fabs(d) < 1e-3 ? 1. - d * (1. / 3. - d * (2. / 9. - d * (14. / 81. - d * (35. / 243. - d * (91. / 729.)))))
                                    : pow(fabs(det), -1.0 / 3.0);
#else
        double gam = pow(fabs(det), -1.0 / 3.0);
#endif
        double Rn[9];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) Rn[3 * i + j] = 0.5 * (gam * R[3 * i + j] + Ri[3 * j + i] / gam);
#ifndef __CUDA_ARCH__
        if (same9(Rn, R)) return;                       // fixed point: R_8 = R
        if (it > 0 && same9(Rn, Rp)) {                  // 2-cycle R_{it-1}, R_it, R_{it-1}, ...
            // R_{it+1} = R_{it-1}; R_8 = R_{it-1} when 8 - (it + 1) is even, else R_it (= R)
            if ((7 - it) % 2 == 0) for (int k = 0; k < 9; k++) R[k] = Rn[k];
            return;
        }
        for (int k = 0; k < 9; k++) Rp[k] = R[k];
#endif
        for (int k = 0; k < 9; k++) R[k] = Rn[k];
    }
}

// =======================================================================================
// Solid materials
// =======================================================================================

// jc_flow: Johnson-Cook flow stress s and hardening slope H (JohnsonCookHardening.flow).
// Parameters:
//   ep  equivalent plastic strain;  q  rate (and temperature) factor
//   s   out, flow stress;  H  out, ds / dep
// Notes:
//   s = (a + b ep^n) q, H = n b q ep^(n-1) with ep >= 1e-12 in the slope (infinite at 0 for
//   n < 1); H = b q for n = 1. Capped at sig_max, or sig_max q with icc = 1, where H = 0.
//   Host build: ep^(n-1) = ep^n / ep, one power in place of two; they are half of the time of a flowing Tet4.
// References:
//   plane_stress.py, JohnsonCookHardening.flow (torch reference).
//   G. R. Johnson and W. H. Cook, Fracture characteristics of three metals subjected to various
//   strains, strain rates, temperatures and pressures, Engineering Fracture Mechanics 21 (1985)
//   31-48.
FEX_HD inline void jc_flow(const SolidMat& M, double ep, double q, double& s, double& H) {
    double smax = M.icc == 1 ? M.sig_max * q : M.sig_max;
    double epc = ep < 1e-12 ? 1e-12 : ep;
    if (M.n == 1.) {
        s = (M.a + M.b * ep) * q;
        H = M.b * q;
    } else {
#ifndef __CUDA_ARCH__
        const double p = pow(ep > 0 ? ep : 0., M.n);
        s = (M.a + M.b * p) * q;
        H = M.n * M.b * q * (ep > 1e-12 ? p / ep : pow(1e-12, M.n - 1.));
#else
        s = (M.a + M.b * pow(ep > 0 ? ep : 0., M.n)) * q;
        H = M.n * M.b * q * pow(epc, M.n - 1.);
#endif
    }
    if (s >= smax) { s = smax; H = 0.; }
}

// interp_curve: value y and slope d at x of the hardening curve k of the table array tab.
// Notes:
//   Piecewise linear, extrapolated linearly from the end segments. Points and ordinates of the
//   curve at off[k] (layout at SolidMat).
// References:
//   tabulated.py, interp_linear (torch reference).
FEX_HD inline void interp_curve(const SolidMat& M, const double* tab, int k, double x, double& y, double& d) {
    int m = (M.off[k + 1] - M.off[k]) / 2;
    const double* xs = tab + M.off[k];
    const double* ys = xs + m;
    int cnt = 0;                       // searchsorted(right=True): entries <= x
    while (cnt < m && xs[cnt] <= x) cnt++;
    int i = cnt - 1;
    if (i < 0) i = 0;
    if (i > m - 2) i = m - 2;
    double x0 = xs[i], x1 = xs[i + 1], y0 = ys[i], y1 = ys[i + 1];
    double s = (y1 - y0) / (x1 - x0);
    y = y0 + s * (x - x0);
    d = s;
}

// tab_flow: tabulated flow stress sy and hardening slope H (TabulatedHardening.flow).
// Parameters:
//   tab  curves of the block;  ep  equivalent plastic strain;  q  strain rate
//   sy   out, flow stress;  H  out, slope
// Notes:
//   One curve: its value and slope at ep. Several: values and slopes of the two curves around q
//   interpolated in the rate, linearly or (logi) in its logarithm, with rates not below 1e-20,
//   and extrapolated outside the rates. sy is bounded below by 1e-20. No damage factor (solids).
// References:
//   tabulated.py, TabulatedHardening.flow (torch reference).
//   Altair Engineering, Radioss Reference Guide, /MAT/LAW36 (/MAT/PLAS_TAB).
FEX_HD inline void tab_flow(const SolidMat& M, const double* tab, double ep, double q, double& sy, double& H) {
    if (M.nrate == 1) {
        interp_curve(M, tab, 0, ep, sy, H);
    } else {
        int cnt = 0;
        while (cnt < M.nrate && M.rates[cnt] <= q) cnt++;
        int j = cnt - 1;
        if (j < 0) j = 0;
        if (j > M.nrate - 2) j = M.nrate - 2;
        double y1, d1, y2, d2;
        interp_curve(M, tab, j, ep, y1, d1);
        interp_curve(M, tab, j + 1, ep, y2, d2);
        double r1 = M.rates[j], r2 = M.rates[j + 1], fr;
        if (M.logi) {
            double r1c = r1 < 1e-20 ? 1e-20 : r1;
            double qc = q < 1e-20 ? 1e-20 : q;
            fr = log(qc / r1c) / log(r2 / r1c);
        } else {
            fr = (q - r1) / (r2 - r1);
        }
        sy = y1 + fr * (y2 - y1);
        H = d1 + fr * (d2 - d1);
    }
    if (sy < 1e-20) sy = 1e-20;
}

// flow: flow stress s and slope H of the hardening of the material (tab_flow or jc_flow).
// Notes: q is the strain rate for the tabulated hardening, else the rate factor (rate_factor).
// References:
//   tabulated.py, TabulatedHardening.flow; plane_stress.py, JohnsonCookHardening.flow (torch
//   reference).
FEX_HD inline void flow(const SolidMat& M, const double* tab, double ep, double q, double& s, double& H) {
    if (M.htype == 1) tab_flow(M, tab, ep, q, s, H);
    else jc_flow(M, ep, q, s, H);
}

// rate_factor: argument q of flow for the strain rate.
// Notes:
//   Johnson-Cook: q = 1 + c ln(max(rate, eps_dot0) / eps_dot0), 1 for c = 0. Tabulated hardening:
//   the rate itself.
// References:
//   plane_stress.py, JohnsonCookHardening.rate_factor; tabulated.py,
//   TabulatedHardening.rate_factor (torch reference).
FEX_HD inline double rate_factor(const SolidMat& M, double rate) {
    if (M.htype == 1) return rate;
    if (M.c == 0.) return 1.;
    double r = rate < M.eps_dot0 ? M.eps_dot0 : rate;
    return 1. + M.c * log(r / M.eps_dot0);
}

// thermal_factor: temperature factor of the Johnson-Cook flow stress at the temperature T.
// Notes:
//   1 - That^m, That = (T - t_ref) / (t_melt - t_ref) bounded to [0, 1]; 1 for m = 0.
// References:
//   plane_stress.py, JohnsonCookHardening.thermal_factor (torch reference).
FEX_HD inline double thermal_factor(const SolidMat& M, double T) {
    if (M.x.tm == 0.) return 1.;
    double th = (T - M.x.t_ref) / (M.x.t_melt - M.x.t_ref);
    th = th < 0. ? 0. : (th > 1. ? 1. : th);
    return 1. - pow(th, M.x.tm);
}

// solid_update: stress update of one point (ElasticSolid, J2JohnsonCookSolid, TabulatedJ2Solid).
// Parameters:
//   tab    hardening curves
//   d      (6,) strain increment 11 22 33 12 23 13 (engineering shear)
//   so0    (6,) stress at the start
//   sv     (nsv,) state: 0 equivalent plastic strain ep, 1 strain rate, 2 flow stress,
//          3 ln(V / V0), 4 temperature (thermal materials)
//   dt     increment;  alpha  strain-rate filter coefficient (hardening.alpha(dt))
//   sig    out, (6,) stress;  sv1  out, (nsv,) state (may not alias sv)
//   dener  out, dissipated energy density
// Notes:
//   Elastic (type 0): sig = so0 + lam tr(d) 1 + 2 G eps; no state is read or written.
//   J2: trial deviator st = s + 2 G dev(d), sbt = sqrt(3/2 st : st), radial return for sbt > sy:
//     sbt - 3 G dep - sy(ep + dep) = 0,  s = st (sbt - 3 G dep) / sbt.
//   rm 0: Newton iterations on [0, (sbt - sy) / 3G] with bisection as safeguard, until the
//   residual is below tol sy (at most maxit). rm 1: one step dep = (sbt - sy) / (3 G + H) with
//   the slope of the start of the increment.
//   Rate of the rate term: vp 2, norm of the total strain rate; vp 3, sqrt(2/3 de : de) / dt of
//   the deviator, both filtered by alpha; vp 1, the filtered plastic strain rate of the previous
//   increment. The thermal factor uses the temperature of the start.
//   Pressure (compression positive): K expm1(-ln(V / V0)) (pres 0) or p - K tr(d) (pres 1).
//   For ep > eps_max the flow stress, and so the deviator, is zero.
//   dener = (s^n + s^{n+1}) / 2 : dep_ij, dep_ij = dev(d) - (s^{n+1} - s^n) / 2G; the temperature
//   grows by heat dener.
// References:
//   hex8r.py, ElasticSolid.update; solid_materials.py, J2JohnsonCookSolid.update (torch
//   reference).
//   R. D. Krieg and D. B. Krieg, Accuracies of numerical solution methods for the elastic-
//   perfectly plastic model, Journal of Pressure Vessel Technology 99 (1977) 510-515.
//   J. C. Simo and T. J. R. Hughes, Computational Inelasticity, Springer, New York, 1998.
FEX_HD inline void solid_update(const SolidMat& M, const double* tab, const double* d, const double* so0,
                                const double* sv, double dt, double alpha, double* sig, double* sv1,
                                double& dener) {
    if (M.type == 0) {   // ElasticSolid
        double tr = d[0] + d[1] + d[2];
        for (int i = 0; i < 3; i++) sig[i] = so0[i] + (M.lam * tr + 2. * M.G * d[i]);
        for (int i = 3; i < 6; i++) sig[i] = so0[i] + M.G * d[i];
        dener = 0.;
        return;
    }
    const double G = M.G;
    double ep = sv[0];
    double tr = d[0] + d[1] + d[2];
    double de[6], so[6], st[6];
    for (int i = 0; i < 3; i++) de[i] = d[i] - tr / 3.;
    for (int i = 3; i < 6; i++) de[i] = d[i] * 0.5;
    double po = (so0[0] + so0[1] + so0[2]) / 3.;
    for (int i = 0; i < 6; i++) so[i] = so0[i];
    for (int i = 0; i < 3; i++) so[i] -= po;
    for (int i = 0; i < 6; i++) st[i] = so[i] + 2. * G * de[i];
    double sbt = sqrt(1.5 * ((st[0] * st[0] + st[1] * st[1] + st[2] * st[2])
                             + 2. * (st[3] * st[3] + st[4] * st[4] + st[5] * st[5])));
    double rate;
    if (M.vp == 1) {
        rate = sv[1];
    } else {
        double e2;
        if (M.vp == 2)
            e2 = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) + 0.5 * (d[3] * d[3] + d[4] * d[4] + d[5] * d[5]);
        else
            e2 = (2. / 3.) * ((de[0] * de[0] + de[1] * de[1] + de[2] * de[2])
                              + 2. * (de[3] * de[3] + de[4] * de[4] + de[5] * de[5]));
        rate = alpha * sqrt(e2) / dt + (1. - alpha) * sv[1];
    }
    double q = rate_factor(M, rate);
    if (M.x.therm) q = q * thermal_factor(M, sv[4]);
    double sy0, H0;
    flow(M, tab, ep, q, sy0, H0);
    bool failed = ep > M.eps_max;
    if (failed) { sy0 = 0.; H0 = 0.; }
    bool yld = sbt > sy0;
    double dep, syn;
    if (M.rm == 1) {
        dep = yld ? (sbt - sy0) / (3. * G + H0) : 0.;
        syn = sy0 + H0 * dep;
    } else {
        double lo = 0., hi = yld ? (sbt - sy0) / (3. * G) : 0.;
        double x = yld ? (sbt - sy0) / (3. * G + H0) : 0.;
        if (yld && !failed) {
            for (int it = 0; it < M.maxit; it++) {
                double sy, Hs;
                flow(M, tab, ep + x, q, sy, Hs);
                double res = sbt - 3. * G * x - sy;
                if (!(fabs(res) > M.tol * (sy < 1e-300 ? 1e-300 : sy))) break;
                if (res > 0) lo = x;
                if (res < 0) hi = x;
                double xn = x + res / (3. * G + Hs);
                bool bad = !((xn > lo) && (xn < hi));
                x = bad ? 0.5 * (lo + hi) : xn;
            }
        }
        dep = (failed && yld) ? (sbt - sy0) / (3. * G) : x;
        syn = failed ? 0. : (yld ? sbt - 3. * G * dep : sy0);
    }
    double fac = yld ? syn / (sbt < 1e-300 ? 1e-300 : sbt) : 1.;
    double s[6];
    for (int i = 0; i < 6; i++) s[i] = st[i] * fac;
    double lv = sv[3] + tr;
    double pn = M.pres == 0 ? M.K * expm1(-lv) : -po + M.K * -tr;
    double acc = 0.;
    for (int i = 0; i < 6; i++) {
        double dp = de[i] - (s[i] - so[i]) / (2. * G);
        double w = i < 3 ? 1. : 2.;
        acc += (so[i] + s[i]) * dp * w;
    }
    dener = 0.5 * acc;
    for (int i = 0; i < 6; i++) sig[i] = s[i];
    for (int i = 0; i < 3; i++) sig[i] -= pn;
    sv1[0] = ep + dep;
    sv1[1] = M.vp == 1 ? alpha * dep / dt + (1. - alpha) * sv[1] : rate;
    sv1[2] = syn;
    sv1[3] = lv;
    if (M.x.therm) sv1[4] = sv[4] + M.x.heat * dener;
}

// solid_delete: deletion flag of a J2 point, plastic strain above eps_max.
// Notes: false for the other material types.
// References:
//   solid_materials.py, J2JohnsonCookSolid.delete_flag (torch reference).
FEX_HD inline bool solid_delete(const SolidMat& M, const double* sv1) {
    return M.type == 1 && sv1[0] > M.eps_max;
}

// ---------------------------------------------------------------------------------------
// FailureMaterial with one DuctileDamage criterion (failure.py FailureMaterial.update,
// ductile.py DuctileDamage.evaluate / energy_split, the initiation criteria)
// ---------------------------------------------------------------------------------------

// mises6: von Mises stress of a 3D stress 11 22 33 12 23 13.
// Notes: sqrt(3/2 s : s) with s the deviator.
// References:
//   failure.py, _vm_solid; ductile.py, _mises (torch reference).
FEX_HD inline double mises6(const double* s) {
    double p = (s[0] + s[1] + s[2]) / 3.;
    double d0 = s[0] - p, d1 = s[1] - p, d2 = s[2] - p;
    return sqrt(1.5 * ((d0 * d0 + d1 * d1 + d2 * d2) + 2. * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5])));
}

// triax6: stress triaxiality, mean stress over von Mises stress, of a 3D stress.
// Notes: positive in tension; the von Mises stress is bounded below by 1e-20.
// References:
//   failure.py, triaxiality (torch reference).
FEX_HD inline double triax6(const double* s) {
    double vm = mises6(s);
    return ((s[0] + s[1] + s[2]) / 3.) / (vm < 1e-20 ? 1e-20 : vm);
}

// eig3: eigenvalues l0, l1, l2 (unordered) of a symmetric 3 x 3 tensor s (11 22 33 12 23 13).
// Notes:
//   Cyclic Jacobi rotations until the sum of squares of the off-diagonal terms is at most 1e-36
//   of that of the diagonal, at most 30 sweeps. The torch reference calls torch.linalg.eigvalsh,
//   so the results agree to round-off.
// References:
//   ductile.py, _principal_3d (torch reference).
FEX_HD inline void eig3(const double* s, double& l0, double& l1, double& l2) {
    double A[3][3] = {{s[0], s[3], s[5]}, {s[3], s[1], s[4]}, {s[5], s[4], s[2]}};
    for (int sweep = 0; sweep < 30; sweep++) {
        double off = A[0][1] * A[0][1] + A[1][2] * A[1][2] + A[0][2] * A[0][2];
        double dg = A[0][0] * A[0][0] + A[1][1] * A[1][1] + A[2][2] * A[2][2];
        if (off <= 1e-36 * dg || off == 0.) break;
        for (int p = 0; p < 2; p++)
            for (int q = p + 1; q < 3; q++) {
                double apq = A[p][q];
                if (apq == 0.) continue;
                double th = (A[q][q] - A[p][p]) / (2. * apq);
                double t = (th >= 0. ? 1. : -1.) / (fabs(th) + sqrt(th * th + 1.));
                double c = 1. / sqrt(t * t + 1.), sn = t * c;
                for (int k = 0; k < 3; k++) {          // A <- A J (columns p, q)
                    double akp = A[k][p], akq = A[k][q];
                    A[k][p] = c * akp - sn * akq;
                    A[k][q] = sn * akp + c * akq;
                }
                for (int k = 0; k < 3; k++) {          // A <- J^T A (rows p, q)
                    double apk = A[p][k], aqk = A[q][k];
                    A[p][k] = c * apk - sn * aqk;
                    A[q][k] = sn * apk + c * aqk;
                }
                A[p][q] = A[q][p] = 0.;
            }
    }
    l0 = A[0][0]; l1 = A[1][1]; l2 = A[2][2];
}

// eig_spread: largest minus smallest eigenvalue of a symmetric 3 x 3 tensor.
// Notes: twice the largest shear stress; used by the shear criterion of the ductile damage.
// References:
//   ductile.py, shear_stress_ratio (torch reference).
FEX_HD inline double eig_spread(const double* s) {
    double l0, l1, l2;
    eig3(s, l0, l1, l2);
    return dmax(dmax(l0, l1), l2) - dmin(dmin(l0, l1), l2);
}

// eig_max: largest eigenvalue of a symmetric 3 x 3 tensor.
// Notes: the largest principal stress of the Cockcroft-Latham criterion.
// References:
//   failure.py, CockcroftLathamFailure.evaluate (torch reference).
FEX_HD inline double eig_max(const double* s) {
    double l0, l1, l2;
    eig3(s, l0, l1, l2);
    return dmax(dmax(l0, l1), l2);
}

// interp_clamped: value at x of a curve of m points xs, ys, constant beyond its ends.
// Notes: piecewise linear; one point gives its ordinate.
// References:
//   ductile.py, _interp_clamped (torch reference).
FEX_HD inline double interp_clamped(const double* xs, const double* ys, int m, double x) {
    if (m == 1) return ys[0];
    double xc = x < xs[0] ? xs[0] : (x > xs[m - 1] ? xs[m - 1] : x);
    int cnt = 0;
    while (cnt < m && xs[cnt] <= xc) cnt++;
    int i = cnt - 1;
    if (i < 0) i = 0;
    if (i > m - 2) i = m - 2;
    return ys[i] + (ys[i + 1] - ys[i]) * (xc - xs[i]) / (xs[i + 1] - xs[i]);
}

// tab_limit: limit strain tabulated against a stress measure x and the strain rate r.
// Parameters:
//   t  table nrate, rates, then per rate m, xs (m), ys (m) (MatExt ftoff)
// Notes:
//   interp_clamped in x on the two curves around r, then linear in ln(rate) between positive
//   rates (linear in the rate from a rate 0), constant beyond the first and last rates.
// References:
//   ductile.py, _TabulatedLimit.limit, _interp_rows (torch reference).
FEX_HD inline double tab_limit(const double* t, double x, double r) {
    int nr = (int)t[0];
    const double* rs = t + 1;
    const double* c = rs + nr;
    double v[2];
    if (nr == 1) {
        int m = (int)c[0];
        return interp_clamped(c + 1, c + 1 + m, m, x);
    }
    double rc = r < rs[0] ? rs[0] : (r > rs[nr - 1] ? rs[nr - 1] : r);
    int cnt = 0;
    while (cnt < nr && rs[cnt] <= rc) cnt++;
    int j = cnt - 1;
    if (j < 0) j = 0;
    if (j > nr - 2) j = nr - 2;
    for (int k = 0; k < j; k++) c += 1 + 2 * (int)c[0];
    for (int q = 0; q < 2; q++) {
        int m = (int)c[0];
        v[q] = interp_clamped(c + 1, c + 1 + m, m, x);
        c += 1 + 2 * m;
    }
    double r0 = rs[j], r1 = rs[j + 1], w;
    if (r0 > 0) w = (log(rc) - log(r0)) / (log(r1) - log(r0));
    else w = (rc - r0) / (r1 - r0);
    return v[0] + w * (v[1] - v[0]);
}

// init_strain: plastic strain at damage initiation of mechanism k.
// Parameters:
//   sg    (6,) stress at the end of the increment;  rate  plastic strain rate
//   hasT  the material has a temperature;  T  its value
// Notes:
//   ini 0 (ductile): table in the triaxiality eta and the rate.
//   ini 1 (shear): table in theta_s = (q + ks p) / tau_max and the rate, q the von Mises stress,
//   p the pressure (compression positive), tau_max >= 1e-20 the largest shear stress.
//   ini 2 (Johnson-Cook): [d1 + d2 exp(-d3 eta)] [1 + d4 ln(max(1, rate / eps_dot0))]
//   (1 + d5 That), That bounded to [0, 1], no d5 factor without a temperature; d3 has the sign
//   convention of Abaqus.
// References:
//   ductile.py, DuctileInitiation.strain, ShearInitiation.strain, JohnsonCookInitiation.strain
//   (torch reference).
//   H. Hooputra, H. Gese, H. Dell and H. Werner, A comprehensive failure model for
//   crashworthiness simulation of aluminium extrusions, International Journal of
//   Crashworthiness 9 (2004) 449-464.
//   G. R. Johnson and W. H. Cook, Engineering Fracture Mechanics 21 (1985) 31-48.
FEX_HD inline double init_strain(const MatExt& X, const double* tab, int k, const double* sg, double rate,
                                 bool hasT, double T) {
    if (X.ini[k] == 0) return tab_limit(tab + X.ftoff[k], triax6(sg), rate);
    if (X.ini[k] == 1) {
        double q = mises6(sg);
        double p = -(sg[0] + sg[1] + sg[2]) / 3.;
        double tmax = 0.5 * eig_spread(sg);
        tmax = tmax < 1e-20 ? 1e-20 : tmax;
        return tab_limit(tab + X.ftoff[k], (q + X.ks[k] * p) / tmax, rate);
    }
    const double* d = X.d[k];
    double ef = d[0] + d[1] * exp(-d[2] * triax6(sg));
    if (d[3] != 0.) {
        double r = rate / X.jed0[k];
        ef = ef * (1. + d[3] * log(r < 1. ? 1. : r));
    }
    if (d[4] != 0. && hasT) {
        double th = (T - X.jtr[k]) / (X.jtm[k] - X.jtr[k]);
        th = th < 0. ? 0. : (th > 1. ? 1. : th);
        ef = ef * (1. + d[4] * th);
    }
    return ef;
}

// evo_damage: damage of mechanism k after initiation, in [0, 1] (DamageEvolution.damage).
// Parameters:
//   u    equivalent plastic displacement since initiation
//   sy0  yield stress at initiation (linear energy law)
//   g    integral of the yield stress over u (exponential energy law)
// Notes:
//   displacement, linear: u / uf;  exponential: (1 - exp(-alpha u / uf)) / (1 - exp(-alpha));
//   energy, linear: u sy0 / (2 Gf);  exponential: 1 - exp(-g / Gf). val is uf or Gf.
// References:
//   ductile.py, DamageEvolution.damage (torch reference).
//   A. Hillerborg, M. Modeer and P.-E. Petersson, Analysis of crack formation and crack growth in
//   concrete by means of fracture mechanics and finite elements, Cement and Concrete Research 6
//   (1976) 773-781.
FEX_HD inline double evo_damage(const MatExt& X, int k, double u, double sy0, double g) {
    double v = X.val[k], r;
    if (X.kind[k] == 0) {
        double x = u / v;
        if (X.soft[k] == 0) r = x;
        else r = (1. - exp(-X.alpha[k] * x)) / (1. - exp(-X.alpha[k]));
    } else if (X.soft[k] == 0) {
        r = u * sy0 / (2. * v);
    } else {
        r = 1. - exp(-g / v);
    }
    return r < 0. ? 0. : (r > 1. ? 1. : r);
}

// ductile_eval: ductile damage of one point in the increment (DuctileDamage.evaluate).
// Parameters:
//   sg      (6,) effective (undamaged) stress at the end;  dpla  plastic strain increment
//   L       characteristic length;  hasT, T  temperature of the material
//   live    the point has not failed before
//   v, out  variables at the start and the end: per mechanism omega, u, d and the yield stress
//           at initiation or its integral over u; then D (i_D). The energy (i_W) is not set here
//   failed  out, D reaches dmax in this increment (with del);  scale  out, 1 - D
// Notes:
//   omega_k += dpla / eps_D,k. The part of dpla beyond omega_k = 1, times L, adds to u_k, and
//   evo_damage gives d_k, which never decreases; a mechanism without evolution has d_k = 0.
//   Dc = max d_k (comb 0) or 1 - prod(1 - d_k) (comb 1), at most dmax. With viscosity
//   D = (dt Dc + visc D^n) / (dt + visc), else D = Dc; D never decreases. The deletion test uses
//   max(D, Dc) >= dmax (1 - 1e-9), as the regularised D tends to Dc without reaching it.
// References:
//   ductile.py, DuctileDamage.evaluate (torch reference).
FEX_HD inline void ductile_eval(const MatExt& X, const double* tab, const double* sg, double dpla, double L,
                                double dt, bool hasT, double T, bool live, const double* v, double* out,
                                bool& failed, double& scale) {
    double rate = dt > 0 ? dpla / dt : 0.;
    double seq = mises6(sg);
    double Dc = 0., prod = 1.;
    for (int k = 0; k < X.nmech; k++) {
        int j = 4 * k;
        double om0 = v[j], u0 = v[j + 1], d0 = v[j + 2], aux0 = v[j + 3];
        double ef = init_strain(X, tab, k, sg, rate, hasT, T);
        double efs = ef > 0 ? ef : 1.;
        bool acc = live && dpla > 0 && ef > 0;
        double om1 = acc ? om0 + dpla / efs : om0;
        double span = om1 - om0;
        span = span < 1e-300 ? 1e-300 : span;
        double fr = (om1 - 1.) / span;
        fr = fr < 0. ? 0. : (fr > 1. ? 1. : fr);
        double frac = om0 >= 1. ? 1. : fr;
        frac = acc ? frac : 0.;
        double du = L * dpla * frac;
        out[j] = om1;
        double dk;
        if (!X.evo[k]) {
            dk = 0.;
        } else {
            bool started = om1 >= 1.;
            bool nw = started && (om0 < 1.) && live;
            double u1 = live ? u0 + du : u0;
            double aux1 = aux0;
            if (X.kind[k] == 1 && X.soft[k] == 0) aux1 = nw ? seq : aux0;
            else if (X.kind[k] == 1) aux1 = live ? aux0 + seq * du : aux0;
            double d1 = started ? evo_damage(X, k, u1, aux1, aux1) : d0;
            d1 = dmax(d1, d0);
            out[j + 1] = u1; out[j + 2] = d1; out[j + 3] = aux1;
            dk = d1;
        }
        if (k == 0) Dc = dk;
        else Dc = dmax(Dc, dk);
        prod = prod * (1. - dk);
    }
    if (X.comb == 1) Dc = 1. - prod;
    Dc = dmin(Dc, X.dmax);
    double Dold = v[X.i_D], Dn;
    if (X.visc > 0.) Dn = (dt * Dc + X.visc * Dold) / (dt + X.visc);
    else Dn = Dc;
    Dn = live ? dmax(Dn, Dold) : Dold;
    out[X.i_D] = Dn;
    double Dt = dmax(Dn, Dc);
    failed = X.del ? (live && Dt >= X.dmax * (1. - 1e-9)) : false;
    scale = 1. - Dn;
}

// elastic_energy: elastic energy density of the stress s (11 22 33 12 23 13).
// Notes: p^2 / (2 K) + dev(s) : dev(s) / (4 G), with K and G from E and nu.
// References:
//   ductile.py, _elastic_energy (torch reference).
FEX_HD inline double elastic_energy(const SolidMat& M, const double* s) {
    double G = M.E / (2. * (1. + M.nu));
    double K = M.E / (3. * (1. - 2. * M.nu));
    double p = (s[0] + s[1] + s[2]) / 3.;
    double d0 = s[0] - p, d1 = s[1] - p, d2 = s[2] - p;
    return p * p / (2. * K) + ((d0 * d0 + d1 * d1 + d2 * d2) + 2. * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]))
           / (4. * G);
}

// ---------------------------------------------------------------------------------------
// OpenRadioss failure criteria of failure.py on 3D stresses (one point). Parameters and
// tables in tab from cpoff (written by fused_solid._crit_tables); a curve is m, xs (m), ys (m).
//   JohnsonCookFailure      d1 d2 d3 d4 eps_dot0 epsf_min d5 t_melt t_ref
//   TabulatedFailure        nrate yscale rate_scale dcrit dd dn fade ecrit fade_exp size
//                           size_scale el_ref shear_limit biax_limit, rates (nrate), the
//                           nrate curves, then the size curve (size = 1)
//   BiquadFailure           a0 a1 a2 b0 b1 b2 sflag s1x s1y ka kb icoup dcrit exp reg el_ref,
//                           then the regularisation curve (reg = 1)
//   CockcroftLathamFailure  c0 alpha
// ---------------------------------------------------------------------------------------

// tpow: x^e as torch.pow of a tensor and a scalar exponent.
// Notes:
//   The special cases of ATen (exponents 0, 1, 2, 3, 0.5, -0.5, -1, -2) are evaluated without pow,
//   so that the round-off follows torch; std::pow otherwise.
// References: none (elementary algebra).
FEX_HD inline double tpow(double x, double e) {
    if (e == 0.) return 1.;
    if (e == 1.) return x;
    if (e == 2.) return x * x;
    if (e == 3.) return x * x * x;
    if (e == 0.5) return sqrt(x);
    if (e == -0.5) return 1. / sqrt(x);
    if (e == -1.) return 1. / x;
    if (e == -2.) return 1. / (x * x);
    return pow(x, e);
}

// interp_tab: value at x of the curve at c (m, xs (m), ys (m)), extrapolated linearly.
// Notes: piecewise linear; beyond the ends the end segments are extended. Needs m >= 2.
// References:
//   tabulated.py, interp_linear (torch reference).
FEX_HD inline double interp_tab(const double* c, double x) {
    int m = (int)c[0];
    const double* xs = c + 1;
    const double* ys = xs + m;
    int cnt = 0;                       // searchsorted(right=True): entries <= x
    while (cnt < m && xs[cnt] <= x) cnt++;
    int i = cnt - 1;
    if (i < 0) i = 0;
    if (i > m - 2) i = m - 2;
    double s = (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]);
    return ys[i] + s * (x - xs[i]);
}

// jc_fail: Johnson-Cook damage of one point (JohnsonCookFailure.evaluate).
// Parameters:
//   p     parameters d1 d2 d3 d4 eps_dot0 epsf_min d5 t_melt t_ref
//   tx    triaxiality;  rate  strain rate;  dpla  plastic strain increment;  T  temperature
//   live  the point has not failed before
//   v, out  damage D at the start and the end;  failed  out, D >= 1 in this increment
// Notes:
//   ef = [d1 + d2 exp(d3 tx)] [1 + d4 ln(max(1, rate / eps_dot0))] (1 + d5 That), at least
//   epsf_min; D += dpla / ef when dpla > 0 and ef > 0. The stored D is at most 1.
// References:
//   failure.py, JohnsonCookFailure.evaluate (torch reference).
//   G. R. Johnson and W. H. Cook, Fracture characteristics of three metals subjected to various
//   strains, strain rates, temperatures and pressures, Engineering Fracture Mechanics 21 (1985)
//   31-48.
FEX_HD inline void jc_fail(const double* p, double tx, double rate, double dpla, double T, bool live,
                           const double* v, double* out, bool& failed) {
    double ef = p[0] + p[1] * exp(p[2] * tx);
    if (p[3] != 0.) {
        double r = rate / p[4];
        ef = ef * (1. + p[3] * log(r < 1. ? 1. : r));
    }
    ef = ef < p[5] ? p[5] : ef;
    if (p[6] != 0.) {
        double th = (T - p[8]) / (p[7] - p[8]);
        th = th < 0. ? 0. : (th > 1. ? 1. : th);
        ef = ef * (1. + p[6] * th);
        ef = ef < p[5] ? p[5] : ef;
    }
    double D = v[0];
    bool acc = live && dpla > 0 && ef > 0;
    D = acc ? D + dpla / ef : D;
    failed = live && D >= 1.;
    out[0] = D > 1. ? 1. : D;
}

// tab_fail: tabulated failure strain with damage and fading (TabulatedFailure.evaluate).
// Parameters:
//   p       parameters and curves (layout above);  tx  triaxiality;  rate  strain rate
//   dpla    plastic strain increment;  lc  element length;  live  not failed before
//   v, out  variables at the start and the end: D, and F, G with fading
//   failed  out, D >= dcrit
//   scale, hs  out, stress factor and hs = true, set with fading only
// Notes:
//   ef(tx, rate) from the curves, linear in tx and in the rate, both extrapolated linearly, times
//   yscale and, with a size curve g, size_scale g(lc / el_ref) (only for shear_limit < tx <
//   biax_limit unless these are -1, 1). With m = n D^(1 - 1/n) (1 at D = 0):
//     D += m dpla / ef while D < dcrit.
//   Fading (fade_exp != 0): F += m dpla / ecrit for tx >= 0; once F >= 1,
//   G += m dpla / (ef - ecrit); for G > dd the scale is 1 - ((G - dd) / (1 - dd))^fade_exp, not
//   below 0.
// References:
//   failure.py, TabulatedFailure.evaluate, failure_strain (torch reference).
//   Radioss Reference Guide, /FAIL/TAB1.
FEX_HD inline void tab_fail(const double* p, double tx, double rate, double dpla, double lc, bool live,
                            const double* v, double* out, bool& failed, double& scale, bool& hs) {
    int nr = (int)p[0];
    const double* rs = p + 14;
    const double* c = rs + nr;
    double ef;
    if (nr == 1) {
        ef = interp_tab(c, tx);
    } else {
        double q = rate / p[2];
        int cnt = 0;
        while (cnt < nr && rs[cnt] <= q) cnt++;
        int j = cnt - 1;
        if (j < 0) j = 0;
        if (j > nr - 2) j = nr - 2;
        for (int k = 0; k < j; k++) c += 1 + 2 * (int)c[0];
        double y1 = interp_tab(c, tx);
        c += 1 + 2 * (int)c[0];
        double y2 = interp_tab(c, tx);
        ef = y1 + (q - rs[j]) / (rs[j + 1] - rs[j]) * (y2 - y1);
    }
    ef = ef * p[1];
    if (p[9] != 0.) {
        const double* sc = rs + nr;
        for (int k = 0; k < nr; k++) sc += 1 + 2 * (int)sc[0];
        double g = p[10] * interp_tab(sc, lc / p[11]);
        if (p[12] == -1. && p[13] == 1.) ef = ef * g;
        else ef = (tx > p[12] && tx < p[13]) ? ef * g : ef;
    }
    double n = p[5], D = v[0], dcrit = p[3];
    double dp = D > 0 ? n * tpow(D < 1e-300 ? 1e-300 : D, 1. - 1. / n) : 1.;
    bool acc = live && D < dcrit;
    double inc = dp * dpla / (ef > 0 ? ef : 1.);
    double Dn = (acc && ef > 0) ? D + inc : D;
    out[0] = Dn;
    if (p[6] != 0.) {
        double F = v[1], G = v[2], ecrit = p[7], dd = p[4];
        bool soft = acc && Dn <= dcrit;
        F = (soft && tx >= 0) ? F + dp * dpla / ecrit : F;
        bool grow = soft && F >= 1.;
        G = grow ? G + dp * dpla / (ef - ecrit) : G;
        out[1] = F;
        out[2] = G;
        double gd = G - dd;
        gd = gd < 0. ? 0. : gd;
        double s = 1. - tpow(gd / (1. - dd), p[8]);
        s = s < 0. ? 0. : s;
        scale = G > dd ? s : 1.;
        hs = true;
    }
    failed = live && Dn >= dcrit;
}

// biquad_fail: failure strain of two parabolas in the triaxiality (BiquadFailure.evaluate).
// Parameters:
//   p       parameters and regularisation curve (layout above);  tx  triaxiality
//   dpla    plastic strain increment;  lc  element length;  live  not failed before
//   v, out  damage D at the start and the end;  failed  out, D >= 1
//   scale, hs  out, stress factor and hs = true, set with icoup = 1 only
// Notes:
//   ef = a0 + a1 tx + a2 tx^2 for tx <= 1/3; beyond, b0 + b1 tx + b2 tx^2 (sflag 1) or
//   s1y + k (tx - s1x)^2 with k = ka for tx <= s1x, else kb. With reg = 1 times the curve at
//   lc / el_ref. D += dpla / max(ef, 1e-6), at most 1. With icoup = 1 and D >= dcrit the scale is
//   1 - ((D - dcrit) / (1 - dcrit))^exp (0 for dcrit >= 1).
// References:
//   failure.py, BiquadFailure.evaluate, failure_strain (torch reference).
//   Radioss Reference Guide, /FAIL/BIQUAD.
FEX_HD inline void biquad_fail(const double* p, double tx, double dpla, double lc, bool live, const double* v,
                               double* out, bool& failed, double& scale, bool& hs) {
    double t = tx;
    double e1 = p[0] + p[1] * t + p[2] * t * t;
    double e2;
    if (p[6] == 1.) {
        e2 = p[3] + p[4] * t + p[5] * t * t;
    } else {
        double dx = t - p[7];
        e2 = t <= p[7] ? p[8] + p[9] * (dx * dx) : p[8] + p[10] * (dx * dx);
    }
    double ef = t <= 1. / 3. ? e1 : e2;
    if (p[14] != 0.) ef = ef * interp_tab(p + 16, lc / p[15]);
    double D = v[0];
    bool acc = live && dpla != 0.;
    double Dn = D + dpla / (ef < 1e-6 ? 1e-6 : ef);
    Dn = Dn > 1. ? 1. : Dn;
    D = acc ? Dn : D;
    failed = live && D >= 1.;
    out[0] = D;
    if (p[11] == 1.) {
        double dcrit = p[12], s;
        if (dcrit < 1.) {
            double x = D - dcrit;
            x = x < 0. ? 0. : x;
            double den = 1. - dcrit;
            s = 1. - tpow(x / (den > 1e-20 ? den : 1e-20), p[13]);
        } else {
            s = 0.;
        }
        scale = D >= dcrit ? s : 1.;
        hs = true;
    }
}

// cl_fail: Cockcroft-Latham plastic work criterion (CockcroftLathamFailure.evaluate).
// Parameters:
//   p       c0, alpha;  sg  (6,) stress;  eps  (6,) total strain at the end of the increment
//   dpla    plastic strain increment;  live  not failed before
//   v, out  variables at the start and the end: strain measure, W, filtered principal stress
//   failed  out, W / |c0| >= 1
// Notes:
//   W += max(s1, 0) de, s1 = alpha sigma_1 + (1 - alpha) s1_old with sigma_1 the largest
//   principal stress. c0 > 0: de = dpla; c0 < 0: the increase of sqrt(2/3 e : e), e the deviator
//   of the total strain.
// References:
//   failure.py, CockcroftLathamFailure.evaluate (torch reference).
//   M. G. Cockcroft, D. J. Latham, Ductility and the workability of metals, Journal of the
//   Institute of Metals 96 (1968) 33-39.
//   Radioss Reference Guide, /FAIL/COCKCROFT.
FEX_HD inline void cl_fail(const double* p, const double* sg, const double* eps, double dpla, bool live,
                           const double* v, double* out, bool& failed) {
    double c0 = p[0], al = p[1];
    double E0 = v[0], W = v[1], S1o = v[2], de, En;
    if (c0 < 0) {
        const double* e = eps;
        double h = (e[0] + e[1] + e[2]) / 3.;
        double a = e[0] - h, b = e[1] - h, c = e[2] - h;
        double e2 = (a * a + b * b + c * c) + 0.5 * (e[3] * e[3] + e[4] * e[4] + e[5] * e[5]);
        double eeq = sqrt(2. / 3.) * sqrt(e2);
        de = eeq - E0;
        de = de < 0. ? 0. : de;
        En = eeq;
    } else {
        de = dpla;
        En = E0 + dpla;
    }
    double s1 = eig_max(sg);
    s1 = al * s1 + (1. - al) * S1o;
    double Wn = W + (s1 < 0. ? 0. : s1) * de;
    out[0] = live ? En : E0;
    out[1] = live ? Wn : W;
    out[2] = live ? s1 : S1o;
    double ac = c0 < 0 ? -c0 : c0;
    failed = live && out[1] / (ac > 1e-20 ? ac : 1e-20) >= 1.;
}

// failed_stress: stress of a failed point (FailureMaterial._failed_stress, 3D).
// Notes:
//   mode 1 zero, 2 the pressure only, 3 a compressive pressure only; out may alias s.
// References:
//   failure.py, FailureMaterial._failed_stress (torch reference).
FEX_HD inline void failed_stress(int mode, const double* s, double* out) {
    double p = (s[0] + s[1] + s[2]) / 3.;
    if (mode == 3) p = p > 0. ? 0. : p;
    for (int i = 0; i < 6; i++) out[i] = (mode == 1 || i >= 3) ? 0. : p;
}

// fail_start: stress so of the undamaged material at the start of the increment; returns whether the point has failed before.
// Parameters: so_in (6,) stress of the point; sv its state.
// Notes: with softening the material keeps its own stress in the state (i_sig); a failed point keeps the stress of failed_stress.
// References: failure.py, FailureMaterial.update (torch reference).
FEX_HD inline bool fail_start(const MatExt& X, const double* so_in, const double* sv, double* so) {
    bool fo = false;
    for (int c = 0; c < X.ncrit; c++) fo = fo || sv[X.cic[c]] > 0.5;
    for (int i = 0; i < 6; i++) so[i] = X.fsoft ? sv[X.i_sig + i] : so_in[i];
    if (fo) failed_stress(X.fmode, so, so);
    return fo;
}

// fail_finish: criteria, damage and energies of a point after the update of its material (second part of fail_update).
// Parameters: so, fo of fail_start; sg, svm, den stress, state and dissipated energy density from solid_update; the others as fail_update.
// Notes: those of fail_update.
// References: failure.py, FailureMaterial.update (torch reference).
FEX_HD inline void fail_finish(const SolidMat& M, const double* tab, const double* d, const double* so, bool fo, const double* sg, const double* svm,
                               double den, const double* sv, double dt, double charlen, double* sig, double* sv1, double& dener, double& dmd) {
    const MatExt& X = M.x;
    double dpla = svm[0] - sv[0];
    dpla = dpla < 0. ? 0. : dpla;
    for (int k = 0; k < X.nsv; k++) sv1[k] = sv[k];
    for (int k = 0; k < X.k0; k++) sv1[k] = svm[k];
    for (int i = 0; i < 6; i++) sv1[X.i_eps + i] = sv[X.i_eps + i] + d[i];
    double lc = sv[X.i_lc];
    if (charlen >= 0.) {
        lc = X.ccur ? charlen : (lc > 0 ? lc : charlen);
        sv1[X.i_lc] = lc;
    }
    bool hasT = X.ti >= 0;
    double T = hasT ? svm[X.ti] : 0.;
    double rate = X.k0 > 1 ? svm[1] : 0.;
    double tx = triax6(sg);
    bool have = false;
    double scale = 1.;
    for (int c = 0; c < X.ncrit; c++) {
        const int ic = X.cic[c];
        const double* p = tab + X.cpoff[c];
        bool live = sv[ic] < 0.5 && !fo;
        bool fnew = false, hs = false;
        double s = 1.;
        switch (X.ctype[c]) {
        case 0:
            ductile_eval(X, tab, sg, dpla, lc, dt, hasT, T, live, sv + ic + 1, sv1 + ic + 1, fnew, s);
            hs = true;
            break;
        case 1:
            jc_fail(p, tx, rate, dpla, T, live, sv + ic + 1, sv1 + ic + 1, fnew);
            break;
        case 2:
            tab_fail(p, tx, rate, dpla, lc, live, sv + ic + 1, sv1 + ic + 1, fnew, s, hs);
            break;
        case 3:
            biquad_fail(p, tx, dpla, lc, live, sv + ic + 1, sv1 + ic + 1, fnew, s, hs);
            break;
        default:
            cl_fail(p, sg, sv1 + X.i_eps, dpla, live, sv + ic + 1, sv1 + ic + 1, fnew);
            break;
        }
        sv1[ic] = fnew ? 1. : sv[ic];
        if (hs) {
            scale = have ? scale * s : s;
            have = true;
        }
    }
    bool failed = false;
    for (int c = 0; c < X.ncrit; c++) failed = failed || sv1[X.cic[c]] > 0.5;
    double sf[6];
    if (failed) failed_stress(X.fmode, sg, sf);
    for (int i = 0; i < 6; i++) {
        if (X.fsoft) sv1[X.i_sig + i] = failed ? 0. : sg[i];
        double si = failed ? sf[i] : sg[i];
        sig[i] = have ? si * scale : si;
    }
    if (X.nmech > 0) {         // DuctileDamage: energy split (and heating by the plastic part)
        const int cv = X.i_crit + 1;
        double D0 = sv[cv + X.i_D], D1 = sv1[cv + X.i_D];
        double dwp = (1. - 0.5 * (D0 + D1)) * den;
        double dwd = 0.5 * (elastic_energy(M, so) + elastic_energy(M, sg)) * (D1 - D0);
        if (X.hsplit) sv1[X.ti] = sv[X.ti] + X.heat * dwp;
        sv1[cv + X.i_W] = sv[cv + X.i_W] + dwd;
        dwd = fo ? 0. : dwd;
        dmd = dwd;
        double out = dwp + dwd;
        dener = fo ? 0. : out;
    } else {
        dmd = 0.;
        dener = fo ? 0. : den;
    }
}

// fail_update: J2 material with failure criteria, one point (FailureMaterial.update, solids).
// Parameters:
//   d        (6,) strain increment, engineering shear
//   so_in    (6,) stress of the start passed by the block (used without a softening criterion)
//   sv, sv1  state at the start and out: material (k0), total strain, length, stress before
//            softening, then per criterion its flag and its variables
//   charlen  element length; < 0: no length passed
//   sig      out, (6,) stress after failure and softening
//   dener    out, dissipated energy density
//   dmd      out, damage dissipation density (last_dmd, 0 without DuctileDamage)
// Notes:
//   The wrapped material is updated with the stress before softening (solid_update), then the
//   criteria are evaluated in their order on the new stress (ductile_eval, jc_fail, tab_fail,
//   biquad_fail, cl_fail) for the points not failed before. A failed point gets failed_stress.
//   The product of the softening scales multiplies the returned stress only.
//   The length is that of the first increment, or the current one with ccur.
//   DuctileDamage splits the dissipation: plastic (1 - Dm) dener, Dm the mean damage, and damage
//   Ym (D^{n+1} - D^n), Ym the mean elastic_energy of the start and end stresses; with hsplit
//   only the plastic part heats the point. Points failed before dissipate nothing.
// References:
//   failure.py, FailureMaterial.update; ductile.py, DuctileDamage.energy_split (torch reference).
FEX_HD inline void fail_update(const SolidMat& M, const double* tab, const double* d, const double* so_in,
                               const double* sv, double dt, double alpha, double charlen, double* sig,
                               double* sv1, double& dener, double& dmd) {
    double so[6], sg[6], svm[MAXSVS], den;
    const bool fo = fail_start(M.x, so_in, sv, so);
    solid_update(M, tab, d, so, sv, dt, alpha, sg, svm, den);
    fail_finish(M, tab, d, so, fo, sg, svm, den, sv, dt, charlen, sig, sv1, dener, dmd);
}

// ---------------------------------------------------------------------------------------
// Hyperelastic materials (hyperelastic.py), SolidMat type 2: base PolynomialHyperelastic
// (any C_ij, D_i; Neo-Hooke, Mooney-Rivlin, reduced polynomial, Yeoh), OgdenHyperelastic
// (volumetric 'polynomial' / 'log') or ArrudaBoyceHyperelastic, alone or wrapped by
// Viscoelastic (finite-strain Prony series) or Mullins; type 3: Viscoelastic on ElasticSolid.
// ---------------------------------------------------------------------------------------

// (tpow: torch.pow of a tensor and a scalar, defined with the failure criteria above)

// jacobi_eig3: eigenvalues and eigenvectors of a symmetric 3 x 3 matrix.
// Parameters:
//   S  (9,) row-major, its symmetric part is used
//   w  out, (3,) eigenvalues, unordered;  Q  out, (9,) row-major, eigenvectors as columns
// Notes:
//   Cyclic Jacobi rotations until the sum of squares of the off-diagonal terms is at most 1e-40
//   of that of the diagonal, at most 50 sweeps. The torch reference calls torch.linalg.eigh.
// References:
//   hyperelastic.py, OgdenHyperelastic._principal (torch reference).
FEX_HD inline void jacobi_eig3(const double* S, double* w, double* Q) {
    double A[3][3], V[3][3] = {{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) A[i][j] = 0.5 * (S[3 * i + j] + S[3 * j + i]);
    for (int sweep = 0; sweep < 50; sweep++) {
        double off = A[0][1] * A[0][1] + A[1][2] * A[1][2] + A[0][2] * A[0][2];
        double dg = A[0][0] * A[0][0] + A[1][1] * A[1][1] + A[2][2] * A[2][2];
        if (off <= 1e-40 * dg || off == 0.) break;
        for (int p = 0; p < 2; p++)
            for (int q = p + 1; q < 3; q++) {
                double apq = A[p][q];
                if (apq == 0.) continue;
                double th = (A[q][q] - A[p][p]) / (2. * apq);
                double t = (th >= 0. ? 1. : -1.) / (fabs(th) + sqrt(th * th + 1.));
                double c = 1. / sqrt(t * t + 1.), sn = t * c;
                for (int k = 0; k < 3; k++) {          // A <- A J, V <- V J (columns p, q)
                    double akp = A[k][p], akq = A[k][q];
                    A[k][p] = c * akp - sn * akq;
                    A[k][q] = sn * akp + c * akq;
                    double vkp = V[k][p], vkq = V[k][q];
                    V[k][p] = c * vkp - sn * vkq;
                    V[k][q] = sn * vkp + c * vkq;
                }
                for (int k = 0; k < 3; k++) {          // A <- J^T A (rows p, q)
                    double apk = A[p][k], aqk = A[q][k];
                    A[p][k] = c * apk - sn * aqk;
                    A[q][k] = sn * apk + c * aqk;
                }
                A[p][q] = A[q][p] = 0.;
            }
    }
    for (int k = 0; k < 3; k++) w[k] = A[k][k];
    for (int i = 0; i < 3; i++)
        for (int k = 0; k < 3; k++) Q[3 * i + k] = V[i][k];
}

// hyper_iso: deviatoric part of the hyperelastic base: Kirchhoff stress and energy.
// Parameters:
//   b    (9,) b = F F^T;  J  det F
//   tau  out, (9,) deviatoric Kirchhoff stress (_tau_iso); nullptr: not formed
//   W    out, energy per reference volume (_w_iso); nullptr: not formed
// Notes:
//   hb 1, Ogden, on the stretches lb_a = J^(-1/3) sqrt(w_a), w_a the eigenvalues of b (not below
//   1e-300):
//     W = sum_k t2_k (sum_a lb_a^alpha_k - 3),  tau_a = sum_k tc_k (lb_a^alpha_k - mean),
//   with t2 = 2 mu / alpha^2 and tc = 2 mu / alpha, along the eigenvectors of b.
//   Else, with bb = J^(-2/3) b and its invariants I1 = tr bb, I2 = (I1^2 - tr bb^2) / 2:
//     tau = 2 dev[(U1 + I1 U2) bb - U2 bb^2],  U_i = dW/dI_i.
//   hb 0, polynomial: W = sum C_ij (I1 - 3)^i (I2 - 3)^j.
//   hb 2, Arruda-Boyce: W = sum_k tc_k (I1^(k+1) - 3^(k+1)), U2 = 0.
// References:
//   hyperelastic.py, _tau_iso and _w_iso of OgdenHyperelastic, PolynomialHyperelastic and
//   ArrudaBoyceHyperelastic (torch reference).
//   G. A. Holzapfel, Nonlinear Solid Mechanics, Wiley, Chichester, 2000.
//   R. W. Ogden, Large deformation isotropic elasticity - on the correlation of theory and
//   experiment for incompressible rubberlike solids, Proc. R. Soc. Lond. A 326 (1972) 565-584.
//   E. M. Arruda and M. C. Boyce, A three-dimensional constitutive model for the large stretch
//   behavior of rubber elastic materials, J. Mech. Phys. Solids 41 (1993) 389-412.
FEX_HD inline void hyper_iso(const MatExt& X, const double* b, double J, double* tau, double* W) {
    if (X.hb == 1) {                                   // Ogden: principal stretches
        double w[3], Q[9], lb[3];
        jacobi_eig3(b, w, Q);
        double fj = pow(J, -1. / 3.);
        for (int a = 0; a < 3; a++) lb[a] = sqrt(w[a] < 1e-300 ? 1e-300 : w[a]) * fj;
        if (tau) {
            double ta[3] = {0., 0., 0.};
            for (int k = 0; k < X.nt; k++) {
                double p[3];
                for (int a = 0; a < 3; a++) p[a] = tpow(lb[a], X.t1[k]);
                double pm = ((p[0] + p[1]) + p[2]) / 3.;
                for (int a = 0; a < 3; a++) ta[a] = ta[a] + X.tc[k] * (p[a] - pm);
            }
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    tau[3 * i + j] = (Q[3 * i] * ta[0]) * Q[3 * j] + (Q[3 * i + 1] * ta[1]) * Q[3 * j + 1]
                                     + (Q[3 * i + 2] * ta[2]) * Q[3 * j + 2];
        }
        if (W) {
            double s = 0.;
            for (int k = 0; k < X.nt; k++) {
                double p = (tpow(lb[0], X.t1[k]) + tpow(lb[1], X.t1[k])) + tpow(lb[2], X.t1[k]);
                s = s + X.t2[k] * (p - 3.);
            }
            *W = s;
        }
        return;
    }
    // invariants of bbar = J^(-2/3) b (_invariants)
    double bb[9], bb2[9];
    double f = pow(J, -2. / 3.);
    for (int k = 0; k < 9; k++) bb[k] = f * b[k];
    double I1 = (bb[0] + bb[4]) + bb[8];
    matmul3(bb, bb, bb2);
    double I2 = 0.5 * (I1 * I1 - ((bb2[0] + bb2[4]) + bb2[8]));
    double U1 = 0., U2 = 0., Wv = 0.;
    if (X.hb == 0) {                                   // polynomial (_derivs)
        double a = I1 - 3., c = I2 - 3.;
        for (int k = 0; k < X.nt; k++) {
            int i = X.hti[k], j = X.htj[k];
            Wv = Wv + (X.tc[k] * tpow(a, i)) * tpow(c, j);
            if (i) U1 = U1 + ((X.tc[k] * i) * tpow(a, i - 1)) * tpow(c, j);
            if (j) U2 = U2 + ((X.tc[k] * j) * tpow(a, i)) * tpow(c, j - 1);
        }
    } else {                                           // Arruda-Boyce: tc = k_i, t1 = (i + 1) k_i
        double p3 = 1.;
        for (int k = 0; k < X.nt; k++) {
            U1 = U1 + X.t1[k] * tpow(I1, k);
            p3 = p3 * 3.;
            Wv = Wv + X.tc[k] * (tpow(I1, k + 1) - p3);
        }
    }
    if (tau) {
        double A[9];
        for (int k = 0; k < 9; k++) A[k] = (U1 + I1 * U2) * bb[k] - U2 * bb2[k];
        double tr = ((A[0] + A[4]) + A[8]) / 3.;
        A[0] -= tr; A[4] -= tr; A[8] -= tr;
        for (int k = 0; k < 9; k++) tau[k] = 2. * A[k];
    }
    if (W) *W = Wv;
}

// hyper_vol: volumetric Kirchhoff pressure J dU/dJ (_vol), tension positive.
// Notes:
//   hvol 0: U = sum_i (J - 1)^(2i) / D_i;  1: U = K (J - 1 - ln J), J dU/dJ = K (J - 1);
//   2 (Arruda-Boyce): U = ((J^2 - 1) / 2 - ln J) / D, J dU/dJ = (J^2 - 1) / D.
// References:
//   hyperelastic.py, _vol of the hyperelastic materials (torch reference).
FEX_HD inline double hyper_vol(const MatExt& X, double J) {
    if (X.hvol == 1) return X.hK * (J - 1.);
    if (X.hvol == 2) return (J * J - 1.) / X.hDab;
    double out = 0.;
    for (int k = 0; k < X.nd; k++) out = out + X.dc1[k] * tpow(J - 1., 2 * X.dex[k] - 1);
    return J * out;
}
// hyper_bulk: bulk tangent J dp/dJ of the volumetric term, p = dU/dJ (bulk_tangent).
// Notes:
//   hvol 0: J sum_i 2i (2i - 1) / D_i (J - 1)^(2i-2);  1: K / J;  2: (J + 1 / J) / D.
// References:
//   hyperelastic.py, bulk_tangent of the hyperelastic materials (torch reference).
FEX_HD inline double hyper_bulk(const MatExt& X, double J) {
    if (X.hvol == 1) return X.hK / J;
    if (X.hvol == 2) return (J + 1. / J) / X.hDab;
    double out = 0.;
    for (int k = 0; k < X.nd; k++) out = out + X.dc2[k] * tpow(J - 1., 2 * X.dex[k] - 2);
    return J * out;
}
// hyper_vol_energy: volumetric energy U(J) per reference volume (_vol_energy).
// Notes: the forms of U are given at hyper_vol.
// References:
//   hyperelastic.py, _vol_energy of the hyperelastic materials (torch reference).
FEX_HD inline double hyper_vol_energy(const MatExt& X, double J) {
    if (X.hvol == 1) return X.hK * ((J - 1.) - log(J));
    if (X.hvol == 2) return (0.5 * (J * J - 1.) - log(J)) / X.hDab;
    double out = 0.;
    for (int k = 0; k < X.nd; k++) out = out + tpow(J - 1., 2 * X.dex[k]) / X.dD[k];
    return out;
}

// left_cg: left Cauchy-Green tensor b = F F^T (row-major, (9,)).
// Notes: b must not alias F.
// References:
//   hyperelastic.py, _Hyperelastic.kirchhoff (torch reference).
FEX_HD inline void left_cg(const double* F, double* b) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) b[3 * i + j] = F[3 * i] * F[3 * j] + F[3 * i + 1] * F[3 * j + 1] + F[3 * i + 2] * F[3 * j + 2];
}

// voigt_div: Cauchy stress tau / J as 11 22 33 12 23 13 of a Kirchhoff stress tau (9,).
// Notes: reads the upper triangle of tau.
// References:
//   hyperelastic.py, _stress_voigt (torch reference).
FEX_HD inline void voigt_div(const double* tau, double J, double* sig) {
    sig[0] = tau[0] / J; sig[1] = tau[4] / J; sig[2] = tau[8] / J;
    sig[3] = tau[1] / J; sig[4] = tau[5] / J; sig[5] = tau[2] / J;
}

// hyper_track: effective moduli of the increment for the time step (_Hyperelastic._track).
// Parameters:
//   d        (6,) strain increment, engineering shear
//   so, sig  (6,) stress at the start and the end
//   sv, sv1  state at the start and out: 0 bulk modulus, 1 shear modulus
//   Kt       bulk tangent of the volumetric term (hyper_bulk)
// Notes:
//   sv1[0] = Kt; sv1[1] = ds : de / (2 de : de), at least 0, with ds and de the deviators of the
//   stress change and of the strain increment, or the previous value for |de| <= 1e-14.
// References:
//   hyperelastic.py, _Hyperelastic._track (torch reference).
FEX_HD inline void hyper_track(const double* d, const double* so, const double* sig, const double* sv, double Kt,
                               double* sv1) {
    double ev = (d[0] + d[1]) + d[2];
    double de[6], ds[6], ee = 0., dse = 0.;
    double dsm = (((sig[0] - so[0]) + (sig[1] - so[1])) + (sig[2] - so[2])) / 3.;
    for (int i = 0; i < 6; i++) {
        de[i] = i < 3 ? d[i] - ev / 3. : 0.5 * d[i];
        ds[i] = i < 3 ? (sig[i] - so[i]) - dsm : sig[i] - so[i];
        double w = i < 3 ? 1. : 2.;
        ee += de[i] * de[i] * w;
        dse += ds[i] * de[i] * w;
    }
    double ne = sqrt(ee);
    bool okG = ne > 1e-14;
    double Gh = 0.5 * dse / (okG ? ee : 1.);
    // bulk: tangent J dp/dJ of the volumetric term (not the secant dsm / ev, which follows
    // round-off for nearly incompressible rubber), as bulk_tangent in hyperelastic.py
    sv1[0] = Kt;
    sv1[1] = okG ? (Gh < 0. ? 0. : Gh) : sv[1];
}

// prony_coefs: coefficients of the update of a Prony integral over the increment.
// Parameters:
//   dt, tau  increment and relaxation time
//   E, a, b  out, z^{n+1} = E z^n + a B^n + b B^{n+1}
// Notes:
//   Exact for a history B linear in the increment: with x = dt / tau and f = (1 - e^-x) / x,
//   E = e^-x, a = f - E, b = 1 - f; f = 1 - x / 2 for x <= 1e-12.
// References:
//   hyperelastic.py, _prony_coefs (torch reference).
//   R. L. Taylor, K. S. Pister and G. L. Goudreau, Thermomechanical analysis of viscoelastic
//   solids, Int. J. Numer. Methods Eng. 2 (1970) 45-59.
FEX_HD inline void prony_coefs(double dt, double tau, double& E, double& a, double& b) {
    double x = dt / tau;
    E = exp(-x);
    double f = x > 1e-12 ? -expm1(-x) / x : 1. - 0.5 * x;
    a = f - E;
    b = 1. - f;
}

// push_dev: deviator of the push-forward, out = dev(Fb Z Fb^T) (row-major, (9,)).
// Notes: out must not alias Fb.
// References:
//   hyperelastic.py, Viscoelastic._update_finite (torch reference).
FEX_HD inline void push_dev(const double* Fb, const double* Z, double* out) {
    double T[9];
    matmul3(Fb, Z, T);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) out[3 * i + j] = T[3 * i] * Fb[3 * j] + T[3 * i + 1] * Fb[3 * j + 1] + T[3 * i + 2] * Fb[3 * j + 2];
    double tr = ((out[0] + out[4]) + out[8]) / 3.;
    out[0] -= tr; out[4] -= tr; out[8] -= tr;
}

// sum9sq: sum of the squares of the nine entries of A, the squared norm A : A.
// Notes: summed in storage order.
// References: none (elementary algebra).
FEX_HD inline double sum9sq(const double* A) {
    double s = 0.;
    for (int k = 0; k < 9; k++) s += A[k] * A[k];
    return s;
}

// visco_finite: finite-strain Prony viscoelasticity, one point (Viscoelastic._update_finite).
// Parameters:
//   d        (6,) strain increment;  so  (6,) stress at the start;  F  (9,) deformation gradient
//   sv, sv1  state at the start and out: 0, 1 moduli, 2..10 B^n, 11 tau0^H,n, 12 + 9 i zeta_i,
//            12 + 9 np + i zeta^H_i, then the dissipation rate, Psi and J
//   sig      out, (6,) Cauchy stress;  dener  out, dissipated energy density
// Notes:
//   Instantaneous Kirchhoff stress tau0 = tau0^D + tau0^H 1 of the base, Fb = J^(-1/3) F and
//   B = Fb^-1 tau0^D Fb^-T. zeta_i and zeta^H_i integrate B and tau0^H (prony_coefs), and
//     tau = tau0 - sum_i g_i dev(Fb zeta_i Fb^T) - sum_i k_i zeta^H_i 1,  sig = tau / J.
//   With dd_i = tau0^D - dev(Fb zeta_i Fb^T) and dh_i = tau0^H - zeta^H_i:
//     rate = sum_i [g_i / (2 G tau_i) dd_i : dd_i + k_i / (K tau_i) dh_i^2] / J
//     Psi  = (1 - sum g) W + (1 - sum k) U + sum_i [g_i / (4 G) dd_i : dd_i + k_i / (2 K) dh_i^2]
//   dener is the trapezoid of the rate (pdf 1), or the stress work minus the change of Psi over
//   the mean J of the increment (pdf 0).
// References:
//   hyperelastic.py, Viscoelastic._update_finite (torch reference).
//   J. C. Simo, On a fully three-dimensional finite-strain viscoelastic damage model: formulation
//   and computational aspects, Comput. Methods Appl. Mech. Eng. 60 (1987) 153-173.
//   J. C. Simo and T. J. R. Hughes, Computational Inelasticity, Springer, New York, 1998.
FEX_HD inline void visco_finite(const SolidMat& M, const double* d, const double* so, const double* sv, double dt,
                                const double* F, double* sig, double* sv1, double& dener) {
    const MatExt& X = M.x;
    const int n = X.np, nsv = 15 + 10 * n;
    double J = det3(F), b[9], tau0[9];
    left_cg(F, b);
    hyper_iso(X, b, J, tau0, nullptr);
    double vol = hyper_vol(X, J);
    tau0[0] += vol; tau0[4] += vol; tau0[8] += vol;
    double p0 = ((tau0[0] + tau0[4]) + tau0[8]) / 3.;
    double t0d[9];
    for (int k = 0; k < 9; k++) t0d[k] = tau0[k] - ((k % 4 == 0) ? p0 : 0.);
    double fj = pow(J, -1. / 3.), Fb[9], Fbi[9], T[9], B[9];
    for (int k = 0; k < 9; k++) Fb[k] = fj * F[k];
    inv3(Fb, Fbi);
    matmul3(Fbi, t0d, T);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) B[3 * i + j] = T[3 * i] * Fbi[3 * j] + T[3 * i + 1] * Fbi[3 * j + 1] + T[3 * i + 2] * Fbi[3 * j + 2];
    const double* Bn = sv + 2;
    double pn = sv[11];
    for (int k = 0; k < nsv; k++) sv1[k] = sv[k];
    double Hd[9] = {0., 0., 0., 0., 0., 0., 0., 0., 0.}, hh = 0., rate = 0.;
    for (int i = 0; i < n; i++) {
        double E, a, bc;
        prony_coefs(dt, X.ptau[i], E, a, bc);
        int o = 12 + 9 * i, oh = 12 + 9 * n + i;
        double z[9], zs[9], dd[9];
        for (int k = 0; k < 9; k++) z[k] = (E * sv[o + k] + a * Bn[k]) + bc * B[k];
        double zh = (E * sv[oh] + a * pn) + bc * p0;
        for (int k = 0; k < 9; k++) sv1[o + k] = z[k];
        sv1[oh] = zh;
        push_dev(Fb, z, zs);
        for (int k = 0; k < 9; k++) Hd[k] = Hd[k] + X.pg[i] * zs[k];
        hh = hh + X.pk[i] * zh;
        for (int k = 0; k < 9; k++) dd[k] = t0d[k] - zs[k];
        rate = (rate + X.pg2[i] * sum9sq(dd)) + X.pk2[i] * sq(p0 - zh);
    }
    double tau[9];
    for (int k = 0; k < 9; k++) tau[k] = (tau0[k] - Hd[k]) - ((k % 4 == 0) ? hh : 0.);
    voigt_div(tau, J, sig);
    rate = rate / J;
    // stored energy per reference volume (long-term spring and Maxwell branches)
    double wiso;
    hyper_iso(X, b, J, nullptr, &wiso);
    double psi = X.omg * wiso + X.omk * hyper_vol_energy(X, J);
    for (int i = 0; i < n; i++) {
        int o = 12 + 9 * i, oh = 12 + 9 * n + i;
        double zs[9], dd[9];
        push_dev(Fb, sv1 + o, zs);
        for (int k = 0; k < 9; k++) dd[k] = t0d[k] - zs[k];
        psi = (psi + X.pg4[i] * sum9sq(dd)) + X.pk4[i] * sq(p0 - sv1[oh]);
    }
    if (X.pdf == 1) {
        dener = 0.5 * (sv[nsv - 3] + rate) * dt;
    } else {
        double work = 0.;
        for (int i = 0; i < 6; i++) work += (so[i] + sig[i]) * d[i];
        work = 0.5 * work;
        dener = work - (psi - sv[nsv - 2]) / (0.5 * (J + sv[nsv - 1]));
    }
    for (int k = 0; k < 9; k++) sv1[2 + k] = B[k];
    sv1[11] = p0;
    sv1[nsv - 3] = rate; sv1[nsv - 2] = psi; sv1[nsv - 1] = J;
    hyper_track(d, so, sig, sv, hyper_bulk(X, J), sv1);
}

// mullins_update: hyperelastic base with the Mullins effect, one point (Mullins.update).
// Parameters:
//   d        (6,) strain increment;  so  (6,) stress at the start;  F  (9,) deformation gradient
//   sv, sv1  state at the start and out: 0, 1 moduli, 2 U_m, 3 phi
//   sig      out, (6,) Cauchy stress;  dener  out, increment of phi per current volume
// Notes:
//   U_m = max over the history of the deviatoric energy Ut of the base (nan is kept),
//   y = (U_m - Ut) / (m + beta U_m), taken as 0 for a zero denominator, eta = 1 - erf(y) / r:
//     tau = eta tau_iso + tau_vol
//     phi = (1 - eta) U_m - (m + beta U_m) / (r sqrt(pi)) (1 - exp(-y^2)).
// References:
//   hyperelastic.py, Mullins.update (torch reference).
//   R. W. Ogden and D. G. Roxburgh, A pseudo-elastic model for the Mullins effect in filled
//   rubber, Proc. R. Soc. Lond. A 455 (1999) 2861-2877.
FEX_HD inline void mullins_update(const SolidMat& M, const double* d, const double* so, const double* sv,
                                  const double* F, double* sig, double* sv1, double& dener) {
    const MatExt& X = M.x;
    double J = det3(F), b[9], ti[9], Ut;
    left_cg(F, b);
    hyper_iso(X, b, J, nullptr, &Ut);
    double Um = sv[2] > Ut ? sv[2] : Ut;
    if (Ut != Ut) Um = Ut;                              // torch.maximum propagates NaN
    double den = X.mm + X.mbeta * Um;
    double y = den == 0. ? 0. : (Um - Ut) / den;          // m = 0, U_m = 0: 0/0 taken as 0
    double eta = 1. - erf(y) / X.mr;
    hyper_iso(X, b, J, ti, nullptr);
    double vol = hyper_vol(X, J), tau[9];
    for (int k = 0; k < 9; k++) tau[k] = eta * ti[k] + ((k % 4 == 0) ? vol : 0.);
    voigt_div(tau, J, sig);
    double phi = (1. - eta) * Um - den / X.mrsp * (-expm1(-y * y));
    hyper_track(d, so, sig, sv, hyper_bulk(X, J), sv1);
    sv1[2] = Um; sv1[3] = phi;
    dener = (phi - sv[3]) / J;
}

// hyper_update: update of a type-2 material from the deformation gradient F.
// Parameters:
//   d    (6,) strain increment, used for the effective moduli and the energies
//   so   (6,) stress at the start (same use);  sv, sv1  state at the start and out
//   F    (9,) row-major, end of the increment, in the frame of the stress update
//   sig  out, (6,) Cauchy stress;  dener  out, dissipated energy density
// Notes:
//   hw 1: visco_finite; hw 2: mullins_update; else the base alone, tau = tau_iso + J dU/dJ 1,
//   sig = tau / J, a function of F only, with dener = 0.
// References:
//   hyperelastic.py, _Hyperelastic.update, kirchhoff (torch reference).
FEX_HD inline void hyper_update(const SolidMat& M, const double* d, const double* so, const double* sv, double dt,
                                const double* F, double* sig, double* sv1, double& dener) {
    const MatExt& X = M.x;
    if (X.hw == 1) { visco_finite(M, d, so, sv, dt, F, sig, sv1, dener); return; }
    if (X.hw == 2) { mullins_update(M, d, so, sv, F, sig, sv1, dener); return; }
    double J = det3(F), b[9], tau[9];
    left_cg(F, b);
    hyper_iso(X, b, J, tau, nullptr);
    double vol = hyper_vol(X, J);
    for (int k = 0; k < 9; k++) tau[k] = tau[k] + ((k % 4 == 0) ? vol : 0.);
    voigt_div(tau, J, sig);
    hyper_track(d, so, sig, sv, hyper_bulk(X, J), sv1);
    dener = 0.;
}

// visco_linear: Prony viscoelasticity on linear elasticity (Viscoelastic._update_linear).
// Parameters:
//   d        (6,) strain increment, engineering shear
//   sv, sv1  state at the start and out: 0..5 sigma_0, 6 + 6 i zeta_i, 6 + 6 np + i zeta^H_i,
//            then the dissipation rate
//   sig      out, (6,) stress;  dener  out, dissipated energy density
// Notes:
//   Type 3, ElasticSolid base. sigma_0 += C : d is the instantaneous stress; zeta_i and zeta^H_i
//   integrate its deviator and its mean (prony_coefs), and
//     sig = sigma_0 - sum_i (g_i zeta_i + k_i zeta^H_i 1).
//   dener is the trapezoid of the rate of the Maxwell branches,
//     sum_i [g_i / (2 G tau_i) |dev sigma_0 - zeta_i|^2 + k_i / (K tau_i) (mean - zeta^H_i)^2].
//   In the Jaumann update the element rotates the state tensors before the call (rotate_sv).
// References:
//   hyperelastic.py, Viscoelastic._update_linear (torch reference).
//   R. L. Taylor, K. S. Pister and G. L. Goudreau, Thermomechanical analysis of viscoelastic
//   solids, Int. J. Numer. Methods Eng. 2 (1970) 45-59.
FEX_HD inline void visco_linear(const SolidMat& M, const double* d, const double* sv, double dt, double* sig,
                                double* sv1, double& dener) {
    const MatExt& X = M.x;
    const int n = X.np, nsv = 7 + 7 * n;
    double s0[6], dn[6], dov[6];
    double tr = (d[0] + d[1]) + d[2];
    for (int i = 0; i < 3; i++) s0[i] = sv[i] + (M.lam * tr + (2. * M.G) * d[i]);
    for (int i = 3; i < 6; i++) s0[i] = sv[i] + M.G * d[i];
    double po = ((sv[0] + sv[1]) + sv[2]) / 3., pn = ((s0[0] + s0[1]) + s0[2]) / 3.;
    for (int i = 0; i < 6; i++) {
        dov[i] = i < 3 ? sv[i] - po : sv[i];
        dn[i] = i < 3 ? s0[i] - pn : s0[i];
    }
    for (int k = 0; k < nsv; k++) sv1[k] = sv[k];
    for (int i = 0; i < 6; i++) { sv1[i] = s0[i]; sig[i] = s0[i]; }
    double rate = 0.;
    for (int i = 0; i < n; i++) {
        double E, a, bc;
        prony_coefs(dt, X.ptau[i], E, a, bc);
        int o = 6 + 6 * i, oh = 6 + 6 * n + i;
        double z[6];
        for (int k = 0; k < 6; k++) z[k] = (E * sv[o + k] + a * dov[k]) + bc * dn[k];
        double zh = (E * sv[oh] + a * po) + bc * pn;
        for (int k = 0; k < 6; k++) sv1[o + k] = z[k];
        sv1[oh] = zh;
        for (int k = 0; k < 6; k++) sig[k] = sig[k] - X.pg[i] * z[k];
        for (int k = 0; k < 3; k++) sig[k] -= X.pk[i] * zh;
        double s = 0.;
        for (int k = 0; k < 6; k++) s += (dn[k] - z[k]) * (dn[k] - z[k]) * (k < 3 ? 1. : 2.);
        rate = (rate + X.pg2[i] * s) + X.pk2[i] * sq(pn - zh);
    }
    dener = 0.5 * (sv[nsv - 1] + rate) * dt;
    sv1[nsv - 1] = rate;
}

// hyper_wave: modulus of the dilatational wave speed of a hyperelastic point (state sv).
// Notes:
//   max(K + 4 mu / 3, wave) with the effective moduli sv[0], sv[1] of the last increment and the
//   initial modulus wave.
// References:
//   hyperelastic.py, _Hyperelastic.wave_modulus_points (torch reference).
FEX_HD inline double hyper_wave(const SolidMat& M, const double* sv) {
    double m = sv[0] + 4. * sv[1] / 3.;
    return m < M.wave ? M.wave : m;
}

// mat_update: update of one point by the material of the block.
// Parameters:
//   d, so    (6,) strain increment (engineering shear) and stress at the start
//   sv, sv1  state at the start and out;  alpha  strain-rate filter coefficient
//   charlen  element length, < 0: none;  F  (9,) deformation gradient, read by type 2 only
//   sig      out, (6,) stress
//   dener    out, dissipated energy density
//   dmd      out, damage dissipation density, 0 for materials without one
// Notes:
//   Dispatch: fail_update (failure criteria), hyper_update (type 2), visco_linear (type 3),
//   solid_update (types 0, 1). Foams and honeycombs go through foam_point.
// References:
//   The update methods named at these routines (torch reference).
FEX_HD inline void mat_update(const SolidMat& M, const double* tab, const double* d, const double* so,
                              const double* sv, double dt, double alpha, double charlen, double* sig,
                              double* sv1, double& dener, double& dmd, const double* F = nullptr) {
    if (M.x.fm) {
        fail_update(M, tab, d, so, sv, dt, alpha, charlen, sig, sv1, dener, dmd);
        return;
    }
    dmd = 0.;
    if (M.type == 2) {
        hyper_update(M, d, so, sv, dt, F, sig, sv1, dener);
        return;
    }
    if (M.type == 3) {
        visco_linear(M, d, sv, dt, sig, sv1, dener);
        return;
    }
    solid_update(M, tab, d, so, sv, dt, alpha, sig, sv1, dener);
}

// mat_delete: deletion flag of one point (delete_flag of the material).
// Notes:
//   The material's own flag (solid_delete) or a point failed by a criterion with ifail_so = 1.
//   FailureMaterial with npts = 1: the flag of the point; with npts = points of the element the
//   blocks take the any over the element.
// References:
//   failure.py, FailureMaterial.element_failed, delete_flag (torch reference).
FEX_HD inline bool mat_delete(const SolidMat& M, const double* sv1) {
    bool f = solid_delete(M, sv1);
    if (M.x.fm)
        for (int c = 0; c < M.x.ncrit; c++) f = f || (M.x.cdel[c] && sv1[M.x.cic[c]] > 0.5);
    return f;
}

// sb: the functions of fex_step_bound.h for one element
namespace sb {
#include "fex_simd.h"
FEX_HD inline double sb_cbrt(double a) { return pow(a, 1. / 3.); }
#include "fex_hex_hg.h"
#include "fex_step_bound.h"
}  // namespace sb
// sb_lam: Lame constant of the bound of the time step, not negative, for the NG points of an element with the state sv (step_bound.py, _moduli).
// Notes: the logarithmic pressure law of J2 points has the current bulk modulus K exp(-ev).
// References: none (definition).
FEX_HD inline double sb_lam(const SolidMat& M, const double* sv, int nsv, int NG) {
    double lam = M.lam;
    if (M.type == 1) {
        double e = 0.;
        if (M.pres == 0) for (int g = 0; g < NG; g++) e = sv[nsv * g + 3] < e ? sv[nsv * g + 3] : e;
        lam = M.K * exp(-e) - 2. * M.G / 3.;
    }
    return lam > 0. ? lam : 0.;
}

}  // namespace fexv
#include "fex_solid_foam.h"   // foam_point, foam_delete: TabulatedFoam, Honeycomb (instances FO)
namespace fexv {

// =======================================================================================
// Hex8R
// =======================================================================================

#ifndef __CUDA_ARCH__
// The values shape_d(g, a, j) in a table, filled once with the same expression (host build; the
// device build evaluates shape_d in place).
struct HexShapeTable {
    double v[8][8][3];
    HexShapeTable() {
        for (int g = 0; g < 8; g++)
            for (int a = 0; a < 8; a++)
                for (int j = 0; j < 3; j++) v[g][a][j] = shape_d(g, a, j);
    }
};
// hex_shape_table: the table of shape_d values (host build), built at the first call.
// Notes: a function-local static object; the table is read-only after its construction.
// References:
//   hex8.py, shape_tables (torch reference).
inline const HexShapeTable& hex_shape_table() {
    static const HexShapeTable t;
    return t;
}
#endif

// hex_gradients: gradient vectors b and volume of the hexahedron x (Hex8R.gradients).
// Parameters:
//   grad  0 'fb', 1 'centre';  x  (8, 3) nodal positions
//   b     out, (8, 3) [length^2];  returns the volume [length^3]
// Notes:
//   'fb': b_a = int grad N_a dV = sum_g adj(J_g)^T dN_a(g), V = sum_g det J_g over the 2 x 2 x 2
//   Gauss points (exact mean gradients and volume).
//   'centre': b_a = 8 adj(J(0))^T dN_a(0), V = 8 det J(0).
//   Host build: the shape derivatives from hex_shape_table, the same numbers in the same order.
// References:
//   hex8r.py, Hex8R.gradients (torch reference).
//   Flanagan, D. P. and Belytschko, T., A uniform strain hexahedron and quadrilateral with
//   orthogonal hourglass control, Int. J. Numer. Methods Eng. 17(5), 679-706, 1981.
FEX_HD inline double hex_gradients(int grad, const double x[8][3], double b[8][3]) {
    if (grad == 0) {
        double V = 0.;
        for (int a = 0; a < 8; a++) b[a][0] = b[a][1] = b[a][2] = 0.;
        for (int g = 0; g < 8; g++) {
            double J[9], C[9];
#ifdef __CUDA_ARCH__
            double dN[8][3];
            for (int a = 0; a < 8; a++)
                for (int j = 0; j < 3; j++) dN[a][j] = shape_d(g, a, j);
#else
            const double (*dN)[3] = hex_shape_table().v[g];
#endif
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    double s = 0.;
                    for (int a = 0; a < 8; a++) s += x[a][i] * dN[a][j];
                    J[3 * i + j] = s;
                }
            adjugate(J, C);
            for (int a = 0; a < 8; a++)
                for (int i = 0; i < 3; i++) b[a][i] += dN[a][0] * C[i] + dN[a][1] * C[3 + i] + dN[a][2] * C[6 + i];
            V += det3(J);
        }
        return V;
    }
    double J[9], C[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double s = 0.;
            for (int a = 0; a < 8; a++) s += x[a][i] * (nat(a, j) / 8.);
            J[3 * i + j] = s;
        }
    adjugate(J, C);
    for (int a = 0; a < 8; a++)
        for (int i = 0; i < 3; i++)
            b[a][i] = 8. * ((nat(a, 0) / 8.) * C[i] + (nat(a, 1) / 8.) * C[3 + i] + (nat(a, 2) / 8.) * C[6 + i]);
    return 8. * det3(J);
}

// hex_char_length: characteristic length of the hexahedron (Hex8R.char_length).
// Parameters:
//   len  0 'fb', 1 'radioss';  x  (8, 3) positions;  b  (8, 3) gradient vectors;  V  volume
// Notes:
//   'fb': V / sqrt(2 sum_a |b_a|^2). 'radioss': V / Amax, Amax the largest face area, each half
//   the norm of the vector product of the face diagonals.
// References:
//   hex8r.py, Hex8R.char_length (torch reference).
FEX_HD inline double hex_char_length(int len, const double x[8][3], const double b[8][3], double V) {
    if (len == 0) {
        double s = 0.;
        for (int a = 0; a < 8; a++) s += b[a][0] * b[a][0] + b[a][1] * b[a][1] + b[a][2] * b[a][2];
        return V / sqrt(2. * s);
    }
    const int F[6][4] = {{0, 1, 2, 3}, {4, 7, 6, 5}, {0, 4, 5, 1}, {1, 5, 6, 2}, {2, 6, 7, 3}, {3, 7, 4, 0}};
    double Am = 0.;
    for (int f = 0; f < 6; f++) {
        double p[3], q[3], c[3];
        for (int i = 0; i < 3; i++) {
            p[i] = x[F[f][2]][i] - x[F[f][0]][i];
            q[i] = x[F[f][3]][i] - x[F[f][1]][i];
        }
        c[0] = p[1] * q[2] - p[2] * q[1];
        c[1] = p[2] * q[0] - p[0] * q[2];
        c[2] = p[0] * q[1] - p[1] * q[0];
        double A = 0.5 * sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
        if (f == 0 || A > Am) Am = A;
    }
    return V / Am;
}

// hex_frame: element frame of the positions x (Hex8R._frame).
// Parameters:
//   act false: E0, the shape of a deleted element may have no rotation (flat, nodes at one point)
//   x   (8, 3) positions;  Ef  out, (9,) row-major, frame axes as columns
// Notes:
//   Ef = R(F) E0, F = J(0) J0(0)^-1 the deformation gradient at the centre, R(F) its rotation
//   (polar_rotation) and E0 the initial frame.
// References:
//   hex8r.py, Hex8R._frame (torch reference).
FEX_HD inline void hex_frame(const HexArrays& S, int e, bool act, const double x[8][3], double Ef[9]) {
    double J[9], F[9], R[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double s = 0.;
            for (int a = 0; a < 8; a++) s += x[a][i] * (nat(a, j) / 8.);
            J[3 * i + j] = s;
        }
    matmul3(J, S.J0ci + 9 * e, F);
    if (!act) for (int k = 0; k < 9; k++) F[k] = k % 4 == 0 ? 1. : 0.;
    polar_rotation(F, R);
    matmul3(R, S.E0 + 9 * e, Ef);
}

// phys_M: matrix of the physical hourglass stabilisation applied to y (Hex8R._phys_M).
// Parameters:
//   a    (3,) half-edges of the element;  y  (3, 4) component i, hourglass mode
//   out  (3, 4) M y
// Notes:
//   With h_i = p / a_i^2, h_ij = p / (a_i a_j), p = 8/3 a_1 a_2 a_3 and i, j, k distinct:
//     (M y)_ii = (h_j + h_k) y_ii + h_ij y_jj + h_ik y_kk
//     (M y)_ij = n1 h_i y_ij + n2 h_ij y_ji,  (M y)_i3 = n3 h_i y_i3
//   n1 = 2 / (1 - nu), n2 = 2 nu / (1 - nu), n3 = 2 (1 + nu) / 3, or 4/3, -2/3, 4/9 with icpre.
// References:
//   hex8r.py, Hex8R._phys_M (torch reference).
//   Belytschko, T. and Bindeman, L. P., Assumed strain stabilization of the eight node
//   hexahedral element, Comput. Methods Appl. Mech. Eng. 105(2), 225-260, 1993.
FEX_HD inline void phys_M(const HexParams& P, const double* a, const double y[3][4], double out[3][4]) {
    double p = a[0] * a[1] * a[2] * (8. / 3.);
    double hi[3];
    for (int i = 0; i < 3; i++) hi[i] = p / (a[i] * a[i]);
    double n1, n2, n3;
    if (P.icpre) {
        n1 = 4. / 3.; n2 = -2. / 3.; n3 = 4. / 9.;
    } else {
        double nu = P.m.nu;
        n1 = 2. / (1. - nu); n2 = 2. * nu / (1. - nu); n3 = 2. * (1. + nu) / 3.;
    }
    for (int i = 0; i < 3; i++) {
        int j = (i + 1) % 3, k = (i + 2) % 3;
        double hij = p / (a[i] * a[j]), hik = p / (a[i] * a[k]);
        out[i][i] = (hi[j] + hi[k]) * y[i][i] + hij * y[j][j] + hik * y[k][k];
        int ms[2] = {j, k};
        for (int t = 0; t < 2; t++) {
            int m = ms[t];
            double him = p / (a[i] * a[m]);
            out[i][m] = n1 * hi[i] * y[i][m] + n2 * him * y[m][i];
        }
        out[i][3] = n3 * hi[i] * y[i][3];
    }
}

// voigt_sym: strain d = 11 22 33 12 23 13 (engineering shear) of the symmetric part of A.
// Notes: S = (A + A^T) / 2; the shear terms are S_ij + S_ji.
// References:
//   hex8r.py, _voigt (torch reference).
FEX_HD inline void voigt_sym(const double* A, double* d) {
    double S[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) S[3 * i + j] = 0.5 * (A[3 * i + j] + A[3 * j + i]);
    d[0] = S[0]; d[1] = S[4]; d[2] = S[8];
    d[3] = S[1] + S[3]; d[4] = S[5] + S[7]; d[5] = S[2] + S[6];
}

// tensor_of: symmetric tensor T (row-major, (9,)) of a stress s = 11 22 33 12 23 13.
// Notes: tensor shear components (no factor).
// References:
//   hex8r.py, _tensor (torch reference).
FEX_HD inline void tensor_of(const double* s, double* T) {
    T[0] = s[0]; T[1] = s[3]; T[2] = s[5];
    T[3] = s[3]; T[4] = s[1]; T[5] = s[4];
    T[6] = s[5]; T[7] = s[4]; T[8] = s[2];
}

// rotate_t: rotated tensor out = Q T Q^T (row-major, (9,)).
// Notes: out must not alias Q; it may alias T.
// References: none (elementary algebra).
FEX_HD inline void rotate_t(const double* Q, const double* T, double* out) {
    double A[9];
    matmul3(Q, T, A);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) out[3 * i + j] = A[3 * i] * Q[3 * j] + A[3 * i + 1] * Q[3 * j + 1] + A[3 * i + 2] * Q[3 * j + 2];
}

// rotate_sv: rotation in place of the tensor state variables of a type-3 material.
// Parameters:
//   dR  (9,) rotation of the increment;  sv  state of the point
// Notes:
//   The six-component tensors at 0 (sigma_0) and 6 + 6 i (zeta_i) of Viscoelastic on ElasticSolid
//   become dR T dR^T. The elements call it before the material update in the Jaumann update
//   (dR = 1 exactly for inactive elements).
// References:
//   hex8r.py, _rotate_sv (torch reference).
FEX_HD inline void rotate_sv(const SolidMat& M, const double* dR, double* sv) {
    for (int k = 0; k <= M.x.np; k++) {
        double* s = sv + 6 * k;
        double T[9], Sr[9];
        tensor_of(s, T);
        rotate_t(dR, T, Sr);
        s[0] = Sr[0]; s[1] = Sr[4]; s[2] = Sr[8]; s[3] = Sr[1]; s[4] = Sr[5]; s[5] = Sr[2];
    }
}

// hg_modulus: shear modulus of the hourglass stiffness increment of one point (tangent form).
// Parameters:
//   G, hgmin    elastic shear modulus and lower bound of G* / G
//   deps        (6,) strain increment, engineering shear
//   sold, snew  (6,) stress at the start and the end
//   dener       dissipated energy density of the increment;  act  active element
// Notes:
//   G* = ds : de / (2 de : de) of the deviators of the stress change and of the strain
//   increment, within [hgmin G, G], when the increment is inelastic: dener above 1e-8 of the
//   stress work density. Otherwise G exactly.
// References:
//   hex8r.py, Hex8R._hg_modulus (torch reference).
FEX_HD inline double hg_modulus(double G, double hgmin, const double* deps, const double* sold, const double* snew,
                                double dener, bool act) {
    double tr = (deps[0] + deps[1] + deps[2]) / 3.;
    double dsm = ((snew[0] - sold[0]) + (snew[1] - sold[1]) + (snew[2] - sold[2])) / 3.;
    double num = 0., den = 0., wk = 0.;
    for (int i = 0; i < 6; i++) {
        double de = i < 3 ? deps[i] - tr : 0.5 * deps[i];
        double ds = i < 3 ? (snew[i] - sold[i]) - dsm : snew[i] - sold[i];
        double w = i < 3 ? 1. : 2.;
        num += ds * de * w;
        den += de * de * w;
        wk += 0.5 * (sold[i] + snew[i]) * deps[i];
    }
    bool plastic = (dener > 1e-8 * fabs(wk)) && (den > 0.) && act;
    if (!plastic) return G;
    double Ge = 0.5 * num / den;
    Ge = fmax(Ge, hgmin * G);
    return fmin(Ge, G);
}

// hard_slope: slope of the yield stress over the plastic strain of a J2 material in the state sv.
// References: c3d8r_hourglass.py, hardening_factor (torch reference).
FEX_HD inline double hard_slope(const SolidMat& M, const double* tab, const double* sv) {
    double q = rate_factor(M, sv[1]), s, H;
    if (M.x.therm) q = q * thermal_factor(M, sv[4]);
    flow(M, tab, sv[0], q, s, H);
    return H;
}

// hex_defgrad: deformation gradient of element e (Hex8R.deformation_gradient).
// Parameters:
//   x   (8, 3) current positions;  E1  (9,) element frame;  F  out, (9,) row-major
// Notes:
//   F = sum_I x_I (x) b0_I / V0 ('fb', the volume mean) or J(0) J0(0)^-1 ('centre'); E1^T F in
//   the corotational update.
// References:
//   hex8r.py, Hex8R.deformation_gradient (torch reference).
FEX_HD inline void hex_defgrad(const HexParams& P, const HexArrays& S, int e, const double x[8][3],
                               const double* E1, double* F) {
    double G[9];
    if (P.grad == 0) {
        const double* b0 = S.b0V + 24 * e;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                double s = 0.;
                for (int a = 0; a < 8; a++) s += x[a][i] * b0[3 * a + j];
                G[3 * i + j] = s;
            }
    } else {
        double Jc[9];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                double s = 0.;
                for (int a = 0; a < 8; a++) s += x[a][i] * (nat(a, j) / 8.);
                Jc[3 * i + j] = s;
            }
        matmul3(Jc, S.J0ci + 9 * e, G);
    }
    if (P.su == 0) {
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) F[3 * i + j] = E1[i] * G[j] + E1[3 + i] * G[3 + j] + E1[6 + i] * G[6 + j];
    } else {
        for (int k = 0; k < 9; k++) F[k] = G[k];
    }
}

// hex_element: Hex8R.forces for element e (state in place, forces into the rows of fe).
// Parameters:
//   FO         true: foam or honeycomb (SolidMat type 4, 5; fex_solid_foam.h), a separate
//              instance
//   dt, alpha  increment and strain-rate filter coefficient
// Notes:
//   1. Geometry at the middle and the end of the increment, xm = x1 - dt v / 2; an element with
//      a non-positive volume is inactive.
//   2. H = sum_I du_I (x) b_I / V at mid-increment. Corotational: strain increment
//      sym(Em^T H Em), local stress. Jaumann: sym(H), stress rotated by
//      dR = (1 - w/2)^-1 (1 + w/2), w = skew(H).
//   3. Material update (mat_update or foam_point). An inactive element keeps stress and state.
//   4. Bulk viscosity pressure, ev = tr H / dt, current density and length L:
//      q = rho ad L (b_quad^2 ad L + b_lin c), ad = max(0, -ev) (radioss), or
//      q = -b_lin rho c L ev + rho (b_quad L ev)^2 [ev < 0] (abaqus).
//   5. Forces f_I = (sig - q 1) b_I on the end geometry.
//   6. Hourglass: gam_k = Gam_k - sum_j (Gam_k . x_j) b_j / V, rates qd_ik = gam_k . v_i in the
//      element frame, forces f_iI = sum_k Q_ik gam_kI:
//      viscous    Q = h/4 rho V^(2/3) (c + hq h/4 |qd|) qd
//      stiffness  adds an elastic part growing by hs/4 wave V^(1/3) qd dt (times G* / G)
//      physical   Q = M(s + cd r) / 8, r = qd / 8, ds = G* r dt, cd = dn rho c V^(1/3) / 200
//                 (phys_M); G* from hg_modulus with hgpl = 1, else G.
//   7. Energies: trapezoidal stress work on the mid-increment volume, bulk viscosity work
//      (bv_work) and hourglass work with the elastic part at its mean over the increment.
//   8. The element is deleted when its point is flagged; it then gives no force.
// References:
//   hex8r.py, Hex8R.forces, _hourglass (torch reference).
//   Flanagan, D. P. and Belytschko, T., A uniform strain hexahedron and quadrilateral with
//   orthogonal hourglass control, Int. J. Numer. Methods Eng. 17(5), 679-706, 1981.
//   Belytschko, T. and Bindeman, L. P., Assumed strain stabilization of the eight node
//   hexahedral element, Comput. Methods Appl. Mech. Eng. 105(2), 225-260, 1993.
//   Hughes, T. J. R. and Winget, J., Finite rotation effects in numerical integration of rate
//   constitutive equations arising in large-deformation analysis, Int. J. Numer. Methods Eng.
//   15(12), 1862-1867, 1980.
//   von Neumann, J. and Richtmyer, R. D., A method for the numerical calculation of hydrodynamic
//   shocks, Journal of Applied Physics, 21(3), 232-237, 1950.
template <bool FO = false>
FEX_HD inline void hex_element(const HexParams& P, const HexArrays& S, int e, double dt, double alpha) {
    const int32_t* cn = S.conn + 8 * e;
    double ve[8][3], x1[8][3], du[8][3], xm[8][3];
    for (int a = 0; a < 8; a++) {
        int n = cn[a];
        for (int i = 0; i < 3; i++) {
            ve[a][i] = S.v[3 * n + i];
            x1[a][i] = S.X0[3 * n + i] + S.u[3 * n + i];
            du[a][i] = dt * ve[a][i];
            xm[a][i] = x1[a][i] - 0.5 * du[a][i];
        }
    }
    double bm[8][3], b1[8][3];
    double Vm = hex_gradients(P.grad, xm, bm);
    double V1 = hex_gradients(P.grad, x1, b1);
    bool act = S.active[e] && !((Vm <= 0) || (V1 <= 0));
    double Vms = act ? Vm : 1., V1s = act ? V1 : 1.;
    double actf = act ? 1. : 0.;
    double H[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double s = 0.;
            for (int a = 0; a < 8; a++) s += du[a][i] * bm[a][j];
            H[3 * i + j] = s / Vms * actf;
        }
    const SolidMat& M = P.m;
    double E1[9], deps[6], sold[6];
    double* sig = S.sig + 6 * e;
    double* sloc = S.sig_loc + 6 * e;
    if (P.su == 0) {
        double Em[9], T1[9], Hl[9];
        hex_frame(S, e, act, xm, Em);
        hex_frame(S, e, act, x1, E1);
        // Em^T H Em
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) T1[3 * i + j] = Em[i] * H[j] + Em[3 + i] * H[3 + j] + Em[6 + i] * H[6 + j];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                Hl[3 * i + j] = T1[3 * i] * Em[j] + T1[3 * i + 1] * Em[3 + j] + T1[3 * i + 2] * Em[6 + j];
        voigt_sym(Hl, deps);
        for (int i = 0; i < 6; i++) sold[i] = sloc[i];
    } else {
        hex_frame(S, e, act, x1, E1);
        double A[9], B[9], Ai[9], dR[9], T[9], Sr[9];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                double w = 0.5 * (H[3 * i + j] - H[3 * j + i]);
                double I = i == j ? 1. : 0.;
                A[3 * i + j] = I - 0.5 * w;
                B[3 * i + j] = I + 0.5 * w;
            }
        inv3(A, Ai);
        matmul3(Ai, B, dR);
        if (M.type == 3) rotate_sv(M, dR, S.sv + P.nsv * e);
        tensor_of(sig, T);
        rotate_t(dR, T, Sr);
        sold[0] = Sr[0]; sold[1] = Sr[4]; sold[2] = Sr[8]; sold[3] = Sr[1]; sold[4] = Sr[5]; sold[5] = Sr[2];
        voigt_sym(H, deps);
    }
    double snew[6], sv1[MAXSVS], dener, dmd;
    double* sv = S.sv + P.nsv * e;
    double svz[4] = {0., 0., 0., 0.};   // nsv = 0: ElasticSolid, reads no state
    double clen = (M.x.fm && M.x.csrc == 1) ? pow(V1s, 1. / 3.) : -1.;
    double F[9] = {1., 0., 0., 0., 1., 0., 0., 0., 1.};
    if (M.type == 2 && act) hex_defgrad(P, S, e, x1, E1, F);
    if constexpr (FO) { foam_point(M, S.tab, e, deps, sold, sv, dt, alpha, snew, sv1, dener); dmd = 0.; }
    else mat_update(M, S.tab, deps, sold, P.nsv ? sv : svz, dt, alpha, clen, snew, sv1, dener, dmd, F);
    bool failed = FO ? foam_delete(M, sv1) : mat_delete(M, sv1);
    if (!act) {
        for (int i = 0; i < 6; i++) snew[i] = sold[i];
    } else {
        for (int k = 0; k < P.nsv; k++) sv[k] = sv1[k];
    }
    dener = dener * actf;
    double acc = 0.;
    for (int i = 0; i < 6; i++) acc += (sold[i] + snew[i]) * deps[i];
    double dW = Vm * 0.5 * acc * actf;
    S.edis[e] = S.edis[e] + Vm * dener;
    if (M.x.fm) S.edmd[e] = S.edmd[e] + Vm * dmd * actf;
    double Sg[9], Ts[9];
    tensor_of(snew, Ts);
    if (P.su == 0) {
        for (int i = 0; i < 6; i++) sloc[i] = snew[i];
        rotate_t(E1, Ts, Sg);
    } else {
        for (int k = 0; k < 9; k++) Sg[k] = Ts[k];
    }
    if (act) {
        sig[0] = Sg[0]; sig[1] = Sg[4]; sig[2] = Sg[8]; sig[3] = Sg[1]; sig[4] = Sg[5]; sig[5] = Sg[2];
    }
    // bulk viscosity
    double rho = M.rho * S.V0[e] / V1s;
    double ev = (H[0] + H[4] + H[8]) / dt;
    double L = act ? hex_char_length(P.len, x1, b1, V1s) : 1.;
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
    double St[9];
    for (int k = 0; k < 9; k++) St[k] = Sg[k] - ((k % 4 == 0) ? q : 0.);
    double fe[8][3];
    for (int a = 0; a < 8; a++)
        for (int i = 0; i < 3; i++) fe[a][i] = St[3 * i] * b1[a][0] + St[3 * i + 1] * b1[a][1] + St[3 * i + 2] * b1[a][2];
    double dEh = 0.;
    if (P.hg != 3) {
        // shear modulus of the hourglass stiffness increment (Hex8R._hg_modulus; fex_hex_hg.h)
        double Ghg = M.G;
        const int nh = P.hg >= 4 ? (P.hg == 6 ? 13 : 25) : 12;
        double* hg = S.hgs + nh * e;
        if (P.hg >= 4) {
            double& x = hg[nh - 1];
            const double m = P.nsv ? sb::hh_modulus<double>(M.G, deps, sold, snew) : 1.;
            const bool J2 = M.type == 1 && !FO;
            if (act) x = P.hg == 6 ? sb::hh_hard<double>(M.E, M.G, J2 ? hard_slope(M, S.tab, sv) : 0., P.nsv ? sv[0] : 0., m, x, J2 && M.htype == 1) : sb::hh_flow<double>(m, x);
            Ghg = M.G * (P.hg == 6 ? fmax(x, sb::HH_FLOOR_ENHANCED) : x);
        } else if (P.hgpl == 1) Ghg = hg_modulus(M.G, P.hgmin, deps, sold, snew, dener, act);
        double gam[4][8], gx[4][3];
        for (int k = 0; k < 4; k++) {
            double G[8];
            for (int a = 0; a < 8; a++) {
                double X = nat(a, 0), Y = nat(a, 1), Z = nat(a, 2);
                G[a] = k == 0 ? Y * Z : (k == 1 ? X * Z : (k == 2 ? X * Y : X * Y * Z));
            }
            for (int i = 0; i < 3; i++) {
                double s = 0.;
                for (int a = 0; a < 8; a++) s += G[a] * x1[a][i];
                gx[k][i] = s;
            }
            for (int a = 0; a < 8; a++)
                gam[k][a] = G[a] - (gx[k][0] * b1[a][0] + gx[k][1] * b1[a][1] + gx[k][2] * b1[a][2]) / V1s;
        }
        double vl[8][3];
        for (int a = 0; a < 8; a++)
            for (int i = 0; i < 3; i++) vl[a][i] = E1[i] * ve[a][0] + E1[3 + i] * ve[a][1] + E1[6 + i] * ve[a][2];
        double qd[3][4];
        for (int i = 0; i < 3; i++)
            for (int k = 0; k < 4; k++) {
                double s = 0.;
                for (int a = 0; a < 8; a++) s += gam[k][a] * vl[a][i];
                qd[i][k] = s * actf;
            }
        double Qf[3][4];
        if (P.hg == 4 || P.hg == 5) {
            double bb = 0., acc2 = 0.;
            for (int a = 0; a < 8; a++) for (int i = 0; i < 3; i++) bb += b1[a][i] * b1[a][i];
            const double c = sb::HH_CONTROL * Ghg * bb / V1s * dt * actf, k0 = P.hg == 4 ? sb::HH_STAYS : 1., d = P.hg == 4 && act ? sb::HH_DECAY : 1.;
            for (int i = 0; i < 3; i++)
                for (int k = 0; k < 4; k++) {
                    const int n = 4 * i + k;
                    const double dq = c * qd[i][k], old = hg[n] + hg[12 + n];
                    hg[n] = hg[n] + k0 * dq;
                    hg[12 + n] = d * hg[12 + n] + (1. - k0) * sb::HH_HALF * dq;
                    Qf[i][k] = hg[n] + hg[12 + n];
                    acc2 += 0.5 * (old + Qf[i][k]) * qd[i][k];
                }
            dEh = dt * acc2;
        } else if (P.hg == 6) {
            double g[9], a3[3], q[12], o[12], acc2 = 0.;
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    double s = 0.;
                    for (int a = 0; a < 8; a++) s += x1[a][i] * nat(a, j);
                    g[3 * i + j] = act ? s / 8. : (i == j ? 1. : 0.);
                }
            for (int j = 0; j < 3; j++) a3[j] = sqrt(g[j] * g[j] + g[3 + j] * g[3 + j] + g[6 + j] * g[6 + j]);
            for (int j = 0; j < 3; j++)
                for (int k = 0; k < 4; k++) {           // gamma_k . v along the unit natural axes: E1^T v turned back
                    double s = 0.;
                    for (int i = 0; i < 3; i++) s += g[3 * i + j] * (E1[3 * i] * qd[0][k] + E1[3 * i + 1] * qd[1][k] + E1[3 * i + 2] * qd[2][k]);
                    q[4 * j + k] = s * dt / a3[j];
                }
            sb::hh_enhanced<double>(M.G, M.nu, Ghg / M.G, a3, V1s, q, o);
            double Qg[3][4];
            for (int j = 0; j < 3; j++)
                for (int k = 0; k < 4; k++) {
                    const int n = 4 * j + k;
                    const double old = hg[n];
                    hg[n] = old + o[n] / a3[j];
                    acc2 += 0.5 * (old + hg[n]) * a3[j] * q[n];
                }
            for (int i = 0; i < 3; i++)
                for (int k = 0; k < 4; k++) Qg[i][k] = g[3 * i] * hg[k] + g[3 * i + 1] * hg[4 + k] + g[3 * i + 2] * hg[8 + k];
            for (int i = 0; i < 3; i++)                 // in the element frame, as the other controls
                for (int k = 0; k < 4; k++) Qf[i][k] = E1[i] * Qg[0][k] + E1[3 + i] * Qg[1][k] + E1[6 + i] * Qg[2][k];
            dEh = acc2;
        } else if (P.hg == 0 || P.hg == 1) {
            double cv = (P.h / 4.) * rho * pow(V1s, 2. / 3.);
            double ks = P.hg == 1 ? (P.hs / 4.) * M.wave * pow(V1s, 1. / 3.) : 0.;
            if (P.hgpl == 1) ks = ks * (Ghg / M.G);
            double acc2 = 0.;
            for (int i = 0; i < 3; i++)
                for (int k = 0; k < 4; k++) {
                    double Qv = cv * (cs + P.hq * P.h / 4. * fabs(qd[i][k])) * qd[i][k];
                    double hold = hg[4 * i + k];
                    double hnew = P.hg == 1 ? hold + ks * qd[i][k] * dt * actf : hold;
                    hg[4 * i + k] = hnew;
                    Qf[i][k] = Qv + hnew;
                    acc2 += (Qv + 0.5 * (hold + hnew)) * qd[i][k];
                }
            dEh = dt * acc2;
        } else {
            double r[3][4], hold[3][4], y[3][4], ym[3][4], Q[3][4], Qm[3][4];
            double cd = P.dn * rho * cs * pow(V1s, 1. / 3.) / 200.;
            for (int i = 0; i < 3; i++)
                for (int k = 0; k < 4; k++) {
                    r[i][k] = qd[i][k] / 8.;
                    hold[i][k] = hg[4 * i + k];
                    double hn = hold[i][k] + Ghg * r[i][k] * dt * actf;
                    hg[4 * i + k] = hn;
                    y[i][k] = hn + cd * r[i][k];
                    ym[i][k] = 0.5 * (hold[i][k] + hn) + cd * r[i][k];
                }
            phys_M(P, S.a0 + 3 * e, y, Q);
            phys_M(P, S.a0 + 3 * e, ym, Qm);
            double acc2 = 0.;
            for (int i = 0; i < 3; i++)
                for (int k = 0; k < 4; k++) {
                    acc2 += Qm[i][k] * r[i][k];
                    Qf[i][k] = Q[i][k] / 8.;
                }
            dEh = dt * acc2;
        }
        for (int a = 0; a < 8; a++) {
            double fl[3];
            for (int i = 0; i < 3; i++) fl[i] = Qf[i][0] * gam[0][a] + Qf[i][1] * gam[1][a] + Qf[i][2] * gam[2][a] + Qf[i][3] * gam[3][a];
            for (int i = 0; i < 3; i++) fe[a][i] = fe[a][i] + (E1[3 * i] * fl[0] + E1[3 * i + 1] * fl[1] + E1[3 * i + 2] * fl[2]) * actf;
        }
        dEh = dEh * actf;
        S.ehg[e] = S.ehg[e] + dEh;
    }
    S.eint[e] = S.eint[e] + dW + dvd + dEh;
    if (act) S.V[e] = V1;
    double* fo = S.fe + 24 * e;
    for (int a = 0; a < 8; a++)
        for (int i = 0; i < 3; i++) fo[3 * a + i] = fe[a][i] * actf;
    S.active[e] = act && !failed;
}

// hex_dt: time step of element e on the current geometry (Hex8R._stable_dt_current).
// Notes:
//   dt_e = L / c (sqrt(1 + xi^2) - xi), before the safety factor, with
//   xi = b_lin + b_quad^2 (L / c) max(0, -ev), ev = sum_I v_I . b_I / V the trace of the mean
//   velocity gradient, and c = sqrt(Mw V / (rho0 V0)) of the current density. Mw is the wave
//   modulus, or hyper_wave of the point (type 2). Eroded or inverted elements give +inf.
// References:
//   hex8r.py, Hex8R._stable_dt_current (torch reference).
FEX_HD inline void hex_dt(const HexParams& P, const HexArrays& S, int e) {
    const int32_t* cn = S.conn + 8 * e;
    double x[8][3], v[8][3], b[8][3];
    for (int a = 0; a < 8; a++)
        for (int i = 0; i < 3; i++) {
            x[a][i] = S.X0[3 * cn[a] + i] + S.u[3 * cn[a] + i];
            v[a][i] = S.v[3 * cn[a] + i];
        }
    double V = hex_gradients(P.grad, x, b);
    bool ok = S.active[e] && V > 0;
    double Vs = ok ? V : 1.;
    double L = hex_char_length(P.len, x, b, Vs);
    double Mw = P.m.type == 2 ? hyper_wave(P.m, S.sv + P.nsv * e) : P.m.wave;
    double c = sqrt(Mw * Vs / (P.m.rho * S.V0[e]));
    double ev = 0.;
    for (int a = 0; a < 8; a++)
        for (int i = 0; i < 3; i++) ev += v[a][i] * b[a][i];
    ev = ev / Vs;
    double xi = P.b_lin + P.b_quad * P.b_quad * (L / c) * (-ev > 0. ? -ev : 0.);
    double d = L / c * (sqrt(1. + xi * xi) - xi);
    if (P.sb && ok) {
        const sb::SbHg H = {P.hg, P.icpre, P.h, P.hq, P.hs, P.dn, P.m.nu, P.m.wave, P.cs};
        const double kv = P.m.rho * S.V0[e] / Vs * L * (P.b_lin * P.cs + P.b_quad * P.b_quad * L * (-ev > 0. ? -ev : 0.));
        d = sb::sb_hex<double>(H, x, v, b, Vs, S.V0[e], S.a0 + 3 * e, sb_lam(P.m, S.sv + P.nsv * e, P.nsv, 1), P.m.G, P.m.rho, kv);
    }
    S.dte[e] = ok ? d : INFINITY;
}

// gather3: add the rows of fe acting on block node j to fint[n], n = nlist[j].
// Parameters:
//   nlist, nptr, nadj  block nodes and CSR lists of their rows (file header)
//   fe    element nodal forces, rows of 3;  fint  in/out, (nn, 3)
// Notes:
//   Fixed order of nadj, that of index_add_ over the flattened connectivity; no atomics.
// References:
//   hex8r.py, Hex8R.forces (torch reference, its index_add of the element forces).
FEX_HD inline void gather3(const int32_t* nlist, const int32_t* nptr, const int32_t* nadj, const double* fe,
                           double* fint, int j) {
    int n = nlist[j];
    for (int i = 0; i < 3; i++) {
        double f = fint[3 * n + i];
        for (int k = nptr[j]; k < nptr[j + 1]; k++) f = f + fe[3 * nadj[k] + i];
        fint[3 * n + i] = f;
    }
}

// gather1: S[n] = sum of the rows of r acting on block node j, n = nlist[j].
// Parameters:
//   nlist, nptr, nadj  block nodes and CSR lists of their rows (file header)
//   r  element rows, one value each;  S  out, (nn,)
// Notes: summed from zero in the order of nadj, as gather3; no atomics.
// References:
//   cohesive.py, Cohesive8._row_sums (torch reference).
FEX_HD inline void gather1(const int32_t* nlist, const int32_t* nptr, const int32_t* nadj, const double* r,
                           double* S, int j) {
    double f = 0.;
    for (int k = nptr[j]; k < nptr[j + 1]; k++) f = f + r[nadj[k]];
    S[nlist[j]] = f;
}

// =======================================================================================
// Cohesive8
// =======================================================================================

// coh_shape: bilinear shape function N of node a at point g and its derivatives Nx, Ne.
// Notes:
//   2 x 2 Gauss points at +-1/sqrt(3), ordered like the nodes (GAUSS and _XI of cohesive.py);
//   N = (1 + A xi)(1 + B eta) / 4, Nx = dN/dxi, Ne = dN/deta.
// References:
//   cohesive.py, _shape (torch reference).
FEX_HD inline void coh_shape(int g, int a, double& N, double& Nx, double& Ne) {
    const double G = 1. / sqrt(3.);
    const double sx[4] = {-1., 1., 1., -1.}, sy[4] = {-1., -1., 1., 1.};
    double xi = sx[g] * G, eta = sy[g] * G;
    double A = sx[a], B = sy[a];
    N = 0.25 * (1 + A * xi) * (1 + B * eta);
    Nx = 0.25 * A * (1 + B * eta);
    Ne = 0.25 * B * (1 + A * xi);
}

// cross: vector product c = a x b.
// Notes: c must not alias a or b.
// References: none (elementary algebra).
FEX_HD inline void cross(const double* a, const double* b, double* c) {
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}
// dot3: scalar product a . b of two vectors (3,).
// Notes: summed in index order.
// References: none (elementary algebra).
FEX_HD inline double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
// norm3: Euclidean norm of a vector (3,).
// Notes: no scaling against overflow.
// References: none (elementary algebra).
FEX_HD inline double norm3(const double* a) { return sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }

// coh_geometry: axes, gaps and area weights of a cohesive element (Cohesive8.geometry).
// Parameters:
//   xe   (8, 3) positions, bottom face first
//   R    out, (9,) rows e1, e2, e3;  gap  out, (4, 3) top minus bottom at the points, global axes
//   A    out, (4,) area weights;  mid  out, (4, 3) corners of the mid-surface
// Notes:
//   A_g = |dx/dxi x dx/deta| of the mid-surface at point g. e3 is along the vector product of the
//   mid-surface diagonals, e1 along the projection of mid1 + mid2 - mid0 - mid3 (the xi
//   direction), e2 = e3 x e1.
// References:
//   cohesive.py, Cohesive8.geometry (torch reference).
FEX_HD inline void coh_geometry(const double xe[8][3], double R[9], double gap[4][3], double A[4], double mid[4][3]) {
    for (int a = 0; a < 4; a++)
        for (int i = 0; i < 3; i++) mid[a][i] = 0.5 * (xe[a][i] + xe[a + 4][i]);
    for (int g = 0; g < 4; g++) {
        double gx[3] = {0., 0., 0.}, ge[3] = {0., 0., 0.}, c[3];
        for (int i = 0; i < 3; i++) gap[g][i] = 0.;
        for (int a = 0; a < 4; a++) {
            double N, Nx, Ne;
            coh_shape(g, a, N, Nx, Ne);
            for (int i = 0; i < 3; i++) {
                gap[g][i] += N * (xe[a + 4][i] - xe[a][i]);
                gx[i] += Nx * mid[a][i];
                ge[i] += Ne * mid[a][i];
            }
        }
        cross(gx, ge, c);
        A[g] = norm3(c);
    }
    double d13[3], d24[3], e3[3], av[3], e1[3], e2[3];
    for (int i = 0; i < 3; i++) {
        d13[i] = mid[2][i] - mid[0][i];
        d24[i] = mid[3][i] - mid[1][i];
        av[i] = mid[1][i] + mid[2][i] - mid[0][i] - mid[3][i];
    }
    cross(d13, d24, e3);
    double n3 = norm3(e3);
    for (int i = 0; i < 3; i++) e3[i] = e3[i] / n3;
    double an = dot3(av, e3);
    for (int i = 0; i < 3; i++) e1[i] = av[i] - an * e3[i];
    double n1 = norm3(e1);
    for (int i = 0; i < 3; i++) e1[i] = e1[i] / n1;
    cross(e3, e1, e2);
    for (int i = 0; i < 3; i++) { R[i] = e1[i]; R[3 + i] = e2[i]; R[6 + i] = e3[i]; }
}

// coh_law: bilinear mixed-mode traction-separation law (BilinearTractionSeparation.update).
// Parameters:
//   d      (3,) separations d1, d2 (shear), dn (normal)
//   kappa  in/out, largest effective separation reached;  D  in/out, damage
//   t      out, (3,) tractions;  failed  out, complete decohesion
// Notes:
//   dm = sqrt(<dn>^2 + ds^2), direction cosines c = <dn> / dm, s = ds / dm (1, 0 for dm = 0).
//   Km = EN c^2 + ES s^2, shear share of the energy B = ES s^2 / Km,
//   onset d0 = [(c / d0n)^2 + (s / d0s)^2]^(-1/2) (quadratic stress criterion),
//   Gc = GIC + (GIIC - GIC) B^eta (mixed 0) or
//   Gc = [((1 - B) / GIC)^alpha + (B / GIIC)^alpha]^(-1/alpha) (mixed 1),
//   final separation df = 2 Gc / (Km d0), kept above d0.
//   D = df (kappa - d0) / (kappa (df - d0)) in [0, 1], never decreasing; failed for kappa >= df.
//   t = (1 - D) E d; in compression (dn < 0) the normal traction is undamaged.
// References:
//   cohesive.py, BilinearTractionSeparation.update (torch reference).
//   M. L. Benzeggagh and M. Kenane (1996). Measurement of mixed-mode delamination fracture
//   toughness of unidirectional glass/epoxy composites with mixed-mode bending apparatus.
//   Composites Science and Technology 56(4), 439-449.
//   P. P. Camanho, C. G. Davila and M. F. de Moura (2003). Numerical simulation of mixed-mode
//   progressive delamination in composite materials. Journal of Composite Materials 37(16),
//   1415-1438.
FEX_HD inline void coh_law(const CohParams& P, const double* d, double& kappa, double& D, double* t, bool& failed) {
    double d1 = d[0], d2 = d[1], dn = d[2];
    double dnp = dn > 0. ? dn : 0.;
    double ds2 = d1 * d1 + d2 * d2;
    double dm = sqrt(dnp * dnp + ds2);
    bool pos = dm > 0;
    double dms = pos ? dm : 1.;
    double c = pos ? dnp / dms : 1.;
    double s = pos ? sqrt(ds2) / dms : 0.;
    double EN = P.EN, ES = P.ES;
    double Km = EN * c * c + ES * s * s;
    double B = ES * s * s / Km;
    double d0 = 1. / sqrt(sq(c / P.d0n) + sq(s / P.d0s));
    double Gc;
    if (P.mixed == 0) {
        double Bc = B < 0. ? 0. : (B > 1. ? 1. : B);
        Gc = P.GIC + (P.GIIC - P.GIC) * pow(Bc, P.eta);
    } else {
        double al = P.alpha;
        Gc = pow(pow((1 - B) / P.GIC, al) + pow(B / P.GIIC, al), -1. / al);
    }
    double df = dmax(2. * Gc / (Km * d0), d0 * (1 + 1e-12));
    kappa = dmax(kappa, dm);
    double ks = kappa > 0 ? kappa : 1.;
    double Dn = kappa > d0 ? df * (kappa - d0) / (ks * (df - d0)) : 0.;
    bool f = kappa >= df;
    Dn = f ? 1. : (Dn < 0. ? 0. : (Dn > 1. ? 1. : Dn));
    D = dmax(D, Dn);
    double w = 1. - D;
    t[2] = dn >= 0 ? w * EN * dn : EN * dn;
    t[0] = w * ES * d1;
    t[1] = w * ES * d2;
    failed = f || (D >= 1.);
}

// coh_frame_forces: corner forces from the rotation of the axes of a quadrilateral.
// Parameters:
//   P    (4, 3) corner positions;  R  (9,) axes built on P (rows, coh_geometry)
//   m    (3,) moment conjugate to a rotation of the axes, dW = dphi . m
//   out  (4, 3) dW/dP_a, internal-force sign
// Notes:
//   Variation of e3 through the diagonals d13, d24, and of the drilling angle through
//   a = P1 + P2 - P0 - P3. With m3 = m . n and pa = |a - (a . n) n|:
//     u = [m x n - m3 (a . n) / pa e2] without its n part, / |d13 x d24|
//     forces +-(d24 x u) on corners 2, 0, +-(u x d13) on corners 3, 1, and
//     m3 / pa e2 on corners 1, 2, minus it on 0, 3.
// References:
//   cohesive.py, frame_forces, Notes of Cohesive8 (torch reference).
FEX_HD inline void coh_frame_forces(const double P[4][3], const double* R, const double* m, double out[4][3]) {
    double d13[3], d24[3], cv[3], av[3];
    for (int i = 0; i < 3; i++) {
        d13[i] = P[2][i] - P[0][i];
        d24[i] = P[3][i] - P[1][i];
        av[i] = P[1][i] + P[2][i] - P[0][i] - P[3][i];
    }
    cross(d13, d24, cv);
    double cn = norm3(cv);
    const double *e2 = R + 3, *n = R + 6;
    double an = dot3(av, n);
    double pv[3];
    for (int i = 0; i < 3; i++) pv[i] = av[i] - an * n[i];
    double pa = norm3(pv);
    double m3 = dot3(m, n);
    double u[3], mn[3];
    cross(m, n, mn);
    for (int i = 0; i < 3; i++) u[i] = mn[i] - (m3 * an / pa) * e2[i];
    double un = dot3(u, n);
    for (int i = 0; i < 3; i++) u[i] = (u[i] - un * n[i]) / cn;
    double g13[3], g24[3], ga[3];
    cross(d24, u, g13);
    cross(u, d13, g24);
    for (int i = 0; i < 3; i++) {
        ga[i] = (m3 / pa) * e2[i];
        out[0][i] = -g13[i] - ga[i];
        out[1][i] = -g24[i] + ga[i];
        out[2][i] = g13[i] + ga[i];
        out[3][i] = g24[i] - ga[i];
    }
}

// coh_element: Cohesive8.forces for element e (state in place, forces into the rows of fe).
// Notes:
//   Separations d_g = R gap_g - dref_g at the 2 x 2 points and tractions t_g of coh_law. Forces
//   f_{a+4} = -f_a = sum_g A_g N_a R^T t_g; with frame half of coh_frame_forces of the moment
//   m = sum_g A_g (R^T t_g) x gap_g is added to both faces (the exact gradient of the work with
//   fixed area weights). The weights A_g are current, or initial with areai.
//   Energies: trapezoidal work of the tractions (eint) and t . d / 2 (ese).
//   The element is deleted when ndel or more of its points have failed; the deletion is applied
//   at the end, as in the torch block, so the forces of this increment remain.
// References:
//   cohesive.py, Cohesive8.forces, _frame_forces (torch reference).
FEX_HD inline void coh_element(const CohParams& P, const CohArrays& S, int e) {
    const int32_t* cn = S.conn + 8 * e;
    double xe[8][3];
    for (int a = 0; a < 8; a++) {
        int n = cn[a];
        for (int i = 0; i < 3; i++) xe[a][i] = S.X0[3 * n + i] + S.u[3 * n + i];
    }
    double R[9], gap[4][3], A[4], mid[4][3];
    coh_geometry(xe, R, gap, A, mid);
    if (P.areai)
        for (int g = 0; g < 4; g++) A[g] = S.A0g[4 * e + g];
    bool act = S.active[e];
    double dW = 0., ese = 0., tg[4][3];
    int nf = 0;
    for (int g = 0; g < 4; g++) {
        double d[3], t[3];
        const double* dr = S.dref + 12 * e + 3 * g;
        for (int i = 0; i < 3; i++) d[i] = (R[3 * i] * gap[g][0] + R[3 * i + 1] * gap[g][1] + R[3 * i + 2] * gap[g][2]) - dr[i];
        double kap = S.kappa[4 * e + g], D = S.D[4 * e + g];
        bool f;
        coh_law(P, d, kap, D, t, f);
        if (!act) t[0] = t[1] = t[2] = 0.;
        double* to = S.trac + 12 * e + 3 * g;
        double* de = S.delta + 12 * e + 3 * g;
        dW = dW + A[g] * 0.5 * ((to[0] + t[0]) * (d[0] - de[0]) + (to[1] + t[1]) * (d[1] - de[1])
                                + (to[2] + t[2]) * (d[2] - de[2]));
        ese = ese + A[g] * 0.5 * (t[0] * d[0] + t[1] * d[1] + t[2] * d[2]);
        if (act) {
            for (int i = 0; i < 3; i++) de[i] = d[i];
            S.kappa[4 * e + g] = kap;
            S.D[4 * e + g] = D;
            S.failed[4 * e + g] = f;
        }
        for (int i = 0; i < 3; i++) to[i] = t[i];
        for (int i = 0; i < 3; i++) tg[g][i] = (R[i] * t[0] + R[3 + i] * t[1] + R[6 + i] * t[2]) * A[g];
        nf += S.failed[4 * e + g] ? 1 : 0;
    }
    if (act) {
        S.eint[e] = S.eint[e] + dW;
        S.ese[e] = ese;
    }
    double f[8][3];
    for (int a = 0; a < 4; a++) {
        double ft[3] = {0., 0., 0.};
        for (int g = 0; g < 4; g++) {
            double N, Nx, Ne;
            coh_shape(g, a, N, Nx, Ne);
            for (int i = 0; i < 3; i++) ft[i] += N * tg[g][i];
        }
        for (int i = 0; i < 3; i++) { f[a][i] = -ft[i]; f[a + 4][i] = ft[i]; }
    }
    if (P.frame) {
        double m[3] = {0., 0., 0.};
        for (int g = 0; g < 4; g++) {
            double c[3];
            cross(tg[g], gap[g], c);
            for (int i = 0; i < 3; i++) m[i] += c[i];
        }
        double fm[4][3];
        coh_frame_forces(mid, R, m, fm);
        for (int a = 0; a < 4; a++)
            for (int i = 0; i < 3; i++) {
                double v = 0.5 * fm[a][i];
                f[a][i] = f[a][i] + v;
                f[a + 4][i] = f[a + 4][i] + v;
            }
    }
    double actf = act ? 1. : 0.;
    double* fo = S.fe + 24 * e;
    for (int a = 0; a < 8; a++)
        for (int i = 0; i < 3; i++) fo[3 * a + i] = f[a][i] * actf;
    if (act && nf >= P.ndel) {
        S.active[e] = false;
        for (int k = 0; k < 12; k++) S.trac[12 * e + k] = 0.;
    }
}

// coh_rows: row-sum contributions of element e to the nodal stiffness (Cohesive8._row_sums).
// Notes:
//   rows_a = 2 kmax int N_a dA fac (the first factors stored in wa). With frame the factor is
//   fac = 1 + h2 / side2, h2 the largest squared gap of the points and side2 the smallest squared
//   side of the mid-surface; else 1. Deleted elements give 0.
// References:
//   cohesive.py, Cohesive8._row_sums, Notes of Cohesive8, Mass and time step (torch reference).
FEX_HD inline void coh_rows(const CohParams& P, const CohArrays& S, int e) {
    const int32_t* cn = S.conn + 8 * e;
    double xe[8][3], mid[4][3];
    for (int a = 0; a < 8; a++) {
        int n = cn[a];
        for (int i = 0; i < 3; i++) xe[a][i] = S.X0[3 * n + i] + S.u[3 * n + i];
    }
    for (int a = 0; a < 4; a++)
        for (int i = 0; i < 3; i++) mid[a][i] = 0.5 * (xe[a][i] + xe[a + 4][i]);
    double side2 = 0., h2 = 0.;
    for (int a = 0; a < 4; a++) {
        int b = (a + 1) % 4;
        double s = sq(mid[a][0] - mid[b][0]) + sq(mid[a][1] - mid[b][1]) + sq(mid[a][2] - mid[b][2]);
        if (a == 0 || s < side2) side2 = s;
    }
    for (int g = 0; g < 4; g++) {
        double gp[3] = {0., 0., 0.};
        for (int a = 0; a < 4; a++) {
            double N, Nx, Ne;
            coh_shape(g, a, N, Nx, Ne);
            for (int i = 0; i < 3; i++) gp[i] += N * (xe[a + 4][i] - xe[a][i]);
        }
        double s = gp[0] * gp[0] + gp[1] * gp[1] + gp[2] * gp[2];
        if (g == 0 || s > h2) h2 = s;
    }
    double fac = P.frame ? 1. + h2 / side2 : 1.;
    fac = fac * (S.active[e] ? 1. : 0.);
    for (int a = 0; a < 8; a++) S.rows[8 * e + a] = S.wa[8 * e + a] * fac;
}

// coh_dt: time step of element e, from the masses of the model (Cohesive8._dt_of_mass).
// Notes:
//   min over its nodes of 2 sqrt(m_I / S_I), S_I the nodal stiffness row sums (Gershgorin bound
//   of the largest frequency); inf for nodes with S_I = 0 and for deleted elements.
// References:
//   cohesive.py, Cohesive8._dt_of_mass, stable_dt_current (torch reference).
FEX_HD inline void coh_dt(const CohArrays& S, int e) {
    const int32_t* cn = S.conn + 8 * e;
    double d = INFINITY;
    for (int a = 0; a < 8; a++) {
        int n = cn[a];
        double Sn = S.S[n];
        double v = Sn > 0 ? 2. * sqrt(S.mass[n] / Sn) : INFINITY;
        if (a == 0 || v < d) d = v;
    }
    S.dte[e] = S.active[e] ? d : INFINITY;
}


// =======================================================================================
// TShell8 (solid-shell, one in-plane point, N points through the thickness)
// =======================================================================================

constexpr int MAXNT = 9;        // points through the thickness of TShell8

// TShell8 settings.
//   N, zeta, w   points and weights through the thickness (thickness_points)
//   grad  0 'fb', 1 'centre';  len  0 'fb', 1 'radioss';  ero  0 'any', 1 'all', + 2 for
//   bv_energy 'trapezoid'
//   dn, b_lin, b_quad, cs   damping, bulk viscosity, sqrt(wave_modulus / rho)
//   nub   nu / (1 - nu);  cap  1.5 sum w zeta^2 (TShell8.cap)
//   dtf   sqrt(1 + b_lin^2) - b_lin (time step)
//   hgpl  0 hg_plastic 'elastic', 1 'tangent';  hgmin  hg_min
struct TshParams {
    int ne, N, nsv, grad, len, ero, hgpl;
    double dn, b_lin, b_quad, cs, nub, cap, dtf, hgmin;
    double zeta[MAXNT], w[MAXNT];
    SolidMat m;
};

struct TshArrays : fexb::DesignRows {
    const double *X0, *u, *v;
    double* fint;
    const int32_t* conn;
    const int32_t *nlist, *nptr, *nadj;
    int nb;
    double *sig, *sig_loc, *sv, *hgs, *eint, *ehg, *evd, *edis, *V;
    bool *active, *failed;
    const double *V0, *J0ci, *E0, *a0, *tab;
    double *fe, *dte;
};

// TShell8._geom of the positions x: centre Jacobian J, gradients b, volume V, point volumes
// Vk, hourglass vectors gam, inverse centre Jacobian Ji (dxi_k/dx_j)
struct TshGeom {
    double J[9], b[8][3], V, Vk[MAXNT], gam[4][8], Ji[9];
};

// tsh_geom: geometry of the solid-shell at the positions x (TShell8._geom).
// Parameters:
//   x  (8, 3) nodal positions, global axes;  g  out, the fields of TshGeom
// Notes:
//   J_ij = dx_i/dxi_j at the centre, Ji its inverse. Gradients and volume of hex_gradients.
//   Point volumes V_k = w_k V / 2 ('fb') or w_k (V + 8 zeta_k d(det J)/dzeta) / 2 ('centre'), the
//   derivative at the centre being tr(adj(J) dJ/dzeta).
//   Hourglass vectors gam_k = Gam_k - sum_j (Gam_k . x_j) b_j / V, k = eta zeta, xi zeta, xi eta,
//   xi eta zeta. A non-positive volume or determinant is replaced by 1 in the divisions.
// References:
//   tshell.py, TShell8._geom (torch reference).
//   Flanagan, D. P. and Belytschko, T., A uniform strain hexahedron and quadrilateral with
//   orthogonal hourglass control, Int. J. Numer. Methods Eng. 17(5), 679-706, 1981.
FEX_HD inline void tsh_geom(const TshParams& P, const double x[8][3], TshGeom& g) {
    double adj[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double s = 0.;
            for (int a = 0; a < 8; a++) s += x[a][i] * (nat(a, j) / 8.);
            g.J[3 * i + j] = s;
        }
    adjugate(g.J, adj);
    double d0 = det3(g.J);
    if (P.grad == 1) {
        for (int a = 0; a < 8; a++)
            for (int i = 0; i < 3; i++)
                g.b[a][i] = 8. * ((nat(a, 0) / 8.) * adj[i] + (nat(a, 1) / 8.) * adj[3 + i] + (nat(a, 2) / 8.) * adj[6 + i]);
        g.V = 8. * d0;
        double J1[9];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                double s = 0.;
                for (int a = 0; a < 8; a++) {
                    double d = j == 0 ? nat(a, 0) * nat(a, 2) / 8. : (j == 1 ? nat(a, 1) * nat(a, 2) / 8. : 0. * nat(a, 0) / 8.);
                    s += x[a][i] * d;
                }
                J1[3 * i + j] = s;
            }
        double d1 = 0.;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) d1 += adj[3 * i + j] * J1[3 * j + i];
        for (int k = 0; k < P.N; k++) g.Vk[k] = 0.5 * P.w[k] * (g.V + 8. * d1 * P.zeta[k]);
    } else {
        g.V = hex_gradients(0, x, g.b);
        for (int k = 0; k < P.N; k++) g.Vk[k] = 0.5 * P.w[k] * g.V;
    }
    double Vs = g.V > 0 ? g.V : 1.;
    for (int k = 0; k < 4; k++) {
        double G[8], gx[3];
        for (int a = 0; a < 8; a++) {
            double X = nat(a, 0), Y = nat(a, 1), Z = nat(a, 2);
            G[a] = k == 0 ? Y * Z : (k == 1 ? X * Z : (k == 2 ? X * Y : X * Y * Z));
        }
        for (int i = 0; i < 3; i++) {
            double s = 0.;
            for (int a = 0; a < 8; a++) s += G[a] * x[a][i];
            gx[i] = s;
        }
        for (int a = 0; a < 8; a++)
            g.gam[k][a] = G[a] - (gx[0] * g.b[a][0] + gx[1] * g.b[a][1] + gx[2] * g.b[a][2]) / Vs;
    }
    double dd = d0 > 0 ? d0 : 1.;
    for (int k = 0; k < 9; k++) g.Ji[k] = adj[k] / dd;
}

// tsh_frame: element frame of the centre Jacobian J (TShell8._frame).
// Parameters:
//   act  false: E0, as hex_frame;  J  (9,) centre Jacobian;  Ef  out, (9,) row-major, frame axes as columns
// Notes: Ef = R(J J0^-1) E0, R the rotation of the polar decomposition; as hex_frame.
// References:
//   tshell.py, TShell8._frame (torch reference).
FEX_HD inline void tsh_frame(const TshArrays& S, int e, bool act, const double* J, double* Ef) {
    double F[9], R[9];
    matmul3(J, S.J0ci + 9 * e, F);
    if (!act) for (int k = 0; k < 9; k++) F[k] = k % 4 == 0 ? 1. : 0.;
    polar_rotation(F, R);
    matmul3(R, S.E0 + 9 * e, Ef);
}

// tsh_bending: in-plane velocity gradient of the bending modes (TShell8._bending).
// Parameters:
//   g        geometry;  E  (9,) element frame
//   vl       (8, 3) nodal vectors (velocities or displacement increments) in the frame
//   Lh       out, (2, 2) in-plane block, per unit zeta
//   ge, gxi  out, (2,) local in-plane gradients of eta and xi
// Notes:
//   Lh_ij = r_i0 d_j eta + r_i1 d_j xi, r_ik = gam_k . v_i / 8, gradients at the centre. The
//   velocity gradient at the point zeta is the constant part plus zeta Lh.
// References:
//   tshell.py, TShell8._bending (torch reference).
FEX_HD inline void tsh_bending(const TshGeom& g, const double* E, const double vl[8][3], double Lh[2][2],
                               double ge[2], double gxi[2]) {
    double gl[9];
    matmul3(g.Ji, E, gl);
    double r[2][2];
    for (int i = 0; i < 2; i++)
        for (int k = 0; k < 2; k++) {
            double s = 0.;
            for (int a = 0; a < 8; a++) s += g.gam[k][a] * vl[a][i];
            r[i][k] = s / 8.;
        }
    ge[0] = gl[3]; ge[1] = gl[4];
    gxi[0] = gl[0]; gxi[1] = gl[1];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) Lh[i][j] = r[i][0] * ge[j] + r[i][1] * gxi[j];
}

// tsh_M: matrix of the stabilisation of the solid-shell applied to y (TShell8._M).
// Parameters:
//   a    (3,) half-edges, axis 3 the thickness;  y  (3, 4) component, hourglass mode
//   out  (3, 4) M y
// Notes:
//   The matrix of phys_M (without icpre) minus cap times the terms that the points through the
//   thickness integrate: the in-plane shear of twist in the entries (0,0) and (1,1) and the
//   bending block (0,1), (1,0). cap = 3/2 sum_k w_k zeta_k^2 is 1 for N >= 2 and 0 for N = 1.
// References:
//   tshell.py, TShell8._M (torch reference).
//   Belytschko, T. and Bindeman, L. P., Assumed strain stabilization of the eight node
//   hexahedral element, Comput. Methods Appl. Mech. Eng. 105(2), 225-260, 1993.
FEX_HD inline void tsh_M(const TshParams& P, const double* a, const double y[3][4], double out[3][4]) {
    double p = a[0] * a[1] * a[2] * (8. / 3.);
    double h[3];
    for (int i = 0; i < 3; i++) h[i] = p / (a[i] * a[i]);
    double nu = P.m.nu;
    double n1 = 2. / (1. - nu), n2 = 2. * nu / (1. - nu), n3 = 2. * (1. + nu) / 3.;
    double cp = P.cap;
    out[0][0] = (h[2] + (1. - cp) * h[1]) * y[0][0] + (1. - cp) * (p / (a[0] * a[1])) * y[1][1] + (p / (a[0] * a[2])) * y[2][2];
    out[1][1] = (h[2] + (1. - cp) * h[0]) * y[1][1] + (1. - cp) * (p / (a[0] * a[1])) * y[0][0] + (p / (a[1] * a[2])) * y[2][2];
    out[2][2] = (h[0] + h[1]) * y[2][2] + (p / (a[0] * a[2])) * y[0][0] + (p / (a[1] * a[2])) * y[1][1];
    for (int i = 0; i < 3; i++) {
        for (int m = 0; m < 3; m++) {
            if (i == m) continue;
            double f = ((i == 0 && m == 1) || (i == 1 && m == 0)) ? (1. - cp) : 1.;
            out[i][m] = f * (n1 * h[i] * y[i][m] + n2 * (p / (a[i] * a[m])) * y[m][i]);
        }
        out[i][3] = n3 * h[i] * y[i][3];
    }
}

// tsh_char_length: characteristic length of TShell8 on (x, b, V).
// Notes: hex_char_length with the option P.len.
// References:
//   tshell.py, TShell8.char_length, _radioss_length (torch reference).
FEX_HD inline double tsh_char_length(const TshParams& P, const double x[8][3], const double b[8][3], double V) {
    return hex_char_length(P.len, x, b, V);
}

// tsh_element: TShell8.forces for element e (state in place, forces into the rows of fe).
// Parameters:
//   dt, alpha  increment and strain-rate filter coefficient
// Notes:
//   1. Geometry and frames at the middle and the end of the increment. The element is inactive
//      when its volume or that of a point is not positive.
//   2. Strain increment of point k in the frame: dc + zeta_k dh, dc of the constant part H (mean
//      gradients), dh of tsh_bending, without transverse shears and with the thickness strain
//      -nub (Lh_11 + Lh_22), nub = nu / (1 - nu) (no shear or thickness locking).
//   3. Material update of the N points (mat_update). Length of the failure criteria: V^(1/3),
//      that of the time step or the square root of the mid-surface area (csrc 1, 2, 3).
//   4. Bulk viscosity q = rho ad L (b_quad^2 ad L + b_lin c), ad = max(0, -ev).
//   5. Forces (sbar - q 1) b_I, sbar the volume mean of the point stresses, plus the bending part
//      Q_ik gam_kI / 8 with Q from sum_k V_k zeta_k (sig_ij - nub sig_33 delta_ij), i, j = 1, 2.
//   6. Physical stabilisation M(s + cd r) / 8, r = qd / 8, ds = Ghg r dt,
//      cd = dn rho c V^(1/3) / 200 (tsh_M). With hgpl = 1 Ghg is the thickness mean of hg_modulus
//      when a point is inelastic, else G.
//   7. Energies: trapezoidal stress work at the points on the mid-increment volumes, bulk
//      viscosity work (bv_work) and stabilisation work.
//   8. Deletion when any (ero 0) or all (ero 1) of the points are flagged.
// References:
//   tshell.py, TShell8.forces, _charlen, _hg_modulus, _stabilise (torch reference).
//   Flanagan, D. P. and Belytschko, T., A uniform strain hexahedron and quadrilateral with
//   orthogonal hourglass control, Int. J. Numer. Methods Eng. 17(5), 679-706, 1981.
//   Belytschko, T. and Bindeman, L. P., Assumed strain stabilization of the eight node
//   hexahedral element, Comput. Methods Appl. Mech. Eng. 105(2), 225-260, 1993.
//   Hauptmann, R. and Schweizerhof, K., A systematic development of 'solid-shell' element
//   formulations for linear and non-linear analyses employing only displacement degrees of
//   freedom, Int. J. Numer. Methods Eng. 42(1), 49-69, 1998.
FEX_HD inline void tsh_element(const TshParams& P, const TshArrays& S, int e, double dt, double alpha) {
    const int32_t* cn = S.conn + 8 * e;
    const int N = P.N, ns = P.nsv;
    double ve[8][3], x1[8][3], du[8][3], xm[8][3];
    for (int a = 0; a < 8; a++) {
        int n = cn[a];
        for (int i = 0; i < 3; i++) {
            ve[a][i] = S.v[3 * n + i];
            x1[a][i] = S.X0[3 * n + i] + S.u[3 * n + i];
            du[a][i] = dt * ve[a][i];
            xm[a][i] = x1[a][i] - 0.5 * du[a][i];
        }
    }
    TshGeom gm, g1;
    tsh_geom(P, xm, gm);
    tsh_geom(P, x1, g1);
    bool act = S.active[e] && gm.V > 0 && g1.V > 0;
    for (int k = 0; k < N; k++) act = act && gm.Vk[k] > 0 && g1.Vk[k] > 0;
    double actf = act ? 1. : 0.;
    double Vms = act ? gm.V : 1., V1s = act ? g1.V : 1.;
    double Em[9], E1[9];
    tsh_frame(S, e, act, gm.J, Em);
    tsh_frame(S, e, act, g1.J, E1);
    double H[9], T1[9], Hl[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double s = 0.;
            for (int a = 0; a < 8; a++) s += du[a][i] * gm.b[a][j];
            H[3 * i + j] = s / Vms;
        }
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) T1[3 * i + j] = Em[i] * H[j] + Em[3 + i] * H[3 + j] + Em[6 + i] * H[6 + j];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            Hl[3 * i + j] = (T1[3 * i] * Em[j] + T1[3 * i + 1] * Em[3 + j] + T1[3 * i + 2] * Em[6 + j]) * actf;
    double dul[8][3];
    for (int a = 0; a < 8; a++)
        for (int i = 0; i < 3; i++) dul[a][i] = Em[i] * du[a][0] + Em[3 + i] * du[a][1] + Em[6 + i] * du[a][2];
    double Lh[2][2], ge[2], gxi[2];
    tsh_bending(gm, Em, dul, Lh, ge, gxi);
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) Lh[i][j] = Lh[i][j] * actf;
    const double nub = P.nub;
    double dc[6] = {Hl[0], Hl[4], Hl[8], Hl[1] + Hl[3], Hl[5] + Hl[7], Hl[2] + Hl[6]};
    double dh[6] = {Lh[0][0], Lh[1][1], -nub * (Lh[0][0] + Lh[1][1]), Lh[0][1] + Lh[1][0], 0., 0.};
    const SolidMat& M = P.m;
    double snew[MAXNT][6], sold[MAXNT][6], deps[MAXNT][6], dW = 0., ded = 0.;
    double gsum = 0., wsum = 0.;
    bool anyf = false, allf = true, anyp = false;
    double clen = -1.;
    if (M.x.fm && M.x.csrc == 1) clen = pow(V1s, 1. / 3.);
    else if (M.x.fm && M.x.csrc == 2) clen = tsh_char_length(P, x1, g1.b, V1s);
    else if (M.x.fm && M.x.csrc == 3) {
        const double* J = g1.J;
        double c0[3] = {J[0], J[3], J[6]}, c1[3] = {J[1], J[4], J[7]};
        double cr[3] = {c0[1] * c1[2] - c0[2] * c1[1], c0[2] * c1[0] - c0[0] * c1[2], c0[0] * c1[1] - c0[1] * c1[0]};
        clen = sqrt(4. * sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]));
    }
    bool flk[MAXNT];
    for (int k = 0; k < N; k++) {
        for (int i = 0; i < 6; i++) deps[k][i] = dc[i] + P.zeta[k] * dh[i];
        double* sl = S.sig_loc + 6 * (N * e + k);
        for (int i = 0; i < 6; i++) sold[k][i] = sl[i];
        double* sv = S.sv + ns * (N * e + k);
        double svz[4] = {0., 0., 0., 0.}, sv1[MAXSVS], dener, dmd;
        mat_update(M, S.tab, deps[k], sold[k], ns ? sv : svz, dt, alpha, clen, snew[k], sv1, dener, dmd);
        if (!act) {
            for (int i = 0; i < 6; i++) snew[k][i] = sold[k][i];
        } else {
            for (int j = 0; j < ns; j++) sv[j] = sv1[j];
        }
        if (P.hgpl == 1) {      // TShell8._hg_modulus: thickness mean of the points' moduli
            double Gk = hg_modulus(M.G, P.hgmin, deps[k], sold[k], snew[k], dener, act);
            anyp = anyp || (Gk != M.G);
            gsum += Gk * P.w[k];
            wsum += P.w[k];
        }
        flk[k] = ns ? mat_delete(M, sv) : false;
        double Vkm = gm.Vk[k] * actf;
        double acc = 0.;
        for (int i = 0; i < 6; i++) acc += (sold[k][i] + snew[k][i]) * deps[k][i];
        dW = dW + Vkm * 0.5 * acc;
        ded = ded + Vkm * dener * actf;
        for (int i = 0; i < 6; i++) sl[i] = snew[k][i];
        if (act) {
            double Ts[9], Sg[9];
            tensor_of(snew[k], Ts);
            rotate_t(E1, Ts, Sg);
            double* sg = S.sig + 6 * (N * e + k);
            sg[0] = Sg[0]; sg[1] = Sg[4]; sg[2] = Sg[8]; sg[3] = Sg[1]; sg[4] = Sg[5]; sg[5] = Sg[2];
        }
    }
    S.edis[e] = S.edis[e] + ded;
    // deletion flags (FailureMaterial with npts = N: the same decision at all the points)
    bool fany = false;
    for (int k = 0; k < N; k++) fany = fany || flk[k];
    for (int k = 0; k < N; k++) {
        bool fl = (M.x.fm && M.x.npts > 1) ? fany : flk[k];
        S.failed[N * e + k] = fl;
        anyf = anyf || fl;
        allf = allf && fl;
    }
    // bulk viscosity
    double rho = M.rho * S.V0[e] / V1s;
    double ev = (H[0] + H[4] + H[8]) / dt;
    double L = act ? tsh_char_length(P, x1, g1.b, V1s) : 1.;
    double ad = -ev > 0. ? -ev : 0.;
    double q = rho * ad * L * (P.b_quad * P.b_quad * ad * L + P.b_lin * P.cs) * actf;
    double dvd = bv_work(P.ero >= 2, S.evd, P.ne, e, q, ev, dt, gm.V, actf);
    S.evd[e] = S.evd[e] + dvd;
    // mean stress
    double sbar[6];
    for (int i = 0; i < 6; i++) {
        double s = 0.;
        for (int k = 0; k < N; k++) s += g1.Vk[k] * snew[k][i];
        sbar[i] = s / V1s;
    }
    double Tb[9], St[9];
    tensor_of(sbar, Tb);
    rotate_t(E1, Tb, St);
    for (int k = 0; k < 9; k += 4) St[k] = St[k] - q;
    double fe[8][3];
    for (int a = 0; a < 8; a++)
        for (int i = 0; i < 3; i++) fe[a][i] = St[3 * i] * g1.b[a][0] + St[3 * i + 1] * g1.b[a][1] + St[3 * i + 2] * g1.b[a][2];
    double vl1[8][3];
    for (int a = 0; a < 8; a++)
        for (int i = 0; i < 3; i++) vl1[a][i] = E1[i] * ve[a][0] + E1[3 + i] * ve[a][1] + E1[6 + i] * ve[a][2];
    double Lh1[2][2], ge1[2], gxi1[2];
    tsh_bending(g1, E1, vl1, Lh1, ge1, gxi1);
    double Mb[2][2] = {{0., 0.}, {0., 0.}};
    for (int k = 0; k < N; k++) {
        double c = g1.Vk[k] * P.zeta[k];
        const double* sn = snew[k];
        double Ts[2][2] = {{sn[0] - nub * sn[2] * 1., sn[3] - nub * sn[2] * 0.},
                           {sn[3] - nub * sn[2] * 0., sn[1] - nub * sn[2] * 1.}};
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++) Mb[i][j] += c * Ts[i][j];
    }
    double Qb[2][2];
    for (int i = 0; i < 2; i++) {
        Qb[i][0] = Mb[i][0] * ge1[0] + Mb[i][1] * ge1[1];
        Qb[i][1] = Mb[i][0] * gxi1[0] + Mb[i][1] * gxi1[1];
    }
    double fl[8][3];
    for (int a = 0; a < 8; a++) {
        for (int i = 0; i < 2; i++) fl[a][i] = (Qb[i][0] * g1.gam[0][a] + Qb[i][1] * g1.gam[1][a]) / 8.;
        fl[a][2] = 0.;
    }
    // stabilisation
    double qd[3][4], r[3][4], hold[3][4], y[3][4], ym[3][4], Q[3][4], Qm[3][4];
    double* hg = S.hgs + 12 * e;
    double cd = P.dn * rho * P.cs * pow(act ? g1.V : 1., 1. / 3.) / 200.;
    double Ghg = anyp ? gsum / wsum : M.G;
    for (int i = 0; i < 3; i++)
        for (int k = 0; k < 4; k++) {
            double s = 0.;
            for (int a = 0; a < 8; a++) s += g1.gam[k][a] * vl1[a][i];
            qd[i][k] = s * actf;
            r[i][k] = qd[i][k] / 8.;
            hold[i][k] = hg[4 * i + k];
            double hn = hold[i][k] + Ghg * r[i][k] * dt * actf;
            hg[4 * i + k] = hn;
            y[i][k] = hn + cd * r[i][k];
            ym[i][k] = 0.5 * (hold[i][k] + hn) + cd * r[i][k];
        }
    tsh_M(P, S.a0 + 3 * e, y, Q);
    tsh_M(P, S.a0 + 3 * e, ym, Qm);
    double acc2 = 0.;
    for (int i = 0; i < 3; i++)
        for (int k = 0; k < 4; k++) acc2 += Qm[i][k] * r[i][k];
    double dEh = dt * acc2 * actf;
    for (int a = 0; a < 8; a++)
        for (int i = 0; i < 3; i++) {
            double f = 0.;
            for (int k = 0; k < 4; k++) f += (Q[i][k] / 8.) * g1.gam[k][a];
            fl[a][i] = fl[a][i] + f * actf;
        }
    for (int a = 0; a < 8; a++)
        for (int i = 0; i < 3; i++) fe[a][i] = fe[a][i] + (E1[3 * i] * fl[a][0] + E1[3 * i + 1] * fl[a][1] + E1[3 * i + 2] * fl[a][2]);
    S.ehg[e] = S.ehg[e] + dEh;
    S.eint[e] = S.eint[e] + dW + dvd + dEh;
    if (act) S.V[e] = g1.V;
    double* fo = S.fe + 24 * e;
    for (int a = 0; a < 8; a++)
        for (int i = 0; i < 3; i++) fo[3 * a + i] = fe[a][i] * actf;
    bool dead = (P.ero & 1) == 0 ? anyf : allf;
    S.active[e] = act && !dead;
}

// tsh_dt: time step of element e on the current geometry (TShell8.stable_dt_current).
// Notes:
//   L / c (sqrt(1 + b_lin^2) - b_lin), before the safety factor; the last factor is P.dtf and c
//   the initial wave speed. Eroded elements give +inf.
// References:
//   tshell.py, TShell8.stable_dt_current (torch reference).
FEX_HD inline void tsh_dt(const TshParams& P, const TshArrays& S, int e) {
    const int32_t* cn = S.conn + 8 * e;
    double x[8][3];
    for (int a = 0; a < 8; a++)
        for (int i = 0; i < 3; i++) x[a][i] = S.X0[3 * cn[a] + i] + S.u[3 * cn[a] + i];
    TshGeom g;
    tsh_geom(P, x, g);
    double d = tsh_char_length(P, x, g.b, g.V) / P.cs * P.dtf;
    S.dte[e] = S.active[e] ? d : INFINITY;
}


// =======================================================================================
// Tet4 (constant strain tetrahedron, pressure = 'element'; tetpenta.py _PointSolid / Tet4)
// =======================================================================================

// Tet4 settings.
//   su  0 'corotational', 1 'jaumann';  bvf  0 'radioss', 1 'abaqus', + 2 for bv_energy
//   'trapezoid';  ero 0 'any', 1 'all'
//   b_lin, b_quad, cs, dtf  bulk viscosity, sqrt(wave_modulus / rho), sqrt(1 + b_lin^2) - b_lin
struct TetParams {
    int ne, nsv, su, bvf, ero, sb;     // sb 1: dt_bound = 'element' (fex_step_bound.h)
    double b_lin, b_quad, cs, dtf;
    SolidMat m;
};

struct TetArrays : fexb::DesignRows {
    const double *X0, *u, *v;
    double* fint;
    const int32_t* conn;
    const int32_t *nlist, *nptr, *nadj;
    int nb;
    double *sig, *sig_loc, *sv, *dp, *eint, *evd, *edis, *V;
    bool *active, *failed;
    const double *V0, *J0i, *mfrac, *tab;
    double *fe, *dte;
    double* edmd;       // (ne,) damage dissipation (FailureMaterial with ductile damage)
    const double* gradX;  // (ne, 1, 4, 3) reference gradients of the point (hyperelastic)
};

// pt_defgrad: deformation gradient of one point (volumetric = 'point').
// Parameters:
//   gX  (NEN, 3) reference gradients of the point;  x  (NEN, 3) current positions
//   E1  (9,) element frame, or null: global components;  F  out, (9,) row-major
// Notes: F = sum_a x_a (x) gradX_a; E1^T F in the corotational update.
// References:
//   tetpenta.py, _PointSolid.deformation_gradient (torch reference).
template <int NEN>
FEX_HD inline void pt_defgrad(const double* gX, const double x[NEN][3], const double* E1, double* F) {
    double G[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double s = 0.;
            for (int a = 0; a < NEN; a++) s += x[a][i] * gX[3 * a + j];
            G[3 * i + j] = s;
        }
    if (E1) {
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) F[3 * i + j] = E1[i] * G[j] + E1[3 + i] * G[3 + j] + E1[6 + i] * G[6 + j];
    } else {
        for (int k = 0; k < 9; k++) F[k] = G[k];
    }
}

// tet_geom: gradient vectors b and volume of a linear tetrahedron (Tet4._geom).
// Parameters:
//   x  (4, 3) positions;  b  out, (4, 3) b_I = V grad N_I [length^2];  returns the volume
// Notes:
//   V = det(x_k - x_0) / 6 (signed), b_1..3 from the adjugate of the edge matrix,
//   b_0 = -(b_1 + b_2 + b_3).
// References:
//   tetpenta.py, Tet4._geom (torch reference).
FEX_HD inline double tet_geom(const double x[4][3], double b[4][3]) {
    double Ed[9], adj[9];
    for (int k = 0; k < 3; k++)
        for (int i = 0; i < 3; i++) Ed[3 * k + i] = x[k + 1][i] - x[0][i];
    double V = det3(Ed) / 6.;
    adjugate(Ed, adj);
    for (int k = 0; k < 3; k++)
        for (int i = 0; i < 3; i++) b[k + 1][i] = adj[3 * i + k] / 6.;
    for (int i = 0; i < 3; i++) b[0][i] = -((b[1][i] + b[2][i]) + b[3][i]);
    return V;
}

// tet_char_length: characteristic length of Tet4 (_PointSolid.char_length, one point).
// Parameters:
//   b   (4, 3) gradient vectors;  W  volume;  mf  (4,) lumped masses per unit density
// Notes:
//   L = 2 / sqrt(sum_I |b_I|^2 / (W m_I)), from a bound of the largest frequency of the element;
//   +inf for W <= 0.
// References:
//   tetpenta.py, _PointSolid.char_length, Notes of Tet4 (torch reference).
FEX_HD inline double tet_char_length(const double b[4][3], double W, const double* mf) {
    double Wc = W > 0 ? W : INFINITY;
    double s = 0.;
    for (int a = 0; a < 4; a++) s += (b[a][0] * b[a][0] + b[a][1] * b[a][1] + b[a][2] * b[a][2]) / (Wc * mf[a]);
    return 2. / sqrt(s);
}

// tet_frame: rotation R of the corotational frame of Tet4 (_PointSolid._frame).
// Parameters:
//   act  false: the unit matrix, as hex_frame;  x  (4, 3) positions;  R  out, (9,) row-major, frame axes as columns
// Notes: rotation of the polar decomposition of C J0^-1, C with the columns x_k - x_0.
// References:
//   tetpenta.py, _PointSolid._frame (torch reference).
FEX_HD inline void tet_frame(const TetArrays& S, int e, bool act, const double x[4][3], double R[9]) {
    double C[9], F[9];
    for (int i = 0; i < 3; i++)
        for (int k = 0; k < 3; k++) C[3 * i + k] = x[k + 1][i] - x[0][i];
    matmul3(C, S.J0i + 9 * e, F);
    if (!act) for (int k = 0; k < 9; k++) F[k] = k % 4 == 0 ? 1. : 0.;
    polar_rotation(F, R);
}

// tet_element: _PointSolid.forces of Tet4 (pressure = 'element') for element e.
// Parameters:
//   FO         true: foam or honeycomb, as hex_element
//   dt, alpha  increment and strain-rate filter coefficient
// Notes:
//   1. H = sum_I du_I (x) b_I / V at mid-increment; strain increment and stress in the
//      corotational frame, or global with the Jaumann rotation (as hex_element).
//   2. Material update (mat_update or foam_point). The length of the failure criteria is
//      V0^(1/3). An inactive element (eroded, or V <= 0) keeps stress and state.
//   3. Bulk viscosity pressure q of the volumetric rate, in the two forms of hex_element, with
//      the length tet_char_length.
//   4. Forces f_I = (sig - q 1) b_I on the end geometry. The pressure shift dp of the stress used
//      in the forces is p - p, zero here; it is kept to follow the torch expressions.
//   5. Energies: trapezoidal stress work on the mid-increment volume and bv_work.
//   Constant strain, so no hourglass control.
// References:
//   tetpenta.py, _PointSolid.forces, Tet4 (torch reference).
//   Hughes, T. J. R. and Winget, J., Finite rotation effects in numerical integration of rate
//   constitutive equations arising in large-deformation analysis, Int. J. Numer. Methods Eng.
//   15(12), 1862-1867, 1980.
template <bool FO = false>
FEX_HD inline void tet_element(const TetParams& P, const TetArrays& S, int e, double dt, double alpha) {
    const int32_t* cn = S.conn + 4 * e;
    double ve[4][3], x1[4][3], du[4][3], xm[4][3];
    for (int a = 0; a < 4; a++) {
        int n = cn[a];
        for (int i = 0; i < 3; i++) {
            ve[a][i] = S.v[3 * n + i];
            x1[a][i] = S.X0[3 * n + i] + S.u[3 * n + i];
            du[a][i] = dt * ve[a][i];
            xm[a][i] = x1[a][i] - 0.5 * du[a][i];
        }
    }
    double bm[4][3], b1[4][3];
    double Wm0 = tet_geom(xm, bm), W10 = tet_geom(x1, b1);
    bool act = S.active[e] && Wm0 > 0 && W10 > 0;
    double actf = act ? 1. : 0.;
    double Wm = act ? Wm0 : 1., W1 = act ? W10 : 1.;
    double Vm = Wm, V1 = W1;
    double H[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double s = 0.;
            for (int a = 0; a < 4; a++) s += du[a][i] * bm[a][j];
            H[3 * i + j] = s / Wm * actf;
        }
    const SolidMat& M = P.m;
    double E1[9], deps[6], sold[6];
    double* sig = S.sig + 6 * e;
    double* sloc = S.sig_loc + 6 * e;
    if (P.su == 0) {
        double Em[9], T1[9], Hl[9];
        tet_frame(S, e, act, xm, Em);
        tet_frame(S, e, act, x1, E1);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) T1[3 * i + j] = Em[i] * H[j] + Em[3 + i] * H[3 + j] + Em[6 + i] * H[6 + j];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                Hl[3 * i + j] = T1[3 * i] * Em[j] + T1[3 * i + 1] * Em[3 + j] + T1[3 * i + 2] * Em[6 + j];
        voigt_sym(Hl, deps);
        for (int i = 0; i < 6; i++) sold[i] = sloc[i];
    } else {
        double A[9], B[9], Ai[9], dR[9], T[9], Sr[9];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                double w = 0.5 * (H[3 * i + j] - H[3 * j + i]);
                double I = i == j ? 1. : 0.;
                A[3 * i + j] = I - 0.5 * w;
                B[3 * i + j] = I + 0.5 * w;
            }
        inv3(A, Ai);
        matmul3(Ai, B, dR);
        if (M.type == 3) rotate_sv(M, dR, S.sv + P.nsv * e);
        tensor_of(sig, T);
        rotate_t(dR, T, Sr);
        sold[0] = Sr[0]; sold[1] = Sr[4]; sold[2] = Sr[8]; sold[3] = Sr[1]; sold[4] = Sr[5]; sold[5] = Sr[2];
        voigt_sym(H, deps);
    }
    double snew[6], sv1[MAXSVS], dener, dmd;
    double* sv = S.sv + P.nsv * e;
    double svz[4] = {0., 0., 0., 0.};   // nsv = 0: ElasticSolid, reads no state
    double clen = (M.x.fm && M.x.csrc == 1) ? pow(S.V0[e], 1. / 3.) : -1.;
    double F[9] = {1., 0., 0., 0., 1., 0., 0., 0., 1.};
    if (M.type == 2 && act) pt_defgrad<4>(S.gradX + 12 * e, x1, P.su == 0 ? E1 : nullptr, F);
    if constexpr (FO) { foam_point(M, S.tab, e, deps, sold, sv, dt, alpha, snew, sv1, dener); dmd = 0.; }
    else mat_update(M, S.tab, deps, sold, P.nsv ? sv : svz, dt, alpha, clen, snew, sv1, dener, dmd, F);
    if (!act) {
        for (int i = 0; i < 6; i++) snew[i] = sold[i];
    } else {
        for (int k = 0; k < P.nsv; k++) sv[k] = sv1[k];
    }
    bool fl = FO ? foam_delete(M, sv) : (P.nsv ? mat_delete(M, sv) : false);
    S.failed[e] = fl;
    S.edis[e] = S.edis[e] + Wm * dener * actf;
    if (M.x.fm) S.edmd[e] = S.edmd[e] + Wm * dmd * actf;
    double Sg[9], Ts[9];
    tensor_of(snew, Ts);
    if (P.su == 0) {
        for (int i = 0; i < 6; i++) sloc[i] = snew[i];
        rotate_t(E1, Ts, Sg);
    } else {
        for (int k = 0; k < 9; k++) Sg[k] = Ts[k];
    }
    if (act) {
        sig[0] = Sg[0]; sig[1] = Sg[4]; sig[2] = Sg[8]; sig[3] = Sg[1]; sig[4] = Sg[5]; sig[5] = Sg[2];
    }
    // element pressure: the shift dp of the stress used in the forces is p - p (zero)
    double p = (Sg[0] + Sg[4] + Sg[8]) / 3.;
    double dpo = S.dp[e];
    double dp = act ? p - p : dpo;
    double acc = 0.;
    for (int i = 0; i < 6; i++) {
        double w = i < 3 ? 1. : 0.;
        double sou = sold[i] + dpo * w, snu = snew[i] + dp * w;
        acc += 0.5 * (sou + snu) * deps[i];
    }
    double dW = Wm * acc * actf;
    S.dp[e] = dp;
    // bulk viscosity on the mean volumetric rate
    double rho = M.rho * S.V0[e] / V1;
    double ev = (H[0] + H[4] + H[8]);
    ev = (Wm * ev) / Vm / dt;
    double L = act ? tet_char_length(b1, W1, S.mfrac + 4 * e) : 1.;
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
    double Su[9];
    for (int k = 0; k < 9; k++) Su[k] = Sg[k] + ((k % 4 == 0) ? dp : 0.);
    double* fo = S.fe + 12 * e;
    for (int a = 0; a < 4; a++)
        for (int i = 0; i < 3; i++) {
            double f = Su[3 * i] * b1[a][0] + Su[3 * i + 1] * b1[a][1] + Su[3 * i + 2] * b1[a][2];
            fo[3 * a + i] = (f - q * b1[a][i]) * actf;
        }
    S.eint[e] = S.eint[e] + dW + dvd + 0.;
    if (act) S.V[e] = V1;
    S.active[e] = act && !fl;
}

// tet_dt: time step of element e on the current geometry (_PointSolid.stable_dt_current, Tet4).
// Notes:
//   L / c (sqrt(1 + b_lin^2) - b_lin), before the safety factor, with L of tet_char_length and c
//   the initial wave speed. A hyperelastic material scales it by sqrt(wave / hyper_wave). Eroded
//   or inverted elements give +inf.
// References:
//   tetpenta.py, _PointSolid.stable_dt_current (torch reference).
FEX_HD inline void tet_dt(const TetParams& P, const TetArrays& S, int e) {
    const int32_t* cn = S.conn + 4 * e;
    double x[4][3], b[4][3];
    for (int a = 0; a < 4; a++)
        for (int i = 0; i < 3; i++) x[a][i] = S.X0[3 * cn[a] + i] + S.u[3 * cn[a] + i];
    double W = tet_geom(x, b);
    double d = tet_char_length(b, W, S.mfrac + 4 * e) / P.cs * P.dtf;
    if (P.sb && W > 0) {
        double A[4][3], tv = 0., L = tet_char_length(b, W, S.mfrac + 4 * e);
        for (int a = 0; a < 4; a++)
            for (int i = 0; i < 3; i++) {
                A[a][i] = b[a][i] / sqrt(W * S.mfrac[4 * e + a]);
                tv += S.v[3 * cn[a] + i] * b[a][i];
            }
        const double ad = tv < 0. ? -tv / W : 0., kv = P.m.rho * S.V0[e] / W * L * (P.b_lin * P.cs + P.b_quad * P.b_quad * L * ad);
        d = sb::sb_one<double, 4>(A, sb_lam(P.m, S.sv + P.nsv * e, P.nsv, 1), P.m.G, P.m.rho, kv);
    }
    if (P.m.type == 2) d = d * sqrt(P.m.wave / hyper_wave(P.m, S.sv + P.nsv * e));
    S.dte[e] = (S.active[e] && W > 0) ? d : INFINITY;
}

}  // namespace fexv

#include "fex_solid_pt.h"
