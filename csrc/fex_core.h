// =======================================================================================
// fex_core.h: one explicit increment of a C3D8 mesh as three per-entity routines.
//
// Contents: the material table (MatSlot, Mats), the flat state (Arrays), the C3D8 helpers
// (shape_deriv, inv3, matmul3, polar_rotation, gradients), the material update (material),
// and the three routines of an increment: node_predict (one node), element (one element)
// and node_force (one node), plus the amplitude smooth_step. The increment is the one of
// crashproof/solver.py (Solver.step, the vectorised torch reference): C3D8 with 2x2x2 Gauss
// points and mean dilatation, Green-Naghdi or Hughes-Winget (Jaumann) material frames,
// linear and quadratic bulk viscosity, element deletion, and the materials isotropic
// elastic, J2 perfectly plastic, orthotropic elastic and ccf3d.
//
// Build and call: header only, written once for the host and the device (FEX_HD expands to
// __host__ __device__ under nvcc). It is included by fex_bind_common.h and compiled into
// two torch C++ extensions by crashproof/ext_build.py (torch.utils.cpp_extension.load, JIT,
// cached in $FEX_BUILD_DIR or ~/.cache/crashproof_build/{cpu,cuda}):
//   fex_cpu.cpp, fex_cpu_loops.cpp
//                 g++   -O3 -DFEX_HAVE_CCF3D -std=c++17 -fopenmp
//   fex_cuda.cpp, fex_cuda_k*.cu
//                 nvcc  -O3 -DFEX_HAVE_CCF3D -std=c++17 -arch=sm_80 -lineinfo
//                       (+ -fmad=false when the environment variable FEX_NOFMAD is set)
// FEX_HAVE_CCF3D includes ccf3d.cuh and enables the material type CCF; without it a CCF
// slot leaves the stress unchanged. All arithmetic is in fp64. Units: any consistent set
// (the coupons use N, mm, s, t/mm^3, MPa).
//
// Flat array conventions (all row-major, C-contiguous; ne elements, nn nodes, 8 points):
//   stress, le      (ne, 8, 6)  material-frame Voigt order 11, 22, 33, 12, 23, 31 (the VUMAT
//                               order), tensor shear for strains (eps_12, not gamma_12)
//   sdv             (ne, 8, NS) state variables per point, NS = 31; a material uses the first
//                               nsdv entries
//   Tj              (ne, 8, 9)  3x3 frame per point, row-major (Jaumann materials only)
//   Q               (ne, 9)     3x3 material orientation, row-major, columns = local axes
//   fe              (ne, 24)    element nodal forces, entry 3 a + i = node a, direction i
//   node_ptr        (nn + 1,)   CSR offsets into node_adj
//   node_adj        (8 ne,)     offsets 24 e + 3 a into fe of the (element e, local node a)
//                               pairs of each node, sorted by element index
// =======================================================================================
#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define FEX_HD __host__ __device__
#else
#define FEX_HD
#endif

// Storage and arithmetic types. The fp64 build uses double throughout. crashproof/fused.py
// (_variant_sources) generates the reduced-precision builds from these files: every
// `double` becomes `float` and every floating literal gets an f suffix, except on lines
// marked FEX_KEEP (and between FEX_KEEP_BEGIN / FEX_KEEP_END); FEX_REDUCED is defined, and
//   FEX_NODE_T  nodal state (X0, u, du, v, a, rf, fint, mass, pval, wk) and the arithmetic
//               of the two node routines
//   FEX_ACC_T   element state carried from increment to increment (stress, le, sdv, Tj)
//               and the energy accumulators eie, evd
// are set to float (precision 'fp32') or double (precision 'mixed': element arithmetic
// in fp32, accumulated state in fp64). The FEX_REDUCED branches below take the element
// coordinates relative to its first node, and do the ccf3d state accumulations (total
// strain, work) in FEX_ACC_T; they are not compiled in the fp64 build.
#ifndef FEX_NODE_T
#define FEX_NODE_T double   // FEX_KEEP
#endif
#ifndef FEX_ACC_T
#define FEX_ACC_T double    // FEX_KEEP
#endif

#ifdef FEX_HAVE_CCF3D
#include "ccf3d.cuh"
#endif

namespace fex {

constexpr int NS = 31;          // state variables per point (max over materials)
constexpr int MAXMAT = 8;       // material slots in Mats (8: batches of 4 coupons with own materials)

// Material type of a slot (MatSlot::type), the same codes as crashproof/fused.py:
//   ISO    isotropic linear elastic, hypoelastic increment (lam, mu)
//   J2     isotropic elastic, von Mises perfectly plastic, radial return (lam, mu, sy)
//   ORTHO  orthotropic linear elastic, hypoelastic increment (C)
//   CCF    ccf3d continuum damage model of a fibre-reinforced layer (ccf; FEX_HAVE_CCF3D)
enum MatType : int { ISO = 0, J2 = 1, ORTHO = 2, CCF = 3 };

// One material: type, frame and constants.
//   type  MatType code
//   gn    material frame: 1 Green-Naghdi (T = R(F) Q), 0 Hughes-Winget / Jaumann (Tj)
//   lam   first Lame constant [stress] (ISO, J2)
//   mu    shear modulus [stress] (ISO, J2)
//   sy    yield stress [stress] (J2)
//   C     6x6 stiffness [stress], row-major, VUMAT order 11, 22, 33, 12, 23, 31, acting on
//         engineering shear strains (ORTHO)
//   ccf   ccf3d constants and tables built by ccf3d_init (CCF; only with FEX_HAVE_CCF3D)
//   del_sdv  zero-based state variable of the point deletion flag (the point is deleted
//         when it is not positive), -1 for none: the deck's *Depvar, delete= (as in Abaqus,
//         a VUMAT point is deleted only when the deck names a deletion variable)
// Unused fields are zero. Filled on the host by make_mats (fex_bind_common.h).
struct MatSlot {
    int type;
    int gn;                     // 1: Green-Naghdi frame, 0: Jaumann
    int del_sdv;                // deletion flag state variable (zero-based), -1: no deletion
    double lam, mu, sy;
    double C[36];               // orthotropic, VUMAT order, engineering shear in the strain
#ifdef FEX_HAVE_CCF3D
    CCF3DProps ccf;
#endif
};

// Material table: MAXMAT slots, indexed by the element material index emat. Passed by
// reference on the host (fex_cpu.cpp) and held in __constant__ memory on the device
// (fex_cuda_mats.cuh; 26,016 bytes for 4 slots with FEX_HAVE_CCF3D, ~52 kB for 8, of the 64 kB available).
struct Mats {
    MatSlot m[MAXMAT];
};

// Pointers to the flat state of one model and the scalar settings of an increment. The
// tensors are owned by crashproof/fused.py (FusedSolver) and packed by make_arrays in a fixed
// order of 29. The struct is passed by value to the kernels. Shapes and meaning:
//   Nodes
//   X0        (nn, 3)   reference coordinates [length]                               in
//   u         (nn, 3)   displacement u(n) -> u(n+1) [length]                         in/out
//   du        (nn, 3)   displacement increment u(n+1) - u(n) [length]                out
//   v         (nn, 3)   velocity v(n-1/2) -> v(n+1/2) [length/time]                  in/out
//   a         (nn, 3)   acceleration a(n) -> a(n+1) [length/time^2]                  in/out
//   rf        (nn, 3)   reaction at prescribed dofs, 0 at free dofs [force]          in/out
//   fint      (nn, 3)   internal force [force]                                       out
//   mass      (nn,)     row-sum lumped mass, mass scaling included [mass]            in
//   pval      (nn, 3)   prescribed displacement at amplitude 1 [length]              in
//   presc     (nn, 3)   1 where the dof is prescribed                                in
//   wk        (nn,)     accumulated external work of the node (ALLWK) [energy]       in/out
//   node_ptr  (nn + 1,), node_adj (8 ne,): gather lists of fe (see the file header)  in
//   Elements
//   conn      (ne, 8)   zero-based node indices, Abaqus C3D8 node order              in
//   Q         (ne, 9)   material orientation (columns = local axes, reference frame) in
//   emat      (ne,)     material slot index                                          in
//   rho_s     (ne,)     density with the mass scaling factor [mass/length^3]         in
//   cd        (ne,)     dilatational wave speed with rho_s, for the bulk viscosity
//                       [length/time]                                                in
//   stress    (ne, 8, 6)  Cauchy stress in the material frame [stress]               in/out
//   le        (ne, 8, 6)  integrated corotational strain, tensor shear               in/out
//   sdv       (ne, 8, NS) state variables                                            in/out
//   Tj        (ne, 8, 9)  Jaumann frames T(n) -> T(n+1)                              in/out
//   ener      (ne, 8)   dissipated energy per unit reference volume (ALLPD density)
//                       [energy/length^3]                                            out
//   ipact     (ne, 8)   1 while the point is active                                  in/out
//   eact      (ne,)     1 while the element is active                                in/out
//   fe        (ne, 24)  element internal forces of this increment [force]            out
//   eie       (ne,)     accumulated internal energy (ALLIE) [energy]                 in/out
//   evd       (ne,)     accumulated bulk-viscosity dissipation (ALLVD) [energy]      in/out
//   detJ0     (ne, 8)   det J of the reference configuration [length^3]              in
//   Scalars
//   ne, nn    number of elements and nodes
//   b1, b2    linear and quadratic bulk viscosity coefficients (Abaqus defaults 0.06, 1.2)
//   del_any   1: delete an element when any point is inactive; 0: when all are
//   jdel      inversion threshold: delete when det J <= jdel det J0 at any point (0 default)
//   del_inv   1: the inversion rule is active
struct Arrays {
    // nodes
    const FEX_NODE_T* X0; FEX_NODE_T* u; FEX_NODE_T* du; FEX_NODE_T* v; FEX_NODE_T* a; FEX_NODE_T* rf;
    FEX_NODE_T* fint; const FEX_NODE_T* mass; const FEX_NODE_T* pval; const uint8_t* presc; FEX_NODE_T* wk;
    const int32_t* node_ptr; const int32_t* node_adj;
    // elements
    const int32_t* conn; const double* Q; const int32_t* emat; const double* rho_s; const double* cd;
    FEX_ACC_T* stress; FEX_ACC_T* le; FEX_ACC_T* sdv; FEX_ACC_T* Tj; double* ener;
    uint8_t* ipact; uint8_t* eact; double* fe; FEX_ACC_T* eie; FEX_ACC_T* evd;
    int ne, nn;
    double b1, b2;
    int del_any;
    const double* detJ0; double jdel; int del_inv;   // deletion of elements with an inverted point
    // plane search of ccf3d in a separate pass (CUDA build, fex_cuda.cpp advance; unused otherwise):
    //   srch       (ne, 8, 9) slots, see ccf3d_core
    //   srch_list  points 8 e + g to search in this increment (from the probe), srch_n their count
    //   sdone      (ne, 8) stamp of the increment whose search result the slot holds
    //   stamp      stamp of this increment (> 0)
    //   plist_prv  elements whose plane bound failed in the previous increment (probed in this
    //              one), pcnt_prv their count; plist_cur, pcnt_cur: the same, being collected
    double* srch = nullptr; int32_t* srch_list = nullptr; int32_t* srch_n = nullptr;
    int32_t* sdone = nullptr; int stamp = 0;
    const int32_t* plist_prv = nullptr; const int32_t* pcnt_prv = nullptr;
    int32_t* plist_cur = nullptr; int32_t* pcnt_cur = nullptr;
};

typedef double srch_t;   // element of Arrays::srch (float in the fp32 / mixed builds)

// ---------------------------------------------------------------------------------------
// shape_deriv: derivatives of the C3D8 shape function N_a at Gauss point g in the parent
// coordinates (xi, eta, zeta).
//
// Parameters:
//   g  Gauss point 0..7 of the 2x2x2 rule, coordinates +-1/sqrt(3), xi fastest, then eta,
//      then zeta (the order of hex8.shape_tables)
//   a  local node 0..7, Abaqus C3D8 order (corners (-1,-1,-1), (1,-1,-1), (1,1,-1), ...)
//   d  out, (3,): dN_a/dxi, dN_a/deta, dN_a/dzeta
// Notes:
//   N_a = (1 + xi_a xi)(1 + eta_a eta)(1 + zeta_a zeta) / 8 with the corner signs NX, NY, NZ.
// References:
//   T. J. R. Hughes, The Finite Element Method, Prentice-Hall, 1987, chapter 3 (trilinear
//   hexahedron).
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

// inv3: inverse of a 3x3 matrix by cofactors.
//
// Parameters:
//   A   (9,) row-major matrix
//   Ai  out, (9,) row-major inverse A^-1 = adj(A) / det A (no check of det A = 0)
// Returns:
//   det A
// Notes: each entry is a cofactor divided by the determinant.
// References: none (elementary algebra).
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

// matmul3: C = A B for row-major 3x3 matrices, each (9,). C must not alias A or B.
// Notes: C_ij = sum_k A_ik B_kj, summed in the order k = 0, 1, 2.
// References: none (elementary algebra).
FEX_HD inline void matmul3(const double* A, const double* B, double* C) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            C[3 * i + j] = A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j];
}

// polar_rotation: rotation R of the polar decomposition F = R U, by 8 fixed iterations of the
// scaled Newton method (the same iteration as hex8.polar_rotation).
//
// Parameters:
//   F  (9,) row-major deformation gradient, det F > 0
//   R  out, (9,) row-major rotation
// Notes:
//   R_0 = F, R_{k+1} = (gamma_k R_k + R_k^-T / gamma_k) / 2 with the determinant scaling
//   gamma_k = |det R_k|^(-1/3). The Newton iteration converges quadratically to the
//   orthogonal polar factor; the scaling reduces the number of iterations for large
//   stretches. The count is fixed (no convergence test), so every thread takes the same
//   path. Host build: for ||det R| - 1| < 1e-3 the binomial series of (1 + d)^(-1/3) to d^5 (remainder
//   0.11 d^6 < 2e-19), because glibc 2.17 evaluates pow next to one in multiple precision.
// References:
//   N. J. Higham, Computing the polar decomposition, with applications, SIAM J. Sci. Stat.
//   Comput. 7(4) (1986) 1160-1174, doi:10.1137/0907079.
FEX_HD inline void polar_rotation(const double* F, double* R) {
    double Ri[9], Rn[9];
    for (int i = 0; i < 9; i++) R[i] = F[i];
    for (int it = 0; it < 8; it++) {
        double det = inv3(R, Ri);
#ifndef __CUDA_ARCH__
        const double d = fabs(det) - 1.;
        double gam = fabs(d) < 1e-3 ? 1. - d * (1. / 3. - d * (2. / 9. - d * (14. / 81. - d * (35. / 243. - d * (91. / 729.)))))
                                    : pow(fabs(det), -1.0 / 3.0);
#else
        double gam = pow(fabs(det), -1.0 / 3.0);
#endif
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                Rn[3 * i + j] = 0.5 * (gam * R[3 * i + j] + Ri[3 * j + i] / gam);
        for (int i = 0; i < 9; i++) R[i] = Rn[i];
    }
}

// gradients: spatial derivatives of the shape functions and det J at one Gauss point.
//
// Parameters:
//   x     (8, 3) nodal coordinates of the element in the configuration of interest [length]
//   g     Gauss point 0..7
//   dNdx  out, (8, 3): dN_a/dx_i = sum_j dN_a/dxi_j (J^-1)_ji, J_ij = sum_a x_ai dN_a/dxi_j
// Returns:
//   det J [length^3]; the point's volume weight (the Gauss weights are 1)
// Notes: the Jacobian and its inverse by cofactors (inv3); no check of det J > 0.
// References:
//   T. J. R. Hughes, The Finite Element Method, Prentice-Hall, 1987, chapter 3 (isoparametric
//   elements); hex8.gradients (torch reference).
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

// ---------------------------------------------------------------------------------------
// material: stress update of one point in the corotational material frame (the VUMAT
// interface: strain increment in, stress and state out).
//
// Parameters:
//   M        material slot
//   de       (6,) strain increment, VUMAT order 11, 22, 33, 12, 23, 31, tensor shear
//   s0       (6,) Cauchy stress at the start of the increment, same order [stress]
//   sv       (NS,) state variables, updated in place:
//              J2   sv[0] equivalent plastic strain, sv[1] plastic work per unit volume
//              CCF  SDV 1-31 of the ccf3d VUMAT (see ccf3d.cuh)
//              ISO, ORTHO  unused
//   dt       time increment [time] (ccf3d viscous regularisation)
//   charlen  characteristic length [length] (ccf3d crack band; cbrt of the element volume)
//   s1       out, (6,) stress at the end of the increment [stress]
//   ener     out, dissipated energy per unit volume [energy/length^3]: sv[1] (J2), SDV 19
//            (ccf3d, total work minus recoverable energy), 0 otherwise
// Notes:
//   ISO, J2: trial stress s0 + 2 mu de + lam tr(de) I. J2 returns radially: with the
//   deviator s, the mean stress p and q = sqrt(3/2 s:s), if q > sy the deviator is scaled
//   by sy/q and the equivalent plastic strain grows by (q - sy)/(3 mu), the plastic work by
//   sy times that. ORTHO: s1 = s0 + C de_eng (engineering shear 2 de_12, ...). CCF: the
//   components are reordered to the ccf3d order 11, 22, 33, 12, 13, 23 with engineering
//   shear, ccf3d_vumat is called and the stress is mapped back. An unknown type keeps s0.
//   MT >= 0 fixes the type at compile time (M.type must equal it; element<MT, GN>), -1 reads M.type.
//   MODE, slot: plane-search mode of ccf3d (ccf3d_core, MODE 0, 1, 2; CCF only, other types
//   ignore them).
// Returns:
//   MODE 1, 2 (CCF): whether the point's plane bound failed; false otherwise
// References:
//   J. C. Simo, T. J. R. Hughes, Computational Inelasticity, Springer, 1998, chapter 3 (radial
//   return). ccf3d: the papers [M] and [P] listed at ccf3d_init (ccf3d.cuh).
template <int MT = -1, int MODE = 0>
FEX_HD inline bool material(const MatSlot& M, const double* de, const double* s0, FEX_ACC_T* sv, double dt,
                            double charlen, double* s1, double& ener, double* slot = nullptr) {
    const int type = MT >= 0 ? MT : M.type;
    if (type == ISO || type == J2) {
        double tr = de[0] + de[1] + de[2];
        double st[6];
        for (int i = 0; i < 6; i++) st[i] = s0[i] + 2. * M.mu * de[i];
        for (int i = 0; i < 3; i++) st[i] += M.lam * tr;
        if (type == ISO) {
            for (int i = 0; i < 6; i++) s1[i] = st[i];
            ener = 0.;
            return false;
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
        return false;
    }
    if (type == ORTHO) {
        double ee[6];
        for (int i = 0; i < 6; i++) ee[i] = de[i] * (i < 3 ? 1. : 2.);
        for (int i = 0; i < 6; i++) {
            double acc = s0[i];
            for (int j = 0; j < 6; j++) acc += M.C[6 * i + j] * ee[j];
            s1[i] = acc;
        }
        ener = 0.;
        return false;
    }
#ifdef FEX_HAVE_CCF3D
    if (type == CCF) {
        // solver (VUMAT) order 11,22,33,12,23,31 tensor shear -> ccfcore 11,22,33,12,13,23 engineering
        const int MAP[6] = {0, 1, 2, 3, 5, 4};
        double dec[6], s0c[6], s1c[6];
        for (int i = 0; i < 6; i++) {
            dec[i] = de[MAP[i]] * (i < 3 ? 1. : 2.);
            s0c[i] = s0[MAP[i]];
        }
        bool req = ccf3d_vumat<MODE>(M.ccf, dec, s0c, sv, dt, charlen, s1c, slot);
        if (MODE == 1) return req;
        for (int i = 0; i < 6; i++) s1[MAP[i]] = s1c[i];
        ener = sv[18];
        return req;
    }
#endif
    for (int i = 0; i < 6; i++) s1[i] = s0[i];
    ener = 0.;
    return false;
}

// ---------------------------------------------------------------------------------------
// node_predict: velocity, displacement increment and displacement of node n (first routine
// of an increment; one thread per node).
//
// Parameters:
//   A      state; reads presc, pval, a, u, v; writes v = v(n+1/2), du, u = u(n+1)
//   n      node index
//   dt     increment dt(n+1) = t(n+1) - t(n) [time]
//   dtavg  (dt(n+1) + dt(n)) / 2 [time]; dt(n) = 0 in the first increment
//   amp    amplitude at t(n+1) (smooth_step)
// Notes:
//   Central differences with half-step velocities:
//     free dof        v(n+1/2) = v(n-1/2) + dtavg a(n)
//     prescribed dof  v(n+1/2) = (amp pval - u(n)) / dt, so that u(n+1) = amp pval
//     u(n+1) = u(n) + dt v(n+1/2).
//   In the first increment v(1/2) = v(0) + dt a(0) / 2.
// References:
//   T. Belytschko, W. K. Liu, B. Moran, Nonlinear Finite Elements for Continua and Structures,
//   Wiley, 2000, chapter 6 (central difference method); solver.py, Solver.step (torch
//   reference).
FEX_HD inline void node_predict(const Arrays& A, int n, FEX_NODE_T dt, FEX_NODE_T dtavg, FEX_NODE_T amp) {
    for (int i = 0; i < 3; i++) {
        int d = 3 * n + i;
        FEX_NODE_T v = A.presc[d] ? (amp * A.pval[d] - A.u[d]) / dt : A.v[d] + dtavg * A.a[d];
        A.v[d] = v;
        A.du[d] = dt * v;
        A.u[d] += A.du[d];
    }
}

// node_force: internal force, acceleration, reaction and external work of node n (third
// routine of an increment, after element; one thread per node).
//
// Parameters:
//   A      state; reads fe, node_ptr, node_adj, presc, pval, mass, du, rf; writes fint,
//          a = a(n+1), rf, and adds to wk
//   n      node index
//   ampdd  second time derivative of the amplitude at t(n+1) [1/time^2]
// Notes:
//   Deterministic gather: fint is the sum of the element contributions fe[node_adj[k] + i],
//   k = node_ptr[n] .. node_ptr[n+1] - 1, always in the same order (increasing element
//   index), with no atomics, so the result does not depend on the thread schedule and the
//   CPU and GPU builds add in the same order. Then
//     free dof        a(n+1) = -fint / m,  rf = 0
//     prescribed dof  a(n+1) = abar = ampdd pval,  rf = fint + m abar
//   and the external work grows by the trapezoidal rule (rf(n) + rf(n+1)) / 2 . du; only
//   prescribed dofs contribute, as there are no applied loads.
// References:
//   As node_predict.
FEX_HD inline void node_force(const Arrays& A, int n, FEX_NODE_T ampdd) {
    // one pass over the node's entries for the three directions (each sum in the same order)
    FEX_NODE_T fs[3] = {0., 0., 0.};
    for (int k = A.node_ptr[n]; k < A.node_ptr[n + 1]; k++) {
        const double* fk = A.fe + A.node_adj[k];
        fs[0] += fk[0]; fs[1] += fk[1]; fs[2] += fk[2];
    }
    FEX_NODE_T wk = 0.;
    for (int i = 0; i < 3; i++) {
        int d = 3 * n + i;
        FEX_NODE_T f = fs[i];
        A.fint[d] = f;
        FEX_NODE_T acc, rf;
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
// element: strain increment, material update, deletion, energies and internal forces of
// element e (second routine of an increment, after node_predict; one thread per element).
//
// Parameters:
//   A   state; reads X0, u, du (of n+1), conn, Q, emat, rho_s, cd, detJ0; updates stress,
//       le, sdv, Tj, ener, ipact, eact, eie, evd; writes fe (zero for a deleted element)
//   MS  material table
//   e   element index
//   dt  increment [time]
// Notes:
//   An element already deleted (eact = 0) only zeroes fe: its stress, state and energies
//   are no longer updated. Otherwise, with x = X0 + u(n+1), the midpoint configuration
//   x_mid = x - du/2 and the 2x2x2 Gauss points g:
//   1. Strain increment (midpoint rule): G_g = d du / d x_mid at g, deps_g = sym(G_g).
//      Mean dilatation: the trace is replaced by the element mean
//        trbar = sum_g tr(G_g) detM_g / VM,   deps_g += (trbar - tr G_g) / 3 I,
//      with detM_g and VM = sum_g detM_g of x_mid.
//   2. Material frame T_g (columns = material axes in the current configuration):
//        Green-Naghdi (M.gn = 1): T = R(F) Q, F = dx/dX = (sum_a X_a (x) dN_a/dx)^-1 at g,
//          R from polar_rotation;
//        Hughes-Winget (M.gn = 0): T(n+1) = dR T(n), dR = (I - W/2)^-1 (I + W/2),
//          W = skew(G_g); T(n+1) is stored in Tj. dR is orthogonal and integrates the
//          spin of the Jaumann rate.
//      The material receives em = T^T deps T (Voigt, tensor shear), which is also added to le.
//   3. material() updates the stress and state of each point. A point is set inactive
//      (ipact = 0) when its deletion flag sdv[M.del_sdv] is not positive, only if the
//      material has a deletion variable (M.del_sdv >= 0, *Depvar, delete= in the deck).
//   4. Deletion. Rule 1 (del_any = 1): the element is deleted when any point is inactive,
//      as Abaqus/Explicit does for C3D8 with a VUMAT deletion variable (verified on a single
//      element in bending); del_any = 0 deletes when all points are inactive. Rule 2
//      (del_inv = 1): the element is deleted when det J_g <= jdel det J0_g at any point
//      (jdel = 0: an inverted point; a NaN det J also deletes). Rule 2 is not an Abaqus
//      feature: an inverted element makes the analysis invalid. The stress of inactive
//      points and deleted elements is set to zero.
//   5. Internal energy increment (trapezoidal, midpoint volume), added to eie:
//        dW = sum_g sum_k w_k (s_old + s_new)_k / 2 em_k detM_g,  w = (1, 1, 1, 2, 2, 2).
//   6. Bulk viscosity pressure (zero for a deleted element), with the current volume
//      VE = sum_g detE_g, the volume-integrated gradients b_a = sum_g dN_a/dx|_g detE_g
//      (exact for the trilinear element), L_e = VE / sqrt(2 sum_a |b_a|^2), edot = trbar / dt:
//        pbv = b1 rho_s cd L_e edot - rho_s (b2 L_e edot)^2   (second term only if edot < 0)
//      pbv is added to the diagonal of the Cauchy stress (tension positive), so it resists
//      the volume rate; the dissipation pbv trbar VM is added to evd.
//   7. Internal forces in the current configuration, sigma_g = T s_g T^T + pbv I,
//      p_g = tr(sigma_g)/3:
//        fe_a = sum_g [sigma_g dN_a/dx|_g - p_g dN_a/dx|_g + p_g bbar_a] detE_g,
//      bbar_a = b_a / VE: the deviatoric part is integrated at the points and the mean
//      stress with the element-mean gradient, the force counterpart of step 1.
//   The characteristic length passed to the material is cbrt(|VE|).
// References:
//   J. C. Nagtegaal, D. M. Parks, J. R. Rice, On numerically accurate finite element
//   solutions in the fully plastic range, Comput. Methods Appl. Mech. Eng. 4(2) (1974)
//   153-177, doi:10.1016/0045-7825(74)90032-2 (mean dilatation).
//   T. J. R. Hughes, Generalization of selective integration procedures to anisotropic and
//   nonlinear media, Int. J. Numer. Methods Eng. 15(9) (1980) 1413-1418,
//   doi:10.1002/nme.1620150914 (B-bar).
//   T. J. R. Hughes, J. Winget, Finite rotation effects in numerical integration of rate
//   constitutive equations arising in large-deformation analysis, Int. J. Numer. Methods
//   Eng. 15(12) (1980) 1862-1867, doi:10.1002/nme.1620151210 (dR, midpoint strain).
//   J. K. Dienes, On the analysis of rotation and stress rate in deforming bodies, Acta
//   Mech. 32 (1979) 217-232, doi:10.1007/BF01379008 (Green-Naghdi and Jaumann rates).
//   D. P. Flanagan, T. Belytschko, A uniform strain hexahedron and quadrilateral with
//   orthogonal hourglass control, Int. J. Numer. Methods Eng. 17(5) (1981) 679-706,
//   doi:10.1002/nme.1620170504 (b_a and the element length L_e).
//   J. von Neumann, R. D. Richtmyer, A method for the numerical calculation of
//   hydrodynamic shocks, J. Appl. Phys. 21(3) (1950) 232-237, doi:10.1063/1.1699639
//   (quadratic artificial viscosity).
//   Template arguments: MT >= 0 and GN >= 0 fix the material type and frame of the element at
//   compile time (the CUDA build launches one such kernel per material kind, fex_cuda_kind.cuh, so that
//   each kind gets its own register allocation); -1 (default) reads them from the material slot.
//   The arithmetic is the same either way.
//   MODE (CUDA build, ccf3d with the plane search in a separate pass, fex_cuda_ks.cu): 0 normal;
//   1 probe: the kinematics and the plane bound of each point only; the points whose bound
//   fails are appended to A.srch_list with their strain increment in A.srch, nothing else is
//   written; 2: as 0, with the search result of a point taken from A.srch when its stamp
//   A.sdone is this increment's (else searched here), and the element appended to
//   A.plist_cur when the bound of any of its points failed.
template <int MT = -1, int GN = -1, int MODE = 0>
FEX_HD inline void element(const Arrays& A, const Mats& MS, int e, double dt) {
    double* fe = A.fe + 24 * e;
    if (!A.eact[e]) {
        if (MODE != 1)
            for (int k = 0; k < 24; k++) fe[k] = 0.;
        return;
    }
    const MatSlot& M = MS.m[A.emat[e]];
    // reference, current (n+1) and midpoint coordinates, displacement increments (8 x 3)
    double X[24], x[24], xm[24], dd[24];
#ifdef FEX_REDUCED
    // coordinates relative to the first node of the element, differences taken in FEX_NODE_T:
    // the element arithmetic then resolves the element size, not the coupon size (all
    // quantities below are invariant under a translation)
    const int n0 = A.conn[8 * e];
    for (int a = 0; a < 8; a++) {
        int n = A.conn[8 * e + a];
        for (int i = 0; i < 3; i++) {
            X[3 * a + i] = A.X0[3 * n + i] - A.X0[3 * n0 + i];
            dd[3 * a + i] = A.du[3 * n + i];
            x[3 * a + i] = (A.X0[3 * n + i] - A.X0[3 * n0 + i]) + (A.u[3 * n + i] - A.u[3 * n0 + i]);
            xm[3 * a + i] = x[3 * a + i] - 0.5 * dd[3 * a + i];
        }
    }
#else
    for (int a = 0; a < 8; a++) {
        int n = A.conn[8 * e + a];
        for (int i = 0; i < 3; i++) {
            X[3 * a + i] = A.X0[3 * n + i];
            dd[3 * a + i] = A.du[3 * n + i];
            x[3 * a + i] = X[3 * a + i] + A.u[3 * n + i];
            xm[3 * a + i] = x[3 * a + i] - 0.5 * dd[3 * a + i];
        }
    }
#endif
    // dNe, detE: current configuration (forces, frame); dNm, detM: midpoint (strain)
    // (dNe is recomputed where needed instead of being kept for the 8 points: less local memory)
    double dNe[24], detE[8], dNm[24], detM[8];
    double VE = 0., VM = 0., trbar = 0.;
    double trg[8];
    double G[8][9];             // d du / d x_mid per point, row-major
    double dNbE[24];            // element-mean gradient, accumulated over the points in order
    for (int k = 0; k < 24; k++) dNbE[k] = 0.;
    for (int g = 0; g < 8; g++) {
        detE[g] = gradients(x, g, dNe);
        VE += detE[g];
        for (int k = 0; k < 24; k++) dNbE[k] += dNe[k] * detE[g];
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
    // element-mean gradient bbar_a = b_a / VE (current configuration)
    for (int k = 0; k < 24; k++) dNbE[k] /= VE;
    double Lc = cbrt(fabs(VE));   // characteristic length of the material
    const double* Qe = A.Q + 9 * e;
    double T[8][9];
    double dWn[8], dWz[8];      // energy terms of each point with the new stress and with zero stress
    bool anyreq = false;        // MODE 2: the plane bound of a point failed
    FEX_ACC_T* st = A.stress + 48 * e;
    for (int g = 0; g < 8; g++) {
        // strain increment with the mean-dilatation trace correction
        double eps[9];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) eps[3 * i + j] = 0.5 * (G[g][3 * i + j] + G[g][3 * j + i]);
        double corr = (trbar - trg[g]) / 3.;
        eps[0] += corr; eps[4] += corr; eps[8] += corr;
        double* Tg = T[g];
        if (GN >= 0 ? GN : M.gn) {
            // F = dx/dX; Finv = dX/dx = sum_a X_a (x) dN_a/dx
            double Finv[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, F[9], R[9];
            gradients(x, g, dNe);
            for (int a = 0; a < 8; a++)
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) Finv[3 * i + j] += X[3 * a + i] * dNe[3 * a + j];
            inv3(Finv, F);
            polar_rotation(F, R);
            matmul3(R, Qe, Tg);
        } else {
            // Hughes-Winget: dR = (I - W/2)^-1 (I + W/2), T(n+1) = dR T(n)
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
            FEX_ACC_T* Tj = A.Tj + 72 * e + 9 * g;
#ifdef FEX_REDUCED
            double Tn[9];
            for (int k = 0; k < 9; k++) Tn[k] = Tj[k];
            matmul3(dR, Tn, Tg);
#else
            matmul3(dR, Tj, Tg);
#endif
            if (MODE != 1)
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
        double em[6], sold[6];
        em[0] = m[0]; em[1] = m[4]; em[2] = m[8];
        em[3] = m[1]; em[4] = m[5]; em[5] = m[2];
        double s1[6], en;
        for (int k = 0; k < 6; k++) sold[k] = st[6 * g + k];
        FEX_ACC_T* sv = A.sdv + (size_t)NS * (8 * e + g);
        const int pt = 8 * e + g;
        double* slot = (MODE == 1 || (MODE == 2 && A.sdone[pt] == A.stamp)) ? A.srch + 9 * pt : nullptr;
        bool req = material<MT, MODE>(M, em, sold, sv, dt, Lc, s1, en, slot);
        if (MODE == 1) {
#ifdef __CUDA_ARCH__
            if (req) A.srch_list[atomicAdd(A.srch_n, 1)] = pt;
#endif
            continue;
        }
        anyreq = anyreq || req;
        double an = 0., az = 0.;
        for (int k = 0; k < 6; k++) {
            FEX_ACC_T sn = s1[k], s0 = 0.;   // the stored new stress, and the zero of a deleted point
            st[6 * g + k] = sn;
            A.le[48 * e + 6 * g + k] += em[k];
            an += (k < 3 ? 1. : 2.) * 0.5 * (sold[k] + sn) * em[k];
            az += (k < 3 ? 1. : 2.) * 0.5 * (sold[k] + s0) * em[k];
        }
        dWn[g] = an; dWz[g] = az;
        A.ener[8 * e + g] = en;
        if (M.del_sdv >= 0 && !(sv[M.del_sdv] > 0.)) A.ipact[8 * e + g] = 0;
    }
    if (MODE == 1) return;
#ifdef __CUDA_ARCH__
    if (MODE == 2 && anyreq) A.plist_cur[atomicAdd(A.pcnt_cur, 1)] = e;
#endif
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
    for (int g = 0; g < 8; g++) dW += ((A.ipact[8 * e + g] && ea) ? dWn[g] : dWz[g]) * detM[g];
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
    // internal forces: deviatoric part at the points, mean stress with the mean gradient
    double f[24];
    for (int k = 0; k < 24; k++) f[k] = 0.;
    for (int g = 0; g < 8; g++) {
        const FEX_ACC_T* s = st + 6 * g;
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
        gradients(x, g, dNe);
        const double* dn = dNe;
        for (int a = 0; a < 8; a++)
            for (int i = 0; i < 3; i++)
                f[3 * a + i] += (sg[3 * i] * dn[3 * a] + sg[3 * i + 1] * dn[3 * a + 1] + sg[3 * i + 2] * dn[3 * a + 2]
                                 - pm * dn[3 * a + i] + pm * dNbE[3 * a + i]) * detE[g];
    }
    for (int k = 0; k < 24; k++) fe[k] = f[k];
}

// smooth_step: Abaqus SMOOTH STEP amplitude from (0, 0) to (T, 1), as solver.smooth_step.
//
// Parameters:
//   t      time [time]
//   T      ramp time T_amp [time], > 0
//   amp    out, amplitude a(t)
//   ampdd  out, second derivative d2a/dt2 [1/time^2]
// Notes:
//   With s = t/T in [0, 1]: a = s^3 (10 - 15 s + 6 s^2), a fifth-degree polynomial with zero
//   first and second derivatives at both ends; a = 0 before and 1 after the ramp.
// References:
//   Abaqus Analysis User's Guide, "Amplitude curves" (SMOOTH STEP); solver.smooth_step.
// FEX_KEEP_BEGIN (host side, fp64 in every build)
FEX_HD inline void smooth_step(double t, double T, double& amp, double& ampdd) {
    double s = t / T;
    if (s <= 0.) { amp = 0.; ampdd = 0.; return; }
    if (s >= 1.) { amp = 1.; ampdd = 0.; return; }
    amp = s * s * s * (10. - 15. * s + 6. * s * s);
    ampdd = (60. * s - 180. * s * s + 120. * s * s * s) / (T * T);
}
// FEX_KEEP_END

}  // namespace fex
