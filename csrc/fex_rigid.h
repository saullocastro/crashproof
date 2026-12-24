// =======================================================================================
// fex_rigid.h: rigid bodies of the general explicit solver (crashproof/explicit/rigid.py,
// RigidBody) as device code shared by the CPU (fex_rigid_cpu.cpp) and CUDA (fex_rigid_cuda.cpp)
// builds: the per-body 3x3 algebra of the velocity and acceleration updates and the per-node
// updates of the master and slave nodes, for all bodies of a model at once, without host
// synchronisation. The time increment comes from device memory (dtv), so the calls can be
// captured in a CUDA graph.
//
// Formulas as in RigidBody.update_velocity / update_acceleration / reactions (see its
// docstring): angular momentum about the centre, energy-momentum rotation increment by
// fixed-point iteration (same convergence test, 60 iterations), Rodrigues exponential,
// re-orthonormalisation of the new orientation (polar factor by Newton iteration in place of
// the SVD: equal to round-off), chord velocities of the slaves, inertia solves with
// I_g^{-1} = R diag(1/J_p) R^T. Non-convergence of the rotation increment sets err[b] = 1
// (read back by the Python side when it synchronises anyway).
//
// Host code (FEX_HD = __host__ __device__ under nvcc) only uses plain C arithmetic.
// =======================================================================================
#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define FEX_HD __host__ __device__
#else
#define FEX_HD
#endif

namespace fexr {

// Settings of a body: flags bits
//   0..5  prescribed dof k of the master (k = 0..5)
constexpr int MAXIT = 60;

struct RigidArrays {
    int nb;                  // number of bodies
    const int32_t* nptr;     // (nb + 1) start of each body in nodes
    const int32_t* nodes;    // body nodes, master first
    const double* rho;       // (rows of nodes, 3) body coordinates of the slaves (master row unused)
    const int32_t* flags;    // (nb) prescribed dofs of the master (bits 0..5)
    const double* M;         // (nb) mass
    const double* Jp;        // (nb, 3) principal moments
    double* R;               // (nb, 9) orientation, row-major, columns = principal axes
    double* Rold;            // (nb, 9) orientation before the last velocity update
    double* pi;              // (nb, 3) angular momentum about the centre (global), half step
    double* V;               // (nb, 3) master velocity of the increment
    double* w;               // (nb, 3) angular velocity (global), half step
    double* F;               // (nb, 3) sum of the forces
    double* Mc;              // (nb, 3) moment about the centre
    double* A;               // (nb, 3) acceleration
    double* wdot;            // (nb, 3) angular acceleration
    double* rf;              // (nb, 3) reaction force
    double* rm;              // (nb, 3) reaction moment
    double* ke;              // (nb) kinetic energy, full step
    int32_t* err;            // (nb) 1: rotation increment not converged
};

struct NodeArrays {
    const double* X0;
    const double* u;
    double* v;
    double* w;
    const double* fext;
    const double* fcont;
    const double* fint;
    const double* fadd;
    const double* mext;
    const double* mcont;
    const double* mint;
    const bool* rot;
    double* a;               // accelerations (update_acceleration)
    double* wd;
    const double* acc;       // (nn, 6) prescribed accelerations, or null (all zero)
    double* rfs;             // solver reactions (reactions)
    double* rms;
};

// ---------------------------------------------------------------------------------------
// small 3x3 algebra (row-major)
// mv: matrix-vector product y = A x (A row-major, (9,)).
// Notes: y must not alias x.
// References: none (elementary algebra).
FEX_HD inline void mv(const double* A, const double* x, double* y) {
    for (int i = 0; i < 3; i++) y[i] = A[3 * i] * x[0] + A[3 * i + 1] * x[1] + A[3 * i + 2] * x[2];
}
// mtv: product with the transpose, y = A^T x (A row-major, (9,)).
// Notes: y must not alias x.
// References: none (elementary algebra).
FEX_HD inline void mtv(const double* A, const double* x, double* y) {
    for (int i = 0; i < 3; i++) y[i] = A[i] * x[0] + A[3 + i] * x[1] + A[6 + i] * x[2];
}
// mm: matrix product C = A B (row-major, (9,)).
// Notes: C must not alias A or B.
// References: none (elementary algebra).
FEX_HD inline void mm(const double* A, const double* B, double* C) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            C[3 * i + j] = A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j];
}
// cross: vector product c = a x b.
// Notes: c must not alias a or b.
// References: none (elementary algebra).
FEX_HD inline void cross(const double* a, const double* b, double* c) {
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}
// inv3: inverse B of a 3x3 matrix A by the adjugate; returns the determinant.
// Notes: B = adj(A) / det A, without a check of det A = 0.
// References: none (elementary algebra).
FEX_HD inline double inv3(const double* A, double* B) {
    double c00 = A[4] * A[8] - A[5] * A[7], c01 = A[5] * A[6] - A[3] * A[8], c02 = A[3] * A[7] - A[4] * A[6];
    double det = A[0] * c00 + A[1] * c01 + A[2] * c02;
    double id = 1. / det;
    B[0] = c00 * id; B[1] = (A[2] * A[7] - A[1] * A[8]) * id; B[2] = (A[1] * A[5] - A[2] * A[4]) * id;
    B[3] = c01 * id; B[4] = (A[0] * A[8] - A[2] * A[6]) * id; B[5] = (A[2] * A[3] - A[0] * A[5]) * id;
    B[6] = c02 * id; B[7] = (A[1] * A[6] - A[0] * A[7]) * id; B[8] = (A[0] * A[4] - A[1] * A[3]) * id;
    return det;
}
// expso3: rotation matrix E = exp(hat(th)) of a rotation vector.
// Parameters:
//   th  (3,) rotation vector [rad]
//   E   out, (9,) row-major rotation matrix
// Notes:
//   Rodrigues formula E = I + (sin phi / phi) K + ((1 - cos phi) / phi^2) K^2 with K = hat(th)
//   and phi = |th|; the Taylor series of the two coefficients for phi^2 < 1e-8.
// References:
//   rigid.py, expso3 (torch reference).
FEX_HD inline void expso3(const double* th, double* E) {
    double phi2 = th[0] * th[0] + th[1] * th[1] + th[2] * th[2];
    double c1, c2;
    if (phi2 < 1e-8) {
        c1 = 1. - phi2 / 6. + phi2 * phi2 / 120.;
        c2 = 0.5 - phi2 / 24. + phi2 * phi2 / 720.;
    } else {
        double phi = sqrt(phi2);
        c1 = sin(phi) / phi;
        c2 = (1. - cos(phi)) / phi2;
    }
    double K[9] = {0., -th[2], th[1], th[2], 0., -th[0], -th[1], th[0], 0.};
    double K2[9];
    mm(K, K, K2);
    for (int i = 0; i < 9; i++) E[i] = c1 * K[i] + c2 * K2[i];
    E[0] += 1.; E[4] += 1.; E[8] += 1.;
}
// inertia: inertia tensor about the centre in global axes, or its inverse.
// Parameters:
//   R   (9,) orientation, columns = principal axes
//   Jp  (3,) principal moments [mass length^2]
//   s   1: the tensor; -1: its inverse
//   I   out, (9,) row-major
// Notes: I = R diag(Jp) R^T; the inverse has 1/Jp in place of Jp.
// References:
//   rigid.py, RigidBody.update_acceleration (torch reference).
FEX_HD inline void inertia(const double* R, const double* Jp, int s, double* I) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double x = 0.;
            for (int k = 0; k < 3; k++) x += R[3 * i + k] * (s > 0 ? Jp[k] : 1. / Jp[k]) * R[3 * j + k];
            I[3 * i + j] = x;
        }
}

// ---------------------------------------------------------------------------------------
// rigid_velocity_body: RigidBody.update_velocity of body b (3x3 part): pi, V, the rotation
// increment, w, R (Rold keeps the previous orientation); writes the master w.
//   dt, dtavg  increment and (dt^n + dt^{n-1}) / 2
// Notes:
//   pi(n+1/2) = pi(n-1/2) + dtavg Mc(n). With the body momentum Pa = R^T pi the rotation
//   increment th (body axes) solves th = dt/2 Jp^-1 (Pa + exp(-hat(th)) Pa) by fixed-point
//   iteration; without moments this keeps the momentum and the kinetic energy. Then
//   R(n+1) = R(n) exp(hat(th)) and w = R(n) th / dt.
//   Prescribed rotations replace their components of w; the momentum follows from the same
//   equation solved for Pa: (I + exp(-hat(th))) Pa = (2 / dt) Jp th.
//   err[b] = 1 if the iteration has not converged after MAXIT iterations.
// References:
//   J. C. Simo, K. K. Wong, Unconditionally stable algorithms for rigid body dynamics that
//   exactly preserve energy and momentum, Int. J. Numer. Methods Eng. 31(1) (1991) 19-52,
//   doi:10.1002/nme.1620310103.
//   N. J. Higham, Computing the polar decomposition, with applications, SIAM J. Sci. Stat.
//   Comput. 7(4) (1986) 1160-1174, doi:10.1137/0907079 (Newton iteration of the polar factor).
//   rigid.py, RigidBody.update_velocity (torch reference).
FEX_HD inline void rigid_velocity_body(const RigidArrays& B, const NodeArrays& N, int b, double dt, double dtavg) {
    int m = B.nodes[B.nptr[b]];
    int fl = B.flags[b];
    const double* Jp = B.Jp + 3 * b;
    double* R = B.R + 9 * b;
    double* pi = B.pi + 3 * b;
    for (int i = 0; i < 3; i++) {
        pi[i] = pi[i] + dtavg * B.Mc[3 * b + i];
        B.V[3 * b + i] = N.v[3 * m + i];
    }
    bool pr[3] = {(fl >> 3 & 1) != 0, (fl >> 4 & 1) != 0, (fl >> 5 & 1) != 0};
    bool prall = pr[0] && pr[1] && pr[2], prany = pr[0] || pr[1] || pr[2];
    double th[3];
    if (prall) {
        double t[3];
        mtv(R, N.w + 3 * m, t);
        for (int i = 0; i < 3; i++) th[i] = dt * t[i];
    } else {
        double Pa[3];
        mtv(R, pi, Pa);
        for (int i = 0; i < 3; i++) th[i] = dt * Pa[i] / Jp[i];
        bool conv = false;
        for (int it = 0; it < MAXIT; it++) {
            double mth[3] = {-th[0], -th[1], -th[2]}, E[9], EP[3], thn[3];
            expso3(mth, E);
            mv(E, Pa, EP);
            double d = 0., tm = 0.;
            for (int i = 0; i < 3; i++) {
                thn[i] = 0.5 * dt * (Pa[i] + EP[i]) / Jp[i];
                d = fmax(d, fabs(thn[i] - th[i]));
            }
            for (int i = 0; i < 3; i++) {
                th[i] = thn[i];
                tm = fmax(tm, fabs(th[i]));
            }
            if (d <= 1e-15 * tm + 1e-300) {
                conv = true;
                break;
            }
        }
        if (!conv) B.err[b] = 1;
        if (prany) {
            double Rth[3], wg[3], t[3];
            mv(R, th, Rth);
            for (int i = 0; i < 3; i++) wg[i] = pr[i] ? N.w[3 * m + i] : Rth[i] / dt;
            mtv(R, wg, t);
            for (int i = 0; i < 3; i++) th[i] = dt * t[i];
        }
    }
    if (prany) {
        double mth[3] = {-th[0], -th[1], -th[2]}, L[9], Li[9], rhs[3], Pa[3];
        expso3(mth, L);
        L[0] += 1.; L[4] += 1.; L[8] += 1.;
        inv3(L, Li);
        for (int i = 0; i < 3; i++) rhs[i] = (2. / dt) * Jp[i] * th[i];
        mv(Li, rhs, Pa);
        mv(R, Pa, pi);
    }
    double Rth[3], E[9], Rn[9];
    mv(R, th, Rth);
    for (int i = 0; i < 3; i++) {
        B.w[3 * b + i] = Rth[i] / dt;
        N.w[3 * m + i] = Rth[i] / dt;
    }
    expso3(th, E);
    mm(R, E, Rn);
    // re-orthonormalise (round-off only): polar factor, X <- (X + X^{-T}) / 2
    for (int it = 0; it < 3; it++) {
        double Xi[9];
        inv3(Rn, Xi);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) Rn[3 * i + j] = 0.5 * (Rn[3 * i + j] + Xi[3 * j + i]);
    }
    for (int i = 0; i < 9; i++) {
        B.Rold[9 * b + i] = R[i];
        R[i] = Rn[i];
    }
}

// rigid_velocity_node: velocity of row k (> nptr[b]) of body b: chord velocity of a slave
// Notes:
//   v = V + (R(n+1) - R(n)) rho / dt, the chord of the arc of the increment, so that the
//   distance to the master is kept exactly; w of the body at nodes with rotations, else 0.
// References:
//   rigid.py, RigidBody.update_velocity (torch reference).
FEX_HD inline void rigid_velocity_node(const RigidArrays& B, const NodeArrays& N, int b, int k, double dt) {
    int s = B.nodes[k];
    const double* Rn = B.R + 9 * b;
    const double* Ro = B.Rold + 9 * b;
    const double* rho = B.rho + 3 * k;
    for (int i = 0; i < 3; i++) {
        double ds = (Rn[3 * i] - Ro[3 * i]) * rho[0] + (Rn[3 * i + 1] - Ro[3 * i + 1]) * rho[1]
                    + (Rn[3 * i + 2] - Ro[3 * i + 2]) * rho[2];
        N.v[3 * s + i] = B.V[3 * b + i] + ds / dt;
        N.w[3 * s + i] = N.rot[s] ? B.w[3 * b + i] : 0.;
    }
}

// rigid_force_terms: force and moment terms of row k of body b (summed into F and Mc):
// f = fext + fcont - fint + fadd, r x f, and the nodal moment at nodes with rotations
// Parameters:
//   B, N   body and solver arrays
//   b, k   body and row of the node in nodes
//   f      out, (3,) nodal force [force]
//   rf     out, (3,) its moment about the master [force length]
//   mo     out, (3,) nodal moment [force length]
// Notes:
//   F = sum f and Mc = sum (r x f + mo), r = x - x_master in the current geometry; the sums are
//   done by the caller.
// References:
//   rigid.py, RigidBody.update_acceleration (torch reference).
FEX_HD inline void rigid_force_terms(const RigidArrays& B, const NodeArrays& N, int b, int k, double* f, double* rf,
                                     double* mo) {
    int n = B.nodes[k], m = B.nodes[B.nptr[b]];
    double r[3];
    for (int i = 0; i < 3; i++) {
        f[i] = N.fext[3 * n + i] + N.fcont[3 * n + i] - N.fint[3 * n + i] + N.fadd[3 * n + i];
        r[i] = (N.X0[3 * n + i] + N.u[3 * n + i]) - (N.X0[3 * m + i] + N.u[3 * m + i]);
        double mi = N.mext[3 * n + i] + N.mcont[3 * n + i] - N.mint[3 * n + i];
        mo[i] = N.rot[n] ? mi : 0.;
    }
    cross(r, f, rf);
}

// rigid_acceleration_body: RigidBody.update_acceleration of body b (3x3 part) after F, Mc:
// accelerations, reactions, kinetic energy; writes the master a, wd.
// Notes:
//   A = F / M and I_g wdot = Mc - w x I_g w. A prescribed dof takes its prescribed acceleration,
//   and the reactions are rf = M A - F, rm = I_g wdot + w1 x I_g w1 - Mc with
//   w1 = w + dt/2 wdot. The kinetic energy is taken at the full step: M |V + dt/2 A|^2 / 2 plus
//   P . Jp^-1 P / 2 with P = R^T (pi + dt/2 Mc), or w1 . I_g w1 / 2 with prescribed rotations.
// References:
//   rigid.py, RigidBody.update_acceleration (torch reference).
FEX_HD inline void rigid_acceleration_body(const RigidArrays& B, const NodeArrays& N, int b, double dt) {
    int m = B.nodes[B.nptr[b]];
    int fl = B.flags[b];
    const double* Jp = B.Jp + 3 * b;
    const double* R = B.R + 9 * b;
    const double* w = B.w + 3 * b;
    const double* F = B.F + 3 * b;
    const double* Mc = B.Mc + 3 * b;
    double M = B.M[b];
    double Ig[9], Igi[9], Igw[3], g[3], rhs[3], A[3], wdot[3];
    inertia(R, Jp, 1, Ig);
    inertia(R, Jp, -1, Igi);
    mv(Ig, w, Igw);
    cross(w, Igw, g);
    for (int i = 0; i < 3; i++) {
        rhs[i] = Mc[i] - g[i];
        A[i] = F[i] / M;
    }
    mv(Igi, rhs, wdot);
    double rf[3] = {0., 0., 0.}, rm[3] = {0., 0., 0.};
    bool rotp = (fl >> 3 & 7) != 0;
    if (fl & 63) {
        for (int i = 0; i < 3; i++)
            if (fl >> i & 1) {
                A[i] = N.acc ? N.acc[6 * m + i] : 0.;
                rf[i] = M * A[i] - F[i];
            }
        if (rotp) {
            for (int i = 0; i < 3; i++)
                if (fl >> (3 + i) & 1) wdot[i] = N.acc ? N.acc[6 * m + 3 + i] : 0.;
            double w1[3], Iw1[3], c[3], Iwd[3];
            for (int i = 0; i < 3; i++) w1[i] = w[i] + 0.5 * dt * wdot[i];
            mv(Ig, wdot, Iwd);
            mv(Ig, w1, Iw1);
            cross(w1, Iw1, c);
            for (int i = 0; i < 3; i++)
                if (fl >> (3 + i) & 1) rm[i] = Iwd[i] + c[i] - Mc[i];
        }
    }
    double V1[3], erot = 0., e1 = 0.;
    for (int i = 0; i < 3; i++) {
        B.A[3 * b + i] = A[i];
        B.wdot[3 * b + i] = wdot[i];
        B.rf[3 * b + i] = rf[i];
        B.rm[3 * b + i] = rm[i];
        N.a[3 * m + i] = A[i];
        N.wd[3 * m + i] = wdot[i];
        V1[i] = B.V[3 * b + i] + 0.5 * dt * A[i];
        e1 += V1[i] * V1[i];
    }
    if (rotp) {
        double w1[3], Iw1[3];
        for (int i = 0; i < 3; i++) w1[i] = w[i] + 0.5 * dt * wdot[i];
        mv(Ig, w1, Iw1);
        erot = 0.5 * (w1[0] * Iw1[0] + w1[1] * Iw1[1] + w1[2] * Iw1[2]);
    } else {
        double q[3], P[3];
        for (int i = 0; i < 3; i++) q[i] = B.pi[3 * b + i] + 0.5 * dt * Mc[i];
        mtv(R, q, P);
        erot = 0.5 * (P[0] * (P[0] / Jp[0]) + P[1] * (P[1] / Jp[1]) + P[2] * (P[2] / Jp[2]));
    }
    B.ke[b] = 0.5 * M * e1 + erot;
}

// rigid_acceleration_node: acceleration of the slave in row k of body b (current offsets)
// Notes:
//   a = A + wdot x r + w x (w x r), r = x - x_master; wdot of the body at nodes with rotations,
//   else 0.
// References:
//   rigid.py, RigidBody.update_acceleration (torch reference).
FEX_HD inline void rigid_acceleration_node(const RigidArrays& B, const NodeArrays& N, int b, int k) {
    int s = B.nodes[k], m = B.nodes[B.nptr[b]];
    const double* A = B.A + 3 * b;
    const double* wd = B.wdot + 3 * b;
    const double* w = B.w + 3 * b;
    double r[3], c1[3], c2[3], c3[3];
    for (int i = 0; i < 3; i++) r[i] = (N.X0[3 * s + i] + N.u[3 * s + i]) - (N.X0[3 * m + i] + N.u[3 * m + i]);
    cross(wd, r, c1);
    cross(w, r, c2);
    cross(w, c2, c3);
    for (int i = 0; i < 3; i++) {
        N.a[3 * s + i] = A[i] + c1[i] + c3[i];
        N.wd[3 * s + i] = N.rot[s] ? wd[i] : 0.;
    }
}

// rigid_reaction_node: RigidBody.reactions for row k of body b
// Notes:
//   The master gets the reaction rf, rm of the whole body, the slaves get zero.
// References:
//   rigid.py, RigidBody.reactions (torch reference).
FEX_HD inline void rigid_reaction_node(const RigidArrays& B, const NodeArrays& N, int b, int k) {
    int n = B.nodes[k];
    bool master = k == B.nptr[b];
    for (int i = 0; i < 3; i++) {
        N.rfs[3 * n + i] = master ? B.rf[3 * b + i] : 0.;
        N.rms[3 * n + i] = master ? B.rm[3 * b + i] : 0.;
    }
}

}  // namespace fexr
