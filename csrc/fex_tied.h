// =======================================================================================
// fex_tied.h: kinematic tied interface of the general explicit solver
// (crashproof/explicit/tied.py, TiedType2 without rupture; OpenRadioss /INTER/TYPE2) as
// device code shared by the CPU (fex_rigid_cpu.cpp) and CUDA (fex_rigid_cuda.cpp) builds of
// the rigid extension. The per-increment updates of one interface run without host
// synchronisation; the time increment comes from device memory (dtv), so the calls can be
// captured in a CUDA graph.
//
// Formulas as in TiedType2.update_velocity / update_acceleration / reactions (see its
// docstring), in the same order of operations:
//   tie_velocity_node  (one secondary node i)  v_s = sum_j H_j v_j (+ Rodrigues offset term),
//                      w_s = wbar (with rotations)
//   tie_force_node     (one secondary node i)  net force fs, moment ms + d x fs, offset d,
//                      inertia term Is + |d|^2 ms, normal/tangential parts of fs (output)
//   tie_main_node      (one main node q)  Fm, Mm and the inertia increment summed over the
//                      CSR list of its (secondary, corner) entries in increasing flat index
//                      k = K i + j (the order of index_add_ in the torch class), then a, Ir, wd
//                      of the main node
//   tie_accel_node     (one secondary node i)  interpolated a (+ wdbar x d) and wd
//   tie_reaction_node  (one main node q)  rf -= Fm, rm -= Mm at prescribed dofs
// The interface sums (total force, the normal and tangential sums of /TH/INTER) are summed
// over the secondary nodes in a fixed order by the callers (CPU loop, CUDA block reduction).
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

namespace fext {

struct TieArrays {
    int ns;                  // secondary nodes
    int nq;                  // main nodes (distinct nodes of the segments, increasing)
    int K;                   // width of the rows of seg, H, H2 and rmask: 4, more for a tie that averages over the secondary faces
    int rotc;                // 1: rotational coupling (standard formulation, main rotations); 2: the
                             // same offsets, but the secondary rotations stay free (free_rotation)
    const int32_t* sec;      // (ns) secondary nodes
    const int32_t* seg;      // (ns, K) main nodes
    const int32_t* len;      // (ns) used places of each row, the first ones (null: all K)
    const int32_t* face;     // (ns, 4) segment that gives the normal
    const double* H;         // (ns, K) shape functions (force, velocity)
    const double* H2;        // (ns, K) shape functions of the mass transfer (clipped, or |H|)
    const double* rmask;     // (ns, K) 1 at main nodes with rotations and H != 0 (rotc)
    const double* ms;        // (ns) secondary masses
    const double* Is;        // (ns) secondary rotary inertias
    const int32_t* mn;       // (nq) main nodes
    const int32_t* qptr;     // (nq + 1) start of each main node in qent
    const int32_t* qent;     // flat entries k = K i + j of each main node, increasing
    const double* Ir_base;   // (nn) rotary inertia without the tie (rotc)
    double* fsec;            // (ns, 3) net force of the secondary nodes (tied part)
    double* msec;            // (ns, 3) net moment of the secondary nodes
    double* dsec;            // (ns, 3) offsets (current geometry; work array)
    double* mom;             // (ns, 3) ms + d x fs (work array)
    double* Ins;             // (ns) Is + |d|^2 ms (work array)
    double* fnft;            // (ns, 6) normal and tangential parts of fs (work array)
    double* Fm;              // (nn, 3) transferred forces at the main nodes
    double* Mm;              // (nn, 3) transferred moments at the main nodes
    double* sums;            // (9) force sum, normal sum, tangential sum
    double* impulse;         // (6) time integral of the normal and tangential sums
    const double* mass;      // (nn) solver masses (main nodes include the secondary masses)
    double* Ir;              // (nn) solver rotary inertias (main-node values updated)
    const bool* presc;       // (nn, 6) prescribed dofs
    const double* arm;       // (ns, 3) part of the offset that turns with the secondary node (null: none)
    double* Iadd;            // (nn) inertia increment at the main nodes from this tie (rotc)
    const double* Mprev;     // (nn, 3) moments from the ties before this one, null: none
    const double* Iprev;     // (nn) inertia increments from the ties before this one, null: none
    const double* Fup;       // (nn, 3) forces, moments and (nn) inertias that ties hanging on the
    const double* Mup;       // secondary nodes of this one (chains) moved to them, null: none
    const double* Iup;
};

struct TieNodes {
    const double* X0;
    const double* u;
    double* v;
    double* w;
    const double* fext;
    const double* fcont;
    const double* fint;
    const double* mext;
    const double* mcont;
    const double* mint;
    const bool* rot;
    double* a;
    double* wd;
    double* rfs;
    double* rms;
};

// tcross: vector product c = a x b.
// Notes: c must not alias a or b.
// References: none (elementary algebra).
FEX_HD inline void tcross(const double* a, const double* b, double* c) {
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

// tie_interp: nodal field interpolated at the projection of secondary node i.
// Parameters:
//   T    interface arrays
//   i    secondary node (row of sec)
//   f    (nn, 3) nodal field
//   out  out, (3,) value
// Notes: sum_j H_j f_j over the main nodes of the row.
// References:
//   tied.py, TiedType2 (torch reference).
FEX_HD inline void tie_interp(const TieArrays& T, int i, const double* f, double* out) {
    const int n = T.len ? T.len[i] : T.K;
    const double* h = T.H + (int64_t)T.K * i;
    const int32_t* g = T.seg + (int64_t)T.K * i;
    double x = 0., y = 0., z = 0.;
    for (int j = 0; j < n; j++) {
        const double* p = f + 3 * (int64_t)g[j];
        x += h[j] * p[0];
        y += h[j] * p[1];
        z += h[j] * p[2];
    }
    out[0] = x, out[1] = y, out[2] = z;
}

// tie_offset: offset of secondary node i from its projection.
// Parameters:
//   T, N  interface and solver arrays
//   i     secondary node (row of sec)
//   d     out, (3,) offset [length]
// Notes: d = x_s - sum_j H_j x_j in the current geometry.
// References:
//   tied.py, TiedType2 (torch reference).
FEX_HD inline void tie_offset(const TieArrays& T, const TieNodes& N, int i, double* d) {
    int s = T.sec[i];
    const int n = T.len ? T.len[i] : T.K;
    const double* h = T.H + (int64_t)T.K * i;
    const int32_t* g = T.seg + (int64_t)T.K * i;
    double xc[3] = {0., 0., 0.};
    for (int j = 0; j < n; j++) {
        const int64_t q = 3 * (int64_t)g[j];
        for (int c = 0; c < 3; c++) xc[c] += h[j] * (N.X0[q + c] + N.u[q + c]);
    }
    for (int c = 0; c < 3; c++) {
        d[c] = (N.X0[3 * s + c] + N.u[3 * s + c]) - xc[c];
        if (T.arm) d[c] -= T.arm[3 * i + c];
    }
}

// TiedType2.update_velocity for secondary node i
// Notes:
//   v_s = sum_j H_j v_j and, with rotational coupling, wbar = sum_j H_j w_j,
//   v_s += (exp(dt hat(wbar)) - I) d / dt and w_s = wbar: the offset turns with the mean
//   angular velocity of the segment, which keeps |d| (Rodrigues formula, series for
//   |dt wbar|^2 < 1e-8).
// References:
//   Altair Engineering, Radioss Theory Manual, "Interfaces", "Tied Interface (TYPE2)".
//   tied.py, TiedType2.update_velocity (torch reference).
FEX_HD inline void tie_velocity_node(const TieArrays& T, const TieNodes& N, int i, double dt) {
    int s = T.sec[i];
    double v[3];
    tie_interp(T, i, N.v, v);
    if (T.rotc) {
        double wbar[3], d[3];
        tie_interp(T, i, N.w, wbar);
        tie_offset(T, N, i, d);
        if (dt > 0.) {
            double th[3] = {dt * wbar[0], dt * wbar[1], dt * wbar[2]};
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
            double txd[3], ttxd[3];
            tcross(th, d, txd);
            tcross(th, txd, ttxd);
            for (int c = 0; c < 3; c++) v[c] = v[c] + (c1 * txd[c] + c2 * ttxd[c]) / dt;
        }
        double r = N.rot[s] ? 1. : 0.;
        if (T.rotc == 1)
            for (int c = 0; c < 3; c++) N.w[3 * s + c] = wbar[c] * r;
    }
    for (int c = 0; c < 3; c++) N.v[3 * s + c] = v[c];
}

// first pass of TiedType2.update_acceleration for secondary node i: net force and moment,
// offset, moment about the projection, inertia term, normal/tangential parts (n+1 geometry)
// Notes:
//   fs = fext + fcont - fint and ms likewise; the moment about the projection is ms + d x fs and
//   the inertia term Is + |d|^2 m_s. With free secondary rotations (rotc 2) the moment is d x fs
//   and Is = 0. In a chain the forces that other ties moved to the node are part of fs and ms. The normal of the segment is the product of its diagonals.
// References:
//   Altair Engineering, Radioss Theory Manual, "Interfaces", "Tied Interface (TYPE2)".
//   tied.py, TiedType2.update_acceleration (torch reference).
FEX_HD inline void tie_force_node(const TieArrays& T, const TieNodes& N, int i) {
    int s = T.sec[i];
    double fs[3], m[3];
    for (int c = 0; c < 3; c++) {
        fs[c] = (N.fext[3 * s + c] + N.fcont[3 * s + c]) - N.fint[3 * s + c];
        m[c] = (N.mext[3 * s + c] + N.mcont[3 * s + c]) - N.mint[3 * s + c];
        if (T.Fup) {
            fs[c] += T.Fup[3 * s + c];
            m[c] += T.Mup[3 * s + c];
        }
        T.fsec[3 * i + c] = fs[c];
        T.msec[3 * i + c] = m[c];
    }
    if (T.rotc) {
        double d[3], dxf[3];
        tie_offset(T, N, i, d);
        tcross(d, fs, dxf);
        for (int c = 0; c < 3; c++) {
            T.dsec[3 * i + c] = d[c];
            T.mom[3 * i + c] = T.rotc == 1 ? m[c] + dxf[c] : dxf[c];
        }
        T.Ins[i] = (T.rotc == 1 && T.Iup ? T.Is[i] + T.Iup[s] : T.Is[i]) + (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) * T.ms[i];
    }
    // normal of the segment from its diagonals, current geometry
    const int32_t* g = T.face + 4 * (int64_t)i;
    double e1[3], e2[3], nr[3];
    for (int c = 0; c < 3; c++) {
        e1[c] = (N.X0[3 * g[2] + c] + N.u[3 * g[2] + c]) - (N.X0[3 * g[0] + c] + N.u[3 * g[0] + c]);
        e2[c] = (N.X0[3 * g[3] + c] + N.u[3 * g[3] + c]) - (N.X0[3 * g[1] + c] + N.u[3 * g[1] + c]);
    }
    tcross(e1, e2, nr);
    double ln = sqrt(nr[0] * nr[0] + nr[1] * nr[1] + nr[2] * nr[2]);
    ln = ln > 1e-300 ? ln : 1e-300;
    for (int c = 0; c < 3; c++) nr[c] = nr[c] / ln;
    double fn = fs[0] * nr[0] + fs[1] * nr[1] + fs[2] * nr[2];
    for (int c = 0; c < 3; c++) {
        double x = fn * nr[c];
        T.fnft[6 * i + c] = x;
        T.fnft[6 * i + 3 + c] = fs[c] - x;
    }
}

// second pass for main node q (row of mn): transferred force, moment and inertia (sums over
// its entries in increasing flat order from 0, as index_add_), then a, Ir, wd of the node
// Notes:
//   Fm = sum H_j fs, a += Fm / m; with rotational coupling Mm = sum H_j (ms + d x fs),
//   Ir = Ir_base + sum H2_j (Is + |d|^2 m_s) and wd = (m_net + Mm) / Ir, where Iprev and Mprev
//   add the shares of the ties treated before on the same nodes.
// References:
//   Altair Engineering, Radioss Theory Manual, "Interfaces", "Tied Interface (TYPE2)".
//   tied.py, TiedType2.update_acceleration (torch reference).
FEX_HD inline void tie_main_node(const TieArrays& T, const TieNodes& N, int q) {
    int n = T.mn[q];
    double F[3] = {0., 0., 0.}, M[3] = {0., 0., 0.}, add = 0.;
    for (int e = T.qptr[q]; e < T.qptr[q + 1]; e++) {
        int k = T.qent[e], i = T.K == 4 ? k >> 2 : k / T.K;
        double h = T.H[k];
        for (int c = 0; c < 3; c++) F[c] += h * T.fsec[3 * i + c];
        if (T.rotc) {
            double hr = h * T.rmask[k];
            for (int c = 0; c < 3; c++) M[c] += hr * T.mom[3 * i + c];
            add += T.H2[k] * T.rmask[k] * T.Ins[i];
        }
    }
    double m = T.mass[n] > 0. ? T.mass[n] : 1.;
    for (int c = 0; c < 3; c++) {
        T.Fm[3 * n + c] = F[c];
        N.a[3 * n + c] += F[c] / m;
    }
    if (T.rotc) {
        T.Iadd[n] = add;
        double Ir = (T.Iprev ? T.Ir_base[n] + T.Iprev[n] : T.Ir_base[n]) + add;
        T.Ir[n] = Ir;
        double Is = Ir > 0. ? Ir : 1.;
        double r = N.rot[n] ? 1. : 0.;
        for (int c = 0; c < 3; c++) {
            T.Mm[3 * n + c] = M[c];
            double mnet = (N.mext[3 * n + c] + N.mcont[3 * n + c]) - N.mint[3 * n + c];
            if (T.Mprev) mnet += T.Mprev[3 * n + c];
            N.wd[3 * n + c] = (mnet + M[c]) / Is * r;
        }
    }
}

// third pass for secondary node i: interpolated accelerations
// Notes:
//   a_s = sum_j H_j a_j + wdbar x d and wd_s = wdbar = sum_j H_j wd_j. These values are output
//   only: the velocities of the secondary nodes are set by tie_velocity_node.
// References:
//   tied.py, TiedType2.update_acceleration (torch reference).
FEX_HD inline void tie_accel_node(const TieArrays& T, const TieNodes& N, int i) {
    int s = T.sec[i];
    double a[3];
    tie_interp(T, i, N.a, a);
    if (T.rotc) {
        double wdb[3], c3[3];
        tie_interp(T, i, N.wd, wdb);
        tcross(wdb, T.dsec + 3 * i, c3);
        double r = N.rot[s] ? 1. : 0.;
        for (int c = 0; c < 3; c++) {
            N.a[3 * s + c] = a[c] + c3[c];
            if (T.rotc == 1) N.wd[3 * s + c] = wdb[c] * r;
        }
    } else {
        for (int c = 0; c < 3; c++) N.a[3 * s + c] = a[c];
    }
}

// TiedType2.reactions for main node q
// Notes:
//   At a prescribed dof the solver forms rf = m a - f_net without the transferred force; this
//   subtracts it: rf -= Fm, rm -= Mm.
// References:
//   tied.py, TiedType2.reactions (torch reference).
FEX_HD inline void tie_reaction_node(const TieArrays& T, const TieNodes& N, int q) {
    int n = T.mn[q];
    for (int c = 0; c < 3; c++) {
        if (T.presc[6 * n + c]) N.rfs[3 * n + c] -= T.Fm[3 * n + c];
        if (T.presc[6 * n + 3 + c]) N.rms[3 * n + c] -= T.Mm[3 * n + c];
    }
}

// tie_turn_arm: the arm of secondary node i turns with the node over the increment, its velocity gets the part of the arm.
// Parameters:
//   T, N  interface and solver arrays (N.w read, N.v changed)
//   i     secondary node (row of sec)
//   dt    time increment [time], > 0
//   next  out, (3,) arm at the end of the increment [length]
// Notes: Rodrigues formula r + sinc(phi) th x r + 1/2 sinc^2(phi / 2) th x (th x r), th = dt w, sinc(x) = sin(x) / x.
// References:
//   tied.py, TiedType2._turn_arm (torch reference).
FEX_HD inline void tie_turn_arm(const TieArrays& T, const TieNodes& N, int i, double dt, double* next) {
    const int s = T.sec[i];
    const double* r = T.arm + 3 * i;
    double th[3], t1[3], t2[3];
    for (int c = 0; c < 3; c++) th[c] = dt * N.w[3 * s + c];
    const double phi = sqrt(th[0] * th[0] + th[1] * th[1] + th[2] * th[2]), h = 0.5 * phi;
    const double c1 = phi > 0. ? sin(phi) / phi : 1., q = h > 0. ? sin(h) / h : 1.;
    tcross(th, r, t1);
    tcross(th, t1, t2);
    for (int c = 0; c < 3; c++) {
        const double dr = c1 * t1[c] + 0.5 * (q * q) * t2[c];
        N.v[3 * s + c] += dr / dt;
        next[c] = r[c] + dr;
    }
}

// tie_bend: moment of the arm on secondary node i, wd += arm x fs / I at the nodes with rotations.
// References:
//   tied.py, TiedType2._bend (torch reference).
FEX_HD inline void tie_bend(const TieArrays& T, const TieNodes& N, int i) {
    const int s = T.sec[i];
    double m[3];
    tcross(T.arm + 3 * i, T.fsec + 3 * i, m);
    const double I = T.Ir[s] > 0. ? T.Ir[s] : 1.;
    for (int c = 0; c < 3; c++) N.wd[3 * s + c] += N.rot[s] ? m[c] / I : 0.;
}

}  // namespace fext
