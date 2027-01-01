// =======================================================================================
// fex_rigid_k.cu: CUDA kernels of the rigid bodies of fex_rigid.h and of the tied interface of
// fex_tied.h. No torch headers, see fex_rigid_launch.h.
// One thread block per body: thread 0 does the 3x3 algebra of the body, the block the per-node
// work; the force sums are block reductions in a fixed order (deterministic).
// Tied interface: one thread per secondary node or main node; the interface sums are one block
// reduction over the secondary nodes in a fixed order (deterministic).
// Couplings (fex_rbe3.h): one block of NC threads per coupling with block reductions in a fixed order, one thread per distinct node.
// Rigid elements (fex_rbe2.h): one block of NC threads per element with the same reductions. Weight (fex_gravity.h): one thread per node.
// Penalty ties (fex_tie_penalty.h): one thread per spring, then one per distinct node.
// =======================================================================================
#include "fex_rigid_launch.h"

namespace {
constexpr int NT = 256;

// k_velocity: velocity update, one block per body; thread 0 runs rigid_velocity_body, then all
// threads stride over the slaves.
__global__ void k_velocity(fexr::RigidArrays B, fexr::NodeArrays N, const double* dtv) {
    int b = blockIdx.x;
    double dt = dtv[0];
    if (threadIdx.x == 0) fexr::rigid_velocity_body(B, N, b, dt, dtv[1]);
    __syncthreads();
    for (int k = B.nptr[b] + 1 + threadIdx.x; k < B.nptr[b + 1]; k += blockDim.x) fexr::rigid_velocity_node(B, N, b, k, dt);
}

// block_sums: F and Mc of body b. Every thread sums its nodes, then the block adds the partial
// sums pairwise, in an order that depends only on the number of threads NT.
__device__ void block_sums(const fexr::RigidArrays& B, const fexr::NodeArrays& N, int b) {
    __shared__ double s[9][NT];
    double acc[9] = {0., 0., 0., 0., 0., 0., 0., 0., 0.};
    for (int k = B.nptr[b] + threadIdx.x; k < B.nptr[b + 1]; k += NT) {
        double f[3], rf[3], mo[3];
        fexr::rigid_force_terms(B, N, b, k, f, rf, mo);
        for (int i = 0; i < 3; i++) {
            acc[i] += f[i];
            acc[3 + i] += rf[i];
            acc[6 + i] += mo[i];
        }
    }
    for (int i = 0; i < 9; i++) s[i][threadIdx.x] = acc[i];
    __syncthreads();
    for (int h = NT / 2; h > 0; h >>= 1) {
        if ((int)threadIdx.x < h)
            for (int i = 0; i < 9; i++) s[i][threadIdx.x] += s[i][threadIdx.x + h];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        for (int i = 0; i < 3; i++) {
            B.F[3 * b + i] = s[i][0];
            B.Mc[3 * b + i] = s[3 + i][0] + s[6 + i][0];
        }
    __syncthreads();
}

// k_collect: block_sums, one block per body.
__global__ void k_collect(fexr::RigidArrays B, fexr::NodeArrays N) { block_sums(B, N, blockIdx.x); }

// k_acceleration: block_sums, rigid_acceleration_body on thread 0, then the slaves.
__global__ void k_acceleration(fexr::RigidArrays B, fexr::NodeArrays N, const double* dtv) {
    int b = blockIdx.x;
    block_sums(B, N, b);
    if (threadIdx.x == 0) fexr::rigid_acceleration_body(B, N, b, dtv[0]);
    __syncthreads();
    for (int k = B.nptr[b] + 1 + threadIdx.x; k < B.nptr[b + 1]; k += blockDim.x) fexr::rigid_acceleration_node(B, N, b, k);
}

// k_reactions: rigid_reaction_node, one block per body.
__global__ void k_reactions(fexr::RigidArrays B, fexr::NodeArrays N) {
    int b = blockIdx.x;
    for (int k = B.nptr[b] + threadIdx.x; k < B.nptr[b + 1]; k += blockDim.x) fexr::rigid_reaction_node(B, N, b, k);
}

// k_tie_velocity: tie_velocity_node, one thread per secondary node.
__global__ void k_tie_velocity(fext::TieArrays T, fext::TieNodes N, const double* dtv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T.ns) fext::tie_velocity_node(T, N, i, dtv[0]);
}

// k_tie_force: tie_force_node, one thread per secondary node.
__global__ void k_tie_force(fext::TieArrays T, fext::TieNodes N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T.ns) fext::tie_force_node(T, N, i);
}

// k_tie_main: tie_main_node, one thread per main node.
__global__ void k_tie_main(fext::TieArrays T, fext::TieNodes N) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q < T.nq) fext::tie_main_node(T, N, q);
}

// k_tie_accel: tie_accel_node, one thread per secondary node.
__global__ void k_tie_accel(fext::TieArrays T, fext::TieNodes N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T.ns) fext::tie_accel_node(T, N, i);
}

// k_tie_sums: interface sums T.sums in one block, added pairwise as in block_sums.
__global__ void k_tie_sums(fext::TieArrays T) {
    __shared__ double s[9][NT];
    double acc[9] = {0., 0., 0., 0., 0., 0., 0., 0., 0.};
    for (int i = threadIdx.x; i < T.ns; i += NT) {
        for (int c = 0; c < 3; c++) acc[c] += T.fsec[3 * i + c];
        for (int c = 0; c < 6; c++) acc[3 + c] += T.fnft[6 * i + c];
    }
    for (int c = 0; c < 9; c++) s[c][threadIdx.x] = acc[c];
    __syncthreads();
    for (int h = NT / 2; h > 0; h >>= 1) {
        if ((int)threadIdx.x < h)
            for (int c = 0; c < 9; c++) s[c][threadIdx.x] += s[c][threadIdx.x + h];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        for (int c = 0; c < 9; c++) T.sums[c] = s[c][0];
}

// k_tie_reactions: tie_reaction_node, one thread per main node; threads 0..5 also add the
// interface sums times dt to the impulses.
__global__ void k_tie_reactions(fext::TieArrays T, fext::TieNodes N, const double* dtv) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q < T.nq) fext::tie_reaction_node(T, N, q);
    if (q < 6) T.impulse[q] = T.impulse[q] + T.sums[3 + q] * dtv[0];
}

constexpr int NC = 64;

// reduce_block: sum of acc (K) over the threads of a block, pairwise in an order that depends only on NC; every thread gets it.
template <int K>
__device__ void reduce_block(double (*s)[NC], double* acc) {
    for (int i = 0; i < K; i++) s[i][threadIdx.x] = acc[i];
    __syncthreads();
    for (int h = NC / 2; h > 0; h >>= 1) {
        if ((int)threadIdx.x < h)
            for (int i = 0; i < K; i++) s[i][threadIdx.x] += s[i][threadIdx.x + h];
        __syncthreads();
    }
    for (int i = 0; i < K; i++) acc[i] = s[i][0];
    __syncthreads();
}

// k_rbe3_fit: motion of the reference node that fits the rows t, q of the nodes (or, with rows, of the entries); geometry: A and L first.
__global__ void k_rbe3_fit(fexk::Rbe3Arrays R, fexk::Rbe3Nodes N, bool geometry, const double* t, const double* q, bool rows,
                           double* to, double* qo) {
    constexpr int K = fexk::NGEO + fexk::NFIT;
    __shared__ double s[K][NC];
    const int c = blockIdx.x;
    double x[K], r[3];
    for (int i = 0; i < K; i++) x[i] = 0.;
    for (int e = R.ptr[c] + threadIdx.x; e < R.ptr[c + 1]; e += NC) {
        const int64_t n = rows ? 6 * (int64_t)e : 3 * (int64_t)R.nodes[e];
        fexk::arm(N.X0, N.u, R.nodes[e], R.ref[c], r);
        if (geometry) fexk::geo_terms(R, e, r, x);
        fexk::fit_terms(R, e, r, t + n, q + n, x + fexk::NGEO);
    }
    reduce_block<K>(s, x);
    if (threadIdx.x == 0) {
        if (geometry) fexk::close_geometry(R, c, x);
        fexk::solve_fit(R, c, x + fexk::NGEO, to, qo);
    }
}

// k_rbe3_spread: A, L, the force of the reference node and the rows p, one block per coupling.
__global__ void k_rbe3_spread(fexk::Rbe3Arrays R, fexk::Rbe3Nodes N) {
    __shared__ double s[fexk::NGEO][NC];
    __shared__ double h[6];
    const int c = blockIdx.x;
    double x[fexk::NGEO], r[3];
    for (int i = 0; i < fexk::NGEO; i++) x[i] = 0.;
    for (int e = R.ptr[c] + threadIdx.x; e < R.ptr[c + 1]; e += NC) {
        fexk::arm(N.X0, N.u, R.nodes[e], R.ref[c], r);
        fexk::geo_terms(R, e, r, x);
    }
    reduce_block<fexk::NGEO>(s, x);
    if (threadIdx.x == 0) {
        fexk::close_geometry(R, c, x);
        fexk::solve_force(R, N, c, h);
    }
    __syncthreads();
    for (int e = R.ptr[c] + threadIdx.x; e < R.ptr[c + 1]; e += NC) {
        fexk::arm(N.X0, N.u, R.nodes[e], R.ref[c], r);
        fexk::spread(R, c, e, r, h);
    }
}

// k_rbe3_nodes: add_node, one thread per distinct independent node.
__global__ void k_rbe3_nodes(fexk::Rbe3Arrays R, fexk::Rbe3Nodes N) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < R.nu) fexk::add_node(R, N, j);
}

// k_rbe3_react: react_node, one thread per distinct independent node.
__global__ void k_rbe3_react(fexk::Rbe3Arrays R, fexk::Rbe3Nodes N) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < R.nu) fexk::react_node(R, N, j);
}

// k_rbe2_velocity: rbe2_velocity_node, one block per element.
__global__ void k_rbe2_velocity(fexk::Rbe2Arrays R, fexk::Rbe3Nodes N, const double* dtv) {
    const int c = blockIdx.x;
    for (int e = R.ptr[c] + threadIdx.x; e < R.ptr[c + 1]; e += NC) fexk::rbe2_velocity_node(R, N, c, e, dtv[0]);
}

// k_rbe2_accel: force sums and rbe2_body (or rbe2_take) on thread 0, then the nodes and the kinetic energy, one block per element.
__global__ void k_rbe2_accel(fexk::Rbe2Arrays R, fexk::Rbe3Nodes N, const double* dtv, bool take) {
    __shared__ double s[6][NC];
    const int c = blockIdx.x;
    double x[6] = {0., 0., 0., 0., 0., 0.}, ke[1] = {0.};
    if (!take) {
        for (int e = R.ptr[c] + threadIdx.x; e < R.ptr[c + 1]; e += NC) fexk::rbe2_force_terms(R, N, c, e, x);
        reduce_block<6>(s, x);
    }
    if (threadIdx.x == 0) {
        if (take) fexk::rbe2_take(R, N, c);
        else fexk::rbe2_body(R, N, c, x);
    }
    __syncthreads();
    for (int e = R.ptr[c] + threadIdx.x; e < R.ptr[c + 1]; e += NC) ke[0] += fexk::rbe2_accel_node(R, N, c, e, dtv[0]);
    reduce_block<1>(s, ke);
    if (threadIdx.x == 0) R.ke[c] = fexk::rbe2_master(R, N, c, dtv[0]) + ke[0];
}

// k_rbe2_react: rbe2_react, one thread per element.
__global__ void k_rbe2_react(fexk::Rbe2Arrays R, fexk::Rbe3Nodes N) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < R.nc) fexk::rbe2_react(R, N, c);
}

// k_weigh: weigh_node, one thread per node with weight.
__global__ void k_weigh(fexw::WeightArrays W) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < W.n) fexw::weigh_node(W, k);
}

// k_penalty_springs: penalty_spring, one thread per spring.
__global__ void k_penalty_springs(fexy::PenaltyArrays P, fexy::PenaltyNodes N, const double* dtv) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < P.ns) fexy::penalty_spring(P, N, i, dtv[0]);
}

// k_penalty_nodes: penalty_node, one thread per distinct node.
__global__ void k_penalty_nodes(fexy::PenaltyArrays P, fexy::PenaltyNodes N) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q < P.nu) fexy::penalty_node(P, N, q);
}

// k_penalty_dt: penalty_dt, one thread per spring.
__global__ void k_penalty_dt(fexy::PenaltyArrays P, const double* mass) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < P.ns) fexy::penalty_dt(P, mass, i);
}

// number of blocks of NT threads for n threads
inline int nblk(int n) { return (n + NT - 1) / NT; }
}  // namespace

namespace fexr {
// Launch k_velocity, one block per body, on stream st.
void launch_velocity(const RigidArrays& B, const NodeArrays& N, const double* dtv, cudaStream_t st) {
    if (B.nb > 0) k_velocity<<<B.nb, NT, 0, st>>>(B, N, dtv);
}
// Launch k_collect, one block per body, on stream st.
void launch_collect(const RigidArrays& B, const NodeArrays& N, cudaStream_t st) {
    if (B.nb > 0) k_collect<<<B.nb, NT, 0, st>>>(B, N);
}
// Launch k_acceleration, one block per body, on stream st.
void launch_acceleration(const RigidArrays& B, const NodeArrays& N, const double* dtv, cudaStream_t st) {
    if (B.nb > 0) k_acceleration<<<B.nb, NT, 0, st>>>(B, N, dtv);
}
// Launch k_reactions, one block per body, on stream st.
void launch_reactions(const RigidArrays& B, const NodeArrays& N, cudaStream_t st) {
    if (B.nb > 0) k_reactions<<<B.nb, NT, 0, st>>>(B, N);
}
}  // namespace fexr

namespace fext {
// Launch k_tie_velocity on stream st.
void launch_tie_velocity(const TieArrays& T, const TieNodes& N, const double* dtv, cudaStream_t st) {
    if (T.ns > 0) k_tie_velocity<<<nblk(T.ns), NT, 0, st>>>(T, N, dtv);
}
// Launch k_tie_force, k_tie_main, k_tie_accel and k_tie_sums in this order on stream st.
void launch_tie_acceleration(const TieArrays& T, const TieNodes& N, cudaStream_t st) {
    if (T.ns == 0) return;
    k_tie_force<<<nblk(T.ns), NT, 0, st>>>(T, N);
    k_tie_main<<<nblk(T.nq), NT, 0, st>>>(T, N);
    k_tie_accel<<<nblk(T.ns), NT, 0, st>>>(T, N);
    k_tie_sums<<<1, NT, 0, st>>>(T);
}
// Launch k_tie_reactions with at least 6 threads (the impulses) on stream st.
void launch_tie_reactions(const TieArrays& T, const TieNodes& N, const double* dtv, cudaStream_t st) {
    if (T.ns == 0) return;
    int n = T.nq > 6 ? T.nq : 6;
    k_tie_reactions<<<nblk(n), NT, 0, st>>>(T, N, dtv);
}
}  // namespace fext

namespace fexk {
// Launch k_rbe3_fit for the velocities, with the matrices, on stream st.
void launch_rbe3_velocity(const Rbe3Arrays& R, const Rbe3Nodes& N, cudaStream_t st) {
    if (R.nc > 0) k_rbe3_fit<<<R.nc, NC, 0, st>>>(R, N, true, N.v, N.w, false, N.v, N.w);
}
// Launch k_rbe3_spread, k_rbe3_nodes and k_rbe3_fit in this order on stream st.
void launch_rbe3_acceleration(const Rbe3Arrays& R, const Rbe3Nodes& N, cudaStream_t st) {
    if (R.nc == 0) return;
    k_rbe3_spread<<<R.nc, NC, 0, st>>>(R, N);
    k_rbe3_nodes<<<nblk(R.nu), NT, 0, st>>>(R, N);
    k_rbe3_fit<<<R.nc, NC, 0, st>>>(R, N, false, R.acc, R.acc + 3, true, N.a, N.wd);
}
// Launch k_rbe3_fit for the accelerations of the nodes on stream st.
void launch_rbe3_follow(const Rbe3Arrays& R, const Rbe3Nodes& N, cudaStream_t st) {
    if (R.nc > 0) k_rbe3_fit<<<R.nc, NC, 0, st>>>(R, N, false, N.a, N.wd, false, N.a, N.wd);
}
// Launch k_rbe3_react on stream st.
void launch_rbe3_reactions(const Rbe3Arrays& R, const Rbe3Nodes& N, cudaStream_t st) {
    if (R.nu > 0) k_rbe3_react<<<nblk(R.nu), NT, 0, st>>>(R, N);
}
// Launch k_rbe2_velocity on stream st.
void launch_rbe2_velocity(const Rbe2Arrays& R, const Rbe3Nodes& N, const double* dtv, cudaStream_t st) {
    if (R.nc > 0) k_rbe2_velocity<<<R.nc, NC, 0, st>>>(R, N, dtv);
}
// Launch k_rbe2_accel on stream st.
void launch_rbe2_acceleration(const Rbe2Arrays& R, const Rbe3Nodes& N, const double* dtv, bool take, cudaStream_t st) {
    if (R.nc > 0) k_rbe2_accel<<<R.nc, NC, 0, st>>>(R, N, dtv, take);
}
// Launch k_rbe2_react on stream st.
void launch_rbe2_reactions(const Rbe2Arrays& R, const Rbe3Nodes& N, cudaStream_t st) {
    if (R.nc > 0) k_rbe2_react<<<nblk(R.nc), NT, 0, st>>>(R, N);
}
}  // namespace fexk

namespace fexw {
// Launch k_weigh on stream st.
void launch_weigh(const WeightArrays& W, cudaStream_t st) {
    if (W.n > 0) k_weigh<<<nblk(W.n), NT, 0, st>>>(W);
}
}  // namespace fexw

namespace fexy {
// Launch k_penalty_springs and k_penalty_nodes in this order on stream st.
void launch_penalty_forces(const PenaltyArrays& P, const PenaltyNodes& N, const double* dtv, cudaStream_t st) {
    if (P.ns == 0) return;
    k_penalty_springs<<<nblk(P.ns), NT, 0, st>>>(P, N, dtv);
    k_penalty_nodes<<<nblk(P.nu), NT, 0, st>>>(P, N);
}
// Launch k_penalty_dt on stream st.
void launch_penalty_step(const PenaltyArrays& P, const double* mass, cudaStream_t st) {
    if (P.ns > 0) k_penalty_dt<<<nblk(P.ns), NT, 0, st>>>(P, mass);
}
}  // namespace fexy
