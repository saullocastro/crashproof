// =======================================================================================
// fex_rigid_k.cu: CUDA kernels of the rigid bodies of fex_rigid.h and of the tied interface of
// fex_tied.h. No torch headers, see fex_rigid_launch.h.
// One thread block per body: thread 0 does the 3x3 algebra of the body, the block the per-node
// work; the force sums are block reductions in a fixed order (deterministic).
// Tied interface: one thread per secondary node or main node; the interface sums are one block
// reduction over the secondary nodes in a fixed order (deterministic).
// =======================================================================================
#include "fex_rigid_launch.h"

namespace {
constexpr int NT = 256;

__global__ void k_velocity(fexr::RigidArrays B, fexr::NodeArrays N, const double* dtv) {
    int b = blockIdx.x;
    double dt = dtv[0];
    if (threadIdx.x == 0) fexr::rigid_velocity_body(B, N, b, dt, dtv[1]);
    __syncthreads();
    for (int k = B.nptr[b] + 1 + threadIdx.x; k < B.nptr[b + 1]; k += blockDim.x) fexr::rigid_velocity_node(B, N, b, k, dt);
}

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

__global__ void k_collect(fexr::RigidArrays B, fexr::NodeArrays N) { block_sums(B, N, blockIdx.x); }

__global__ void k_acceleration(fexr::RigidArrays B, fexr::NodeArrays N, const double* dtv) {
    int b = blockIdx.x;
    block_sums(B, N, b);
    if (threadIdx.x == 0) fexr::rigid_acceleration_body(B, N, b, dtv[0]);
    __syncthreads();
    for (int k = B.nptr[b] + 1 + threadIdx.x; k < B.nptr[b + 1]; k += blockDim.x) fexr::rigid_acceleration_node(B, N, b, k);
}

__global__ void k_reactions(fexr::RigidArrays B, fexr::NodeArrays N) {
    int b = blockIdx.x;
    for (int k = B.nptr[b] + threadIdx.x; k < B.nptr[b + 1]; k += blockDim.x) fexr::rigid_reaction_node(B, N, b, k);
}

__global__ void k_tie_velocity(fext::TieArrays T, fext::TieNodes N, const double* dtv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T.ns) fext::tie_velocity_node(T, N, i, dtv[0]);
}

__global__ void k_tie_force(fext::TieArrays T, fext::TieNodes N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T.ns) fext::tie_force_node(T, N, i);
}

__global__ void k_tie_main(fext::TieArrays T, fext::TieNodes N) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q < T.nq) fext::tie_main_node(T, N, q);
}

__global__ void k_tie_accel(fext::TieArrays T, fext::TieNodes N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T.ns) fext::tie_accel_node(T, N, i);
}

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

__global__ void k_tie_reactions(fext::TieArrays T, fext::TieNodes N, const double* dtv) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q < T.nq) fext::tie_reaction_node(T, N, q);
    if (q < 6) T.impulse[q] = T.impulse[q] + T.sums[3 + q] * dtv[0];
}

inline int nblk(int n) { return (n + NT - 1) / NT; }
}  // namespace

namespace fexr {
void launch_velocity(const RigidArrays& B, const NodeArrays& N, const double* dtv, cudaStream_t st) {
    if (B.nb > 0) k_velocity<<<B.nb, NT, 0, st>>>(B, N, dtv);
}
void launch_collect(const RigidArrays& B, const NodeArrays& N, cudaStream_t st) {
    if (B.nb > 0) k_collect<<<B.nb, NT, 0, st>>>(B, N);
}
void launch_acceleration(const RigidArrays& B, const NodeArrays& N, const double* dtv, cudaStream_t st) {
    if (B.nb > 0) k_acceleration<<<B.nb, NT, 0, st>>>(B, N, dtv);
}
void launch_reactions(const RigidArrays& B, const NodeArrays& N, cudaStream_t st) {
    if (B.nb > 0) k_reactions<<<B.nb, NT, 0, st>>>(B, N);
}
}  // namespace fexr

namespace fext {
void launch_tie_velocity(const TieArrays& T, const TieNodes& N, const double* dtv, cudaStream_t st) {
    if (T.ns > 0) k_tie_velocity<<<nblk(T.ns), NT, 0, st>>>(T, N, dtv);
}
void launch_tie_acceleration(const TieArrays& T, const TieNodes& N, cudaStream_t st) {
    if (T.ns == 0) return;
    k_tie_force<<<nblk(T.ns), NT, 0, st>>>(T, N);
    k_tie_main<<<nblk(T.nq), NT, 0, st>>>(T, N);
    k_tie_accel<<<nblk(T.ns), NT, 0, st>>>(T, N);
    k_tie_sums<<<1, NT, 0, st>>>(T);
}
void launch_tie_reactions(const TieArrays& T, const TieNodes& N, const double* dtv, cudaStream_t st) {
    if (T.ns == 0) return;
    int n = T.nq > 6 ? T.nq : 6;
    k_tie_reactions<<<nblk(n), NT, 0, st>>>(T, N, dtv);
}
}  // namespace fext
