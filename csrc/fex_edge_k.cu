// fex_edge_k.cu: CUDA kernels of the stages of fex_edge.h, one thread per pair or node, compiled without torch headers
#include <cuda_runtime.h>
#include "fex_edge.h"

namespace {
// dtv, count (device memory, device-time mode) or null: the increment, and the number of pairs in lists that may hold more rows
template <int STAGE>
__global__ void k_edge(fexe::Arrays A, double dt, const double* dtv, const int32_t* count, int n) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n || (STAGE != 4 && count && k >= *count)) return;
    if (dtv) dt = *dtv;
    if (STAGE == 1) fexe::e_geometry(A, k, dt);
    else if (STAGE == 2) fexe::e_receiver(A, k);
    else if (STAGE == 3) fexe::e_force(A, k, dt);
    else if (STAGE == 4) fexe::e_gather(A, k);
    else fexe::e_step(A, k);
}
template <int STAGE>
void launch(const fexe::Arrays& A, double dt, const double* dtv, const int32_t* count, int n, cudaStream_t st) {
    if (n > 0) k_edge<STAGE><<<(n + 127) / 128, 128, 0, st>>>(A, dt, dtv, count, n);
}
__global__ void k_announce(fexe::Arrays A, double* S, const int32_t* count) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < A.m && !(count && k >= *count)) fexe::e_announce(A, S, k);
}
}  // namespace

namespace fexe {
void launch_announce(const Arrays& A, double* S, double dt, const double* dtv, const int32_t* count, cudaStream_t st) {
    launch<1>(A, dt, dtv, count, A.m, st);
    launch<2>(A, dt, dtv, count, A.m, st);
    launch<3>(A, dt, dtv, count, A.m, st);
    if (A.m > 0) k_announce<<<(A.m + 127) / 128, 128, 0, st>>>(A, S, count);
}
void launch_edges(const Arrays& A, double dt, const double* dtv, const int32_t* count, cudaStream_t st) {
    launch<1>(A, dt, dtv, count, A.m, st);
    launch<2>(A, dt, dtv, count, A.m, st);
    launch<3>(A, dt, dtv, count, A.m, st);
    launch<4>(A, dt, dtv, count, A.nn, st);
    launch<5>(A, dt, dtv, count, A.m, st);
}
}  // namespace fexe
