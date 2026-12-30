// fex_edge_k.cu: CUDA kernels of the stages of fex_edge.h, one thread per pair or node, compiled without torch headers
#include <cuda_runtime.h>
#include "fex_edge.h"

namespace {
template <int STAGE>
__global__ void k_edge(fexe::Arrays A, double dt, int n) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    if (STAGE == 1) fexe::e_geometry(A, k, dt);
    else if (STAGE == 2) fexe::e_receiver(A, k);
    else if (STAGE == 3) fexe::e_force(A, k, dt);
    else if (STAGE == 4) fexe::e_gather(A, k);
    else fexe::e_step(A, k);
}
template <int STAGE>
void launch(const fexe::Arrays& A, double dt, int n, cudaStream_t st) {
    if (n > 0) k_edge<STAGE><<<(n + 127) / 128, 128, 0, st>>>(A, dt, n);
}
}  // namespace

namespace fexe {
void launch_edges(const Arrays& A, double dt, cudaStream_t st) {
    launch<1>(A, dt, A.m, st);
    launch<2>(A, dt, A.m, st);
    launch<3>(A, dt, A.m, st);
    launch<4>(A, dt, A.nn, st);
    launch<5>(A, dt, A.m, st);
}
}  // namespace fexe
