// fex_cuda_kn.cu: CUDA kernels of the node routines of fex_core.h, see fex_cuda_launch.h
#include "fex_cuda_launch.h"

namespace {
// k_predict: node_predict, one thread per node n = blockIdx.x * blockDim.x + threadIdx.x.
// Arguments as node_predict.
__global__ void k_predict(fex::Arrays A, FEX_NODE_T dt, FEX_NODE_T dtavg, FEX_NODE_T amp) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < A.nn) fex::node_predict(A, n, dt, dtavg, amp);
    if (n == 0 && A.srch_n) { *A.srch_n = 0; *A.pcnt_cur = 0; }   // lists of this increment: empty
}
// k_force: node_force, one thread per node n (deterministic gather, no atomics).
// Arguments as node_force.
__global__ void k_force(fex::Arrays A, FEX_NODE_T ampdd) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < A.nn) fex::node_force(A, n, ampdd);
}

// number of blocks of b threads for n threads
inline int blocks(int n, int b) { return (n + b - 1) / b; }
}  // namespace

namespace fex {
// Launch k_predict on all nodes, in blocks of bn threads on stream st.
void launch_predict(const Arrays& A, double dt, double dtavg, double amp, int bn, cudaStream_t st) {
    k_predict<<<blocks(A.nn, bn), bn, 0, st>>>(A, dt, dtavg, amp);
}
// Launch k_force on all nodes, in blocks of bn threads on stream st.
void launch_force(const Arrays& A, double ampdd, int bn, cudaStream_t st) {
    k_force<<<blocks(A.nn, bn), bn, 0, st>>>(A, ampdd);
}
}  // namespace fex
