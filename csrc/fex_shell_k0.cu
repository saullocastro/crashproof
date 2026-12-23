// fex_shell_k0.cu: CUDA element kernel of the shell blocks with LAY = 0 (see
// fex_shell_k.cuh), node gather (one thread per block node, no atomics) and element time step
#define FEX_LAY 0
#define FEX_LAUNCH launch_shell0
#include "fex_shell_k.cuh"

namespace {
__global__ void k_gather(fexs::ShellArrays S) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < S.nb) fexs::gather_node(S, j);
}
__global__ void k_dt(fexs::ShellParams P, fexs::ShellArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexs::shell_dt(P, S, e);
}
}  // namespace

namespace fexs {
void launch_shell_gather(const ShellArrays& S, int bn, cudaStream_t st) {
    if (S.nb > 0) k_gather<<<(S.nb + bn - 1) / bn, bn, 0, st>>>(S);
}
void launch_shell_dt(const ShellParams& P, const ShellArrays& S, int be, cudaStream_t st) {
    k_dt<<<(P.ne + be - 1) / be, be, 0, st>>>(P, S);
}
}  // namespace fexs
