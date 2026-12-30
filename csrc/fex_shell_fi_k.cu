// fex_shell_fi_k.cu: CUDA kernels of Shell4FI (fex_shell_fi.h with T = double): one thread per element, one
// template instance per material kind; node gather (one thread per block node, no atomics), element time step
#include "fex_shell_fi_launch.h"

namespace fexs {
namespace fi_cuda {
#include "fex_simd.h"
#include "fex_shell_fi.h"

static_assert(sizeof(ShellParams) + sizeof(ShellArrays) + sizeof(FiArrays) + 2 * sizeof(double) + sizeof(void*) <= 4096,
              "fex_shell4fi: kernel parameters above 4 KB");

// k_fi: one increment, element e writes only its own rows
template <int MAT>
__global__ void k_fi(ShellParams P, ShellArrays S, FiArrays F, double dt, double alpha, const double* dtv) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne)
        fi_batch<double, MAT>(P, S, F, e, 1, fexb::inc_of<2>(S, dtv, e, 0, dt), fexb::inc_of<2>(S, dtv, e, 1, alpha));
}
// k_fi_dt: element time steps on the current geometry
__global__ void k_fi_dt(ShellParams P, ShellArrays S) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fi_dt<double>(P, S, e, 1);
}
// k_fi_gather: node gather, one thread per block node (gather_node)
__global__ void k_fi_gather(ShellArrays S) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < S.nb) gather_node(S, j);
}
}  // namespace fi_cuda

// launch_fi: k_fi of the material kind on the stream st, be threads per CUDA block
void launch_fi(const ShellParams& P, const ShellArrays& S, const FiArrays& F, double dt, double alpha, const double* dtv,
               int mat, int be, cudaStream_t st) {
    const int nb = (P.ne + be - 1) / be;
    if (mat == 0) fi_cuda::k_fi<0><<<nb, be, 0, st>>>(P, S, F, dt, alpha, dtv);
    else if (mat == 1) fi_cuda::k_fi<1><<<nb, be, 0, st>>>(P, S, F, dt, alpha, dtv);
    else if (mat == 3) fi_cuda::k_fi<3><<<nb, be, 0, st>>>(P, S, F, dt, alpha, dtv);
    else fi_cuda::k_fi<2><<<nb, be, 0, st>>>(P, S, F, dt, alpha, dtv);
}
// launch_fi_dt: k_fi_dt on the stream st
void launch_fi_dt(const ShellParams& P, const ShellArrays& S, int be, cudaStream_t st) {
    fi_cuda::k_fi_dt<<<(P.ne + be - 1) / be, be, 0, st>>>(P, S);
}
// launch_fi_gather: k_fi_gather on the stream st; nothing without nodes
void launch_fi_gather(const ShellArrays& S, int bn, cudaStream_t st) {
    if (S.nb > 0) fi_cuda::k_fi_gather<<<(S.nb + bn - 1) / bn, bn, 0, st>>>(S);
}
}  // namespace fexs
