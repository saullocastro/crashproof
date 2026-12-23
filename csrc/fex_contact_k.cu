// =======================================================================================
// fex_contact_k.cu: CUDA kernels of the TYPE25 contact of fex_contact.h: a broad phase kernel and
// a narrow-phase / pair-force kernel per pass (one thread per secondary entity) and a gather
// kernel (one thread per model node, no atomics). No torch headers, see fex_contact_launch.h.
// =======================================================================================
#include "fex_contact_launch.h"

namespace {
__global__ void k_broad(fexc::PassArrays A, fexc::NodeArrays N, fexc::Grid g, int mode, int32_t* cnt,
                        const int32_t* cptr, int32_t* cj) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < A.nsec) fexc::t25_broad(A, N, g, i, mode, cnt, cptr, cj);
}
// dtv (device memory, device-time mode) or the values: the pair routine is inlined once
__global__ void k_secondary(fexc::T25Params P, fexc::PassArrays A, fexc::NodeArrays N, double dt, double alpha,
                            double dtK, const double* dtv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < A.nsec) {
        const double d0 = dtv ? dtv[0] : dt, d1 = dtv ? dtv[1] : alpha, d2 = dtv ? dtv[2] : dtK;
        fexc::t25_secondary(P, A, N, i, d0, d1, d2);
    }
}
__global__ void k_gather(fexc::GatherArrays G, fexc::PassSet S, fexc::NodeArrays N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < G.nn) fexc::t25_gather(G, S.p, N, n);
}
inline int grid(int n, int b) { return (n + b - 1) / b; }
}  // namespace

namespace fexc {
void launch_broad(const PassArrays& A, const NodeArrays& N, const Grid& g, int mode, int32_t* cnt,
                  const int32_t* cptr, int32_t* cj, int bs, cudaStream_t st) {
    if (A.nsec > 0) k_broad<<<grid(A.nsec, bs), bs, 0, st>>>(A, N, g, mode, cnt, cptr, cj);
}
void launch_secondary(const T25Params& P, const PassArrays& A, const NodeArrays& N, double dt, double alpha,
                      double dtK, const double* dtv, int bs, cudaStream_t st) {
    if (A.nsec > 0) k_secondary<<<grid(A.nsec, bs), bs, 0, st>>>(P, A, N, dt, alpha, dtK, dtv);
}
void launch_gather(const GatherArrays& G, const PassSet& S, const NodeArrays& N, int bn, cudaStream_t st) {
    if (G.nn > 0) k_gather<<<grid(G.nn, bn), bn, 0, st>>>(G, S, N);
}
}  // namespace fexc
