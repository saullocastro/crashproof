// =======================================================================================
// fex_contact7_k.cu: CUDA kernels of the TYPE7 contact of fex_contact7.h: narrow phase and pair
// forces (one thread per secondary node) and gather (one thread per model node, no atomics). No
// torch headers, see fex_contact_launch.h. The broad phase is k_broad of fex_contact_k.cu.
// =======================================================================================
#include "fex_contact_launch.h"

namespace {
// dtv (device memory, device-time mode) or the values
__global__ void k7_secondary(fexc::T7Params P, fexc::PassArrays A, fexc::Pass7 E, fexc::NodeArrays N, double dt, double alpha,
                             const double* dtv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < A.nsec)
        fexc::t7_secondary(P, A, E, N, i, fexb::inc_of<3>(A, dtv, i, 0, dt), fexb::inc_of<3>(A, dtv, i, 1, alpha));
}
// k7_gather: t7_gather, one thread per model node.
__global__ void k7_gather(fexc::GatherArrays G, fexc::PassArrays A, fexc::Pass7 E, fexc::NodeArrays N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < G.nn) fexc::t7_gather(G, A, E, N, n);
}
inline int grid(int n, int b) { return (n + b - 1) / b; }
}  // namespace

namespace fexc {
// Launch k7_secondary with blocks of bs threads on stream st (no synchronisation); dtv null: the values dt, alpha.
void launch7_secondary(const T7Params& P, const PassArrays& A, const Pass7& E, const NodeArrays& N, double dt, double alpha,
                       const double* dtv, int bs, cudaStream_t st) {
    if (A.nsec > 0) k7_secondary<<<grid(A.nsec, bs), bs, 0, st>>>(P, A, E, N, dt, alpha, dtv);
}
// Launch k7_gather with blocks of bn threads on stream st.
void launch7_gather(const GatherArrays& G, const PassArrays& A, const Pass7& E, const NodeArrays& N, int bn, cudaStream_t st) {
    if (G.nn > 0) k7_gather<<<grid(G.nn, bn), bn, 0, st>>>(G, A, E, N);
}
}  // namespace fexc
