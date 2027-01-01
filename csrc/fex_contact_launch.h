// =======================================================================================
// fex_contact_launch.h: host launch functions of the CUDA kernels of the TYPE25, TYPE24 (keep) and TYPE7 contacts, compiled
// without torch headers in fex_contact_k.cu and fex_contact7_k.cu and called by the binding fex_contact_cuda.cpp on the
// current torch stream. dt, alpha, dtK come as values or, in the device-time mode, from device
// memory dtv. The caller checks the launch (C10_CUDA_KERNEL_LAUNCH_CHECK).
// =======================================================================================
#pragma once
#include <cuda_runtime.h>
#include "fex_contact7.h"

namespace fexc {
void launch_broad(const PassArrays& A, const NodeArrays& N, const Grid& g, int mode, int32_t* cnt,
                  const int32_t* cptr, int32_t* cj, bool keep, int bs, cudaStream_t st);
void launch_secondary(const T25Params& P, const PassArrays& A, const NodeArrays& N, double dt, double alpha,
                      double dtK, const double* dtv, bool keep, int bs, cudaStream_t st);
void launch_announce(const T25Params& P, const PassArrays& A, const NodeArrays& N, double dt, double alpha,
                     double dtK, const double* dtv, bool keep, int bs, cudaStream_t st);
void launch_gather(const GatherArrays& G, const PassSet& S, const NodeArrays& N, int bn, cudaStream_t st);
void launch7_secondary(const T7Params& P, const PassArrays& A, const Pass7& E, const NodeArrays& N, double dt, double alpha,
                       const double* dtv, int bs, cudaStream_t st);
void launch7_gather(const GatherArrays& G, const PassArrays& A, const Pass7& E, const NodeArrays& N, int bn, cudaStream_t st);
}  // namespace fexc
