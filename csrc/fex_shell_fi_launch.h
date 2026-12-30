// fex_shell_fi_launch.h: host launch functions of the CUDA kernels of Shell4FI (fex_shell_fi_k.cu), called by the
// binding fex_shell4fi_cuda.cpp on the current torch stream; the caller checks the launch
#pragma once
#include <cuda_runtime.h>
#include "fex_shell_fi_loops.h"

namespace fexs {
// element loop (mat as FiLoop); dtv: device memory [dt, alpha], one row or one per design, or null (dt, alpha)
void launch_fi(const ShellParams& P, const ShellArrays& S, const FiArrays& F, double dt, double alpha, const double* dtv,
               int mat, int be, cudaStream_t st);
void launch_fi_dt(const ShellParams& P, const ShellArrays& S, int be, cudaStream_t st);
void launch_fi_gather(const ShellArrays& S, int bn, cudaStream_t st);
}  // namespace fexs
