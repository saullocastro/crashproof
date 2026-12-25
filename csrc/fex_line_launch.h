// =======================================================================================
// fex_line_launch.h: host launch functions of the CUDA kernels of the line blocks (fex_line.h), compiled
// without torch headers in fex_line_k.cu and called by the binding fex_line_cuda.cpp on the current
// torch stream. dtv: device memory [dt, alpha] of the device-time mode, or null (then dt and alpha are
// used). The caller checks the launch (C10_CUDA_KERNEL_LAUNCH_CHECK).
// =======================================================================================
#pragma once
#include <cuda_runtime.h>
#include "fex_line.h"

namespace fexl {

// element kernel and node gather
void launch_truss(const TrussParams& P, const TrussArrays& S, double dt, double alpha, const double* dtv, cudaStream_t st);
void launch_beam(const BeamParams& P, const BeamArrays& S, const BeamState& Z, double dt, const double* dtv, cudaStream_t st);
void launch_fibre(const FibreParams& P, const BeamArrays& S, const FibreState& Z, double dt, double alpha,
                  const double* dtv, cudaStream_t st);
void launch_spring(const SpringParams& P, const SpringArrays& S, double dt, const double* dtv, cudaStream_t st);
// element time steps
void launch_truss_dt(const TrussParams& P, const TrussArrays& S, cudaStream_t st);
void launch_beam_dt(const BeamParams& P, const BeamArrays& S, cudaStream_t st);
void launch_fibre_dt(const FibreParams& P, const BeamArrays& S, const FibreState& Z, cudaStream_t st);
void launch_spring_dt(const SpringParams& P, const SpringArrays& S, cudaStream_t st);

}  // namespace fexl
