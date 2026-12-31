// =======================================================================================
// fex_line_launch.h: host launch functions of the CUDA kernels of the line blocks (fex_line.h), compiled
// without torch headers in fex_line_k.cu and called by the binding fex_line_cuda.cpp on the current
// torch stream. dtv: device memory [dt, alpha] of the device-time mode, or null (then dt and alpha are
// used). The caller checks the launch (C10_CUDA_KERNEL_LAUNCH_CHECK).
// =======================================================================================
#pragma once
#include <cuda_runtime.h>
#include "fex_line.h"
#include "fex_joint.h"
#include "fex_cohcon.h"
#include "fex_connector.h"
#include "fex_conn_dt.h"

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
// joints (fex_joint_k.cu); dtv: [dt, time at the end of the increment]
void launch_tie(const TieParams& P, const TieArrays& S, double dt, double t1, const double* dtv, cudaStream_t st);
void launch_tie_dt(const TieParams& P, const TieArrays& S, cudaStream_t st);
void launch_fast(const FastParams& P, const FastArrays& S, double dt, double t1, const double* dtv, cudaStream_t st);
void launch_fast_dt(const FastParams& P, const FastArrays& S, cudaStream_t st);
void launch_cc(const CcParams& P, const CcArrays& S, double dt, const double* dtv, cudaStream_t st);
void launch_cc_rows(const CcParams& P, const CcArrays& S, cudaStream_t st);
void launch_cc_dt(const CcParams& P, const CcArrays& S, cudaStream_t st);
void launch_conn(const ConnParams& P, const ConnArrays& S, double dt, const double* dtv, cudaStream_t st);
void launch_conn_parts(const ConnParams& P, const ConnArrays& S, const ConnDt& D, cudaStream_t st);
void launch_conn_steps(const ConnParams& P, const ConnDt& D, const double* lam, const double* more, cudaStream_t st);
void launch_node_bounds(const double* dt, const int32_t* nodes, const int32_t* ptr, const int32_t* rows, double* lam, bool first, int n, cudaStream_t st);

}  // namespace fexl
