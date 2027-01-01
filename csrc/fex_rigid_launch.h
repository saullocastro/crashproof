// =======================================================================================
// fex_rigid_launch.h: host launch functions of the CUDA kernels of the rigid bodies (fex_rigid.h)
// and of the tied interface (fex_tied.h) and of the couplings (fex_rbe3.h, fex_rbe2.h) and the weight (fex_gravity.h), compiled without torch headers in fex_rigid_k.cu and
// called by the binding fex_rigid_cuda.cpp on the current torch stream. dtv is device memory.
// The caller checks the launch (C10_CUDA_KERNEL_LAUNCH_CHECK).
// =======================================================================================
#pragma once
#include <cuda_runtime.h>
#include "fex_rigid.h"
#include "fex_tied.h"
#include "fex_rbe3.h"
#include "fex_rbe2.h"
#include "fex_gravity.h"
#include "fex_tie_penalty.h"

namespace fexr {
void launch_velocity(const RigidArrays& B, const NodeArrays& N, const double* dtv, cudaStream_t st);
void launch_collect(const RigidArrays& B, const NodeArrays& N, cudaStream_t st);
void launch_acceleration(const RigidArrays& B, const NodeArrays& N, const double* dtv, cudaStream_t st);
void launch_reactions(const RigidArrays& B, const NodeArrays& N, cudaStream_t st);
}  // namespace fexr

namespace fext {
void launch_tie_velocity(const TieArrays& T, const TieNodes& N, const double* dtv, cudaStream_t st);
void launch_tie_acceleration(const TieArrays& T, const TieNodes& N, cudaStream_t st);
void launch_tie_reactions(const TieArrays& T, const TieNodes& N, const double* dtv, cudaStream_t st);
}  // namespace fext

namespace fexk {
void launch_rbe3_velocity(const Rbe3Arrays& R, const Rbe3Nodes& N, cudaStream_t st);
void launch_rbe3_acceleration(const Rbe3Arrays& R, const Rbe3Nodes& N, cudaStream_t st);
void launch_rbe3_follow(const Rbe3Arrays& R, const Rbe3Nodes& N, cudaStream_t st);
void launch_rbe3_reactions(const Rbe3Arrays& R, const Rbe3Nodes& N, cudaStream_t st);
void launch_rbe2_velocity(const Rbe2Arrays& R, const Rbe3Nodes& N, const double* dtv, cudaStream_t st);
void launch_rbe2_acceleration(const Rbe2Arrays& R, const Rbe3Nodes& N, const double* dtv, bool take, cudaStream_t st);
void launch_rbe2_reactions(const Rbe2Arrays& R, const Rbe3Nodes& N, cudaStream_t st);
}  // namespace fexk

namespace fexw {
void launch_weigh(const WeightArrays& W, cudaStream_t st);
}  // namespace fexw

namespace fexy {
void launch_penalty_forces(const PenaltyArrays& P, const PenaltyNodes& N, const double* dtv, cudaStream_t st);
void launch_penalty_step(const PenaltyArrays& P, const double* mass, cudaStream_t st);
}  // namespace fexy
