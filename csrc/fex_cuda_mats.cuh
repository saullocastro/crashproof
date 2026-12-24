// fex_cuda_mats.cuh: the material table of a kernel unit (fex_cuda_k*.cu) in constant memory
#pragma once
#include "fex_cuda_launch.h"

namespace {
__constant__ fex::Mats c_mats;   // set by the set_mats_* function of the unit
// Copy the material table M to c_mats.
inline cudaError_t copy_mats(const fex::Mats& M) { return cudaMemcpyToSymbol(c_mats, &M, sizeof(fex::Mats)); }
// number of blocks of b threads for n threads
inline int blocks(int n, int b) { return (n + b - 1) / b; }
}  // namespace
