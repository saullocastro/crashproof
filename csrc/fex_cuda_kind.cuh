// fex_cuda_kind.cuh: element kernel of one material kind, instantiated in fex_cuda_k{o,j,c}.cu
#pragma once
#include "fex_cuda_mats.cuh"

namespace {
// k_element_kind: element for the n elements list[0..n-1] of one material kind, with the type
// and frame fixed at compile time (element<MT, GN>): the kernel of a kind holds only its own
// material code, so a light kind (J2) is not limited by the registers of a heavy one (ccf3d).
// MODE: see element (1 probe, 2 with the plane-search results of k_search).
// Parameters:
//   A     state arrays
//   list  (n,) elements of the kind
//   n     number of elements
//   dt    time increment [time]
// Notes:
//   One thread per entry of the list; the materials are read from c_mats.
// References:
//   As element (fex_core.h).
template <int MT, int GN, int MODE = 0>
__global__ void k_element_kind(fex::Arrays A, const int32_t* list, int n, double dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) fex::element<MT, GN, MODE>(A, c_mats, list[i], dt);
}
}  // namespace
