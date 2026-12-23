// =======================================================================================
// fex_cuda_launch.h: host launch functions of the CUDA kernels of the base increment (fex_core.h),
// compiled without torch headers in fex_cuda_k*.cu and called by the binding fex_cuda.cpp on the
// current torch stream. The caller checks the launches (C10_CUDA_KERNEL_LAUNCH_CHECK).
//
// Each kernel unit that reads the materials has its own copy of the table in constant memory
// (fex_cuda_mats.cuh), because a __constant__ variable belongs to one translation unit; the
// binding sets all of them (set_mats_*), so the copies are equal.
// =======================================================================================
#pragma once
#include <cuda_runtime.h>
#include "fex_core.h"

namespace fex {
// fex_cuda_kn.cu: node routines (k_predict, k_force); bn threads per block
void launch_predict(const Arrays& A, double dt, double dtavg, double amp, int bn, cudaStream_t st);
void launch_force(const Arrays& A, double ampdd, int bn, cudaStream_t st);

// fex_cuda_kg.cu: one kernel over all elements, any material (k_element)
cudaError_t set_mats_all(const Mats& M);
void launch_element(const Arrays& A, double dt, int be, cudaStream_t st);

// element kernels of one material kind, for the n elements list[0..n-1]; be threads per block
cudaError_t set_mats_other(const Mats& M);   // fex_cuda_ko.cu: any kind, k_element_kind<-1, -1>
void launch_other(const Arrays& A, const int32_t* list, int n, double dt, int be, cudaStream_t st);
cudaError_t set_mats_j2(const Mats& M);      // fex_cuda_kj.cu: J2, Jaumann frame
void launch_j2(const Arrays& A, const int32_t* list, int n, double dt, int be, cudaStream_t st);
#ifdef FEX_HAVE_CCF3D
cudaError_t set_mats_ccf(const Mats& M);     // fex_cuda_kc.cu: ccf3d, Green-Naghdi frame
void launch_ccf(const Arrays& A, const int32_t* list, int n, double dt, int be, cudaStream_t st);
cudaError_t set_mats_search(const Mats& M);  // fex_cuda_ks.cu: ccf3d plane search (k_probe, k_search)
// n: number of ccf3d elements of the range, which bounds the threads launched
void launch_search(const Arrays& A, int n, double dt, int be, cudaStream_t st);
#endif
}  // namespace fex
