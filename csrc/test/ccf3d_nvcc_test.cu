// =======================================================================================
// ccf3d_nvcc_test.cu: compile check of csrc/ccf3d.cuh with nvcc and its register count
// (112 registers per thread on sm_80 when measured). Not part of the extension:
//   nvcc -arch=sm_80 -std=c++11 -Xptxas -v -c ccf3d_nvcc_test.cu
// Two kernels with the two ways of passing CCF3DProps: __constant__ memory (the choice of
// fex_cuda.cu) and a by-value kernel parameter. Arrays are contiguous float64, ccfcore
// order, engineering shear.
// =======================================================================================
#include "../ccf3d.cuh"

__constant__ CCF3DProps c_props;

// ccf3d_kernel_const: one ccf3d_vumat call per material point k (one thread per point),
// props in constant memory.
//   n        number of points
//   de, s0   (n, 6) strain increment, start stress [MPa]
//   sv       (n, 31) SDV 1-31, updated in place
//   dt       time increment [s]
//   charlen  (n,) characteristic lengths [mm]
//   s1       out, (n, 6) stress [MPa]
__global__ void ccf3d_kernel_const(int n, const double* de, const double* s0, double* sv,
                                   double dt, const double* charlen, double* s1)
{
    int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= n) return;
    double d[6], a[6], b[6], v[31];
    for (int i = 0; i < 6; ++i) { d[i] = de[6*k + i]; a[i] = s0[6*k + i]; }
    for (int i = 0; i < 31; ++i) v[i] = sv[31*k + i];
    ccf3d_vumat(c_props, d, a, v, dt, charlen[k], b);
    for (int i = 0; i < 6; ++i) s1[6*k + i] = b[i];
    for (int i = 0; i < 31; ++i) sv[31*k + i] = v[i];
}

// ccf3d_kernel_param: as ccf3d_kernel_const with the props p passed by value as a kernel
// parameter (sizeof(CCF3DProps) bytes).
__global__ void ccf3d_kernel_param(const CCF3DProps p, int n, const double* de,
                                   const double* s0, double* sv, double dt,
                                   const double* charlen, double* s1)
{
    int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= n) return;
    double d[6], a[6], b[6], v[31];
    for (int i = 0; i < 6; ++i) { d[i] = de[6*k + i]; a[i] = s0[6*k + i]; }
    for (int i = 0; i < 31; ++i) v[i] = sv[31*k + i];
    ccf3d_vumat(p, d, a, v, dt, charlen[k], b);
    for (int i = 0; i < 6; ++i) s1[6*k + i] = b[i];
    for (int i = 0; i < 31; ++i) sv[31*k + i] = v[i];
}
