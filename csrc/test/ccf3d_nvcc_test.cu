// Compile check of csrc/ccf3d.cuh with nvcc (register count):
// nvcc -arch=sm_80 -std=c++11 -Xptxas -v -c ccf3d_nvcc_test.cu
#include "../ccf3d.cuh"

__constant__ CCF3DProps c_props;

// one thread per material point, props in constant memory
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

// props passed by value as a kernel parameter (sizeof(CCF3DProps) bytes)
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
