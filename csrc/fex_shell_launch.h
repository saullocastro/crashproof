// =======================================================================================
// fex_shell_launch.h: host launch functions of the CUDA kernels of the shell blocks.
//
// The kernels are compiled in translation units without torch headers: fex_shell_k0.cu ..
// fex_shell_k5.cu, one per LAY of shell_element (template fex_shell_k.cuh), which nvcc compiles in
// parallel; fex_shell_k0.cu also has the node gather and the element time step. The torch binding
// (fex_shell_cuda.cpp) is host C++ and calls these functions on the current torch stream. The
// increment and the filter coefficient come as values or, in the device-time mode, from device
// memory dtv = [dt, alpha]. The caller checks the launch (C10_CUDA_KERNEL_LAUNCH_CHECK).
// =======================================================================================
#pragma once
#include <cuda_runtime.h>
#include "fex_shell.h"

namespace fexs {
// element loop with shell_element<LAY> (dtv null: dt, alpha)
void launch_shell0(const ShellParams& P, const ShellArrays& S, double dt, double alpha, const double* dtv, int be,
                   cudaStream_t st);
void launch_shell1(const ShellParams& P, const ShellArrays& S, double dt, double alpha, const double* dtv, int be,
                   cudaStream_t st);
void launch_shell2(const ShellParams& P, const ShellArrays& S, double dt, double alpha, const double* dtv, int be,
                   cudaStream_t st);
void launch_shell3(const ShellParams& P, const ShellArrays& S, double dt, double alpha, const double* dtv, int be,
                   cudaStream_t st);
void launch_shell4(const ShellParams& P, const ShellArrays& S, double dt, double alpha, const double* dtv, int be,
                   cudaStream_t st);
void launch_shell5(const ShellParams& P, const ShellArrays& S, double dt, double alpha, const double* dtv, int be,
                   cudaStream_t st);
// three-node shell, tri_element<LAY> (fex_shell_t0.cu .. fex_shell_t5.cu)
void launch_tri0(const ShellParams& P, const ShellArrays& S, double dt, double alpha, const double* dtv, int be,
                 cudaStream_t st);
void launch_tri2(const ShellParams& P, const ShellArrays& S, double dt, double alpha, const double* dtv, int be,
                 cudaStream_t st);
void launch_tri4(const ShellParams& P, const ShellArrays& S, double dt, double alpha, const double* dtv, int be,
                 cudaStream_t st);
void launch_tri5(const ShellParams& P, const ShellArrays& S, double dt, double alpha, const double* dtv, int be,
                 cudaStream_t st);
void launch_tri_dt(const ShellParams& P, const ShellArrays& S, int be, cudaStream_t st);
void launch_shell_gather(const ShellArrays& S, int bn, cudaStream_t st);
void launch_shell_dt(const ShellParams& P, const ShellArrays& S, int be, cudaStream_t st);
}  // namespace fexs
