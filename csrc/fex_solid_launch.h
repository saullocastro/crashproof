// =======================================================================================
// fex_solid_launch.h: host launch functions of the CUDA kernels of the solid blocks.
//
// The kernels are compiled in translation units without torch headers (fex_solid_k3d.cu:
// Hex8R, Cohesive8, TShell8, Tet4 and the node gathers; fex_solid_kpt4.cu, _kpt10.cu, _kpt6.cu:
// the point solids Tet4 with nodal pressure, Tet10M, Penta6, one element kind each), which
// nvcc compiles in parallel; the torch binding (fex_solid_cuda.cpp) is host C++ and calls these
// functions on the current torch stream. Splitting the module this way changes no arithmetic:
// every element kernel inlines the same element routine of fex_solid.h once (the increment and
// strain-rate filter coefficient come either as values or, in the device-time mode, from
// device memory dtv = [dt, alpha]). The caller checks the launch (C10_CUDA_KERNEL_LAUNCH_CHECK).
// =======================================================================================
#pragma once
#include <cuda_runtime.h>
#include "fex_solid.h"

namespace fexv {

// element loop (forces; dtv null: dt, alpha) and node gather of each block kind
void launch_hex(const HexParams& P, const HexArrays& S, double dt, double alpha, const double* dtv, int be,
                int bn, cudaStream_t st);
// Hex8R and Tet4 with a foam or honeycomb material (P.m.type 4, 5; fex_solid_kfoam.cu)
void launch_hex_foam(const HexParams& P, const HexArrays& S, double dt, double alpha, const double* dtv, int be,
                     int bn, cudaStream_t st);
void launch_tet_foam(const TetParams& P, const TetArrays& S, double dt, double alpha, const double* dtv, int be,
                     int bn, cudaStream_t st);
void launch_hex_dt(const HexParams& P, const HexArrays& S, int be, cudaStream_t st);
void launch_coh(const CohParams& P, const CohArrays& S, int be, int bn, cudaStream_t st);
void launch_coh_dt(const CohParams& P, const CohArrays& S, int be, int bn, cudaStream_t st);
void launch_tsh(const TshParams& P, const TshArrays& S, double dt, double alpha, const double* dtv, int be,
                int bn, cudaStream_t st);
void launch_tsh_dt(const TshParams& P, const TshArrays& S, int be, cudaStream_t st);
void launch_tet(const TetParams& P, const TetArrays& S, double dt, double alpha, const double* dtv, int be,
                int bn, cudaStream_t st);
void launch_tet_dt(const TetParams& P, const TetArrays& S, int be, cudaStream_t st);
// point solids: P.kind 0 Tet4 (nodal pressure), 1 Tet10M, 2 Penta6
// (part 0; 1 up to the nodal pressure, 2 from there: decomposed runs)
void launch_pt(const PtParams& P, const PtArrays& S, double dt, double alpha, const double* dtv, int be, int bn,
               cudaStream_t st, int part = 0);
void launch_pt_dt(const PtParams& P, const PtArrays& S, int be, cudaStream_t st);
// the node gather of the element rows fe (all block kinds)
void launch_gather3(const int32_t* nlist, const int32_t* nptr, const int32_t* nadj, const double* fe,
                    double* fint, int nb, int bn, cudaStream_t st);
// per element kind of the point solids (fex_solid_kpt*.cu)
void launch_pt4(const PtParams& P, const PtArrays& S, double dt, double alpha, const double* dtv, int phase,
                int be, cudaStream_t st);
void launch_pt10(const PtParams& P, const PtArrays& S, double dt, double alpha, const double* dtv, int phase,
                 int be, cudaStream_t st);
void launch_pt11(const PtParams& P, const PtArrays& S, double dt, double alpha, const double* dtv, int phase,
                 int be, cudaStream_t st);
void launch_pt6(const PtParams& P, const PtArrays& S, double dt, double alpha, const double* dtv, int phase,
                int be, cudaStream_t st);
void launch_pt4_dt(const PtParams& P, const PtArrays& S, int be, cudaStream_t st);
void launch_pt10_dt(const PtParams& P, const PtArrays& S, int be, cudaStream_t st);
void launch_pt11_dt(const PtParams& P, const PtArrays& S, int be, cudaStream_t st);
void launch_pt6_dt(const PtParams& P, const PtArrays& S, int be, cudaStream_t st);

}  // namespace fexv
