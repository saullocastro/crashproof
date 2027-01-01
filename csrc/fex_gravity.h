// =======================================================================================
// fex_gravity.h: weight of the nodes of a model as device code shared by the CPU and CUDA builds of the rigid extension
// (fex_rigid_cpu.cpp, fex_rigid_cuda.cpp).
//
// Port of the torch reference, which holds the theory: crashproof/explicit/from_radioss.py (_Gravity), from_abaqus.py
// (ElementGravity), with the sum of CrashSolver.step: f_i += F_i a(t), F_i the weight of node i for the amplitude 1.
// A node appears once, so the loop has no sums and its result does not depend on the number of threads.
// =======================================================================================
#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define FEX_HD __host__ __device__
#else
#define FEX_HD
#endif

namespace fexw {

// WeightArrays: the nodes with weight, each once.
struct WeightArrays {
    int n, dof;               // nodes, direction 0-2
    const int32_t* nodes;     // (n)
    const double* F;          // (n) forces for the amplitude 1
    const double* amp;        // amplitude at the end of the increment
    double* fext;             // (nn, 3) external forces of the solver
};

FEX_HD inline void weigh_node(const WeightArrays& W, int k) { W.fext[3 * (int64_t)W.nodes[k] + W.dof] += W.F[k] * W.amp[0]; }

}  // namespace fexw
