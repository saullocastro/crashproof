// =======================================================================================
// fex_shell_fi_loops.h: arrays of the fully integrated shell (Shell4FI) besides those of ShellArrays, and
// its CPU loops, compiled without torch headers: fex_shell_fi_loops.cpp (any processor; fi_scalar: one element at a
// time with the libm functions, the instance that CUDA compiles, for tests), _avx2.cpp and
// _avx512.cpp (x86-64, chosen at run time by the binding fex_shell4fi_cpu.cpp). The vector loops give the same bits.
// =======================================================================================
#pragma once
#include "fex_shell.h"

namespace fexs {
// State of the four Gauss points.
//   Ng, Mg (ne, 4, 3), Qg (ne, 4, 2)   resultants; Nel (ne, 4, 3) those without the numerical damping (the
//            array of Ng itself when dn = 0)
//   edamp (ne,)   work of the damping; taud (ne, 4)   drilling stress of the points, or drilling moments of the nodes (S.kdr)
//   nofilter      the strain rate is not filtered (alpha = 1 at every increment)
struct FiArrays {
    double *Ng, *Mg, *Qg, *Nel, *edamp, *taud;
    double* s4;       // (ne, 44) state of the kinematics 's4' (fex_shell_fi_s4.h), null for the others
    int nofilter;
};
// mat: MAT of fex_shell_fi.h
typedef void (*FiLoop)(const ShellParams&, const ShellArrays&, const FiArrays&, double, double, int);
typedef void (*FiDt)(const ShellParams&, const ShellArrays&);
#define FEX_FI_DECL(ns) namespace ns { \
    void loop(const ShellParams& P, const ShellArrays& S, const FiArrays& F, double dt, double alpha, int mat); \
    void loop_dt(const ShellParams& P, const ShellArrays& S); }
FEX_FI_DECL(fi_scalar)
FEX_FI_DECL(fi_base)
FEX_FI_DECL(fi_avx2)
FEX_FI_DECL(fi_avx512)
void fi_gather(const ShellArrays& S);
}  // namespace fexs
