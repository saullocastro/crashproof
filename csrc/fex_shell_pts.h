// =======================================================================================
// fex_shell_pts.h: the points through the thickness of a shell element with J2 plasticity or PlyDamage plies, in the lanes of a vector (CPU).
//
// points: the loop over the points of resultants (fex_shell.h, LAY 0, Johnson-Cook hardening) with fi_j2 of fex_shell_fi.h in place of ps_update:
// the same return, to round-off. The plastic return costs most of the increment of a one-point shell, above all its powers, and glibc
// has no vector version of them. Compiled per instruction set (fex_shell_pts*.cpp, the same bits for each); the binding
// fex_shell_cpu.cpp puts the best one into ShellArrays::pts.
// plies: the points of the plies of a layered section with PlyDamage (Hashin or Puck), the operations of pd_update of fex_shell.h in the same
// order: the same bits. ShellArrays::plies.
// =======================================================================================
#pragma once
#include <cstring>
#include "fex_shell.h"

namespace fexs {
#define FEX_PTS_DECL(ns) namespace ns { \
    void points(const PSMat& M, int N, int nsv, const double* zeta, const double* wN, const double* wM, double t, const double* de, \
                const double* dk, double* sig, double* sv, double dt, double epsd, double alpha, bool dopf, PointSums& R); \
    void plies(const PlyMat& M, int n, int nsv, const double* zeta, const double* wN, const double* wM, double t, const double* de, \
               const double* dk, const double* cs, const double* sn, double* sig, double* sv, double dt, double lc, PlySums& R); }
FEX_PTS_DECL(pts_base)
FEX_PTS_DECL(pts_avx2)
FEX_PTS_DECL(pts_avx512)
}  // namespace fexs
