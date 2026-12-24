// fex_shell_tloops0.cpp: CPU element loop of the three-node shell with LAY = 0, see fex_shell_loops.h
#define FEX_LAY 0
#include "fex_shell_tloops.inc"

namespace fexs {
// loop_tri_dt: time steps of the three-node elements of the block (tri_dt).
void loop_tri_dt(const ShellParams& P, const ShellArrays& S) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) tri_dt(P, S, e);
}
}  // namespace fexs
