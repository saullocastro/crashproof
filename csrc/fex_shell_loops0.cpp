// fex_shell_loops0.cpp: CPU element loop, node gather and time step of LAY = 0 (point materials), see fex_shell_loops.h
#define FEX_LAY 0
#include "fex_shell_loops.inc"

namespace fexs {
// loop_shell_gather: node gather of the block, one OpenMP iteration per node (gather_node).
void loop_shell_gather(const ShellArrays& S) {
#pragma omp parallel for schedule(static)
    for (int j = 0; j < S.nb; j++) gather_node(S, j);
}
// loop_shell_dt: time steps of the elements of the block (shell_dt).
void loop_shell_dt(const ShellParams& P, const ShellArrays& S) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) shell_dt(P, S, e);
}
}  // namespace fexs
