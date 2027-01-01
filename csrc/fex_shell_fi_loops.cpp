// fex_shell_fi_loops.cpp: loops of Shell4FI with the instruction set of the compiler flags (two lanes), and
// the node gather, see fex_shell_fi_loops.h
#include <omp.h>
#include <algorithm>
#include <cstdint>
#include "fex_shell_fi_loops.h"
#define FEX_FI_NS fi_scalar
#include "fex_shell_fi_loops.inc"
#undef FEX_FI_NS
#define FEX_FI_NS fi_base
#define FEX_VL 2
#include "fex_shell_fi_loops.inc"

namespace fexs {
// fi_gather: node gather of the block, one OpenMP iteration per node (gather_node)
void fi_gather(const ShellArrays& S) {
#pragma omp parallel for schedule(static)
    for (int j = 0; j < S.nb; j++) gather_node(S, j);
}
}  // namespace fexs
