// =======================================================================================
// fex_shell_loops.h: the CPU (OpenMP) loops of the shell blocks, compiled in translation units
// without torch headers (fex_shell_loops0.cpp .. fex_shell_loops3.cpp, one per LAY of
// shell_element, from fex_shell_loops.inc) and called by the binding fex_shell_cpu.cpp.
// =======================================================================================
#pragma once
#include "fex_shell.h"

namespace fexs {
// element loop with shell_element<LAY>
template <int LAY>
void loop_shell(const ShellParams& P, const ShellArrays& S, double dt, double alpha);
// node gather and element time steps (fex_shell_loops0.cpp)
void loop_shell_gather(const ShellArrays& S);
void loop_shell_dt(const ShellParams& P, const ShellArrays& S);
}  // namespace fexs
