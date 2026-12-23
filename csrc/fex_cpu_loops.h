// fex_cpu_loops.h: the CPU increment loop of fex_core.h, compiled without torch headers in
// fex_cpu_loops.cpp and called by the binding fex_cpu.cpp.
#pragma once
#include "fex_core.h"

namespace fex {
// n_inc increments (see advance in fex_cpu.cpp); t and dt_prev are updated
void loop_advance(const Arrays& A, const Mats& M, double& t, double& dt_prev, double dt, double T_amp,
                  int64_t n_inc);
}  // namespace fex
