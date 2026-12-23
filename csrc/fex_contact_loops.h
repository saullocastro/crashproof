// =======================================================================================
// fex_contact_loops.h: the CPU (OpenMP) loops of the TYPE25 contact, compiled without torch
// headers in fex_contact_loops.cpp and called by the binding fex_contact_cpu.cpp.
// =======================================================================================
#pragma once
#include "fex_contact.h"

namespace fexc {
void loop_broad(const PassArrays& A, const NodeArrays& N, const Grid& g, int mode, int32_t* cnt,
                const int32_t* cptr, int32_t* cj);
void loop_secondary(const T25Params& P, const PassArrays& A, const NodeArrays& N, double dt, double alpha,
                    double dtK);
void loop_gather(const GatherArrays& G, const PassArrays* ps, const NodeArrays& N);
}  // namespace fexc
