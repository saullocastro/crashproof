// =======================================================================================
// fex_contact_loops.h: the CPU (OpenMP) loops of the TYPE25, TYPE24 (keep) and TYPE7 contacts, compiled without torch
// headers in fex_contact_loops.cpp and fex_contact7_loops.cpp and called by the binding fex_contact_cpu.cpp.
// =======================================================================================
#pragma once
#include "fex_contact7.h"

namespace fexc {
void loop_broad(const PassArrays& A, const NodeArrays& N, const Grid& g, int mode, int32_t* cnt,
                const int32_t* cptr, int32_t* cj, bool keep);
void loop_secondary(const T25Params& P, const PassArrays& A, const NodeArrays& N, double dt, double alpha,
                    double dtK, bool keep);
void loop_announce(const T25Params& P, const PassArrays& A, const NodeArrays& N, double dt, double alpha, double dtK, bool keep);
void loop_gather(const GatherArrays& G, const PassArrays* ps, const NodeArrays& N);
void loop7_secondary(const T7Params& P, const PassArrays& A, const Pass7& E, const NodeArrays& N, double dt, double alpha);
void loop7_gather(const GatherArrays& G, const PassArrays& A, const Pass7& E, const NodeArrays& N);
}  // namespace fexc
