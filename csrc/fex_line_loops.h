// =======================================================================================
// fex_line_loops.h: CPU loops of the line blocks (fex_line.h).
//
// The loops are compiled without torch headers (fex_line_loops.cpp) and called by the binding
// fex_line_cpu.cpp: element loop, node gather and time steps of each block kind. Each element writes only
// its own state and rows of fe, each node only its own sums: the result does not depend on the threads.
// =======================================================================================
#pragma once
#include "fex_line.h"
#include "fex_joint.h"
#include "fex_cohcon.h"
#include "fex_connector.h"

namespace fexl {

void loop_truss(const TrussParams& P, const TrussArrays& S, double dt, double alpha);
void loop_truss_dt(const TrussParams& P, const TrussArrays& S);
void loop_beam(const BeamParams& P, const BeamArrays& S, const BeamState& Z, double dt);
void loop_beam_dt(const BeamParams& P, const BeamArrays& S);
void loop_fibre(const FibreParams& P, const BeamArrays& S, const FibreState& Z, double dt, double alpha);
void loop_fibre_dt(const FibreParams& P, const BeamArrays& S, const FibreState& Z);
void loop_spring(const SpringParams& P, const SpringArrays& S, double dt);
void loop_spring_dt(const SpringParams& P, const SpringArrays& S);
// joints (fex_joint_loops.cpp)
void loop_tie(const TieParams& P, const TieArrays& S, double dt, double t1);
void loop_tie_dt(const TieParams& P, const TieArrays& S);
void loop_fast(const FastParams& P, const FastArrays& S, double dt, double t1);
void loop_fast_dt(const FastParams& P, const FastArrays& S);
void loop_cc(const CcParams& P, const CcArrays& S, double dt);
void loop_cc_rows(const CcParams& P, const CcArrays& S);
void loop_cc_dt(const CcParams& P, const CcArrays& S);
void loop_conn(const ConnParams& P, const ConnArrays& S, double dt);

}  // namespace fexl
