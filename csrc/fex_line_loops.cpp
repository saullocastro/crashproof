// fex_line_loops.cpp: CPU loops of the line blocks, see fex_line_loops.h
#include "fex_line_loops.h"

namespace {
constexpr int NPAR = 256;     // elements below which a loop runs on one thread
// gather: node sums of the rows fe (gather_line) of a block of ne elements.
// Notes: static OpenMP schedule, fixed order of the rows of a node.
// References:
//   beam.py, _BeamKinematics._damp_and_assemble (torch reference).
template <class A>
void gather(const A& S, int nc, double* mint, int ne) {
#pragma omp parallel for schedule(static) if (ne > NPAR)
    for (int j = 0; j < S.nb; j++) fexl::gather_line(S.nlist, S.nptr, S.nadj, S.fe, nc, S.fint, mint, j);
}
}  // namespace

namespace fexl {
// loop_truss: forces of a Truss block.
// Notes: static OpenMP schedule, then the node gather.
// References:
//   truss.py, Truss.forces (torch reference).
void loop_truss(const TrussParams& P, const TrussArrays& S, double dt, double alpha) {
#pragma omp parallel for schedule(static) if (P.ne > NPAR)
    for (int e = 0; e < P.ne; e++) truss_element(P, S, e, dt, alpha);
    gather(S, 3, nullptr, P.ne);
}
// loop_truss_dt: element time steps of a Truss block.
// Notes: writes S.dte.
// References:
//   truss.py, Truss.stable_dt_current (torch reference).
void loop_truss_dt(const TrussParams& P, const TrussArrays& S) {
#pragma omp parallel for schedule(static) if (P.ne > NPAR)
    for (int e = 0; e < P.ne; e++) truss_dt(P, S, e);
}
// loop_beam: forces of a Beam block.
// Notes: static OpenMP schedule, then the node gather.
// References:
//   beam.py, Beam.forces (torch reference).
void loop_beam(const BeamParams& P, const BeamArrays& S, const BeamState& Z, double dt) {
#pragma omp parallel for schedule(static) if (P.c.ne > NPAR)
    for (int e = 0; e < P.c.ne; e++) beam_element(P, S, Z, e, dt);
    gather(S, 6, S.mint, P.c.ne);
}
// loop_beam_dt: element time steps of a Beam block.
// Notes: writes S.dte.
// References:
//   beam.py, Beam.stable_dt_current (torch reference).
void loop_beam_dt(const BeamParams& P, const BeamArrays& S) {
#pragma omp parallel for schedule(static) if (P.c.ne > NPAR)
    for (int e = 0; e < P.c.ne; e++) beam_dt(P, S, e);
}
// loop_fibre: forces of a FibreBeam block.
// Notes: static OpenMP schedule, then the node gather.
// References:
//   fibre_beam.py, FibreBeam.forces (torch reference).
void loop_fibre(const FibreParams& P, const BeamArrays& S, const FibreState& Z, double dt, double alpha) {
#pragma omp parallel for schedule(static) if (P.c.ne * P.np > NPAR)
    for (int e = 0; e < P.c.ne; e++) fibre_element(P, S, Z, e, dt, alpha);
    gather(S, 6, S.mint, P.c.ne);
}
// loop_fibre_dt: element time steps of a FibreBeam block.
// Notes: writes S.dte.
// References:
//   fibre_beam.py, FibreBeam.stable_dt_current (torch reference).
void loop_fibre_dt(const FibreParams& P, const BeamArrays& S, const FibreState& Z) {
#pragma omp parallel for schedule(static) if (P.c.ne > NPAR)
    for (int e = 0; e < P.c.ne; e++) fibre_dt(P, S, Z, e);
}
// loop_spring: forces of a Spring4 or Spring13 block.
// Notes: static OpenMP schedule, then the node gather.
// References:
//   spring.py, Spring4.forces, Spring13.forces (torch reference).
void loop_spring(const SpringParams& P, const SpringArrays& S, double dt) {
#pragma omp parallel for schedule(static) if (P.ne > NPAR)
    for (int e = 0; e < P.ne; e++) spring_element(P, S, e, dt);
    gather(S, P.nd == 1 ? 3 : 6, S.mint, P.ne);
}
// loop_spring_dt: element time steps of a spring block.
// Notes: writes S.dte.
// References:
//   spring.py, Spring13.stable_dt_current (torch reference).
void loop_spring_dt(const SpringParams& P, const SpringArrays& S) {
#pragma omp parallel for schedule(static) if (P.ne > NPAR)
    for (int e = 0; e < P.ne; e++) spring_dt(P, S, e);
}
}  // namespace fexl
