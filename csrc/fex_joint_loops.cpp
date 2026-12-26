// fex_joint_loops.cpp: CPU loops of the joints (fex_joint.h), see fex_line_loops.h
#include "fex_line_loops.h"

namespace {
constexpr int NPAR = 64;      // joints below which a loop runs on one thread
}  // namespace

namespace fexl {
// loop_tie: forces of a TiedType2Rupture block.
// Notes: static OpenMP schedule, then the node gather.
// References:
//   tied_rupture.py, TiedType2Rupture.forces (torch reference).
void loop_tie(const TieParams& P, const TieArrays& S, double dt, double t1) {
#pragma omp parallel for schedule(static) if (P.ns > NPAR)
    for (int e = 0; e < P.ns; e++) tie_element(P, S, e, dt, t1);
#pragma omp parallel for schedule(static) if (P.ns > NPAR)
    for (int j = 0; j < S.nb; j++) gather_joint(S.nlist, S.nptr, S.nadj, S.fe, 1., S.fint, j);
}
// loop_tie_dt: time steps of a TiedType2Rupture block.
// Notes: writes S.dte.
// References:
//   tied_rupture.py, TiedType2Rupture.stable_dt_current (torch reference).
void loop_tie_dt(const TieParams& P, const TieArrays& S) {
#pragma omp parallel for schedule(static) if (P.ns > NPAR)
    for (int e = 0; e < P.ns; e++) tie_dt(S, e);
}
// loop_fast: forces of a Fasteners block.
// Notes: couplings, connectors, then the node gather; static OpenMP schedules.
// References:
//   fastener.py, Fasteners.forces (torch reference).
void loop_fast(const FastParams& P, const FastArrays& S, double dt, double t1) {
#pragma omp parallel for schedule(static) if (P.nc > NPAR)
    for (int c = 0; c < P.nc; c++) coupling_update(P, S, c);
#pragma omp parallel for schedule(static) if (P.ne > NPAR)
    for (int e = 0; e < P.ne; e++) fastener_element(P, S, e, dt, t1);
#pragma omp parallel for schedule(static) if (P.ne > NPAR)
    for (int j = 0; j < S.nb; j++) gather_joint(S.nlist, S.nptr, S.nadj, S.Fn, -1., S.fint, j);
}
// loop_fast_dt: time steps of a Fasteners block.
// Notes: couplings, then connectors; writes S.dte.
// References:
//   fastener.py, Fasteners._dt (torch reference).
void loop_fast_dt(const FastParams& P, const FastArrays& S) {
#pragma omp parallel for schedule(static) if (P.nc > NPAR)
    for (int c = 0; c < P.nc; c++) coupling_dt(P, S, c);
#pragma omp parallel for schedule(static) if (P.ne > NPAR)
    for (int e = 0; e < P.ne; e++) fastener_dt(P, S, e);
}
}  // namespace fexl
