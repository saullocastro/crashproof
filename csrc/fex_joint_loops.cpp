// fex_joint_loops.cpp: CPU loops of the joints (fex_joint.h, fex_cohcon.h), see fex_line_loops.h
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
// loop_cc: forces of a CohesiveContact block.
// Notes: pairs, then the node gathers of the forces (with the bonded flags) and of the moments; static OpenMP schedules.
// References:
//   cohesive_contact.py, CohesiveContact.forces (torch reference).
void loop_cc(const CcParams& P, const CcArrays& S, double dt) {
#pragma omp parallel for schedule(static) if (P.ne > NPAR)
    for (int e = 0; e < P.ne; e++) cc_pair(P, S, e, dt);
#pragma omp parallel for schedule(static) if (P.ne > NPAR)
    for (int j = 0; j < S.nb; j++) cc_gather(P, S, j);
    if (!S.mint) return;
#pragma omp parallel for schedule(static) if (P.ne > NPAR)
    for (int j = 0; j < S.nr; j++) cc_gather_m(P, S, j);
}
// loop_cc_rows: row sums of the time step of a CohesiveContact block.
// Notes: writes S.lamt and S.lamr at the nodes of the block; S.fe and S.mom are work arrays.
// References:
//   cohesive_contact.py, CohesiveContact._row_sums (torch reference).
void loop_cc_rows(const CcParams& P, const CcArrays& S) {
#pragma omp parallel for schedule(static) if (P.ne > NPAR)
    for (int e = 0; e < P.ne; e++) cc_sums(P, S, e, S.fe + (int64_t)3 * P.Lf * e, S.mom + 6 * e);
#pragma omp parallel for schedule(static) if (P.ne > NPAR)
    for (int j = 0; j < S.nb; j++) cc_lam(S, j);
#pragma omp parallel for schedule(static) if (P.ne > NPAR)
    for (int j = 0; j < S.nr; j++) cc_lam_r(P, S, j);
}
// loop_cc_dt: time steps of a CohesiveContact block from its row sums.
// Notes: writes S.dte.
// References:
//   cohesive_contact.py, CohesiveContact._dt_pairs (torch reference).
void loop_cc_dt(const CcParams& P, const CcArrays& S) {
#pragma omp parallel for schedule(static) if (P.ne > NPAR)
    for (int e = 0; e < P.ne; e++) cc_dt(P, S, e);
}
// loop_conn: forces of a Connectors block.
// Notes: connectors, then the node gathers of the forces and of the moments; static OpenMP schedules.
// References:
//   connector.py, Connectors.forces (torch reference).
void loop_conn(const ConnParams& P, const ConnArrays& S, double dt) {
#pragma omp parallel for schedule(static) if (P.ne > NPAR)
    for (int e = 0; e < P.ne; e++) connector_element(P, S, e, dt);
#pragma omp parallel for schedule(static) if (P.ne > NPAR)
    for (int j = 0; j < S.nb; j++) {
        gather_joint(S.nlist, S.nptr, S.nadj, S.fe, 1., S.fint, j);
        gather_joint(S.nlist, S.nptr, S.nadj, S.me, 1., S.mint, j);
    }
}
}  // namespace fexl
