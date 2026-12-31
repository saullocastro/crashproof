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
// loop_conn_parts: bounds of the connectors alone and their sums at the nodes.
// Notes: couplings, connectors, nodes; static OpenMP schedules.
// References:
//   connector.py, Connectors.joint_part (torch reference).
void loop_conn_parts(const ConnParams& P, const ConnArrays& S, const ConnDt& D) {
#pragma omp parallel for schedule(static) if (D.ne > 1000)
    for (int c = 0; c < D.nc; c++) {
        double s[NCOMP] = {0.};
        for (int e = D.cptr[c]; e < D.cptr[c + 1]; e++) comp_terms(D, S, c, e, s);
        comp_close(D, c, s);
    }
#pragma omp parallel for schedule(static) if (P.ne > NPAR)
    for (int e = 0; e < P.ne; e++) connector_part(P, S, D, e);
#pragma omp parallel for schedule(static) if (D.nq > 5000)
    for (int j = 0; j < D.nq; j++) connector_node(D, j);
}
// loop_conn_steps: time steps of the connectors from the bounds lam (elements) + more (joints) at the nodes.
// Notes: writes D.dte.
// References:
//   connector.py, Connectors.stable_dt_current (torch reference).
void loop_conn_steps(const ConnParams& P, const ConnDt& D, const double* lam, const double* more) {
#pragma omp parallel for schedule(static) if (P.ne > NPAR)
    for (int e = 0; e < P.ne; e++) {
        double l = 0., m = 0.;
        for (int k = D.rptr[e]; k < D.rptr[e + 1]; k++) {
            const int n = D.rnodes[k];
            const double x = lam[n] + more[n];
            l = x > l || x != x ? x : l;
            m = D.mun[n] > m ? D.mun[n] : m;
        }
        D.dte[e] = connector_step(l, m);
    }
}
// loop_node_bounds: node_bound for n nodes.
// Notes: static OpenMP schedule.
// References:
//   fused_joint.py, NodeBounds (torch reference).
void loop_node_bounds(const double* dt, const int32_t* nodes, const int32_t* ptr, const int32_t* rows, double* lam, bool first, int n) {
#pragma omp parallel for schedule(static) if (n > 2000)
    for (int j = 0; j < n; j++) node_bound(dt, nodes, ptr, rows, lam, first, j);
}
}  // namespace fexl
