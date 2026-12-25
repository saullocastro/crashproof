// fex_solid_loops_pt.inc: CPU loops of one kind of point solid (FEX_PT_NEN, FEX_PT_NG), see fex_solid_loops.h
#include "fex_solid_loops.h"

namespace fexv {
// loop_pt_kind: CPU loop of pt_element for one kind of point solid (NEN nodes, NG points).
// Parameters:
//   phase  0 the whole element; 1, 2 the two element passes of the nodal pressure
// Notes: Static OpenMP schedule; each element writes only its own state and rows fe.
// References:
//   tetpenta.py, _PointSolid.forces (torch reference).
template <int NEN, int NG>
void loop_pt_kind(const PtParams& P, const PtArrays& S, double dt, double alpha, int phase) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++)
        pt_element<NEN, NG>(P, S, e, fexb::inc_of<2>(S, S.dtv, e, 0, dt), fexb::inc_of<2>(S, S.dtv, e, 1, alpha), phase);
}
// loop_pt_kind_dt: CPU loop of pt_dt for one kind of point solid (NEN nodes, NG points).
// Notes: Static OpenMP schedule; writes S.dte.
// References:
//   tetpenta.py, _PointSolid.stable_dt_current (torch reference).
template <int NEN, int NG>
void loop_pt_kind_dt(const PtParams& P, const PtArrays& S) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) pt_dt<NEN, NG>(P, S, e);
}
template void loop_pt_kind<FEX_PT_NEN, FEX_PT_NG>(const PtParams&, const PtArrays&, double, double, int);
template void loop_pt_kind_dt<FEX_PT_NEN, FEX_PT_NG>(const PtParams&, const PtArrays&);
}  // namespace fexv
