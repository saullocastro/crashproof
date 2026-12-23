// fex_solid_loops_pt.inc: CPU loops of one kind of point solid (FEX_PT_NEN, FEX_PT_NG), see fex_solid_loops.h
#include "fex_solid_loops.h"

namespace fexv {
template <int NEN, int NG>
void loop_pt_kind(const PtParams& P, const PtArrays& S, double dt, double alpha, int phase) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) pt_element<NEN, NG>(P, S, e, dt, alpha, phase);
}
template <int NEN, int NG>
void loop_pt_kind_dt(const PtParams& P, const PtArrays& S) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) pt_dt<NEN, NG>(P, S, e);
}
template void loop_pt_kind<FEX_PT_NEN, FEX_PT_NG>(const PtParams&, const PtArrays&, double, double, int);
template void loop_pt_kind_dt<FEX_PT_NEN, FEX_PT_NG>(const PtParams&, const PtArrays&);
}  // namespace fexv
