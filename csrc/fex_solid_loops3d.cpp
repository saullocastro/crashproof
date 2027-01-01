// fex_solid_loops3d.cpp: CPU loops of the solid blocks, see fex_solid_loops.h
#include "fex_solid_loops.h"

namespace fexv {
// loop_hex: CPU loop of hex_element over the elements of a Hex8R block (loop_hex_foam for a foam or honeycomb).
// Notes: Static OpenMP schedule; each element writes only its own state and rows fe.
// References:
//   hex8r.py, Hex8R.forces (torch reference).
void loop_hex(const HexParams& P, const HexArrays& S, double dt, double alpha) {
    if (P.m.type >= 4) return loop_hex_foam(P, S, dt, alpha);
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++)
        hex_element(P, S, e, fexb::inc_of<2>(S, S.dtv, e, 0, dt), fexb::inc_of<2>(S, S.dtv, e, 1, alpha));
}
// loop_hex_foam: CPU loop of hex_element<true> (Hex8R with a foam or honeycomb).
// Notes: Static OpenMP schedule; each element writes only its own state and rows fe.
// References:
//   hex8r.py, Hex8R.forces; foam.py, TabulatedFoam.update, Honeycomb.update (torch reference).
void loop_hex_foam(const HexParams& P, const HexArrays& S, double dt, double alpha) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++)
        hex_element<true>(P, S, e, fexb::inc_of<2>(S, S.dtv, e, 0, dt), fexb::inc_of<2>(S, S.dtv, e, 1, alpha));
}
// loop_hex_dt: CPU loop of hex_dt (element time steps of Hex8R).
// Notes: Static OpenMP schedule; writes S.dte.
// References:
//   hex8r.py, Hex8R._stable_dt_current (torch reference).
void loop_hex_dt(const HexParams& P, const HexArrays& S) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) hex_dt(P, S, e);
}
// loop_tsh: CPU loop of tsh_element over the elements of a TShell8 block.
// Notes: Static OpenMP schedule; each element writes only its own state and rows fe.
// References:
//   tshell.py, TShell8.forces (torch reference).
void loop_tsh(const TshParams& P, const TshArrays& S, double dt, double alpha) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++)
        tsh_element(P, S, e, fexb::inc_of<2>(S, S.dtv, e, 0, dt), fexb::inc_of<2>(S, S.dtv, e, 1, alpha));
}
// loop_tsh_dt: CPU loop of tsh_dt (element time steps of TShell8).
// Notes: Static OpenMP schedule; writes S.dte.
// References:
//   tshell.py, TShell8.stable_dt_current (torch reference).
void loop_tsh_dt(const TshParams& P, const TshArrays& S) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) tsh_dt(P, S, e);
}
// loop_tet: CPU loop of tet_element over the elements of a Tet4 block (element pressure).
// Notes: Static OpenMP schedule; each element writes only its own state and rows fe.
// References:
//   tetpenta.py, _PointSolid.forces (torch reference).
void loop_tet(const TetParams& P, const TetArrays& S, double dt, double alpha) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++)
        tet_element(P, S, e, fexb::inc_of<2>(S, S.dtv, e, 0, dt), fexb::inc_of<2>(S, S.dtv, e, 1, alpha));
}
// loop_tet_foam: CPU loop of tet_element<true> (Tet4 with a foam or honeycomb).
// Notes: Static OpenMP schedule; each element writes only its own state and rows fe.
// References:
//   tetpenta.py, _PointSolid.forces (torch reference).
//   foam.py, TabulatedFoam.update, Honeycomb.update (torch reference).
void loop_tet_foam(const TetParams& P, const TetArrays& S, double dt, double alpha) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++)
        tet_element<true>(P, S, e, fexb::inc_of<2>(S, S.dtv, e, 0, dt), fexb::inc_of<2>(S, S.dtv, e, 1, alpha));
}
// loop_tet_dt: CPU loop of tet_dt (element time steps of Tet4).
// Notes: Static OpenMP schedule; writes S.dte.
// References:
//   tetpenta.py, _PointSolid.stable_dt_current (torch reference).
void loop_tet_dt(const TetParams& P, const TetArrays& S) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) tet_dt(P, S, e);
}
// loop_coh: CPU loop of coh_element over the elements of a Cohesive8 block.
// Notes: Static OpenMP schedule; each element writes only its own state and rows fe.
// References:
//   cohesive.py, Cohesive8.forces (torch reference).
void loop_coh(const CohParams& P, const CohArrays& S) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) coh_element(P, S, e);
}
// loop_coh_dt: element time steps of a Cohesive8 block, three loops.
// Notes:
//   Row contributions per element (coh_rows), their sums S_I at the nodes (gather1) and the
//   smallest 2 sqrt(m_I / S_I) of each element (coh_dt).
// References:
//   cohesive.py, Cohesive8.stable_dt_current (torch reference).
void loop_coh_dt(const CohParams& P, const CohArrays& S) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) coh_rows(P, S, e);
#pragma omp parallel for schedule(static)
    for (int j = 0; j < S.nb; j++) gather1(S.nlist, S.nptr, S.nadj, S.rows, S.S, j);
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) coh_dt(S, e);
}
// loop_gather3: CPU loop of gather3 over the nb block nodes (element rows fe added to fint).
// Notes: Each node sums in the fixed order of nadj, so the result does not depend on the threads.
// References:
//   hex8r.py, Hex8R.forces (torch reference, its index_add of the element forces).
void loop_gather3(const int32_t* nlist, const int32_t* nptr, const int32_t* nadj, const double* fe, double* fint,
                  int nb) {
#pragma omp parallel for schedule(static)
    for (int j = 0; j < nb; j++) gather3(nlist, nptr, nadj, fe, fint, j);
}
// loop_pt: CPU loops of a point-solid block (P.kind 0 Tet4, 1 Tet10M, 2 Penta6).
// Notes:
//   With nodal pressure (Tet4) three passes: elements to the material pressure (phase 1), the
//   pressure averaged at the nodes, elements with it (phase 2); otherwise one pass (phase 0).
//   part 0 runs all of it; 1 stops after the average at the nodes and 2 continues from there, so
//   that a decomposed run can complete S.pa at the nodes it shares with other processes.
// References:
//   tetpenta.py, _PointSolid.forces, Tet4._pressure_for_forces (torch reference).
void loop_pt(PtLoop el, const PtParams& P, const PtArrays& S, double dt, double alpha, int part) {
    if (P.nodal) {
        if (part != 2) {
            el(P, S, dt, alpha, 1);
#pragma omp parallel for schedule(static)
            for (int j = 0; j < S.nb; j++) pt_nodal_pressure(S, P.nen, j);
        }
        if (part != 1) el(P, S, dt, alpha, 2);
    } else {
        el(P, S, dt, alpha, 0);
    }
}
// pt_loop: scalar element loop of a kind of point solid.
// Notes: dispatch only; the vector loops of the tetrahedra have the same arguments (hv_*::loop_pt).
// References: none (dispatch).
PtLoop pt_loop(int kind) {
    return kind == 0 ? loop_pt_kind<4, 1> : (kind == 1 ? loop_pt_kind<10, 4> : (kind == 3 ? loop_pt_kind<11, 4> : loop_pt_kind<6, 6>));
}
// loop_pt_dt: element time steps of a point-solid block, by the loop of its kind.
// Notes: Dispatch on P.kind; writes S.dte.
// References:
//   tetpenta.py, _PointSolid.stable_dt_current (torch reference).
void loop_pt_dt(const PtParams& P, const PtArrays& S) {
    if (P.kind == 0) loop_pt_kind_dt<4, 1>(P, S);
    else if (P.kind == 1) loop_pt_kind_dt<10, 4>(P, S);
    else if (P.kind == 3) loop_pt_kind_dt<11, 4>(P, S);
    else loop_pt_kind_dt<6, 6>(P, S);
}
}  // namespace fexv
