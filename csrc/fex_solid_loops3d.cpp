// fex_solid_loops3d.cpp: CPU loops of the solid blocks, see fex_solid_loops.h
#include "fex_solid_loops.h"

namespace fexv {
void loop_hex(const HexParams& P, const HexArrays& S, double dt, double alpha) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) hex_element(P, S, e, dt, alpha);
}
void loop_hex_foam(const HexParams& P, const HexArrays& S, double dt, double alpha) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) hex_element<true>(P, S, e, dt, alpha);
}
void loop_hex_dt(const HexParams& P, const HexArrays& S) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) hex_dt(P, S, e);
}
void loop_tsh(const TshParams& P, const TshArrays& S, double dt, double alpha) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) tsh_element(P, S, e, dt, alpha);
}
void loop_tsh_dt(const TshParams& P, const TshArrays& S) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) tsh_dt(P, S, e);
}
void loop_tet(const TetParams& P, const TetArrays& S, double dt, double alpha) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) tet_element(P, S, e, dt, alpha);
}
void loop_tet_foam(const TetParams& P, const TetArrays& S, double dt, double alpha) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) tet_element<true>(P, S, e, dt, alpha);
}
void loop_tet_dt(const TetParams& P, const TetArrays& S) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) tet_dt(P, S, e);
}
void loop_coh(const CohParams& P, const CohArrays& S) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) coh_element(P, S, e);
}
void loop_coh_dt(const CohParams& P, const CohArrays& S) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) coh_rows(P, S, e);
#pragma omp parallel for schedule(static)
    for (int j = 0; j < S.nb; j++) gather1(S.nlist, S.nptr, S.nadj, S.rows, S.S, j);
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) coh_dt(S, e);
}
void loop_gather3(const int32_t* nlist, const int32_t* nptr, const int32_t* nadj, const double* fe, double* fint,
                  int nb) {
#pragma omp parallel for schedule(static)
    for (int j = 0; j < nb; j++) gather3(nlist, nptr, nadj, fe, fint, j);
}
void loop_pt(const PtParams& P, const PtArrays& S, double dt, double alpha) {
    auto el = [&](int phase) {
        if (P.kind == 0) loop_pt_kind<4, 1>(P, S, dt, alpha, phase);
        else if (P.kind == 1) loop_pt_kind<10, 4>(P, S, dt, alpha, phase);
        else loop_pt_kind<6, 6>(P, S, dt, alpha, phase);
    };
    if (P.nodal) {
        el(1);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < S.nb; j++) pt_nodal_pressure(S, P.nen, j);
        el(2);
    } else {
        el(0);
    }
}
void loop_pt_dt(const PtParams& P, const PtArrays& S) {
    if (P.kind == 0) loop_pt_kind_dt<4, 1>(P, S);
    else if (P.kind == 1) loop_pt_kind_dt<10, 4>(P, S);
    else loop_pt_kind_dt<6, 6>(P, S);
}
}  // namespace fexv
