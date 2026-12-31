// =======================================================================================
// fex_solid_loops.h: the CPU (OpenMP) loops of the solid blocks, compiled in translation units
// without torch headers (fex_solid_loops3d.cpp: Hex8R, Cohesive8, TShell8, Tet4, the gathers and
// the dispatch of the point solids; fex_solid_loops_pt4.cpp, _pt10.cpp, _pt6.cpp: one kind of point
// solid each, from fex_solid_loops_pt.inc) and called by the binding fex_solid_cpu.cpp.
// =======================================================================================
#pragma once
#include "fex_solid.h"

namespace fexv {
void loop_hex(const HexParams& P, const HexArrays& S, double dt, double alpha);
// mat_v_ok: whether the points of the material are vectors in the loops of fex_solid_v.h and fex_solid_pt_v.h (namespaces hv_*: instruction sets):
// elastic or J2 (Johnson-Cook, tabulated) without failure model and heating. Other materials are updated lane by lane there.
inline bool mat_v_ok(const SolidMat& M, int nsv) {
    return !M.x.fm && !M.x.therm && (M.type == 0 || (M.type == 1 && nsv >= 4));
}
#define FEX_HV_DECL(ns) namespace ns { void loop_gs_hex(const HexParams& P, const HexArrays& S, int what, double* rec, double t, double* m); \
                                       void loop_gs_pt(const PtParams& P, const PtArrays& S, int what, double* rec, double t, double* m); \
                                       void loop_hex(const HexParams& P, const HexArrays& S, double dt, double alpha); \
                                       void loop_hex_dt(const HexParams& P, const HexArrays& S); \
                                       void loop_pt(const PtParams& P, const PtArrays& S, double dt, double alpha, int phase); \
                                       void loop_pt_dt(const PtParams& P, const PtArrays& S); \
                                       void loop_tsh(const TshParams& P, const TshArrays& S, double dt, double alpha); \
                                       void loop_tsh_dt(const TshParams& P, const TshArrays& S); }
FEX_HV_DECL(hv_base)
FEX_HV_DECL(hv_avx2)
FEX_HV_DECL(hv_avx512)
// Hex8R and Tet4 with a foam or honeycomb material (P.m.type 4, 5)
void loop_hex_foam(const HexParams& P, const HexArrays& S, double dt, double alpha);
void loop_tet_foam(const TetParams& P, const TetArrays& S, double dt, double alpha);
void loop_hex_dt(const HexParams& P, const HexArrays& S);
void loop_tsh(const TshParams& P, const TshArrays& S, double dt, double alpha);
void loop_tsh_dt(const TshParams& P, const TshArrays& S);
void loop_tet(const TetParams& P, const TetArrays& S, double dt, double alpha);
void loop_tet_dt(const TetParams& P, const TetArrays& S);
void loop_coh(const CohParams& P, const CohArrays& S);
void loop_coh_dt(const CohParams& P, const CohArrays& S);
// the node gather of the element rows fe (all block kinds)
void loop_gather3(const int32_t* nlist, const int32_t* nptr, const int32_t* nadj, const double* fe, double* fint,
                  int nb);
// point solids: P.kind 0 Tet4 (nodal pressure), 1 Tet10M, 2 Penta6
// (part 0; 1 up to the nodal pressure, 2 from there: decomposed runs), with the element loop el (pt_loop: the scalar one of the kind)
typedef void (*PtLoop)(const PtParams& P, const PtArrays& S, double dt, double alpha, int phase);
PtLoop pt_loop(int kind);
void loop_pt(PtLoop el, const PtParams& P, const PtArrays& S, double dt, double alpha, int part = 0);
void loop_pt_dt(const PtParams& P, const PtArrays& S);
// one kind of the point solids (NEN nodes, NG points)
template <int NEN, int NG>
void loop_pt_kind(const PtParams& P, const PtArrays& S, double dt, double alpha, int phase);
template <int NEN, int NG>
void loop_pt_kind_dt(const PtParams& P, const PtArrays& S);
}  // namespace fexv
