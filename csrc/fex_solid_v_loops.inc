// fex_solid_v_loops.inc: element loops of fex_solid_v.h, fex_solid_pt_v.h and fex_solid_tsh_v.h for one instruction set (FEX_HV_NS, FEX_VL), see fex_solid_loops.h
namespace fexv {
namespace FEX_HV_NS {
#include "fex_simd.h"
#include "fex_solid_v.h"
#include "fex_solid_pt_v.h"
#include "fex_solid_tsh_v.h"
#include "fex_global_step_v.h"
// vend: end of a group of elements: the upper halves of the registers cleared, which the compiler leaves out in some of these loops.
// Notes: with the halves in use, the SSE code that follows (nodal loops, libm, torch) waits for them at each operation and takes up to five times as long.
// References: Intel 64 and IA-32 Architectures Optimization Reference Manual, section on mixing AVX and SSE code.
inline void vend() {
#if FEX_VL > 2 && defined(__x86_64__)
    _mm256_zeroupper();
#endif
}
template <int MAT>
static void loop_mat(const HexParams& P, const HexArrays& S, double dt, double alpha) {
#pragma omp parallel for schedule(static)
    for (int b = 0; b < (P.ne + FEX_VL - 1) / FEX_VL; b++) {
        const int e = b * FEX_VL;
        hex_batch<MAT>(P, S, e, P.ne - e < FEX_VL ? P.ne - e : FEX_VL, dt, alpha);
        vend();
    }
}
void loop_hex(const HexParams& P, const HexArrays& S, double dt, double alpha) {
    if (!mat_v_ok(P.m, P.nsv)) loop_mat<2>(P, S, dt, alpha);
    else if (P.m.type == 0) loop_mat<0>(P, S, dt, alpha);
    else loop_mat<1>(P, S, dt, alpha);
}
void loop_hex_dt(const HexParams& P, const HexArrays& S) {
#pragma omp parallel for schedule(static)
    for (int b = 0; b < (P.ne + FEX_VL - 1) / FEX_VL; b++) {
        const int e = b * FEX_VL;
        hex_dt_batch(P, S, e, P.ne - e < FEX_VL ? P.ne - e : FEX_VL);
        vend();
    }
}
template <int NEN, int NG, int MAT>
static void loop_tet_mat(const PtParams& P, const PtArrays& S, double dt, double alpha, int phase) {
#pragma omp parallel for schedule(static)
    for (int b = 0; b < (P.ne + FEX_VL - 1) / FEX_VL; b++) {
        const int e = b * FEX_VL;
        tet_batch<NEN, NG, MAT>(P, S, e, P.ne - e < FEX_VL ? P.ne - e : FEX_VL, dt, alpha, phase);
        vend();
    }
}
template <int NEN, int NG>
static void loop_tet(const PtParams& P, const PtArrays& S, double dt, double alpha, int phase) {
    if (!mat_v_ok(P.m, P.nsv)) loop_tet_mat<NEN, NG, 2>(P, S, dt, alpha, phase);
    else if (P.m.type == 0) loop_tet_mat<NEN, NG, 0>(P, S, dt, alpha, phase);
    else loop_tet_mat<NEN, NG, 1>(P, S, dt, alpha, phase);
}
void loop_pt(const PtParams& P, const PtArrays& S, double dt, double alpha, int phase) {
    if (P.kind == 0) loop_tet<4, 1>(P, S, dt, alpha, phase);
    else if (P.kind == 1) loop_tet<10, 4>(P, S, dt, alpha, phase);
    else if (P.kind == 3) loop_tet<11, 4>(P, S, dt, alpha, phase);
    else loop_tet<6, 6>(P, S, dt, alpha, phase);
}
void loop_pt_dt(const PtParams& P, const PtArrays& S) {
#pragma omp parallel for schedule(static)
    for (int b = 0; b < (P.ne + FEX_VL - 1) / FEX_VL; b++) {
        const int e = b * FEX_VL, nl = P.ne - e < FEX_VL ? P.ne - e : FEX_VL;
        if (P.kind == 0) tet_dt_batch<4, 1>(P, S, e, nl);
        else if (P.kind == 1) tet_dt_batch<10, 4>(P, S, e, nl);
        else if (P.kind == 3) tet_dt_batch<11, 4>(P, S, e, nl);
        else tet_dt_batch<6, 6>(P, S, e, nl);
        vend();
    }
}
template <int MAT>
static void loop_tsh_mat(const TshParams& P, const TshArrays& S, double dt, double alpha) {
#pragma omp parallel for schedule(static)
    for (int b = 0; b < (P.ne + FEX_VL - 1) / FEX_VL; b++) {
        const int e = b * FEX_VL;
        tsh_batch<MAT>(P, S, e, P.ne - e < FEX_VL ? P.ne - e : FEX_VL, dt, alpha);
        vend();
    }
}
void loop_tsh(const TshParams& P, const TshArrays& S, double dt, double alpha) {
    if (!mat_v_ok(P.m, P.nsv)) loop_tsh_mat<2>(P, S, dt, alpha);
    else if (P.m.type == 0) loop_tsh_mat<0>(P, S, dt, alpha);
    else loop_tsh_mat<1>(P, S, dt, alpha);
}
void loop_tsh_dt(const TshParams& P, const TshArrays& S) {
#pragma omp parallel for schedule(static)
    for (int b = 0; b < (P.ne + FEX_VL - 1) / FEX_VL; b++) {
        const int e = b * FEX_VL;
        tsh_dt_batch(P, S, e, P.ne - e < FEX_VL ? P.ne - e : FEX_VL);
        vend();
    }
}
// loop_gs_hex, loop_gs_pt: what 0 stores the parts of the assembled matrix, 1 bounds their drift (m), 2 multiplies (fex_global_step_v.h)
void loop_gs_hex(const HexParams& P, const HexArrays& S, int what, double* rec, double t, double* m) {
    gs_loop(P.ne, m, [&](int e, int nl, double* q) { if (what == 2) gs_hex_times(S, e, nl, rec); else gs_hex(P, S, e, nl, rec, t, what == 0, q); vend(); });
}
template <int NEN, int NG>
static void loop_gs(const PtParams& P, const PtArrays& S, int what, double* rec, double t, double* m) {
    gs_loop(P.ne, m, [&](int e, int nl, double* q) {
        if (what == 2) gs_pt_times<NEN, NG>(S, e, nl, rec); else gs_pt<NEN, NG>(P, S, e, nl, rec, t, what == 0, q);
        vend();
    });
}
void loop_gs_pt(const PtParams& P, const PtArrays& S, int what, double* rec, double t, double* m) {
    if (P.kind == 0) loop_gs<4, 1>(P, S, what, rec, t, m);
    else if (P.kind == 1) loop_gs<10, 4>(P, S, what, rec, t, m);
    else loop_gs<6, 6>(P, S, what, rec, t, m);
}
}  // namespace FEX_HV_NS
}  // namespace fexv
