// fex_solid_v_loops.inc: element loop of fex_solid_v.h for one instruction set (FEX_HV_NS, FEX_VL), see fex_solid_loops.h
namespace fexv {
namespace FEX_HV_NS {
#include "fex_simd.h"
#include "fex_solid_v.h"
template <int MAT>
static void loop_mat(const HexParams& P, const HexArrays& S, double dt, double alpha) {
#pragma omp parallel for schedule(static)
    for (int b = 0; b < (P.ne + FEX_VL - 1) / FEX_VL; b++) {
        const int e = b * FEX_VL;
        hex_batch<MAT>(P, S, e, P.ne - e < FEX_VL ? P.ne - e : FEX_VL, dt, alpha);
    }
}
void loop_hex(const HexParams& P, const HexArrays& S, double dt, double alpha) {
    if (P.m.type == 0) loop_mat<0>(P, S, dt, alpha);
    else loop_mat<1>(P, S, dt, alpha);
}
void loop_hex_dt(const HexParams& P, const HexArrays& S) {
#pragma omp parallel for schedule(static)
    for (int b = 0; b < (P.ne + FEX_VL - 1) / FEX_VL; b++) {
        const int e = b * FEX_VL;
        hex_dt_batch(P, S, e, P.ne - e < FEX_VL ? P.ne - e : FEX_VL);
    }
}
}  // namespace FEX_HV_NS
}  // namespace fexv
