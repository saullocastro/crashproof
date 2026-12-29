// fex_shell_fi_loops.inc: element loops of Shell4FI for one instruction set (FEX_FI_NS, FEX_VL), see
// fex_shell_fi_loops.h
namespace fexs {
namespace FEX_FI_NS {
#include "fex_simd.h"
#include "fex_shell_fi.h"

template <int MAT>
static void loop_mat(const ShellParams& P, const ShellArrays& S, const FiArrays& F, double dt, double alpha) {
    const int nb = (P.ne + FEX_VL - 1) / FEX_VL;
#pragma omp parallel for schedule(static)
    for (int b = 0; b < nb; b++) {
        const int e = b * FEX_VL, nl = P.ne - e < FEX_VL ? P.ne - e : FEX_VL;
        fi_batch<V, MAT>(P, S, F, e, nl, dt, alpha);
    }
}
void loop(const ShellParams& P, const ShellArrays& S, const FiArrays& F, double dt, double alpha, int mat) {
    if (mat == 0) loop_mat<0>(P, S, F, dt, alpha);
    else if (mat == 1) loop_mat<1>(P, S, F, dt, alpha);
    else loop_mat<2>(P, S, F, dt, alpha);
}
void loop_dt(const ShellParams& P, const ShellArrays& S) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e += FEX_VL) fi_dt<V>(P, S, e, P.ne - e < FEX_VL ? P.ne - e : FEX_VL);
}
}  // namespace FEX_FI_NS
}  // namespace fexs
