// fex_shell_fi_loops.inc: element loops of Shell4FI for one instruction set (FEX_FI_NS, FEX_VL; scalar without FEX_VL), see
// fex_shell_fi_loops.h
namespace fexs {
namespace FEX_FI_NS {
#include "fex_simd.h"
#include "fex_shell_fi.h"
#ifdef FEX_VL
typedef V FiT;
#else
typedef double FiT;
#endif

template <int MAT>
static void loop_mat(const ShellParams& P, const ShellArrays& S, const FiArrays& F, double dt, double alpha) {
    constexpr int W = Lanes<FiT>::W;
    const int nb = (P.ne + W - 1) / W;
    // alternating chunks: the elements that flow are often neighbours, and cost three times the others
    const int most = 256 / W, part = nb / (16 * omp_get_max_threads());
    const int chunk = part < 1 ? 1 : (part > most ? most : part);
#pragma omp parallel for schedule(static, chunk)
    for (int b = 0; b < nb; b++) {
        const int e = b * W, nl = P.ne - e < W ? P.ne - e : W;
        fi_batch<FiT, MAT>(P, S, F, e, nl, dt, alpha);
    }
}
void loop(const ShellParams& P, const ShellArrays& S, const FiArrays& F, double dt, double alpha, int mat) {
    if (mat == 0) loop_mat<0>(P, S, F, dt, alpha);
    else if (mat == 1) loop_mat<1>(P, S, F, dt, alpha);
    else if (mat == 3) loop_mat<3>(P, S, F, dt, alpha);
    else loop_mat<2>(P, S, F, dt, alpha);
}
void loop_dt(const ShellParams& P, const ShellArrays& S) {
    constexpr int W = Lanes<FiT>::W;
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e += W) fi_dt<FiT>(P, S, e, P.ne - e < W ? P.ne - e : W);
}
}  // namespace FEX_FI_NS
}  // namespace fexs
