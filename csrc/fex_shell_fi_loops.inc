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
    // Alternating pieces, because the elements that flow are often neighbours and cost three times the others: 16 or more for each
    // thread, at most 256 elements long. All threads get the same number of pieces, of equal length up to one batch (whole chunks of a
    // fixed length left some threads one more than others, 5 % of the loop for 30,000 elements on 8 threads).
    // The turns begin with another thread each time, by 0, 1, 3, 6, 10, ... places: in a model of equal parts a turn can be as long as a
    // part, and one thread would get the folds of all parts.
#pragma omp parallel
    {
        const int nt = omp_get_num_threads(), t = omp_get_thread_num();
        const int64_t most = 256 / W, turns = std::max<int64_t>(16, (nb + most * nt - 1) / (most * nt)), n = turns * nt;
        for (int64_t r = 0; r < turns; r++) {
            const int64_t k = r * nt + (t + r * (r + 1) / 2) % nt;
            for (int b = (int)(nb * k / n); b < (int)(nb * (k + 1) / n); b++) {
                const int e = b * W, nl = P.ne - e < W ? P.ne - e : W;
                fi_batch<FiT, MAT>(P, S, F, e, nl, dt, alpha);
            }
        }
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
