// fex_contact_loops.cpp: CPU loops of the TYPE25 and TYPE24 contacts, see fex_contact_loops.h
#include "fex_contact_loops.h"

namespace fexc {
namespace {
template <bool KEEP>
void broad(const PassArrays& A, const NodeArrays& N, const Grid& g, int mode, int32_t* cnt, const int32_t* cptr, int32_t* cj) {
#pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < A.nsec; i++) t25_broad<KEEP>(A, N, g, i, mode, cnt, cptr, cj);
}
template <bool KEEP>
void secondary(const T25Params& P, const PassArrays& A, const NodeArrays& N, double dt, double alpha, double dtK) {
#pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < A.nsec; i++)
        t25_secondary<KEEP>(P, A, N, i, fexb::inc_of<3>(A, A.dtv, i, 0, dt), fexb::inc_of<3>(A, A.dtv, i, 1, alpha),
                            fexb::inc_of<3>(A, A.dtv, i, 2, dtK));
}
}  // namespace
// t25_broad for all secondary entities (dynamic schedule: the candidate counts differ); keep: TYPE24.
void loop_broad(const PassArrays& A, const NodeArrays& N, const Grid& g, int mode, int32_t* cnt,
                const int32_t* cptr, int32_t* cj, bool keep) {
    if (keep) broad<true>(A, N, g, mode, cnt, cptr, cj);
    else broad<false>(A, N, g, mode, cnt, cptr, cj);
}
// t25_secondary for all secondary entities; keep: TYPE24.
void loop_secondary(const T25Params& P, const PassArrays& A, const NodeArrays& N, double dt, double alpha,
                    double dtK, bool keep) {
    if (keep) secondary<true>(P, A, N, dt, alpha, dtK);
    else secondary<false>(P, A, N, dt, alpha, dtK);
}
// t25_announce for all secondary entities; keep: TYPE24.
void loop_announce(const T25Params& P, const PassArrays& A, const NodeArrays& N, double dt, double alpha, double dtK, bool keep) {
#pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < A.nsec; i++) {
        const double d0 = fexb::inc_of<3>(A, A.dtv, i, 0, dt), d1 = fexb::inc_of<3>(A, A.dtv, i, 1, alpha), d2 = fexb::inc_of<3>(A, A.dtv, i, 2, dtK);
        if (keep) t25_announce<true>(P, A, N, i, d0, d1, d2);
        else t25_announce<false>(P, A, N, i, d0, d1, d2);
    }
}
// t25_gather for all model nodes.
void loop_gather(const GatherArrays& G, const PassArrays* ps, const NodeArrays& N) {
#pragma omp parallel for schedule(static)
    for (int n = 0; n < G.nn; n++) t25_gather(G, ps, N, n);
}
}  // namespace fexc
