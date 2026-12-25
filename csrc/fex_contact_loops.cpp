// fex_contact_loops.cpp: CPU loops of the TYPE25 contact, see fex_contact_loops.h
#include "fex_contact_loops.h"

namespace fexc {
// t25_broad for all secondary entities (dynamic schedule: the candidate counts differ).
void loop_broad(const PassArrays& A, const NodeArrays& N, const Grid& g, int mode, int32_t* cnt,
                const int32_t* cptr, int32_t* cj) {
#pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < A.nsec; i++) t25_broad(A, N, g, i, mode, cnt, cptr, cj);
}
// t25_secondary for all secondary entities.
void loop_secondary(const T25Params& P, const PassArrays& A, const NodeArrays& N, double dt, double alpha,
                    double dtK) {
#pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < A.nsec; i++)
        t25_secondary(P, A, N, i, fexb::inc_of<3>(A, A.dtv, i, 0, dt), fexb::inc_of<3>(A, A.dtv, i, 1, alpha),
                      fexb::inc_of<3>(A, A.dtv, i, 2, dtK));
}
// t25_gather for all model nodes.
void loop_gather(const GatherArrays& G, const PassArrays* ps, const NodeArrays& N) {
#pragma omp parallel for schedule(static)
    for (int n = 0; n < G.nn; n++) t25_gather(G, ps, N, n);
}
}  // namespace fexc
