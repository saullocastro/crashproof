// fex_contact7_loops.cpp: CPU loops of the TYPE7 contact, see fex_contact_loops.h
#include "fex_contact_loops.h"

namespace fexc {
// t7_secondary for all secondary nodes.
void loop7_secondary(const T7Params& P, const PassArrays& A, const Pass7& E, const NodeArrays& N, double dt, double alpha) {
#pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < A.nsec; i++)
        t7_secondary(P, A, E, N, i, fexb::inc_of<3>(A, A.dtv, i, 0, dt), fexb::inc_of<3>(A, A.dtv, i, 1, alpha));
}
// t7_gather for all model nodes.
void loop7_gather(const GatherArrays& G, const PassArrays& A, const Pass7& E, const NodeArrays& N) {
#pragma omp parallel for schedule(static)
    for (int n = 0; n < G.nn; n++) t7_gather(G, A, E, N, n);
}
}  // namespace fexc
