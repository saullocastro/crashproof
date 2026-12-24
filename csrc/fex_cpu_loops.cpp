// fex_cpu_loops.cpp: CPU (OpenMP) increment loop, see fex_cpu_loops.h
#include "fex_cpu_loops.h"

namespace fex {
// n_inc increments of size dt from the time t: node_predict, element and node_force over all
// entities, as Solver.step. t and dt_prev (previous increment, 0 at the start) are updated.
void loop_advance(const Arrays& A, const Mats& M, double& t, double& dt_prev, double dt, double T_amp,
                  int64_t n_inc) {
    for (int64_t k = 0; k < n_inc; k++) {
        double amp, ampdd;
        smooth_step(t + dt, T_amp, amp, ampdd);
        double dtavg = 0.5 * (dt + dt_prev);
#pragma omp parallel for schedule(static)
        for (int n = 0; n < A.nn; n++) node_predict(A, n, dt, dtavg, amp);
#pragma omp parallel for schedule(static)
        for (int e = 0; e < A.ne; e++) element(A, M, e, dt);
#pragma omp parallel for schedule(static)
        for (int n = 0; n < A.nn; n++) node_force(A, n, ampdd);
        t += dt;
        dt_prev = dt;
    }
}
}  // namespace fex
