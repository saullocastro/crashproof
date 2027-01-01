// fex_edge_loops.cpp: CPU (OpenMP) loops of the stages of fex_edge.h, compiled without torch headers
#include "fex_edge.h"

namespace fexe {
void run_edges(const Arrays& A, double dt) {
#pragma omp parallel
    {
#pragma omp for schedule(static)
        for (int k = 0; k < A.m; k++) e_geometry(A, k, dt);
#pragma omp for schedule(static)
        for (int k = 0; k < A.m; k++) e_receiver(A, k);
#pragma omp for schedule(static)
        for (int k = 0; k < A.m; k++) e_force(A, k, dt);
#pragma omp for schedule(static)
        for (int n = 0; n < A.nn; n++) e_gather(A, n);
#pragma omp for schedule(static)
        for (int k = 0; k < A.m; k++) e_step(A, k);
    }
}
void announce_edges(const Arrays& A, double* S, double dt) {
#pragma omp parallel
    {
#pragma omp for schedule(static)
        for (int k = 0; k < A.m; k++) e_geometry(A, k, dt);
#pragma omp for schedule(static)
        for (int k = 0; k < A.m; k++) e_receiver(A, k);
#pragma omp for schedule(static)
        for (int k = 0; k < A.m; k++) e_force(A, k, dt);
#pragma omp for schedule(static)
        for (int k = 0; k < A.m; k++) e_announce(A, S, k);
    }
}
}  // namespace fexe
