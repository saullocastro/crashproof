// =======================================================================================
// fex_cpu.cpp: CPU (OpenMP) build of the fused increment of fex_core.h.
//
// A torch C++ extension (module fex_cpu) built by crashproof/fused.py (_ext) with
// torch.utils.cpp_extension.load: g++ -O3 -DFEX_HAVE_CCF3D -std=c++17 -fopenmp, linked with
// -fopenmp, JIT on first use and cached in $FEX_BUILD_DIR/cpu (default
// ~/.cache/crashproof_build/cpu). Python entry points: set_mats, advance. The thread count is that
// of OpenMP (OMP_NUM_THREADS). Without FMA contraction (x86-64 default) the host build
// follows the source order of operations.
// =======================================================================================
#include "fex_bind_common.h"

static fex::Mats g_mats;   // material table of the module, set by set_mats

// set_mats: build the material table (make_mats) and keep it in the module. Call once per
// model before advance; the arguments are those of make_mats.
void set_mats(std::vector<int64_t> types, std::vector<int64_t> gn, std::vector<double> lam,
              std::vector<double> mu, std::vector<double> sy, torch::Tensor C, torch::Tensor ccf,
              std::vector<int64_t> dels) {
    g_mats = fex::make_mats(types, gn, lam, mu, sy, C, ccf, dels);
}

// advance: n_inc explicit increments of size dt, in place on the state tensors.
//
// Parameters:
//   T, ne, nn, b1, b2, del_any, jdel, del_inv  as make_arrays (29 CPU tensors)
//   t        time at the start [time]
//   dt_prev  previous increment [time] (0 before the first increment)
//   dt       increment, the same for all n_inc increments [time]
//   T_amp    ramp time of the smooth-step amplitude [time]
//   n_inc    number of increments
// Returns:
//   [t, dt_prev] after the last increment
// Notes:
//   Each increment evaluates the amplitude at t + dt and runs three parallel loops with a
//   static schedule, separated by the implicit barriers of the loops: node_predict over the
//   nodes, element over the elements, node_force over the nodes. Each element writes only
//   its own fe and each node gathers in a fixed order, so the result does not depend on
//   the thread count.
std::vector<double> advance(std::vector<torch::Tensor> T, int64_t ne, int64_t nn, double b1, double b2,
                            int64_t del_any, double jdel, int64_t del_inv, double t, double dt_prev, double dt, double T_amp, int64_t n_inc) {
    fex::Arrays A = fex::make_arrays(T, ne, nn, b1, b2, del_any, jdel, del_inv);
    for (int64_t k = 0; k < n_inc; k++) {
        double amp, ampdd;
        fex::smooth_step(t + dt, T_amp, amp, ampdd);
        double dtavg = 0.5 * (dt + dt_prev);
#pragma omp parallel for schedule(static)
        for (int n = 0; n < A.nn; n++) fex::node_predict(A, n, dt, dtavg, amp);
#pragma omp parallel for schedule(static)
        for (int e = 0; e < A.ne; e++) fex::element(A, g_mats, e, dt);
#pragma omp parallel for schedule(static)
        for (int n = 0; n < A.nn; n++) fex::node_force(A, n, ampdd);
        t += dt;
        dt_prev = dt;
    }
    return {t, dt_prev};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("set_mats", &set_mats);
    m.def("advance", &advance);
}
