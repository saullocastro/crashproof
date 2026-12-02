// CPU (OpenMP) build of the fused increment
#include "fex_bind_common.h"

static fex::Mats g_mats;

void set_mats(std::vector<int64_t> types, std::vector<int64_t> gn, std::vector<double> lam,
              std::vector<double> mu, std::vector<double> sy, torch::Tensor C, torch::Tensor ccf) {
    g_mats = fex::make_mats(types, gn, lam, mu, sy, C, ccf);
}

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
