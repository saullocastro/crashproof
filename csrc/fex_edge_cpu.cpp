// fex_edge_cpu.cpp: CPU binding of the edge contact (module fex_edge_cpu): step(D, I, par, dt), see fex_edge_bind.h, and the class
// Near with step(D, I, par, dt, path, u_prev, fcont) for the pairs that can touch (fex_edge_near.h) and reset();
// follow(nodes, pos, host, w, from, to): nodal vectors at the contact points inside the borders (border_points.py, AtPoints.follow)
#define FEX_TORCH_LIGHT
#include "fex_edge_bind.h"
#include "fex_edge_near.h"

namespace fexe {
void run_edges(const Arrays& A, double dt);
void announce_edges(const Arrays& A, double* S, double dt);
}

struct Near {
    fexe::EdgeNear Z;
    int looked = 0;                 // pairs looked at in the last increment
    void reset() { Z.all = true; Z.listed = false; }
    // before the sharing of the stiffnesses; step of the same increment then takes the lists from here
    void announce(std::vector<torch::Tensor> D, std::vector<torch::Tensor> I, std::vector<double> par, double dt, double path) {
        fexe::Arrays A = fexe::arrays(D, I, par);
        TORCH_CHECK(Z.all || (int)Z.wake.size() == A.m, "fex_edge: reset() after new pairs");
        fexe::announce_edges_near(A, D[7].data_ptr<double>(), dt, path, Z);
    }
    std::vector<double> step(std::vector<torch::Tensor> D, std::vector<torch::Tensor> I, std::vector<double> par, double dt, double path,
                             torch::Tensor u_prev, torch::Tensor fcont) {
        fexe::Arrays A = fexe::arrays(D, I, par);
        for (auto* t : {&u_prev, &fcont}) TORCH_CHECK(t->is_contiguous() && t->numel() == 3 * (int64_t)A.nn, "fex_edge: node arrays");
        TORCH_CHECK(Z.all || (int)Z.wake.size() == A.m, "fex_edge: reset() after new pairs");
        std::vector<double> r(20);
        looked = fexe::run_edges_near(A, dt, path, Z, u_prev.data_ptr<double>(), fcont.data_ptr<double>(), r.data());
        return r;
    }
};

// to[n] = from[n], or sum_a w[k][a] from[host[k][a]] with k = pos[n] >= 0, for all n of nodes; from, to: lists of (nn, 3)
static void follow(torch::Tensor nodes, torch::Tensor pos, torch::Tensor host, torch::Tensor w, std::vector<torch::Tensor> from, std::vector<torch::Tensor> to) {
    for (auto* t : {&nodes, &pos, &host}) TORCH_CHECK(t->is_contiguous() && t->scalar_type() == torch::kInt64, "fex_edge: int64 lists expected");
    TORCH_CHECK(w.is_contiguous() && w.scalar_type() == torch::kFloat64 && w.numel() == host.numel() && from.size() == to.size(), "fex_edge: contact points");
    std::vector<const double*> X;
    std::vector<double*> Y;
    for (size_t q = 0; q < from.size(); q++) {
        for (auto* t : {&from[q], &to[q]})
            TORCH_CHECK(t->is_contiguous() && t->scalar_type() == torch::kFloat64 && t->numel() == 3 * pos.numel(), "fex_edge: node arrays");
        X.push_back(from[q].data_ptr<double>());
        Y.push_back(to[q].data_ptr<double>());
    }
    const int64_t *N = nodes.data_ptr<int64_t>(), *P = pos.data_ptr<int64_t>(), *H = host.data_ptr<int64_t>(), m = nodes.numel();
    const double* W = w.data_ptr<double>();
    const int nq = (int)X.size();
#pragma omp parallel for schedule(static) if (m > 4096)
    for (int64_t i = 0; i < m; i++) {
        const int64_t n = N[i], k = P[n];
        for (int q = 0; q < nq; q++)
            for (int c = 0; c < 3; c++) {
                double z = 0.;
                if (k < 0) z = X[q][3 * n + c];
                else
                    for (int a = 0; a < 4; a++) z += W[4 * k + a] * X[q][3 * H[4 * k + a] + c];
                Y[q][3 * n + c] = z;
            }
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("step", [](std::vector<torch::Tensor> D, std::vector<torch::Tensor> I, std::vector<double> par, double dt) {
        fexe::run_edges(fexe::arrays(D, I, par), dt);
    });
    // before the sharing of the stiffnesses: the pairs that begin go to the state (e_announce)
    m.def("announce", [](std::vector<torch::Tensor> D, std::vector<torch::Tensor> I, std::vector<double> par, double dt) {
        fexe::announce_edges(fexe::arrays(D, I, par), D[7].data_ptr<double>(), dt);
    });
    m.def("announce_dev", [](std::vector<torch::Tensor> D, std::vector<torch::Tensor> I, std::vector<double> par, torch::Tensor dtv, torch::Tensor count) {
        fexe::Arrays A = fexe::arrays(D, I, par);
        fexe::check_dev(dtv, count);
        A.m = std::min(A.m, (int)count.data_ptr<int32_t>()[0]);
        fexe::announce_edges(A, D[7].data_ptr<double>(), dtv.data_ptr<double>()[0]);
    });
    // the increment dtv (1,) and the number of pairs count (1,) in tensors, as fex_edge_cuda: the lists may hold more rows
    m.def("step_dev", [](std::vector<torch::Tensor> D, std::vector<torch::Tensor> I, std::vector<double> par, torch::Tensor dtv, torch::Tensor count) {
        fexe::Arrays A = fexe::arrays(D, I, par);
        fexe::check_dev(dtv, count);
        A.m = std::min(A.m, (int)count.data_ptr<int32_t>()[0]);
        fexe::run_edges(A, dtv.data_ptr<double>()[0]);
    });
    m.def("follow", &follow);
    pybind11::class_<Near>(m, "Near", pybind11::module_local())
        .def(pybind11::init<>())
        .def("reset", &Near::reset)
        .def("step", &Near::step)
        .def("announce", &Near::announce)
        .def_readonly("looked", &Near::looked);
}
