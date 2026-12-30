// fex_edge_cpu.cpp: CPU binding of the edge contact (module fex_edge_cpu): step(D, I, par, dt), see fex_edge_bind.h, and the class
// Near with step(D, I, par, dt, path, u_prev, fcont) for the pairs that can touch (fex_edge_near.h) and reset()
#define FEX_TORCH_LIGHT
#include "fex_edge_bind.h"
#include "fex_edge_near.h"

namespace fexe {
void run_edges(const Arrays& A, double dt);
}

struct Near {
    fexe::EdgeNear Z;
    int looked = 0;                 // pairs looked at in the last increment
    void reset() { Z.all = true; }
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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("step", [](std::vector<torch::Tensor> D, std::vector<torch::Tensor> I, std::vector<double> par, double dt) {
        fexe::run_edges(fexe::arrays(D, I, par), dt);
    });
    pybind11::class_<Near>(m, "Near", pybind11::module_local())
        .def(pybind11::init<>())
        .def("reset", &Near::reset)
        .def("step", &Near::step)
        .def_readonly("looked", &Near::looked);
}
