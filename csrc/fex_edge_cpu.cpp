// fex_edge_cpu.cpp: CPU binding of the edge contact (module fex_edge_cpu): step(D, I, par, dt), see fex_edge_bind.h
#define FEX_TORCH_LIGHT
#include "fex_edge_bind.h"

namespace fexe {
void run_edges(const Arrays& A, double dt);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("step", [](std::vector<torch::Tensor> D, std::vector<torch::Tensor> I, std::vector<double> par, double dt) {
        fexe::run_edges(fexe::arrays(D, I, par), dt);
    });
}
