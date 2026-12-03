// =======================================================================================
// fex_shell_cpu.cpp: CPU (OpenMP) build of the shell block forces of fex_shell.h.
//
// A torch C++ extension (module fex_shell_cpu) built by fextorch/explicit/fused_shell.py
// with torch.utils.cpp_extension.load: g++ -O3 -std=c++17 -fopenmp, JIT on first use, cached
// in $FEX_BUILD_DIR/shell_cpu. Python class ShellBlock(elem, params) with
//   forces(X0, u, v, w, fint, mint, dt, alpha)   element loop, then the node gather (adds to
//                                                fint, mint)
//   dt(X0, u)                                    element time steps into dte
// Each element writes only its own state and fe rows and each node sums in a fixed order,
// so the result does not depend on the thread count.
// =======================================================================================
#include "fex_shell_bind.h"

struct ShellBlock : fexs::ShellBlockBase {
    using fexs::ShellBlockBase::ShellBlockBase;
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor w, torch::Tensor fint,
                torch::Tensor mint, double dt, double alpha) {
        fexs::ShellArrays S = with_nodes(X0, u, v, w, fint, mint);
        const fexs::ShellParams& P = this->P;
#pragma omp parallel for schedule(static)
        for (int e = 0; e < P.ne; e++) fexs::shell_element(P, S, e, dt, alpha);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < S.nb; j++) fexs::gather_node(S, j);
    }
    void dt(torch::Tensor X0, torch::Tensor u) {
        fexs::ShellArrays S = with_nodes(X0, u, u, u, X0, X0);
        const fexs::ShellParams& P = this->P;
#pragma omp parallel for schedule(static)
        for (int e = 0; e < P.ne; e++) fexs::shell_dt(P, S, e);
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<ShellBlock>(m, "ShellBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &ShellBlock::forces)
        .def("dt", &ShellBlock::dt);
}
