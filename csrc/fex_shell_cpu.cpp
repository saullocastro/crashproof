// =======================================================================================
// fex_shell_cpu.cpp: CPU (OpenMP) build of the shell block forces of fex_shell.h.
//
// A torch C++ extension (module fex_shell_cpu) built by crashproof/ext_build.py from this binding
// (light torch headers) and the loops in fex_shell_loops0.cpp .. 5.cpp, fex_shell_tloops*.cpp (no torch headers):
// g++ -O3 -std=c++17 -fopenmp, JIT on first use, cached in $FEX_BUILD_DIR/shell_cpu. Python class ShellBlock(elem, params) with
//   forces(X0, u, v, w, fint, mint, dt, alpha)   element loop, then the node gather (adds to
//                                                fint, mint)
//   forces_dev(X0, u, v, w, fint, mint, dtv)    the same with dtv = [dt, alpha] in a tensor
//   set_designs(des, n)                          design of each element: dtv then has a row per design
//   dt(X0, u)                                    element time steps into dte
// Each element writes only its own state and fe rows and each node sums in a fixed order,
// so the result does not depend on the thread count.
// =======================================================================================
#define FEX_TORCH_LIGHT
#include "fex_shell_bind.h"
#include "fex_shell_loops.h"
#include "fex_shell_pts.h"

struct ShellBlock : fexs::ShellBlockBase {
    // isa: 'avx512', 'avx2' or 'base': instruction set of the loops over the points of J2 and PlyDamage materials (fex_shell_pts.h), the best one of the
    // processor at the start, the same bits for each; 'scalar': one point after the other, as CUDA
    std::string isa;
    static bool has(const std::string& s) {
#ifdef __x86_64__
        if (s == "avx512")
            return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
        if (s == "avx2") return __builtin_cpu_supports("avx2");
#endif
        return s == "base" || s == "scalar";
    }
    void set_isa(const std::string& s) {
        TORCH_CHECK(has(s), "fex_shell: instruction set not available: ", s);
        isa = s;
        A.pts = s == "scalar" ? nullptr : fexs::pts_base::points;
        A.plies = s == "scalar" ? nullptr : fexs::pts_base::plies;
#ifdef __x86_64__
        if (s == "avx512") { A.pts = fexs::pts_avx512::points; A.plies = fexs::pts_avx512::plies; }
        if (s == "avx2") { A.pts = fexs::pts_avx2::points; A.plies = fexs::pts_avx2::plies; }
#endif
    }
    ShellBlock(std::vector<torch::Tensor> elem, std::vector<double> p) : fexs::ShellBlockBase(elem, p) {
        set_isa(has("avx512") ? "avx512" : (has("avx2") ? "avx2" : "base"));
    }
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor w, torch::Tensor fint,
                torch::Tensor mint, double dt, double alpha) {
        fexs::ShellArrays S = with_nodes(X0, u, v, w, fint, mint);
        if (P.kind == 2) {
            if (lay == 5) fexs::loop_tri<5>(P, S, dt, alpha);
            else if (lay == 4) fexs::loop_tri<4>(P, S, dt, alpha);
            else if (lay == 2) fexs::loop_tri<2>(P, S, dt, alpha);
            else fexs::loop_tri<0>(P, S, dt, alpha);
        } else if (lay == 5) fexs::loop_shell<5>(P, S, dt, alpha);
        else if (lay == 4) fexs::loop_shell<4>(P, S, dt, alpha);
        else if (lay == 3) fexs::loop_shell<3>(P, S, dt, alpha);
        else if (lay == 2) fexs::loop_shell<2>(P, S, dt, alpha);
        else if (lay == 1) fexs::loop_shell<1>(P, S, dt, alpha);
        else fexs::loop_shell<0>(P, S, dt, alpha);
        fexs::loop_shell_gather(S);
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor w, torch::Tensor fint,
                    torch::Tensor mint, torch::Tensor dtv) {
        fexb::check_table(dtv, A, nrow);
        const double* d = dtv.data_ptr<double>();
        fexb::TableOfCall table(A, d);
        forces(X0, u, v, w, fint, mint, d[0], d[1]);
    }
    void dt(torch::Tensor X0, torch::Tensor u) {
        fexs::ShellArrays S = with_nodes(X0, u, u, u, X0, X0);
        if (P.kind == 2) fexs::loop_tri_dt(P, S);
        else fexs::loop_shell_dt(P, S);
    }
};

// Python module: class ShellBlock (settings and tensors of one block) with forces, forces_dev
// and dt.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<ShellBlock>(m, "ShellBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>>())
        .def("forces", &ShellBlock::forces)
        .def("forces_dev", &ShellBlock::forces_dev)
        .def("set_designs", &ShellBlock::set_designs)
        .def("set_viscosity", &ShellBlock::set_viscosity)
        .def("set_hourglass", &ShellBlock::set_hourglass)
        .def("dt", &ShellBlock::dt)
        .def_property("isa", [](const ShellBlock& b) { return b.isa; }, &ShellBlock::set_isa);
}
