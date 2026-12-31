// =======================================================================================
// fex_shell4fi_cpu.cpp: CPU (OpenMP, SIMD) build of the fully integrated shell of fex_shell_fi.h.
//
// A torch C++ extension (module fex_shell4fi_cpu) built by crashproof/ext_build.py from this binding and the
// loops fex_shell_fi_loops*.cpp, with -ffp-contract=off (the same bits for every instruction set). Python
// class ShellBlock(elem, params, state) with the methods of fex_shell_cpu.cpp and
//   state   [Ng, Mg, Qg, Nel, edamp, taud, s4] (FiArrays); params the settings of make_params, then nofilter
//   isa     'avx512', 'avx2' or 'base': instruction set of the loops, the best one of the processor at the start;
//           'scalar': the instance for one element, which CUDA compiles (tests)
// Each element writes only its own rows and each node sums in a fixed order: the result does not depend on
// the thread count.
// =======================================================================================
#define FEX_TORCH_LIGHT
#include "fex_shell4fi_bind.h"

struct ShellBlock : fexs::FiBlockBase {
    std::string isa;
    fexs::FiLoop loop;
    fexs::FiDt loop_dt;
    static bool has(const std::string& s) {
#ifdef __x86_64__
        if (s == "avx512")
            return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
        if (s == "avx2") return __builtin_cpu_supports("avx2");
#endif
        return s == "base" || s == "scalar";
    }
    void set_isa(const std::string& s) {
        TORCH_CHECK(has(s), "fex_shell4fi: instruction set not available: ", s);
        isa = s;
        loop = fexs::fi_base::loop; loop_dt = fexs::fi_base::loop_dt;
        if (s == "scalar") { loop = fexs::fi_scalar::loop; loop_dt = fexs::fi_scalar::loop_dt; }
#ifdef __x86_64__
        if (s == "avx512") { loop = fexs::fi_avx512::loop; loop_dt = fexs::fi_avx512::loop_dt; }
        if (s == "avx2") { loop = fexs::fi_avx2::loop; loop_dt = fexs::fi_avx2::loop_dt; }
#endif
    }
    ShellBlock(std::vector<torch::Tensor> elem, std::vector<double> p, std::vector<torch::Tensor> state)
        : fexs::FiBlockBase(elem, p, state) { set_isa(has("avx512") ? "avx512" : (has("avx2") ? "avx2" : "base")); }
    void forces(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor w, torch::Tensor fint,
                torch::Tensor mint, double dt, double alpha) {
        fexs::ShellArrays S = with_nodes(X0, u, v, w, fint, mint);
        loop(P, S, F, dt, alpha, mat);
        fexs::fi_gather(S);
    }
    void forces_dev(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor w, torch::Tensor fint,
                    torch::Tensor mint, torch::Tensor dtv) {
        fexb::check_table(dtv, A, nrow);
        const double* d = dtv.data_ptr<double>();
        fexb::TableOfCall table(A, d);
        forces(X0, u, v, w, fint, mint, d[0], d[1]);
    }
    void dt(torch::Tensor X0, torch::Tensor u) { loop_dt(P, with_nodes(X0, u, u, u, X0, X0)); }
};

// Python module: class ShellBlock, as in fex_shell_cpu.cpp, with the state of the Gauss points
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<ShellBlock>(m, "ShellBlock", pybind11::module_local())
        .def(pybind11::init<std::vector<torch::Tensor>, std::vector<double>, std::vector<torch::Tensor>>())
        .def("forces", &ShellBlock::forces)
        .def("forces_dev", &ShellBlock::forces_dev)
        .def("set_designs", &ShellBlock::set_designs)
        .def("set_viscosity", &ShellBlock::set_viscosity)
        .def("dt", &ShellBlock::dt)
        .def_property("isa", [](const ShellBlock& b) { return b.isa; }, &ShellBlock::set_isa);
}
