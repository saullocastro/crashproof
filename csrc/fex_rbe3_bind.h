// =======================================================================================
// fex_rbe3_bind.h: host-side packing of the couplings (fex_rbe3.h), shared by the CPU and CUDA bindings of the rigid extension.
// Stateless as fex_rigid_bind.h: every call receives the tensors of the group (crashproof/explicit/fused_rbe3.py, RBE3Group) and
// of the solver.
//
//   group  list of 19 tensors: 0 ptr 1 nodes 2 own 3 ref 4 rotref 5 un 6 uptr 7 uent (int32), 8 Wt 9 Wr 10 St 11 Sr 12 A 13 L 14 Fr
//          15 p 16 acc 17 wi (empty unless all weights are multiples of the unit matrix) 18 tie (float64; may be empty)
//   node   list of 19 tensors: 0 X0 1 u 2 v 3 w 4 fext 5 fcont 6 fint 7 fadd 8 mext 9 mcont 10 mint (nn, 3) 11 mass 12 Ir (nn,)
//          float64, 13 rot (nn,) 14 presc (nn, 6) bool, 15 a 16 wd 17 rf 18 rm (nn, 3); entries a function does not use may be empty
// =======================================================================================
#pragma once
#include "fex_torch.h"
#include <vector>
#include "fex_rbe3.h"

namespace fexk {

template <typename T>
inline T* ptr3(torch::Tensor& t, int64_t n, const char* what) {
    if (!t.numel()) return nullptr;
    TORCH_CHECK(t.is_contiguous() && t.numel() == n, "fex_rbe3: size or layout of ", what);
    return t.data_ptr<T>();
}

// Rbe3Arrays of the list of 19 tensors (order above); checks sizes and contiguity.
inline Rbe3Arrays make_group(std::vector<torch::Tensor>& T) {
    TORCH_CHECK(T.size() == 19, "fex_rbe3: expected 19 tensors of the group");
    Rbe3Arrays R;
    const int64_t nc = R.nc = (int)T[3].numel(), ne = R.ne = (int)T[1].numel(), nu = R.nu = (int)T[5].numel();
    R.ptr = ptr3<int32_t>(T[0], nc + 1, "ptr"); R.nodes = ptr3<int32_t>(T[1], ne, "nodes"); R.own = ptr3<int32_t>(T[2], ne, "own");
    R.ref = ptr3<int32_t>(T[3], nc, "ref"); R.rotref = ptr3<int32_t>(T[4], nc, "rotref"); R.un = ptr3<int32_t>(T[5], nu, "un");
    R.uptr = ptr3<int32_t>(T[6], nu + 1, "uptr"); R.uent = ptr3<int32_t>(T[7], ne, "uent"); R.Wt = ptr3<double>(T[8], 9 * ne, "Wt");
    R.Wr = ptr3<double>(T[9], 9 * ne, "Wr"); R.St = ptr3<double>(T[10], 9 * nc, "St"); R.Sr = ptr3<double>(T[11], 9 * nc, "Sr");
    R.A = ptr3<double>(T[12], 36 * nc, "A"); R.L = ptr3<double>(T[13], nc, "L"); R.Fr = ptr3<double>(T[14], 6 * nc, "Fr");
    R.p = ptr3<double>(T[15], 6 * ne, "p"); R.acc = ptr3<double>(T[16], 6 * ne, "acc"); R.wi = ptr3<double>(T[17], 2 * ne, "wi");
    R.tie = ptr3<double>(T[18], 6 * nc, "tie");
    return R;
}

// Rbe3Nodes of the list of 19 solver tensors (order above).
inline Rbe3Nodes make_rbe3_nodes(std::vector<torch::Tensor>& T) {
    TORCH_CHECK(T.size() == 19, "fex_rbe3: expected 19 node tensors");
    const int64_t nn = T[11].numel();
    Rbe3Nodes N;
    const double* d[11];
    for (int i = 0; i < 11; i++) d[i] = ptr3<double>(T[i], 3 * nn, "a nodal array");
    N.X0 = d[0]; N.u = d[1]; N.v = const_cast<double*>(d[2]); N.w = const_cast<double*>(d[3]); N.fext = d[4]; N.fcont = d[5];
    N.fint = d[6]; N.fadd = d[7]; N.mext = d[8]; N.mcont = d[9]; N.mint = d[10];
    N.mass = ptr3<double>(T[11], nn, "mass"); N.Ir = ptr3<double>(T[12], nn, "Ir");
    N.rot = ptr3<bool>(T[13], nn, "rot"); N.presc = ptr3<bool>(T[14], 6 * nn, "presc");
    N.a = ptr3<double>(T[15], 3 * nn, "a"); N.wd = ptr3<double>(T[16], 3 * nn, "wd");
    N.rf = ptr3<double>(T[17], 3 * nn, "rf"); N.rm = ptr3<double>(T[18], 3 * nn, "rm");
    return N;
}

}  // namespace fexk
