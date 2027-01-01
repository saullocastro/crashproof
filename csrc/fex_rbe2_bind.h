// =======================================================================================
// fex_rbe2_bind.h: host-side packing of the rigid elements (fex_rbe2.h) and of the weight of the nodes (fex_gravity.h), shared by the
// CPU and CUDA bindings of the rigid extension. Stateless as fex_rigid_bind.h: every call receives the tensors of the group
// (crashproof/explicit/fused_rbe2.py, RBE2Group) and of the solver (the 19 node tensors of fex_rbe3_bind.h).
//
//   group  list of 15 tensors: 0 ptr 1 nodes 2 ind 3 only (int32), 4 Pt 5 Pr 6 M 7 I 8 F 9 A 10 R 11 ke 12 tf 13 tm 14 ap (float64;
//          the last three may be empty)
// =======================================================================================
#pragma once
#include "fex_rbe3_bind.h"
#include "fex_rbe2.h"
#include "fex_gravity.h"

namespace fexk {

// Rbe2Arrays of the list of 15 tensors (order above), nn nodes; checks sizes and contiguity.
inline Rbe2Arrays make_rbe2(std::vector<torch::Tensor>& T, int64_t nn) {
    TORCH_CHECK(T.size() == 15, "fex_rbe2: expected 15 tensors of the group");
    Rbe2Arrays R;
    const int64_t nc = R.nc = (int)T[2].numel(), ne = R.ne = (int)T[1].numel();
    R.ptr = ptr3<int32_t>(T[0], nc + 1, "ptr"); R.nodes = ptr3<int32_t>(T[1], ne, "nodes"); R.ind = ptr3<int32_t>(T[2], nc, "ind");
    R.only = ptr3<int32_t>(T[3], nc, "only"); R.Pt = ptr3<double>(T[4], 9 * nc, "Pt"); R.Pr = ptr3<double>(T[5], 9 * nc, "Pr");
    R.M = ptr3<double>(T[6], nc, "M"); R.I = ptr3<double>(T[7], nc, "I"); R.F = ptr3<double>(T[8], 6 * nc, "F");
    R.A = ptr3<double>(T[9], 6 * nc, "A"); R.R = ptr3<double>(T[10], 6 * nc, "R"); R.ke = ptr3<double>(T[11], nc, "ke");
    R.tf = ptr3<double>(T[12], 3 * nn, "tf"); R.tm = ptr3<double>(T[13], 3 * nn, "tm"); R.ap = ptr3<double>(T[14], 6 * nn, "ap");
    return R;
}

// WeightArrays of the nodes (int32), their forces, the amplitude (one number) and fext.
inline fexw::WeightArrays make_weight(torch::Tensor& nodes, torch::Tensor& F, torch::Tensor& amp, torch::Tensor& fext, int64_t dof) {
    TORCH_CHECK(amp.numel() == 1 && dof >= 0 && dof < 3 && fext.is_contiguous() && F.numel() == nodes.numel(), "fex_gravity: arrays");
    return {(int)nodes.numel(), (int)dof, nodes.data_ptr<int32_t>(), F.data_ptr<double>(), amp.data_ptr<double>(), fext.data_ptr<double>()};
}

}  // namespace fexk
