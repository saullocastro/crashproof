// =======================================================================================
// fex_rigid_bind.h: host-side packing shared by the CPU and CUDA bindings of fex_rigid.h.
//
// The bindings are stateless: every call receives the tensors of the rigid-body group
// (crashproof/explicit/fused_rigid.py, RigidGroup) and of the solver, so that restarts and
// tensors reassigned by the solver need no re-registration. Needs torch (fex_torch.h).
//
//   body  list of 19 tensors: 0 nptr 1 nodes 2 flags (int32), 3 rho 4 M 5 Jp 6 R 7 Rold 8 pi 9 V 10 w
//         11 F 12 Mc 13 A 14 wdot 15 rf 16 rm 17 ke (float64), 18 err (int32)
//   node  list of 17 tensors: 0 X0 1 u 2 v 3 w 4 fext 5 fcont 6 fint 7 fadd 8 mext 9 mcont 10 mint
//         (nn, 3) float64, 11 rot (nn,) bool, 12 a 13 wd (nn, 3), 14 acc (nn, 6) or empty,
//         15 rf 16 rm (nn, 3); entries a function does not use may be empty tensors
//   dtv   float64 tensor on the device: [dt, dtavg]
// =======================================================================================
#pragma once
#include "fex_torch.h"
#include <vector>
#include "fex_rigid.h"

namespace fexr {

// Data pointer of a tensor, null when it is empty.
template <typename T>
inline T* pn(torch::Tensor& t) { return t.numel() ? t.data_ptr<T>() : nullptr; }

// RigidArrays of the list of 19 body tensors (order above); checks the count and contiguity.
inline RigidArrays make_body(std::vector<torch::Tensor>& T) {
    TORCH_CHECK(T.size() == 19, "fex_rigid: expected 19 body tensors");
    for (auto& t : T) TORCH_CHECK(t.is_contiguous(), "fex_rigid: body tensors must be contiguous");
    RigidArrays B;
    B.nb = (int)T[2].numel();
    B.nptr = T[0].data_ptr<int32_t>(); B.nodes = T[1].data_ptr<int32_t>(); B.flags = T[2].data_ptr<int32_t>();
    B.rho = T[3].data_ptr<double>(); B.M = T[4].data_ptr<double>(); B.Jp = T[5].data_ptr<double>();
    B.R = T[6].data_ptr<double>(); B.Rold = T[7].data_ptr<double>(); B.pi = T[8].data_ptr<double>();
    B.V = T[9].data_ptr<double>(); B.w = T[10].data_ptr<double>(); B.F = T[11].data_ptr<double>();
    B.Mc = T[12].data_ptr<double>(); B.A = T[13].data_ptr<double>(); B.wdot = T[14].data_ptr<double>();
    B.rf = T[15].data_ptr<double>(); B.rm = T[16].data_ptr<double>(); B.ke = T[17].data_ptr<double>();
    B.err = T[18].data_ptr<int32_t>();
    return B;
}

// NodeArrays of the list of 17 solver tensors (order above); checks the count and contiguity.
inline NodeArrays make_nodes(std::vector<torch::Tensor>& T) {
    TORCH_CHECK(T.size() == 17, "fex_rigid: expected 17 node tensors");
    for (auto& t : T) TORCH_CHECK(t.is_contiguous(), "fex_rigid: node tensors must be contiguous");
    NodeArrays N;
    N.X0 = pn<double>(T[0]); N.u = pn<double>(T[1]); N.v = pn<double>(T[2]); N.w = pn<double>(T[3]);
    N.fext = pn<double>(T[4]); N.fcont = pn<double>(T[5]); N.fint = pn<double>(T[6]); N.fadd = pn<double>(T[7]);
    N.mext = pn<double>(T[8]); N.mcont = pn<double>(T[9]); N.mint = pn<double>(T[10]);
    N.rot = pn<bool>(T[11]); N.a = pn<double>(T[12]); N.wd = pn<double>(T[13]); N.acc = pn<double>(T[14]);
    N.rfs = pn<double>(T[15]); N.rms = pn<double>(T[16]);
    return N;
}

}  // namespace fexr
