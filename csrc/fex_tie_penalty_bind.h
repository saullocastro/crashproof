// =======================================================================================
// fex_tie_penalty_bind.h: host-side packing of the penalty ties (fex_tie_penalty.h), shared by the CPU and CUDA bindings of the rigid
// extension. Stateless as fex_rigid_bind.h: every call receives the tensors of the block (crashproof/explicit/fused_tie_penalty.py) and of
// the solver.
//
//   block  list of 13 tensors: 0 sec 1 seg 2 len (may be empty) 3 un 4 uptr 5 uent (int32), 6 H 7 HR 8 r 9 f 10 m 11 eint 12 dte (float64)
//   node   list of 5 tensors: 0 X0 1 u 2 w 3 fint 4 mint (nn, 3) float64
// =======================================================================================
#pragma once
#include "fex_rbe3_bind.h"
#include "fex_tie_penalty.h"

namespace fexy {

// PenaltyArrays of the list of 13 tensors (order above); checks sizes and contiguity.
inline PenaltyArrays make_penalty(std::vector<torch::Tensor>& T, double k) {
    using fexk::ptr3;
    TORCH_CHECK(T.size() == 13 && T[1].dim() == 2, "fex_tie_penalty: expected 13 tensors of the block");
    PenaltyArrays P;
    const int64_t ns = P.ns = (int)T[0].numel(), nk = P.nk = (int)T[1].size(1), nu = P.nu = (int)T[3].numel();
    P.k = k;
    P.sec = ptr3<int32_t>(T[0], ns, "sec"); P.seg = ptr3<int32_t>(T[1], ns * nk, "seg"); P.len = ptr3<int32_t>(T[2], ns, "len");
    P.un = ptr3<int32_t>(T[3], nu, "un"); P.uptr = ptr3<int32_t>(T[4], nu + 1, "uptr"); P.uent = ptr3<int32_t>(T[5], T[5].numel(), "uent");
    P.H = ptr3<double>(T[6], ns * nk, "H"); P.HR = ptr3<double>(T[7], ns * nk, "HR");
    P.r = ptr3<double>(T[8], 3 * ns, "r"); P.f = ptr3<double>(T[9], 3 * ns, "f"); P.m = ptr3<double>(T[10], 3 * ns, "m");
    P.eint = ptr3<double>(T[11], ns, "eint"); P.dte = ptr3<double>(T[12], ns, "dte");
    return P;
}

// PenaltyNodes of the list of 5 solver tensors (order above).
inline PenaltyNodes make_penalty_nodes(std::vector<torch::Tensor>& T) {
    TORCH_CHECK(T.size() == 5, "fex_tie_penalty: expected 5 node tensors");
    double* d[5];
    for (int i = 0; i < 5; i++) d[i] = fexk::ptr3<double>(T[i], T[0].numel(), "a nodal array");
    return PenaltyNodes{d[0], d[1], d[2], nullptr, d[3], d[4]};
}

}  // namespace fexy
