// =======================================================================================
// fex_tied_bind.h: host-side packing of the tied interface (fex_tied.h), shared by the CPU and
// CUDA bindings of the rigid extension (fex_rigid_cpu.cpp, fex_rigid_cuda.cpp). Stateless as
// fex_rigid_bind.h: every call receives the tensors of the interface
// (crashproof/explicit/fused_tied.py, FusedTiedType2) and of the solver.
//
//   tie   list of 33 tensors: 0 sec 1 seg (int32), 2 H 3 H2 4 rmask 5 ms 6 Is (float64), 7 mn
//         8 qptr 9 qent (int32), 10 Ir_base 11 fsec 12 msec 13 dsec 14 mom 15 Ins 16 fnft 17 Fm
//         18 Mm 19 sums 20 impulse 21 mass 22 Ir (float64), 23 presc (bool (nn, 6)),
//         24 Iadd 25 Mprev 26 Iprev (float64; the last two empty without other ties on the main nodes)
//         27 Fup 28 Mup 29 Iup (float64; empty without ties that hang on the secondary nodes), 30 arm (float64, or empty),
//         31 face (int32 (ns, 4)), 32 len (int32 (ns), or empty: rows of full width);
//         rmask, Ir_base, dsec, mom, Ins, Iadd may be empty without rotational coupling
//   node  list of 15 tensors: 0 X0 1 u 2 v 3 w 4 fext 5 fcont 6 fint 7 mext 8 mcont 9 mint
//         (nn, 3) float64, 10 rot (nn,) bool, 11 a 12 wd 13 rf 14 rm (nn, 3); entries a function
//         does not use may be empty tensors
//   rotc  1: rotational coupling
//   dtv   float64 tensor on the device: [dt]
// =======================================================================================
#pragma once
#include "fex_torch.h"
#include <vector>
#include "fex_tied.h"

namespace fext {

// Data pointer of a tensor, null when it is empty.
template <typename T>
inline T* tp(torch::Tensor& t) { return t.numel() ? t.data_ptr<T>() : nullptr; }

// TieArrays of the list of 33 interface tensors (order above); checks the count, contiguity and
// the tensors needed by the rotational coupling.
inline TieArrays make_tie(std::vector<torch::Tensor>& T, int64_t rotc) {
    TORCH_CHECK(T.size() == 33, "fex_tied: expected 33 interface tensors");
    for (auto& t : T) TORCH_CHECK(t.is_contiguous(), "fex_tied: interface tensors must be contiguous");
    TieArrays A;
    A.ns = (int)T[0].numel();
    A.nq = (int)T[7].numel();
    A.rotc = (int)rotc;
    A.K = A.ns ? (int)(T[1].numel() / A.ns) : 4;
    A.sec = tp<int32_t>(T[0]); A.seg = tp<int32_t>(T[1]); A.H = tp<double>(T[2]); A.H2 = tp<double>(T[3]);
    A.rmask = tp<double>(T[4]); A.ms = tp<double>(T[5]); A.Is = tp<double>(T[6]); A.mn = tp<int32_t>(T[7]);
    A.qptr = tp<int32_t>(T[8]); A.qent = tp<int32_t>(T[9]); A.Ir_base = tp<double>(T[10]);
    A.fsec = tp<double>(T[11]); A.msec = tp<double>(T[12]); A.dsec = tp<double>(T[13]); A.mom = tp<double>(T[14]);
    A.Ins = tp<double>(T[15]); A.fnft = tp<double>(T[16]); A.Fm = tp<double>(T[17]); A.Mm = tp<double>(T[18]);
    A.sums = tp<double>(T[19]); A.impulse = tp<double>(T[20]); A.mass = tp<double>(T[21]); A.Ir = tp<double>(T[22]);
    A.presc = tp<bool>(T[23]);
    A.Iadd = tp<double>(T[24]); A.Mprev = tp<double>(T[25]); A.Iprev = tp<double>(T[26]);
    A.Fup = tp<double>(T[27]); A.Mup = tp<double>(T[28]); A.Iup = tp<double>(T[29]); A.arm = tp<double>(T[30]);
    A.face = tp<int32_t>(T[31]); A.len = tp<int32_t>(T[32]);
    TORCH_CHECK(T[2].numel() == T[1].numel() && T[3].numel() == T[1].numel() && T[31].numel() == 4 * (int64_t)A.ns, "fex_tied: rows of the main nodes");
    TORCH_CHECK(!A.rotc || (A.rmask && A.Ir_base && A.dsec && A.mom && A.Ins && A.Iadd),
                "fex_tied: rotational coupling needs rmask, Ir_base, dsec, mom, Ins, Iadd");
    return A;
}

// TieNodes of the list of 15 solver tensors (order above); checks the count and contiguity.
inline TieNodes make_tie_nodes(std::vector<torch::Tensor>& T) {
    TORCH_CHECK(T.size() == 15, "fex_tied: expected 15 node tensors");
    for (auto& t : T) TORCH_CHECK(t.is_contiguous(), "fex_tied: node tensors must be contiguous");
    TieNodes N;
    N.X0 = tp<double>(T[0]); N.u = tp<double>(T[1]); N.v = tp<double>(T[2]); N.w = tp<double>(T[3]);
    N.fext = tp<double>(T[4]); N.fcont = tp<double>(T[5]); N.fint = tp<double>(T[6]); N.mext = tp<double>(T[7]);
    N.mcont = tp<double>(T[8]); N.mint = tp<double>(T[9]); N.rot = tp<bool>(T[10]); N.a = tp<double>(T[11]);
    N.wd = tp<double>(T[12]); N.rfs = tp<double>(T[13]); N.rms = tp<double>(T[14]);
    return N;
}

}  // namespace fext
