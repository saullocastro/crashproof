// fex_edge_bind.h: torch side of the edge contact, shared by fex_edge_cpu.cpp and fex_edge_cuda.cpp: tensors -> fexe::Arrays
#pragma once
#include "fex_contact_bind.h"
#include "fex_edge.h"

namespace fexe {
// D: X0, u, v, mass, h, ke, len, S, Snew, o, g, f, stifn, sk (float64)
// I: edge, round, level, seg, ci, cj, group, gptr, gpair, flip, gflip, count, nptr, ent, recv (int32); par: fric, vis, stfac, stfac_mdt (two borders, others; 0, 0: ke follows the increment)
inline Arrays arrays(const std::vector<torch::Tensor>& D, const std::vector<torch::Tensor>& I, const std::vector<double>& par) {
    TORCH_CHECK(D.size() == 14 && I.size() == 15 && par.size() == 5, "fex_edge: number of arrays");
    for (const auto& t : D) TORCH_CHECK(t.scalar_type() == torch::kFloat64 && t.is_contiguous(), "fex_edge: float64 arrays expected");
    for (const auto& t : I) TORCH_CHECK(t.scalar_type() == torch::kInt32 && t.is_contiguous(), "fex_edge: int32 arrays expected");
    Arrays A;
    A.nn = (int)D[0].size(0);
    A.m = (int)I[4].size(0);
    TORCH_CHECK(D[7].numel() == (int64_t)NS * A.m && D[8].numel() == (int64_t)NS * A.m && D[9].numel() == (int64_t)NO * A.m &&
                D[10].numel() == (int64_t)NG * A.m && I[14].numel() == A.m && I[13].numel() == (int64_t)4 * A.m, "fex_edge: sizes of the pairs");
    auto d = [&](int k) { return D[k].data_ptr<double>(); };
    auto i = [&](int k) { return I[k].data_ptr<int32_t>(); };
    A.X0 = d(0); A.u = d(1); A.v = d(2); A.mass = d(3); A.h = d(4); A.ke = d(5); A.len = d(6);
    A.S = d(7); A.Snew = d(8); A.o = d(9); A.g = d(10); A.f = d(11); A.stifn = d(12); A.sk = d(13);
    A.edge = i(0); A.round = i(1); A.level = i(2); A.seg = i(3); A.ci = i(4); A.cj = i(5); A.group = i(6); A.gptr = i(7);
    A.gpair = i(8); A.flip = i(9); A.gflip = i(10); A.count = i(11); A.nptr = i(12); A.ent = i(13); A.recv = i(14);
    A.fric = par[0]; A.vis = par[1]; A.stfac = par[2]; A.mdt[0] = par[3]; A.mdt[1] = par[4];
    return A;
}
// increment and number of pairs of step_dev
inline void check_dev(const torch::Tensor& dtv, const torch::Tensor& count) {
    TORCH_CHECK(dtv.numel() == 1 && dtv.scalar_type() == torch::kFloat64 && count.numel() == 1 && count.scalar_type() == torch::kInt32, "fex_edge: dtv, count");
}
}  // namespace fexe
