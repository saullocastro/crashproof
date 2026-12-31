// fex_shell4fi_bind.h: host-side packing of the fully integrated shell, shared by its CPU and CUDA bindings:
// the block of fex_shell_bind.h with the state of the Gauss points (FiArrays)
#pragma once
#include "fex_shell_bind.h"
#include "fex_shell_fi_loops.h"

namespace fexs {
struct FiBlockBase : ShellBlockBase {
    std::vector<torch::Tensor> G;
    FiArrays F;
    int mat;   // MAT of fex_shell_fi.h
    // curves(sm): J2 material with tabulated hardening and nothing else
    static bool curves(const ShellParams& P, const std::vector<double>& p) {
        ShellMat F;
        PlyMat Y[MAXPLY];
        CCF3DProps C[MAXPLY];
        bool gen = false, an = false;
        make_params(p, Y, C, F, gen, an);                      // the ShellMat on the host
        return gen && F.h.htype == 1 && !F.tens && !F.h.x.therm && !F.h.x.fm && !F.imm && P.m.iplas == 1 && P.m.rmap == 0;
    }
    FiBlockBase(std::vector<torch::Tensor> elem, std::vector<double> p, std::vector<torch::Tensor> state)
        : ShellBlockBase(elem, std::vector<double>(p.begin(), p.end() - 1)), G(state) {
        TORCH_CHECK(P.kind == 3 && P.m.type <= 1 && !P.fm && lay != 5, "fex_shell4fi: settings of the block");
        TORCH_CHECK(G.size() == 7, "fex_shell4fi: expected 7 state tensors");
        const int64_t ne = P.ne, n[6] = {12 * ne, 12 * ne, 8 * ne, 12 * ne, ne, 4 * ne};
        double** const d[6] = {&F.Ng, &F.Mg, &F.Qg, &F.Nel, &F.edamp, &F.taud};
        for (int i = 0; i < 6; i++) {
            TORCH_CHECK(G[i].is_contiguous() && G[i].scalar_type() == torch::kFloat64 && G[i].numel() == n[i],
                        "fex_shell4fi: state tensor ", i);
            *d[i] = G[i].data_ptr<double>();
        }
        TORCH_CHECK(G[6].numel() == 0 || (G[6].is_contiguous() && G[6].scalar_type() == torch::kFloat64 && G[6].numel() == 44 * ne),
                    "fex_shell4fi: state of the kinematics 's4'");
        F.s4 = G[6].numel() ? G[6].data_ptr<double>() : nullptr;
        TORCH_CHECK(T[5].numel() == 12 * ne * P.N && T[6].numel() == 4 * ne * P.N * P.nsv && T[9].numel() == 8 * ne,
                    "fex_shell4fi: state of the points");
        TORCH_CHECK(P.dn == 0. || F.Ng != F.Nel, "fex_shell4fi: Nel is the array of Ng");
        TORCH_CHECK(P.m.type == 0 || P.sm || P.nsv == 3, "fex_shell4fi: state variables of the material");
        TORCH_CHECK(!A.kdr || T[21].numel() == ne, "fex_shell4fi: energy of the drill penalty");
        F.nofilter = p.back() != 0.;
        p.pop_back();
        mat = P.sm ? (curves(P, p) ? 3 : 2) : P.m.type;
    }
};
}  // namespace fexs
