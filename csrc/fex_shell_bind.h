// =======================================================================================
// fex_shell_bind.h: host-side packing shared by the CPU and CUDA bindings of fex_shell.h.
//
// ShellBlockBase keeps the element tensors of one shell block (so the pointers stay valid)
// and the block settings; the CPU (fex_shell_cpu.cpp) and CUDA (fex_shell_cuda.cu) modules
// derive the class ShellBlock exposed to Python (crashproof/explicit/fused_shell.py) from it.
// Needs torch/extension.h: host code only.
// =======================================================================================
#pragma once
#include <torch/extension.h>
#include <vector>
#include "fex_shell.h"

namespace fexs {

// Number of entries of the settings vector of make_params and of the element tensor list.
constexpr int NPARAM = 40 + 3 * MAXN;
constexpr int NELEM_T = 23;

// make_params: ShellParams from the flat settings vector of FusedShellMixin._params:
//   0 kind 1 ne 2 N 3 nsv 4 ishell 5 frame 6 rotcorr 7 hgE 8 ithick 9 proj
//   10 hm 11 hf 12 hr 13 kshear 14 dn 15 dm 16 wave 17 dtdamp
//   18 type 19 E 20 nu 21 rho 22 G 23 A11 24 a 25 b 26 n 27 eps_max 28 sig_max 29 c
//   30 eps_dot0 31 icc 32 vp 33 iplas 34 rmap 35 maxit 36 tol
//   37.. zeta (MAXN), wN (MAXN), wM (MAXN)   37 + 3 MAXN drill   38 + 3 MAXN zhu   39 + 3 MAXN kdrill
inline ShellParams make_params(const std::vector<double>& p) {
    TORCH_CHECK((int)p.size() == NPARAM, "fex_shell: expected ", NPARAM, " settings");
    ShellParams P;
    P.kind = (int)p[0]; P.ne = (int)p[1]; P.N = (int)p[2]; P.nsv = (int)p[3]; P.ishell = (int)p[4];
    P.frame = (int)p[5]; P.rotcorr = (int)p[6]; P.hgE = (int)p[7]; P.ithick = (int)p[8]; P.proj = (int)p[9];
    P.hm = p[10]; P.hf = p[11]; P.hr = p[12]; P.kshear = p[13]; P.dn = p[14]; P.dm = p[15];
    P.wave = p[16]; P.dtdamp = p[17];
    PSMat& M = P.m;
    M.type = (int)p[18]; M.E = p[19]; M.nu = p[20]; M.rho = p[21]; M.G = p[22]; M.A11 = p[23];
    M.a = p[24]; M.b = p[25]; M.n = p[26]; M.eps_max = p[27]; M.sig_max = p[28]; M.c = p[29];
    M.eps_dot0 = p[30]; M.icc = (int)p[31]; M.vp = (int)p[32]; M.iplas = (int)p[33]; M.rmap = (int)p[34];
    M.maxit = (int)p[35]; M.tol = p[36];
    for (int k = 0; k < MAXN; k++) {
        P.zeta[k] = p[37 + k]; P.wN[k] = p[37 + MAXN + k]; P.wM[k] = p[37 + 2 * MAXN + k];
    }
    P.drill = p[37 + 3 * MAXN];
    P.zhu = (int)p[38 + 3 * MAXN];
    P.kdrill = p[39 + 3 * MAXN];
    TORCH_CHECK(P.N >= 1 && P.N <= MAXN, "fex_shell: N out of range");
    TORCH_CHECK(P.nsv <= MAXSV, "fex_shell: too many state variables");
    return P;
}

// ShellBlockBase: the element tensors (kept alive here) and settings of one block.
//   elem  22 contiguous tensors on the device of the module (shapes in fex_shell.h):
//          0 conn  1 nlist  2 nptr  3 nadj                         int32
//          4 thk  5 sig  6 sv  7 off                               float64
//          8 active                                                bool
//          9 tau 10 Nres 11 Mres 12 Qres 13 hg 14 eint 15 ehg 16 edis 17 estab 18 fe 19 dte
//          20 mdr 21 edrill 22 hgd                                 float64
//   p     settings vector (make_params)
struct ShellBlockBase {
    std::vector<torch::Tensor> T;
    ShellParams P;
    ShellArrays A;
    ShellBlockBase(std::vector<torch::Tensor> elem, std::vector<double> p) : T(elem), P(make_params(p)) {
        TORCH_CHECK((int)T.size() == NELEM_T, "fex_shell: expected ", NELEM_T, " element tensors");
        for (auto& t : T) TORCH_CHECK(t.is_contiguous(), "fex_shell: tensors must be contiguous");
        A.conn = T[0].data_ptr<int32_t>(); A.nlist = T[1].data_ptr<int32_t>();
        A.nptr = T[2].data_ptr<int32_t>(); A.nadj = T[3].data_ptr<int32_t>();
        A.nb = (int)T[1].numel();
        A.thk = T[4].data_ptr<double>(); A.sig = T[5].data_ptr<double>();
        A.sv = P.nsv > 0 ? T[6].data_ptr<double>() : nullptr;
        A.off = T[7].data_ptr<double>(); A.active = T[8].data_ptr<bool>();
        A.tau = T[9].data_ptr<double>(); A.Nres = T[10].data_ptr<double>(); A.Mres = T[11].data_ptr<double>();
        A.Qres = T[12].data_ptr<double>(); A.hg = T[13].data_ptr<double>(); A.eint = T[14].data_ptr<double>();
        A.ehg = T[15].data_ptr<double>(); A.edis = T[16].data_ptr<double>(); A.estab = T[17].data_ptr<double>();
        A.fe = T[18].data_ptr<double>(); A.dte = T[19].data_ptr<double>();
        A.mdr = T[20].data_ptr<double>(); A.edrill = T[21].data_ptr<double>();
        A.hgd = T[22].data_ptr<double>();
        TORCH_CHECK(T[0].numel() == 4 * P.ne && T[18].numel() == 24 * P.ne, "fex_shell: element count");
    }
    // nodes: pointers to the solver node tensors of this call
    ShellArrays with_nodes(torch::Tensor X0, torch::Tensor u, torch::Tensor v, torch::Tensor w,
                           torch::Tensor fint, torch::Tensor mint) const {
        for (auto* t : {&X0, &u, &v, &w, &fint, &mint})
            TORCH_CHECK(t->is_contiguous() && t->scalar_type() == torch::kFloat64, "fex_shell: node tensors");
        ShellArrays S = A;
        S.X0 = X0.data_ptr<double>(); S.u = u.data_ptr<double>(); S.v = v.data_ptr<double>();
        S.w = w.data_ptr<double>(); S.fint = fint.data_ptr<double>(); S.mint = mint.data_ptr<double>();
        return S;
    }
};

}  // namespace fexs
