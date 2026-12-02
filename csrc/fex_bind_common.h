// shared host-side helpers of the CPU and CUDA bindings
#pragma once
#include <torch/extension.h>
#include <vector>
#include "fex_core.h"

namespace fex {

inline Mats make_mats(const std::vector<int64_t>& types, const std::vector<int64_t>& gn,
                      const std::vector<double>& lam, const std::vector<double>& mu,
                      const std::vector<double>& sy, torch::Tensor C, torch::Tensor ccf) {
    Mats M;
    auto Cc = C.to(torch::kCPU).contiguous();
    auto cc = ccf.to(torch::kCPU).contiguous();
    const double* Cp = Cc.data_ptr<double>();
    const double* cp = cc.data_ptr<double>();
    int n = (int)types.size();
    TORCH_CHECK(n <= MAXMAT, "too many materials");
    for (int k = 0; k < MAXMAT; k++) {
        MatSlot& s = M.m[k];
        s.type = k < n ? (int)types[k] : ISO;
        s.gn = k < n ? (int)gn[k] : 0;
        s.lam = k < n ? lam[k] : 0.;
        s.mu = k < n ? mu[k] : 0.;
        s.sy = k < n ? sy[k] : 0.;
        for (int i = 0; i < 36; i++) s.C[i] = k < n ? Cp[36 * k + i] : 0.;
#ifdef FEX_HAVE_CCF3D
        if (k < n && s.type == CCF) ccf3d_init(cp + 23 * k, s.ccf);
#endif
    }
    return M;
}

inline Arrays make_arrays(const std::vector<torch::Tensor>& T, int64_t ne, int64_t nn, double b1, double b2,
                          int64_t del_any, double jdel, int64_t del_inv) {
    TORCH_CHECK(T.size() == 29, "expected 29 tensors");
    for (auto& t : T) TORCH_CHECK(t.is_contiguous(), "tensors must be contiguous");
    Arrays A;
    A.X0 = T[0].data_ptr<double>(); A.u = T[1].data_ptr<double>(); A.du = T[2].data_ptr<double>();
    A.v = T[3].data_ptr<double>(); A.a = T[4].data_ptr<double>(); A.rf = T[5].data_ptr<double>();
    A.fint = T[6].data_ptr<double>(); A.mass = T[7].data_ptr<double>(); A.pval = T[8].data_ptr<double>();
    A.presc = T[9].data_ptr<uint8_t>(); A.wk = T[10].data_ptr<double>();
    A.node_ptr = T[11].data_ptr<int32_t>(); A.node_adj = T[12].data_ptr<int32_t>();
    A.conn = T[13].data_ptr<int32_t>(); A.Q = T[14].data_ptr<double>(); A.emat = T[15].data_ptr<int32_t>();
    A.rho_s = T[16].data_ptr<double>(); A.cd = T[17].data_ptr<double>();
    A.stress = T[18].data_ptr<double>(); A.le = T[19].data_ptr<double>(); A.sdv = T[20].data_ptr<double>();
    A.Tj = T[21].data_ptr<double>(); A.ener = T[22].data_ptr<double>();
    A.ipact = T[23].data_ptr<uint8_t>(); A.eact = T[24].data_ptr<uint8_t>();
    A.fe = T[25].data_ptr<double>(); A.eie = T[26].data_ptr<double>(); A.evd = T[27].data_ptr<double>();
    A.detJ0 = T[28].data_ptr<double>();
    A.ne = (int)ne; A.nn = (int)nn; A.b1 = b1; A.b2 = b2; A.del_any = (int)del_any;
    A.jdel = jdel; A.del_inv = (int)del_inv;
    return A;
}

}  // namespace fex
