// =======================================================================================
// fex_bind_common.h: host-side helpers shared by the CPU and CUDA bindings.
//
// Contents: make_mats (material table from the Python lists) and make_arrays (Arrays of
// pointers from the 29 state tensors). Included by fex_cpu.cpp and fex_cuda.cu, which
// fextorch/fused.py compiles with torch.utils.cpp_extension.load (JIT; flags in the header
// of fex_core.h). Needs torch/extension.h, so it is host code only.
// =======================================================================================
#pragma once
#include <torch/extension.h>
#include <vector>
#include "fex_core.h"

namespace fex {

// make_mats: material table of up to MAXMAT materials.
//
// Parameters (one entry per material k, in the order of Model.materials):
//   types  MatType codes (0 ISO, 1 J2, 2 ORTHO, 3 CCF)
//   gn     1 Green-Naghdi frame, 0 Hughes-Winget / Jaumann
//   lam    first Lame constant [stress] (ISO, J2; 0 otherwise)
//   mu     shear modulus [stress] (ISO, J2; 0 otherwise)
//   sy     yield stress [stress] (J2; 0 otherwise)
//   C      float64 tensor (>= n, 36), any device: row k = 6x6 orthotropic stiffness, row-major,
//          VUMAT order, engineering shear (ORTHO; zeros otherwise)
//   ccf    float64 tensor (>= n, 23), any device: row k = ccf3d PROPS 1-23 (CCF; zeros
//          otherwise), turned into CCF3DProps by ccf3d_init
//   dels   zero-based deletion state variable of each material (< NS), -1 for none
// Returns:
//   Mats; slots k >= n are ISO with zero constants (never referenced by emat)
// Raises:
//   c10::Error (TORCH_CHECK) when there are more than MAXMAT materials, or a deletion
//   variable is out of range
inline Mats make_mats(const std::vector<int64_t>& types, const std::vector<int64_t>& gn,
                      const std::vector<double>& lam, const std::vector<double>& mu,
                      const std::vector<double>& sy, torch::Tensor C, torch::Tensor ccf,
                      const std::vector<int64_t>& dels) {
    Mats M;
    auto Cc = C.to(torch::kCPU).contiguous();
    auto cc = ccf.to(torch::kCPU).contiguous();
    const double* Cp = Cc.data_ptr<double>();
    const double* cp = cc.data_ptr<double>();
    int n = (int)types.size();
    TORCH_CHECK(n <= MAXMAT, "too many materials");
    TORCH_CHECK((int)dels.size() == n, "one deletion variable per material");
    for (int k = 0; k < n; k++) TORCH_CHECK(dels[k] >= -1 && dels[k] < NS, "deletion variable out of range");
    for (int k = 0; k < MAXMAT; k++) {
        MatSlot& s = M.m[k];
        s.type = k < n ? (int)types[k] : ISO;
        s.gn = k < n ? (int)gn[k] : 0;
        s.del_sdv = k < n ? (int)dels[k] : -1;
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

// make_arrays: Arrays of raw pointers into the state tensors of one model.
//
// Parameters:
//   T        29 contiguous tensors on the device of the build, in this order (shapes and
//            meaning in the comment of Arrays, fex_core.h; FusedSolver._tensors):
//             0 X0  1 u  2 du  3 v  4 a  5 rf  6 fint  7 mass  8 pval      float64
//             9 presc                                                      uint8
//            10 wk                                                         float64
//            11 node_ptr  12 node_adj  13 conn                             int32
//            14 Q                                                          float64
//            15 emat                                                       int32
//            16 rho_s  17 cd  18 stress  19 le  20 sdv  21 Tj  22 ener     float64
//            23 ipact  24 eact                                             uint8
//            25 fe  26 eie  27 evd  28 detJ0                               float64
//   ne, nn   number of elements and nodes
//   b1, b2   linear and quadratic bulk viscosity coefficients
//   del_any  1: delete an element when any point is inactive, 0: when all are
//   jdel     inversion threshold (det J <= jdel det J0 deletes)
//   del_inv  1: the inversion rule is active
// Returns:
//   Arrays; the tensors must outlive every launch that uses it (the pointers are not owned)
// Raises:
//   c10::Error (TORCH_CHECK) when the count is not 29, a tensor is not contiguous, or
//   (data_ptr<T>) a tensor has another dtype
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
