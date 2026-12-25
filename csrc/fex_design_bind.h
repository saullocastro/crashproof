// =======================================================================================
// fex_design_bind.h: host-side part of fex_design.h for the bindings (needs torch).
// =======================================================================================
#pragma once
#include "fex_torch.h"
#include "fex_design.h"

namespace fexb {
// set_rows: the design of each of the ne elements (int32, 0 .. n - 1) in the arrays A; keeps the tensor in `keep`.
inline void set_rows(DesignRows& A, torch::Tensor& keep, int& nrow, torch::Tensor des, int64_t n, int64_t ne) {
    TORCH_CHECK(des.is_contiguous() && des.scalar_type() == torch::kInt32 && des.numel() == ne && n >= 1,
                "set_designs: one int32 number per element");
    keep = des;
    nrow = (int)n;
    A.des = ne > 0 ? des.data_ptr<int32_t>() : nullptr;
}
// check_table: the increment table of a call has nc columns and a row per design.
inline void check_table(const torch::Tensor& dtv, const DesignRows& A, int nrow, int nc = 2) {
    TORCH_CHECK(dtv.is_contiguous() && dtv.scalar_type() == torch::kFloat64 && dtv.numel() >= (int64_t)nc * (A.des ? nrow : 1),
                "table of the time increments: ", nc, " columns, a row per design");
}
}  // namespace fexb
