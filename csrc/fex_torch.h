// =======================================================================================
// fex_torch.h: the torch headers of the bindings (host code only).
//
// With FEX_TORCH_LIGHT only the tensor class, the pybind11 caster and the few factory functions
// the bindings use: about 970 header files instead of the 5100 of torch/extension.h (all of
// ATen, autograd and torch::nn). Reading them is most of the build time of an extension, above
// all on a network file system. The kernels live in translation units without any torch header
// (fex_*_loops*.cpp on the CPU, fex_*_k*.cu on CUDA).
// =======================================================================================
#pragma once
#ifdef FEX_TORCH_LIGHT
#include <ATen/core/Tensor.h>
#include <ATen/ops/zeros.h>
#include <c10/util/Exception.h>
#include <torch/csrc/utils/pybind.h>
namespace torch {   // the names of torch/types.h used by the bindings
using at::Tensor;
using at::zeros;
using at::dtype;
constexpr auto kFloat64 = at::kDouble;
constexpr auto kInt32 = at::kInt;
constexpr auto kInt64 = at::kLong;
constexpr auto kUInt8 = at::kByte;
constexpr auto kCPU = at::kCPU;
}  // namespace torch
#else
#include <torch/extension.h>
#endif
