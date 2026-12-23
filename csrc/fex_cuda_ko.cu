// fex_cuda_ko.cu: CUDA element kernel, any material without a kernel of its own, see fex_cuda_launch.h
#include "fex_cuda_kind.cuh"

namespace fex {
cudaError_t set_mats_other(const Mats& M) { return copy_mats(M); }
void launch_other(const Arrays& A, const int32_t* list, int n, double dt, int be, cudaStream_t st) {
    k_element_kind<-1, -1><<<blocks(n, be), be, 0, st>>>(A, list, n, dt);
}
}  // namespace fex
