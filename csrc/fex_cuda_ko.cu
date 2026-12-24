// fex_cuda_ko.cu: CUDA element kernel, any material without a kernel of its own, see fex_cuda_launch.h
#include "fex_cuda_kind.cuh"

namespace fex {
// Copy the material table to the constant memory of this unit.
cudaError_t set_mats_other(const Mats& M) { return copy_mats(M); }
// Launch the general element kernel (type and frame read at run time) on the n elements of
// list, in blocks of be threads on stream st.
void launch_other(const Arrays& A, const int32_t* list, int n, double dt, int be, cudaStream_t st) {
    k_element_kind<-1, -1><<<blocks(n, be), be, 0, st>>>(A, list, n, dt);
}
}  // namespace fex
