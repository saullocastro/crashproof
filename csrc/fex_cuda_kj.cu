// fex_cuda_kj.cu: CUDA element kernel, J2 with the Jaumann frame, see fex_cuda_launch.h
#include "fex_cuda_kind.cuh"

namespace fex {
// Copy the material table to the constant memory of this unit.
cudaError_t set_mats_j2(const Mats& M) { return copy_mats(M); }
// Launch the J2 element kernel on the n elements of list, in blocks of be threads on stream st.
void launch_j2(const Arrays& A, const int32_t* list, int n, double dt, int be, cudaStream_t st) {
    k_element_kind<J2, 0><<<blocks(n, be), be, 0, st>>>(A, list, n, dt);
}
}  // namespace fex
