// fex_cuda_kc.cu: CUDA element kernel, ccf3d with the Green-Naghdi frame, see fex_cuda_launch.h
#include "fex_cuda_kind.cuh"

#ifdef FEX_HAVE_CCF3D
namespace fex {
// Copy the material table to the constant memory of this unit.
cudaError_t set_mats_ccf(const Mats& M) { return copy_mats(M); }
// Launch the ccf3d element kernel (MODE 2, after launch_search) on the n elements of list, in
// blocks of be threads on stream st.
void launch_ccf(const Arrays& A, const int32_t* list, int n, double dt, int be, cudaStream_t st) {
    k_element_kind<CCF, 1, 2><<<blocks(n, be), be, 0, st>>>(A, list, n, dt);
}
}  // namespace fex
#endif
