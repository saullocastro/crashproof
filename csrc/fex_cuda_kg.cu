// fex_cuda_kg.cu: CUDA kernel of all elements, any material, see fex_cuda_launch.h
#include "fex_cuda_mats.cuh"

namespace {
// k_element: element, one thread per element e; the materials are read from c_mats.
// Arguments as element.
__global__ void k_element(fex::Arrays A, double dt) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < A.ne) fex::element(A, c_mats, e, dt);
}
}  // namespace

namespace fex {
// Copy the material table to the constant memory of this unit.
cudaError_t set_mats_all(const Mats& M) { return copy_mats(M); }
// Launch k_element on all elements, in blocks of be threads on stream st.
void launch_element(const Arrays& A, double dt, int be, cudaStream_t st) {
    k_element<<<blocks(A.ne, be), be, 0, st>>>(A, dt);
}
}  // namespace fex
