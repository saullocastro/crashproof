// fex_cuda_ks.cu: CUDA kernels of the ccf3d plane search in a separate pass, see fex_cuda_launch.h
#include <algorithm>
#include "fex_cuda_mats.cuh"

#ifdef FEX_HAVE_CCF3D
namespace {
// k_probe: element<CCF, 1, 1> (probe) of the elements A.plist_prv (those whose plane bound
// failed in the previous increment), grid-stride over their count.
__global__ void k_probe(fex::Arrays A, double dt) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < *A.pcnt_prv; i += gridDim.x * blockDim.x)
        fex::element<fex::CCF, 1, 1>(A, c_mats, A.plist_prv[i], dt);
}
// k_search: the ccf3d plane search of the points of A.srch_list, one thread per point: the
// ccf3d update of the point (MODE 3, the same code as the element kernel up to the search, on
// the strain increment the probe stored) stops after the search and leaves phi2, alpha, sn in
// the slot, stamped in A.sdone. Every thread of a warp runs the same 180-angle search, so
// the warps do not idle on the few points that need it.
__global__ void k_search(fex::Arrays A, double dt) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < *A.srch_n; i += gridDim.x * blockDim.x) {
        int pt = A.srch_list[i];
        fex::srch_t* sl = A.srch + 9 * pt;
        fex::srch_t de[6], s0[6] = {0, 0, 0, 0, 0, 0}, s1[6];
        for (int k = 0; k < 6; k++) de[k] = sl[k];
        if (ccf3d_vumat<3>(c_mats.m[A.emat[pt / 8]].ccf, de, s0, A.sdv + (size_t)fex::NS * pt, dt, 0., s1, sl))
            A.sdone[pt] = A.stamp;
    }
}
}  // namespace

namespace fex {
// Copy the material table to the constant memory of this unit.
cudaError_t set_mats_search(const Mats& M) { return copy_mats(M); }
// Launch k_probe and k_search for the n ccf3d elements on stream st. The number of blocks is
// capped: the threads stride over lists whose lengths are known on the device only.
void launch_search(const Arrays& A, int n, double dt, int be, cudaStream_t st) {
    k_probe<<<std::min(blocks(n, be), 128), be, 0, st>>>(A, dt);
    k_search<<<(int)std::min<int64_t>((8 * (int64_t)n + 63) / 64, 256), 64, 0, st>>>(A, dt);
}
}  // namespace fex
#endif
