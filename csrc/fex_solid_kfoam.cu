// =======================================================================================
// fex_solid_kfoam.cu: CUDA kernels of the Hex8R and Tet4 blocks with a foam or honeycomb material
// (instances FO of hex_element and tet_element, fex_solid_foam.h), launched as those of
// fex_solid_k3d.cu.
// =======================================================================================
#include "fex_solid_launch.h"

namespace {
__global__ void k_hex_foam(fexv::HexParams P, fexv::HexArrays S, double dt, double alpha, const double* dtv) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::hex_element<true>(P, S, e, dtv ? dtv[0] : dt, dtv ? dtv[1] : alpha);
}
__global__ void k_tet_foam(fexv::TetParams P, fexv::TetArrays S, double dt, double alpha, const double* dtv) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::tet_element<true>(P, S, e, dtv ? dtv[0] : dt, dtv ? dtv[1] : alpha);
}
}  // namespace

namespace fexv {
void launch_hex_foam(const HexParams& P, const HexArrays& S, double dt, double alpha, const double* dtv, int be,
                     int bn, cudaStream_t st) {
    if (P.ne > 0) k_hex_foam<<<(P.ne + be - 1) / be, be, 0, st>>>(P, S, dt, alpha, dtv);
    launch_gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb, bn, st);
}
void launch_tet_foam(const TetParams& P, const TetArrays& S, double dt, double alpha, const double* dtv, int be,
                     int bn, cudaStream_t st) {
    if (P.ne > 0) k_tet_foam<<<(P.ne + be - 1) / be, be, 0, st>>>(P, S, dt, alpha, dtv);
    launch_gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb, bn, st);
}
}  // namespace fexv
