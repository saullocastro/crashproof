// =======================================================================================
// fex_solid_kfoam.cu: CUDA kernels of the Hex8R and Tet4 blocks with a foam or honeycomb material
// (instances FO of hex_element and tet_element, fex_solid_foam.h), launched as those of
// fex_solid_k3d.cu.
// =======================================================================================
#include "fex_solid_launch.h"

namespace {
// k_hex_foam: kernel of hex_element<true> (Hex8R, foam or honeycomb), one thread per element.
// Parameters:
//   dt, alpha  increment and strain-rate filter coefficient, read when dtv is null
//   dtv        device memory [dt, alpha] (device-time mode), or null
// Notes: The increment comes from dtv or from the values.
// References:
//   hex8r.py, Hex8R.forces; foam.py, TabulatedFoam.update, Honeycomb.update (torch reference).
__global__ void k_hex_foam(fexv::HexParams P, fexv::HexArrays S, double dt, double alpha, const double* dtv) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::hex_element<true>(P, S, e, fexb::inc_of<2>(S, dtv, e, 0, dt), fexb::inc_of<2>(S, dtv, e, 1, alpha));
}
// k_tet_foam: kernel of tet_element<true> (Tet4, foam or honeycomb), one thread per element.
// Parameters:
//   dt, alpha  increment and strain-rate filter coefficient, read when dtv is null
//   dtv        device memory [dt, alpha] (device-time mode), or null
// Notes: The increment comes from dtv or from the values.
// References:
//   tetpenta.py, _PointSolid.forces (torch reference).
//   foam.py, TabulatedFoam.update, Honeycomb.update (torch reference).
__global__ void k_tet_foam(fexv::TetParams P, fexv::TetArrays S, double dt, double alpha, const double* dtv) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::tet_element<true>(P, S, e, fexb::inc_of<2>(S, dtv, e, 0, dt), fexb::inc_of<2>(S, dtv, e, 1, alpha));
}
}  // namespace

namespace fexv {
// launch_hex_foam: forces of a Hex8R block of foam or honeycomb: k_hex_foam, then the gather.
// Parameters:
//   dtv     device memory [dt, alpha], or null: the values dt, alpha
//   be, bn  threads per block of the element and node kernels
// Notes: No element launch for P.ne = 0; the gather runs after the elements on the same stream.
// References:
//   hex8r.py, Hex8R.forces; foam.py, TabulatedFoam.update, Honeycomb.update (torch reference).
void launch_hex_foam(const HexParams& P, const HexArrays& S, double dt, double alpha, const double* dtv, int be,
                     int bn, cudaStream_t st) {
    if (P.ne > 0) k_hex_foam<<<(P.ne + be - 1) / be, be, 0, st>>>(P, S, dt, alpha, dtv);
    launch_gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb, bn, st);
}
// launch_tet_foam: forces of a Tet4 block of foam or honeycomb: k_tet_foam, then the gather.
// Parameters:
//   dtv     device memory [dt, alpha], or null: the values dt, alpha
//   be, bn  threads per block of the element and node kernels
// Notes: No element launch for P.ne = 0; the gather runs after the elements on the same stream.
// References:
//   tetpenta.py, _PointSolid.forces (torch reference).
//   foam.py, TabulatedFoam.update, Honeycomb.update (torch reference).
void launch_tet_foam(const TetParams& P, const TetArrays& S, double dt, double alpha, const double* dtv, int be,
                     int bn, cudaStream_t st) {
    if (P.ne > 0) k_tet_foam<<<(P.ne + be - 1) / be, be, 0, st>>>(P, S, dt, alpha, dtv);
    launch_gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb, bn, st);
}
}  // namespace fexv
