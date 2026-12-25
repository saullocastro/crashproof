// =======================================================================================
// fex_shell_t.cuh: CUDA element kernel of the three-node shell (fex_shell_tri.h) for one LAY,
// included by fex_shell_t0.cu, t2, t4 and t5 with FEX_LAY and FEX_LAUNCH defined; the unit of LAY 0
// also has the element time step.
// =======================================================================================
#include "fex_shell_launch.h"
#include "fex_shell_tri.h"

namespace {
// k_tri: kernel of one increment of the three-node shell, one thread per element; dtv as in
// k_shell.
// Notes: element e writes only its own rows; the nodal sums are in k_gather.
// References: tri_element (fex_shell_tri.h).
__global__ void k_tri(fexs::ShellParams P, fexs::ShellArrays S, double dt, double alpha, const double* dtv) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexs::tri_element<FEX_LAY>(P, S, e, fexb::inc_of<2>(S, dtv, e, 0, dt), fexb::inc_of<2>(S, dtv, e, 1, alpha));
}
#if FEX_LAY == 0
// k_tri_dt: kernel of the element time step on the current geometry, one thread per element.
// Notes: compiled in the unit of LAY 0 only.
// References: tri_dt (fex_shell_tri.h).
__global__ void k_tri_dt(fexs::ShellParams P, fexs::ShellArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexs::tri_dt(P, S, e);
}
#endif
}  // namespace

namespace fexs {
// FEX_LAUNCH: launch k_tri for the elements of the block on the stream st, be threads per CUDA
// block.
void FEX_LAUNCH(const ShellParams& P, const ShellArrays& S, double dt, double alpha, const double* dtv, int be,
                cudaStream_t st) {
    k_tri<<<(P.ne + be - 1) / be, be, 0, st>>>(P, S, dt, alpha, dtv);
}
#if FEX_LAY == 0
// launch_tri_dt: launch k_tri_dt on the stream st, be threads per CUDA block.
void launch_tri_dt(const ShellParams& P, const ShellArrays& S, int be, cudaStream_t st) {
    k_tri_dt<<<(P.ne + be - 1) / be, be, 0, st>>>(P, S);
}
#endif
}  // namespace fexs
