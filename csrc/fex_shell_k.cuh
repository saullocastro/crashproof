// =======================================================================================
// fex_shell_k.cuh: CUDA element kernel of the shell blocks for one LAY of shell_element,
// included by fex_shell_k0.cu .. fex_shell_k5.cu with FEX_LAY and FEX_LAUNCH defined. LAY: 0 point
// materials, 1 layered section, 2 layered section with CCF3DPlaneStress plies, 3 point material
// with FLD criteria, 4 tabulated or heated J2 material and general FailureMaterial, 5 anisotropic
// plasticity (separate instantiations, so the register use of one does not change with the others).
// =======================================================================================
#include "fex_shell_launch.h"

// kernel parameter block within the 4 KB limit of the kernel arguments (under 2 kB with MAXN = 32
// and MAXFLD = 4; the ply materials are in the device buffer ShellBlockBase::mats, reached through
// P.ply and P.ccf)
static_assert(sizeof(fexs::ShellParams) + sizeof(fexs::ShellArrays) + 2 * sizeof(double) + sizeof(void*) <= 4096,
              "fex_shell: kernel parameters above 4 KB");

namespace {
// k_shell: kernel of one increment, one thread per element. dtv: device memory [dt, alpha], one row or
// one per design (S.des), or null (the values dt, alpha).
// Notes: element e writes only its own rows; the nodal sums are in k_gather.
// References: shell_element (fex_shell.h).
__global__ void k_shell(fexs::ShellParams P, fexs::ShellArrays S, double dt, double alpha, const double* dtv) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) {
        const double d0 = fexb::inc_of<2>(S, dtv, e, 0, dt), d1 = fexb::inc_of<2>(S, dtv, e, 1, alpha);
        fexs::shell_element<FEX_LAY>(P, S, e, d0, d1);
    }
}
}  // namespace

namespace fexs {
// FEX_LAUNCH: launch k_shell for the elements of the block on the stream st, be threads per
// CUDA block.
void FEX_LAUNCH(const ShellParams& P, const ShellArrays& S, double dt, double alpha, const double* dtv, int be,
                cudaStream_t st) {
    k_shell<<<(P.ne + be - 1) / be, be, 0, st>>>(P, S, dt, alpha, dtv);
}
}  // namespace fexs
