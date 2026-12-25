// =======================================================================================
// fex_solid_kpt.cuh: CUDA kernels of one kind of point solid (fex_solid_pt.h), included by
// fex_solid_kpt4.cu (Tet4, nodal pressure), fex_solid_kpt10.cu (Tet10M) and fex_solid_kpt6.cu
// (Penta6) with FEX_PT_NEN, FEX_PT_NG and the names of the launch functions defined; one
// translation unit per kind, so nvcc compiles them in parallel.
// =======================================================================================
#include "fex_solid_launch.h"

static_assert(sizeof(fexv::PtParams) + sizeof(fexv::PtArrays) + 3 * sizeof(double) + sizeof(void*) + sizeof(int)
                  <= 4096, "fex_solid: kernel parameters above 4 KB");

namespace {
// k_pt: kernel of the element routine pt_element, one thread per element e < P.ne.
// Parameters:
//   P, S       settings and device arrays of the block (PtParams, PtArrays)
//   dt, alpha  increment and strain-rate filter coefficient, read when dtv is null
//   dtv        device memory [dt, alpha] (device-time mode), or null
//   phase      0 the whole element; 1, 2 the two element passes of the nodal pressure
// Notes: threads past P.ne return at once; the element routine is inlined once.
// References:
//   tetpenta.py, _PointSolid.forces (torch reference).
__global__ void k_pt(fexv::PtParams P, fexv::PtArrays S, double dt, double alpha, const double* dtv, int phase) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) {
        const double d0 = fexb::inc_of<2>(S, dtv, e, 0, dt), d1 = fexb::inc_of<2>(S, dtv, e, 1, alpha);
        fexv::pt_element<FEX_PT_NEN, FEX_PT_NG>(P, S, e, d0, d1, phase);
    }
}
// k_pt_dt: kernel of the element time steps pt_dt, one thread per element e < P.ne.
// Notes: writes S.dte.
// References:
//   tetpenta.py, _PointSolid.stable_dt_current (torch reference).
__global__ void k_pt_dt(fexv::PtParams P, fexv::PtArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::pt_dt<FEX_PT_NEN, FEX_PT_NG>(P, S, e);
}
}  // namespace

namespace fexv {
// FEX_PT_LAUNCH: launch of k_pt on the stream st (launch_pt4, launch_pt10 or launch_pt6).
// Parameters:
//   dtv    device memory [dt, alpha], or null: the values dt, alpha
//   phase  pass of pt_element
//   be     threads per block
// Notes: ceil(ne / be) blocks; no launch for an empty block of elements.
// References:
//   tetpenta.py, _PointSolid.forces (torch reference).
void FEX_PT_LAUNCH(const PtParams& P, const PtArrays& S, double dt, double alpha, const double* dtv, int phase,
                   int be, cudaStream_t st) {
    if (P.ne > 0) k_pt<<<(P.ne + be - 1) / be, be, 0, st>>>(P, S, dt, alpha, dtv, phase);
}
// FEX_PT_LAUNCH_DT: launch of k_pt_dt on the stream st (launch_pt4_dt, _pt10_dt or _pt6_dt).
// Notes: ceil(ne / be) blocks of be threads; no launch for an empty block of elements.
// References:
//   tetpenta.py, _PointSolid.stable_dt_current (torch reference).
void FEX_PT_LAUNCH_DT(const PtParams& P, const PtArrays& S, int be, cudaStream_t st) {
    if (P.ne > 0) k_pt_dt<<<(P.ne + be - 1) / be, be, 0, st>>>(P, S);
}
}  // namespace fexv
