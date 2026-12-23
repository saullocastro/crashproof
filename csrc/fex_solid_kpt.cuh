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
__global__ void k_pt(fexv::PtParams P, fexv::PtArrays S, double dt, double alpha, const double* dtv, int phase) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) {
        const double d0 = dtv ? dtv[0] : dt, d1 = dtv ? dtv[1] : alpha;
        fexv::pt_element<FEX_PT_NEN, FEX_PT_NG>(P, S, e, d0, d1, phase);
    }
}
__global__ void k_pt_dt(fexv::PtParams P, fexv::PtArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::pt_dt<FEX_PT_NEN, FEX_PT_NG>(P, S, e);
}
}  // namespace

namespace fexv {
void FEX_PT_LAUNCH(const PtParams& P, const PtArrays& S, double dt, double alpha, const double* dtv, int phase,
                   int be, cudaStream_t st) {
    if (P.ne > 0) k_pt<<<(P.ne + be - 1) / be, be, 0, st>>>(P, S, dt, alpha, dtv, phase);
}
void FEX_PT_LAUNCH_DT(const PtParams& P, const PtArrays& S, int be, cudaStream_t st) {
    if (P.ne > 0) k_pt_dt<<<(P.ne + be - 1) / be, be, 0, st>>>(P, S);
}
}  // namespace fexv
