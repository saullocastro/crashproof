// =======================================================================================
// fex_solid_k3d.cu: CUDA kernels of the Hex8R, Cohesive8, TShell8 and Tet4 (element pressure)
// blocks of fex_solid.h (one thread per element), the node gathers (one thread per block node,
// no atomics) and the dispatch of the point solids (fex_solid_kpt*.cu). No torch headers:
// launched through fex_solid_launch.h by the binding fex_solid_cuda.cpp.
// =======================================================================================
#include "fex_solid_launch.h"

static_assert(sizeof(fexv::HexParams) + sizeof(fexv::HexArrays) + 3 * sizeof(double) + sizeof(void*) <= 4096,
              "fex_solid: kernel parameters above 4 KB");
static_assert(sizeof(fexv::TshParams) + sizeof(fexv::TshArrays) + 3 * sizeof(double) + sizeof(void*) <= 4096,
              "fex_solid: kernel parameters above 4 KB");

namespace {
// dtv (device memory, device-time mode) or the values: the element routine is inlined once
__global__ void k_hex(fexv::HexParams P, fexv::HexArrays S, double dt, double alpha, const double* dtv) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) {
        const double d0 = dtv ? dtv[0] : dt, d1 = dtv ? dtv[1] : alpha;
        fexv::hex_element(P, S, e, d0, d1);
    }
}
__global__ void k_hex_dt(fexv::HexParams P, fexv::HexArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::hex_dt(P, S, e);
}
__global__ void k_gather3(const int32_t* nlist, const int32_t* nptr, const int32_t* nadj, const double* fe,
                          double* fint, int nb) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < nb) fexv::gather3(nlist, nptr, nadj, fe, fint, j);
}
__global__ void k_gather1(const int32_t* nlist, const int32_t* nptr, const int32_t* nadj, const double* r,
                          double* S, int nb) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < nb) fexv::gather1(nlist, nptr, nadj, r, S, j);
}
__global__ void k_coh(fexv::CohParams P, fexv::CohArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::coh_element(P, S, e);
}
__global__ void k_coh_rows(fexv::CohParams P, fexv::CohArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::coh_rows(P, S, e);
}
__global__ void k_coh_dt(fexv::CohParams P, fexv::CohArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::coh_dt(S, e);
}
__global__ void k_tsh(fexv::TshParams P, fexv::TshArrays S, double dt, double alpha, const double* dtv) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) {
        const double d0 = dtv ? dtv[0] : dt, d1 = dtv ? dtv[1] : alpha;
        fexv::tsh_element(P, S, e, d0, d1);
    }
}
__global__ void k_tsh_dt(fexv::TshParams P, fexv::TshArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::tsh_dt(P, S, e);
}
__global__ void k_tet(fexv::TetParams P, fexv::TetArrays S, double dt, double alpha, const double* dtv) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) {
        const double d0 = dtv ? dtv[0] : dt, d1 = dtv ? dtv[1] : alpha;
        fexv::tet_element(P, S, e, d0, d1);
    }
}
__global__ void k_tet_dt(fexv::TetParams P, fexv::TetArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::tet_dt(P, S, e);
}
__global__ void k_pt_nodal(fexv::PtParams P, fexv::PtArrays S) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < S.nb) fexv::pt_nodal_pressure(S, P.nen, j);
}
inline int grid(int n, int b) { return (n + b - 1) / b; }
}  // namespace

namespace fexv {

void launch_gather3(const int32_t* nlist, const int32_t* nptr, const int32_t* nadj, const double* fe,
                    double* fint, int nb, int bn, cudaStream_t st) {
    if (nb > 0) k_gather3<<<grid(nb, bn), bn, 0, st>>>(nlist, nptr, nadj, fe, fint, nb);
}

void launch_hex(const HexParams& P, const HexArrays& S, double dt, double alpha, const double* dtv, int be,
                int bn, cudaStream_t st) {
    if (P.ne > 0) k_hex<<<grid(P.ne, be), be, 0, st>>>(P, S, dt, alpha, dtv);
    launch_gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb, bn, st);
}
void launch_hex_dt(const HexParams& P, const HexArrays& S, int be, cudaStream_t st) {
    if (P.ne > 0) k_hex_dt<<<grid(P.ne, be), be, 0, st>>>(P, S);
}

void launch_coh(const CohParams& P, const CohArrays& S, int be, int bn, cudaStream_t st) {
    if (P.ne > 0) k_coh<<<grid(P.ne, be), be, 0, st>>>(P, S);
    launch_gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb, bn, st);
}
void launch_coh_dt(const CohParams& P, const CohArrays& S, int be, int bn, cudaStream_t st) {
    if (P.ne > 0) k_coh_rows<<<grid(P.ne, be), be, 0, st>>>(P, S);
    if (S.nb > 0) k_gather1<<<grid(S.nb, bn), bn, 0, st>>>(S.nlist, S.nptr, S.nadj, S.rows, S.S, S.nb);
    if (P.ne > 0) k_coh_dt<<<grid(P.ne, be), be, 0, st>>>(P, S);
}

void launch_tsh(const TshParams& P, const TshArrays& S, double dt, double alpha, const double* dtv, int be,
                int bn, cudaStream_t st) {
    if (P.ne > 0) k_tsh<<<grid(P.ne, be), be, 0, st>>>(P, S, dt, alpha, dtv);
    launch_gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb, bn, st);
}
void launch_tsh_dt(const TshParams& P, const TshArrays& S, int be, cudaStream_t st) {
    if (P.ne > 0) k_tsh_dt<<<grid(P.ne, be), be, 0, st>>>(P, S);
}

void launch_tet(const TetParams& P, const TetArrays& S, double dt, double alpha, const double* dtv, int be,
                int bn, cudaStream_t st) {
    if (P.ne > 0) k_tet<<<grid(P.ne, be), be, 0, st>>>(P, S, dt, alpha, dtv);
    launch_gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb, bn, st);
}
void launch_tet_dt(const TetParams& P, const TetArrays& S, int be, cudaStream_t st) {
    if (P.ne > 0) k_tet_dt<<<grid(P.ne, be), be, 0, st>>>(P, S);
}

// point solids: the element kernel of the kind; with nodal pressure (Tet4) three passes:
// elements to the material pressure, the pressure summed at the nodes, elements with it
void launch_pt(const PtParams& P, const PtArrays& S, double dt, double alpha, const double* dtv, int be, int bn,
               cudaStream_t st) {
    auto el = [&](int phase) {
        if (P.kind == 0) launch_pt4(P, S, dt, alpha, dtv, phase, be, st);
        else if (P.kind == 1) launch_pt10(P, S, dt, alpha, dtv, phase, be, st);
        else launch_pt6(P, S, dt, alpha, dtv, phase, be, st);
    };
    if (P.ne > 0) {
        if (P.nodal) {
            el(1);
            if (S.nb > 0) k_pt_nodal<<<grid(S.nb, bn), bn, 0, st>>>(P, S);
            el(2);
        } else {
            el(0);
        }
    }
    launch_gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb, bn, st);
}
void launch_pt_dt(const PtParams& P, const PtArrays& S, int be, cudaStream_t st) {
    if (P.ne <= 0) return;
    if (P.kind == 0) launch_pt4_dt(P, S, be, st);
    else if (P.kind == 1) launch_pt10_dt(P, S, be, st);
    else launch_pt6_dt(P, S, be, st);
}

}  // namespace fexv
