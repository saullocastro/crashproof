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
// k_hex: kernel of hex_element (Hex8R), one thread per element.
// Parameters:
//   dt, alpha  increment and strain-rate filter coefficient, read when dtv is null
//   dtv        device memory [dt, alpha] (device-time mode), or null
// Notes: The increment comes from dtv or from the values; the element routine is inlined once.
// References:
//   hex8r.py, Hex8R.forces (torch reference).
__global__ void k_hex(fexv::HexParams P, fexv::HexArrays S, double dt, double alpha, const double* dtv) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) {
        const double d0 = fexb::inc_of<2>(S, dtv, e, 0, dt), d1 = fexb::inc_of<2>(S, dtv, e, 1, alpha);
        fexv::hex_element(P, S, e, d0, d1);
    }
}
// k_hex_dt: kernel of hex_dt (element time steps of Hex8R), one thread per element.
// Notes: Writes S.dte.
// References:
//   hex8r.py, Hex8R._stable_dt_current (torch reference).
__global__ void k_hex_dt(fexv::HexParams P, fexv::HexArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::hex_dt(P, S, e);
}
// k_gather3: kernel of gather3 (element rows fe added to fint), one thread per block node.
// Notes: No atomics: each node is written by one thread, in the fixed order of nadj.
// References:
//   hex8r.py, Hex8R.forces (torch reference, its index_add of the element forces).
__global__ void k_gather3(const int32_t* nlist, const int32_t* nptr, const int32_t* nadj, const double* fe,
                          double* fint, int nb) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < nb) fexv::gather3(nlist, nptr, nadj, fe, fint, j);
}
// k_gather1: kernel of gather1 (row sums S of the nodes), one thread per block node.
// Notes: No atomics: each node is written by one thread, in the fixed order of nadj.
// References:
//   cohesive.py, Cohesive8._row_sums (torch reference).
__global__ void k_gather1(const int32_t* nlist, const int32_t* nptr, const int32_t* nadj, const double* r,
                          double* S, int nb) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < nb) fexv::gather1(nlist, nptr, nadj, r, S, j);
}
// k_coh: kernel of coh_element (Cohesive8), one thread per element.
// Notes: Rate-independent law, so no time increment is passed.
// References:
//   cohesive.py, Cohesive8.forces (torch reference).
__global__ void k_coh(fexv::CohParams P, fexv::CohArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::coh_element(P, S, e);
}
// k_coh_rows: kernel of coh_rows (row-sum contributions of Cohesive8), one thread per element.
// Notes: Writes S.rows; first pass of launch_coh_dt.
// References:
//   cohesive.py, Cohesive8._row_sums (torch reference).
__global__ void k_coh_rows(fexv::CohParams P, fexv::CohArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::coh_rows(P, S, e);
}
// k_coh_dt: kernel of coh_dt (element time steps of Cohesive8), one thread per element.
// Notes: Reads the nodal sums S.S of k_gather1; writes S.dte.
// References:
//   cohesive.py, Cohesive8._dt_of_mass (torch reference).
__global__ void k_coh_dt(fexv::CohParams P, fexv::CohArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::coh_dt(S, e);
}
// k_tsh: kernel of tsh_element (TShell8), one thread per element.
// Parameters:
//   dt, alpha  increment and strain-rate filter coefficient, read when dtv is null
//   dtv        device memory [dt, alpha] (device-time mode), or null
// Notes: The increment comes from dtv or from the values; the element routine is inlined once.
// References:
//   tshell.py, TShell8.forces (torch reference).
__global__ void k_tsh(fexv::TshParams P, fexv::TshArrays S, double dt, double alpha, const double* dtv) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) {
        const double d0 = fexb::inc_of<2>(S, dtv, e, 0, dt), d1 = fexb::inc_of<2>(S, dtv, e, 1, alpha);
        fexv::tsh_element(P, S, e, d0, d1);
    }
}
// k_tsh_dt: kernel of tsh_dt (element time steps of TShell8), one thread per element.
// Notes: Writes S.dte.
// References:
//   tshell.py, TShell8.stable_dt_current (torch reference).
__global__ void k_tsh_dt(fexv::TshParams P, fexv::TshArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::tsh_dt(P, S, e);
}
// k_tet: kernel of tet_element (Tet4, element pressure), one thread per element.
// Parameters:
//   dt, alpha  increment and strain-rate filter coefficient, read when dtv is null
//   dtv        device memory [dt, alpha] (device-time mode), or null
// Notes: The increment comes from dtv or from the values; the element routine is inlined once.
// References:
//   tetpenta.py, _PointSolid.forces (torch reference).
__global__ void k_tet(fexv::TetParams P, fexv::TetArrays S, double dt, double alpha, const double* dtv) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) {
        const double d0 = fexb::inc_of<2>(S, dtv, e, 0, dt), d1 = fexb::inc_of<2>(S, dtv, e, 1, alpha);
        fexv::tet_element(P, S, e, d0, d1);
    }
}
// k_tet_dt: kernel of tet_dt (element time steps of Tet4), one thread per element.
// Notes: Writes S.dte.
// References:
//   tetpenta.py, _PointSolid.stable_dt_current (torch reference).
__global__ void k_tet_dt(fexv::TetParams P, fexv::TetArrays S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexv::tet_dt(P, S, e);
}
// k_pt_nodal: kernel of pt_nodal_pressure (Tet4), one thread per block node.
// Notes: Runs between the element passes 1 and 2 of launch_pt; writes S.pa.
// References:
//   tetpenta.py, Tet4._pressure_for_forces (torch reference).
__global__ void k_pt_nodal(fexv::PtParams P, fexv::PtArrays S) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < S.nb) fexv::pt_nodal_pressure(S, P.nen, j);
}
// grid: number of thread blocks of b threads for n items, ceil(n / b).
// Notes: Integer arithmetic; n >= 0, b > 0.
// References: none (loop and launch code).
inline int grid(int n, int b) { return (n + b - 1) / b; }
}  // namespace

namespace fexv {

// launch_gather3: launch of k_gather3 for the nb block nodes on the stream st.
// Parameters:
//   bn  threads per block
// Notes: No launch for a block without nodes.
// References:
//   hex8r.py, Hex8R.forces (torch reference, its index_add of the element forces).
void launch_gather3(const int32_t* nlist, const int32_t* nptr, const int32_t* nadj, const double* fe,
                    double* fint, int nb, int bn, cudaStream_t st) {
    if (nb > 0) k_gather3<<<grid(nb, bn), bn, 0, st>>>(nlist, nptr, nadj, fe, fint, nb);
}

// launch_hex: forces of a Hex8R block: element kernel k_hex, then the node gather.
// Parameters:
//   dtv     device memory [dt, alpha], or null: the values dt, alpha
//   be, bn  threads per block of the element and node kernels
// Notes: No element launch for P.ne = 0; the gather runs after the elements on the same stream.
// References:
//   hex8r.py, Hex8R.forces (torch reference).
void launch_hex(const HexParams& P, const HexArrays& S, double dt, double alpha, const double* dtv, int be,
                int bn, cudaStream_t st) {
    if (P.ne > 0) k_hex<<<grid(P.ne, be), be, 0, st>>>(P, S, dt, alpha, dtv);
    launch_gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb, bn, st);
}
// launch_hex_dt: launch of k_hex_dt (element time steps of Hex8R).
// Notes: No launch for P.ne = 0.
// References:
//   hex8r.py, Hex8R._stable_dt_current (torch reference).
void launch_hex_dt(const HexParams& P, const HexArrays& S, int be, cudaStream_t st) {
    if (P.ne > 0) k_hex_dt<<<grid(P.ne, be), be, 0, st>>>(P, S);
}

// launch_coh: forces of a Cohesive8 block: element kernel k_coh, then the node gather.
// Notes: No element launch for P.ne = 0; the gather runs after the elements on the same stream.
// References:
//   cohesive.py, Cohesive8.forces (torch reference).
void launch_coh(const CohParams& P, const CohArrays& S, int be, int bn, cudaStream_t st) {
    if (P.ne > 0) k_coh<<<grid(P.ne, be), be, 0, st>>>(P, S);
    launch_gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb, bn, st);
}
// launch_coh_dt: element time steps of a Cohesive8 block, three kernels.
// Notes:
//   Row contributions per element (k_coh_rows), their sums S_I at the nodes (k_gather1) and
//   the smallest 2 sqrt(m_I / S_I) of each element (k_coh_dt), in this order on one stream.
// References:
//   cohesive.py, Cohesive8.stable_dt_current (torch reference).
void launch_coh_dt(const CohParams& P, const CohArrays& S, int be, int bn, cudaStream_t st) {
    if (P.ne > 0) k_coh_rows<<<grid(P.ne, be), be, 0, st>>>(P, S);
    if (S.nb > 0) k_gather1<<<grid(S.nb, bn), bn, 0, st>>>(S.nlist, S.nptr, S.nadj, S.rows, S.S, S.nb);
    if (P.ne > 0) k_coh_dt<<<grid(P.ne, be), be, 0, st>>>(P, S);
}

// launch_tsh: forces of a TShell8 block: element kernel k_tsh, then the node gather.
// Parameters:
//   dtv     device memory [dt, alpha], or null: the values dt, alpha
//   be, bn  threads per block of the element and node kernels
// Notes: No element launch for P.ne = 0; the gather runs after the elements on the same stream.
// References:
//   tshell.py, TShell8.forces (torch reference).
void launch_tsh(const TshParams& P, const TshArrays& S, double dt, double alpha, const double* dtv, int be,
                int bn, cudaStream_t st) {
    if (P.ne > 0) k_tsh<<<grid(P.ne, be), be, 0, st>>>(P, S, dt, alpha, dtv);
    launch_gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb, bn, st);
}
// launch_tsh_dt: launch of k_tsh_dt (element time steps of TShell8).
// Notes: No launch for P.ne = 0.
// References:
//   tshell.py, TShell8.stable_dt_current (torch reference).
void launch_tsh_dt(const TshParams& P, const TshArrays& S, int be, cudaStream_t st) {
    if (P.ne > 0) k_tsh_dt<<<grid(P.ne, be), be, 0, st>>>(P, S);
}

// launch_tet: forces of a Tet4 block (element pressure): kernel k_tet, then the node gather.
// Parameters:
//   dtv     device memory [dt, alpha], or null: the values dt, alpha
//   be, bn  threads per block of the element and node kernels
// Notes: No element launch for P.ne = 0; the gather runs after the elements on the same stream.
// References:
//   tetpenta.py, _PointSolid.forces (torch reference).
void launch_tet(const TetParams& P, const TetArrays& S, double dt, double alpha, const double* dtv, int be,
                int bn, cudaStream_t st) {
    if (P.ne > 0) k_tet<<<grid(P.ne, be), be, 0, st>>>(P, S, dt, alpha, dtv);
    launch_gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb, bn, st);
}
// launch_tet_dt: launch of k_tet_dt (element time steps of Tet4).
// Notes: No launch for P.ne = 0.
// References:
//   tetpenta.py, _PointSolid.stable_dt_current (torch reference).
void launch_tet_dt(const TetParams& P, const TetArrays& S, int be, cudaStream_t st) {
    if (P.ne > 0) k_tet_dt<<<grid(P.ne, be), be, 0, st>>>(P, S);
}

// launch_pt: forces of a point-solid block: the element kernel of the kind, then the gather.
// Parameters:
//   dtv     device memory [dt, alpha], or null: the values dt, alpha
//   be, bn  threads per block of the element and node kernels
//   part    0 all; nodal pressure: 1 up to the average at the nodes, 2 from there (a decomposed run
//           completes S.pa in between)
// Notes:
//   P.kind 0 Tet4, 1 Tet10M, 2 Penta6. With nodal pressure (Tet4) three passes: elements to the
//   material pressure (phase 1), the pressure averaged at the nodes, elements with it (phase 2);
//   otherwise one pass (phase 0).
// References:
//   tetpenta.py, _PointSolid.forces, Tet4._pressure_for_forces (torch reference).
void launch_pt(const PtParams& P, const PtArrays& S, double dt, double alpha, const double* dtv, int be, int bn,
               cudaStream_t st, int part) {
    auto el = [&](int phase) {
        if (P.kind == 0) launch_pt4(P, S, dt, alpha, dtv, phase, be, st);
        else if (P.kind == 1) launch_pt10(P, S, dt, alpha, dtv, phase, be, st);
        else if (P.kind == 3) launch_pt11(P, S, dt, alpha, dtv, phase, be, st);
        else launch_pt6(P, S, dt, alpha, dtv, phase, be, st);
    };
    if (P.ne > 0) {
        if (P.nodal) {
            if (part != 2) {
                el(1);
                if (S.nb > 0) k_pt_nodal<<<grid(S.nb, bn), bn, 0, st>>>(P, S);
            }
            if (part != 1) el(2);
        } else {
            el(0);
        }
    }
    if (part != 1) launch_gather3(S.nlist, S.nptr, S.nadj, S.fe, S.fint, S.nb, bn, st);
}
// launch_pt_dt: element time steps of a point-solid block, by the kernel of its kind.
// Notes: No launch for P.ne = 0.
// References:
//   tetpenta.py, _PointSolid.stable_dt_current (torch reference).
void launch_pt_dt(const PtParams& P, const PtArrays& S, int be, cudaStream_t st) {
    if (P.ne <= 0) return;
    if (P.kind == 0) launch_pt4_dt(P, S, be, st);
    else if (P.kind == 1) launch_pt10_dt(P, S, be, st);
    else if (P.kind == 3) launch_pt11_dt(P, S, be, st);
    else launch_pt6_dt(P, S, be, st);
}

}  // namespace fexv
