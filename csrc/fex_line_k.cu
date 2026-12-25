// =======================================================================================
// fex_line_k.cu: CUDA kernels of the line blocks of fex_line.h: one thread per element, then one thread per
// block node for the gather (no atomics, fixed order of the sums). No torch headers: launched through
// fex_line_launch.h by the binding fex_line_cuda.cpp.
// =======================================================================================
#include "fex_line_launch.h"

static_assert(sizeof(fexl::FibreParams) + sizeof(fexl::BeamArrays) + sizeof(fexl::FibreState) + 2 * sizeof(double) +
              sizeof(void*) <= 4096, "fex_line: kernel parameters above 4 KB");
static_assert(sizeof(fexl::TrussParams) + sizeof(fexl::TrussArrays) + 2 * sizeof(double) + sizeof(void*) <= 4096,
              "fex_line: kernel parameters above 4 KB");
static_assert(sizeof(fexl::SpringParams) + sizeof(fexl::SpringArrays) + sizeof(double) + sizeof(void*) <= 4096,
              "fex_line: kernel parameters above 4 KB");

namespace {
constexpr int BE = 64, BN = 128;     // threads per block of the element and of the node kernels
// blocks: number of blocks of b threads for n items.
// Notes: rounded up.
// References: none.
inline int blocks(int n, int b) { return (n + b - 1) / b; }

// k_truss: kernel of truss_element, one thread per element.
// Notes: the increment comes from dtv, if given, or from the values.
// References:
//   truss.py, Truss.forces (torch reference).
__global__ void k_truss(fexl::TrussParams P, fexl::TrussArrays S, double dt, double alpha, const double* dtv) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexl::truss_element(P, S, e, dtv ? dtv[0] : dt, dtv ? dtv[1] : alpha);
}
// k_truss_dt: kernel of truss_dt, one thread per element.
// Notes: writes S.dte.
// References:
//   truss.py, Truss.stable_dt_current (torch reference).
__global__ void k_truss_dt(fexl::TrussParams P, fexl::TrussArrays S) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexl::truss_dt(P, S, e);
}
// k_beam: kernel of beam_element, one thread per element.
// Notes: the increment comes from dtv, if given, or from the value.
// References:
//   beam.py, Beam.forces (torch reference).
__global__ void k_beam(fexl::BeamParams P, fexl::BeamArrays S, fexl::BeamState Z, double dt, const double* dtv) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.c.ne) fexl::beam_element(P, S, Z, e, dtv ? dtv[0] : dt);
}
// k_beam_dt: kernel of beam_dt, one thread per element.
// Notes: writes S.dte.
// References:
//   beam.py, Beam.stable_dt_current (torch reference).
__global__ void k_beam_dt(fexl::BeamParams P, fexl::BeamArrays S) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.c.ne) fexl::beam_dt(P, S, e);
}
// k_fibre: kernel of fibre_element, one thread per element.
// Notes: the increment comes from dtv, if given, or from the values.
// References:
//   fibre_beam.py, FibreBeam.forces (torch reference).
__global__ void k_fibre(fexl::FibreParams P, fexl::BeamArrays S, fexl::FibreState Z, double dt, double alpha,
                        const double* dtv) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.c.ne) fexl::fibre_element(P, S, Z, e, dtv ? dtv[0] : dt, dtv ? dtv[1] : alpha);
}
// k_fibre_dt: kernel of fibre_dt, one thread per element.
// Notes: writes S.dte.
// References:
//   fibre_beam.py, FibreBeam.stable_dt_current (torch reference).
__global__ void k_fibre_dt(fexl::FibreParams P, fexl::BeamArrays S, fexl::FibreState Z) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.c.ne) fexl::fibre_dt(P, S, Z, e);
}
// k_spring: kernel of spring_element, one thread per element.
// Notes: the increment comes from dtv, if given, or from the value.
// References:
//   spring.py, Spring4.forces, Spring13.forces (torch reference).
__global__ void k_spring(fexl::SpringParams P, fexl::SpringArrays S, double dt, const double* dtv) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexl::spring_element(P, S, e, dtv ? dtv[0] : dt);
}
// k_spring_dt: kernel of spring_dt, one thread per element.
// Notes: writes S.dte.
// References:
//   spring.py, Spring13.stable_dt_current (torch reference).
__global__ void k_spring_dt(fexl::SpringParams P, fexl::SpringArrays S) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < P.ne) fexl::spring_dt(P, S, e);
}
// k_gather: kernel of gather_line, one thread per block node.
// Notes: no atomics; the rows of a node are added in the fixed order of nadj.
// References:
//   beam.py, _BeamKinematics._damp_and_assemble (torch reference).
__global__ void k_gather(const int32_t* nlist, const int32_t* nptr, const int32_t* nadj, const double* fe, int nc,
                         double* fint, double* mint, int nb) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < nb) fexl::gather_line(nlist, nptr, nadj, fe, nc, fint, mint, j);
}
}  // namespace

namespace fexl {
// launch_truss: element kernel and node gather of a Truss block.
// Notes: two launches on the stream st, no synchronisation.
// References:
//   truss.py, Truss.forces (torch reference).
void launch_truss(const TrussParams& P, const TrussArrays& S, double dt, double alpha, const double* dtv, cudaStream_t st) {
    k_truss<<<blocks(P.ne, BE), BE, 0, st>>>(P, S, dt, alpha, dtv);
    k_gather<<<blocks(S.nb, BN), BN, 0, st>>>(S.nlist, S.nptr, S.nadj, S.fe, 3, S.fint, nullptr, S.nb);
}
// launch_beam: element kernel and node gather of a Beam block.
// Notes: two launches on the stream st, no synchronisation.
// References:
//   beam.py, Beam.forces (torch reference).
void launch_beam(const BeamParams& P, const BeamArrays& S, const BeamState& Z, double dt, const double* dtv,
                 cudaStream_t st) {
    k_beam<<<blocks(P.c.ne, BE), BE, 0, st>>>(P, S, Z, dt, dtv);
    k_gather<<<blocks(S.nb, BN), BN, 0, st>>>(S.nlist, S.nptr, S.nadj, S.fe, 6, S.fint, S.mint, S.nb);
}
// launch_fibre: element kernel and node gather of a FibreBeam block.
// Notes: two launches on the stream st, no synchronisation.
// References:
//   fibre_beam.py, FibreBeam.forces (torch reference).
void launch_fibre(const FibreParams& P, const BeamArrays& S, const FibreState& Z, double dt, double alpha,
                  const double* dtv, cudaStream_t st) {
    k_fibre<<<blocks(P.c.ne, BE), BE, 0, st>>>(P, S, Z, dt, alpha, dtv);
    k_gather<<<blocks(S.nb, BN), BN, 0, st>>>(S.nlist, S.nptr, S.nadj, S.fe, 6, S.fint, S.mint, S.nb);
}
// launch_truss_dt: element time steps of a Truss block.
// Notes: one launch on the stream st.
// References:
//   truss.py, Truss.stable_dt_current (torch reference).
void launch_truss_dt(const TrussParams& P, const TrussArrays& S, cudaStream_t st) {
    k_truss_dt<<<blocks(P.ne, BE), BE, 0, st>>>(P, S);
}
// launch_beam_dt: element time steps of a Beam block.
// Notes: one launch on the stream st.
// References:
//   beam.py, Beam.stable_dt_current (torch reference).
void launch_beam_dt(const BeamParams& P, const BeamArrays& S, cudaStream_t st) {
    k_beam_dt<<<blocks(P.c.ne, BE), BE, 0, st>>>(P, S);
}
// launch_fibre_dt: element time steps of a FibreBeam block.
// Notes: one launch on the stream st.
// References:
//   fibre_beam.py, FibreBeam.stable_dt_current (torch reference).
void launch_fibre_dt(const FibreParams& P, const BeamArrays& S, const FibreState& Z, cudaStream_t st) {
    k_fibre_dt<<<blocks(P.c.ne, BE), BE, 0, st>>>(P, S, Z);
}
// launch_spring: element kernel and node gather of a Spring4 or Spring13 block.
// Notes: two launches on the stream st, no synchronisation.
// References:
//   spring.py, Spring4.forces, Spring13.forces (torch reference).
void launch_spring(const SpringParams& P, const SpringArrays& S, double dt, const double* dtv, cudaStream_t st) {
    k_spring<<<blocks(P.ne, BE), BE, 0, st>>>(P, S, dt, dtv);
    k_gather<<<blocks(S.nb, BN), BN, 0, st>>>(S.nlist, S.nptr, S.nadj, S.fe, P.nd == 1 ? 3 : 6, S.fint, S.mint, S.nb);
}
// launch_spring_dt: element time steps of a spring block.
// Notes: one launch on the stream st.
// References:
//   spring.py, Spring13.stable_dt_current (torch reference).
void launch_spring_dt(const SpringParams& P, const SpringArrays& S, cudaStream_t st) {
    k_spring_dt<<<blocks(P.ne, BE), BE, 0, st>>>(P, S);
}
}  // namespace fexl
