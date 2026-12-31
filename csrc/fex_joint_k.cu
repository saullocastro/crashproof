// =======================================================================================
// fex_joint_k.cu: CUDA kernels of the joints of fex_joint.h, fex_cohcon.h and fex_connector.h: one thread per tie, coupling or connector, then one thread
// per block node for the gather (no atomics, fixed order of the sums). Launched through fex_line_launch.h.
// =======================================================================================
#include "fex_line_launch.h"

static_assert(sizeof(fexl::FastParams) + sizeof(fexl::FastArrays) + 2 * sizeof(double) + sizeof(void*) <= 4096,
              "fex_joint: kernel parameters above 4 KB");
static_assert(sizeof(fexl::TieParams) + sizeof(fexl::TieArrays) + 2 * sizeof(double) + sizeof(void*) <= 4096,
              "fex_joint: kernel parameters above 4 KB");

static_assert(sizeof(fexl::CcParams) + sizeof(fexl::CcArrays) + sizeof(double) + sizeof(void*) <= 4096,
              "fex_joint: kernel parameters above 4 KB");

namespace {
constexpr int BE = 32, BN = 128;     // threads per block of the joint and of the node kernels
// blocks: number of blocks of b threads for n items.
// Notes: rounded up.
// References: none.
inline int blocks(int n, int b) { return (n + b - 1) / b; }
// item: number of the thread in the launch.
// Notes: one-dimensional launch.
// References: none.
__device__ inline int item() { return blockIdx.x * blockDim.x + threadIdx.x; }

// k_tie: kernel of tie_element, one thread per tie.
// Notes: the increment and the time at its end come from dtv, if given, or from the values.
// References:
//   tied_rupture.py, TiedType2Rupture.forces (torch reference).
__global__ void k_tie(fexl::TieParams P, fexl::TieArrays S, double dt, double t1, const double* dtv) {
    if (item() < P.ns) fexl::tie_element(P, S, item(), dtv ? dtv[0] : dt, dtv ? dtv[1] : t1);
}
// k_tie_dt: kernel of tie_dt, one thread per tie.
// Notes: writes S.dte.
// References:
//   tied_rupture.py, TiedType2Rupture.stable_dt_current (torch reference).
__global__ void k_tie_dt(fexl::TieArrays S, int n) {
    if (item() < n) fexl::tie_dt(S, item());
}
// k_coupling: kernel of coupling_update, one thread per coupling.
// Notes: writes S.R, S.xprev and S.cg.
// References:
//   fastener.py, Fasteners._update_rotations (torch reference).
__global__ void k_coupling(fexl::FastParams P, fexl::FastArrays S) {
    if (item() < P.nc) fexl::coupling_update(P, S, item());
}
// k_fast: kernel of fastener_element, one thread per connector.
// Notes: the increment and the time at its end come from dtv, if given, or from the values.
// References:
//   fastener.py, Fasteners.forces (torch reference).
__global__ void k_fast(fexl::FastParams P, fexl::FastArrays S, double dt, double t1, const double* dtv) {
    if (item() < P.ne) fexl::fastener_element(P, S, item(), dtv ? dtv[0] : dt, dtv ? dtv[1] : t1);
}
// k_coupling_dt: kernel of coupling_dt, one thread per coupling.
// Notes: writes S.cg.
// References:
//   fastener.py, Fasteners._compliance (torch reference).
__global__ void k_coupling_dt(fexl::FastParams P, fexl::FastArrays S) {
    if (item() < P.nc) fexl::coupling_dt(P, S, item());
}
// k_fast_dt: kernel of fastener_dt, one thread per connector.
// Notes: writes S.dte.
// References:
//   fastener.py, Fasteners._dt (torch reference).
__global__ void k_fast_dt(fexl::FastParams P, fexl::FastArrays S) {
    if (item() < P.ne) fexl::fastener_dt(P, S, item());
}
// k_gather3: kernel of gather_joint, one thread per block node.
// Notes: no atomics; the rows of a node are added in the fixed order of nadj.
// References:
//   determinism.py, index_add (torch reference).
__global__ void k_gather3(const int32_t* nlist, const int32_t* nptr, const int32_t* nadj, const double* fe, double s,
                          double* fint, int nb) {
    if (item() < nb) fexl::gather_joint(nlist, nptr, nadj, fe, s, fint, item());
}
// k_cc: kernel of cc_pair, one thread per pair.
// Notes: the increment comes from dtv, if given, or from the value.
// References:
//   cohesive_contact.py, CohesiveContact.forces (torch reference).
__global__ void k_cc(fexl::CcParams P, fexl::CcArrays S, double dt, const double* dtv) {
    if (item() < P.ne) fexl::cc_pair(P, S, item(), dtv ? dtv[0] : dt);
}
// k_cc_gather: kernel of cc_gather, one thread per block node.
// Notes: no atomics.
// References:
//   cohesive_contact.py, CohesiveContact.forces and _update_bond (torch reference).
__global__ void k_cc_gather(fexl::CcParams P, fexl::CcArrays S) {
    if (item() < S.nb) fexl::cc_gather(P, S, item());
}
// k_cc_gather_m: kernel of cc_gather_m, one thread per node of the rotation lists.
// Notes: no atomics.
// References:
//   cohesive_contact.py, CohesiveContact.forces (torch reference).
__global__ void k_cc_gather_m(fexl::CcParams P, fexl::CcArrays S) {
    if (item() < S.nr) fexl::cc_gather_m(P, S, item());
}
// k_cc_sums: kernel of cc_sums, one thread per pair.
// Notes: writes S.fe and S.mom.
// References:
//   cohesive_contact.py, CohesiveContact._row_sums (torch reference).
__global__ void k_cc_sums(fexl::CcParams P, fexl::CcArrays S) {
    if (item() < P.ne) fexl::cc_sums(P, S, item(), S.fe + (int64_t)3 * P.Lf * item(), S.mom + 6 * item());
}
// k_cc_lam: kernel of cc_lam, one thread per block node.
// Notes: writes S.lamt.
// References:
//   cohesive_contact.py, CohesiveContact._row_sums (torch reference).
__global__ void k_cc_lam(fexl::CcArrays S) {
    if (item() < S.nb) fexl::cc_lam(S, item());
}
// k_cc_lam_r: kernel of cc_lam_r, one thread per node of the rotation lists.
// Notes: writes S.lamr.
// References:
//   cohesive_contact.py, CohesiveContact._row_sums (torch reference).
__global__ void k_cc_lam_r(fexl::CcParams P, fexl::CcArrays S) {
    if (item() < S.nr) fexl::cc_lam_r(P, S, item());
}
// k_cc_dt: kernel of cc_dt, one thread per pair.
// Notes: writes S.dte.
// References:
//   cohesive_contact.py, CohesiveContact._dt_pairs (torch reference).
__global__ void k_cc_dt(fexl::CcParams P, fexl::CcArrays S) {
    if (item() < P.ne) fexl::cc_dt(P, S, item());
}
// k_conn: kernel of connector_element, one thread per connector.
// Notes: the increment comes from dtv, if given, or from the value.
// References:
//   connector.py, Connectors.forces (torch reference).
__global__ void k_conn(fexl::ConnParams P, fexl::ConnArrays S, double dt, const double* dtv) {
    if (item() < P.ne) fexl::connector_element(P, S, item(), dtv ? dtv[0] : dt);
}
}  // namespace

namespace fexl {
// launch_tie: tie kernel and node gather of a TiedType2Rupture block.
// Notes: two launches on the stream st, no synchronisation.
// References:
//   tied_rupture.py, TiedType2Rupture.forces (torch reference).
void launch_tie(const TieParams& P, const TieArrays& S, double dt, double t1, const double* dtv, cudaStream_t st) {
    k_tie<<<blocks(P.ns, BE), BE, 0, st>>>(P, S, dt, t1, dtv);
    k_gather3<<<blocks(S.nb, BN), BN, 0, st>>>(S.nlist, S.nptr, S.nadj, S.fe, 1., S.fint, S.nb);
}
// launch_tie_dt: time steps of a TiedType2Rupture block.
// Notes: one launch on the stream st.
// References:
//   tied_rupture.py, TiedType2Rupture.stable_dt_current (torch reference).
void launch_tie_dt(const TieParams& P, const TieArrays& S, cudaStream_t st) {
    k_tie_dt<<<blocks(P.ns, BE), BE, 0, st>>>(S, P.ns);
}
// launch_fast: coupling and connector kernels and node gather of a Fasteners block.
// Notes: three launches on the stream st, no synchronisation.
// References:
//   fastener.py, Fasteners.forces (torch reference).
void launch_fast(const FastParams& P, const FastArrays& S, double dt, double t1, const double* dtv, cudaStream_t st) {
    k_coupling<<<blocks(P.nc, BE), BE, 0, st>>>(P, S);
    k_fast<<<blocks(P.ne, BE), BE, 0, st>>>(P, S, dt, t1, dtv);
    k_gather3<<<blocks(S.nb, BN), BN, 0, st>>>(S.nlist, S.nptr, S.nadj, S.Fn, -1., S.fint, S.nb);
}
// launch_fast_dt: time steps of a Fasteners block.
// Notes: two launches on the stream st.
// References:
//   fastener.py, Fasteners._dt (torch reference).
void launch_fast_dt(const FastParams& P, const FastArrays& S, cudaStream_t st) {
    k_coupling_dt<<<blocks(P.nc, BE), BE, 0, st>>>(P, S);
    k_fast_dt<<<blocks(P.ne, BE), BE, 0, st>>>(P, S);
}
// launch_cc: pair kernel and node gathers of a CohesiveContact block.
// Notes: two or three launches on the stream st, no synchronisation; an empty launch is left out.
// References:
//   cohesive_contact.py, CohesiveContact.forces (torch reference).
void launch_cc(const CcParams& P, const CcArrays& S, double dt, const double* dtv, cudaStream_t st) {
    if (!P.ne) return;
    k_cc<<<blocks(P.ne, BE), BE, 0, st>>>(P, S, dt, dtv);
    k_cc_gather<<<blocks(S.nb, BN), BN, 0, st>>>(P, S);
    if (S.mint && S.nr) k_cc_gather_m<<<blocks(S.nr, BN), BN, 0, st>>>(P, S);
}
// launch_cc_rows: row sums of the time step of a CohesiveContact block.
// Notes: two or three launches on the stream st.
// References:
//   cohesive_contact.py, CohesiveContact._row_sums (torch reference).
void launch_cc_rows(const CcParams& P, const CcArrays& S, cudaStream_t st) {
    if (!P.ne) return;
    k_cc_sums<<<blocks(P.ne, BE), BE, 0, st>>>(P, S);
    k_cc_lam<<<blocks(S.nb, BN), BN, 0, st>>>(S);
    if (S.nr) k_cc_lam_r<<<blocks(S.nr, BN), BN, 0, st>>>(P, S);
}
// launch_cc_dt: time steps of a CohesiveContact block from its row sums.
// Notes: one launch on the stream st.
// References:
//   cohesive_contact.py, CohesiveContact._dt_pairs (torch reference).
void launch_cc_dt(const CcParams& P, const CcArrays& S, cudaStream_t st) {
    if (P.ne) k_cc_dt<<<blocks(P.ne, BE), BE, 0, st>>>(P, S);
}
// launch_conn: connector kernel and node gathers of a Connectors block.
// Notes: three launches on the stream st, no synchronisation.
// References:
//   connector.py, Connectors.forces (torch reference).
void launch_conn(const ConnParams& P, const ConnArrays& S, double dt, const double* dtv, cudaStream_t st) {
    if (!P.ne) return;
    k_conn<<<blocks(P.ne, BE), BE, 0, st>>>(P, S, dt, dtv);
    k_gather3<<<blocks(S.nb, BN), BN, 0, st>>>(S.nlist, S.nptr, S.nadj, S.fe, 1., S.fint, S.nb);
    k_gather3<<<blocks(S.nb, BN), BN, 0, st>>>(S.nlist, S.nptr, S.nadj, S.me, 1., S.mint, S.nb);
}
}  // namespace fexl
