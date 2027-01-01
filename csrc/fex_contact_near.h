// =======================================================================================
// fex_contact_near.h: the increment of a TYPE25 or TYPE24 contact on the CPU with work only where something can happen (loops in
// fex_contact_near.cpp, no torch headers; Python side: CompiledContact.forces in crashproof/explicit/fused_contact.py).
//
// The arithmetic of a pair, the choice of the pair of a secondary entity and the sum of a node are those of fex_contact.h. This file
// decides which of them can be left out because their result is known. The forces, the stiffnesses and the history are the same bit
// for bit as with all pairs, for every number of threads; the sums of the energies run over fixed blocks.
//
// Sleeping pairs. The path is the sum over the increments since the search of the diagonal of the box that holds the displacement
// increments of all nodes of the contact: no two of these nodes have moved further than that relative to each other. The distance of
// a pair changes by at most the relative motion of its nodes, because the closest points are convex combinations of them. A pair that
// is farther apart than its reach r by s = d - r > 0 can therefore not be valid before the path has grown by s, and the evaluation of
// a pair that is not valid changes nothing. A secondary entity all of whose pairs sleep has no contact and its history is reset, so it
// sleeps with them until the first one wakes. With pen_jump 2 the reach has the present gap extension of the entity; when that changes,
// the paths at which its pairs wake change by the same amount.
//
// Sparse sums. Only the nodes of the pairs with a force get one; they are marked, and the nodes marked in the increment before are
// set back to zero. The sums run over the entities with a force, not over the gather lists of all candidates (t25_gather): every thread
// reads the entries of all of them, in the order of these lists (pass, entity, slot), and adds those of its own range of nodes. An entity
// has one selected pair, so each node adds the same numbers in the same order as with the lists, which need not be made for this loop.
// =======================================================================================
#pragma once
#include <vector>
#include "fex_contact.h"

namespace fexc {
constexpr int NEAR_AGAIN = 8;       // increments after which the distance of a pair within its reach is looked at again
constexpr int NBLOCK = 1024;        // nodes per partial sum
constexpr int RBLOCK = 256;         // secondary entities per partial sum
constexpr int NODES_PAR = 4096;     // fewer nodes: one thread, a parallel region costs more

// State of the sleeping pairs of a pass; `all` until the first increment after a search
struct NearPass {
    bool all = true, listed = false;    // listed: `awake` is that of this increment already (loop_announce)
    std::vector<int32_t> rows;      // secondary entities with candidates, increasing
    std::vector<double> rwake;      // path at which a row wakes
    std::vector<double> rext;       // gap extension of pen_jump 2 with which the pairs of a row went to sleep
    std::vector<double> wake;       // path at which a candidate wakes; negative: within reach, looks left before the next test
    std::vector<int32_t> awake;     // rows of the increment
    std::vector<uint8_t> done;      // per row of `awake`, if listed: without a valid pair, which loop_announce has found and reset
    std::vector<int32_t> active;    // secondary entities with a force
};

// Weight of an entity with a force at one of its nodes; o: its row of `out`
struct Entry {
    int32_t node;
    double w;
    const double* o;
};

struct NearState {
    NearPass p[MAXPASS];
    std::vector<Entry> entry;       // of the increment, all passes
    std::vector<double> sum;        // per node: force and stiffness of the increment (only the marked nodes)
    std::vector<uint8_t> mark;      // per node: 1 force in this increment, 2 in the one before
    double path = 0.;
};

// Arrays of the assembly: previous displacements and forces of the contact (its own), contact forces of the solver
struct AssemblyArrays {
    double *u_prev, *f_prev, *fcont;
};

// box of the displacements u - w of the nodes `list` (null: 0 .. n - 1): lo, hi (3,)
void loop_box(const double* u, const double* w, const int32_t* list, int64_t n, double* lo, double* hi);
// largest |u - w - c| of the same nodes
double loop_far(const double* u, const double* w, const int32_t* list, int64_t n, const double* c);
// b = a, n numbers
void loop_copy(const double* a, double* b, int64_t n);
// pair forces, history and nodal sums of an increment; per pass 22 sums of `out` and the smallest contact time step in S; returns the
// work of the contact forces, sum 1/2 (f_prev + f) . (u - u_prev)
double loop_near(const T25Params& P, const PassArrays* ps, int npass, int nn, const NodeArrays& N, const AssemblyArrays& B,
                 NearState& Z, double dt, double alpha, double dtK, bool keep, double* S);
// t25_announce for the entities that are awake, before loop_near of the same increment
void loop_announce(const T25Params& P, const PassArrays* ps, int npass, const NodeArrays& N, NearState& Z, double dt, double alpha, double dtK, bool keep);
// the sums S of loop_near for rows `out` that the loops over all pairs have written, or that other processes have sent
void loop_sums(const PassArrays* ps, int npass, double* S);
// the assembly alone, for forces f of all nodes: fcont += f, f_prev = f, u_prev = u; returns the work
double loop_assemble(int nn, const double* u, const double* f, const AssemblyArrays& B);
}  // namespace fexc
