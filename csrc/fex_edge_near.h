// =======================================================================================
// fex_edge_near.h: the increment of the edge contact on the CPU for the pairs that can touch (loops in fex_edge_near.cpp; Python side:
// FusedEdgeContact.forces). The stages of a pair and of a node are those of fex_edge.h; the forces and the state are the same bit for
// bit as with all pairs.
//
// A pair without a side (state 0) gets one only within reach: its edges overlap along the normal, |q| < h_i + h_j, and lie side by
// side, d^2 - q^2 <= (LATERAL min(len))^2, or it is a passage, d <= the slip of the increment. So a pair with
// d > r = sqrt((h_i + h_j)^2 + (LATERAL min(len))^2) stays without one until the path (fex_contact_near.h) has grown by d - r, less one
// increment for the passage. One exception: a pair that ends gives its energy to the nearest pair beside it, however far; in such
// an increment all pairs are evaluated. A pair with a side never sleeps.
// =======================================================================================
#pragma once
#include <vector>
#include "fex_edge.h"

namespace fexe {
struct EdgeNear {
    bool all = true;                // every pair awake: first increment after a search
    bool listed = false;            // `awake` and the geometry are those of this increment already (announce_edges_near)
    double path = 0.;
    std::vector<double> wake;       // path at which a pair wakes
    std::vector<int32_t> awake, nodes, before;      // pairs of the increment; nodes with a force now and in the last one
    std::vector<uint8_t> mark;
};
// A.S: state, A.Snew: new state (rows of sleeping pairs are zero in both), A.f: forces of the contact, in place; step: growth of the
// path in this increment. res: work of the forces, largest omega^2 bound, then the 18 sums of the results. Returns the pairs looked at.
int run_edges_near(const Arrays& A, double dt, double step, EdgeNear& Z, const double* u_prev, double* fcont, double* res);
// before the sharing of the stiffnesses, for the same increment: e_announce for the pairs that can touch. Returns the pairs looked at.
int announce_edges_near(const Arrays& A, double* S, double dt, double step, EdgeNear& Z);
}  // namespace fexe
