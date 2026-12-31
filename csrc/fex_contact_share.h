// =======================================================================================
// fex_contact_share.h: the pairs in contact share the stiffness that their nodes take, on the CPU (loops in fex_contact_share.cpp, no torch
// headers; Python side: IncrementPenalty.share in crashproof/explicit/increment_penalty.py, whose module Notes have the law and which is the
// torch reference of the same operations).
//
// Three stages. `start` finds the pairs with a force (nodes against faces, edges against edges), evaluates each pair alone and adds its load to
// its nodes. The caller may then add the loads of other processes. `finish` adds the loads of the pairs of edges, gives every pair its stiffness
// and the penetration that keeps its energy balance.
//
// The pairs are evaluated in parallel, each writes only its own rows. The loads are added by one thread in the order of the pairs, that of the
// torch path, so the result does not depend on the number of threads.
// =======================================================================================
#pragma once
#include <cstdint>
#include <vector>

namespace fexs {
// Constants of the law: A, TOP, SHARE of increment_penalty.py, LATERAL of edge_contact.py
struct Law { double a, top, share, lateral; };

// Pass of nodes against faces: nsec nodes `sec`, faces `main` (nm, 4), face of the last increment `hseg` (-1: none), contact points inside a
// border `host`, `hw` (nsec, 4) or null, penetration and stiffness, normal and weights of the last increment (nsec, 9)
struct Pass {
    int64_t nsec;
    const int64_t *sec, *main, *hseg, *host;
    const double* hw;
    double *pold, *kold;
    const double* last;
};

// Pairs of edges: m pairs of the edges `i` (nodes `sec`) and `j` (nodes `main`), edges at the two nodes of an edge `count` (all (n, 2)), state (m, ns)
struct Edges {
    int64_t m;
    int ns;
    const int64_t *sec, *main, *i, *j, *count;
    double* S;
};

// Nodal arrays: velocities (nn, 3), masses, squares of the highest frequency of the elements, displacements `slip` of the increment before (nn, 3)
struct Nodes {
    int64_t nn;
    const double *v, *mass, *w2;
    double* slip;
};

struct Pair {
    int p;                  // pass, or edge contact
    int64_t i;              // node or pair of edges
    int64_t n[5];           // nodes: 1 + 4, or 2 + 2
    double a[5], k;         // compliances w / c, stiffness of the pair alone
    double at;              // edges: pairs at the same place
    bool fresh;             // not in contact at the last sharing
};

struct Sharing {
    std::vector<Pair> faces, edges;
    std::vector<std::vector<int64_t>> found;    // per thread

    // seen: 1 for every node that was in contact at the last sharing, all passes one after the other; written anew. fresh: all pairs are new.
    // dtk: increment of the stiffness; load (nn,): zero, gets the loads of the pairs of nodes and faces
    void start(const Law& L, const std::vector<Pass>& P, const std::vector<Edges>& E, const Nodes& N, double* seen, bool fresh, double dtk, double* load);
    // dt: increment of the motion; load: with those of all processes, zero again at the nodes of the pairs when it returns; slip = dt v
    void finish(const std::vector<Pass>& P, const std::vector<Edges>& E, const Nodes& N, double dt, double* load);
};
}  // namespace fexs
