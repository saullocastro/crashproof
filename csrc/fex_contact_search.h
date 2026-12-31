// =======================================================================================
// fex_contact_search.h: the search of the candidate pairs of a TYPE25, TYPE24 or TYPE7 pass on the CPU (loops in
// fex_contact_search.cpp, no torch headers; Python side: CompiledContact._broad_fused in crashproof/explicit/fused_contact.py).
//
// The candidates are the pairs that pass t25_test of fex_contact.h, as in t25_broad, and come in the same order. Only the way to them
// differs. t25_broad puts the main entities into cells as large as the largest of them plus the largest reach, and compares the
// main entities that are too large for that with every secondary entity; it runs once to count and once to write. Here the secondary
// entities are sorted into cells of the mean size of a main entity with its reach, and each main entity looks at the cells that its
// own box and its own reach cover. A few large faces, or a few solid faces with a large depth, then cost no more than their own volume.
//
// Pairs that a tie joins (Tied) are left out where they are found.
//
// The boxes compared before t25_test are widened by a small length, so round-off in them loses no pair.
// References: none (uniform grid with counting sort, elementary algorithm).
// =======================================================================================
#pragma once
#include <vector>
#include "fex_contact.h"

namespace fexc {
// Result of a search: candidates of the secondary entity i are cj[cptr[i]] to cj[cptr[i + 1]], increasing
struct Candidates {
    std::vector<int32_t> cptr, cj;
};

// Node pairs of ties (tie_groups.py, TiedPairs): the partners of the node a are col[ptr[a]] to col[ptr[a + 1]], increasing; none without ptr
struct Tied {
    int nn = 0;
    const int32_t *ptr = nullptr, *col = nullptr;
};

// search_pairs: candidates of all secondary entities of a pass.
//   A, N     pass arrays, node arrays (reads X0, u)
//   rmax     largest reach of a pair of the pass (pair_reach) [length]
//   margin   margin of the search, with the largest gap extension of pen_jump 2 [length]
//   slack    relative slack of the distance in t25_test
//   keep     TYPE24: the solid face that a node remembers is a candidate at any distance
//   L        pairs of nodes joined by ties: a pair with a node of each side in L is no candidate
//   C        out
// Returns false if a coordinate is not finite; C is not set then.
bool search_pairs(const PassArrays& A, const NodeArrays& N, double rmax, double margin, double slack, bool keep, const Tied& L, Candidates& C);
}  // namespace fexc
