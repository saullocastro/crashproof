// =======================================================================================
// fex_contact_search.cpp: loops of fex_contact_search.h.
// =======================================================================================
#include "fex_contact_search.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#include <algorithm>
#include <cmath>

namespace fexc {
namespace {
constexpr int MBLOCK = 256;         // main entities per piece of work; the pieces are joined in their order
constexpr double WIDE = 1e-6;       // widening of the boxes, relative to the size of a cell
constexpr int64_t CELLS = 8;        // at most so many cells per secondary entity

// Pairs found by a piece of work, in the order of the main entities
struct Found {
    std::vector<int32_t> i, j;
};

// Largest reach of the pairs of the main entity j
inline double reach_of(const PassArrays& A, int j, double gsmax, double rmax) {
    if (A.igap >= 0) return rmax;
    const double g = gsmax + A.gm[j];
    return A.kind == 0 && A.solid[j] ? dmax(g, A.depth[j]) : g;
}
// whether L joins a node of a (na of them) with one of b
inline bool joined(const Tied& L, const int32_t* a, int na, const int32_t* b, int nb) {
    for (int p = 0; p < na; p++)
        for (int k = L.ptr[a[p]]; k < L.ptr[a[p] + 1]; k++)
            for (int q = 0; q < nb; q++)
                if (L.col[k] == b[q]) return true;
    return false;
}
}  // namespace

// Boxes of the secondary entities, cells, pairs of each main entity, then the lists of the secondary entities (see the header)
bool search_pairs(const PassArrays& A, const NodeArrays& N, double rmax, double margin, double slack, bool keep, const Tied& L, Candidates& C) {
    const int ns = A.nsec, nm = A.nm;
    std::vector<double> box(6 * (size_t)ns);
    double lo[3] = {INFINITY, INFINITY, INFINITY}, hi[3] = {-INFINITY, -INFINITY, -INFINITY}, se = 0., gsmax = 0., sum = 0.;
    int bad = 0;
#pragma omp parallel for schedule(static) reduction(min : lo[:3]) reduction(max : hi[:3], se, gsmax, bad)
    for (int i = 0; i < ns; i++) {
        double* b = box.data() + 6 * (size_t)i;
        sec_box(A, N, i, b, b + 3);
        gsmax = std::max(gsmax, A.gs[i]);
        for (int c = 0; c < 3; c++) {
            const double m = 0.5 * (b[c] + b[3 + c]);
            if (!std::isfinite(m)) bad = 1;
            lo[c] = std::min(lo[c], m);
            hi[c] = std::max(hi[c], m);
            se = std::max(se, 0.5 * (b[3 + c] - b[c]));
        }
    }
    // mean half size of a main entity with its reach; summed in the order of the entities, the size of a cell changes no result
#pragma omp parallel for schedule(static) reduction(+ : sum) reduction(max : bad)
    for (int j = 0; j < nm; j++) {
        double a[3], b[3], e = 0.;
        entity_box(N, A.main + A.nms * j, A.nms, a, b);
        for (int c = 0; c < 3; c++) e = std::max(e, 0.5 * (b[c] - a[c]));
        if (!std::isfinite(a[0] + a[1] + a[2] + b[0] + b[1] + b[2])) bad = 1;
        sum += e + reach_of(A, j, gsmax, rmax);
    }
    if (bad || !std::isfinite(sum)) return false;
    double h = std::max(sum / nm + margin + se, 1e-300);
    const double span = std::max(hi[0] - lo[0], std::max(hi[1] - lo[1], hi[2] - lo[2]));
    h = std::max(h, span / 1048576.);
    int64_t dim[3];
    for (;; h *= 1.25) {
        for (int c = 0; c < 3; c++) dim[c] = (int64_t)std::floor((hi[c] - lo[c]) / h) + 1;
        if (dim[0] * dim[1] * dim[2] <= CELLS * ns + 1024) break;
    }
    const double wide = WIDE * h + 1e-12 * (span + std::fabs(lo[0]) + std::fabs(lo[1]) + std::fabs(lo[2]));
    auto cell = [&](double x, int c) {              // clamped before the conversion to an integer
        return (int64_t)std::min(std::max(std::floor((x - lo[c]) / h), 0.), (double)(dim[c] - 1));
    };
    // counting sort of the secondary entities by cell
    std::vector<int32_t> key(ns), start(dim[0] * dim[1] * dim[2] + 1, 0), ent(ns);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < ns; i++) {
        const double* b = box.data() + 6 * (size_t)i;
        int64_t q[3];
        for (int c = 0; c < 3; c++) q[c] = cell(0.5 * (b[c] + b[3 + c]), c);
        key[i] = (int32_t)((q[0] * dim[1] + q[1]) * dim[2] + q[2]);
    }
    for (int i = 0; i < ns; i++) start[key[i] + 1]++;
    for (size_t k = 1; k < start.size(); k++) start[k] += start[k - 1];
    {
        std::vector<int32_t> at(start.begin(), start.end() - 1);
        for (int i = 0; i < ns; i++) ent[at[key[i]]++] = i;
    }
    std::vector<double> sbox(6 * (size_t)ns);       // boxes in the order of the cells
#pragma omp parallel for schedule(static)
    for (int k = 0; k < ns; k++) std::copy_n(box.data() + 6 * (size_t)ent[k], 6, sbox.data() + 6 * (size_t)k);

    Grid G{};
    G.margin = margin;
    G.slack = slack;
    auto tied = [&](int i, int j) {                 // in both directions, as TiedPairs.exclude
        const int32_t *a = A.sec + A.nss * i, *b = A.main + A.nms * j;
        return L.ptr && (joined(L, a, A.nss, b, A.nms) || joined(L, b, A.nms, a, A.nss));
    };
    auto hold = [&](int i) { return keep && A.kind == 0 && A.hseg[i] >= 0 && A.solid[A.hseg[i]] && !tied(i, (int)A.hseg[i]) ? (int)A.hseg[i] : -1; };
    const int nb = (nm + MBLOCK - 1) / MBLOCK;
    std::vector<Found> F(nb);
#pragma omp parallel
    {
        std::vector<int32_t> hit;
#pragma omp for schedule(dynamic, 1)
        for (int q = 0; q < nb; q++) {
            Found& f = F[q];
            for (int j = q * MBLOCK; j < std::min(nm, (q + 1) * MBLOCK); j++) {
                double a[3], b[3];
                int64_t ca[3], cb[3];
                entity_box(N, A.main + A.nms * j, A.nms, a, b);
                const double R = reach_of(A, j, gsmax, rmax) + margin + wide;
                bool out = false;
                for (int c = 0; c < 3; c++) {
                    a[c] -= R;
                    b[c] += R;
                    out = out || b[c] + se < lo[c] || a[c] - se > hi[c];
                    ca[c] = cell(a[c] - se, c);
                    cb[c] = cell(b[c] + se, c);
                }
                if (out) continue;
                for (int64_t x = ca[0]; x <= cb[0]; x++)
                    for (int64_t y = ca[1]; y <= cb[1]; y++) {
                        const int64_t row = (x * dim[1] + y) * dim[2];
                        const int k0 = start[row + ca[2]], k1 = start[row + cb[2] + 1];
                        if ((int)hit.size() < k1 - k0) hit.resize(k1 - k0);
                        int n = 0;
                        for (int k = k0; k < k1; k++) {
                            const double* s = sbox.data() + 6 * (size_t)k;
                            hit[n] = k;
                            n += (s[0] <= b[0]) & (s[1] <= b[1]) & (s[2] <= b[2]) & (s[3] >= a[0]) & (s[4] >= a[1]) & (s[5] >= a[2]);
                        }
                        for (int k = 0; k < n; k++) {
                            const int i = ent[hit[k]];
                            const double* s = sbox.data() + 6 * (size_t)hit[k];
                            if (t25_test(A, N, G, i, j, s, s + 3) && !tied(i, j) && hold(i) != j) {
                                f.i.push_back(i);
                                f.j.push_back(j);
                            }
                        }
                    }
            }
        }
    }
    // the pieces in their order: the main entities of each secondary entity come out increasing. Every thread reads all pieces and
    // counts and writes the lists of its own range of secondary entities
    size_t all = 0;
    for (const Found& f : F) all += f.i.size();
    C.cptr.assign(ns + 1, 0);
    std::vector<int32_t> at(ns);
#pragma omp parallel if (all > 16384)
    {
        int i0 = 0, i1 = ns;
#ifdef _OPENMP
        i0 = (int)((int64_t)ns * omp_get_thread_num() / omp_get_num_threads());
        i1 = (int)((int64_t)ns * (omp_get_thread_num() + 1) / omp_get_num_threads());
#endif
        for (const Found& f : F)
            for (int32_t i : f.i)
                if (i >= i0 && i < i1) C.cptr[i + 1]++;
        for (int i = i0; keep && i < i1; i++) C.cptr[i + 1] += hold(i) >= 0;
#pragma omp barrier
#pragma omp single
        {
            for (int i = 0; i < ns; i++) C.cptr[i + 1] += C.cptr[i];
            C.cj.resize(C.cptr[ns]);
        }
        for (int i = i0; i < i1; i++) at[i] = C.cptr[i];
        for (const Found& f : F)
            for (size_t k = 0; k < f.i.size(); k++)
                if (f.i[k] >= i0 && f.i[k] < i1) C.cj[at[f.i[k]]++] = f.j[k];
    }
    if (keep)
        for (int i = 0; i < ns; i++) {              // the remembered face, put at its place in the increasing list
            const int m = hold(i);
            if (m < 0) continue;
            int k = at[i];
            for (; k > C.cptr[i] && C.cj[k - 1] > m; k--) C.cj[k] = C.cj[k - 1];
            C.cj[k] = m;
        }
    return true;
}
}  // namespace fexc
