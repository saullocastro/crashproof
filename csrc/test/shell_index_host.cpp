// =======================================================================================
// shell_index_host.cpp: host harness of the point loop of fex_shell.h for one element with a high number, loaded with ctypes by
// tests/test_large_shell_blocks.py. Build:
//   c++ -O1 -std=c++17 -shared -fPIC -o libshell_index.so shell_index_host.cpp
// The arrays of the block are address space without access; only the pages of the element are opened, so that a wrong index ends the process.
// =======================================================================================
#include <sys/mman.h>
#include "../fex_shell.h"

namespace {
// array: zeros at the entries first .. first + n - 1 of an array of T, no access elsewhere.
// Parameters:
//   ok  set to false when the system refuses
// Notes: entries on the same pages of 4 kB are open too. The range below and above, 2^38 bytes, belongs to nobody else.
// References: none.
template <class T> T* array(int64_t first, int64_t n, bool& ok) {
    constexpr size_t SIZE = (size_t)1 << 39, PAGE = 4096;
    char* p = (char*)mmap(nullptr, SIZE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == (char*)MAP_FAILED) { ok = false; return nullptr; }
    T* base = (T*)(p + SIZE / 2);
    char* lo = (char*)((size_t)(base + first) / PAGE * PAGE);
    ok = ok && mprotect(lo, (char*)(base + first + n) - lo, PROT_READ | PROT_WRITE) == 0;
    return base;
}
}  // namespace

// layered_element: one increment of element e of a layered block, 32 points with PlyDamage (27 states each).
// Parameters:
//   out  (3 + 32 * 2,) membrane forces, then the strain 11 (state 20) and the stress 11 of each point, read with 64-bit indices
// Returns:
//   0, or 1 without address space
// Notes: the numbers of the material have no meaning beyond being those of a stiff and undamaged ply.
// References: none (test).
extern "C" int layered_element(int e, double* out) {
    using namespace fexs;
    constexpr int N = MAXN, NSV = 27;
    static PlyMat ply[MAXPLY];
    PlyMat& M = ply[0];
    M.type = 2; M.nsv = NSV;
    M.E1 = 135.; M.E2 = 9.; M.nu12 = 0.3; M.nu21 = 0.02; M.G12 = 5.; M.dmax = 1.;
    M.XT = 2.; M.XC = 1.2; M.YT = 0.06; M.YC = 0.15; M.SL = 0.08; M.ST2 = 0.16;
    for (int i = 0; i < 4; i++) M.Gc[i] = 0.01;
    static ShellParams P;
    P.ne = e + 1; P.N = N; P.nsv = NSV; P.m.type = 2; P.nply = 1; P.ply = ply; P.lay_thr = 1.;
    for (int k = 0; k < N; k++) P.wN[k] = 1. / N;
    ShellArrays S = ShellArrays();
    const int64_t q = (int64_t)N * e;                   // first point of the element
    bool ok = true;
    double** const one[] = {&S.thk, &S.off, &S.eint, &S.edis};
    for (double** p : one) *p = array<double>(e, 1, ok);
    S.active = array<bool>(e, 1, ok);
    S.tau = array<double>(2 * (int64_t)e, 2, ok); S.Qres = array<double>(2 * (int64_t)e, 2, ok);
    S.Nres = array<double>(3 * (int64_t)e, 3, ok); S.Mres = array<double>(3 * (int64_t)e, 3, ok);
    S.Gts = array<double>(4 * (int64_t)e, 4, ok);
    S.sig = array<double>(3 * q, 3 * N, ok); S.sv = array<double>(NSV * q, NSV * N, ok);
    double *lc = array<double>(q, N, ok), *ls = array<double>(q, N, ok);
    if (!ok) return 1;
    S.lc = lc; S.ls = ls;
    S.thk[e] = 1.; S.off[e] = 1.; S.active[e] = true;
    for (int k = 0; k < N; k++) lc[q + k] = 1.;
    double de[3] = {1e-3, 0., 0.}, dk[3] = {0., 0., 0.}, dg[2] = {0., 0.}, Mn[3], Qn[2];
    PlasticFactors pf;
    resultants<1>(P, S, e, de, dk, dg, 1., 1e-3, 1., out, Mn, Qn, pf, 0, 1.);
    for (int k = 0; k < N; k++) {
        out[3 + 2 * k] = S.sv[NSV * (q + k) + 20];
        out[4 + 2 * k] = S.sig[3 * (q + k)];
    }
    return 0;
}
