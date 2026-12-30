// fex_shell_pts_avx512.cpp: loop of fex_shell_pts.h with 8 lanes (x86-64, chosen at run time)
// The headers with functions that other units have too come before the target pragma: the linker keeps one
// copy of each, which must run on every processor.
#include "fex_shell_fi_loops.h"
#include "fex_shell_pts.h"
#ifdef __x86_64__
#include <immintrin.h>
#ifdef __clang__
#pragma clang attribute push(__attribute__((target("avx512f,avx512dq,avx512vl"))), apply_to = function)
#else
#pragma GCC target("avx512f,avx512dq,avx512vl")
#endif
#define FEX_FI_NS pts_avx512
#define FEX_VL 8
#include "fex_shell_pts.inc"
#ifdef __clang__
#pragma clang attribute pop
#endif
#endif
