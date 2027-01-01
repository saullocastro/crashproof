// fex_shell_fi_loops_avx2.cpp: loops of Shell4FI with AVX2 (4 lanes), see fex_shell_fi_loops.h
// The headers with functions that other units have too come before the target pragma: the linker keeps one
// copy of each, which must run on every processor. Nothing on processors other than x86-64.
#include <omp.h>
#include <algorithm>
#include <cstdint>
#include "fex_shell_fi_loops.h"
#ifdef __x86_64__
#include <immintrin.h>
#ifdef __clang__
#pragma clang attribute push(__attribute__((target("avx2"))), apply_to = function)
#else
#pragma GCC target("avx2")
#endif
#define FEX_FI_NS fi_avx2
#define FEX_VL 4
#include "fex_shell_fi_loops.inc"
#ifdef __clang__
#pragma clang attribute pop
#endif
#endif
