// fex_solid_v_loops_avx2.cpp: loop of fex_solid_v.h with 4 lanes (x86-64, chosen at run time)
// The headers with functions that other units have too come before the target pragma: the linker keeps one
// copy of each, which must run on every processor.
#include "fex_solid_loops.h"
#ifdef __x86_64__
#include <immintrin.h>
#ifdef __clang__
#pragma clang attribute push(__attribute__((target("avx2"))), apply_to = function)
#else
#pragma GCC target("avx2")
#endif
#define FEX_HV_NS hv_avx2
#define FEX_VL 4
#include "fex_solid_v_loops.inc"
#ifdef __clang__
#pragma clang attribute pop
#endif
#endif
