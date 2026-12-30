// fex_solid_v_loops_avx512.cpp: loop of fex_solid_v.h with 8 lanes (x86-64, chosen at run time)
// The headers with functions that other units have too come before the target pragma: the linker keeps one
// copy of each, which must run on every processor.
#include "fex_solid_loops.h"
#ifdef __x86_64__
#include <immintrin.h>
#ifdef __clang__
#pragma clang attribute push(__attribute__((target("avx512f,avx512dq,avx512vl"))), apply_to = function)
#else
#pragma GCC target("avx512f,avx512dq,avx512vl")
#endif
#define FEX_HV_NS hv_avx512
#define FEX_VL 8
#include "fex_solid_v_loops.inc"
#ifdef __clang__
#pragma clang attribute pop
#endif
#endif
