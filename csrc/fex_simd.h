// =======================================================================================
// fex_simd.h: lanes of doubles for kernels written once for the CPU (several elements at a time) and
// for CUDA (one element per thread).
//
// A kernel is a template over its number type T. T = double: one element, plain arithmetic, host and
// device. T = V: FEX_VL elements, a vector type of GCC and Clang (8 lanes with AVX-512, 4 with AVX2, 2
// with SSE2 and NEON). Every operation works lane by lane, so the result of an element depends neither
// on the number of lanes nor on its neighbours. With -ffp-contract=off (no fused multiply-add) it is
// also the same, bit for bit, for every instruction set.
//
// Included inside a namespace of the unit, after the choice of the instruction set (FEX_VL); the
// functions of T = double are the same text in every unit.
//   sel(m, a, b)      a where the mask m holds, else b
//   any(m), all lanes false: 0
//   vsqrt, vabs, vmax, vmin, vlog, vpow (positive base), lane(a, l), set_lane(a, l, x)
// =======================================================================================

template <class T> struct Lanes;
template <> struct Lanes<double> { static constexpr int W = 1; typedef bool Mask; };
// sel: a where the mask holds, else b.
// Notes: both values are evaluated.
// References: none (elementary algebra).
FEX_HD inline double sel(bool m, double a, double b) { return m ? a : b; }
// any: 1 if the mask holds in a lane.
// Notes: ends the iterations of a group of elements.
// References: none (elementary algebra).
FEX_HD inline bool any(bool m) { return m; }
// vsqrt: square root.
// Notes: correctly rounded, as IEEE 754 requires, in every version.
// References: none (elementary algebra).
FEX_HD inline double vsqrt(double a) { return sqrt(a); }
// vabs: absolute value.
// Notes: the vector version clears the sign bit.
// References: none (elementary algebra).
FEX_HD inline double vabs(double a) { return fabs(a); }
// vlog: natural logarithm of a positive number (one element: the function of the library).
// Notes: equal to the vector version to round-off.
// References: none (elementary algebra).
FEX_HD inline double vlog(double a) { return log(a); }
// vpow: a^n, a >= 0 (one element: the function of the library).
// Notes: equal to the vector version to round-off.
// References: none (elementary algebra).
FEX_HD inline double vpow(double a, double n) { return pow(a, n); }
// lane: value of the lane l.
// Notes: the number itself for one element.
// References: none (elementary algebra).
FEX_HD inline double lane(double a, int) { return a; }
// set_lane: write the lane l.
// Notes: for loads of values that are not next to each other.
// References: none (elementary algebra).
FEX_HD inline void set_lane(double& a, int, double x) { a = x; }

#ifdef FEX_VL
typedef double V __attribute__((vector_size(8 * FEX_VL)));
typedef long long VI __attribute__((vector_size(8 * FEX_VL)));
typedef unsigned long long VU __attribute__((vector_size(8 * FEX_VL)));
template <> struct Lanes<V> { static constexpr int W = FEX_VL; typedef VI Mask; };
// sel (vector): lane by lane
inline V sel(VI m, V a, V b) { return m ? a : b; }
// lane (vector): element l of the register
inline double lane(V a, int l) { return a[l]; }
// set_lane (vector): element l of the register
inline void set_lane(V& a, int l, double x) { a[l] = x; }
#if FEX_VL == 8
// any (AVX-512): test of the eight lanes
inline bool any(VI m) { return _mm512_test_epi64_mask((__m512i)m, (__m512i)m) != 0; }
// vsqrt (AVX-512)
inline V vsqrt(V a) { return (V)_mm512_sqrt_pd((__m512d)a); }
#elif FEX_VL == 4
// any (AVX2): the sign bits of the four lanes
inline bool any(VI m) { return _mm256_movemask_pd((__m256d)m) != 0; }
// vsqrt (AVX2)
inline V vsqrt(V a) { return (V)_mm256_sqrt_pd((__m256d)a); }
#else
// any: or of the lanes
inline bool any(VI m) {
    long long r = 0;
    for (int l = 0; l < FEX_VL; l++) r |= m[l];
    return r != 0;
}
// vsqrt: lane by lane
inline V vsqrt(V a) {
    V r;
    for (int l = 0; l < FEX_VL; l++) r[l] = __builtin_sqrt(a[l]);
    return r;
}
#endif
// vabs (vector): without the sign bit
inline V vabs(V a) { return (V)((VI)a & 0x7fffffffffffffffLL); }

// vlog: natural logarithm of positive normal numbers.
// Notes: x = 2^k m with m in [sqrt(1/2), sqrt(2)), f = m - 1, s = f / (2 + f), z = s^2:
//   log m = 2 atanh s = f - (f^2/2 - s (f^2/2 + R)), R = sum_{j >= 1} 2 z^j / (2 j + 1), z < 0.0295, cut
//   after j = 11 (below 1e-18). ln 2 in two parts, the first with 21 trailing zero bits: k ln2_hi exact.
// References: none (Taylor series of atanh).
inline V vlog(V x) {
    const long long half = 0x3fe6a09e667f3bcdLL;                       // sqrt(1/2)
    const VU ix = (VU)((VI)x - half + (1023LL << 52));                 // exponent k + 1023, positive
    const VI kb = (VI)(ix >> 52);
    const V m = (V)((VI)x - ((kb - 1023) << 52));
    const V k = (V)(kb | 0x4330000000000000LL) - (4503599627370496. + 1023.);
    const V f = m - 1., s = f / (2. + f), z = s * s, h = 0.5 * f * f;
    const V z2 = z * z, z4 = z2 * z2;                                  // Estrin's scheme: short chains
    const V R = z * (((2. / 3. + z * (2. / 5.)) + z2 * (2. / 7. + z * (2. / 9.)))
                     + z4 * (((2. / 11. + z * (2. / 13.)) + z2 * (2. / 15. + z * (2. / 17.)))
                             + z4 * ((2. / 19. + z * (2. / 21.)) + z2 * (2. / 23.))));
    return k * 6.93147180369123816490e-01 - ((h - (s * (h + R) + k * 1.90821492927058770002e-10)) - f);
}

// vexp: exponential, |y| < 700.
// Notes: y = k ln 2 + r, |r| <= ln(2)/2, Taylor polynomial of degree 13 in r (rest below 5e-18).
// References: none (Taylor series).
inline V vexp(V y) {
    const V big = y * 1.44269504088896338700 + 6755399441055744.;      // 1.5 2^52: k in the last bits
    const V k = big - 6755399441055744.;
    const V r = (y - k * 6.93147180369123816490e-01) - k * 1.90821492927058770002e-10;
    const V r2 = r * r, r4 = r2 * r2;
    const V q = ((0.5 + r * (1. / 6.)) + r2 * (1. / 24. + r * (1. / 120.)))
                + r4 * (((1. / 720. + r * (1. / 5040.)) + r2 * (1. / 40320. + r * (1. / 362880.)))
                        + r4 * ((1. / 3628800. + r * (1. / 39916800.)) + r2 * (1. / 479001600. + r * (1. / 6227020800.))));
    const V p = r2 * q + r + 1.;
    return (V)((VI)p + ((VI)big << 52));
}

// vexpm1: exp(y) - 1, |y| < 700, accurate next to zero.
// Notes: with y = k ln 2 + r as vexp and e = exp(r) - 1 from the same polynomial, 2^k e + (2^k - 1): e itself for |y| < ln(2)/2.
// References: none (Taylor series).
inline V vexpm1(V y) {
    const V big = y * 1.44269504088896338700 + 6755399441055744.;
    const V k = big - 6755399441055744.;
    const V r = (y - k * 6.93147180369123816490e-01) - k * 1.90821492927058770002e-10;
    const V r2 = r * r, r4 = r2 * r2;
    const V q = ((0.5 + r * (1. / 6.)) + r2 * (1. / 24. + r * (1. / 120.)))
                + r4 * (((1. / 720. + r * (1. / 5040.)) + r2 * (1. / 40320. + r * (1. / 362880.)))
                        + r4 * ((1. / 3628800. + r * (1. / 39916800.)) + r2 * (1. / 479001600. + r * (1. / 6227020800.))));
    const V t = (V)((VI)(V{} + 1.) + ((VI)big << 52));
    return t * (r2 * q + r) + (t - 1.);
}

// vpow: a^n for a >= 0 (0 for a = 0, n > 0; 1 for n = 0, as pow).
// Notes: relative error about |n log a| 2e-16.
// References: none.
inline V vpow(V a, double n) {
    const VI pos = a > 1e-300;
    return sel(pos, vexp(n * vlog(sel(pos, a, V{} + 1.))), V{} + (n == 0. ? 1. : 0.));
}
#endif

// vmax: larger of two values, lane by lane.
// Notes: with a NaN the second argument.
// References: none (elementary algebra).
template <class T> FEX_HD inline T vmax(T a, T b) { return sel(a > b, a, b); }
// vmin: smaller of two values, lane by lane.
// Notes: with a NaN the second argument.
// References: none (elementary algebra).
template <class T> FEX_HD inline T vmin(T a, T b) { return sel(a < b, a, b); }
