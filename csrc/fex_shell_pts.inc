// fex_shell_pts.inc: loop over the points for one instruction set (FEX_FI_NS, FEX_VL), see fex_shell_pts.h
namespace fexs {
namespace FEX_FI_NS {
#include "fex_simd.h"
#include "fex_shell_fi.h"
// points: update of the N points of an element and their sums (resultants of fex_shell.h).
// Notes: the sums run over the points in their order, whatever the number of lanes.
// References: plane_stress.py, J2JohnsonCookPlaneStress.update; shell4.py, ShellQEPH._plastic_factors (torch reference).
void points(const PSMat& M, int N, int nsv, const double* zeta, const double* wN, const double* wM, double t, const double* de,
            const double* dk, double* sig, double* sv, double dt, double epsd, double alpha, bool dopf, PointSums& R) {
    constexpr int W = FEX_VL;
    const V vdt = V{} + dt, va = V{} + alpha, idt = 1. / vdt;
    R = PointSums();
    for (int b = 0; b < N; b += W) {
        const int nl = N - b < W ? N - b : W;
        const V zt = fi_get<V>(zeta + b, 1, nl) * t;
        const V d[3] = {de[0] + zt * dk[0], de[1] + zt * dk[1], de[2] + zt * dk[2]};
        double *sg = sig + 3 * b, *s0 = sv + nsv * b;
        V so[3], sv0[3], sv1[3], sn[3], dener = V{}, ezz = V{}, rate;
        VI yld;
        for (int i = 0; i < 3; i++) { so[i] = fi_get<V>(sg + i, 3, nl); sv0[i] = fi_get<V>(s0 + i, nsv, nl); }
        if (M.vp == 1) {
            rate = sv0[1];
        } else {
            V r = V{} + epsd;
            if (M.vp != 2) {
                const V av = (d[0] + d[1]) * (1. / 3.), e1 = d[0] - av, e2 = d[1] - av, e4 = 0.5 * d[2];
                r = vsqrt((2. / 3.) * (e1 * e1 + e2 * e2 + av * av + 2. * (e4 * e4))) * idt;
            }
            rate = va * r + (1. - va) * sv0[1];
        }
        FiRate<V> h;
        fi_rate<V, false>(M, nullptr, rate, h);
        fi_j2<V, false>(M, nullptr, nullptr, d, so, sv0, idt, h, rate, va, sn, sv1, dener, ezz, &yld);
        const V e33 = (-M.nu * (d[0] + d[1]) - (1. - 2. * M.nu) * ezz) * (1. / (1. - M.nu));
        for (int i = 0; i < 3; i++) { fi_put(sg + i, 3, nl, sn[i]); fi_put(s0 + i, nsv, nl, sv1[i]); }
        V sy = V{}, H = V{};
        if (dopf) {                                     // flow stress and slope at the start of the increment
            FiRate<V> h0;
            fi_rate<V, false>(M, nullptr, sv0[1], h0);
            const V ep = sv0[0], x = vmax(ep, V{} + EP_SLOPE);
            const V pn = M.n == 1. ? ep : vpow(vmax(ep, V{}), M.n), px = M.n == 1. ? x : vpow(x, M.n);
            const V smax = M.icc == 1 ? M.sig_max * h0.q : V{} + M.sig_max;
            const V s1 = (M.a + M.b * pn) * h0.q, sx = (M.a + M.b * px) * h0.q;
            sy = vmin(s1, smax);
            H = sel(sx >= smax, V{}, M.n == 1. ? M.b * h0.q : M.n * M.b * h0.q * px / x);
        }
        for (int l = 0; l < nl; l++) {
            const int k = b + l;
            R.s33 += wN[k] * e33[l];
            R.sden += wN[k] * dener[l];
            for (int i = 0; i < 3; i++) { R.sN[i] += wN[k] * sn[i][l]; R.sM[i] += wM[k] * sn[i][l]; }
            if (sv1[0][l] >= M.eps_max) R.failed = true;
            if (dopf) {
                const bool y = yld[l] != 0;
                const double Hp = H[l] > 0. ? H[l] : 0.;
                R.lsum += y ? Hp / (Hp + M.E) : 1.;
                R.ysum += sy[l];
                R.flowing = R.flowing || y;
            }
        }
    }
}
}  // namespace FEX_FI_NS
}  // namespace fexs
