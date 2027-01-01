// =======================================================================================
// fex_step_cpu.cpp: the nodal loops of the increment of the crash solver on the CPU (module fex_step_cpu).
//
// Port of CrashSolver.step (crashproof/explicit/solver.py, the torch reference): the same operations in the same order for every
// node, so the motion is the same bit for bit (-ffp-contract=off). The sums of the energies run over fixed blocks of nodes: they do
// not depend on the number of threads, and differ from those of torch by round-off. CPU only: on the GPU the torch operations of
// the step are replayed from CUDA graphs.
//
//   Pool()             tensors that are used again as soon as nobody but the pool holds them, so that the memory of the last increments,
//                      part of which is still in the cache, takes the results
//     get(like)        an uninitialised tensor of the shape of `like`
//   predict(...)       half-step velocities, prescribed dofs, work of their overwriting
//   advance(...)       displacements, rotations; zeroes the force arrays
//   accelerations(...) forces over masses
//   overwrite(...)     prescribed accelerations and reactions
//   sums(...)          kinetic energy and work of the external forces
//
// The loops over the prescribed dofs run on several threads too; the work of their overwriting is added in the order of the dofs, as on
// one thread.
//
// Prescribed dofs: pidx, sorted flat numbers 6 n + d; pval(np,) their value; groups in the order of the model, rows
// gptr[g] .. gptr[g + 1] of gpos (positions in pidx) and gval, kinds 0 fixed, 1 velocity, 2 displacement.
// =======================================================================================
#define FEX_TORCH_LIGHT
#include "fex_torch.h"
#include <ATen/ops/empty.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <utility>
#include <vector>

namespace {
constexpr int BLOCK = 1024;      // nodes per partial sum
constexpr int PART = 128;        // nodes whose terms are evaluated together
constexpr int NPAR = 4096;       // fewer nodes: one thread, a parallel region costs more
typedef const torch::Tensor& CT;

// rd, wr: data of a tensor to be read or written.
// Notes: contiguous arrays only; a write raises the version of the tensor, as an operation of torch does.
template <class T = double> const T* rd(CT t) {
    TORCH_CHECK(t.is_contiguous(), "fex_step: arrays must be contiguous");
    return t.data_ptr<T>();
}
template <class T = double> T* wr(CT t) {
    TORCH_CHECK(t.is_contiguous(), "fex_step: arrays must be contiguous");
    t.unsafeGetTensorImpl()->bump_version();
    return t.data_ptr<T>();
}

struct Pool {
    std::vector<torch::Tensor> all;
    torch::Tensor get(CT like) {
        for (auto& t : all)
            if (t.use_count() == 1 && t.storage().use_count() == 1 && t.sizes() == like.sizes()) {
                t.unsafeGetTensorImpl()->bump_version();
                return t;
            }
        torch::Tensor t = at::empty(like.sizes(), at::TensorOptions().dtype(at::kDouble));
        if (all.size() < 64) all.push_back(t);
        return t;
    }
};

struct Presc {
    std::vector<int64_t> pidx, gpos, gptr;
    std::vector<int> kind;
    std::vector<double> gval, acc;
    mutable std::vector<double> old;         // values before the overwriting, then the terms of its work
    std::vector<char> once;                  // per group: no dof twice, so its rows may be written in any order
    Presc(std::vector<int64_t> pidx, std::vector<int64_t> gpos, std::vector<double> gval, std::vector<int64_t> gptr, std::vector<int> kind)
        : pidx(pidx), gpos(gpos), gptr(gptr), kind(kind), gval(gval), acc(pidx.size(), 0.), old(pidx.size(), 0.) {
        TORCH_CHECK(gpos.size() == gval.size() && gptr.size() == kind.size() + 1, "fex_step: groups of prescribed dofs");
        for (int64_t p : gpos) TORCH_CHECK(p >= 0 && p < (int64_t)pidx.size(), "fex_step: position of a prescribed dof");
        for (size_t g = 0; g < kind.size(); g++) {
            bool up = true;
            for (int64_t j = gptr[g] + 1; j < gptr[g + 1]; j++) up = up && gpos[j] > gpos[j - 1];
            once.push_back(up);
        }
    }
};

// predict: v1 = v + dtavg a, w1 = (w + dtavg wdot) rot, then the prescribed dofs; returns the work of the overwriting.
// Notes: amp[g] is the amplitude of the group g at the middle of the increment (velocity) or at its end (displacement).
//   Here and below, empty arrays of the rotations (a model without nodes that rotate, no prescribed rotation) leave out their part.
// References: solver.py, CrashSolver.step, _apply_prescribed (torch reference).
double predict(CT v_, CT a_, CT w_, CT wd_, CT rot_, CT mass_, CT Ir_, CT u_, CT th_, CT v1_, CT w1_, double dtavg, double dt,
               const Presc& P, const std::vector<double>& amp) {
    const int64_t nn = v_.size(0);
    const double *v = rd(v_), *a = rd(a_), *w = rd(w_), *wd = rd(wd_), *m = rd(mass_), *J = rd(Ir_), *u = rd(u_), *th = rd(th_);
    const bool* rot = rd<bool>(rot_);
    double *v1 = wr(v1_), *w1 = wr(w1_);
    if (!w_.numel()) {
#pragma omp parallel for schedule(static) if (nn > NPAR)
        for (int64_t i = 0; i < 3 * nn; i++) v1[i] = v[i] + dtavg * a[i];
    } else
#pragma omp parallel for schedule(static) if (nn > NPAR)
    for (int64_t n = 0; n < nn; n++) {
        const double r = rot[n] ? 1. : 0.;
        for (int64_t i = 3 * n; i < 3 * n + 3; i++) {
            v1[i] = v[i] + dtavg * a[i];
            w1[i] = (w[i] + dtavg * wd[i]) * r;
        }
    }
    const int64_t np = (int64_t)P.pidx.size();
    std::vector<double>& old = P.old;
    auto at = [&](int64_t q) -> double& { return q % 6 < 3 ? v1[3 * (q / 6) + q % 6] : w1[3 * (q / 6) + q % 6 - 3]; };
#pragma omp parallel if (np > NPAR)
    {
#pragma omp for schedule(static)
        for (int64_t k = 0; k < np; k++) old[k] = at(P.pidx[k]);
        for (size_t g = 0; g < P.kind.size(); g++) {
            auto row = [&](int64_t j) {
                const int64_t q = P.pidx[P.gpos[j]], i = 3 * (q / 6) + q % 6;
                if (P.kind[g] == 0) at(q) = 0.;
                else if (P.kind[g] == 1) at(q) = P.gval[j] * amp[g];
                else at(q) = (P.gval[j] * amp[g] - (q % 6 < 3 ? u[i] : th[i - 3])) / dt;
            };
            if (P.once[g]) {
#pragma omp for schedule(static)
                for (int64_t j = P.gptr[g]; j < P.gptr[g + 1]; j++) row(j);
            } else {
#pragma omp single
                for (int64_t j = P.gptr[g]; j < P.gptr[g + 1]; j++) row(j);
            }
        }
#pragma omp for schedule(static)
        for (int64_t k = 0; k < np; k++) {
            const int64_t q = P.pidx[k];
            const double x = at(q), y = old[k];
            old[k] = 0.5 * (q % 6 < 3 ? m[q / 6] : J[q / 6]) * (x * x - y * y);
        }
    }
    double s = 0., r = 0.;
    for (int64_t k = 0; k < np; k++) (P.pidx[k] % 6 < 3 ? s : r) += old[k];
    return s + r;
}

// advance: u1 = u + dt v, th1 = th + dt w; the arrays of `zero` are set to zero.
// References: solver.py, CrashSolver.step (torch reference).
void advance(CT u_, CT v_, CT th_, CT w_, CT u1_, CT th1_, double dt, const std::vector<torch::Tensor>& zero) {
    const int64_t nn = u_.size(0);
    const double *u = rd(u_), *v = rd(v_), *th = rd(th_), *w = rd(w_);
    double *u1 = wr(u1_), *th1 = wr(th1_);
    const bool rot = w_.numel() > 0;
    std::vector<double*> z;
    for (const auto& t : zero) {
        TORCH_CHECK(t.numel() == 3 * nn, "fex_step: shape of a force array");
        z.push_back(wr(t));
    }
#pragma omp parallel for schedule(static) if (nn > NPAR)
    for (int64_t b = 0; b < (nn + BLOCK - 1) / BLOCK; b++) {
        const int64_t i0 = 3 * b * BLOCK, i1 = std::min(3 * nn, i0 + 3 * BLOCK);
        for (int64_t i = i0; i < i1; i++) u1[i] = u[i] + dt * v[i];
        if (rot) for (int64_t i = i0; i < i1; i++) th1[i] = th[i] + dt * w[i];
        for (double* q : z) std::fill(q + i0, q + i1, 0.);
    }
}

// accelerations: a = (fext + fcont - fint) / m, wd = (mext + mcont - mint) / Ir rot, with 1 in place of masses that are not positive.
// References: solver.py, CrashSolver.step (torch reference).
void accelerations(CT fe_, CT fc_, CT fi_, CT me_, CT mc_, CT mi_, CT m_, CT J_, CT rot_, CT a_, CT wd_) {
    const int64_t nn = fe_.size(0);
    const double *fe = rd(fe_), *fc = rd(fc_), *fi = rd(fi_), *me = rd(me_), *mc = rd(mc_), *mi = rd(mi_), *m = rd(m_), *J = rd(J_);
    const bool* rot = rd<bool>(rot_);
    double *a = wr(a_), *wd = wr(wd_);
    if (!wd_.numel()) {
#pragma omp parallel for schedule(static) if (nn > NPAR)
        for (int64_t n0 = 0; n0 < nn; n0 += PART) {
            const int64_t k = std::min<int64_t>(PART, nn - n0), i0 = 3 * n0;
            double ms[3 * PART];
            for (int64_t n = 0; n < k; n++) for (int i = 0; i < 3; i++) ms[3 * n + i] = m[n0 + n] > 0 ? m[n0 + n] : 1.;
#pragma omp simd
            for (int64_t i = 0; i < 3 * k; i++) a[i0 + i] = (fe[i0 + i] + fc[i0 + i] - fi[i0 + i]) / ms[i];
        }
        return;
    }
#pragma omp parallel for schedule(static) if (nn > NPAR)
    for (int64_t n = 0; n < nn; n++) {
        const double ms = m[n] > 0 ? m[n] : 1., Js = J[n] > 0 ? J[n] : 1., r = rot[n] ? 1. : 0.;
        for (int64_t i = 3 * n; i < 3 * n + 3; i++) {
            a[i] = (fe[i] + fc[i] - fi[i]) / ms;
            wd[i] = (me[i] + mc[i] - mi[i]) / Js * r;
        }
    }
}

// overwrite: prescribed accelerations into a, wd; reactions rf = m a - f, rm = Ir wd - m at these dofs, zero elsewhere.
// Notes: d0, d1, d2 of a group: the amplitude at the two middles (velocity) or the three ends of the increments (displacement).
// References: solver.py, CrashSolver.step, _presc_accel (torch reference).
void overwrite(CT fe_, CT fc_, CT fi_, CT me_, CT mc_, CT mi_, CT m_, CT J_, CT a_, CT wd_, CT rf_, CT rm_, double dt, Presc& P,
               const std::vector<std::vector<double>>& d) {
    const int64_t nn = fe_.size(0);
    const double *fe = rd(fe_), *fc = rd(fc_), *fi = rd(fi_), *me = rd(me_), *mc = rd(mc_), *mi = rd(mi_), *m = rd(m_), *J = rd(J_);
    double *a = wr(a_), *wd = wr(wd_), *rf = wr(rf_), *rm = wr(rm_);
#pragma omp parallel for schedule(static) if (nn > NPAR)
    for (int64_t b = 0; b < (nn + BLOCK - 1) / BLOCK; b++) {
        const int64_t i0 = 3 * b * BLOCK, i1 = std::min(3 * nn, i0 + 3 * BLOCK);
        std::fill(rf + i0, rf + i1, 0.);
        if (rm_.numel()) std::fill(rm + i0, rm + i1, 0.);
    }
    std::fill(P.acc.begin(), P.acc.end(), 0.);
    for (size_t g = 0; g < P.kind.size(); g++)
#pragma omp parallel for schedule(static) if (P.once[g] && P.kind[g] > 0 && P.gptr[g + 1] - P.gptr[g] > NPAR)
        for (int64_t j = P.gptr[g]; j < (P.kind[g] > 0 ? P.gptr[g + 1] : P.gptr[g]); j++)
            P.acc[P.gpos[j]] = P.kind[g] == 1 ? P.gval[j] * (d[g][1] - d[g][0]) / dt
                                              : P.gval[j] * (d[g][2] - 2. * d[g][1] + d[g][0]) / (dt * dt);
#pragma omp parallel for schedule(static) if (P.pidx.size() > (size_t)NPAR)
    for (int64_t k = 0; k < (int64_t)P.pidx.size(); k++) {
        const int64_t q = P.pidx[k], n = q / 6, i = 3 * n + q % 3;
        if (q % 6 < 3) { a[i] = P.acc[k]; rf[i] = m[n] * a[i] - (fe[i] + fc[i] - fi[i]); }
        else { wd[i] = P.acc[k]; rm[i] = J[n] * wd[i] - (me[i] + mc[i] - mi[i]); }
    }
}

// sums: kinetic energy of the nodes of `mask` with the velocities v + dt/2 a, w + dt/2 wd, and the work
// 1/2 (rf0 + rf + fe0 + fe) . dt v + 1/2 (rm0 + rm + me0 + me) . dt w.
// Notes: partial sums over BLOCK nodes, added in their order.
// References: solver.py, CrashSolver.step, _E_ke (torch reference).
std::pair<double, double> sums(CT v_, CT a_, CT w_, CT wd_, CT m_, CT J_, CT mask_, double dt, const std::vector<torch::Tensor>& F,
                               const std::vector<torch::Tensor>& M) {
    const int64_t nn = v_.size(0), nb = (nn + BLOCK - 1) / BLOCK;
    TORCH_CHECK(F.size() == 4 && M.size() == 4, "fex_step: four force arrays");
    const double *v = rd(v_), *a = rd(a_), *w = rd(w_), *wd = rd(wd_), *m = rd(m_), *J = rd(J_);
    const double *f[4], *mo[4];
    for (int k = 0; k < 4; k++) { f[k] = rd(F[k]); mo[k] = rd(M[k]); }
    const bool* mask = rd<bool>(mask_);
    const bool rot = w_.numel() > 0;
    std::vector<double> s(4 * nb);
    const double h = 0.5 * dt;
#pragma omp parallel for schedule(static) if (nn > NPAR)
    for (int64_t b = 0; b < nb; b++) {
        double kt = 0., kr = 0., wt = 0., wr_ = 0.;
        for (int64_t n0 = b * BLOCK, n1 = std::min(nn, n0 + BLOCK); !rot && n0 < n1; n0 += PART) {   // terms as vectors, sums in the order of the nodes
            const int64_t k = std::min<int64_t>(PART, n1 - n0), i0 = 3 * n0;
            const double *v0 = v + i0, *a0 = a + i0, *f0 = f[0] + i0, *f1 = f[1] + i0, *f2 = f[2] + i0, *f3 = f[3] + i0;
            double p2[3 * PART], w2[3 * PART];
#pragma omp simd
            for (int64_t i = 0; i < 3 * k; i++) {
                const double p = v0[i] + h * a0[i];
                p2[i] = p * p;
                w2[i] = 0.5 * (f0[i] + f1[i] + f2[i] + f3[i]) * (dt * v0[i]);
            }
            for (int64_t n = 0; n < k; n++) {
                wt = wt + w2[3 * n] + w2[3 * n + 1] + w2[3 * n + 2];
                if (mask[n0 + n]) kt += m[n0 + n] * (p2[3 * n] + p2[3 * n + 1] + p2[3 * n + 2]);
            }
        }
        for (int64_t n = b * BLOCK; rot && n < std::min(nn, (b + 1) * BLOCK); n++) {
            double x = 0., y = 0.;
            for (int64_t i = 3 * n; i < 3 * n + 3; i++) {
                const double p = v[i] + h * a[i], q = w[i] + h * wd[i];
                x += p * p;
                y += q * q;
                wt += 0.5 * (f[0][i] + f[1][i] + f[2][i] + f[3][i]) * (dt * v[i]);
                wr_ += 0.5 * (mo[0][i] + mo[1][i] + mo[2][i] + mo[3][i]) * (dt * w[i]);
            }
            if (mask[n]) { kt += m[n] * x; kr += J[n] * y; }
        }
        s[4 * b] = kt; s[4 * b + 1] = kr; s[4 * b + 2] = wt; s[4 * b + 3] = wr_;
    }
    double t[4] = {0., 0., 0., 0.};
    for (int64_t b = 0; b < nb; b++) for (int k = 0; k < 4; k++) t[k] += s[4 * b + k];
    return {0.5 * t[0] + 0.5 * t[1], t[2] + t[3]};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<Pool>(m, "Pool", pybind11::module_local()).def(pybind11::init<>()).def("get", &Pool::get);
    pybind11::class_<Presc>(m, "Presc", pybind11::module_local())
        .def(pybind11::init<std::vector<int64_t>, std::vector<int64_t>, std::vector<double>, std::vector<int64_t>, std::vector<int>>());
    m.def("predict", &predict);
    m.def("advance", &advance);
    m.def("accelerations", &accelerations);
    m.def("overwrite", &overwrite);
    m.def("sums", &sums);
}
