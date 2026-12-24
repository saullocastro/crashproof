r"""Growth of round-off in the holed strip with Johnson-Cook rate hardening.

Two runs of the strip of ``verif/crash/fused/time_shell_fail.py`` (ShellQEPH, 5 points; mm, ms, MPa units of the
script), the second with velocities scaled by 1 + 1e-15, to 0.0185 ms. Printed: the relative difference of the two,
the ratio ``alpha C sigma / (rate E dt_c)`` of the yielded points against the central-difference limit
``(1 - s^2) / (2 s)`` (``s = dt / dt_c``), energies and mean force. See "Rate hardening and round-off" in
``doc/source/explicit_materials.rst``.

    python verif/crash/rate_stability/perturbed_strip.py C fcut increment_factor      (fcut 0: no filter)
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), 'fused'), os.path.dirname(os.path.dirname(os.path.dirname(HERE)))]
import torch, numpy as np
import check_shell_fail as csf, time_shell_fail as tsf
from crashproof.explicit.solver import CrashSolver
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
c, fc, f = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])      # C, fcut (0 none), increment factor
T = 0.0185
S = []
for p in (0, 1):
    m = tsf.coupon(csf.jc(c=c, **({'fcut': fc} if fc else {}))); m.dt_factor *= f; m.T = T
    s = CrashSolver(m); s.v = s.v * (1 + 1e-15 * p); S.append(s)
s, b = S[0], S[0].model.blocks[0]; right = torch.as_tensor(np.nonzero(s.model.X0[:, 0] > 99.99)[0]); F = []
while s.t < T * (1 - 1e-9):
    for q in S: q.step()
    F.append(float(s.rf[right, 0].sum()))
rel = lambda a, d: float((a - d).abs().max() / d.abs().max())
sv = b.sv.reshape(-1, b.sv.shape[-1]); y = sv[:, 0] > 1e-5
dtc = s.dt / s.model.dt_factor; al = min(1., 2 * np.pi * fc * s.dt) if fc else 1.
N = al * c * sv[y, 2] / (sv[y, 1].clamp_min(1e-30) * csf.E * dtc)
lim = (1 - s.model.dt_factor ** 2) / (2 * s.model.dt_factor)
print('C %g fcut %g f %g dt_factor %.3f alpha %.3f | du %.1e dv %.1e | alpha eta/(E dtc): median %.3f p90 %.3f, limit %.3f, share above %.3f | ALLIE %.8g ALLPD %.8g F_mean(last half) %.6g' % (
    c, fc, f, s.model.dt_factor, al, rel(S[1].u, s.u), rel(S[1].v, s.v), N.median(), torch.quantile(N, .9), lim, (N > lim).double().mean(),
    s.E['ALLIE'], s.E['ALLPD'], np.mean(F[len(F) // 2:])))
