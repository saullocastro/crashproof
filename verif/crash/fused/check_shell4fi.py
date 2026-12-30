r"""Compiled fully integrated shell (:class:`~crashproof.explicit.fused_shell.FusedShell4FI`) against the torch block.

Cases: the pulled patch of ``check_shell_fail.py`` with every material that the block compiles (elastic, J2 with
Johnson-Cook and tabulated hardening, heating, failure criteria, ductile damage) and every option of
:class:`~crashproof.explicit.shell4fi.Shell4FI`; a square tube crushed between its ends (``--tube``). The runs and
the comparison are those of ``check_shell3_aniso.py``.

    python verif/crash/fused/check_shell4fi.py [names] [--n 300] [--device cuda] [--onestep]
    python verif/crash/fused/check_shell4fi.py --tube 3000 [--device cuda]
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# a copy of the module of its own: its tables are changed below
_s = importlib.util.spec_from_file_location('_check_shell4fi_base', os.path.join(HERE, 'check_shell3_aniso.py'))
c3 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(c3)
csf = c3.csf
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.model import Amplitude, CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening  # noqa: E402
from crashproof.explicit.shell4fi import Shell4FI  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

DTDEL = dict(attr=dict(dt_delete_ratio=0.72))
OPTIONS = {
    'elastic+N3': ('elastic', dict(N=3)), 'jc+N1': ('jc', dict(N=1)), 'jc+N4': ('jc', dict(N=4)), 'jc+N15': ('jc', dict(N=15)),
    'jc+simpson': ('jc', dict(thickness_rule='simpson')), 'jc+simpson11': ('jc', dict(thickness_rule='simpson', N=11)),
    'jc+thick0': ('jc', dict(ithick=False)), 'jc+dn0': ('jc', dict(dn=0.)), 'jc+drill': ('jc', dict(drilling=0.1)),
    'jc+drilln': ('jc', dict(drilling=1., drill_model='nodal')),
    'jc+both': ('jc', dict(inplane_shear='both')), 'jc+full': ('jc', dict(inplane_shear='full')),
    'jc+mean': ('jc', dict(shear_sampling='mean', inplane_shear='both', drilling=0.1)), 'jc+g1': ('jc', dict(gauss_axes='g1')),
    'jc+rot0': ('jc', dict(rotation_correction='none')), 'jc+dtdel': ('jc', DTDEL),
    'jc+dtdel_el': ('jc', dict(attr=dict(dt_delete_ratio=0.75, dt_delete_per_element=True))),
}
c3.CLS['f'] = Shell4FI
c3.STATE = tuple(x for x in c3.STATE if x != 'edmd') + ('Ng', 'Mg', 'Qg', '_Nel', 'edamp', 'taud', 'edrill')
c3.CASES.clear()
CASES = c3.CASES
for _m, _f in list(c3.BASIC.items()) + list(csf.MATS.items()) + list(c3.TENSION.items()):
    CASES['f_' + _m] = ('f', _f, {})
for _m, (_b, _o) in OPTIONS.items():
    CASES['f_' + _m] = ('f', c3.BASIC[_b], _o)
run_pair, one_increment, build = c3.run_pair, c3.one_increment, c3.build


def tube(nside=8, nz=20, a=40., h=100., speed=10., N=5, rate=True):
    r"""Square aluminium tube (mm, ms, kg: GPa, kN), one end fixed, the other one moved towards it; a small wave of
    the walls starts the folds"""
    k, s = np.arange(4 * nside), a / nside
    x = np.clip(np.where(k < nside, k, np.where(k < 2 * nside, nside, np.where(k < 3 * nside, 3 * nside - k, 0))), 0, nside) * s
    y = np.where(k < nside, 0, np.where(k < 2 * nside, k - nside, np.where(k < 3 * nside, nside, 4 * nside - k))) * s
    z = np.arange(nz + 1) * h / nz
    n = 4 * nside
    X = np.array([[xi, yi, zi] for zi in z for xi, yi in zip(x, y)], float)
    wave = 0.3 * np.sin(np.pi * X[:, 2] / 25.) * np.where((X[:, 0] % a == 0.) & (X[:, 1] % a == 0.), 0., 1.)
    side = (X[:, 1] == 0.) | (X[:, 1] == a)
    X[:, 1] += np.where(side, wave * np.sign(X[:, 1] - a / 2), 0.)
    X[:, 0] += np.where(~side, -wave * np.sign(X[:, 0] - a / 2), 0.)
    conn = np.array([[r * n + i, r * n + (i + 1) % n, (r + 1) * n + (i + 1) % n, (r + 1) * n + i]
                     for r in range(nz) for i in range(n)])
    mat = J2JohnsonCookPlaneStress(70., 0.33, 2.7e-6, JohnsonCookHardening(0.2, 0.25, 0.4, c=0.015 if rate else 0., eps_dot0=1e-3))
    b = Shell4FI(conn, 1.5, mat, N=N, ithick=True)
    ramp = Amplitude('table', t=np.array([0., 0.05, 100.]), f=np.array([0., 1., 1.]))
    pres = [Prescribed(np.arange(n), (0, 1, 2, 3, 4, 5)), Prescribed(np.arange(n) + nz * n, (0, 1, 3, 4, 5)),
            Prescribed(np.arange(n) + nz * n, (2,), 'velocity', -speed, ramp)]
    return CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[b], prescribed=pres, T=10., dt_factor=0.9)


def run_tube(n, device='cpu', every=250, isa=None, **kw):
    r"""Tube in torch and compiled: relative differences of the displacements and the energies every ``every``
    increments, the largest plastic strain, the shortening, the times"""
    S, tm = [], [0., 0.]
    for fused in (False, True):
        m = tube(**kw)
        if fused:
            assert fuse_model(m, strict=True) == 1
        S.append(CrashSolver(m, device=device))
    out = []
    for k in range(n):
        for i, s in enumerate(S):
            t0 = time.perf_counter()
            s.step()
            tm[i] += time.perf_counter() - t0
        if (k + 1) % every == 0 or k == n - 1:
            r = lambda a, b: float((a - b).abs().max() / b.abs().max())  # noqa: E731
            a, b = S[1], S[0]
            out.append((k + 1, r(a.u, b.u), abs(a.E['ALLIE'] / b.E['ALLIE'] - 1.), r(a.model.blocks[0].sig, b.model.blocks[0].sig)))
    b = S[1].model.blocks[0]
    return out, float(b.sv[..., 0].max()), float(-S[1].u[:, 2].min()), tm


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('names', nargs='*')
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--onestep', action='store_true')
    ap.add_argument('--tube', type=int, default=0)
    a = ap.parse_args()
    if a.device == 'cuda':
        from crashproof.explicit.determinism import set_deterministic
        set_deterministic(True)
    if a.tube:
        out, ep, dz, tm = run_tube(a.tube, a.device)
        for k, du, de, ds in out:
            print('increment %6d  u %.1e  ALLIE %.1e  sig %.1e' % (k, du, de, ds))
        print('largest plastic strain %.2f, shortening %.1f mm, torch %.1f s, compiled %.1f s' % (ep, dz, tm[0], tm[1]))
        return
    for nm in a.names or sorted(CASES):
        if a.onestep:
            (w, p), k = one_increment(nm, a.n, device=a.device)
            q = max(w, key=w.get)
            print('%-22s one increment: worst %-5s %.1e (torch, v changed by 1e-15: %.1e)' % (nm, q, w[q], max(p.values())), flush=True)
        else:
            d, k, tm, dele = run_pair(nm, a.n, a.device)
            q = max(d, key=d.get)
            print('%-22s %4d increments, worst %-5s %.1e, u %.1e, deleted %d %d' % ((nm, k, q, d[q], d['u']) + dele), flush=True)


if __name__ == '__main__':
    main()
