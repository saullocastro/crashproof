r"""Small models made to break the increment of the assembled mesh (set_global_step)

    python attack.py [PATTERN] [--every 200] [--looks 25]

Each case runs with the steps of the elements and with that of the mesh. Printed: increments, the largest error of the energy balance over the energy in the model
(kinetic at the start, or internal), the largest eigenvalue of `M^{-1}A` at the increment before the safety factor (up to 1 the elements are stable without it), internal and kinetic energy at the end.
A case has the mark ``FAILED`` if the energy error is above 1 % and twice that of the element steps, or the internal energy differs by more than 2 %.
"""
import argparse
import os
import sys
import tempfile
import time
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import crush  # noqa: E402
from crashproof.explicit.from_abaqus import model_from_abaqus  # noqa: E402
from crashproof.explicit.fused_contact import fuse_contacts  # noqa: E402
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.global_step import set_global_step  # noqa: E402
from crashproof.explicit.hex8r import ElasticSolid  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.step_bound import set_step_bound  # noqa: E402


def faster(f, T=1.):
    def g(m):
        m.v0 = np.asarray(m.v0) * f
        for p in m.prescribed:
            p.value = np.asarray(p.value) * f if np.ndim(p.value) else p.value * f
        m.T *= T
    return g


def spin(w):
    r"""Both bodies turn about the vertical axis of their own, w rad/ms, nothing held"""
    def g(m):
        X = np.asarray(m.X0)
        v = np.array(m.v0)
        for b, s in zip(m.blocks, (1., -1.)):
            n = np.unique(b.conn)
            r = X[n] - X[n].mean(0)
            v[n, 0] -= s * w * r[:, 1]
            v[n, 1] += s * w * r[:, 0]
        m.v0 = v
        m.prescribed.clear()
    return g


def elastic(m):
    for b in m.blocks:
        b.material = ElasticSolid(73., .33, 2.78e-6)


def viscous(m):
    for b in m.blocks:
        b.b_lin, b.b_quad = .3, 3.


def layers(m):
    r"""One layer in four a tenth as thick: the worst elements lie among coarse ones"""
    X = np.array(m.X0)
    z = np.unique(np.round(X[:, 2], 6))
    d = np.diff(z)
    d[2::4] *= .1
    X[:, 2] = np.interp(X[:, 2], z, np.r_[0., np.cumsum(d)])
    m.X0 = X


def slivers(m):
    r"""Nodes inside the bodies moved at random by up to 30 % of an element"""
    X = np.array(m.X0)
    c = m.blocks[0].conn
    h = np.ptp(X[c[:, :8]], axis=1).min()
    n, k = np.unique(np.concatenate([b.conn.ravel() for b in m.blocks]), return_counts=True)
    inner = n[k == 8]
    X[inner] += .3 * h * np.random.default_rng(1).uniform(-1., 1., (len(inner), 3))
    m.X0 = X


def soft(m):
    r"""The lower body 100 times softer than the upper one"""
    b = m.blocks[0]
    b.material = ElasticSolid(.73, .33, 2.78e-6)


def factor(f):
    def g(m):
        m.dt_factor = f
    return g


CASES = {
    'crushed tube': ('tube', .5, ()), 'crushed tube, factor 1': ('tube', .5, (factor(1.),)), 'crushed tube, 100 m/s': ('tube', .5, (faster(4., .25),)),
    'crushed tube, layers': ('tube', .5, (layers,)),
    'ten nodes': ('tet10', .5, ()), 'ten nodes, factor 1': ('tet10', .5, (factor(1.),)), 'ten nodes, 100 m/s': ('tet10', .5, (faster(4., .25),)),
    'impact': ('impact', .5, ()), 'impact, factor 1': ('impact', .5, (factor(1.),)), 'impact, 450 m/s': ('impact', .5, (faster(3., .6),)), 'impact, elastic': ('impact', .5, (elastic,)),
    'impact, elastic, factor 1': ('impact', .5, (elastic, factor(1.))), 'impact, thin layers': ('impact', .5, (layers,)), 'impact, slivers': ('impact', .5, (slivers,)),
    'impact, bulk viscosity x5': ('impact', .5, (viscous,)), 'impact, turning': ('impact', .5, (spin(8.),)), 'impact on a soft block': ('impact', .5, (soft,)),
    'plate': ('plate', .5, ()), 'plate, factor 1': ('plate', .5, (factor(1.),)), 'plate, 500 m/s': ('plate', .5, (faster(2., .6),)), 'plate, thin layers': ('plate', .5, (layers,)),
}


def solve(case, step, every, looks, tmp):
    name, scale, change = CASES[case]
    m = model_from_abaqus(crush.write(tmp, name, scale))
    for f in change:
        f(m)
    if step == 'global':
        set_global_step(m, every=every)
    else:
        set_step_bound(m, 'standard')
    fuse_model(m)
    fuse_contacts(m)
    s = CrashSolver(m)
    e0 = float(.5 * (s.mass[:, None] * s.v ** 2).sum())
    top, err, look, t0 = 0., 0., 0, time.perf_counter()
    while s.t < m.T * (1. - 1e-9):
        s.step()
        if s.inc % 20 == 0:
            e = s.E
            err = max(err, abs(e['ALLKE'] + e['ALLIE'] + e['ALLCT'] - e['ALLWK'] - e0) / max(e0, e['ALLIE']))
            if not err < 1.:
                break
        if step == 'global' and s.t >= look * m.T / looks:
            s.next_dt()
            top, look = max(top, crush.eigenvalue(s)), look + 1
    return s.inc, err, top, float(s.E['ALLIE']), float(s.E['ALLKE']), time.perf_counter() - t0


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('pattern', nargs='?', default='')
    p.add_argument('--every', type=int, default=200)
    p.add_argument('--looks', type=int, default=25)
    a = p.parse_args()
    warnings.simplefilter('ignore')
    tmp = tempfile.mkdtemp(prefix='attack_')
    print('%-28s %15s %19s %8s %17s %17s' % ('', 'increments', 'energy error', 'eig max', 'internal, J', 'kinetic, J'))
    for case in CASES:
        if a.pattern in case:
            x, y = (solve(case, k, a.every, a.looks, tmp) for k in ('element', 'global'))
            bad = not y[1] < max(.01, 2. * x[1]) or abs(y[3] / x[3] - 1.) > .02
            print('%-28s %7d %7d  %9.1e %9.1e %8.3f %8.5g %8.5g %8.5g %8.5g%s' % (case, x[0], y[0], x[1], y[1], y[2], x[3], y[3], x[4], y[4], '   FAILED' if bad else ''), flush=True)
