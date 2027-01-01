r"""Time of seats on couplings in an increment

Each seat is a mass of 100 kg on a ``CARTESIAN`` connector whose first node is the reference node of a distributing coupling of 200 to 400
nodes of a flat plate of S4 shells (mm, kg, ms: GPa, kN). The time of each part of the increment is measured with wrapped methods.

    python bench.py [--elements 200] [--seats 30] [--threads 1] [--torch] [--device cpu] [--device-time] [--graph] [--steps 100]
"""
import argparse
import time
from collections import defaultdict

import numpy as np
import torch

from crashproof.explicit.connector import Connectors
from crashproof.explicit.fused_line import fuse_lines
from crashproof.explicit.fused_rigid import fuse_rigid
from crashproof.explicit.fused_shell import fuse_model
from crashproof.explicit.joint_sum import JointSum
from crashproof.explicit.model import CrashModel
from crashproof.explicit.plane_stress import ElasticPlaneStress
from crashproof.explicit.rbe import RBE3
from crashproof.explicit.shell4fi import Shell4FI
from crashproof.explicit.solver import CrashSolver


def seats_model(n=200, seats=30, fused=True, a=10., T=1e9):
    r"""Plate of ``n`` x ``n`` shells of the side ``a`` with ``seats`` seats of 100 kg, 300 mm above it

    Parameters
    ----------
    n, seats : int
        Elements along each side, number of seats.
    fused : bool
        Compiled couplings and connectors.
    a : float
        Side of an element, mm.
    T : float
        End time, ms.

    Returns
    -------
    CrashModel
    """
    g = np.arange(n + 1)
    x, y = np.meshgrid(a * g, a * g, indexing='ij')
    X = np.stack([x.ravel(), y.ravel(), 0. * x.ravel()], 1)
    i, j = (q.ravel() for q in np.meshgrid(g[:-1], g[:-1], indexing='ij'))
    e = i * (n + 1) + j
    conn = np.stack([e, e + n + 1, e + n + 2, e + 1], 1)
    k, nn = int(np.ceil(np.sqrt(seats))), len(X)
    rng, R = np.random.default_rng(1), []
    centre = [(a * n * (p % k + .5) / k, a * n * (p // k + .5) / k) for p in range(seats)]
    for p, c in enumerate(centre):
        m = int(rng.integers(200, 401))
        near = np.argsort(np.hypot(X[:, 0] - c[0], X[:, 1] - c[1]), kind='stable')[:m]
        R.append(RBE3(nn + p, [(1., np.sort(near))], name='seat %d' % p))
    ref = np.array([[*c, 300.] for c in centre]).reshape(-1, 3)
    X = np.concatenate([X, ref, ref])
    pair = nn + np.stack([np.arange(seats), seats + np.arange(seats)], 1)
    B = [Shell4FI(conn, 2., ElasticPlaneStress(70., .3, 2.7e-6), N=5, kinematics='s4', drill_model='nodal', rotary='scaled', dn=0.)]
    if seats:
        B.append(Connectors(pair, k=(.3,) * 3, c=(.01,) * 3))
    v = np.zeros((len(X), 3))
    v[:, 2] = -5.
    v[:nn, 2] = 0.
    mass = np.zeros(len(X))
    mass[nn + seats:] = 100.
    m = CrashModel(X0=X, rot=np.arange(len(X)) < nn, blocks=B, rigid=R, v0=v, added_mass=mass, T=T, dt_factor=.9)
    fuse_model(m, lines=False)
    if fused:
        fuse_lines(m)
        fuse_rigid(m)
    return m


def measure(s, steps, best=5):
    r"""Milliseconds per increment by part: the smallest mean of ``best`` groups of increments

    Parameters
    ----------
    s : CrashSolver
        The solver, after its first increments.
    steps, best : int
        Number of increments and of groups.

    Returns
    -------
    dict
        Part to milliseconds; ``increment`` is the whole.
    """
    T, sync = defaultdict(float), torch.cuda.synchronize if s.dev.type == 'cuda' else lambda: None

    def wrap(o, name, key):
        f = getattr(o, name, None)
        if f is None:
            return

        def timed(*q, **kw):
            sync()
            t = time.perf_counter()
            r = f(*q, **kw)
            sync()
            T[key] += time.perf_counter() - t
            return r
        setattr(o, name, timed)
    if s.__dict__.get('_graph') is None:                        # a replayed increment has no parts
        for b in s.model.blocks:
            key = type(b).__name__.replace('Fused', '')
            for q, what in (('forces', 'forces'), ('forces_dev', 'forces'), ('stable_dt_current', 'step'), ('joint_part', 'step')):
                wrap(b, q, key + ' ' + what)
        for r in s.model.rigid:
            for q in ('update_velocity', 'update_acceleration', 'reactions'):
                wrap(r, q, 'RBE3')
    out = []
    for _ in range(best):
        T.clear()
        sync()
        t = time.perf_counter()
        for _ in range(steps // best):
            s.step()
        sync()
        T['increment'] = time.perf_counter() - t
        out.append({k: 1e3 * x / (steps // best) for k, x in T.items()})
    return {k: min(q[k] for q in out) for k in out[0]}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--elements', type=int, default=200, help='along each side of the plate')
    p.add_argument('--seats', type=int, default=30)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--device', default='cpu')
    p.add_argument('--torch', action='store_true', help='couplings and connectors in torch')
    p.add_argument('--device-time', action='store_true')
    p.add_argument('--graph', action='store_true')
    A = p.parse_args()
    torch.set_num_threads(A.threads)
    s = CrashSolver(seats_model(A.elements, A.seats, not A.torch), device=A.device, device_time=A.device_time or None, cuda_graph=A.graph)
    for _ in range(5):
        s.step()
    r = measure(s, A.steps)
    print('%d shells, %d seats, %s, %d threads, device time %s' % (A.elements ** 2, A.seats, A.device, A.threads, s.device_time))
    for k, x in sorted(r.items(), key=lambda q: -q[1]):
        print('%-24s %8.3f ms' % (k, x))
    if A.seats and 'RBE3' in r:
        q = sum(x for k, x in r.items() if k == 'RBE3' or k.startswith('Connectors'))
        print('seats %.3f ms, %.2f %% of the rest' % (q, 100. * q / (r['increment'] - q)))
