r"""Share of RBE2 elements in an increment: a plate of 412 x 412 shells with 30 rigid elements of 200 nodes, a mass of 100 kg on each

    python bench_rbe2.py [--threads 1] [--shell s4|s4r] [--elements 412] [--seats 30] [--steps 50]

RBE2 has no compiled version; shells, loop over the nodes and time step are compiled. The same model without the elements runs first.
"""
import argparse

import numpy as np
import torch
from bench import measure

from crashproof.explicit.fused_rigid import fuse_rigid
from crashproof.explicit.fused_shell import fuse_model
from crashproof.explicit.model import CrashModel
from crashproof.explicit.plane_stress import ElasticPlaneStress
from crashproof.explicit.rbe import RBE2
from crashproof.explicit.shell4 import Shell4
from crashproof.explicit.shell4fi import Shell4FI
from crashproof.explicit.solver import CrashSolver


def model(n, seats, shell, per=200, a=10.):
    r"""Plate of ``n`` x ``n`` shells (mm, kg, ms) with ``seats`` RBE2, each on the ``per`` nodes next to its mass"""
    g = np.arange(n + 1)
    x, y = (q.ravel() for q in np.meshgrid(a * g, a * g, indexing='ij'))
    X = np.stack([x, y, 0. * x], 1)
    i, j = (q.ravel() for q in np.meshgrid(g[:-1], g[:-1], indexing='ij'))
    e, k, nn = i * (n + 1) + j, int(np.ceil(np.sqrt(max(seats, 1)))), len(X)
    conn = np.stack([e, e + n + 1, e + n + 2, e + 1], 1)
    C = np.array([(a * n * (p % k + .5) / k, a * n * (p // k + .5) / k, 300.) for p in range(seats)]).reshape(-1, 3)
    R = [RBE2(nn + p, np.sort(np.argsort(np.hypot(x - c[0], y - c[1]), kind='stable')[:per])) for p, c in enumerate(C)]
    M = ElasticPlaneStress(70., .3, 2.7e-6)
    b = Shell4FI(conn, 2., M, N=5, kinematics='s4', drill_model='nodal', rotary='scaled', dn=0.) if shell == 's4' else Shell4(conn, 2., M, N=5)
    X = np.concatenate([X, C])
    v, mass = np.zeros((len(X), 3)), np.zeros(len(X))
    v[nn:, 2], mass[nn:] = -5., 100.
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[b], rigid=R, v0=v, added_mass=mass, T=1e9, dt_factor=.9)
    fuse_model(m, lines=False)
    fuse_rigid(m)
    return m


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--shell', default='s4', choices=('s4', 's4r'))
    p.add_argument('--elements', type=int, default=412)
    p.add_argument('--seats', type=int, default=30)
    p.add_argument('--steps', type=int, default=50)
    A = p.parse_args()
    torch.set_num_threads(A.threads)
    for seats in (0, A.seats):
        s = CrashSolver(model(A.elements, seats, A.shell))
        for _ in range(5):
            s.step()
        r = measure(s, A.steps)
        rigid = r.get('RBE3', 0.)                               # the name that measure() gives to all rigid elements
        print('%d shells, %d RBE2, %d threads: increment %.1f ms, RBE2 %.1f ms (%.0f %%)' % (A.elements ** 2, seats, A.threads, r['increment'], rigid, 100. * rigid / r['increment']))
