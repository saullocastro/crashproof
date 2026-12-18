"""A node that enters a Type25 segment sideways at depth (no normal closing motion).

A plate segment (fixed) and a free square of four secondary nodes that slides along x at a constant
height below the contact gap, from outside the plate onto it. The pairs appear at a depth ``d``
with zero normal velocity: a conservative law must not give them energy. Prints the kinetic energy
gain and ALLCT against the energy the contact holds or dissipated, for the torch Type25 and the
fused kernel, with and without ``penetration_jump``.
"""
import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from crashproof.explicit.contact import Surface, Type25  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


class M:
    """Lumped masses without stiffness"""

    def __init__(self, m, dt_elem):
        self.m = np.asarray(m, float)
        self.dt_elem = dt_elem

    def setup(self, s):
        self.dev = s.dev
        self.eint = torch.zeros(1, dtype=torch.float64)

    def masses(self, scale):
        m = torch.as_tensor(self.m, dtype=torch.float64)
        return m, torch.zeros_like(m)

    def stable_dt(self):
        return torch.full((1,), self.dt_elem, dtype=torch.float64)

    def forces(self, s, dt):
        pass


def run(depth=0.02, vx=1.0, fused=False, vis_s=0., **kw):
    m, E, t1, t2 = 0.5, 1e5, 0.2, 0.1
    gap = 0.5 * (t1 + t2)
    Xp = np.array([[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]])
    a, x0, z = 0.1, -1.3, gap - depth
    Xs = np.array([[x0 - a, -a, z], [x0 + a, -a, z], [x0 + a, a, z], [x0 - a, a, z]])
    X = np.vstack([Xp, Xs])
    k0 = 0.5 * E * t1
    dt = 0.02 / math.sqrt(k0 / m)
    plate = Surface(np.array([[0, 1, 2, 3]]), thick=t1, kseg=E * t1)
    sq = Surface(np.array([[4, 5, 6, 7]]), thick=t2, kseg=E * t2)
    ct = Type25(plate, sq, vis_s=vis_s, **kw)
    v = np.zeros((8, 3))
    v[4:, 0] = vx
    model = CrashModel(X0=X, blocks=[M(np.r_[np.ones(4), m * np.ones(4)], dt / 0.9)],
                       contacts=[ct], v0=v, prescribed=[Prescribed(np.arange(4), (0, 1, 2))],
                       T=0.6 / vx)
    if fused:
        from crashproof.explicit.fused_contact import fuse_contacts
        fuse_contacts(model)
    s = CrashSolver(model)
    ke0 = 4 * 0.5 * m * vx ** 2
    c = model.contacts[0]
    while s.t < model.T * (1 - 1e-12):
        s.step()
    vz = float(s.v[4:, 2].mean())
    return dict(ke_gain=float(s.E['ALLKE']) - ke0, ALLCT=float(s.E['ALLCT']), eel=float(c.eelastic),
                edamp=float(c.edamp), vz=vz, z=float((s.X0 + s.u)[4:, 2].mean()), npairs=c.npairs,
                ref=0.5 * k0 * depth ** 2 * 4)


if __name__ == '__main__':
    torch.set_default_dtype(torch.float64)
    for fused in (False, True):
        for pj in (True, False):
            r = run(fused=fused, penetration_jump=pj)
            print('fused %d pjump %d  ' % (fused, pj) + '  '.join('%s %.4g' % kv for kv in r.items()))
