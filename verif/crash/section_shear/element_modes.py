r"""Highest frequency of single free shells from the forces of the element, against section_shear.element_frequencies,
and the margin of the time step. Usage: python element_modes.py [number of the section]"""
import math
import sys

import numpy as np
import torch

from crashproof.explicit.composite import LayeredSection, OrthotropicPlaneStress, Ply
from crashproof.explicit.section_shear import element_frequencies
from crashproof.explicit.shell3 import Shell3
from crashproof.explicit.shell4 import Shell4, ShellQEPH
from crashproof.explicit.shell4fi import Shell4FI

KINDS = {'Shell4': (Shell4, dict(rotation_correction='none')), 'ShellQEPH': (ShellQEPH, dict(dn=0., dm=0.)),
         'Shell4FI': (Shell4FI, dict(rotation_correction='none', dn=0.)), 'Shell3': (Shell3, {})}


def iso(E, nu, rho):
    return OrthotropicPlaneStress(E, E, nu, E / (2 * (1 + nu)), rho)


UD = OrthotropicPlaneStress(135e3, 9e3, 0.3, 5e3, 1.6e-9, G13=5e3, G23=3.3e3)
SECTIONS = {
    'aluminium': [(1., 0., iso(70e3, 0.3, 2.7e-9), 5)],
    'aluminium/foam 1-18-1': [(1., 0., iso(70e3, 0.3, 2.7e-9), 3), (18., 0., iso(70., 0.3, 6e-11), 3), (1., 0., iso(70e3, 0.3, 2.7e-9), 3)],
    'aluminium/stiff core 1-18-1': [(1., 0., iso(70e3, 0.3, 2.7e-9), 3), (18., 0., iso(7e3, 0.3, 4e-10), 3), (1., 0., iso(70e3, 0.3, 2.7e-9), 3)],
    'CFRP/honeycomb': [(.25, a, UD, 2) for a in (0., 90., 45., -45.)] + [(10., 0., OrthotropicPlaneStress(1., 1., .1, 1., 5e-11, G13=300., G23=150.), 3)]
    + [(.25, a, UD, 2) for a in (-45., 45., 90., 0.)],
    'quasi-isotropic': [(.25, a, UD, 3) for a in (0., 90., 45., -45., -45., 45., 90., 0.)],
    'unsymmetric 0/90': [(1., 0., UD, 3), (1., 90., UD, 3)],
    'stiff faces, equal G': [(1., 0., OrthotropicPlaneStress(200e3, 200e3, .1, 5e3, 2e-9), 3), (18., 0., OrthotropicPlaneStress(2e3, 2e3, .1, 5e3, 2e-9), 3),
                             (1., 0., OrthotropicPlaneStress(200e3, 200e3, .1, 5e3, 2e-9), 3)],
}
QUAD = {'square': [[0, 0], [1, 0], [1, 1], [0, 1]], 'skewed': [[0, 0], [1.1, .15], [1.25, 1.1], [.1, .8]], 'slender': [[0, 0], [2, 0], [2, 1], [0, 1]]}
TRI = {'square': [[0, 0], [1, 0], [.5, .75 ** .5]], 'skewed': [[0, 0], [1.1, .15], [.2, .8]], 'slender': [[0, 0], [2, 0], [2, 1]]}


class State(object):
    def __init__(self, X):
        z = lambda: torch.zeros(len(X), 3, dtype=torch.float64)
        self.dev, self.dtype, self.nn = torch.device('cpu'), torch.float64, len(X)
        self.X0 = torch.as_tensor(X, dtype=torch.float64)
        self.u, self.v, self.w, self.fint, self.mint = z(), z(), z(), z(), z()


def section(name):
    return LayeredSection([Ply(t, a, m, npt=n) for t, a, m, n in SECTIONS[name]], ref=(1., 0.3, 0.))


def block(kind, name, shape, thickness, factor='section', stretch=1.):
    cls, kw = KINDS[kind]
    P = np.array((TRI if cls is Shell3 else QUAD)[shape], float) * 10.
    X = np.c_[P, np.zeros(len(P))]
    b = cls(np.arange(len(P))[None], thickness, section(name), shear_factor=factor, **kw)
    s = State(X)
    b.setup(s)
    return b, s


def frequency(b, s):
    r"""Highest frequency from the stiffness matrix by unit velocities over a very short increment"""
    dt, n = 1e-12, 6 * s.nn
    K = np.zeros((n, n))
    names = [k for k, x in b.__dict__.items() if isinstance(x, torch.Tensor)]
    start = {k: b.__dict__[k].clone() for k in names}
    for i in range(n):
        for k in names:
            b.__dict__[k] = start[k].clone()
        q = np.zeros((s.nn, 6))
        q[i // 6, i % 6] = 1.
        s.v, s.w = torch.as_tensor(q[:, :3]), torch.as_tensor(q[:, 3:])
        s.u = s.v * dt
        s.fint.zero_(), s.mint.zero_()
        b.forces(s, dt)
        K[:, i] = torch.cat((s.fint, s.mint), 1).abs().reshape(-1) * torch.cat((s.fint, s.mint), 1).sign().reshape(-1) / dt
    for k in names:
        b.__dict__[k] = start[k]
    m, Ir = b.masses(torch.ones(1, dtype=torch.float64))
    d = torch.cat((m[:, None].expand(-1, 3), Ir[:, None].expand(-1, 3)), 1).reshape(-1).numpy() ** -0.5
    K = d[:, None] * K * d
    return math.sqrt(max(np.linalg.eigvals(K).real.max(), 0.)), np.abs(K - K.T).max() / np.abs(K).max()


if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] == '0':
        print('w: from forces; est: closed form over it; dt*w/2 (stable <= 1): with the option, and 5/6; f: factor of the time step')
    worst = {}
    names = list(SECTIONS)
    for name in names if len(sys.argv) < 2 else [names[int(sys.argv[1])]]:
        for kind in KINDS:
            for shape in QUAD:
                for tl in (0.05, 0.5, 1., 2.):
                    b, s = block(kind, name, shape, 10. * tl)
                    w, asym = frequency(b, s)
                    est, wm = (float(x[0]) for x in element_frequencies(b, s.X0[b.c]))
                    r = float(b.stable_dt()[0]) * w / 2.
                    mem = float(b.stable_dt()[0]) * wm / 2.
                    c, q = block(kind, name, shape, 10. * tl, 5. / 6.)
                    r0 = float(c.stable_dt()[0]) * frequency(c, q)[0] / 2.
                    f = 1. if b._dt_f is None else float(b._dt_f[0])
                    k = (name, kind)
                    if k not in worst or r > worst[k][0]:
                        worst[k] = (r, shape, tl, mem, est / w, f, r0, b.kshear, asym)
    for k, x in worst.items():
        print('%-28s %-9s dt*w/2 %.3f (%s, t/L %.2f; membrane %.3f) est/w %.3f f %.3f | 5/6: %.3f | k %.4f asym %.0e' % (k + x))
