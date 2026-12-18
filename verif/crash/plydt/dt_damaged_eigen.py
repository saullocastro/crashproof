r"""Stability check of the time step on the damaged moduli (``set_dt_damaged``) on single elements.

One four-node shell (Shell4 or ShellQEPH, torch) of the [0/45/-45/90]s laminate of the composite
tube (PlyDamage plies, 0.125 mm each, ply constants of ``make_composite_tube.py``; ply 0 along
x, the crushing direction of the tube, 90 along y, the hoop direction) in a damage state
injected at the points:

* ``intact``: no damage;
* ``crushed``: the state of the shells that controlled the time-step collapse of the tube
  (``logs/diag_gpu_2049124.txt``): 0 and +-45 plies failed in fibre compression with matrix
  compression damage 1, 90 plies with matrix compression damage 1, hoop fibres intact; total
  strain -0.5 along x (compressive selection of the modes);
* ``matrix``: all plies with matrix damage 1 (tension and compression), fibres intact;
* ``all``: 0 and +-45 plies failed (fibre compression) with full matrix damage, 90 plies with
  full matrix damage (only the hoop fibres stiff);

on the geometries ``square`` (1 x 1 mm), ``W0.1`` and ``W0.01`` (squashed along x to 0.1 and
0.01 mm, as the crushed rows of the tube).

The tangent stiffness of the element (24 dofs, translations and rotations, all of its terms:
membrane, bending, transverse shear, hourglass control, QEPH stabilisation) is measured by
finite differences of :meth:`forces` from the frozen state, with the damping part separated by
two increments (`f/h = K + c/\Delta t`); with the lumped masses and rotary inertias of the
element the exact stable increment of the element alone is `\Delta t_{ex} = 2/\omega_{max}`.
Printed: the default time step `L_c/c`, the time step with the option and both divided by
`\Delta t_{ex}` (stable when below 1; the solver multiplies by 0.9).

    python verif/crash/plydt/dt_damaged_eigen.py
"""
import copy
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)

from crashproof.explicit.composite import LayeredSection, Ply, rotate_strain  # noqa: E402
from crashproof.explicit.model import CrashModel  # noqa: E402
from crashproof.explicit.ply_damage import SV, HashinCriterion, PlyDamage  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ShellQEPH, set_dt_damaged  # noqa: E402
from crashproof.explicit.shell4fi import Shell4FI  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

PLY = dict(E1=120000., E2=8000., nu12=0.3, G12=4500., rho=1.55e-3, G13=4500., G23=3000.)
ANGLES = (0., 45., -45., 90., 90., -45., 45., 0.)
LAYUPS = {'qi': ANGLES, 'ud0': (0.,) * 8, 'ud90': (90.,) * 8, 'pm45': (45., -45.) * 4, 'cross': (0., 90.) * 4}

STATES = {
    'intact': lambda a: ((0., 0., 0., 0.), 0.),
    'crushed': lambda a: ((0., 1., 0., 1.), 1.) if a != 90. else ((0., 0., 0., 1.), 0.),
    'matrix': lambda a: ((0., 0., 1., 1.), 0.),
    'all': lambda a: ((0., 1., 1., 1.), 1.) if a != 90. else ((0., 0., 1., 1.), 0.),
}


def model(cls, W, floor, angles=ANGLES):
    cr = HashinCriterion(2000., 1200., 50., 200., 80.)
    mat = PlyDamage(PLY['E1'], PLY['E2'], PLY['nu12'], PLY['G12'], PLY['rho'], cr, (80., 60., 0.5, 1.5),
                    G13=PLY['G13'], G23=PLY['G23'])
    sec = LayeredSection([Ply(0.125, a, mat) for a in angles])
    X = np.array([[0., 0., 0.], [W, 0., 0.], [W, 1., 0.], [0., 1., 0.]])
    blk = cls(np.array([[0, 1, 2, 3]]), 1.0, sec, N=sec.N)
    m = CrashModel(X0=X, rot=np.ones(4, bool), blocks=[blk], T=1.)
    set_dt_damaged(m, floor=floor)
    return m, blk


def inject(blk, state):
    for k, a in enumerate(blk._angles_deg):
        dv, failed = STATES[state](a)
        x = blk.sv[0, ..., k, :]
        x[..., SV['dv']] = torch.tensor(dv, dtype=x.dtype)
        x[..., SV['d']] = torch.tensor(dv, dtype=x.dtype)
        x[..., SV['f']] = (torch.tensor(dv) > 0).to(x.dtype)     # initiated where damaged
        x[..., SV['failed']] = failed
        th = torch.tensor([math.radians(a)], dtype=x.dtype)
        e = rotate_strain(torch.tensor([[-0.5 if state != 'intact' else 0., 0., 0.]], dtype=x.dtype),
                          torch.cos(th), torch.sin(th))
        x[..., SV['eps']] = e[0]


def forces(blk, s, dof, h, dt):
    r"""Nodal forces and moments (24,) after one increment from the frozen state with the dof
    ``dof`` moved by ``h`` (velocity h/dt)"""
    b = copy.deepcopy(blk)
    u0 = s.u.clone()
    s.v.zero_()
    s.w.zero_()
    s.fint.zero_()
    s.mint.zero_()
    if dof is not None:
        n, i = divmod(dof, 6)
        if i < 3:
            s.u[n, i] += h
            s.v[n, i] = h / dt
        else:
            s.w[n, i - 3] = h / dt
    b.forces(s, dt)
    f = torch.cat((s.fint, s.mint), 1).reshape(-1).clone()
    s.u.copy_(u0)
    return f


def exact_dt(blk, s, dt1, dt2, h=1e-9):
    F = []
    for dt in (dt1, dt2):
        f0 = forces(blk, s, None, 0., dt)
        F.append(torch.stack([(forces(blk, s, j, h, dt) - f0) / h for j in range(24)], 1))
    K = (dt1 * F[0] - dt2 * F[1]) / (dt1 - dt2)
    K = 0.5 * (K + K.T)
    m = torch.cat((s.mass[:, None].expand(-1, 3), s.Ir[:, None].expand(-1, 3)), 1).reshape(-1)
    sc = 1. / m.sqrt()
    lam = torch.linalg.eigvalsh(sc[:, None] * K * sc[None, :])
    if not float(lam[-1]) > 0:
        return math.inf, 0.
    return 2. / math.sqrt(float(lam[-1])), float(lam[0] / lam[-1])


def main():
    torch.set_default_dtype(torch.float64)
    print('%-9s %-8s %-6s %10s %10s %10s %7s %7s %9s' % ('element', 'state', 'geom', 'dt_ex', 'dt_def', 'dt_opt',
                                                       'def/ex', 'opt/ex', 'lmin/lmax'))
    lay = os.environ.get('LAYUPS', 'qi').split(',')
    cls_list = [c for c in (Shell4, ShellQEPH, Shell4FI) if c.__name__ in os.environ.get('ELEMS', 'Shell4,ShellQEPH,Shell4FI').split(',')]
    for ln in lay:
      for cls in cls_list:
        for state in STATES:
            for W, gname in ((1., 'square'), (0.1, 'W0.1'), (0.01, 'W0.01')):
                m, blk = model(cls, W, 0.01, LAYUPS[ln])
                blk._angles_deg = LAYUPS[ln]
                s = CrashSolver(m)
                inject(blk, state)
                xe = (s.X0 + s.u)[blk.c]
                d_def = float(blk.stable_dt_of(xe)[0])
                d_opt = float(blk._dt_now(xe)[0])
                d_ex, lr = exact_dt(blk, s, d_def, 2. * d_def)
                a11 = blk.material.E / (1. - blk.material.nu ** 2)
                print('%-9s %-8s %-6s %10.3e %10.3e %10.3e %7.3f %7.3f %9.1e  %-5s A11/l0 %.3f r_needed %.3f' % (
                    cls.__name__, state, gname, d_ex, d_def, d_opt, d_def / d_ex, d_opt / d_ex, lr, ln,
                    a11 / blk._l0n(xe) if hasattr(blk, '_l0n') else 0., (d_def / d_ex) ** 2), flush=True)


if __name__ == '__main__':
    main()
