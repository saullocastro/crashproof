r"""Loads, driven motions, pressure, rigid walls and mass scaling in the device-time mode against the default mode.

Every case runs from the start to the end time ``T`` in the two modes. Compared bit for bit: the number of increments, the time,
the state of the nodes and elements, and the energies. The device evaluates a smooth amplitude with another operation than the host
(a product in place of a power, :class:`~crashproof.explicit.device_loads.AmplitudeTable`). With ``product=True`` the host takes
the product too, so that these cases (``ROUND_OFF``) must also be equal bit for bit; ``--power`` keeps the power.

    ~/bin/pyfex verif/crash/fused/check_devloads.py [--device cpu|cuda] [--graph] [case ...]
    ~/bin/pyfex verif/crash/fused/check_devloads.py --save out.npz [case ...]     # default mode only, to compare two trees
    ~/bin/pyfex verif/crash/fused/check_devloads.py --compare a.npz b.npz

A case is ``structure/drive/amplitude``.

* Structures: ``bt`` (Belytschko-Tsay shells, plastic), ``qeph`` (QEPH shells with ply damage), ``hex`` (solids, plastic),
  ``beam`` (elastic beams), ``rigid`` (``bt`` with a rigid body at its end, driven at the master), ``tube`` (reduced crash tube
  with contact, rigid bodies and nodal time step), ``impact`` (plates and a solid block of
  ``verif/crash/distributed/check_distributed.py`` with contact, element deletion, a rigid body and pressure).
* Drives: ``force``, ``moment``, ``velocity``, ``displacement``, ``spin`` (angular velocity), ``rotation``, ``mix`` (several at once,
  overlapping), ``pressure`` (follower pressure, also on segments whose elements are deleted), ``gravity``.
* Amplitudes: ``AMPS``.
* ``structure/wall/variant``: the structure flies onto an inclined rigid wall, pressed by a load (``WALLS``: sliding, tied,
  friction with and without filter, moving with a mass, moving with a constant velocity).
* ``structure/scaled/amplitude``: ``force`` with conventional mass scaling to 1.3 times the time increment.
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from crashproof.explicit.beam import Beam  # noqa: E402
from crashproof.explicit.composite import LayeredSection, Ply  # noqa: E402
from crashproof.explicit.from_abaqus import SmoothStepAmplitude  # noqa: E402
from crashproof.explicit.from_radioss import _Gravity  # noqa: E402
from crashproof.explicit.fused_rigid import fuse_rigid  # noqa: E402
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.hex8r import Hex8R  # noqa: E402
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening  # noqa: E402
from crashproof.explicit.ply_damage import HashinCriterion, PlyDamage  # noqa: E402
from crashproof.explicit.pressure import Pressure  # noqa: E402
from crashproof.explicit.rigid import RigidBody, RigidPredictor  # noqa: E402
from crashproof.explicit.rwall import RigidWallPlane  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ShellQEPH  # noqa: E402
from crashproof.explicit.solid_materials import J2JohnsonCookSolid  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402



class ProductSmooth(Amplitude):
    r"""Smooth steps with the cube as a product, the operations of the device"""

    def __init__(self, amp):
        super().__init__('product')
        self.t, self.f, _ = amp.points()

    def points(self):
        return self.t, self.f, True

    def __call__(self, x):
        t, f = self.t, self.f
        if x <= t[0] or x >= t[-1]:
            return float(f[0] if x <= t[0] else f[-1])
        i = int(np.searchsorted(t, x, side='right')) - 1
        s = (x - t[i]) / (t[i + 1] - t[i])
        return float(f[i] + (f[i + 1] - f[i]) * (s * s * s) * (10. - 15. * s + 6. * s * s))


E, NU, RHO = 70e3, 0.3, 2.7e-9
AMPS = {
    'const': lambda T: Amplitude(),
    'table': lambda T: Amplitude('table', t=[0.1 * T, 0.3 * T, 0.55 * T, 0.8 * T], f=[0.1, 1., -0.4, 0.7]),
    'jump': lambda T: Amplitude('table', t=[0., 0.4 * T, 0.4 * T, 2. * T], f=[0., 1., 0.3, 0.9]),   # a step inside the run
    'smooth': lambda T: Amplitude('smooth', T=0.7 * T),
    'steps': lambda T: SmoothStepAmplitude(t=[0.1 * T, 0.4 * T, 0.8 * T], f=[0., 1., 0.2]),
}
#: size of the drives: force per node, moment per node, velocity, displacement, angular velocity, rotation
SIZE = {'bt': (30., 60., 2e4, 1.5, 3e3, 0.3), 'qeph': (6., 20., 1.5e4, 1.2, 2e3, 0.2), 'hex': (40., 0., 2e4, 1., 0., 0.),
        'beam': (60., 200., 2e4, 1.5, 3e3, 0.3), 'rigid': (300., 600., 2e4, 1.5, 3e3, 0.3),
        'tube': (1e8, 1e8, 20., 0.3, 5., 0.05)}
NODAL = ('u', 'v', 'w', 'th', 'a', 'wdot', 'rf', 'rm', 'fint', 'mint', 'fcont', 'fext', 'mext')
BLOCK = ('sig', 'sv', 'thk', 'off', 'tau', 'eint', 'ehg', 'edis', 'edmd', 'Nres', 'Mres', 'Qres', 'active')


def structure(kind, nx=6, ny=4, T=2e-4):
    r"""``(model, nodes of the clamp, nodes of the free end, number of dofs per node)``; 5 mm elements, clamped at x = 0"""
    h = 5.
    if kind == 'hex':
        nz, g = 2, lambda i, j, k: (i * (ny + 1) + j) * 3 + k
        X = np.array([[h * i, h * j, h * k] for i in range(nx + 1) for j in range(ny + 1) for k in range(nz + 1)])
        c = np.array([[g(i, j, k), g(i + 1, j, k), g(i + 1, j + 1, k), g(i, j + 1, k), g(i, j, k + 1), g(i + 1, j, k + 1),
                       g(i + 1, j + 1, k + 1), g(i, j + 1, k + 1)] for i in range(nx) for j in range(ny) for k in range(nz)])
        b = Hex8R(c, J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(200., 300., 0.5)))
    elif kind == 'beam':
        X = np.array([[h * i, 0.3 * np.sin(i), 0.] for i in range(nx + 1)])
        c = np.stack((np.arange(nx), np.arange(1, nx + 1)), 1)
        b = Beam(c, 4., 2., 3., 4., E, NU, RHO, yaxis=np.tile([0., 1., 0.], (nx, 1)))
    else:
        i = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
        X = np.array([[h * p, h * q, 0.1 * np.sin(p + 2. * q)] for p in range(nx + 1) for q in range(ny + 1)])
        c = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
        if kind == 'qeph':
            m = PlyDamage(135e3, 9e3, 0.3, 5e3, 1.6e-9, HashinCriterion(2200., 1200., 60., 150., 80., 75.), (12., 10., 0.6, 1.2))
            b = ShellQEPH(c, 1., LayeredSection([Ply(0.25, a, m) for a in (0., 90., 90., 0.)]))
        else:
            b = Shell4(c, 1., J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(200., 300., 0.5, c=0.02, eps_dot0=1.)))
    x, nd = X[:, 0], 3 if kind == 'hex' else 6
    clamp, tip = np.nonzero(x < 0.1)[0], np.nonzero(x > x.max() - 0.1)[0]
    m = CrashModel(X0=X, rot=np.full(len(X), nd == 6), blocks=[b], T=T, prescribed=[Prescribed(clamp, tuple(range(nd)))])
    if kind == 'rigid':
        m.X0 = np.vstack((X, X[tip].mean(0) + [4., 0., 1.]))
        m.rot = np.append(m.rot, True)
        m.rigid = [RigidBody(len(X), tip, mass=2e-6, J=(1e-4, 2e-4, 3e-4, 0., 0., 0.))]
        tip = np.array([len(X)])
    return m, clamp, tip, nd


def drive(m, tip, sizes, how, amp, nd=6, grow=0.1):
    r"""Add the loads or prescribed motions ``how`` with the amplitudes ``amp()`` to the free end; the values grow by the
    fraction ``grow`` from node to node"""
    F, M, V, U, W, R = sizes
    f = 1. + grow * np.arange(len(tip))                          # another value at every node
    if how in ('force', 'mix'):
        m.loads += [Load(tip, 2, F * f, amp()), Load(tip, 0, 4. * F, amp())]
    if how in ('moment', 'mix') and nd == 6:
        m.loads.append(Load(tip, 4, M * f, amp()))
    if how == 'velocity':
        m.prescribed.append(Prescribed(tip, (0, 2), 'velocity', np.stack((0.3 * V * f, V * f), 1), amp()))
    if how == 'displacement':
        m.prescribed.append(Prescribed(tip, (2,), 'displacement', U * f[:, None], amp()))
    if how == 'spin':
        m.prescribed.append(Prescribed(tip, (4,), 'velocity', W, amp()))
    if how == 'rotation':
        m.prescribed.append(Prescribed(tip, (4, 3), 'displacement', [R, 0.2 * R], amp()))
    if how == 'mix':
        # two loads on the same dofs, a load on a driven dof, and motions that the later ones overwrite
        a = tip[:1]
        m.loads += [Load(tip, 2, -0.3 * F, amp()), Load(tip[-2:], 2, [F, 0.5 * F][-len(tip):], Amplitude())]
        m.prescribed += [Prescribed(a, (1, 2), 'velocity', V, amp()), Prescribed(a, (2,), 'displacement', U, amp()),
                         Prescribed(a, (1,))]


def pressure(m, kind, amp):
    r"""Follower pressure on all segments (solids: the top face), another value at every segment, and one on two triangles;
    the segments of the ply panel leave with their elements"""
    b = m.blocks[0]
    c = np.asarray(b.conn)
    segs = c[1::2, 4:] if kind == 'hex' else c
    e = np.arange(len(segs))
    P = {'bt': 8., 'qeph': 6., 'hex': 60., 'rigid': 8.}[kind]
    m.loads += [Pressure(segs, P * (1. + 0.05 * e), amp(), elements=[(b, e, e)] if kind == 'qeph' else None, idel=1),
                Load(segs[-1, :2], 0, 20., amp()), Pressure(segs[:2, [0, 1, 2, 2]], -0.5 * P, amp())]


def gravity(m, amp):
    r"""Gravity of a deck (``/GRAV``) on all nodes; the weight of a rigid body acts at its master"""
    g = _Gravity(np.arange(len(m.X0)), 2, -3e8, amp(), m.rigid)
    m.blocks.append(g)
    m.loads.append(g)


#: options of the walls; the last two move
WALLS = {'slide': dict(), 'tied': dict(slide=1), 'friction': dict(slide=2, fric=0.3), 'filter1': dict(slide=2, fric=0.3, ifq=1, ffac=0.4),
         'filter2': dict(slide=2, fric=0.3, ifq=2, ffac=20.), 'filter3': dict(slide=2, fric=0.3, ifq=3, ffac=5e5),
         'moving': dict(slide=2, fric=0.2, mass=2e-5, v0=(0., 0., 1e4)), 'imposed': dict(mass=0., v0=(500., 0., 1e4))}


def wall(m, tip, F, variant):
    r"""An inclined wall 0.3 mm (solids: 0.05 mm) under the structure, whose free end moves to it and along it"""
    X, n = m.X0, len(m.X0)
    x, shell = X[:, :1] / X[:, 0].max(), m.rot.any()
    m.v0, M, up = x * [[3e3, 1e3, -2e4]], np.array([0., 0., X[:, 2].min() - (0.3 if shell else 0.05)]), np.array([0.02, 0.01, 1.] if shell else [0.001, 0., 1.])
    m.loads += [Load(tip, 2, -F), Load(tip, 1, 0.3 * F, AMPS['table'](m.T))]
    kw = dict(WALLS[variant])
    if 'v0' in kw:
        m.X0, m.v0, m.rot = np.vstack((X, M)), np.vstack((m.v0, np.zeros(3))), np.append(m.rot, False)
        kw['node'] = n
    m.walls = [RigidPredictor(m.rigid)] * bool(m.rigid) + [RigidWallPlane(M + up, M, nodes=np.arange(n), **kw)]


def tube(T=0.02):
    r"""The reduced crash tube of ``tests/test_fused_rigid.py``, pushed by a load on its moving body"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), 'tests'))
    from test_fused_rigid import _tube
    return _tube(T=T)


def impact(amp):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'crash', 'distributed'))
    import check_distributed as cdist
    return cdist._fuse(cdist.press25(amp), True)


def build(name, T=2e-4, product=False, **kw):
    kind, how, amp = name.split('/')
    T = {'tube': 0.02, 'impact': 1.5e-4}.get(kind, T)
    a = lambda: ProductSmooth(AMPS[amp](T)) if product and amp in ('smooth', 'steps') else AMPS[amp](T)
    if kind == 'impact':
        m = impact(a)
        m.T = T
        return m
    if kind == 'tube':
        m = tube(T)
        drive(m, np.array([m.rigid[-1].master]), SIZE[kind], how, a)
        return m
    m, _, tip, nd = structure(kind, T=T, **kw)
    if how == 'pressure':
        pressure(m, kind, a)
    elif how == 'gravity':
        gravity(m, a)
    elif how == 'wall':
        wall(m, tip, SIZE[kind][0], amp)
    elif how == 'scaled':
        drive(m, tip, SIZE[kind], 'force', a, nd)
        m.dt_min_target = 1.3 * float(CrashSolver(structure(kind, T=T, **kw)[0]).dt)
    else:
        drive(m, tip, SIZE[kind], how, a, nd)
    assert fuse_model(m) == 1 + (how == 'gravity')
    if m.rigid:
        fuse_rigid(m)
    return m


CASES = ['%s/%s/%s' % (k, h, a) for k in ('bt', 'qeph', 'hex', 'beam', 'rigid') for h in ('force', 'moment', 'velocity',
         'displacement', 'spin', 'rotation', 'mix') for a in AMPS if not (k == 'hex' and h in ('moment', 'spin', 'rotation'))]
CASES += ['tube/%s/%s' % (h, a) for h, a in (('force', 'table'), ('velocity', 'smooth'), ('displacement', 'smooth'))]
CASES += ['impact/pressure/table', 'impact/pressure/smooth']
CASES += ['%s/scaled/%s' % (k, a) for k in ('bt', 'qeph', 'hex', 'beam', 'rigid') for a in ('table', 'steps')]
CASES += ['%s/wall/%s' % (k, w) for k in ('bt', 'hex', 'rigid') for w in WALLS] + ['qeph/wall/friction', 'beam/wall/friction']
CASES += ['%s/pressure/%s' % (k, a) for k in ('bt', 'qeph', 'hex', 'rigid') for a in ('const', 'table', 'smooth')]
CASES += ['%s/gravity/%s' % (k, a) for k in ('bt', 'hex', 'beam', 'rigid') for a in ('const', 'table')]
#: the mass in contact is added in another order (:class:`~crashproof.explicit.rwall.RigidWallPlane`)
MOVING = [c for c in CASES if c.endswith('/wall/moving')]
ROUND_OFF = [c for c in CASES if c.split('/')[2] in ('smooth', 'steps')]


def run(m, **kw):
    r"""Run to ``m.T``; the solver and its state as numpy arrays"""
    s = CrashSolver(m, **kw)
    s.run()
    return s, state(s)


def state(s):
    out = {k: getattr(s, k) for k in NODAL}
    for i, b in enumerate(s.model.blocks):
        out.update({'%d.%s' % (i, k): getattr(b, k) for k in BLOCK if torch.is_tensor(getattr(b, k, None))})
    out = {k: v.detach().cpu().numpy().copy() for k, v in out.items()}
    for i, w in enumerate(x for x in s.model.loads if isinstance(x, Pressure)):
        out.update({'p%d.%s' % (i, k): np.array(v) for k, v in w.history().items()})
    for i, w in enumerate(x for x in s.model.walls if hasattr(x, 'history')):
        out.update({'w%d.%s' % (i, k): np.array(v) for k, v in w.history().items()})
    out.update({k: np.array(float(v)) for k, v in s.E.items()}, t=np.array(s.t), dt_prev=np.array(s.dt_prev), inc=np.array(s.inc))
    return out


def differ(x, y):
    r"""``(names that differ in any bit, largest difference relative to the largest value of the field)``"""
    bad = [k for k in x if not np.array_equal(x[k], y[k], equal_nan=True)]
    rel = [float(np.abs(np.asarray(x[k], float) - np.asarray(y[k], float)).max() / max(np.abs(x[k]).max(), 1e-300)) for k in bad]
    return bad, max(rel, default=0.)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cases', nargs='*')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--graph', action='store_true', help='CUDA graphs')
    ap.add_argument('--power', action='store_true', help='smooth amplitudes of the default mode as they are')
    ap.add_argument('--save', help='write the states of the default mode')
    ap.add_argument('--compare', nargs=2, help='compare two such files bit for bit')
    a = ap.parse_args()
    if a.compare:
        x, y = [np.load(f) for f in a.compare]
        bad = [k for k in x.files if k not in y.files or not np.array_equal(x[k], y[k], equal_nan=True)]
        print('%d arrays of %d cases, %d differ or are missing %s' % (len(x.files), len({k.split(':')[0] for k in x.files}), len(bad), bad[:5]))
        return
    if a.save:
        out = {}
        for c in a.cases or CASES:
            out.update({'%s:%s' % (c, k): v for k, v in run(build(c), device=a.device, device_time=False)[1].items()})
        np.savez(a.save, **out)
        return
    for c in a.cases or CASES:
        r, x = run(build(c, product=not a.power), device=a.device, device_time=False)
        s, y = run(build(c), device=a.device, device_time=True, cuda_graph=a.graph)
        bad, rel = differ(x, y)
        um = np.abs(x['u']).max()
        print('%-28s inc %5d %5d  umax %.3e du/umax %.1e ALLWK %.4e  %s' % (c, r.inc, s.inc, um, np.abs(x['u'] - y['u']).max()
              / max(um, 1e-300), x['ALLWK'], 'equal' if not bad
              else 'DIFFER %.1e in %d: %s' % (rel, len(bad), ' '.join(bad[:6]))), flush=True)


if __name__ == '__main__':
    CrashSolver.compiled_step = False         # the torch loops over the nodes, which the device-time mode repeats bit for bit
    main()
