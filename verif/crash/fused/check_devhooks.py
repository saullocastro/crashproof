r"""Damping, shaped rigid walls, pretension and sensors in the device-time mode against the default mode.

Every case runs from the start to its end in the two modes and is compared as in ``check_devloads.py``: the number of increments, the
time, the state of the nodes, elements, contacts and hooks, and the energies.

    ~/bin/pyfex verif/crash/fused/check_devhooks.py [--device cpu|cuda] [--graph] [case ...]
    ~/bin/pyfex verif/crash/fused/check_devhooks.py --save out.npz [--device-time] [case ...]     # one mode, to compare two trees

A case is ``structure/hook``.

* Structures: ``bt``, ``hex``, ``rigid`` of ``check_devloads.py`` with a load that grows and falls; ``tube`` (reduced crash tube:
  self-contact, rigid bodies, nodal time step) and ``tied`` (``tied25`` of ``verif/crash/distributed/check_distributed.py``: two contacts, element
  deletion, a rigid body, a tied stiffener, nodal time step); ``joint`` (two plates with a solid bolt and two beams).
* Hooks: ``HOOKS``.
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), 'distributed')]
import check_devloads as cd  # noqa: E402
from crashproof.explicit.beam import Beam  # noqa: E402
from crashproof.explicit.damping import DynamicRelaxation, KineticRelaxation, RayleighDamping, add_damping  # noqa: E402
from crashproof.explicit.fused_contact import fuse_contacts  # noqa: E402
from crashproof.explicit.fused_rigid import fuse_rigid  # noqa: E402
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.hex8r import Hex8R  # noqa: E402
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening  # noqa: E402
from crashproof.explicit.pretension import ElementCut, PretensionSection, SurfaceCut, add_pretension  # noqa: E402
from crashproof.explicit.rigid import RigidPredictor  # noqa: E402
from crashproof.explicit.rwall_shapes import RigidWallCylinder, RigidWallParallelogram, RigidWallSphere  # noqa: E402
from crashproof.explicit.sensors import (AndSensor, ArrestSensor, DistanceSensor, EnergySensor, GatedContact, NotSensor,  # noqa: E402
                                         OrSensor, Sensor, SensorAmplitude, StopCriteria, TimeSensor, VelocitySensor)
from crashproof.explicit.shell4 import Shell4  # noqa: E402
from crashproof.explicit.solid_materials import J2JohnsonCookSolid  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.spring import Spring4, SpringLaw  # noqa: E402

#: end time of a structure
T = {'bt': 2e-4, 'hex': 2e-4, 'rigid': 2e-4, 'tube': 0.02, 'tied': 1.2e-4, 'joint': 3e-4}


def _part(m):
    r"""Every third node"""
    return np.arange(0, len(m.X0), 3)


#: damping hooks of a model ``m`` with the end time ``T``
DAMPING = {
    'mass': lambda m, T: [RayleighDamping(alpha=2. / T)],
    'both': lambda m, T: [RayleighDamping(alpha=np.array([1., 2., 3., 1., 0.5, 2.]) / T, beta=2e-4 * T)],
    'window': lambda m, T: [RayleighDamping(_part(m), alpha=4. / T, beta=1e-3 * T, tstart=0.25 * T, tstop=0.7 * T)],
    'dyrel': lambda m, T: [DynamicRelaxation(0.5 * T)],
    'dyrelwin': lambda m, T: [DynamicRelaxation(0.3 * T, beta=0.8, nodes=_part(m), tstart=0.3 * T, tstop=0.6 * T)],
    'kerel': lambda m, T: [KineticRelaxation()],
    'kerelwin': lambda m, T: [KineticRelaxation(tstart=0.2 * T, tstop=0.8 * T)],
    'damped': lambda m, T: [RayleighDamping(alpha=1. / T, tstop=0.5 * T), DynamicRelaxation(T, nodes=_part(m), tstart=0.4 * T),
                            KineticRelaxation(_part(m), tstart=0.3 * T)]}
#: options of the shaped walls: those of ``check_devloads.py`` without the filters, which only planes apply
OPTIONS = ('slide', 'tied', 'friction', 'moving', 'imposed')
SHAPES = ('cylinder', 'sphere', 'parallelogram')
WALLS = ['%s-%s' % (k, o) for k in SHAPES for o in OPTIONS]
#: pretension of the bolt and the beams of ``joint``: load control, adjustment, locked, without lock, with damping, with relaxation; and of a
#: spring, or of the lower plate cut along a line of nodes, too
PRETENSION = ['force', 'adjust', 'locked', 'free', 'damped', 'kerel', 'spring', 'shell']
HOOKS = list(DAMPING) + WALLS + PRETENSION


def _last(*x):
    return list(x), x[-1]


def _logic(p, q, T, L):
    a, b, c = TimeSensor(0.15 * T), VelocitySensor(p, 2.5e4, tmin=0.01 * T), TimeSensor(0.6 * T, 0.8 * T)
    n = NotSensor(c)
    o = OrSensor(a, b)
    return _last(a, b, c, n, o, AndSensor(o, n))


#: sensors of the structures of ``check_devloads.py``: ``(all sensors in their order, the one that switches the load)``; ``p``: a loaded node,
#: ``q``: a held one, ``L``: their distance
SENSORS = {
    'time': lambda p, q, T, L: _last(TimeSensor(0.2 * T, 0.7 * T)),
    'velocity': lambda p, q, T, L: _last(VelocitySensor(p, 1.05e4, tmin=0.03 * T, tdelay=0.1 * T)),
    'component': lambda p, q, T, L: _last(VelocitySensor(p, -9.5e3, (0., 0., 1.), velocity='half')),
    'distance': lambda p, q, T, L: _last(DistanceSensor(p, q, dmax=1.0001 * L, tdelay=0.05 * T)),
    'energy': lambda p, q, T, L: _last(EnergySensor(iemin=-1e30, kemax=1e30, iemax=5., tmin=0.02 * T)),
    'arrest': lambda p, q, T, L: _last(ArrestSensor(p, tdelay=0.02 * T)),
    'logic': _logic}
#: contacts switched on, off, or in a window of time, and a load or the run with them (structure ``tied``)
GATES = ('gatewin', 'gateoff', 'gateon', 'gateboth')
STOPS = ('stopdt', 'stoperr', 'stopsensor', 'stoplate')


def switched_load(m, how, amp, tip, nd, t):
    r"""The load of ``check_devloads.py`` switched by a sensor, on a structure that also carries one that is not"""
    p, q = int(tip[-1]), int(np.argmin(np.asarray(m.X0)[:, 0]))
    m.monitors, x = SENSORS[how](p, q, t, np.linalg.norm(m.X0[p] - m.X0[q]))
    return lambda: SensorAmplitude(amp(), x, shift=how != 'component', off_value=0. if how != 'time' else 0.1)


def gates(m, hook, t):
    r"""The two contacts of ``tied`` switched by sensors"""
    top = m.rigid[0].master
    if hook == 'gatewin':
        x = [TimeSensor(0.3 * t, 0.6 * t)]
        g = [(1, x[0], True)]
    elif hook == 'gateoff':
        x = [VelocitySensor(top, 8.5e4, below=True)]
        g = [(0, x[0], False)]
    elif hook == 'gateon':
        x = [EnergySensor(iemax=2e3, tmin=0.05 * t, tdelay=0.05 * t)]
        g = [(0, x[0], True)]
    else:
        x = [TimeSensor(0.2 * t), VelocitySensor(top, 8.5e4, below=True)]
        x.append(NotSensor(x[1]))
        g = [(0, x[0], True), (1, x[2], True)]
    m.monitors = x
    for i, y, when in g:
        m.contacts[i] = GatedContact(m.contacts[i], y, when)


def stop(m, hook, t, tip):
    r"""Criteria that end the run before ``T``"""
    x = VelocitySensor(int(tip[-1]), 1.5e4, tdelay=0.1 * t, name='tip')
    m.monitors = dict(stopdt=lambda: [StopCriteria(dt_min=STOP_DT)], stoperr=lambda: [StopCriteria(emax=0.012)],
                      stopsensor=lambda: [x, StopCriteria(sensors=[x])],
                      stoplate=lambda: [TimeSensor(0.55 * t), StopCriteria()])[hook]()
    if hook == 'stoplate':
        m.monitors[1].sensors.append(m.monitors[0])


#: a little below the first increment of the shells: the run ends when they are deformed enough
STOP_DT = 8.83e-7


def joint(t):
    r"""Two plates (compiled shells) held together by a solid bolt between them, cut in the middle, and by two beams, one cut at its
    end; the upper plate is loaded after the lock"""
    n, h = (8, 6), 5.
    i = np.arange((n[0] + 1) * (n[1] + 1)).reshape(n[0] + 1, n[1] + 1)
    P = np.array([[h * p, h * q, 0.] for p in range(n[0] + 1) for q in range(n[1] + 1)])
    c = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    k, gap, nz = len(P), 12., 4
    # the bolt: 2 x 2 x nz solids between the plates, its end faces on nodes of the plates
    f = i[3:6, 2:5]
    mid = [np.arange(9).reshape(3, 3) + 2 * k + 9 * j for j in range(nz - 1)]
    L = [f] + mid + [f + k]
    X = np.vstack([P, P + [0., 0., gap]] + [P[f.reshape(-1)] + [0., 0., gap * j / nz] for j in range(1, nz)])
    sol = np.array([[a[p, q], a[p + 1, q], a[p + 1, q + 1], a[p, q + 1], b[p, q], b[p + 1, q], b[p + 1, q + 1], b[p, q + 1]]
                    for a, b in zip(L[:-1], L[1:]) for p in range(2) for q in range(2)])
    b1, b2 = i[1, 1], i[1, 5]
    jc = lambda s: J2JohnsonCookPlaneStress(cd.E, cd.NU, cd.RHO, JohnsonCookHardening(s, 300., 0.5))
    beam = Beam(np.array([[b1, b1 + k], [b2, b2 + k]]), 12., 11., 11., 22., cd.E, cd.NU, cd.RHO, yaxis=np.tile([0., 1., 0.], (2, 1)))
    solid = Hex8R(sol, J2JohnsonCookSolid(cd.E, cd.NU, cd.RHO, JohnsonCookHardening(400., 300., 0.5)))
    rot = np.zeros(len(X), bool)
    rot[:2 * k] = True
    end = np.r_[i[0], i[-1]]
    m = CrashModel(X0=X, rot=rot, T=t, blocks=[Shell4(c, 1.5, jc(200.)), Shell4(c + k, 1.5, jc(200.)), solid, beam],
                   prescribed=[Prescribed(end, tuple(range(6)))],
                   loads=[Load(i[2:7, 3] + k, 2, 60., Amplitude('table', t=[0.5 * t, 0.8 * t], f=[0., 1.]))])
    return m, mid[1].reshape(-1), beam


def pretension(m, nodes, beam, mode, t):
    r"""Sections in the solid bolt and in the beams, with an amplitude whose operations are the same in both modes"""
    amp = lambda T: cd.ProductSmooth(Amplitude('smooth', T=T))
    kw = dict(force=dict(t_lock=0.4 * t), adjust=dict(t_lock=0.4 * t, mode='adjust'), locked=dict(mode='locked'),
              free=dict()).get(mode, dict(t_lock=0.4 * t))
    q = (lambda F, d: dict(adjust=d, **kw)) if mode == 'adjust' else (lambda F, d: dict(force=F, **kw))
    add_pretension(m, PretensionSection(SurfaceCut(nodes, (0., 0., 1.)), amplitude=amp(0.3 * t), damping_ratio=0.2 * (mode != 'adjust'), **q(4e3, 0.03)),
                   PretensionSection(ElementCut(beam, [0, 1]), amplitude=amp(0.25 * t), damping_ratio=0.1, **q((900., 600.), (0.02, 0.01))))
    if mode == 'spring':
        k = len(m.blocks[0].conn) and int(m.blocks[1].conn.min())             # nodes of a plate
        s = Spring4(np.array([[13, 13 + k], [47, 47 + k]]), 1e-6, SpringLaw(K=3e3, C=0.01))
        m.blocks.append(s)
        add_pretension(m, PretensionSection(ElementCut(s, [1]), amplitude=amp(0.3 * t), alpha=2e4, **q(300., 0.)))
    if mode == 'shell':
        X = np.asarray(m.X0)
        cut = np.nonzero((np.abs(X[:, 0] - 35.) < 0.1) & (np.abs(X[:, 2]) < 0.1))[0]
        add_pretension(m, PretensionSection(SurfaceCut(cut, (1., 0., 0.)), amplitude=amp(0.3 * t), alpha=2e4, **q(800., 0.)))
    if mode == 'damped':
        add_damping(m, RayleighDamping(alpha=8. / t, tstop=0.4 * t))
    if mode == 'kerel':
        add_damping(m, KineticRelaxation(tstop=0.4 * t))


def wall(m, hook):
    r"""A shaped wall under the free half of the structure, which flies onto it; a moving one comes from below"""
    shape, option = hook.split('-')
    X, n, kw = np.asarray(m.X0), len(m.X0), dict(cd.WALLS[option])
    x1, y1, top = X[:, 0].max(), X[:, 1].max(), X[:, 2].min() - (0.2 if m.rot.any() else 0.02)
    if 'v0' in kw:
        kw['node'] = n
    kw['nodes'] = np.arange(n)
    if shape == 'parallelogram':                               # its border is inside the structure
        M = np.array([0.55 * x1, -0.1 * y1, top - 0.02 * x1])
        w = RigidWallParallelogram(M + [x1, 0., 0.02 * x1], M + [0., 0.8 * y1, 0.01], M, **kw)
    elif shape == 'sphere':
        M = np.array([0.8 * x1, 0.4 * y1, top - 9.])
        w = RigidWallSphere(18., M, **kw)
    else:
        M = np.array([0.7 * x1, 0., top - 6.])
        w = RigidWallCylinder(M + [0.05, 1., 0.01], 12., M, **kw)
    if 'node' in kw:
        m.X0, m.v0, m.rot = np.vstack((X, M)), np.vstack((m.v0, np.zeros(3))), np.append(m.rot, False)
    m.walls = [RigidPredictor(m.rigid)] * bool(m.rigid) + [w]


def build(name, scale=1., end=1.):
    r"""Model of a case; ``scale``: factor of the coordinates x and y, ``end``: factor of the end time"""
    kind, hook = name.split('/')
    t = T[kind]
    if kind == 'joint':
        m, cut, beam = joint(t)
        pretension(m, cut, beam, hook, t)
    elif kind == 'tube':
        m = cd.tube(t)
        cd.drive(m, np.array([m.rigid[-1].master]), cd.SIZE[kind], 'force', lambda: cd.AMPS['table'](t))
    elif kind == 'tied':
        import check_distributed as cdist
        m = cdist.tied25()
        m.T = t
    else:
        m, _, tip, nd = cd.structure(kind, T=t)
        amp = lambda: cd.AMPS['table'](t)
        sensor = hook.split('+')[0]
        cd.drive(m, tip, cd.SIZE[kind], 'velocity' if hook.endswith('+motion') else 'force',
                 switched_load(m, sensor, amp, tip, nd, t) if sensor in SENSORS else amp, nd)
        if hook in STOPS:
            stop(m, hook, t, tip)
        m.v0 = m.X0[:, :1] / m.X0[:, 0].max() * [[2e3, 1e3, -1e4]]
    if hook in DAMPING and kind != 'joint':
        add_damping(m, *DAMPING[hook](m, t))
    elif hook in WALLS:
        m.v0[:, 2] *= 2.
        wall(m, hook)
    m.X0 = np.asarray(m.X0) * np.array([scale, scale, 1.])
    m.T = end * m.T
    if kind != 'tube':                                         # (compiled already)
        assert fuse_model(m) == len(m.blocks)
        fuse_contacts(m)
        fuse_rigid(m)
    if hook in GATES:
        gates(m, hook, t)
    return m


CASES = ['%s/%s' % (k, h) for k in ('bt', 'hex', 'rigid') for h in DAMPING]
CASES += ['%s/%s' % (k, h) for k in ('tube', 'tied') for h in ('both', 'dyrelwin', 'kerel', 'damped')]


CASES += ['%s/%s' % (k, w) for k in ('bt', 'hex', 'rigid') for w in WALLS]
CASES += ['joint/%s' % k for k in PRETENSION]
CASES += ['%s/%s' % (k, h) for k in ('bt', 'hex', 'rigid') for h in SENSORS] + ['bt/%s+motion' % h for h in ('time', 'velocity', 'logic')]
CASES += ['tied/%s' % h for h in GATES] + ['bt/%s' % h for h in STOPS]
#: the mass in contact with a moving wall is added in another order (:class:`~crashproof.explicit.rwall.RigidWallPlane`)
MOVING = [c for c in CASES if c.endswith('-moving')]


def state(s):
    r"""State as ``check_devloads.state``, with that of the contacts, rigid bodies and hooks"""
    num = lambda x: x.detach().cpu().numpy().copy() if torch.is_tensor(x) else np.array(x, float)
    out = cd.state(s)
    for i, w in enumerate(s.model.walls):
        out.update({'h%d.%s' % (i, k): num(getattr(w, k)) for k in ('work', 'resets', 'T', 'delta', 'delta_dot', 't_locked') if hasattr(w, k)})
    for i, c in enumerate(getattr(c, 'contact', c) for c in s.model.contacts):
        out.update({'c%d.%s' % (i, k): num(v) for k, v in c.history().items() if np.ndim(v) < 3 and not isinstance(v, str)})
    for i, x in enumerate(s.model.monitors):
        if isinstance(x, Sensor):
            out.update({'m%d.%s' % (i, k): num(getattr(x, k)) for k in ('active', 't_crit', 't_start', 't_act')})
            out['m%d.value' % i] = np.round(num(x.value), 6)   # BLAS products in the default mode
        if isinstance(x, StopCriteria):
            out.update({'m%d.stop' % i: num(x.stop), 'm%d.error' % i: num(x.error), 'm%d.reason' % i: num(list(x.reason.encode()) or 0.)})
    for i, r in enumerate(s.model.rigid):
        out.update({'r%d.%s' % (i, k): num(getattr(r, k)) for k in ('R', 'pi', 'V', 'w', 'F', 'Mc', 'ke', 'fsec', 'msec') if hasattr(r, k)})
    return out


def run(m, **kw):
    s = CrashSolver(m, **kw)
    s.run()
    return s, state(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cases', nargs='*')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--graph', action='store_true', help='CUDA graphs')
    ap.add_argument('--save', help='write the states of one mode')
    ap.add_argument('--device-time', action='store_true', help='with --save: the device-time mode')
    a = ap.parse_args()
    if a.save:
        out = {}
        for c in a.cases or CASES:
            out.update({'%s:%s' % (c, k): v for k, v in run(build(c), device=a.device, device_time=a.device_time)[1].items()})
        np.savez(a.save, **out)
        return
    for c in a.cases or CASES:
        r, x = run(build(c), device=a.device, device_time=False)
        s, y = run(build(c), device=a.device, device_time=True, cuda_graph=a.graph)
        bad, rel = cd.differ(x, y) if r.inc == s.inc else (['inc'], 1.)
        work = [float(w.work) for w in r.model.walls]
        hits = ['%.2e' % np.abs(x['w%d.IN' % i]).max() for i in range(9) if 'w%d.IN' % i in x]
        work += [' impulse'] * bool(hits) + hits
        res = [len(w.resets) for w in r.model.walls if hasattr(w, 'resets')]
        act = ['%s %.2f' % (x.active, x.t_act / r.model.T) for x in r.model.monitors if isinstance(x, Sensor)]
        act += [x.reason for x in r.model.monitors if isinstance(x, StopCriteria)]
        print('%-20s inc %5d %5d  umax %.3e  ALLKE %.3e  work %s%s  %s' % (c, r.inc, s.inc, np.abs(x['u']).max(), x['ALLKE'],
              ' '.join(w if isinstance(w, str) else '%.3e' % w for w in work), ' resets %s' % res if res else ' | '.join([''] + act), 'equal' if not bad
              else 'DIFFER %.1e in %d: %s' % (rel, len(bad), ' '.join(bad[:6]))), flush=True)
        for k in bad if rel > 1e-9 else ():                    # an array of round-off only (a direction without load) can differ by its size
            d, top = np.abs(np.asarray(x[k], float) - np.asarray(y[k], float)).max(), max(np.abs(x[k]).max(), 1e-300)
            if d > 1e-9 * top:
                print('    %-12s largest value %.3e, largest difference %.3e' % (k, top, d), flush=True)


if __name__ == '__main__':
    CrashSolver.compiled_step = False         # the torch loops over the nodes, which the device-time mode repeats bit for bit
    main()
