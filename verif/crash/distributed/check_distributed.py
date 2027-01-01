r"""Domain decomposition (:mod:`crashproof.explicit.distributed`) against one process.

Each case runs in one process (:class:`~crashproof.explicit.solver.CrashSolver`) and with ``--nprocs``
processes (:class:`~crashproof.explicit.distributed.DistributedSolver`), both with ``--threads`` threads;
compared are the nodal fields every 50 increments, all element states at the end, the time increments and the
energies. Printed: number of arrays that differ in any bit and the largest relative difference.

    ~/bin/pyfex verif/crash/distributed/check_distributed.py [--nprocs 2 4] [--device cpu|cuda]
        [--backend gloo|nccl] [--threads 1] [case ...]

Cases (``CASES``): ``<model>/<torch|fused|dev>``, ``dev`` the compiled blocks in the device-time mode.

* ``mixed``: a hexahedral base (J2, clamped), a Shell4 wall and a ShellQEPH flange sharing its nodes, irregular
  mesh, initial velocities, added masses, a load, a prescribed velocity and displacement, plastic flow and
  element deletion;
* ``fixed``: the same with clamped supports only;
* ``scaled``: ``mixed`` with conventional mass scaling;
* ``ply``: a layered PlyDamage plate (Shell4) with damage, and time-step deletion with a ratio;
* ``shells``: Shell3, Shell4FI and Shell4 sheets that share edges; ``shells_s4``: the same with the kinematics of the S4 of Abaqus;
* ``solids``: TShell8, Penta6 and Tet4 boxes (not connected to each other);
* ``hooks``: ``mixed`` with clamped supports, two rigid bodies and three rigid walls (fixed and moving planes with
  friction, a sphere); ``planes``: the same without the sphere, and a prescribed displacement of a body;
* ``tet10``: a Tet10M box;
* ``ties``: ``mixed`` with clamped supports, two plates tied to its wall and flange (one with rupture), a penalty tie with
  rupture, an RBE2, an RBE3, and a rigid body;
* ``tiesdt``: ``ties`` with tied plates of ShellQEPH and the nodal time step (``dt_nodal='interface'``);
* ``bars``: two sheets joined by trusses and integrated beams, with plastic flow and failure;
* ``quads``: two sheets joined by quadratic beams (failure, released ends, rate term, a curved row);
* ``contact7``, ``contact11``, ``contact24``, ``contact25``: crossing plates and a solid block that hit each other, with
  friction and element deletion; Type7 has a second interface without friction, Type24 a tied stiffener, Type25 is a
  self-contact with edges and the nodal time step, with a rigid body;
* ``layers``: two plates bonded by a cohesive contact with its layer contact, two solid layers with Cohesive8;
* ``links``: plates connected by springs (with and without mass), beams and fasteners;
* ``sensors``: ``contact7`` with sensors on nodes, on the energy of a block and of the model, combined, that switch the contacts, a load
  and a prescribed motion, and a stop criterion;
* ``damped``: ``ties`` with Rayleigh damping of all nodes and dynamic relaxation of some; ``dampfree``: ``mixed`` with Rayleigh
  damping, without shared nodes; ``dampscaled``: the same with conventional mass scaling; ``kerel``: ``ties`` with kinetic relaxation;
* ``pressure``: ``contact7`` with follower pressure on the plates (segments that leave with their elements) and a load;
  ``pressfree``: pressure on the wall and flange of ``mixed``, without contacts;
* ``ams``: ``mixed`` with a rigid body and selective mass scaling of all blocks; ``amspart``: ``contact25`` with that of its plates only;
* ``pretension``: ``links`` and a bar of solids, with pretension of a beam, a fastener and the bar, locked during the run;
* ``tetnodal``: Tet4 boxes with average nodal pressure, two blocks with common nodes.

* ``tied25``: ``contact25`` with a tied stiffener, a second interface and a rigid body with fixed rotations;
* ``damped25``, ``kerel25``: ``tied25`` with the damping of ``damped`` and ``kerel``;
* ``bolted``: two plates held by a solid bolt and two beams, with pretension of these, locked during the run, and damping until then;
* ``press25``: ``contact25`` with follower pressure on the plates (segments that leave with their elements) and a load on the rigid body.

``all`` in place of ``fused``: also contacts, rigid bodies and ties compiled. ``alldev``: the same with the device-time mode in the
decomposed run, ``graph``: with CUDA graphs too (``--backend nccl``); the one-process run has the time increment on the host.
"""
import argparse
import os
import sys
import tempfile
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from crashproof.explicit.c3d10m import C3D10M, add_internal_nodes  # noqa: E402
from crashproof.explicit.ams import AMS  # noqa: E402
from crashproof.explicit.beam import Beam  # noqa: E402
from crashproof.explicit.beam_sections import abaqus_section  # noqa: E402
from crashproof.explicit.cohesive import BilinearTractionSeparation, Cohesive8  # noqa: E402
from crashproof.explicit.cohesive_contact import CohesiveContact  # noqa: E402
from crashproof.explicit.composite import LayeredSection, OrthotropicPlaneStress, Ply  # noqa: E402
from crashproof.explicit.contact import Surface, Type7, Type25  # noqa: E402
from crashproof.explicit.contact_extra import Lines, Type11, Type24  # noqa: E402
from crashproof.explicit.damping import DynamicRelaxation, KineticRelaxation, RayleighDamping, add_damping  # noqa: E402
from crashproof.explicit.fastener import FastenerLaw, Fasteners  # noqa: E402
from crashproof.explicit.fibre_beam import FibreBeam  # noqa: E402
from crashproof.explicit.hex8r import ElasticSolid, Hex8R  # noqa: E402
from crashproof.explicit.line_viscosity import set_line_viscosity  # noqa: E402
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import ElasticPlaneStress, J2JohnsonCookPlaneStress, JohnsonCookHardening  # noqa: E402
from crashproof.explicit.ply_damage import HashinCriterion, PlyDamage  # noqa: E402
from crashproof.explicit.pressure import Pressure  # noqa: E402
from crashproof.explicit.pretension import (ElementCut, FastenerCut, PretensionSection, SurfaceCut,  # noqa: E402
                                            add_pretension)
from crashproof.explicit.quadratic_beam import QuadraticBeam  # noqa: E402
from crashproof.explicit.rbe import RBE2, RBE3  # noqa: E402
from crashproof.explicit.rigid import RigidBody, RigidPredictor  # noqa: E402
from crashproof.explicit.rwall import RigidWallPlane  # noqa: E402
from crashproof.explicit.rwall_shapes import RigidWallSphere  # noqa: E402
from crashproof.explicit.sensors import (AndSensor, ArrestSensor, DistanceSensor, EnergySensor, GatedContact,  # noqa: E402
                                         NotSensor, OrSensor, SensorAmplitude, StopCriteria, TimeSensor, VelocitySensor)
from crashproof.explicit.shell3 import Shell3  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ShellQEPH, set_dt_delete  # noqa: E402
from crashproof.explicit.shell4fi import Shell4FI  # noqa: E402
from crashproof.explicit.solid_materials import J2JohnsonCookSolid  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.spring import Spring4, Spring13, SpringLaw  # noqa: E402
from crashproof.explicit.tetpenta import Penta6, Tet4, Tet10M, box_mesh  # noqa: E402
from crashproof.explicit.tied import TiedType2, TieRupture  # noqa: E402
from crashproof.explicit.tied_rupture import TiedType2Rupture  # noqa: E402
from crashproof.explicit.truss import Truss  # noqa: E402
from crashproof.explicit.tshell import TShell8  # noqa: E402

E, NU, RHO = 210000., 0.3, 7.85e-9
NODAL = ('u', 'v', 'a', 'w', 'wdot', 'th', 'rf', 'rm', 'fint', 'mint')
ELEM = ('sig', 'sig_loc', 'sv', 'thk', 'eint', 'ehg', 'edis', 'edmd', 'active', 'off', 'hgs', 'hgf', 'tau', 'V',
        'F', 'M', 'sigf', 'svf', 'alive', 'area_now')
EVERY = 50


def _grid(nx, ny):
    g = lambda i, j: j * (nx + 1) + i
    return np.array([[g(i, j), g(i + 1, j), g(i + 1, j + 1), g(i, j + 1)] for j in range(ny) for i in range(nx)])


def mixed(loads=True, dt_target=0.):
    rng = np.random.default_rng(5)
    nx, ny, nz, h = 10, 6, 3, 5.
    g = lambda i, j, k: k * (nx + 1) * (ny + 1) + j * (nx + 1) + i
    X = [[h * i, h * j, h * k] for k in range(nz + 1) for j in range(ny + 1) for i in range(nx + 1)]
    hexa = np.array([[g(i, j, k), g(i + 1, j, k), g(i + 1, j + 1, k), g(i, j + 1, k),
                      g(i, j, k + 1), g(i + 1, j, k + 1), g(i + 1, j + 1, k + 1), g(i, j + 1, k + 1)]
                     for k in range(nz) for j in range(ny) for i in range(nx)])
    # wall on the middle line of the top face, its first row of nodes those of the base
    nw, n0 = 8, len(X)
    w = lambda i, k: g(i, ny // 2, nz) if k == 0 else n0 + (k - 1) * (nx + 1) + i
    X += [[h * i, h * (ny // 2), h * (nz + k)] for k in range(1, nw + 1) for i in range(nx + 1)]
    wall = np.array([[w(i, k), w(i + 1, k), w(i + 1, k + 1), w(i, k + 1)] for k in range(nw) for i in range(nx)])
    # flange on the top edge of the wall
    nf, n1 = 4, len(X)
    f = lambda i, j: w(i, nw) if j == 0 else n1 + (j - 1) * (nx + 1) + i
    X += [[h * i, h * (ny // 2 + j), h * (nz + nw)] for j in range(1, nf + 1) for i in range(nx + 1)]
    flange = np.array([[f(i, j), f(i + 1, j), f(i + 1, j + 1), f(i, j + 1)] for j in range(nf) for i in range(nx)])
    X = np.array(X, float)
    nn = len(X)
    X += 0.08 * h * rng.uniform(-1, 1, X.shape)
    rot = np.zeros(nn, bool)
    rot[np.unique(np.concatenate((wall, flange)))] = True
    jc = lambda e: JohnsonCookHardening(250., 400., 0.4, eps_max=e)
    shell = J2JohnsonCookPlaneStress(E, NU, RHO, jc(0.12))
    blocks = [Hex8R(hexa, J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(40., 400., 0.4)), hourglass='physical'),
              Shell4(wall, 1. + 0.2 * rng.uniform(size=len(wall)), shell, N=3), ShellQEPH(flange, 1.5, shell, N=5)]
    v0, w0 = np.zeros((nn, 3)), np.zeros((nn, 3))
    v0[n0:, 2] = -6e4
    v0[n0:] += 2e3 * rng.uniform(-1, 1, (nn - n0, 3))
    w0[rot] = 50. * rng.uniform(-1, 1, (int(rot.sum()), 3))
    T = 1e-3
    pr, lo, am = [Prescribed(np.arange((nx + 1) * (ny + 1)), (0, 1, 2))], [], None
    if loads:
        tip = np.array([f(i, nf) for i in range(nx + 1)])
        edge = np.array([w(0, k) for k in range(1, nw)])
        pr += [Prescribed(tip, (2, 3), 'velocity', np.stack((np.full(nx + 1, -6e4), rng.uniform(size=nx + 1)), 1)),
               Prescribed(edge, (0,), 'displacement', 2., Amplitude('smooth', T=T))]
        lo = [Load(np.array([w(i, 4) for i in range(nx + 1)]), 1, 50. * rng.uniform(size=nx + 1),
                   Amplitude('table', [0., T], [0., 1.])), Load(tip, 4, 20.)]
        am = np.zeros(nn)
        am[tip] = 1e-6
    return CrashModel(X0=X, rot=rot, blocks=blocks, prescribed=pr, loads=lo, added_mass=am, v0=v0, w0=w0, T=T,
                      dt_min_target=dt_target)


def hooks():
    r"""The mixed model with a rigid body on the free edge of the flange (master without elements, centre of mass),
    one with a moving master on the side of the wall, a rough plane under the flange, a heavy moving plane and a sphere"""
    m = mixed(False)
    X, n = m.X0, len(m.X0)
    tip, top = np.arange(n - 11, n), X[:, 2].max()
    side = np.array([4 * 77 + (k - 1) * 11 for k in range(3, 7)])          # wall nodes at x = 0
    flange = np.arange(n - 4 * 11, n - 11)
    m.X0 = np.vstack((X, X[tip].mean(0) + [0., 4., 1.], X[side].mean(0) + [-6., 0., 0.], [25., X[:, 1].max() + 4.5, top]))
    for k in ('v0', 'w0'):
        setattr(m, k, np.vstack((getattr(m, k), np.zeros((3, 3)))))
    m.v0[n] = [0., 0., -6e4]
    m.w0[n] = [300., 0., 20.]
    m.rot = np.r_[m.rot, False, True, False]
    m.prescribed.append(Prescribed([n + 1], (0, 3, 5), 'velocity', np.array([[-2e4, 200., 0.]])))
    m.loads.append(Load(np.array([n]), 0, 80.))
    m.rigid = [RigidBody(n, tip, mass=2e-6, J=(1e-4, 2e-4, 3e-4, 0., 0., 0.)),
               RigidBody(n + 1, side, mass=1e-6, J=(1e-5,) * 3 + (0.,) * 3, icog=3)]
    z = top - 5.
    m.walls = [RigidPredictor(m.rigid),
               RigidWallPlane((25., 0., z + 1.), (25., 0., z), nodes=np.append(flange, n), d_search=3., exclude=tip,
                              slide=2, fric=0.2),
               RigidWallPlane(m.X0[n + 2] - [0., 1., 0.], nodes=np.append(flange, n), node=n + 2, slide=2, fric=0.3,
                              mass=2e-4, v0=(0., -4e4, 0.)),
               RigidWallSphere(22., (25., 20., top - 14.), nodes=flange)]
    return m


def planes():
    m = hooks()
    m.walls = m.walls[:3]
    m.prescribed.append(Prescribed([len(m.X0) - 2], (1,), 'displacement', 0.5, Amplitude('smooth', T=2e-4)))
    return m


def ply():
    rng = np.random.default_rng(6)
    n, h = 16, 5.
    X = np.array([[h * i, h * j, 0.] for j in range(n + 1) for i in range(n + 1)])
    X[:, :2] += 0.05 * h * rng.uniform(-1, 1, (len(X), 2))
    X[:, 2] += 0.02 * h * rng.uniform(-1, 1, len(X))
    m = PlyDamage(135000., 9000., 0.3, 5000., 1.6e-9, HashinCriterion(2200., 1200., 60., 150., 80.),
                  (12., 10., 0.6, 1.2), failure='fibre+matrix')
    sec = LayeredSection([Ply(0.25, a, m) for a in (0., 45., -45., 90.)])
    r = np.hypot(X[:, 0] - h * n / 2, X[:, 1] - h * n / 2)
    v0 = np.zeros_like(X)
    v0[r < 12., 2] = -1.2e5
    edge = np.nonzero((X[:, 0] < 0.4 * h) | (X[:, 0] > h * (n - 0.4)))[0]
    M = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[Shell4(_grid(n, n), 1., sec)], v0=v0, T=1e-3,
                   prescribed=[Prescribed(edge, (0, 1, 2, 3, 4, 5))])
    set_dt_delete(M, ratio=0.999)
    return M


def sandwich(factor='section', scale=1., speed=1e5, damage=True):
    r"""Sandwich plate hit in the middle: faces with ply damage, foam core (``ElasticPlaneStress``), stiffness of the section
    in transverse shear, thick elements of the three compiled shells in which the bending mode governs the time step"""
    rng = np.random.default_rng(8)
    n, h = 16, 4. * scale
    X = np.array([[h * i, h * j, 0.] for j in range(n + 1) for i in range(n + 1)])
    X[:, :2] += 0.08 * h * rng.uniform(-1, 1, (len(X), 2))
    m = PlyDamage(135000., 9000., 0.3, 5000., 1.6e-9, HashinCriterion(2200., 1200., 60., 150., 80.),
                  (12., 10., 0.6, 1.2), failure='fibre+matrix') if damage else OrthotropicPlaneStress(135000., 9000., 0.3, 5000., 1.6e-9)
    foam = ElasticPlaneStress(200., 0.3, 1e-10)
    sec = lambda: LayeredSection([Ply(0.25, 0., m), Ply(0.25, 15., m), Ply(7., 0., foam, 2), Ply(0.25, 15., m), Ply(0.25, 0., m)], ref=(1., 0.3, 0.))
    c = _grid(n, n)
    third = np.arange(len(c)) % n // 6
    q = c[third == 2]
    blocks = [Shell4(c[third == 0], 8., sec(), shear_factor=factor), ShellQEPH(c[third == 1], 8., sec(), shear_factor=factor),
              Shell3(np.concatenate((q[:, [0, 1, 2]], q[:, [0, 2, 3]])), 8., sec(), shear_factor=factor)]
    r = np.hypot(X[:, 0] - h * n / 2, X[:, 1] - h * n / 2)
    v0 = np.zeros_like(X)
    v0[r < 2.4 * h, 2] = -speed
    edge = np.nonzero((X[:, 0] < 0.4 * h) | (X[:, 0] > h * (n - 0.4)))[0]
    return CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=blocks, v0=v0, T=1e-3, prescribed=[Prescribed(edge, (0, 1, 2, 3, 4, 5))])


def shells(**kw):
    rng = np.random.default_rng(7)
    nx, ny, h = 12, 9, 4.
    X = np.array([[h * i, h * j, 0.] for j in range(ny + 1) for i in range(nx + 1)])
    X += 0.06 * h * rng.uniform(-1, 1, X.shape)
    c = _grid(nx, ny)
    a, b, d = np.split(c, 3)
    tri = np.concatenate((a[:, [0, 1, 2]], a[:, [0, 2, 3]]))
    m = J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(250., 400., 0.4))
    v0 = np.zeros_like(X)
    v0[:, 2] = 4e4 * np.sin(np.pi * X[:, 0] / (h * nx)) * np.sin(np.pi * X[:, 1] / (h * ny))
    edge = np.nonzero(X[:, 1] < 0.4 * h)[0]
    return CrashModel(X0=X, rot=np.ones(len(X), bool), v0=v0, T=1e-3, prescribed=[Prescribed(edge, (0, 1, 2, 3))],
                      blocks=[Shell3(tri, 1., m, N=3), Shell4FI(b, 1., m, N=3, **kw), Shell4(d, 1.2, m, N=3)])


def shells_s4():
    return shells(kinematics='s4', drilling=1., drill_model='nodal', rotary='scaled')


def solids(kinds=('hex', 'penta6', 'tet4')):
    X, blocks, off, v0 = [], [], 0, []
    J = J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(250., 400., 0.4))
    rng = np.random.default_rng(8)
    g = lambda i, j, k: k * 28 + j * 7 + i
    hx = np.array([[g(i, j, k), g(i + 1, j, k), g(i + 1, j + 1, k), g(i, j + 1, k), g(i, j, k + 1), g(i + 1, j, k + 1),
                    g(i + 1, j + 1, k + 1), g(i, j + 1, k + 1)] for k in range(2) for j in range(3) for i in range(6)])
    Xh = np.array([[2. * i, 2. * j, 1. * k] for k in range(3) for j in range(4) for i in range(7)])
    make = {'hex': TShell8, 'penta6': Penta6, 'tet4': Tet4, 'tet10': Tet10M}
    for q, kd in enumerate(kinds):
        x, c = (Xh, hx) if kd == 'hex' else box_mesh(6, 3, 2, (12., 6., 4.), kd)
        X.append(x + (0.03 * rng.uniform(-1, 1, x.shape) if kd != 'tet10' else 0.) + np.array([0., 10. * q, 0.]))
        v = np.zeros_like(x)
        v[:, 2] = -3e4 * (x[:, 0] / 12.) ** 2
        v0.append(v)
        blocks.append(make[kd](np.asarray(c) + off, J, **({'N': 3} if kd == 'hex' else {})))
        off += len(x)
    X = np.vstack(X)
    return CrashModel(X0=X, blocks=blocks, v0=np.vstack(v0), T=1e-3,
                      prescribed=[Prescribed(np.nonzero(X[:, 0] < 0.2)[0], (0, 1, 2))])


def abaqus_solids():
    r"""The solids of Abaqus decks: C3D10M with its internal nodes, and bricks with the three hourglass controls of C3D8R"""
    J = J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(250., 400., 0.4))
    x, c = box_mesh(6, 3, 2, (12., 6., 4.), 'tet10')
    X, blocks, off = [x], [C3D10M(np.asarray(c), J)], len(x)
    for q, h in enumerate(('abaqus', 'abaqus_stiffness', 'enhanced')):
        x, c = _hexes(7, 3, 2, 2., np.array([0., 10. * (q + 1), 0.]))[:2]
        X.append(x)
        blocks.append(Hex8R(c + off, J, hourglass=h, stress_update='jaumann', bulk_viscosity=(.06, 1.2), bv_form='abaqus'))
        off += len(x)
    X, _ = add_internal_nodes(blocks, np.vstack(X))
    v = np.zeros_like(X)
    v[:, 2] = -3e4 * (X[:, 0] / 12.) ** 2
    return CrashModel(X0=X, blocks=blocks, v0=v, T=1e-3, prescribed=[Prescribed(np.nonzero(X[:, 0] < 0.2)[0], (0, 1, 2))])


def _plate(nx, ny, h, x0, angle=0., seed=1, noise=0.05):
    rng = np.random.default_rng(seed)
    X = np.array([[h * (i - nx / 2), h * (j - ny / 2), 0.] for j in range(ny + 1) for i in range(nx + 1)])
    X[:, :2] += noise * h * rng.uniform(-1, 1, (len(X), 2))
    c, s_ = np.cos(angle), np.sin(angle)
    return X @ np.array([[c, s_, 0.], [-s_, c, 0.], [0., 0., 1.]]) + np.asarray(x0, float)


def _hexes(nx, ny, nz, h, x0):
    g = lambda i, j, k: (k * (ny + 1) + j) * (nx + 1) + i
    X = np.array([[h * i, h * j, h * k] for k in range(nz + 1) for j in range(ny + 1) for i in range(nx + 1)]) + x0
    c = np.array([[g(i, j, k), g(i + 1, j, k), g(i + 1, j + 1, k), g(i, j + 1, k), g(i, j, k + 1), g(i + 1, j, k + 1),
                   g(i + 1, j + 1, k + 1), g(i, j + 1, k + 1)] for k in range(nz) for j in range(ny) for i in range(nx)])
    bot = np.array([[g(i, j, 0), g(i, j + 1, 0), g(i + 1, j + 1, 0), g(i + 1, j, 0)] for j in range(ny) for i in range(nx)])
    el = np.array([j * nx + i for j in range(ny) for i in range(nx)])
    return X, c, bot, el


def _impact():
    r"""A clamped plate, a plate turned by 25 degrees flying onto it and a solid block flying onto that one"""
    jc = lambda e: JohnsonCookHardening(250., 400., 0.4, eps_max=e)
    nA, nB = (14, 8), (9, 7)
    XA, XB = _plate(*nA, 5., (0., 0., 0.), 0., 1), _plate(*nB, 5., (3., 2., 1.6), 0.44, 2)
    XC, cC, bot, el = _hexes(4, 3, 2, 5., np.array([-9., -7., 3.]))
    a, b = len(XA), len(XA) + len(XB)
    X = np.vstack((XA, XB, XC))
    rot = np.arange(len(X)) < b
    v0 = np.zeros_like(X)
    v0[a:b, 2], v0[b:, 2] = -3e4, -9e4
    v0[a:b, 0] = 1e4
    A = Shell4(_grid(*nA), 1., J2JohnsonCookPlaneStress(E, NU, RHO, jc(0.06)), N=3)
    B = ShellQEPH(_grid(*nB) + a, 1.2, J2JohnsonCookPlaneStress(E, NU, RHO, jc(0.3)), N=3)
    C = Hex8R(cC + b, J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(250., 400., 0.4)), hourglass='physical')
    edge = np.nonzero(np.abs(XA[:, 0]) > 5. * (nA[0] / 2 - 0.3))[0]
    m = CrashModel(X0=X, rot=rot, blocks=[A, B, C], v0=v0, T=1e-3, prescribed=[Prescribed(edge, (0, 1, 2, 3, 4, 5))])
    al = lambda bl: [(bl, np.arange(bl.ne), np.arange(bl.ne))]
    S = Surface
    sA = S(A.conn, 1., E * 1., 'A', al(A))
    sB = S(B.conn, 1.2, E * 1.2, 'B', al(B))
    sC = S(bot + b, 0., E / (3 * (1 - 2 * NU)) * 25. ** 2 / 125., 'C', [(C, el, np.arange(len(el)))])
    return m, sA, sB, sC


def contact7():
    m, sA, sB, sC = _impact()
    m.contacts = [Type7(np.unique(sB.segs_np), sA, secondary_surface=sB, igap=1, fric=0.2, iform=2, idel=1, inacti=5),
                  Type7(np.unique(sC.segs_np), sB, ks=E, igap=0, gap_min=1., idel=1)]
    return m


def contact11():
    m, sA, sB, sC = _impact()
    lA, lB = (Lines.from_shell_edges(s.segs_np, s.thick_np, E) for s in (sA, sB))
    m.contacts = [Type11(lB, lA, gap_min=1.1, fric=0.2, iform=2, inacti=1),
                  Type7(np.unique(sC.segs_np), sB, ks=E, igap=0, gap_min=1., idel=1)]
    return m


def contact24():
    m, sA, sB, sC = _impact()
    m.contacts = [Type24(sA, sB, iedge=1, fric=0.2, idel=1), Type24(sB, sC, fric=0.1, idel=1)]
    # a stiffener under the first plate, tied to it
    n, k = len(m.X0), (6, 3)
    Xs = _plate(*k, 4., (4., 3., -1.1), 0.2, 3)
    m.X0 = np.vstack((m.X0, Xs))
    m.v0, m.rot = np.vstack((m.v0, 0. * Xs)), np.r_[m.rot, np.ones(len(Xs), bool)]
    m.blocks.append(Shell4(_grid(*k) + n, 1.2, J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(250., 400., 0.4)), N=3))
    m.rigid = [TiedType2(np.arange(n, n + len(Xs)), sA.segs_np, spotflag=5, dsearch=2.)]
    return m


def contact25():
    m, sA, sB, sC = _impact()
    el = sA.elements + [(b, e, s + sA.ns) for b, e, s in sB.elements] + [(b, e, s + sA.ns + sB.ns) for b, e, s in sC.elements]
    cat = lambda k: np.concatenate([getattr(s, k) for s in (sA, sB, sC)])
    m.contacts = [Type25(Surface(cat('segs_np'), cat('thick_np'), cat('kseg_np'), 'all', el), iedge=1, fric=0.2, idel=1)]
    # the top of the block is rigid
    n = len(m.X0)
    top = np.nonzero(m.X0[:, 2] > m.X0[:, 2].max() - 0.1)[0]
    m.X0 = np.vstack((m.X0, m.X0[top].mean(0) + [0., 0., 3.]))
    m.v0, m.rot = np.vstack((m.v0, [0., 0., -9e4])), np.r_[m.rot, True]
    m.rigid = [RigidBody(n, top, mass=2e-6, J=(1e-4, 2e-4, 3e-4, 0., 0., 0.))]
    m.dt_nodal = 'interface'
    return m


def press25(amp=None):
    m = contact25()
    A, B, _ = m.blocks
    al = lambda bl: [(bl, np.arange(bl.ne), np.arange(bl.ne))]
    amp = amp or (lambda: Amplitude('table', [0., 5e-5, 2e-4], [0.2, 1., 0.5]))
    m.loads += [Pressure(A.conn, -4., amp(), elements=al(A), idel=1), Load(np.array([len(m.X0) - 1]), 0, 30., amp()),
                Pressure(B.conn, 3., elements=al(B), idel=1)]
    return m


def tied25():
    r"""``contact25`` with what else the device-time mode of a decomposed run covers: a tied stiffener, a rigid body whose
    master cannot turn, and a second interface"""
    m = contact25()
    A, B, C = m.blocks
    n, k = len(m.X0), (6, 3)
    Xs = _plate(*k, 4., (4., 3., -1.1), 0.2, 3)
    m.prescribed.append(Prescribed([n - 1], (3, 4, 5)))
    m.X0, m.v0, m.rot = np.vstack((m.X0, Xs)), np.vstack((m.v0, 0. * Xs)), np.r_[m.rot, np.ones(len(Xs), bool)]
    m.blocks.append(Shell4(_grid(*k) + n, 1.2, J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(250., 400., 0.4)), N=3))
    m.rigid.append(TiedType2(np.arange(n, n + len(Xs)), A.conn, spotflag=5, dsearch=2.))
    bot = C.conn[:len(C.conn) // 2][:, [0, 3, 2, 1]]                            # lower faces of the first layer
    m.contacts.append(Type25(Surface(B.conn, 1.2, E * 1.2, 'B', [(B, np.arange(B.ne), np.arange(B.ne))]),
                             Surface(bot, 0., E, 'C', [(C, np.arange(len(bot)), np.arange(len(bot)))]), fric=0.1, idel=1))
    return m


def ties(plate=Shell4):
    m = mixed(False)
    X, n0 = m.X0, len(m.X0)
    wall, flange = m.blocks[1].conn, m.blocks[2].conn
    jc = J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(250., 400., 0.4))
    P = [_plate(6, 4, 4.1, (0., 0., 0.), 0.3, 3) @ np.array([[1., 0., 0.], [0., 0., 1.], [0., 1., 0.]]) + [25., 16.2, 36.],
         _plate(7, 2, 4.3, (24., 25., X[:, 2].max() + 1.4), 0.1, 4), _plate(5, 2, 4.2, (25., 24., 53.5), 0., 5)]
    grids, k = [(6, 4), (7, 2), (5, 2)], n0
    sec = []
    for x, g in zip(P, grids):
        m.blocks.append(plate(_grid(*g) + k, 1., jc, N=3))
        sec.append(np.arange(k, k + len(x)))
        k += len(x)
    m.X0 = np.vstack([X] + P + [[25., 16., 60.], [25., 34., 57.], [25., 20., 53.5]])
    new = len(m.X0) - n0
    m.v0, m.w0 = (np.vstack((x, np.zeros((new, 3)))) for x in (m.v0, m.w0))
    m.v0[n0:, 2] = -6e4
    m.rot = np.r_[m.rot, np.ones(new, bool)]
    row = np.array([4 * 77 + (7 - 1) * 11 + i for i in range(3, 8)])          # wall nodes of one row
    tip = np.arange(n0 - 11, n0 - 4)
    m.rigid = [RBE2(k, tip),
               TiedType2(sec[0], wall, spotflag=5, dsearch=3., ignore=1),
               TiedType2(sec[1], flange, spotflag=5, dsearch=4., ignore=1, rupture=TieRupture(150., 200.)),
               RBE3(k + 1, [(1., row[[0, 2, 4]], '111111'), (0.5, row[[1, 3]], '111000')]),
               RigidBody(k + 2, sec[2][:6], mass=1e-7, J=(1e-4,) * 3 + (0.,) * 3)]
    am = np.zeros(len(m.X0))
    am[[k, k + 1]] = 2e-7
    m.added_mass = am
    free = sec[2][6:]
    m.blocks.append(TiedType2Rupture(free, flange, ([0., 1.], [400., 400.]), ([0., 1.], [300., 300.]), 2e4, area=16.,
                                     dn_max=0.4, dt_max=0.4, dsearch=20.))
    return m


def tiesdt():
    r"""``ties`` with tied plates of ShellQEPH, whose nodes have element stiffness, and the nodal time step.

    A tie alone averages the time steps of its nodes, so that a free node has the smallest one. A stiff cohesive
    contact between the first tied plate and the wall adds interface stiffness to the tied nodes; the smallest nodal
    time step, compared in every increment, is then that of a wall node that carries some of them."""
    m = ties(ShellQEPH)
    m.blocks.append(CohesiveContact(m.blocks[3].conn, m.blocks[1].conn, BilinearTractionSeparation(1e5, 1e3, 1e3, 10., 10.),
                                    t_main=1., t_sec=1., dsearch=3., ignore=True))
    m.dt_nodal = 'interface'
    return m


def layers():
    n, h = (12, 5), 4.
    jc = J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(250., 400., 0.4))
    XA, XB = _plate(*n, h, (0., 0., 0.)), _plate(10, 4, 4.7, (0., 0., 1.), 0.05, 2)
    a, b = len(XA), len(XA) + len(XB)
    X1, c1, _, _ = _hexes(9, 4, 1, 3., np.array([-13., 20., 0.]))
    nl = len(X1) // 2
    X2 = X1 + [0., 0., 3.]
    coh = np.concatenate((c1[:, 4:], c1[:, :4] + len(X1)), 1) + b
    X = np.vstack((XA, XB, X1, X2))
    rot = np.arange(len(X)) < b
    law = lambda: BilinearTractionSeparation(1e5, 30., 40., 0.2, 0.4)
    J = J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(250., 400., 0.4))
    A, B = Shell4(_grid(*n), 1., jc, N=3), Shell4(_grid(10, 4) + a, 1., jc, N=3)
    cc = CohesiveContact(B.conn, A.conn, law(), t_main=1., t_sec=1., dsearch=2., ignore=True)
    v0 = np.zeros_like(X)
    x = (X[:, 0] - X[:, 0].min()) / np.ptp(X[:, 0])
    v0[a:b, 1] = 1e5                                           # shears the interface, which fails, and presses the sheets
    v0[a:b, 2] = -1e5 * x[a:b]                                 # on each other: layer contact
    v0[b + len(X1):, 2] = 3e4 * x[b + len(X1):]
    m = CrashModel(X0=X, rot=rot, v0=v0, T=1e-3, prescribed=[Prescribed(np.nonzero(x < 0.03)[0], (0, 1, 2))],
                   blocks=[A, B, Hex8R(c1 + b, J), Hex8R(c1 + b + len(X1), J), Cohesive8(coh, law()), cc])
    m.contacts = cc.layer_contacts(m)
    return m


def links():
    n, h = (12, 4), 5.
    jc = J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(250., 400., 0.4))
    XA, XB = _plate(*n, h, (0., 0., 0.)), _plate(*n, h, (0., 0., 6.), 0., 2)
    a = len(XA)
    X = np.vstack((XA, XB))
    v0 = np.zeros_like(X)
    v0[a:, 2] = 2e4 * np.cos(XB[:, 0] / 20.)
    A, B = Shell4(_grid(*n), 1., jc, N=3), Shell4(_grid(*n) + a, 1.2, jc, N=3)
    k = np.arange(a)
    pair = lambda i: np.stack((i, i + a), 1)
    L = SpringLaw
    pts = np.array([[x, 2., 3.] for x in (-22., -9., 4., 17.)])
    blocks = [A, B, Spring4(pair(k[3::9]), 1e-7, L(K=2000., C=0.01)), Spring4(pair(k[5::9]), 0., L(K=3000., C=0.01)),
              Spring13(pair(k[7::9]), 1e-7, 1e-6, [L(K=2000.)] * 3 + [L(K=5000.)] * 3),
              Beam(pair(k[1::9]), 2., 1., 1., 2., E, NU, RHO, yield_a=300., hard_b=200., hard_n=0.5),
              Fasteners(pts, [A.conn, B.conn], FastenerLaw(5e3, 3e3, fn_max=800., fs_max=500., du_f=0.5), radius=4.)]
    return CrashModel(X0=X, rot=np.ones(len(X), bool), v0=v0, T=1e-3, blocks=blocks,
                      prescribed=[Prescribed(np.nonzero(X[:, 0] < -29.)[0], (0, 1, 2))])


def bars():
    r"""Two sheets that move apart and together, joined by trusses (three area rules, a gap, tension failure, rate term) and by
    integrated beams (pipe, I and rectangle; points that fail; elastic shear), some with bulk viscosity"""
    m = links()
    A, B = m.blocks[:2]
    a = len(m.X0) // 2
    k = np.arange(a)
    pair = lambda i: np.stack((i, i + a), 1)
    jc = lambda **q: JohnsonCookHardening(300., 200., 0.5, **q)
    rate = dict(c=0.02, eps_dot0=1., fcut=2e5)
    m.v0[a:, 2] = 6e4 * np.cos(m.X0[a:, 0] / 10.)              # apart in the middle, together at the ends
    m.blocks = [A, B, Truss(pair(k[3::9]), 2., E, NU, RHO, jc(**rate), eps_t=0.02),
                Truss(pair(k[4::18]), 3., E, NU, RHO, jc(), area='incompressible'),
                Truss(pair(k[13::18]), 3., E, NU, RHO, area='constant', gap=0.05),
                FibreBeam(pair(k[1::9]), abaqus_section('PIPE', (1.2, 0.3)), E, NU, RHO, jc(eps_max=0.03), fail_fraction=0.5),
                FibreBeam(pair(k[5::9]), abaqus_section('I', (1., 2., 2., 2., 0.3, 0.3, 0.3)), E, NU, RHO, jc(**rate),
                          shear='elastic', scf=0.25, twist_axial=True),
                FibreBeam(pair(k[7::9]), abaqus_section('RECT', (1.5, 1.)), E, NU, RHO, dm=0.05, df=0.05)]
    set_line_viscosity(m, 0.06, m.blocks[3:7])
    return m


def quads():
    r"""The sheets of ``bars`` joined by quadratic beams: pipes whose points fail, I sections with the rate term and finite twist, some
    with released ends, and curved rectangles with damping, the last two with bulk viscosity; the middle nodes are free"""
    m = bars()
    A, B = m.blocks[:2]
    n = len(m.X0)
    a = n // 2
    rows = [np.arange(a)[i::9] for i in (1, 5, 7)]
    k = np.concatenate(rows)
    mid = 0.5 * (m.X0[k] + m.X0[k + a])
    mid[len(rows[0]) + len(rows[1]):, 0] += 0.4                # curved
    c = np.stack((k, n + np.arange(len(k)), k + a), 1)
    p, i, q = np.split(c, np.cumsum([len(x) for x in rows])[:2])
    m.X0, m.v0 = np.vstack((m.X0, mid)), np.vstack((m.v0, 0.5 * (m.v0[k] + m.v0[k + a])))
    m.rot = np.ones(len(m.X0), bool)
    jc = lambda **q: JohnsonCookHardening(300., 200., 0.5, **q)
    rel = np.zeros((len(i), 2, 3), bool)
    rel[::2, 0, 1:] = rel[1::4, 1, 0] = True
    m.blocks = [A, B, QuadraticBeam(p, abaqus_section('PIPE', (1.2, 0.3)), E, NU, RHO, jc(eps_max=0.06), fail_fraction=0.5),
                QuadraticBeam(i, abaqus_section('I', (1., 2., 2., 2., 0.3, 0.3, 0.3)), E, NU, RHO, jc(c=0.02, eps_dot0=1., fcut=2e5),
                              scf=1e-4, twist_axial='average', release=rel),
                QuadraticBeam(q, abaqus_section('RECT', (1.5, 1.)), E, NU, RHO, dm=0.05, df=0.05)]
    set_line_viscosity(m, 0.06, m.blocks[3:])
    return m


def sensors():
    r"""``contact7`` with every sensor type. The first contact acts from the approach of two nodes on, the second one until the
    internal energy of the first plate is large; the load starts with the impact, the prescribed motion with a combination"""
    m = contact7()
    A, B, C = m.blocks
    a, b = len(np.unique(A.conn)), len(np.unique(A.conn)) + len(np.unique(B.conn))
    ia, ib, ic = a // 2, a + (b - a) // 2, b + 5
    near = DistanceSensor(ia, ib, dmin=float(np.linalg.norm(m.X0[ib] - m.X0[ia])) - 0.02, name='near')
    ie = EnergySensor([A], iemax=100., name='IE of plate A')
    ke = EnergySensor(iemax=300., tmin=2e-6, name='model')
    fast = VelocitySensor(ia, 5e3, tdelay=3e-6, name='fast')
    along = VelocitySensor(ib, -2.5e4, direction=(0., 0., 1.), name='along z')
    arrest = ArrestSensor(ic, tdelay=1e-5, name='arrest')
    late, slow = TimeSensor(4e-5, 9e-5), NotSensor(fast)
    both, any_ = AndSensor(fast, along), OrSensor(ie, late)
    stop = StopCriteria(emax=0.5, dt_min=1e-12, sensors=[arrest])
    m.monitors = [near, ie, ke, fast, along, arrest, late, slow, both, any_, stop]
    m.contacts = [GatedContact(m.contacts[0], near), GatedContact(m.contacts[1], ie, when=False)]
    mid = np.arange(a // 2 - 5, a // 2 + 6)
    m.loads = [Load(mid, 2, 30., SensorAmplitude(Amplitude('table', [0., 2e-5], [0., 1.]), fast))]
    edge = np.nonzero(m.X0[a:b, 0] > m.X0[a:b, 0].max() - 4.)[0] + a
    m.prescribed.append(Prescribed(edge, (1,), 'velocity', 5e3, SensorAmplitude(Amplitude('const'), any_)))
    return m


def rigidsensor():
    r"""``hooks`` (rigid bodies, walls) with energy sensors on the whole model, one of which switches a load"""
    m = hooks()
    ke = EnergySensor(kemax=1e30, name='energies')
    drop = EnergySensor(iemax=10., name='IE of the model')
    m.monitors = [ke, drop]
    m.loads.append(Load(np.arange(30, 36), 0, 5., SensorAmplitude(Amplitude('const'), drop)))
    return m


def damped():
    m = ties()
    n = len(m.X0)
    add_damping(m, RayleighDamping(alpha=(2e3, 2e3, 3e3, 1e3, 1e3, 1e3), beta=1e-7),
                DynamicRelaxation(2e-3, nodes=np.arange(n // 3, n), tstart=3e-5, tstop=1.2e-4))
    return m


def dampfree():
    m = mixed(True)
    add_damping(m, RayleighDamping(np.arange(100, len(m.X0)), alpha=4e3, beta=2e-7))
    return m


def dampscaled():
    r"""``dampfree`` with conventional mass scaling: the damping reduces the constant increment"""
    m = mixed(True, dt_target=1.2e-6)
    add_damping(m, RayleighDamping(np.arange(100, len(m.X0)), alpha=4e4, beta=2e-7))
    return m


def kerel():
    m = ties()
    m.v0 *= 0.3
    add_damping(m, KineticRelaxation())
    return m


def damped25():
    m = tied25()
    n = len(m.X0)
    add_damping(m, RayleighDamping(alpha=(2e3, 2e3, 3e3, 1e3, 1e3, 1e3), beta=1e-7),
                DynamicRelaxation(2e-3, nodes=np.arange(n // 3, n), tstart=3e-5, tstop=1.2e-4))
    return m


def kerel25():
    m = tied25()
    m.v0 *= 0.3
    add_damping(m, KineticRelaxation())
    return m


def bolted():
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'fused'))
    import check_devhooks as ch
    m, cut, beam = ch.joint(2e-4)
    ch.pretension(m, cut, beam, 'damped', 2e-4)
    return m


def pressure():
    m = contact7()
    A, B, C = m.blocks
    al = lambda bl: [(bl, np.arange(bl.ne), np.arange(bl.ne))]
    m.loads = [Pressure(A.conn[:, ::-1].copy(), 8., Amplitude('table', [0., 1e-4], [0.2, 1.]), al(A), idel=1),
               Load(np.arange(40, 50), 0, 15., Amplitude('smooth', T=2e-4)),
               Pressure(B.conn, np.linspace(1., 6., B.ne), elements=al(B), idel=2)]
    return m


def pressfree():
    m = mixed(False)
    W, F = m.blocks[1:]
    al = lambda bl: [(bl, np.arange(bl.ne), np.arange(bl.ne))]
    m.loads = [Pressure(W.conn, 6., elements=al(W), idel=1),
               Pressure(np.concatenate((F.conn[:, [0, 1, 2, 2]], F.conn[:, [0, 2, 3, 3]])), 3.)]
    return m


def ams():
    m = hooks()
    m.walls, m.rigid = [], m.rigid[:1]
    m.prescribed, m.loads = m.prescribed[:1], m.loads + [Load(np.arange(400, 405), 1, 10.)]
    m.ams = AMS(1.6e-6, tol=1e-6)
    return m


def amspart():
    m = contact25()
    m.dt_nodal = None
    m.ams = AMS(1.2e-6, blocks=[0, 1], contact_dt=True)
    return m


def pretension():
    m = links()
    X, c, _, _ = _hexes(12, 2, 2, 4., np.array([-24., 20., 0.]))
    n = len(m.X0)
    bar = Hex8R(c + n, J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(250., 400., 0.4)), hourglass='physical')
    m.X0, m.v0 = np.vstack((m.X0, X)), np.vstack((0.1 * m.v0, 0. * X))
    m.rot = np.r_[m.rot, np.zeros(len(X), bool)]
    m.blocks.insert(2, bar)                                    # partitioned blocks first
    m.prescribed.append(Prescribed(np.nonzero(np.abs(X[:, 0]) > 23.9)[0] + n, (0, 1, 2)))
    beam, fast = [b for b in m.blocks if isinstance(b, Beam)][0], [b for b in m.blocks if isinstance(b, Fasteners)][0]
    add_pretension(m, PretensionSection(SurfaceCut(np.nonzero(np.abs(X[:, 0]) < 0.1)[0] + n, (1., 0., 0.)), 5e3, t_lock=5e-5,
                                        damping_ratio=0.2),
                   PretensionSection(ElementCut(beam, [1, 3]), (150., 100.), t_lock=8e-5, damping_ratio=0.1),
                   PretensionSection(FastenerCut(fast, [0, 2]), 200., t_lock=9e-5, damping_ratio=0.1))
    add_damping(m, RayleighDamping(alpha=2e3, tstop=1e-4))
    return m


def tetnodal():
    x, c = box_mesh(9, 4, 3, (18., 8., 6.), 'tet4')
    c = np.asarray(c)
    x = x + 0.08 * np.random.default_rng(9).uniform(-1, 1, x.shape)
    J = lambda s: J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(s, 400., 0.4))
    low = x[c].mean(1)[:, 1] < 4.
    v0 = np.zeros_like(x)
    v0[:, 2] = -6e4 * (x[:, 0] / 18.) ** 2
    return CrashModel(X0=x, v0=v0, T=1e-3, prescribed=[Prescribed(np.nonzero(x[:, 0] < 0.3)[0], (0, 1, 2))],
                      blocks=[Tet4(c[low], J(250.), pressure='nodal'),
                              Tet4(c[~low], J(150.), pressure='nodal', stress_update='corotational')])


MODELS = {'damped25': (damped25, 300), 'kerel25': (kerel25, 300), 'bolted': (bolted, 500), 'sensors': (sensors, 300), 'rigidsensor': (rigidsensor, 150), 'damped': (damped, 300), 'dampfree': (dampfree, 300), 'dampscaled': (dampscaled, 200), 'kerel': (kerel, 300), 'pressure': (pressure, 300),
          'pressfree': (pressfree, 300), 'ams': (ams, 200), 'amspart': (amspart, 200), 'pretension': (pretension, 300), 'tetnodal': (tetnodal, 200),
          'bars': (bars, 300), 'quads': (quads, 300), 'tiesdt': (tiesdt, 300), 'ties': (ties, 300), 'contact7': (contact7, 300), 'contact11': (contact11, 300), 'contact24': (contact24, 300),
          'contact25': (contact25, 300), 'tied25': (tied25, 300), 'press25': (press25, 300), 'layers': (layers, 300), 'links': (links, 300),
          'hooks': (hooks, 400), 'planes': (planes, 300), 'mixed': (mixed, 400), 'fixed': (lambda: mixed(False), 400), 'scaled': (lambda: mixed(True, 1.2e-6), 200),
          'ply': (ply, 300), 'sandwich': (sandwich, 300), 'shells': (shells, 300), 'shells_s4': (shells_s4, 300), 'solids': (solids, 200),
          'tet10': (lambda: solids(('tet10',)), 200), 'absolids': (abaqus_solids, 200)}
CASES = ['hooks/torch', 'hooks/fused', 'mixed/torch', 'mixed/fused', 'fixed/dev', 'scaled/fused', 'ply/torch', 'ply/fused', 'ply/dev',
         'shells/torch', 'shells/fused', 'shells_s4/torch', 'shells_s4/fused', 'solids/torch', 'solids/fused', 'solids/dev', 'tet10/fused',
         'absolids/fused', 'absolids/dev']      # not torch: the limit on the hourglass work lets its round-off grow to 6e-8 in 4 processes
#: ties, contacts and connectors
CASES2 = ['ties/torch', 'ties/fused', 'ties/all', 'contact7/torch', 'contact7/fused', 'contact7/all', 'contact11/fused', 'contact24/torch',
          'contact24/fused', 'contact24/all', 'contact25/torch', 'contact25/fused', 'contact25/all', 'layers/torch', 'layers/fused',
          'links/fused', 'bars/torch', 'bars/fused', 'quads/torch', 'quads/fused', 'tiesdt/torch', 'tiesdt/fused', 'tiesdt/all']
#: contacts, rigid bodies and ties in the device-time mode
CASES_DEV = ['contact7/alldev', 'contact24/alldev', 'contact25/alldev', 'tied25/all', 'tied25/alldev', 'mixed/dev', 'scaled/dev', 'pressfree/dev', 'press25/alldev',
             'planes/alldev', 'hooks/alldev', 'dampfree/dev', 'dampscaled/dev', 'damped25/alldev', 'kerel25/alldev', 'bolted/alldev',
             'links/alldev', 'bars/dev', 'pretension/alldev', 'layers/all', 'layers/alldev']
#: cases of ``alldev`` whose one-process run is in the device-time mode too: a smooth amplitude, a moving wall and the loaded area
#: of a pressure agree with the time on the host to round-off only
ONE_DEV = ('planes', 'hooks', 'press25', 'pretension')
#: the same on CUDA, where a division by the time increment as a number is rounded in another way
ONE_DEV_CUDA = ('damped25', 'kerel25', 'bolted')
#: sensors, damping, follower pressure, selective mass scaling, pretension, nodal pressure
CASES3 = ['sensors/torch', 'sensors/fused', 'rigidsensor/fused', 'damped/torch', 'damped/fused', 'damped/all', 'dampfree/torch', 'dampfree/fused', 'kerel/torch',
          'kerel/fused', 'pressure/torch', 'pressure/fused', 'pressfree/torch', 'pressfree/fused', 'ams/torch', 'ams/fused', 'ams/all',
          'amspart/torch', 'amspart/fused', 'amspart/all', 'pretension/torch', 'pretension/fused', 'tetnodal/torch', 'tetnodal/fused',
          'tetnodal/dev']


def tube():
    r"""The crash tube of the environment variable ``CRASHPROOF_RADIOSS_TUBE`` (starter file; 35,000 ShellQEPH,
    three rigid bodies, TYPE25, nodal time step); the impactor reaches the tube after about 430 increments"""
    import warnings
    from crashproof.explicit.from_radioss import model_from_radioss
    p = os.environ['CRASHPROOF_RADIOSS_TUBE']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_radioss(p, p.replace('_0000', '_0001'), strict=False)
    m.rigid = [r for r in m.rigid if np.size(r.slaves)]
    return m


def model(name):
    r"""``(function that builds the model, increments)`` of ``MODELS``, of ``tube``, of
    ``mixed_model<scale>`` (``verif/crash/fused/time_mixed.py``), or of the patches in ``verif/crash/fused``:
    ``shell3:<case>`` (``check_shell3_aniso.py``), ``foam:<case>`` (``check_foam.py``)"""
    fused = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'fused')
    if fused not in sys.path:
        sys.path.insert(0, fused)
    if name == 'tube':
        return tube, 700
    if name.startswith('mixed_model'):
        from time_mixed import mixed_model
        return (lambda: mixed_model(float(name[11:] or 1))), 300
    if ':' not in name:
        return MODELS[name]
    src, q = name.split(':')
    if src == 'shell3':
        import check_shell3_aniso
        return (lambda: check_shell3_aniso.build(q)), 200
    import check_foam
    return (lambda: check_foam.CASES[q](False)), 200


def _fuse(m, hooks=False):
    from crashproof.explicit.fused_shell import fuse_model
    fuse_model(m)
    if hooks:
        from crashproof.explicit.fused_contact import fuse_contacts
        from crashproof.explicit.fused_rigid import fuse_rigid
        fuse_contacts(m)
        fuse_rigid(m)
    return m


def _run(s, n, nodal, elements, energies, swap=None):
    r"""Step ``s`` and collect ``{key: array}`` (``None`` in the processes other than 0)"""
    out, H, Hn = {}, [], []
    for k in range(1, n + 1):
        s.step()
        if swap is not None and k == n // 2 + 7:
            s = swap(s)
        H.append([float(s.t), float(s.dt)])
        if getattr(s, 'nodal_dt', None) is not None and not s.device_time:       # not kept in the device-time mode
            Hn.append(s.nodal_dt.dt_node)
        if k % EVERY == 0 or k == n:
            x = nodal(s)
            out.update({'n:%s@%d' % (q, k): v for q, v in (x or {}).items()})
            E1 = energies(s)
            out['E@%d' % k] = np.array([E1[q] for q in sorted(E1)])
    for i, d in enumerate(elements(s) or []):
        out.update({'e:%d:%s' % (i, q): v for q, v in d.items()})
    out['H'] = np.array(H)
    if Hn:
        out['Hn'] = np.array(Hn)
    sh = getattr(s, 'shared', None)
    sh = s.model if sh is None else sh.model                   # state of the rigid bodies, walls and contacts
    num = lambda x: np.asarray(x.detach().cpu() if isinstance(x, torch.Tensor) else x, float)
    for i, r in enumerate(sh.rigid):
        out.update({'r:%d:%s' % (i, k): num(getattr(r, k)) for k in ('R', 'pi', 'F', 'Mc', 'rf', 'rm', 'V', 'w', 'ke', 'fsec',
                    'msec', 'tied', 'crit', 'Mo', 'A', 'WD', 'Fr') if hasattr(r, k)})
    hist = s.contact_history() if hasattr(s, 'contact_history') else [c.history() for c in s.model.contacts]
    out.update({'E:c%d@%d' % (i, n): np.array([h[k] for k in sorted(h) if k not in ('npairs', 'dt_contact')])
                for i, h in enumerate(hist)})
    out.update({'c:%d' % i: np.array([h['npairs'], h['dt_contact']]) for i, h in enumerate(hist)})
    for i, w in enumerate(sh.walls):
        out.update({'w:%d:%s' % (i, k): num(getattr(w, k)) for k in ('imp_n', 'imp_t', 'fn', 'ft', 'ncontact', 'work')
                    if hasattr(w, 'fn')})
        if isinstance(w, PretensionSection):
            out.update({'w:%d:%s' % (i, k): num(getattr(w, k)) for k in ('T', 'delta', 'delta_dot', 't_locked')})
        if isinstance(w, KineticRelaxation):
            out['w:%d:resets' % i] = np.array(w.resets)
    if sh.ams is not None:
        out['ams'] = np.array([sh.ams.iters_total, sh.ams.res])
    for i, x in enumerate(ld for ld in sh.loads if isinstance(ld, Pressure)):
        out['p:%d' % i] = np.array([x.force, x.area])
    for i, x in enumerate(getattr(s, 'global_model', s.model).monitors):
        if hasattr(x, 't_act'):
            out['s:%d' % i] = np.r_[float(x.active), x.t_crit, x.t_act, np.ravel(x.value)]
        elif hasattr(x, 'error'):
            out.update({'s:%d' % i: np.array([float(x.stop)]), 'E:s%d@%d' % (i, n): np.array([1. + x.error])})
    return out


def _blocks(s):
    return [{q: getattr(b, q).cpu().numpy() for q in ELEM if isinstance(getattr(b, q, None), torch.Tensor)}
            for b in s.model.blocks]


#: kinds with compiled contacts, rigid bodies and ties
HOOKS = ('all', 'alldev', 'graph')


def _setup(device):
    torch.set_default_dtype(torch.float64)
    if torch.device(device).type == 'cuda':
        from crashproof.explicit.determinism import set_deterministic
        set_deterministic(True)


def one(case, device='cpu'):
    r"""The case in one process: ``{key: array}``"""
    _setup(device)
    name, kind = case.split('/')
    mk, n = model(name)
    m = mk() if kind == 'torch' else _fuse(mk(), kind in HOOKS)
    one_dev = ONE_DEV + (ONE_DEV_CUDA if device != 'cpu' else ())
    s = CrashSolver(m, device=device, device_time=kind == 'dev' or kind in ('alldev', 'graph') and name in one_dev)
    return _run(s, n, lambda s: {q: getattr(s, q).cpu().numpy().copy() for q in NODAL}, _blocks, lambda s: dict(s.E))


def job(rank, cases, out, device='cpu', restart=False):
    r"""The cases in this process of a group; process 0 writes ``out/<case>_<nprocs>.npz``"""
    from crashproof.explicit.distributed import DistributedSolver
    from crashproof.explicit.restart import load_restart, rank_path, save_restart
    dev = device
    if device == 'cuda':
        dev = 'cuda:%d' % (rank % torch.cuda.device_count())
    _setup(dev)
    for case in cases:
        name, kind = case.split('/')
        mk, n = model(name)
        new = lambda: DistributedSolver(mk(), device=dev, fuse='all' if kind in HOOKS else kind != 'torch',
                                        device_time=kind in ('dev', 'alldev', 'graph'), cuda_graph=kind == 'graph')

        def swap(s):
            path = rank_path(os.path.join(out, case.replace('/', '-') + '.rst'))
            save_restart(s, path)
            s = new()
            load_restart(s, path)
            return s
        s = new()
        r = _run(s, n, lambda s: s.gather_nodal(NODAL), lambda s: s.gather_elements(ELEM), lambda s: s.energies(),
                 swap if restart else None)
        if rank == 0:
            r['info'] = np.array([s.dec.iface.sum(), len(s.dec.ent_node)] + list(s.dec.sizes))
            np.savez(os.path.join(out, '%s_%d.npz' % (case.replace('/', '-'), s.size)), **r)


def compare(a, b):
    r"""``(arrays, arrays that differ, {key: largest relative difference})`` of two results; the
    energies (``E@``) are only in the dict"""
    n, bad, rel = 0, 0, {}
    for k in sorted(set(a) - {'info'}):
        if k not in b:
            if k == 'Hn':                                      # device-time mode
                continue
            raise KeyError(k)
        x, y = np.asarray(a[k]), np.asarray(b[k])
        if x.shape != y.shape:
            raise ValueError('%s: %s %s' % (k, x.shape, y.shape))
        if not k.startswith('E'):
            n += 1
            # == : +0 and -0 are the same number
            if np.array_equal(x, y, equal_nan=x.dtype.kind == 'f'):
                continue
            bad += 1
        x, y = x.astype(float), y.astype(float)
        q = k.split('@')[0]
        # parts of the internal energy are compared with it (zero but for round-off in an elastic block)
        z = a[q.rsplit(':', 1)[0] + ':eint'] if q.endswith((':edis', ':edmd', ':ehg')) else x
        # tangential wall forces with the normal ones (round-off on a wall without friction)
        z = a[q[:-1] + 'n'] if q.startswith('w:') and q.endswith(('ft', 'imp_t')) else z
        x, y = np.nan_to_num(x, posinf=0.), np.nan_to_num(y, posinf=0.)
        z = np.nan_to_num(z, posinf=0.)
        d = np.abs(x - y).max() / max(np.abs(z).max(), 1e-300)
        rel[q] = max(rel.get(q, 0.), float(d))
    return n, bad, rel


def deleted(r):
    return ['%d/%d' % ((~r[k]).sum(), len(r[k])) for k in sorted(r) if k.endswith(':active')]


def main():
    from crashproof.explicit.distributed import spawn
    ap = argparse.ArgumentParser()
    ap.add_argument('cases', nargs='*')
    ap.add_argument('--set', choices=('blocks', 'hooks', 'more', 'dev'), default='blocks', help='cases without names')
    ap.add_argument('--nprocs', type=int, nargs='+', default=[2, 4])
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--backend', default='gloo')
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--restart', action='store_true',
                    help='save half way, continue with new solvers (one process: without interruption)')
    a = ap.parse_args()
    cases = a.cases or ({'blocks': CASES, 'hooks': CASES2, 'more': CASES3, 'dev': CASES_DEV}[a.set])
    torch.set_num_threads(a.threads)
    t0 = time.time()
    ref = {c: one(c, a.device) for c in cases}
    print('one process: %.0f s' % (time.time() - t0), flush=True)
    worst = 0
    with tempfile.TemporaryDirectory() as tmp:
        for n in a.nprocs:
            spawn(job, n, (cases, tmp, a.device, a.restart), backend=a.backend, threads=a.threads)
            print('%d processes: %.0f s' % (n, time.time() - t0), flush=True)
        for c in cases:
            for n in a.nprocs:
                r = dict(np.load(os.path.join(tmp, '%s_%d.npz' % (c.replace('/', '-'), n))))
                na, nb, rel = compare(ref[c], r)
                worst += nb
                e = max([rel.pop(q) for q in list(rel) if q.startswith('E')] + [0.])
                top = sorted(rel.items(), key=lambda q: -q[1])[:3]
                pairs = [int(r[k][0]) for k in sorted(r) if k.startswith('c:')]
                print('%-14s %d processes: %3d arrays, %3d differ%s; energies %.1e; deleted %s; %sinterface nodes, '
                      'corners, elements %s' % (c, n, na, nb, ''.join(', %s %.1e' % q for q in top), e, ' '.join(deleted(r)),
                                                'contact pairs at the end %s; ' % pairs if pairs else '', r['info'].tolist()),
                      flush=True)
    print('device %s, backend %s, %d threads: %s' % (a.device, a.backend, a.threads,
                                                     'all bitwise equal' if not worst else '%d arrays differ' % worst))


if __name__ == '__main__':
    main()
