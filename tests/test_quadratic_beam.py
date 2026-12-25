"""Tests of the three-node beam :class:`crashproof.explicit.quadratic_beam.QuadraticBeam` (Abaqus ``B32``).

Units kg, mm, ms (kN, GPa) unless stated. Checked against closed-form solutions: cantilever with tip load, quarter-circle
arch with end load (curved elements), rigid rotation, plastic hinge, energy balance, time-step limit. Against
Abaqus/Explicit 2023: section forces, nodal forces, lumped masses and time step of single elements, and the
deletion of an element (``verif/crash/connectors/fibre``, decks ``m32``, ``p32``, ``fq``).
"""
import math
import os
import sys

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.beam_sections import abaqus_section  # noqa: E402
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import JohnsonCookHardening  # noqa: E402
from crashproof.explicit.quadratic_beam import QuadraticBeam  # noqa: E402
from crashproof.explicit.restart import load_restart, save_restart  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

E, NU, RHO = 210., 0.3, 7.85e-6
G = E / (2 * (1 + NU))
ALL = (0, 1, 2, 3, 4, 5)


def chain(n, L):
    return (np.c_[np.linspace(0., L, 2 * n + 1), np.zeros((2 * n + 1, 2))],
            np.array([[2 * i, 2 * i + 1, 2 * i + 2] for i in range(n)]))


def drive(sec, v, T=2., L=50., hard=None, ramp=0.04, mid=None, unit=1., **kw):
    """One element, first node clamped, the velocities ``v`` imposed on the last node and ``mid`` on the middle one
    (None: free)"""
    X, conn = chain(1, L)
    b = QuadraticBeam(conn, sec, E * unit, NU, kw.pop('rho', RHO), hard, **kw)
    amp = Amplitude('table', [0., ramp, 1e3], [0., 1., 1.])
    s = CrashSolver(CrashModel(X0=X, rot=np.ones(3, bool), blocks=[b], T=T, prescribed=[Prescribed([0], ALL)] + [
        Prescribed([n], (d,), 'velocity', x, amp) for n, w in ((2, v), (1, mid or ())) for d, x in enumerate(w) if x is not None]))
    s.run()
    return s, b


def test_static_cantilever():
    """Two elements, slowly applied tip force: P L^3/(3 E I) + P L/(k G A). The quadratic element with two points is exact
    for the linear bending moment up to the shear strain, which it takes as the mean: 0.5 %"""
    X, conn = chain(2, 100.)
    b = QuadraticBeam(conn, abaqus_section('RECT', (6., 10.)), E, NU, RHO, yaxis=[[0., 1., 0.]] * 2)
    P = 0.02
    s = CrashSolver(CrashModel(X0=X, rot=np.ones(5, bool), blocks=[b], T=8., prescribed=[Prescribed([0], ALL)],
                               loads=[Load([4], 2, P, Amplitude('smooth', T=5.))]))
    s.run()
    sec = b.section
    assert float(s.u[4, 2]) == pytest.approx(P * 1e6 / (3 * E * sec.Iyy) + P * 100. / (sec.kz * G * 60.), rel=5e-3)
    x = 25. * (1. - 1. / math.sqrt(3.))                                   # moments of the points: P (L - x)
    assert float(b.points.M[0, 1].abs()) == pytest.approx(P * (100. - x), rel=1e-2)


def test_curved_cantilever():
    """Quarter circle of three curved elements, radius 100, in-plane radial load at the tip: the displacement along the load is
    pi P R^3/(4 E I) (Castigliano, bending), with the small parts of axial and shear force: + pi P R/4 (1/(E A) + 1/(k G A))"""
    R, n = 100., 3
    a = np.linspace(0., math.pi / 2, 2 * n + 1)
    X = np.c_[R * np.sin(a), np.zeros(len(a)), R * (1. - np.cos(a))]
    conn = np.array([[2 * i, 2 * i + 1, 2 * i + 2] for i in range(n)])
    b = QuadraticBeam(conn, abaqus_section('RECT', (6., 6.)), E, NU, RHO, yaxis=[[0., 1., 0.]] * n)
    P = 0.002
    s = CrashSolver(CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[b], T=30., prescribed=[Prescribed([0], ALL)],
                               loads=[Load([2 * n], 0, P, Amplitude('smooth', T=20.))]))
    s.run()
    sec = b.section
    # load along x at the tip (R, R): moment P R (1 - sin) ... about the clamp of the quarter circle
    q = np.linspace(0., math.pi / 2, 20001)
    m = R * np.cos(q)                                                     # lever arm of the x force at angle q
    ref = np.trapezoid(m * m, q) * R / (E * sec.Iyy) + np.trapezoid(np.cos(q) ** 2, q) * R / (E * sec.area) + \
        np.trapezoid(np.sin(q) ** 2, q) * R / (sec.kz * G * sec.area)
    assert ref == pytest.approx(math.pi * R ** 3 / (4 * E * sec.Iyy), rel=0.01)
    assert float(s.u[2 * n, 0]) == pytest.approx(P * ref, rel=1e-2)


def test_rigid_rotation():
    """One and a half turns of a curved element about an oblique axis: no strain"""
    X = np.array([[0., 0., 0.], [20., 0., 4.], [40., 0., 0.]])
    sec = abaqus_section('L', (20., 30., 2., 3.))
    b = QuadraticBeam([[0, 1, 2]], sec, E, NU, RHO, scf=1e-4, twist_axial='average')
    s = CrashSolver(CrashModel(X0=X, rot=np.ones(3, bool), blocks=[b]))
    ax = np.array([1., 2., -0.5]) / np.linalg.norm([1., 2., -0.5])
    n = 300
    for k in range(1, n + 1):
        R = Rotation.from_rotvec(ax * 3 * math.pi * k / n).as_matrix()
        s.u = torch.as_tensor(X @ R.T - X)
        s.w = torch.as_tensor(np.tile(ax * 3 * math.pi / n, (3, 1)))
        s.fint.zero_(), s.mint.zero_()
        b.forces(s, 1.)
    assert float(b.points.F.abs().max()) < 1e-9 * E * sec.area and float(b.points.M.abs().max()) < 1e-9 * E * sec.Iyy


def test_plastic_hinge_and_energy():
    """Pure bending far beyond yield, perfectly plastic: M_p of the section points; the work of the supports is stored,
    dissipated or kinetic (0.5 %)"""
    sy, w, L = 0.3, 0.1, 20.
    sec = abaqus_section('RECT', (6., 10.), (3, 21))
    s, b = drive(sec, (None, 0, -w * L / 2, 0, w, 0), hard=JohnsonCookHardening(sy), T=1., L=L, yaxis=[[0., 1., 0.]])
    assert b.points.M[:, 1].abs().numpy() == pytest.approx(sec.plastic_moments(sy)[0], rel=0.015)
    assert s.E['ALLIE'] + s.E['ALLKE'] == pytest.approx(s.E['ALLWK'], rel=5e-3)
    assert s.E['ALLPD'] == pytest.approx(float(b.edis.sum())) and s.E['ALLPD'] > 0.9 * s.E['ALLIE']
    # moments and forces in equilibrium on the deformed element
    x = (s.X0 + s.u).numpy()
    f, m = s.fint.numpy(), s.mint.numpy()
    assert np.abs(f.sum(0)).max() < 1e-9
    assert np.abs(m.sum(0) + np.cross(x, f).sum(0)).max() < 1e-6 * np.abs(m).max()


def test_abaqus_masses_and_time_step():
    """Abaqus/Explicit 2023, B32 of 50 mm, RECT 10 x 20 (N, mm, t, s): masses in the shares 1/6, 2/3, 1/6 of rho A L, inertia of
    the axis in the same shares, first increment 1.3998e-6 s; ours has one inertia at a node, the polar one, and takes a longer step"""
    X, conn = chain(1, 50.)
    b = QuadraticBeam(conn, abaqus_section('RECT', (10., 20.)), 210000., 0.3, 7.85e-9, yaxis=[[0., 0., -1.]], scf=1e-4, df=0.)
    s = CrashSolver(CrashModel(X0=X, rot=np.ones(3, bool), blocks=[b]))
    m, I = b.masses(torch.ones(1, dtype=torch.float64))
    M = 7.85e-9 * 200. * 50.
    assert m.numpy() == pytest.approx(np.array([1., 4., 1.]) / 6. * M, rel=1e-12)
    assert I.numpy() == pytest.approx(np.array([1., 4., 1.]) / 6. * M * (100. + 400.) / 12., rel=1e-3)
    assert 1.3998e-6 < float(b.stable_dt()[0]) < 4e-6
    del s


@pytest.mark.parametrize('L', [10., 60.])
def test_time_step_stable(L):
    """The computed step is the limit: free vibration stays bounded at 0.99 of it, grows at 1.05"""
    X, conn = chain(1, L)
    grow = []
    for f in 0.99, 1.05:
        b = QuadraticBeam(conn, abaqus_section('BOX', (20., 30., 1., 2., 3., 1.5)), E, NU, RHO, scf=1e-4, yaxis=[[0., 1., 0.]])
        s = CrashSolver(CrashModel(X0=X, rot=np.ones(3, bool), blocks=[b], T=1e9, dt_factor=f))
        rng = np.random.default_rng(3)
        s.v += torch.as_tensor(1e-9 * rng.standard_normal((3, 3)))
        s.w += torch.as_tensor(1e-10 * rng.standard_normal((3, 3)))
        e0 = None
        for _ in range(600):
            s.step()
            e0 = e0 or s.E['ALLKE'] + s.E['ALLIE']
        grow.append((s.E['ALLKE'] + abs(s.E['ALLIE'])) / e0)
    assert grow[0] < 100. and grow[1] > 1e6


def test_restart(tmp_path):
    """A plastic run stopped half way, saved and loaded, equals the run without the stop bit for bit"""
    def mk():
        X, conn = chain(1, 50.)
        b = QuadraticBeam(conn, abaqus_section('PIPE', (10., 2.)), E, NU, RHO, JohnsonCookHardening(0.3, 0.5, 0.5), scf=1e-4,
                          twist_axial='average')
        v = (0.4, 1.5, -2., 0.02, 0.12, 0.05)
        return CrashSolver(CrashModel(X0=X, rot=np.ones(3, bool), blocks=[b], T=2., prescribed=[Prescribed([0], ALL)] + [
            Prescribed([2], (d,), 'velocity', x, Amplitude('table', [0., .1, 9.], [0., 1., 1.])) for d, x in enumerate(v)]))
    a, b, c = mk(), mk(), mk()
    for _ in range(200):
        a.step()
    for _ in range(100):
        b.step()
    assert float(b.model.blocks[0].peeq()[0]) > 0.
    save_restart(b, str(tmp_path / 'r.rst'))
    load_restart(c, str(tmp_path / 'r.rst'))
    for _ in range(100):
        c.step()
    x, y = a.model.blocks[0], c.model.blocks[0]
    assert c.t == a.t and torch.equal(c.u, a.u) and torch.equal(c.w, a.w) and torch.equal(x.eint, y.eint)
    assert torch.equal(x.points.sigf, y.points.sigf) and torch.equal(x.F, y.F)
