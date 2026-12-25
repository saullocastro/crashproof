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
    """A plastic run with a hinge stopped half way, saved and loaded, equals the run without the stop bit for bit"""
    def mk():
        X, conn = chain(1, 50.)
        b = QuadraticBeam(conn, abaqus_section('PIPE', (10., 2.)), E, NU, RHO, JohnsonCookHardening(0.3, 0.5, 0.5), scf=1e-4,
                          twist_axial='average', release=[[False] * 3, [False, True, False]])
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


# -- released ends --------------------------------------------------------------------------------
@pytest.mark.parametrize('released', [False, True])
def test_propped_cantilever(released):
    r"""Beam of two elements, clamped at one node, the other end held by a clamped node with its bending rotation released or not

    Load `P` at mid-span, applied slowly; reaction and end moment from the force method with the Timoshenko
    cantilever, as in ``tests/test_beam_release.py``. The released end moment is zero to round-off. Tolerance 0.5 %: the
    element takes the mean of the linear shear strain (:func:`test_static_cantilever`)."""
    X, conn = chain(2, 100.)
    rel = np.zeros((2, 2, 3), bool)
    rel[1, 1, 1] = released
    b = QuadraticBeam(conn, abaqus_section('RECT', (6., 10.)), E, NU, RHO, yaxis=[[0., 1., 0.]] * 2, release=rel)
    P, L, a = 0.02, 100., 50.
    s = CrashSolver(CrashModel(X0=X, rot=np.ones(5, bool), blocks=[b], T=24., prescribed=[Prescribed([0, 4], ALL)],
                               loads=[Load([2], 2, P, Amplitude('smooth', T=12.))]))
    s.run()
    EI, kGA = E * b.section.Iyy, b.section.kz * G * 60.
    flex = lambda a, P=1., M=0.: (P * a ** 3 / (3 * EI) + P * a / kGA + M * a * a / (2 * EI), P * a * a / (2 * EI) + M * a / EI)
    d, th = flex(a)
    de, fR, fM = d + th * (L - a), flex(L), flex(L, 0., 1.)
    R, M = (P * de / fR[0], 0.) if released else np.linalg.solve([[fR[0], fM[0]], [fR[1], fM[1]]], [P * de, P * th])
    w = P * d - (R * (a ** 2 * (3 * L - a) / (6 * EI) + a / kGA) + M * a * a / (2 * EI))
    assert float(s.u[2, 2]) == pytest.approx(w, rel=5e-3)
    assert -float(s.fint[4, 2]) == pytest.approx(R, rel=5e-3)
    end = float(s.mint[4, 1].abs())
    assert end < 1e-10 * P * L if released else end == pytest.approx(abs(M), rel=5e-3)


def _end_axes(b, x, end):
    r"""Axes (rows) of an end of the single element ``b`` with the nodes at ``x``: tangent of the quadratic curve, the others
    those of the nearest integration point, turned by the smallest rotation"""
    t = np.array([-1.5, 2., -0.5] if end == 0 else [0.5, -2., 1.5]) @ x
    t /= np.linalg.norm(t)
    Q = b.points.triad[end].numpy()
    k = np.cross(Q[0], t)
    n = np.linalg.norm(k)
    return Q if n < 1e-300 else Rotation.from_rotvec(k / n * math.asin(min(n, 1.))).apply(Q)


@pytest.mark.parametrize('curved', [False, True])
def test_plastic_with_release(curved):
    r"""One element, straight or curved, driven far beyond yield with hinges at both ends: no moment about the released axes in any
    increment (1e-8 of the plastic moment; the damping moments included), closed energy balance (0.5 %), at most 8 evaluations of the
    section per increment on average (measured 6.6, the one of the whole block included)"""
    X, conn = chain(1, 40.)
    X[1, 2] = 4. * curved
    sec = abaqus_section('RECT', (10., 10.))
    b = QuadraticBeam(conn, sec, E, NU, RHO, JohnsonCookHardening(0.3, 0.5, 0.5), yaxis=[[0., 1., 0.]], df=0.02, scf=1e-4,
                      twist_axial='average', release=[[False, True, False], [False, False, True]])
    v = (0.4, 1.5, -2., 0.02, 0.12, 0.05)
    s = CrashSolver(CrashModel(X0=X, rot=np.ones(3, bool), blocks=[b], T=2., prescribed=[Prescribed([0], ALL)] + [
        Prescribed([2], (d,), 'velocity', x, Amplitude('table', [0., .1, 9.], [0., 1., 1.])) for d, x in enumerate(v)]))
    calls, f = [], type(b.points)._section_forces
    b.points.__class__ = type('Counted', (type(b.points),), dict(
        _section_forces=lambda o, L, *a: (calls.append(len(L)), f(o, L, *a))[1]))
    worst = 0.
    while s.t < 2. * (1 - 1e-9):
        s.step()
        x, m = (s.X0 + s.u).numpy(), s.mint.numpy()
        worst = max(worst, abs(_end_axes(b, x, 0)[1] @ m[0]), abs(_end_axes(b, x, 1)[2] @ m[2]))
    assert worst < 1e-8 * 0.3 * 1000. / 4
    assert float(b.peeq()[0]) > 0.02 and float(b.points.M[:, 1:].abs().max()) > 0.2 * 0.3 * 1000. / 4
    assert len(calls) <= 8 * s.inc
    e = s.E
    assert e['ALLIE'] + e['ALLKE'] + float(b.edamp.sum()) == pytest.approx(e['ALLWK'], rel=5e-3)


def test_hinge_turns_freely():
    r"""Bar on a hinge, one and a half turns with constant angular velocity: axial force of the lumped masses, no bending

    The released root carries `N = \omega^2 \sum m_a x_a` on average (1 %); bending stays below `10^{-2} N L`. Without the
    release the moment would be more than `10^4` times this limit."""
    L, turns, T = 50., 1.5, 20.
    om = 2 * math.pi * turns / T
    X, conn = chain(1, L)
    sec = abaqus_section('RECT', (10., 10.))
    b = QuadraticBeam(conn, sec, E, NU, RHO, yaxis=[[0., 1., 0.]], release=[[False, True, False], [False] * 3])
    v0 = np.c_[np.zeros((3, 2)), -om * X[:, 0]]
    w0 = np.tile([0., om, 0.], (3, 1)) * (X[:, :1] > 0)
    s = CrashSolver(CrashModel(X0=X, rot=np.ones(3, bool), blocks=[b], T=T, v0=v0, w0=w0, prescribed=[Prescribed([0], ALL)]))
    N, top = [], 0.
    while s.t < T * (1 - 1e-9):
        s.step()
        N.append(float((s.fint[0]).norm()))
        top = max(top, float(b.points.M.abs().max()))
    M = RHO * 100. * L
    ref = om ** 2 * M * (4. / 6. * L / 2 + 1. / 6. * L)
    x = (s.X0 + s.u)[2].numpy()
    assert np.allclose(x, [L * math.cos(om * s.t), 0., -L * math.sin(om * s.t)], atol=2e-3 * L)
    assert np.mean(N) == pytest.approx(ref, rel=1e-2)
    assert top < 1e-2 * ref * L < 1e-4 * E * sec.Iyy * om * s.t / L


def test_released_element_among_others():
    r"""A released element does not change the others of its block (bit for bit when elastic), an all-False release is none, torsion released at both ends leaves no torque at the ends, and the time step of a released element holds"""
    conn = [[0, 1, 2], [3, 4, 5]]
    X = np.vstack((chain(1, 40.)[0], chain(1, 40.)[0] + [0., 90., 0.]))
    sec = abaqus_section('RECT', (10., 10.))
    assert QuadraticBeam(conn, sec, E, NU, RHO, release=np.zeros((2, 3), bool)).release is None
    out = []
    for rel in (None, np.array([np.zeros((2, 3), bool), [[True, False, False], [True, True, False]]])):
        b = QuadraticBeam(conn, sec, E, NU, RHO, release=rel)
        b.stable_dt_current = lambda s: b._dt0       # the lengths of the released element would change the time increments
        s = CrashSolver(CrashModel(X0=X, rot=np.ones(6, bool), blocks=[b], T=0.5, prescribed=[Prescribed([0, 3], ALL)] + [
            Prescribed([2, 5], (d,), 'velocity', x) for d, x in enumerate((1., .5, -3., .1, .2, 0.))]))
        s.run()
        out.append((torch.cat((b.F, 0.1 * b.M), 1), s.mint.clone(), s))
    (a, _, _), (c, m, s) = out
    assert torch.equal(a[0], c[0]) and not torch.allclose(a[1], c[1], rtol=1e-2)
    x = (s.X0 + s.u).numpy()[3:]
    b = s.model.blocks[0]
    b.points.triad = b.points.triad[2:]
    ax = [_end_axes(b, x, e)[0] for e in (0, 1)]
    assert max(abs(ax[0] @ m[3].numpy()), abs(ax[1] @ m[5].numpy())) < 1e-9 * float(m.abs().max())
    # stability
    rng = np.random.default_rng(0)
    X, conn = chain(1, 15.)
    b = QuadraticBeam(conn, sec, E, NU, RHO, release=[[False, True, False], [True, True, True]])
    s = CrashSolver(CrashModel(X0=X, rot=np.ones(3, bool), blocks=[b], v0=1e-4 * rng.normal(size=(3, 3)),
                               w0=1e-5 * rng.normal(size=(3, 3)), dt_factor=0.98, T=1e9))
    top = []
    for _ in range(500):
        s.step()
        top.append(float(s.v.abs().max() + 15. * s.w.abs().max()))
    assert max(top[250:]) < 1.3 * max(top[:250])
