"""Tests of the two-node resultant beam block :class:`crashproof.explicit.beam.Beam`.

Units kg, mm, ms (forces kN, stresses GPa, energies J); steel E = 210 GPa, nu = 0.3,
rho = 7.85e-6 kg/mm^3, square section b = 10 mm. Checked:

- stiffness: one increment of end displacements and rotations gives the nodal forces of the
  exact stiffness matrix of a straight Timoshenko beam (and of an Euler-Bernoulli beam with
  ``ishear = 1``), in an arbitrarily oriented element;
- static cantilever (one element, slowly applied tip force): tip deflection
  ``P L^3/(3 E I) + P L/(k G A)`` to 1e-6;
- first bending frequency of a slender cantilever within 2 % above the Euler-Bernoulli value;
- large rigid rotation (one and a half turns about an oblique axis, all dofs prescribed): no
  strain, resultants at round-off;
- free spin: kinetic + internal energy and angular momentum conserved;
- plastic hinge: the root moment of a cantilever under an imposed tip rotation is limited to
  the resultant yield moment ``a b^3 / 6`` and the energy balance holds;
- finite twist: axial force and torque of the mean strain of the fibres (``twist_axial='average'``), none by default;
- failure: plastic strain at the removal for a Johnson-Cook failure strain in tension and compression;
- masses, rotary inertia and element time step equal to those printed or implied by
  OpenRadioss (latest-20260615) for the same element;
- the time step of ``rotary_inertia='section'`` is the stability limit of a free element.

The history-by-history comparisons with OpenRadioss runs are in
``verif/crash/connectors/beam``; these tests need no external program.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.beam import Beam, beam_y_axis  # noqa: E402
from crashproof.explicit.failure import JohnsonCookFailure  # noqa: E402
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

E, NU, RHO = 210., 0.3, 7.85e-6
G = E / (2 * (1 + NU))
B = 10.
A, I, J = B * B, B ** 4 / 12, 0.141 * B ** 4


def beam(conn, **kw):
    return Beam(conn, A, I, I, J, E, NU, RHO, **kw)


def line(ne, L, d=(1., 0., 0.)):
    d = np.asarray(d, float) / np.linalg.norm(d)
    X = np.linspace(0., L, ne + 1)[:, None] * d
    return X, np.c_[np.arange(ne), np.arange(1, ne + 1)]


def exact_stiffness(L, ishear=0):
    """Stiffness of a 2-node Timoshenko beam in the x-z plane, dofs (w1, th_y1, w2, th_y2)"""
    phi = 0. if ishear else 12 * E * I / (5. / 6. * G * A * L * L)
    k = E * I / (L ** 3 * (1 + phi))
    # w positive along +z; theta_y positive about +y (dw/dx = -theta_y for Euler-Bernoulli)
    return k * np.array([[12, -6 * L, -12, -6 * L],
                         [-6 * L, (4 + phi) * L * L, 6 * L, (2 - phi) * L * L],
                         [-12, 6 * L, 12, 6 * L],
                         [-6 * L, (2 - phi) * L * L, 6 * L, (4 + phi) * L * L]])


@pytest.mark.parametrize('ishear', [0, 1])
def test_stiffness_one_increment(ishear):
    """Nodal forces after one small increment equal K u of the exact beam stiffness (any orientation)"""
    L = 30.
    Rm = Rotation.from_rotvec([0.3, -0.7, 0.5]).as_matrix()
    X = np.array([[0., 0., 0.], [L, 0., 0.]]) @ Rm.T + [1., 2., 3.]
    blk = Beam([[0, 1]], A, I, I, J, E, NU, RHO, yaxis=(Rm @ [0., 1., 0.])[None], ishear=ishear, df=1e-30)
    m = CrashModel(X0=X, rot=np.ones(2, bool), blocks=[blk])
    s = CrashSolver(m)
    q = np.array([2e-6, -1e-7, 1e-6, 3e-7])       # w1, th_y1, w2, th_y2 (local)
    ax = np.array([0., 0., 4e-7])                 # axial u1, u2: second entry unused
    dt = 1.
    ul = np.zeros((2, 3))
    th = np.zeros((2, 3))
    ul[:, 2] = q[[0, 2]]
    th[:, 1] = q[[1, 3]]
    ul[1, 0] = ax[2]
    s.u = torch.as_tensor(ul @ Rm.T)
    s.w = torch.as_tensor(th @ Rm.T / dt)
    s.fint.zero_()
    s.mint.zero_()
    blk.forces(s, dt)
    fl = s.fint.numpy() @ Rm
    ml = s.mint.numpy() @ Rm
    Kq = exact_stiffness(L, ishear) @ q
    # the triad turns with the chord: forces of the end frame; first-order agreement suffices
    got = np.array([fl[0, 2], ml[0, 1], fl[1, 2], ml[1, 1]])
    assert np.allclose(got, Kq, rtol=1e-5, atol=1e-7 * np.abs(Kq).max())
    assert fl[1, 0] == pytest.approx(E * A * ax[2] / L, rel=1e-5)
    assert np.allclose(fl.sum(0), 0., atol=1e-15)


def run_cantilever(ne, L, P, T, ishear=0, **kw):
    X, conn = line(ne, L)
    blk = beam(conn, ishear=ishear, **kw)
    m = CrashModel(X0=X, rot=np.ones(ne + 1, bool), blocks=[blk],
                   prescribed=[Prescribed(np.array([0]), (0, 1, 2, 3, 4, 5))],
                   loads=[Load(np.array([ne]), 2, P, Amplitude('smooth', T=T / 2))], T=T)
    s = CrashSolver(m)
    s.run()
    return s, blk


@pytest.mark.parametrize('ishear', [0, 1])
def test_static_cantilever(ishear):
    """One element, tip force ramped over many periods: deflection of Timoshenko (or Euler) beam theory"""
    L, P = 100., 0.01
    s, blk = run_cantilever(1, L, P, 40., ishear=ishear)
    ref = P * L ** 3 / (3 * E * I) + (0. if ishear else P * L / (5. / 6. * G * A))
    assert float(s.u[1, 2]) == pytest.approx(ref, rel=5e-5)    # residual vibration
    assert float(blk.M[0, 1]) == pytest.approx(-P * L / 2, rel=1e-4)   # moment at the centre
    assert float(blk.F[0, 2]) == pytest.approx(P, rel=1e-4)
    E_ = s.E
    assert E_['ALLWK'] == pytest.approx(E_['ALLIE'] + E_['ALLKE'] + float(blk.edamp.sum()), rel=1e-5)


@pytest.mark.parametrize('rot', ['radioss', 'section'])
def test_first_frequency(rot):
    """Slender cantilever (L/h = 50, 8 elements): free vibration period vs Euler-Bernoulli"""
    ne, L = 8, 500.
    X, conn = line(ne, L)
    blk = beam(conn, df=1e-30, rotary_inertia=rot)
    # initial velocity close to the first mode: few higher modes in the response
    xi = X[:, 0] / L
    v0 = np.zeros_like(X)
    v0[:, 2] = 1e-3 * (np.cosh(1.875104 * xi) - np.cos(1.875104 * xi)
                       - 0.734096 * (np.sinh(1.875104 * xi) - np.sin(1.875104 * xi)))
    m = CrashModel(X0=X, rot=np.ones(ne + 1, bool), blocks=[blk], v0=v0,
                   prescribed=[Prescribed(np.array([0]), (0, 1, 2, 3, 4, 5))], T=70.)
    s = CrashSolver(m)
    t, z = [], []
    while s.t < m.T:
        s.step()
        t.append(s.t)
        z.append(float(s.u[ne, 2]))
    t, z = np.array(t), np.array(z)
    z = z - z.mean()
    up = np.where((z[:-1] < 0) & (z[1:] >= 0))[0]
    tc = t[up] - z[up] * (t[up + 1] - t[up]) / (z[up + 1] - z[up])
    period = np.diff(tc).mean()
    w1 = 1.875104 ** 2 * math.sqrt(E * I / (RHO * A * L ** 4))
    ref = 2 * math.pi / w1
    # lumped masses, shear flexibility and (for 'radioss') the enlarged rotary inertia lengthen
    # the period: +0.75 % with 'section', +1.25 % with 'radioss' at 8 elements
    assert ref < period < 1.02 * ref


def rigid_rotation_model(ne, L, axis, turns, T):
    """All dofs prescribed: rotation of ``turns`` about ``axis`` through the origin in time ``T``"""
    X, conn = line(ne, L, d=(1., 0.4, -0.3))
    X = X + [5., -2., 1.]
    ax = np.asarray(axis, float) / np.linalg.norm(axis)
    tt = np.linspace(0., T, 40001)
    ang = 2 * math.pi * turns * 0.5 * (1 - np.cos(math.pi * tt / T))      # smooth start and stop
    presc = []
    for i, x in enumerate(X):
        u = Rotation.from_rotvec(ang[:, None] * ax).apply(x) - x
        for k in range(3):
            presc.append(Prescribed(np.array([i]), (k,), 'displacement', 1., Amplitude('table', t=tt, f=u[:, k])))
            presc.append(Prescribed(np.array([i]), (3 + k,), 'displacement', 1.,
                                    Amplitude('table', t=tt, f=ang * ax[k])))
    blk = beam(conn, yaxis=np.tile(beam_y_axis(X[:1], X[1:2]), (ne, 1)))
    return CrashModel(X0=X, rot=np.ones(ne + 1, bool), blocks=[blk], prescribed=presc, T=T), blk


def test_large_rigid_rotation():
    """One and a half turns about an oblique axis: no strain, resultants at round-off"""
    m, blk = rigid_rotation_model(3, 60., (0.2, -0.5, 1.), 1.5, 2.)
    s = CrashSolver(m)
    Fmax = 0.
    while s.t < m.T:
        s.step()
        Fmax = max(Fmax, float(blk.F.abs().max()) / (E * A), float(blk.M.abs().max()) / (E * I))
    assert Fmax < 5e-8          # the residue comes from the linear interpolation of the tables
    # the triad turned with the beam: final e1 = R e1(0)
    R = Rotation.from_rotvec(2 * math.pi * 1.5 * np.array([0.2, -0.5, 1.]) / np.linalg.norm([0.2, -0.5, 1.]))
    X = m.X0
    e10 = (X[1] - X[0]) / np.linalg.norm(X[1] - X[0])
    y0 = beam_y_axis(X[:1], X[1:2])[0]
    e20 = y0 - y0 @ e10 * e10
    e20 /= np.linalg.norm(e20)
    Q = blk.triad[0].numpy()
    assert np.allclose(Q[0], R.apply(e10), atol=1e-10)
    assert np.allclose(Q[1], R.apply(e20), atol=1e-10)


def test_free_spin_conservation():
    """Free beam spinning about an axis normal to it: energy and angular momentum conserved"""
    ne, L, om = 4, 100., 0.5
    X, conn = line(ne, L)
    X[:, 0] -= L / 2
    v0 = np.zeros_like(X)
    v0[:, 1] = om * X[:, 0]
    w0 = np.tile([0., 0., om], (ne + 1, 1))
    blk = beam(conn, df=1e-30)
    m = CrashModel(X0=X, rot=np.ones(ne + 1, bool), blocks=[blk], v0=v0, w0=w0, T=15.)
    s = CrashSolver(m)
    E0 = s.E['ALLKE']

    def Hz():
        x = s.X0 + s.u
        vfull = s.v + 0.5 * s.dt_prev * s.a
        wfull = s.w + 0.5 * s.dt_prev * s.wdot
        return float((s.mass * (x[:, 0] * vfull[:, 1] - x[:, 1] * vfull[:, 0])).sum() + (s.Ir * wfull[:, 2]).sum())
    H0 = float((s.mass * (s.X0[:, 0] * s.v[:, 1])).sum() + (s.Ir * s.w[:, 2]).sum())
    s.run()
    turns = om * m.T / (2 * math.pi)
    assert turns > 1
    assert s.E['ALLKE'] + s.E['ALLIE'] == pytest.approx(E0, rel=1e-5)
    assert Hz() == pytest.approx(H0, rel=1e-5)
    # centrifugal axial force at the centre of the beam: oscillates about rho A om^2 L^2 / 8
    Fc = RHO * A * om ** 2 * L ** 2 / 8
    assert 0. < float(blk.F[1, 0]) < 2.5 * Fc


def test_plastic_hinge():
    """Imposed tip rotation of an elastic perfectly plastic cantilever: root moment limited to a b^3/6"""
    ne, L, a = 4, 100., 0.3
    X, conn = line(ne, L)
    blk = beam(conn, yield_a=a)
    m = CrashModel(X0=X, rot=np.ones(ne + 1, bool), blocks=[blk],
                   prescribed=[Prescribed(np.array([0]), (0, 1, 2, 3, 4, 5)),
                               Prescribed(np.array([ne]), (4,), 'velocity', 0.05,
                                          Amplitude('table', t=[0., 1., 100.], f=[0., 1., 1.]))],
                   T=3.)
    s = CrashSolver(m)
    Mmax = 0.
    while s.t < m.T:
        s.step()
        Mmax = max(Mmax, float(blk.M[:, 1].abs().max()))
    My = a * B ** 3 / 6
    assert Mmax <= My * (1 + 1e-12)
    assert Mmax > 0.999 * My
    assert float(blk.epsp.max()) > 0.
    E_ = s.E
    assert E_['ALLWK'] == pytest.approx(E_['ALLIE'] + E_['ALLKE'] + float(blk.edamp.sum()), rel=2e-3)


def test_plastic_work_in_allpd():
    r"""``ALLPD`` of a resultant beam is its plastic work: ``ALLIE`` less the elastic energy of the resultants

    A cantilever of one element is stretched and bent beyond yield, without damping. The elastic energy
    `L (F_1^2/EA + F_2^2/S_z + F_3^2/S_y + M_1^2/GI_x + M_2^2/EI_y + M_3^2/EI_z)/2` uses the
    stiffnesses of the element, so the relation holds up to the changes of the length in the increments
    (1e-3). An elastic beam has ``ALLPD`` zero."""
    L, T = 100., 10.
    for a in (0.3, None):
        blk = beam([[0, 1]], df=1e-30, yield_a=a, hard_b=0.5, hard_n=0.5)
        q = np.array([[0.6, 0.02]])
        m = CrashModel(X0=np.array([[0., 0, 0], [L, 0, 0]]), rot=np.ones(2, bool), blocks=[blk], T=T,
                       prescribed=[Prescribed(np.array([0]), (0, 1, 2, 3, 4, 5)),
                                   Prescribed(np.array([1]), (0, 4), 'displacement', q, Amplitude('smooth', T=T)),
                                   Prescribed(np.array([1]), (1, 3, 5))])
        s = CrashSolver(m)
        s.run()
        if a is None:
            assert s.E['ALLPD'] == 0. and s.E['ALLIE'] > 0.
            continue
        S = 1. / (1. / (5. / 6. * G * A) + L * L / (12. * E * I))
        F, M = blk.F[0].numpy(), blk.M[0].numpy()
        el = 0.5 * float(blk.Lold[0]) * (F[0] ** 2 / (E * A) + (F[1] ** 2 + F[2] ** 2) / S + M[0] ** 2 / (G * J)
                                         + (M[1] ** 2 + M[2] ** 2) / (E * I))
        assert s.E['ALLPD'] == float(blk.edis.sum()) > 0.5 * s.E['ALLIE']
        assert s.E['ALLPD'] == pytest.approx(s.E['ALLIE'] - el, rel=1e-3)


def test_masses_and_time_step_as_openradioss():
    """Element L = 25 mm: nodal mass, rotary inertia and time step of OpenRadioss latest-20260615"""
    X, conn = line(1, 25.)
    blk = beam(conn)
    m = CrashModel(X0=X, rot=np.ones(2, bool), blocks=[blk])
    s = CrashSolver(m)
    assert float(s.mass.sum()) == pytest.approx(0.019625, rel=1e-12)
    # rotational kinetic energy of an OpenRadioss run with w = 1e-3 rad/ms at both nodes: 9.648959e-07
    assert float(s.Ir[0]) == pytest.approx(9.648959e-07 / 1e-6, rel=1e-6)
    # element time step printed by the starter (before the factor 0.9)
    assert float(blk.stable_dt()[0]) == pytest.approx(2.9175837674636e-03, rel=1e-12)


@pytest.mark.parametrize('sec, kw', [((A, I, I, J), {}), ((A, I, I, J), dict(df=1e-30, ishear=1)), ((A, I, I, J), dict(dm=0.1, df=0.1)),
                                     ((40., 13., 1333., 53.), dict(df=1e-30)), ((200., 5000., 1600., 9000.), dict(shear_axes='section', scf=0.25, shear_factors=(1., 1.)))],
                         ids=['square', 'euler', 'damped', 'strip', 'general'])
@pytest.mark.parametrize('L', [10., 60.])
def test_time_step_of_the_section_inertia(sec, kw, L):
    r"""``rotary_inertia='section'``: a free element with small random velocities does not grow at 0.98 of its time step and does at 1.02

    The step is the exact limit of the free element (Notes of ``Beam``), so it is not only safe but also no smaller than
    needed. Near the limit the leapfrog amplitudes fluctuate, so the largest speeds of two halves of the run are compared."""
    X, conn = line(1, L)
    rng = np.random.default_rng(0)
    v0, w0 = 1e-6 * rng.normal(size=(2, 3)), 1e-7 * rng.normal(size=(2, 3))
    for f, ok in ((0.98, True), (1.02, False)):
        b = Beam(conn, *sec, E, NU, RHO, rotary_inertia='section', **kw)
        s = CrashSolver(CrashModel(X0=X, rot=np.ones(2, bool), blocks=[b], v0=v0, w0=w0, dt_factor=f, T=1e9))
        top = []
        for _ in range(600):
            try:
                s.step()
            except RuntimeError as err:                    # the unstable run ends when the element is destroyed
                assert not ok and 'no step can be made' in str(err)
                break
            top.append(float(s.v.abs().max() + L * s.w.abs().max()))
        n = len(top) // 2
        assert max(top[n:]) < 1.3 * max(top[:n]) if ok else max(top) > 1e3 * top[0]


def test_beam_y_axis_conventions():
    r"""Default `y` axis and orientation inputs of ``beam_y_axis`` against hand values

    Without orientation: global `Y`, or global `Z` for a beam along `Y`. With orientation: the
    direction to node 3, the vector where it is not zero, and the default where both are missing.
    The tolerance is that of ``np.allclose``."""
    X1 = np.zeros((3, 3))
    X2 = np.array([[1., 0., 0.], [0., 2., 0.], [0., 0., 1.]])
    y = beam_y_axis(X1, X2)
    assert np.allclose(y, [[0, 1, 0], [0, 0, 1], [0, 1, 0]])
    y = beam_y_axis(X1, X2, X3=np.array([[0., 0., 5.], [np.nan] * 3, [np.nan] * 3]), vec=[[0, 0, 0], [1, 0, 0], [0, 0, 0]])
    assert np.allclose(y, [[0, 0, 5], [1, 0, 0], [0, 1, 0]])


def _driven(b, X, v, T=1.):
    """First node clamped, velocities ``v`` of the last node after a short ramp (None: free)"""
    amp = Amplitude('table', [0., .02, 1e3], [0., 1., 1.])
    return CrashSolver(CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[b], T=T, prescribed=[Prescribed([0], (0, 1, 2, 3, 4, 5))] + [
        Prescribed([len(X) - 1], (d,), 'velocity', x, amp) for d, x in enumerate(v) if x is not None]))


def test_finite_twist():
    r"""Bar twisted by 0.4 rad with its ends held: `F_1 = E A \bar r^2\kappa^2/2`, `M_1 = G J \kappa + \bar r^2 \kappa F_1`,
    `\bar r^2 = (I_{yy} + I_{zz})/A`. Without the option no axial force, as in OpenRadioss. The energy is the work of the
    supports."""
    X, conn = line(1, 50., (1., 2., -1.))
    d = X[1] / 50.
    for opt in False, 'average':
        b = beam(conn, twist_axial=opt, df=1e-30)
        s = _driven(b, X, (0., 0., 0., *(.4 * d)), T=1.01)
        s.run()
        k = .4 / 50.
        r2 = 2. * I / A
        F = E * A * r2 * k * k / 2. if opt else 0.
        assert float(b.F[0, 0]) == pytest.approx(F, rel=1e-5, abs=1e-12)
        assert float(b.M[0, 0]) == pytest.approx(G * J * k + r2 * k * F, rel=1e-5)
        assert s.E['ALLIE'] + s.E['ALLKE'] == pytest.approx(s.E['ALLWK'], rel=1e-3)
        assert float(b.eint[0]) == pytest.approx(50. * (G * J * k * k / 2. + E * A * (r2 * k * k / 2.) ** 2 / 2.) if opt else
                                                 50. * G * J * k * k / 2., rel=1e-3)
    with pytest.raises(ValueError):
        beam(conn, twist_axial=True)


@pytest.mark.parametrize('v', [2., -2.])
def test_johnson_cook_failure(v):
    r"""Plastic strain at the removal in tension and compression: `D_1 + D_2 \exp(\pm D_3/3)`, within the plastic strain of
    one increment; the damage reaches 1 and the force fades afterwards"""
    X, conn = line(1, 50.)
    b = beam(conn, yield_a=.3, hard_b=.2, failure=JohnsonCookFailure(.01, .02, -1.5))
    s = _driven(b, X, (v, 0., 0., 0., 0., 0.), T=9.)
    ef, last = .01 + .02 * math.exp(-.5 if v > 0 else .5), 0.
    while float(b.damage[0] if 'damage' in b.__dict__ else 0.) < 1.:
        last = float(b.epsp[0]) if 'epsp' in b.__dict__ else 0.
        s.step()
    assert last < ef <= float(b.epsp[0]) * (1. + 1e-9)
    for _ in range(40):
        s.step()
    assert not bool(b.active[0]) and float(b.F.abs().max()) == 0.
    with pytest.raises(ValueError, match='plastic'):
        beam(conn, failure=JohnsonCookFailure(.01))
