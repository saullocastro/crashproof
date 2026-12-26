r"""Massless springs and dashpots (Spring4 with zero mass) and the Abaqus ``*SPRING`` /
``*DASHPOT`` reader: time step from the masses of the nodes, oscillator solutions."""
import math
import os
import sys
import warnings

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'springs'))
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.spring import Spring4, SpringLaw, massless_dt  # noqa: E402


def test_massless_dt_formula():
    r"""``massless_dt`` against closed forms of the critical step (1e-14 relative, round-off).

    `2 / \sqrt{k q}` with `q = \sum 1/m_I` (a grounded or massless end adds nothing), `M /
    (\sqrt{c^2 + M k} + c)` for a spring of mass `M` lumped at its ends, and `2 / (c q)` for a pure
    dashpot."""
    m = torch.tensor([2., 3., 0.], dtype=torch.float64)
    conn = torch.tensor([[0, 1], [0, -1], [2, 0]])
    k, c = 50., 0.
    d = massless_dt(m, conn, k, c)
    assert float(d[0]) == pytest.approx(2. / math.sqrt(k * (1 / 2. + 1 / 3.)), rel=1e-14)
    assert float(d[1]) == pytest.approx(2. / math.sqrt(k / 2.), rel=1e-14)
    assert float(d[2]) == pytest.approx(2. / math.sqrt(k / 2.), rel=1e-14)   # massless node: ground
    # a spring of mass M lumped half at its ends: the Spring4 step m / (sqrt(c^2 + m k) + c)
    M, k, c = 0.4, 30., 0.7
    mm = torch.tensor([M / 2, M / 2], dtype=torch.float64)
    d = massless_dt(mm, torch.tensor([[0, 1]]), k, c)
    assert float(d[0]) == pytest.approx(M / (math.sqrt(c * c + M * k) + c), rel=1e-14)
    # pure dashpot: 2 / (c q)
    d = massless_dt(torch.tensor([1., 1.], dtype=torch.float64), torch.tensor([[0, 1]]), 0., 0.5)
    assert float(d[0]) == pytest.approx(2. / (0.5 * 2.), rel=1e-14)


def _oscillator(block, m=1e-3, v0=(1000., 0., 0.), T=2e-2, X1=(10., 0., 0.), dtf=0.9):
    X = np.array([[0., 0., 0.], X1])
    am = np.array([0., m])
    v = np.zeros((2, 3))
    v[1] = v0
    model = CrashModel(X0=X, blocks=[block], prescribed=[Prescribed([0], (0, 1, 2))], added_mass=am,
                       v0=v, T=T, dt_factor=dtf)
    s = CrashSolver(model)
    ts, us = [0.], [0.]
    while s.t < T * (1 - 1e-12):
        s.step()
        ts.append(s.t)
        us.append(float(s.u[1, 0]))
    return s, np.array(ts), np.array(us)


def test_undamped_oscillator():
    r"""Mass on a massless spring against `u = (v_0 / \omega) \sin \omega t`.

    The time step is 0.9 of the exact limit `2 / \omega` (1e-12), where the run stays bounded by the
    central-difference amplitude `2.29 v_0 / \omega` and does not grow. At 0.05 of the limit,
    `\omega dt = 0.1`, the displacement error is that of the frequency, `(\omega dt)^2 \omega T / 24` of the amplitude, and
    the energy error at most `(\omega dt)^2 / 4`."""
    k, m, v0 = 1000., 1e-3, 1000.
    law = SpringLaw(K=k)
    mk = lambda: Spring4([[0, 1]], 0., law)
    w = math.sqrt(k / m)
    s, t, u = _oscillator(mk(), m, (v0, 0., 0.))
    assert s.dt == pytest.approx(0.9 * 2. / w, rel=1e-12)       # dt_factor x the exact limit
    # stable at 0.9 of the limit: the central-difference amplitude (v0/w)/sqrt(1 - (w dt/2)^2)
    # = 2.29 v0/w, not growing
    n = len(u)
    assert np.abs(u).max() < 2.35 * v0 / w
    assert np.abs(u[3 * n // 4:]).max() < 1.0001 * np.abs(u[:n // 4]).max() + 1e-12
    s, t, u = _oscillator(mk(), m, (v0, 0., 0.), T=6e-3, dtf=0.05)
    err = np.abs(u - v0 / w * np.sin(w * t)).max() / (v0 / w)
    assert err < 0.1 ** 2 * w * 6e-3 / 24.
    e0 = 0.5 * m * v0 ** 2
    assert abs(s.E['ALLKE'] + s.E['ALLIE'] - e0) < 0.1 ** 2 / 4. * e0


def test_dashpot_decay_and_step():
    r"""Mass on a massless dashpot against `u = (v_0 m / c)(1 - e^{-c t / m})`.

    The time step is 0.01 of the limit `2 m / c` (1e-12), and the displacement error is below `c\, dt / (2 m)`
    of its final value: the force uses the velocity of the half step before."""
    c, m, v0 = 0.5, 1e-3, 1000.
    blk = Spring4([[0, 1]], 0., SpringLaw(C=c))
    s, t, u = _oscillator(blk, m, (v0, 0., 0.), T=5e-3, dtf=0.01)
    assert s.dt == pytest.approx(0.01 * 2. * m / c, rel=1e-12)
    uex = v0 * m / c * (1. - np.exp(-c / m * t))
    assert np.abs(u - uex).max() / uex.max() < c * s.dt / (2. * m)


def test_axial_spring_follows_rotation():
    r"""The force of a massless spring follows the line of its nodes under a transverse velocity.

    The elongation is the change of the distance between the nodes (1e-12 absolute) and the force is
    `K` times it (1e-9)."""
    # massless Spring4 with a transverse velocity: the force stays along the line of the nodes
    blk = Spring4([[0, 1]], 0., SpringLaw(K=1000.))
    s, t, u = _oscillator(blk, 1e-3, (0., 3000., 0.), T=5e-3)
    x = s.X0[1] + s.u[1]
    L = float(x.norm())
    assert abs(float(blk.dl[0]) - (L - 10.)) < 1e-12
    assert abs(float(blk.f[0]) - 1000. * (L - 10.)) < 1e-9


def test_massive_spring_unchanged():
    r"""A spring with its own mass keeps the element time step `m / \sqrt{m k}` (1e-14 relative).

    It has no nodal-mass time step; a negative mass raises a ``ValueError``."""
    # a spring with its own mass keeps the element step on its mass (no stable_dt_current)
    blk = Spring4([[0, 1]], 2e-3, SpringLaw(K=1000.))
    s, t, u = _oscillator(blk, 1e-3, T=1e-3)
    assert not blk.massless and 'stable_dt_current' not in vars(blk)
    assert float(blk.stable_dt()[0]) == pytest.approx(2e-3 / math.sqrt(2e-3 * 1000.), rel=1e-14)
    with pytest.raises(ValueError):
        Spring4([[0, 1]], -1., SpringLaw(K=1.))


def test_damping_starts_without_a_rate():
    r"""No damping force in the forces of the initial state when the start of the run moves a node of the spring

    The rigid body puts its master, node 1, at the centre of mass (``icog = 1``) after the spring has its length. The elongation of
    0.5 divided by the increment 1e-300 of these forces gave velocities of 1e300."""
    from crashproof.explicit.rigid import RigidBody
    X = np.array([[0., 0., 0.], [10., 0., 0.], [11., 0., 0.], [11., 1., 0.], [11., 0., 1.]])
    blk = Spring4([[0, 1]], 0., SpringLaw(K=1000., C=0.01))
    m = CrashModel(X0=X, rot=np.ones(5, bool), blocks=[blk], T=1e-4, added_mass=np.full(5, 1e-3),
                   rigid=[RigidBody(1, [2, 3, 4], mass=1e-4, J=(1e-2, 1e-2, 1e-2, 0., 0., 0.))],
                   prescribed=[Prescribed([0], tuple(range(6)))])
    s = CrashSolver(m)
    s.step()
    assert 0.1 < float(blk.dl[0]) < 1. and 0. < float(s.v.abs().max()) < 1e3 and torch.isfinite(s.a).all()


def test_abaqus_reader(tmp_path):
    r"""``*SPRING`` and ``*DASHPOT`` of the deck of ``verif/crash/springs`` become massless
    ``Spring4``.

    Stiffness, damping and the nonlinear table are those of the deck. The time steps equal the
    closed forms of a spring and dashpot on the same nodes and of two free masses (1e-12 relative).
    An element type that Abaqus/Explicit does not have (``SPRING2``) raises."""
    import make_deck
    from crashproof.explicit.from_abaqus import model_from_abaqus
    p = os.path.join(str(tmp_path), 'springs.inp')
    open(p, 'w').write(make_deck.deck())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_abaqus(p)
    sp = {b.abaqus_label.split(':')[0]: b for b in m.blocks if isinstance(b, Spring4)}
    assert sorted(sp) == ['DA', 'SA', 'SC', 'SN'] and all(b.mass == 0. for b in sp.values())
    assert sp['SA'].law.K == 1000. and sp['DA'].law.C == 0.5 and sp['SC'].law.K == 500.
    x, y = sp['SN'].law.fct
    assert list(x) == [-2., -1., 0., 1., 2., 3.] and y[-1] == 6000.
    s = CrashSolver(m)
    for _ in range(50):
        s.step()
    assert torch.isfinite(s.u).all() and s.dt > 0
    # spring and dashpot on the same nodes (A): the step of the combined element
    da = float(sp['SA'].stable_dt_current(s)[0])
    q = 1. / 1e-3 + 1. / 1e-3                         # the fixed node 1 has a point mass
    assert da == pytest.approx(2. / (math.sqrt(1000. * q + (0.25 * q) ** 2) + 0.25 * q), rel=1e-12)
    assert float(sp['DA'].stable_dt_current(s)[0]) == pytest.approx(da, rel=1e-14)
    # two free masses (C): the step of the relative coordinate, 2 / sqrt(k (1/m4 + 1/m5))
    dc = float(sp['SC'].stable_dt_current(s)[0])
    assert dc == pytest.approx(2. / math.sqrt(500. * (1. / 1e-3 + 1. / 2e-3)), rel=1e-12)
    # Abaqus/Standard-only types are errors
    bad = make_deck.deck().replace('TYPE=SPRINGA, ELSET=SC', 'TYPE=SPRING2, ELSET=SC')
    open(p, 'w').write(bad)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(Exception):
            model_from_abaqus(p)


def test_radioss_type4_without_mass(tmp_path):
    r"""``/PROP/SPRING`` with mass 0 (rejected before) is read as a massless Spring4"""
    import warnings
    from crashproof.explicit.spring import springs_from_deck
    from crashproof.radioss import read_starter
    from test_spring import DECK
    fn = tmp_path / 'springs_0000.rad'
    fn.write_text(DECK.replace('                0.02                                       0',
                               '                   0                                       0', 1))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        deck = read_starter(str(fn))
    blocks, rot = springs_from_deck(deck)
    assert isinstance(blocks[0], Spring4) and blocks[0].mass == 0. and blocks[0].massless


def _torsion(laws13, m1=1e-3, I1=1e-4, w0=50., T=2e-2, dtf=0.9):
    r"""Massless Spring13 between a clamped node 0 and node 1; node 1 gets the mass ``m1`` and
    the rotary inertia ``I1`` from a stiffness-free massive Spring13 between node 1 and a clamped
    node 2 (half of its mass and inertia at each end)"""
    from crashproof.explicit.spring import Spring13
    X = np.array([[0., 0., 0.], [10., 0., 0.], [20., 0., 0.]])
    zero = [SpringLaw(K=0.) for _ in range(6)]
    carrier = Spring13([[1, 2]], 2 * m1, 2 * I1, zero)
    blk = Spring13([[0, 1]], 0., 0., laws13)
    w = np.zeros((3, 3))
    w[1, 0] = w0
    model = CrashModel(X0=X, blocks=[blk, carrier], rot=np.ones(3, bool), w0=w, T=T, dt_factor=dtf,
                       prescribed=[Prescribed([0, 2], (0, 1, 2, 3, 4, 5))])
    s = CrashSolver(model)
    ts, th = [0.], [0.]
    while s.t < T * (1 - 1e-12):
        s.step()
        ts.append(s.t)
        th.append(float(s.th[1, 0]))
    return s, blk, np.array(ts), np.array(th)


def test_massless_spring13_torsion():
    r"""Massless TYPE13 spring (mass = inertia = 0): time step from the rotary inertia of its
    node, 2 / sqrt(k_r / I) (before: mass and inertia clamped to 1e-20, a step of ~1e-12), and
    the torsional oscillator solution"""
    kx, kr, I1, m1, w0 = 1e3, 2e3, 1e-4, 1e-3, 50.
    laws = [SpringLaw(K=kx), SpringLaw(K=0.), SpringLaw(K=0.), SpringLaw(K=kr), SpringLaw(K=0.5 * kr),
            SpringLaw(K=0.5 * kr)]
    s, blk, t, th = _torsion(laws, m1, I1, w0, T=0.2)
    assert blk.massless and blk.mass == 0. and blk.inertia == 0.
    wr, wt = math.sqrt(kr / I1), math.sqrt(kx / m1)
    assert wr > wt
    assert s.dt == pytest.approx(0.9 * 2. / wr, rel=1e-12)
    n = len(th)
    assert np.abs(th).max() < 2.35 * w0 / wr
    assert np.abs(th[3 * n // 4:]).max() < 1.02 * np.abs(th[:n // 4]).max()    # not growing
    s, blk, t, th = _torsion(laws, m1, I1, w0, T=3e-3, dtf=0.05)
    assert np.abs(th - w0 / wr * np.sin(wr * t)).max() / (w0 / wr) < 1e-2     # phase error of dt


def test_massless_spring13_translation_bound_and_errors():
    r"""Massless ``Spring13``: the time step is the smaller of the translational and rotational
    limits.

    `2 / \sqrt{k_t / m}` with the largest translational stiffness and `2 / \sqrt{(k_r + L^2 k_y) /
    I}` (1e-12 relative); the translations govern here. A negative mass raises a ``ValueError``; a
    spring with inertia but no mass is not massless and gets a mass of 1e-20."""
    from crashproof.explicit.spring import Spring13
    kx, ky, m1, I1 = 4e3, 1e3, 1e-3, 1.
    laws = [SpringLaw(K=kx), SpringLaw(K=ky), SpringLaw(K=ky), SpringLaw(K=1.), SpringLaw(K=1.),
            SpringLaw(K=1.)]
    s, blk, t, th = _torsion(laws, m1, I1, 0., T=1e-4)
    # translations govern: k_t = max(kx, ky, kz); rotations: k_r = 1 + L^2 ky with I = 1
    dtt = 2. / math.sqrt(kx / m1)
    dtr = 2. / math.sqrt((1. + 100. * ky) / I1)
    assert float(blk.stable_dt()[0]) == pytest.approx(min(dtt, dtr), rel=1e-12)
    with pytest.raises(ValueError):
        Spring13([[0, 1]], -1., 0., laws)
    b = Spring13([[0, 1]], 0., 1e-3, laws)                     # only one zero: clamped as before
    assert not b.massless and b.mass == 1e-20
