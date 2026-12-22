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
    assert err < 5e-3
    e0 = 0.5 * m * v0 ** 2
    assert abs(s.E['ALLKE'] + s.E['ALLIE'] - e0) < 1e-2 * e0


def test_dashpot_decay_and_step():
    c, m, v0 = 0.5, 1e-3, 1000.
    blk = Spring4([[0, 1]], 0., SpringLaw(C=c))
    s, t, u = _oscillator(blk, m, (v0, 0., 0.), T=5e-3, dtf=0.01)
    assert s.dt == pytest.approx(0.01 * 2. * m / c, rel=1e-12)
    uex = v0 * m / c * (1. - np.exp(-c / m * t))
    assert np.abs(u - uex).max() / uex.max() < 0.01


def test_axial_spring_follows_rotation():
    # massless Spring4 with a transverse velocity: the force stays along the line of the nodes
    blk = Spring4([[0, 1]], 0., SpringLaw(K=1000.))
    s, t, u = _oscillator(blk, 1e-3, (0., 3000., 0.), T=5e-3)
    x = s.X0[1] + s.u[1]
    L = float(x.norm())
    assert abs(float(blk.dl[0]) - (L - 10.)) < 1e-12
    assert abs(float(blk.f[0]) - 1000. * (L - 10.)) < 1e-9


def test_massive_spring_unchanged():
    # a spring with its own mass keeps the element step on its mass (no stable_dt_current)
    blk = Spring4([[0, 1]], 2e-3, SpringLaw(K=1000.))
    s, t, u = _oscillator(blk, 1e-3, T=1e-3)
    assert not blk.massless and 'stable_dt_current' not in vars(blk)
    assert float(blk.stable_dt()[0]) == pytest.approx(2e-3 / math.sqrt(2e-3 * 1000.), rel=1e-14)
    with pytest.raises(ValueError):
        Spring4([[0, 1]], -1., SpringLaw(K=1.))


def test_abaqus_reader(tmp_path):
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
