r"""Static friction (stick) of the Type7 friction formulations and of contact pairs read from
Abaqus decks

A block of four nodes pressed on a fixed plate by its weight and pushed sideways by a constant
force below the Coulomb limit must stay where it is. The incremental formulation (``iform=2``,
elastic slip + Coulomb return) holds it; the viscous formulation (``iform=1``, ``|F_t| =
min(mu |F_n|, C |v_t|)``) has no force at zero sliding speed, so the block creeps at the speed
``v = F / C`` for ever. Abaqus' penalty friction is a stick/slip law with elastic slip, so
``*FRICTION`` on a ``*CONTACT PAIR`` maps to ``iform=2`` (the cause of the half slip load of the
bolted lap joint, ``verif/crash/pretension``).
"""
import math
import os
import sys
import warnings

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
ROOT = os.path.join(os.path.dirname(__file__), '..')

from crashproof.explicit.contact import Surface, Type7  # noqa: E402
from crashproof.explicit.model import CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from test_contact import Masses  # noqa: E402


def _block(iform, ratio, mu=0.3, m=1.0, g=50., E=1e7, t1=0.1):
    Xp = np.array([[-10., -10., 0.], [10., -10., 0.], [10., 10., 0.], [-10., 10., 0.]])
    k0 = 0.5 * E * t1
    gap = t1
    p = m * g * gap / (k0 * gap + m * g)          # static penetration of the penalty
    a = 0.2
    Xs = np.array([[-a, -a, gap - p], [a, -a, gap - p], [a, a, gap - p], [-a, a, gap - p]])
    om = math.sqrt(k0 / m)
    dt = 0.05 / om
    plate = Surface(np.array([[0, 1, 2, 3]]), thick=t1, kseg=E * t1)
    ct = Type7(np.arange(4, 8), plate, fric=mu, gap_min=gap, iform=iform)
    T = 200 * 2 * math.pi / om
    model = CrashModel(X0=np.vstack([Xp, Xs]),
                       blocks=[Masses(np.r_[np.ones(4), m * np.ones(4)], dt / 0.9)],
                       contacts=[ct], prescribed=[Prescribed(np.arange(4), (0, 1, 2))],
                       loads=[Load(np.arange(4, 8), 2, -m * g), Load(np.arange(4, 8), 0, ratio * mu * m * g)],
                       T=T)
    s = CrashSolver(model)
    s.run()
    return s, ct, T, mu * g


@pytest.mark.parametrize('iform', [1, 2])
def test_stick_below_coulomb_limit(iform):
    r"""Tangential force 0.5 mu F_n: the incremental law sticks (elastic slip mu g / k_t only),
    the viscous law creeps"""
    s, ct, T, mug = _block(iform, 0.5)
    ux = float(s.u[4:, 0].mean())
    creep = 0.5 * mug * T ** 2 / 2                 # distance of a free slide under the push
    if iform == 2:
        assert abs(ux) < 1e-4 * creep
        assert abs(float(s.v[4:, 0].mean())) < 1e-3 * mug * T
    else:
        assert ux > 1e-3 * creep                   # the viscous law cannot hold the block


@pytest.mark.parametrize('iform', [1, 2])
def test_slide_above_coulomb_limit(iform):
    r"""Tangential force 1.5 mu F_n: both laws slide with the acceleration 0.5 mu g"""
    s, ct, T, mug = _block(iform, 1.5)
    ux = float(s.u[4:, 0].mean())
    assert abs(ux - 0.5 * mug * T ** 2 / 2) < 0.02 * 0.5 * mug * T ** 2 / 2


def test_abaqus_contact_pair_friction_is_incremental():
    r"""``*FRICTION`` of a ``*CONTACT PAIR`` -> ``Type7(iform=2)`` (stick); frictionless pairs
    keep the default"""
    from crashproof.explicit.from_abaqus import model_from_abaqus
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_abaqus(os.path.join(ROOT, 'verif', 'crash', 'pretension', 'lap_xpl.inp'),
                              strict=False)
    assert [c.iform for c in m.contacts] == [2, 2, 2]
