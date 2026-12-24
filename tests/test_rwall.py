"""Planar rigid wall (:mod:`crashproof.explicit.rwall`) and added masses (:mod:`crashproof.explicit.admas`).

Point masses without elements (a block that only gives the increment) thrown at a wall:

- fixed sliding wall with an inclined normal: the normal velocity is removed in one increment
  (perfectly plastic impact), the tangential velocity is kept, the energy taken by the wall is
  the normal kinetic energy 1/2 m v_n^2 and the normal impulse m v_n;
- tied wall: the node stops; friction wall: one impact removes mu |v_n| of tangential speed
  (Coulomb limit on the impulse), and a node pressed by a constant force F slides with the
  deceleration mu F / m and then sticks;
- moving wall of mass M and velocity V hitting free masses at rest: the wall slows to
  M V / (M + m) (perfectly plastic impact), the node leaves at V (OpenRadioss kinematic wall),
  so the momentum grows by m (V - V') per impact; the energy taken by the wall closes the
  balance; a wall of zero mass keeps its velocity;
- secondary-node selection by distance and exclusion group; reading /RWALL/PLANE and /ADMAS
  from a deck (verif/crash/rwall/deck, compared with OpenRadioss in or_rwall_compare.py).
"""
import os
import sys
import warnings

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from crashproof.explicit.admas import admas_to_added_mass, grnod_indices  # noqa: E402
from crashproof.explicit.model import CrashModel, Load  # noqa: E402
from crashproof.explicit.rwall import RigidWallPlane, rwalls_from_deck  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.radioss import read_starter  # noqa: E402

DT = 1e-4


class FixedStep:
    """No element; gives the increment DT"""

    def setup(self, s):
        self.nn, self.dev, self.dtype = s.nn, s.dev, s.dtype
        self.eint = torch.zeros(1, dtype=s.dtype)

    def masses(self, scale):
        z = torch.zeros(self.nn, dtype=self.dtype)
        return z, z.clone()

    def stable_dt(self):
        return torch.full((1,), DT / 0.9, dtype=self.dtype)

    def forces(self, s, dt):
        pass


def we(s):
    """Energy taken by the rigid walls (minus their work; part of ALLWK in the solver)"""
    return -sum(w.work for w in s.model.walls)


def solve(X0, v0, mass, walls, T, loads=()):
    model = CrashModel(X0=np.asarray(X0, float), blocks=[FixedStep()], walls=list(walls),
                       v0=np.asarray(v0, float),
                       added_mass=np.asarray(mass, float), loads=list(loads), T=T)
    s = CrashSolver(model)
    s.run()
    return s


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def test_fixed_wall_sliding_plastic_impact():
    r"""A point mass on an inclined sliding wall loses its normal velocity and
    keeps the tangential one.

    The wall takes the energy `m v_n^2 / 2` and the impulse `m v_n`; the closed form of the plastic
    impact is met to round-off (1e-12 to 1e-14). The node does not cross the wall."""
    n = unit([0.3, -0.2, 1.0])
    t1 = unit(np.cross(n, [1., 0., 0.]))
    vn, vt, m = -2.0, 1.5, 3.0
    x0 = 0.01 * n + 0.2 * t1
    v0 = vn * n + vt * t1
    w = RigidWallPlane(M1=n, nodes=[0], slide=0)
    s = solve([x0], [v0], [m], [w], T=0.02)
    v = s.v[0].numpy()
    assert abs(v @ n) < 1e-14
    assert np.allclose(v, vt * t1, atol=1e-14)
    assert abs(we(s) - 0.5 * m * vn ** 2) < 1e-12
    assert np.allclose(w.history()['IN'], m * vn * n, atol=1e-13)
    assert np.allclose(w.history()['IT'], 0., atol=1e-13)
    assert abs(s.E['ALLKE'] + we(s) - 0.5 * m * (vn ** 2 + vt ** 2)) < 1e-12
    # the node stops in front of the wall (no penetration)
    assert (s.X0[0] + s.u[0]).numpy() @ n >= -1e-15


def test_fixed_wall_tied():
    r"""A point mass on a tied wall stops, and the wall takes all its kinetic energy (1e-12).

    The tangential impulse is `m v_t` to 1e-13."""
    m = 2.0
    w = RigidWallPlane(M=(0., 0., 1.), M1=(0., 0., 2.), nodes=[0], slide=1)
    s = solve([[0., 0., 1.05]], [[1., 0.5, -3.]], [m], [w], T=0.05)
    assert np.allclose(s.v[0].numpy(), 0., atol=1e-15)
    assert abs(we(s) - 0.5 * m * (1. + 0.25 + 9.)) < 1e-12
    assert np.allclose(w.history()['IT'], [m * 1., m * 0.5, 0.], atol=1e-13)


def test_friction_single_impact_and_sticking():
    r"""One impact on a friction wall removes `mu |v_n|` of tangential speed, or
    all of it if it is less.

    One node slips and one sticks; the velocities agree with the closed form to round-off (1e-14)."""
    mu, m = 0.2, 1.0
    w = RigidWallPlane(M1=(0., 0., 1.), nodes=[0, 1], slide=2, fric=mu)
    # node 0: |v_t| = 1 > mu |v_n| = 0.4 -> slips, loses 0.4; node 1: |v_t| = 0.3 -> sticks
    s = solve([[0., 0., 0.01], [1., 0., 0.01]], [[0.6, 0.8, -2.], [0.3, 0., -2.]], [m, m],
              [w], T=0.01)
    assert np.allclose(s.v[0].numpy(), [0.6 * 0.6, 0.8 * 0.6, 0.], atol=1e-14)
    assert np.allclose(s.v[1].numpy(), 0., atol=1e-15)


def test_friction_deceleration_under_load():
    r"""A node pressed on the wall by a force `F` slides with the deceleration
    `mu F / m`, then sticks.

    The velocities agree with the closed form to 1e-12, and the sliding distance with
    `v0^2 / (2 mu F / m)` to 1e-3. The wall takes the initial kinetic energy (1e-12); ALLKE keeps
    only the full-step term `m (F dt / 2m)^2 / 2` of the resting node."""
    mu, m, F, vt0 = 0.3, 1.0, 5.0, 0.5
    w = RigidWallPlane(M1=(0., 0., 1.), nodes=[0], slide=2, fric=mu)
    load = Load(nodes=np.array([0]), dof=2, value=-F)
    T = 0.2
    s = CrashSolver(CrashModel(X0=np.array([[0., 0., 0.]]), blocks=[FixedStep()], walls=[w], v0=np.array([[vt0, 0., 0.]]),
                               added_mass=np.array([m]), loads=[load], T=T))
    vx = []
    while s.t < T * (1 - 1e-12):
        s.step()
        vx.append(float(s.v[0, 0]))
    vx = np.array(vx)
    decel = mu * F / m
    t = DT * np.arange(1, len(vx) + 1)
    # slides with the Coulomb deceleration, then sticks (t_stop = vt0 / decel = 1/3 s > T)
    exact = vt0 - decel * (t - 0.5 * DT)
    assert np.max(abs(vx - exact)) < 1e-12
    w2 = RigidWallPlane(M1=(0., 0., 1.), nodes=[0], slide=2, fric=mu)
    s2 = CrashSolver(CrashModel(X0=np.array([[0., 0., 0.]]), blocks=[FixedStep()], walls=[w2], v0=np.array([[vt0, 0., 0.]]),
                                added_mass=np.array([m]), loads=[load], T=0.4))
    s2.run()
    assert abs(float(s2.v[0, 0])) < 1e-15
    assert abs(float(s2.u[0, 0]) - vt0 ** 2 / (2 * decel)) < 1e-3 * vt0 ** 2 / (2 * decel)
    # the wall takes the initial kinetic energy (friction dissipation), to round-off
    assert abs(we(s2) - 0.5 * m * vt0 ** 2) < 1e-12
    # ALLKE keeps 1/2 m (F dt / 2 m)^2: the full-step velocity v + dt/2 a of a node resting on
    # the wall under the load (the wall cancels the velocity, not the acceleration)
    assert abs(s2.E['ALLKE'] - 0.5 * m * (F * DT / (2 * m)) ** 2) < 1e-15


def test_friction_filter_alpha_one_is_unfiltered():
    r"""The friction filter with a coefficient of 1 gives the same velocity as no filter (1e-15)."""
    kw = dict(M1=(0., 0., 1.), nodes=[0], slide=2, fric=0.3)
    load = Load(nodes=np.array([0]), dof=2, value=-5.)
    res = []
    for w in (RigidWallPlane(**kw), RigidWallPlane(ifq=1, ffac=1.0, **kw)):
        s = CrashSolver(CrashModel(X0=np.array([[0., 0., 0.]]), blocks=[FixedStep()], walls=[w], v0=np.array([[0.5, 0.2, 0.]]),
                                   added_mass=np.array([1.]), loads=[load], T=0.05))
        s.run()
        res.append(s.v[0].numpy())
    assert np.allclose(res[0], res[1], atol=1e-15)


def test_moving_wall_plastic_impact_and_momentum():
    r"""A wall of mass `M` hits two masses at rest: after each impact its
    velocity is `M V / (M + m)`.

    Each mass leaves at the wall velocity before its impact (OpenRadioss kinematic wall), so the
    momentum grows by `m (V - V')`. The velocities agree to 1e-12, and the energy with that taken by
    the wall closes to 1e-9."""
    M, V, m1, m2 = 10.0, 3.0, 2.0, 2.0
    # wall node 0 at z = 0 moving +z; free masses at rest at 0.05 and 0.1
    X0 = [[0., 0., 0.], [0., 1., 0.05], [0.5, 1., 0.1]]
    w = RigidWallPlane(M1=(0., 0., 1.), node=0, mass=M, v0=(0., 0., V), d_search=0.2)
    s = solve(X0, np.zeros((3, 3)), [0., m1, m2], [w], T=0.1)
    assert s.mass[0] == M
    assert list(w.slaves.numpy()) == [1, 2]
    V1 = M * V / (M + m1)                  # after the first impact
    V2 = M * V1 / (M + m1 + m2 - m1)       # second impact: wall mass M, node m2
    vz = s.v[:, 2].numpy()
    assert abs(vz[0] - V2) < 1e-12
    assert abs(vz[1] - V) < 1e-12 and abs(vz[2] - V1) < 1e-12
    p = float((s.mass * s.v[:, 2]).sum())
    assert abs(p - (M * V + m1 * (V - V1) + m2 * (V1 - V2))) < 1e-11
    ke0 = 0.5 * M * V ** 2
    assert abs(s.E['ALLKE'] + we(s) - ke0) < 1e-9 * ke0
    assert we(s) > 0.


def test_moving_wall_zero_mass_keeps_velocity():
    r"""A wall of zero mass keeps its velocity through an impact, and the node
    leaves with it (1e-15)."""
    w = RigidWallPlane(M1=(0., 0., 1.), node=0, mass=0., v0=(0., 0., 2.), nodes=[1])
    s = solve([[0., 0., 0.], [0., 0., 0.05]], np.zeros((2, 3)), [0., 1.], [w], T=0.05)
    assert abs(float(s.v[0, 2]) - 2.) < 1e-15
    assert abs(float(s.v[1, 2]) - 2.) < 1e-15
    assert abs(float(s.u[0, 2]) - 0.1) < 1e-12


def test_secondary_selection():
    r"""Secondary nodes: those within ``d_search`` in front of the wall and
    those listed, minus the excluded."""
    X0 = np.array([[0., 0., -0.1], [0., 0., 0.], [0., 0., 0.05], [0., 0., 0.2], [0., 0., 0.3],
                   [0., 0., 0.1]])
    w = RigidWallPlane(M1=(0., 0., 1.), d_search=0.2, exclude=[5], nodes=[4])
    solve(X0, np.zeros((6, 3)), np.ones(6), [w], T=DT)
    assert list(w.slaves.numpy()) == [1, 2, 3, 4]


def test_deck_reading():
    r"""``/RWALL/PLANE`` and ``/ADMAS`` of the deck ``RWNODES_0000.rad`` against
    the values on its cards."""
    path = os.path.join(ROOT, 'verif', 'crash', 'rwall', 'deck', 'RWNODES_0000.rad')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        deck = read_starter(path)
    am = admas_to_added_mass(deck)
    ids = list(deck.node_id)
    expect = {1: 1., 2: 1., 3: 1., 4: 1., 10: 0., 11: 2., 12: 2., 13: 1.}
    assert all(am[ids.index(k)] == v for k, v in expect.items())
    walls = rwalls_from_deck(deck)
    assert sorted(walls) == [1, 2, 3, 4, 5]
    assert [walls[k].slide for k in (1, 2, 3, 4, 5)] == [0, 1, 2, 2, 0]
    assert walls[3].fric == 0.3 and walls[4].ifq == 1 and walls[4].ffac == 0.5
    w5 = walls[5]
    assert ids[w5.node] == 10 and w5.mass == 10. and np.allclose(w5.v0, [0, 0, 3])
    assert w5.d_search == 0.2 and [ids[i] for i in w5.exclude] == [13]
    assert [ids[i] for i in grnod_indices(deck, 20)] == [11, 12]


DECK_PARTS = """/BEGIN
PARTS
      2026         0
                  kg                   m                   s
                  kg                   m                   s
/NODE
         1                 0.0                 0.0                 0.0
         2                 1.0                 0.0                 0.0
         3                 1.0                 1.0                 0.0
         4                 0.0                 1.0                 0.0
         5                 2.0                 0.0                 0.0
         6                 2.0                 1.0                 0.0
/SHELL/1
         1         1         2         3         4
/SH3N/2
         2         2         5         6
/GRPART/PART/9
two parts
         1         2
/ADMAS/3/1
group, volume weighted
                 3.0         9         0
/ADMAS/6/2
per part, area weighted
                 1.5         2         1
/ADMAS/7/3
final mass of part 1
                 5.0         1         0
/END
"""


def test_admas_parts(tmp_path):
    r"""``/ADMAS`` types 3, 6 and 7 on parts against nodal masses computed by hand (1e-14).

    The total added mass is 3 + 1.5 + 4 kg to 1e-13."""
    p = tmp_path / 'PARTS_0000.rad'
    p.write_text(DECK_PARTS)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        deck = read_starter(str(p))
    # structural masses: part 1 = 1 kg (0.25 per node), part 2 = 0.5 kg on nodes 2, 5, 6
    pm = {1: np.array([.25, .25, .25, .25, 0., 0.]), 2: np.array([0., 1., 0., 0., 1., 1.]) / 6.}
    am = admas_to_added_mass(deck, part_nodal_mass=pm)
    # /ADMAS/3: 3 kg shared 2:1 between parts 1 and 2; /ADMAS/6: 1.5 kg on part 2 by area,
    # a third per node; /ADMAS/7: part 1 final mass 5 kg -> 4 kg added
    exp = 2. * pm[1] / 1. + 1. * pm[2] / 0.5 + np.array([0., .5, 0., 0., .5, .5]) + 4. * pm[1]
    assert np.allclose(am, exp, atol=1e-14)
    assert abs(am.sum() - (3. + 1.5 + 4.)) < 1e-13


def test_penalty_form_rejected(tmp_path):
    r"""The penalty form of ``/RWALL/PLANE`` raises ``NotImplementedError``."""
    p = tmp_path / 'PEN_0000.rad'
    p.write_text("/BEGIN\nPEN\n      2026         0\n\n\n/NODE\n         1"
                 "                 0.0                 0.0                 1.0\n"
                 "/RWALL/PLANE/1\nw\n                   0         0         0         1\n \n"
                 "                 0.0                 0.0                 0.0\n"
                 "                 0.0                 0.0                 1.0\n/END\n")
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        deck = read_starter(str(p))
    with pytest.raises(NotImplementedError):
        rwalls_from_deck(deck)
