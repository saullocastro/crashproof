"""Cylindrical, spherical and parallelogram rigid walls (:mod:`crashproof.explicit.rwall_shapes`).

Point masses without elements (a block that only gives the increment):

- a mass thrown at a fixed sliding sphere along a line through its centre stops at the surface
  (normal impulse m v, energy taken 1/2 m v^2); thrown off-centre it keeps the tangential part of
  its velocity at the contact point;
- a bead released near the top of a fixed frictionless horizontal cylinder under gravity slides
  on it and leaves it at cos(theta) = 2/3 (from rest at the top; the classical result), with the
  energy balance of the kinematic wall;
- friction on the cylinder: a mass pressed on it by a radial force slides with the deceleration
  mu F / m and sticks; tied: the node stops;
- a moving sphere of mass M hitting a free mass: perfectly plastic impact M V / (M + m);
- parallelogram: a mass over the parallelogram is stopped, a mass beside it passes; the normal
  is (M1 - M) x (M2 - M);
- secondary selection by search distance; reading the cards of a deck.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from crashproof.explicit.model import CrashModel, Load  # noqa: E402
from crashproof.explicit.rwall_shapes import (RigidWallCylinder, RigidWallParallelogram,  # noqa: E402
                                            RigidWallSphere, rwalls_shapes_from_deck)
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.radioss import read_starter  # noqa: E402

DT = 1e-4


class FixedStep:
    """No element; gives the increment DT"""

    def __init__(self, dt=DT):
        self.dt = dt

    def setup(self, s):
        self.nn, self.dev, self.dtype = s.nn, s.dev, s.dtype
        self.eint = torch.zeros(1, dtype=s.dtype)

    def masses(self, scale):
        z = torch.zeros(self.nn, dtype=self.dtype)
        return z, z.clone()

    def stable_dt(self):
        return torch.full((1,), self.dt / 0.9, dtype=self.dtype)

    def forces(self, s, dt):
        pass


def model(X0, v0, mass, walls, T, loads=(), dt=DT):
    return CrashModel(X0=np.asarray(X0, float), blocks=[FixedStep(dt)], walls=list(walls),
                      v0=np.asarray(v0, float), added_mass=np.asarray(mass, float),
                      loads=list(loads), T=T)


def solve(*a, **k):
    s = CrashSolver(model(*a, **k))
    s.run()
    return s


def test_sphere_head_on_and_oblique():
    r"""Masses thrown at a fixed frictionless sphere, head-on and off-centre, against closed forms.

    The head-on mass stops at the surface (to two increments of travel). The off-centre one
    keeps the tangential part of its velocity and leaves along the tangent. The wall takes the normal
    kinetic energy and the normal impulse of both masses. The node is stopped where its path meets the
    sphere, so all of this holds to round-off (1e-10)."""
    R = 0.5
    w = RigidWallSphere(diameter=2 * R, M=(0., 0., 0.), nodes=[0, 1])
    # node 0 along the x axis towards the centre; node 1 offset by h: contact normal at angle asin(h/R)
    h = 0.3
    X0 = [[1.0, 0., 0.], [1.0, h, 0.]]
    v0 = [[-2., 0., 0.], [-2., 0., 0.]]
    s = solve(X0, v0, [1., 1.], [w], 0.5)
    v = s.v.numpy()
    x = (s.X0 + s.u).numpy()
    assert np.allclose(v[0], 0., atol=1e-12)
    assert abs(np.linalg.norm(x[0]) - R) < 2. * DT * 2.
    # oblique: the normal at the contact point n = (sqrt(R^2 - h^2), h, 0)/R; the velocity left is
    # the tangential part of (-2, 0, 0)
    n = np.array([math.sqrt(R * R - h * h), h, 0.]) / R
    vt = np.array([-2., 0., 0.]) - (-2. * n[0]) * n
    assert abs(np.linalg.norm(v[1]) - np.linalg.norm(vt)) / np.linalg.norm(vt) < 1e-10
    # energy: the wall takes the normal kinetic energy
    e_n = 0.5 * 4. + 0.5 * (2. * n[0]) ** 2
    assert abs(-w.work - e_n) / e_n < 1e-10
    # impulse of the head-on node: m v along x
    assert abs(w.imp_n[0].item() - (-2. - 2. * n[0] ** 2)) < 1e-10


def test_bead_leaves_cylinder_at_two_thirds():
    r"""Frictionless bead on top of a horizontal cylinder (axis y), gravity -z, released at a small angle

    It leaves at `\cos\theta = \tfrac23 \cos\epsilon`. The wall corrects the radial velocity in steps `\delta v \le \tfrac12
    \omega^2 R\, dt`; the last correction comes early by the time in which the falling contact force,
    `m c\, \tau` before the end with `c = 3 g \omega \sin\theta`, still gives such a step: `\tau = \sqrt{8 \delta v / (3 c)}`."""
    R, g, m = 1.0, 9.81, 1.0
    w = RigidWallCylinder(M1=(0., 1., 0.), diameter=2 * R, M=(0., 0., 0.), nodes=[0])
    eps = 0.1
    X0 = [[R * math.sin(eps), 0., R * math.cos(eps)]]
    dt = 2e-4
    mdl = model(X0, [[0., 0., 0.]], [m], [w], 2.0, loads=[Load([0], 2, -m * g)], dt=dt)
    s = CrashSolver(mdl)
    left, r = None, R
    while s.t < mdl.T * (1 - 1e-12) and r < 1.01 * R:
        s.step()
        x = (s.X0 + s.u)[0].numpy()
        r = math.hypot(x[0], x[2])
        if w.ncontact:
            left = x[2] / r
            ke, drop = s.E['ALLKE'], m * g * (R * math.cos(eps) - x[2])
    assert r >= 1.01 * R                                  # it has left
    cos = 2. / 3. * math.cos(eps)
    sin, om = math.sqrt(1. - cos ** 2), math.sqrt(g * cos / R)
    tau = math.sqrt(8. * 0.5 * om ** 2 * R * dt / (3. * 3. * g * om * sin))
    assert -sin * om * dt < left - cos < sin * om * tau
    # the drop feeds the kinetic energy; the corrections take (om dt)^2 of it per increment, in sum
    # dt int om^2 dt = 2e-4 (om grows as exp(t sqrt(g / R)))
    assert abs(ke - drop) / drop < dt * om ** 2 / (2. * math.sqrt(g / R)) * 1.5


def test_cylinder_friction_deceleration_and_tied():
    r"""Mass on the cylinder surface at the top, pressed by F towards the axis, sliding along the axis

    The velocity is that of the half step, `V - \mu F / m\, (t - dt/2)`, to round-off, until the mass sticks."""
    R, m, F, mu, V = 0.5, 2., 10., 0.3, 1.0
    w = RigidWallCylinder(M1=(0., 1., 0.), diameter=2 * R, nodes=[0], slide=2, fric=mu)
    X0 = [[0., 0., R]]
    T = 0.8                                               # beyond the stop at 0.667
    s = CrashSolver(model(X0, [[0., V, 0.]], [m], [w], T, loads=[Load([0], 2, -F)]))
    hist = []
    while s.t < T * (1 - 1e-12):
        s.step()
        hist.append((s.t, float(s.v[0, 1])))
    t, vy = np.array(hist).T
    dec = mu * F / m
    tstop = V / dec
    i = np.searchsorted(t, 0.5 * tstop)
    assert abs(vy[i] - (V - dec * (t[i] - 0.5 * s.dt))) < 1e-11
    rest = vy[t > tstop + 2. * s.dt]
    assert len(rest) > 100 and np.all(np.abs(rest) < 1e-9)
    # the node stays on the surface
    x = (s.X0 + s.u)[0].numpy()
    assert abs(math.hypot(x[0], x[2]) - R) < 1e-6
    # tied: stops at once
    w2 = RigidWallCylinder(M1=(0., 1., 0.), diameter=2 * R, nodes=[0], slide=1)
    s2 = solve(X0, [[0.3, V, -1.]], [m], [w2], 0.01)
    assert np.allclose(s2.v.numpy(), 0., atol=1e-12)


def test_moving_sphere_plastic_impact():
    r"""A moving sphere of mass M hits a free mass m: perfectly plastic impact, common velocity
    ``M V / (M + m)`` (momentum balance, to 1e-12 of V); the mass does not fall behind the wall."""
    M, m, V = 10., 1., 3.
    # node 0 = wall node (centre), node 1 = free mass on the x axis
    w = RigidWallSphere(diameter=1.0, node=0, mass=M, v0=(V, 0., 0.), nodes=[1])
    X0 = [[0., 0., 0.], [1.0, 0., 0.]]
    s = solve(X0, [[0., 0., 0.]] * 2, [0., m], [w], 0.5)
    vw = float(s.v[0, 0])
    assert abs(vw - M * V / (M + m)) / V < 1e-12
    assert float(s.v[1, 0]) >= vw - 1e-12


def test_parallelogram_inside_outside():
    r"""A mass over the parallelogram is stopped and a mass beside it passes with its velocity
    unchanged.

    Exchanging the two corners flips the normal ``(M1 - M) x (M2 - M)``: a mass that comes from
    below is then stopped at the plane, to two increments of travel (2e-4)."""
    # square 0 <= x, y <= 1 at z = 0, normal +z
    w = RigidWallParallelogram(M1=(1., 0., 0.), M2=(0., 1., 0.), M=(0., 0., 0.), nodes=[0, 1])
    X0 = [[0.5, 0.5, 0.2], [1.5, 0.5, 0.2]]
    v0 = [[0., 0., -1.], [0., 0., -1.]]
    s = solve(X0, v0, [1., 1.], [w], 0.5)
    v = s.v.numpy()
    assert np.allclose(v[0], 0., atol=1e-12)
    assert np.allclose(v[1], [0., 0., -1.])
    # reversed corner order flips the normal (-z): a node coming from below is stopped
    w2 = RigidWallParallelogram(M1=(0., 1., 0.), M2=(1., 0., 0.), M=(0., 0., 0.), nodes=[0])
    s2 = solve([[0.5, 0.5, -0.2]], [[0., 0., 1.]], [1.], [w2], 0.5)
    assert np.allclose(s2.v.numpy()[0], 0., atol=1e-12)
    assert -2e-4 < float(s2.u[0, 2]) - 0.2 <= 0.


# start velocity along the normal, start distance / (|v| dt), final (vx, vz) in OpenRadioss for a fixed wall that
# slides freely, with friction 0.3 and tied; case walls and wallopt of verif/crash/conventions, start vx = 0.7
BEHIND = [(-1., 0.5, (0.7, 0.), (0.4, 0.), (0., 0.)),
          (-1., -0.5, (0.7, 1.5), (0., 1.5), (0., 1.5)),
          (-1., -1.1, (0.7, -1.), (0.7, -1.), (0.7, -1.)),
          (1., -1.1, (0.7, 1.), (0.7, 1.), (0.7, 1.)),
          (1., -2.5, (0.7, 1.5), (0.55, 1.5), (0., 1.5)),
          (3., -3.5, (0.7, 4.5), (0.25, 4.5), (0., 4.5))]


@pytest.mark.parametrize('slide', [0, 2, 1])
def test_parallelogram_returns_nodes_from_behind(slide):
    r"""Nodes caught behind a parallelogram are moved back onto its plane: velocities of OpenRadioss (1e-5)

    Six unit masses with a velocity 0.7 along the wall, before and behind it, after six increments. A node
    0.5 increments behind that moves on is caught in the second increment, 1.5 increments behind, and gets 1.5
    times its speed towards the plane; one that is 1.1 behind is not caught, as no node behind the wall is in
    the first increment. The friction limit is 0.3 times the whole normal impulse, e.g. `0.7 - 0.3 (4.5 - 3) = 0.25`."""
    dt = 1e-4
    X0 = [[0.1 * (i + 1), 0.5, c[1] * abs(c[0]) * dt] for i, c in enumerate(BEHIND)]
    v0 = [[0.7, 0., c[0]] for c in BEHIND]
    w = RigidWallParallelogram(M1=(1., 0., 0.), M2=(0., 1., 0.), nodes=range(len(X0)), slide=slide, fric=0.3)
    m = model(np.array(X0), np.array(v0), np.ones(len(X0)), [w], 6 * dt)
    s = CrashSolver(m)
    for _ in range(6):
        s.step(dt)
    ref = np.array([c[2 + {0: 0, 2: 1, 1: 2}[slide]] for c in BEHIND])
    assert np.abs(s.v.numpy()[:, [0, 2]] - ref).max() < 1e-5


def test_parallelogram_node_passing_the_border_is_released():
    """A node sliding on the wall beyond its border falls off (the d0 > -tol test)"""
    w = RigidWallParallelogram(M1=(1., 0., 0.), M2=(0., 1., 0.), nodes=[0])
    m, g = 1., 9.81
    s = solve([[0.9, 0.5, 0.]], [[1., 0., 0.]], [m], [w], 0.5, loads=[Load([0], 2, -m * g)])
    x = (s.X0 + s.u)[0].numpy()
    assert x[0] > 1.3 and x[2] < -0.1


def test_search_distance_selection():
    r"""Secondary nodes selected by the search distance, against the distances worked out by hand.

    Only nodes outside the wall and nearer than ``d_search`` to its surface are taken; a node inside
    the wall and an excluded node are not (cylinder and sphere)."""
    X0 = np.array([[0., 0., 0.6], [0., 0., 0.75], [0., 0., 0.4], [0., 5., 0.55]])
    w = RigidWallCylinder(M1=(0., 1., 0.), diameter=1.0, d_search=0.2, exclude=[3])
    s = CrashSolver(model(X0, np.zeros_like(X0), np.ones(4), [w], 1e-3))
    assert w.slaves.tolist() == [0]
    w = RigidWallSphere(diameter=1.0, d_search=0.3)
    s = CrashSolver(model(X0, np.zeros_like(X0), np.ones(4), [w], 1e-3))
    assert w.slaves.tolist() == [0, 1]


def _f(*v):
    return ''.join('%20s' % repr(float(x)) for x in v)


DECK = '\n'.join([
    '#RADIOSS STARTER', '/BEGIN', 'walls', '      2026         0',
    '%20s%20s%20s' % ('kg', 'm', 's'), '%20s%20s%20s' % ('kg', 'm', 's'),
    '/NODE'] + ['%10d' % (i + 1) + _f(0., 0., i + 1.) for i in range(3)] + [
    '/GRNOD/NODE/1', 'g', '%10d%10d' % (1, 2),
    '/RWALL/CYL/1', 'cyl', '%10d%10d%10d%10d%10d' % (0, 2, 1, 0, 0), _f(0.1, 0.2, 1.0),
    _f(0., 0., 0.), _f(0., 1., 0.),
    '/RWALL/SPHER/2', 'sph', '%10d%10d%10d%10d' % (3, 0, 1, 0), _f(0.) + '%20s' % '' + _f(0.5),
    _f(10., 0., 0., -1.),
    '/RWALL/PARAL/3', 'par', '%10d%10d%10d' % (0, 1, 1), _f(0.), _f(0., 0., 0.), _f(1., 0., 0.),
    _f(0., 1., 0.), '/END', ''])


def test_deck_reading(tmp_path):
    r"""``/RWALL/CYL``, ``/RWALL/SPHER`` and ``/RWALL/PARAL`` of a small starter deck give walls of
    the right class with the values written: sliding option, friction, diameter, search
    distance, axis or corners, mass and velocity of the moving wall, and node group."""
    p = tmp_path / 'W_0000.rad'
    p.write_text(DECK)
    deck = read_starter(str(p))
    w = rwalls_shapes_from_deck(deck)
    assert isinstance(w[1], RigidWallCylinder) and w[1].slide == 2 and w[1].fric == 0.2
    assert w[1].diameter == 1.0 and w[1].d_search == 0.1 and np.allclose(w[1].M1, [0, 1, 0])
    assert isinstance(w[2], RigidWallSphere) and w[2].node == 2 and w[2].mass == 10.
    assert w[2].diameter == 0.5 and np.allclose(w[2].v0, [0, 0, -1])
    assert isinstance(w[3], RigidWallParallelogram) and w[3].slide == 1
    assert np.allclose(w[3].M2, [0, 1, 0]) and w[3].nodes.tolist() == [0, 1]
