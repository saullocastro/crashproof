"""Penalty contact of :mod:`crashproof.explicit.contact` against closed forms and invariances.

Kernels: closest points (triangle, segment, edges) against brute force, the sorted spatial hash
against the all-pairs test, the deterministic segmented sum against ``index_add_``.

Closed forms (no damping unless stated):

- a mass dropped on a fixed plate with the linear TYPE25 penalty ``k`` stays in contact for half a
  period ``pi sqrt(m / k)`` and rebounds with the impact speed; ``ALLKE + ALLCT`` stays equal to
  the initial kinetic energy;
- the same drop with the non-linear TYPE7 penalty ``F = k g p / (g - p)``: rebound with the impact
  speed and the largest penetration from ``m v0^2 / 2 = k g^2 (s - 1 - ln s)``, ``s = (g - p)/g``;
- a block sliding on a plate under gravity with Coulomb friction decelerates at ``mu g`` and
  stops after ``v0^2 / (2 mu g)`` (TYPE25 incremental friction and TYPE7 viscous friction);
- the frictionless oblique impact of an elastic square (four masses and springs) conserves
  ``ALLKE + ALLIE + ALLCT``;
- the contact forces of a penetrating pair rotate with a rigid rotation of the pair and do not
  change with a rigid translation; they are in force and moment balance;
- a folding strip (truss flap hinged to a fixed strip, self-contact of one surface) lands on the
  strip without passing through it and conserves energy;
- edge-to-edge contact of two crossing plates (a rigid falling plate and a fixed one): contact
  only through the edges, starting at the distance ``t/2`` (square gap at the free edge of the
  main plate), half period ``pi sqrt(M / k)``, rebound with the impact speed.
"""
import math
import warnings
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.contact import (Surface, Type7, Type25, box_candidates,  # noqa: E402
                                       closest_point_segment, closest_point_triangle,
                                       closest_points_edges, segmented_sum)
from crashproof.explicit.model import CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

DT = torch.float64


class Masses:
    """Lumped masses without stiffness (test block)"""

    def __init__(self, m, dt_elem):
        self.m = np.asarray(m, float)
        self.dt_elem = dt_elem

    def setup(self, s):
        self.dev = s.dev
        self.eint = torch.zeros(1, dtype=DT)

    def masses(self, scale):
        m = torch.as_tensor(self.m, dtype=DT)
        return m, torch.zeros_like(m)

    def stable_dt(self):
        return torch.full((1,), self.dt_elem, dtype=DT)

    def forces(self, s, dt):
        pass


class Truss:
    """Geometrically non-linear springs ``f = k (L - L0)`` along the current axis (test block)"""

    def __init__(self, conn, k, dt_elem):
        self.conn = np.asarray(conn)
        self.k = k
        self.dt_elem = dt_elem

    def setup(self, s):
        self.c = torch.as_tensor(self.conn)
        self.L0 = (s.X0[self.c[:, 1]] - s.X0[self.c[:, 0]]).norm(dim=-1)
        self.eint = torch.zeros(len(self.conn), dtype=DT)
        self.nn = s.nn

    def masses(self, scale):
        z = torch.zeros(self.nn, dtype=DT)
        return z, z.clone()

    def stable_dt(self):
        return torch.full((len(self.conn),), self.dt_elem, dtype=DT)

    def forces(self, s, dt):
        x = s.X0 + s.u
        d = x[self.c[:, 1]] - x[self.c[:, 0]]
        L = d.norm(dim=-1)
        f = (self.k * (L - self.L0) / L)[:, None] * d
        s.fint.index_add_(0, self.c[:, 1], f)
        s.fint.index_add_(0, self.c[:, 0], -f)
        self.eint = 0.5 * self.k * (L - self.L0) ** 2


# ------------------------------------------------------------------------------------------------
# kernels
# ------------------------------------------------------------------------------------------------
def test_closest_point_triangle_brute_force():
    r"""Closest points on 300 random triangles against a search on a barycentric grid (120
    divisions).

    The weights sum to 1 and are not negative (-1e-12). The distance never exceeds that of the grid
    (1e-12), and the grid distance is at most 0.05 larger."""
    g = torch.Generator().manual_seed(1)
    m = 300
    a, b, c = (torch.randn(m, 3, generator=g, dtype=DT) for _ in range(3))
    p = 1.5 * torch.randn(m, 3, generator=g, dtype=DT)
    W = closest_point_triangle(p, a, b, c)
    assert torch.allclose(W.sum(1), torch.ones(m, dtype=DT))
    assert (W >= -1e-12).all()
    xc = W[:, 0:1] * a + W[:, 1:2] * b + W[:, 2:3] * c
    dist = (p - xc).norm(dim=1)
    # brute force on a barycentric grid
    n = 120
    u, v = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1))
    keep = u + v <= 1 + 1e-12
    u, v = torch.as_tensor(u[keep]), torch.as_tensor(v[keep])
    pts = (1 - u - v)[None, :, None] * a[:, None] + u[None, :, None] * b[:, None] + v[None, :, None] * c[:, None]
    dmin = (pts - p[:, None]).norm(dim=-1).min(1).values
    assert (dist <= dmin + 1e-12).all()
    assert (dmin - dist).max() < 0.05


def test_closest_point_segment_quad_and_triangle():
    r"""Closest points on a flat square and on a triangle against their known positions: the
    projection inside, the nearest edge point outside.

    The shape functions sum to 1 and interpolate the closest point (``torch.allclose`` default)."""
    xs = torch.tensor([[[0., 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]],
                       [[0., 0, 0], [2, 0, 0], [0, 2, 0], [0, 2, 0]]], dtype=DT)
    tri = torch.tensor([False, True])
    p = torch.tensor([[0.5, 1.5, 0.3], [0.5, 0.5, -0.2]], dtype=DT)
    h, xc = closest_point_segment(p, xs, tri)
    assert torch.allclose(xc, torch.tensor([[0.5, 1.5, 0.], [0.5, 0.5, 0.]], dtype=DT))
    assert torch.allclose(h.sum(1), torch.ones(2, dtype=DT))
    assert torch.allclose(torch.einsum('mn,mnd->md', h, xs), xc)
    # outside the border: closest point on the edge
    h, xc = closest_point_segment(torch.tensor([[3., 1., 0.5]], dtype=DT), xs[:1], tri[:1])
    assert torch.allclose(xc, torch.tensor([[2., 1., 0.]], dtype=DT))


def test_closest_points_edges_brute_force():
    r"""The distance between 200 random pairs of line segments never exceeds the smallest distance
    on a grid of 201 x 201 points of the pair (1e-12)."""
    g = torch.Generator().manual_seed(2)
    m = 200
    a, b, c, d = (torch.randn(m, 3, generator=g, dtype=DT) for _ in range(4))
    s, t = closest_points_edges(a, b, c, d)
    dist = ((a + s[:, None] * (b - a)) - (c + t[:, None] * (d - c))).norm(dim=1)
    q = torch.linspace(0, 1, 201, dtype=DT)
    P = a[:, None] + q[None, :, None] * (b - a)[:, None]
    Q = c[:, None] + q[None, :, None] * (d - c)[:, None]
    dmin = (P[:, :, None] - Q[:, None, :]).norm(dim=-1).flatten(1).min(1).values
    assert (dist <= dmin + 1e-12).all()


def test_box_candidates_match_all_pairs():
    r"""The spatial hash finds the pairs of the all-pairs test, for 400 points and 150 boxes of
    which one is large: the same pairs in lexicographic order, exactly."""
    g = torch.Generator().manual_seed(3)
    pts = 10 * torch.rand(400, 3, generator=g, dtype=DT)
    c = 10 * torch.rand(150, 3, generator=g, dtype=DT)
    ext = 0.2 + 2 * torch.rand(150, 3, generator=g, dtype=DT)
    ext[0] = 9.          # one large box
    blo, bhi = c - ext / 2, c + ext / 2
    ip, jb = box_candidates(pts, blo, bhi)
    inside = ((pts[:, None] >= blo[None]) & (pts[:, None] <= bhi[None])).all(-1)
    ref = torch.nonzero(inside)
    assert torch.equal(torch.stack([ip, jb], 1), ref)       # same pairs, lexicographic order


def test_segmented_sum_matches_index_add():
    r"""``segmented_sum`` equals ``index_add_`` for 500 random vectors on 40 targets, some of them
    empty, to 1e-13 (round-off of the order of summation)."""
    g = torch.Generator().manual_seed(4)
    idx = torch.randint(0, 30, (500,), generator=g)
    val = torch.randn(500, 3, generator=g, dtype=DT)
    ref = torch.zeros(40, 3, dtype=DT).index_add_(0, idx, val)
    assert torch.allclose(segmented_sum(idx, val, 40), ref, atol=1e-13)


# ------------------------------------------------------------------------------------------------
# closed forms
# ------------------------------------------------------------------------------------------------
def _plate(nodes_offset, L=10.):
    X = np.array([[-L, -L, 0.], [L, -L, 0.], [L, L, 0.], [-L, L, 0.]])
    seg = np.array([[0, 1, 2, 3]]) + nodes_offset
    return X, seg


def _square(c, a=0.2, z=0.):
    return np.array([[c[0] - a, c[1] - a, z], [c[0] + a, c[1] - a, z], [c[0] + a, c[1] + a, z],
                     [c[0] - a, c[1] + a, z]])


def _first_contact_window(hist):
    on = [i for i, h in enumerate(hist) if h[1] > 0]
    return on[0], on[-1]


@pytest.mark.parametrize('kind', ['type25', 'type7'])
def test_drop_on_plate_rebound(kind):
    r"""Masses dropped on a fixed plate without damping rebound with the impact speed (0.2 %) and
    conserve `ALLKE + ALLCT` (0.5 %).

    TYPE25: the contact lasts `\pi \sqrt{m/k}` (two time steps) and the largest penetration is
    `v_0 \sqrt{m/k}` (0.5 %). TYPE7: the largest penetration follows from
    `m v_0^2 / 2 = k g^2 (s - 1 - \ln s)`, `s = (g - p)/g` (0.5 %)."""
    m, v0, E, t1, t2 = 0.5, 2.0, 1e5, 0.2, 0.1
    Xp, segp = _plate(0)
    gap = 0.5 * (t1 + t2) if kind == 'type25' else t1
    Xs = _square((0., 0.), z=gap + 0.05)
    X = np.vstack([Xp, Xs])
    k0 = 0.5 * E * t1                                  # K = Stfac E t of the plate, k = K / 2
    om = math.sqrt(k0 / m)
    dt = 0.01 / om
    plate = Surface(segp, thick=t1, kseg=E * t1)
    sq = Surface(np.array([[4, 5, 6, 7]]), thick=t2, kseg=E * t2)
    if kind == 'type25':
        ct = Type25(plate, sq, vis_s=0.)
    else:
        ct = Type7(np.arange(4, 8), plate, vis_s=0., igap=1000, gap_min=gap)
    v = np.zeros((8, 3))
    v[4:, 2] = -v0
    model = CrashModel(X0=X, blocks=[Masses(np.r_[np.ones(4), m * np.ones(4)], dt / 0.9)],
                       contacts=[ct], v0=v, prescribed=[Prescribed(np.arange(4), (0, 1, 2))],
                       T=0.05 / v0 + 2 * math.pi / om)
    s = CrashSolver(model)
    ke0 = 4 * 0.5 * m * v0 ** 2
    hist, err, pmax = [], [], 0.
    while s.t < model.T * (1 - 1e-12):
        s.step()
        hist.append((s.t, ct.npairs))
        err.append(abs(s.E['ALLKE'] + s.E['ALLCT'] - ke0) / ke0)
        pmax = max(pmax, gap - float((s.X0 + s.u)[4:, 2].min()))
    i0, i1 = _first_contact_window(hist)
    vz = float(s.v[4:, 2].mean())
    assert abs(vz - v0) < 2e-3 * v0                      # rebound with the impact speed
    assert max(err) < 5e-3
    assert abs(s.E['ALLCT']) < 1e-3 * ke0                # no energy left in the contact
    if kind == 'type25':
        tc = hist[i1][0] - hist[i0][0] + dt
        assert abs(tc - math.pi / om) < 2 * dt
        assert abs(pmax - v0 / om) < 5e-3 * v0 / om
    else:
        # largest penetration from the energy: m v0^2 / 2 = k0 g^2 (s - 1 - ln s)
        f = lambda sv: k0 * gap ** 2 * (sv - 1 - math.log(sv)) - 0.5 * m * v0 ** 2
        lo, hi = 1e-12, 1.
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        pex = gap * (1 - lo)
        assert abs(pmax - pex) < 5e-3 * pex


def test_type25_self_contact_separate_bodies_start_close():
    r"""Self-contact of one surface made of two separate bodies that start closer than two gaps: the
    falling square lands on the plate and rebounds.

    The initial-distance exclusion of self-contact acts only within a connected piece (OpenRadioss
    tube impactor 2 mm from the tube top, gaps 0.5 + 0.57 mm). The square does not pass through, the
    energy balance and the rebound speed hold to `(\omega dt)^2 = 1e-4`."""
    m, v0, E, t1, t2 = 0.5, 2.0, 1e5, 0.2, 0.1
    Xp, segp = _plate(0)
    gap = 0.5 * (t1 + t2)
    Xs = _square((0., 0.), z=gap + 0.05)               # 0.2 < 2 (t1/2 + t2/2) = 0.3
    X = np.vstack([Xp, Xs])
    om = math.sqrt(0.5 * E * t1 / m)
    dt = 0.01 / om
    surf = Surface(np.vstack([segp, [[4, 5, 6, 7]]]), thick=[t1, t2], kseg=[E * t1, E * t2])
    ct = Type25(surf, vis_s=0.)
    v = np.zeros((8, 3))
    v[4:, 2] = -v0
    model = CrashModel(X0=X, blocks=[Masses(np.r_[np.ones(4), m * np.ones(4)], dt / 0.9)],
                       contacts=[ct], v0=v, prescribed=[Prescribed(np.arange(4), (0, 1, 2))],
                       T=0.05 / v0 + 2 * math.pi / om)
    s = CrashSolver(model)
    ke0 = 4 * 0.5 * m * v0 ** 2
    zmin = float('inf')
    while s.t < model.T * (1 - 1e-12):
        s.step()
        zmin = min(zmin, float((s.X0 + s.u)[4:, 2].min()))
        assert abs(s.E['ALLKE'] + s.E['ALLCT'] - ke0) < 1e-4 * ke0
    assert zmin > 0.                                   # no pass-through
    assert float(s.v[4:, 2].mean()) == pytest.approx(v0, rel=1e-4)      # rebound


@pytest.mark.parametrize('kind', ['type25', 'type7_viscous', 'type7_incremental'])
def test_block_sliding_with_friction(kind):
    r"""A block sliding on a plate under gravity decelerates at `\mu g` and stops after `v_0^2 / (2
    \mu g)`, with TYPE25 and with both friction forms of TYPE7.

    The tangential penalty `k_t` is an undamped oscillator: the velocity at half time and at the end is
    accurate to its amplitude `\mu g / \omega_t`, and the distance to twice the elastic slip `\mu m g / k_t`
    (`k_t = E t` with TYPE25, at least half of it with TYPE7). The friction work, with the velocity at the
    start of an increment, is the initial kinetic energy to `\mu g\, dt / v_0 = 1.06e-3`."""
    m, mu, g, v0, E, t1 = 1.0, 0.3, 50., 1.0, 1e7, 0.1
    Xp, segp = _plate(0)
    k0 = 0.5 * E * t1
    gap = t1 if kind != 'type25' else 0.5 * t1
    if kind == 'type25':
        zeq = gap - m * g / k0
    else:
        # static penetration of the non-linear penalty: k0 g p / (g - p) = m g
        p = m * g * gap / (k0 * gap + m * g)
        zeq = gap - p
    Xs = _square((0., 0.), z=zeq)
    X = np.vstack([Xp, Xs])
    om = math.sqrt(k0 / m)
    dt = 0.05 / om
    plate = Surface(segp, thick=t1, kseg=E * t1)
    if kind == 'type25':
        ct = Type25(plate, Surface(np.array([[4, 5, 6, 7]]), thick=0., kseg=E * t1), fric=mu)
    else:
        ct = Type7(np.arange(4, 8), plate, fric=mu, gap_min=gap,
                   iform=1 if kind == 'type7_viscous' else 2)
    v = np.zeros((8, 3))
    v[4:, 0] = v0
    T = v0 / (mu * g)
    model = CrashModel(X0=X, blocks=[Masses(np.r_[np.ones(4), m * np.ones(4)], dt / 0.9)],
                       contacts=[ct], v0=v, prescribed=[Prescribed(np.arange(4), (0, 1, 2))],
                       loads=[Load(np.arange(4, 8), 2, -m * g)], T=1.3 * T)
    s = CrashSolver(model)
    while s.t < 0.5 * T:
        s.step()
    vx = float(s.v[4:, 0].mean())
    kt = E * t1 if kind == 'type25' else k0
    dv = mu * g / math.sqrt(kt / m)                      # amplitude of the oscillation of the elastic slip
    assert abs(vx - (v0 - mu * g * s.t)) < dv
    s.run()
    dist = float(s.u[4:, 0].mean())
    assert abs(dist - v0 ** 2 / (2 * mu * g)) < 2. * mu * m * g / kt
    assert abs(float(s.v[4:, 0].mean())) < dv            # stopped (stick)
    # the dissipation is the initial kinetic energy (plus the small normal oscillation)
    ke0 = 4 * 0.5 * m * v0 ** 2
    assert abs(ct.efric - ke0) < 1.05 * mu * g * dt / v0 * ke0


def test_frictionless_oblique_impact_energy():
    r"""The oblique impact of an elastic square (masses and springs) on a plate conserves
    `ALLKE + ALLIE + ALLCT` to 0.2 % of the initial kinetic energy.

    The square rebounds, the contact opens again and keeps no energy (0.2 %)."""
    m, E, t1, k_spr = 0.3, 2e5, 0.1, 5e4
    Xp, segp = _plate(0)
    th = math.radians(20.)
    sq = _square((0., 0.), a=0.3, z=0.)
    R = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
    sq = sq @ R.T
    sq[:, 2] += 0.4 - sq[:, 2].min()
    X = np.vstack([Xp, sq])
    conn = np.array([[4, 5], [5, 6], [6, 7], [7, 4], [4, 6], [5, 7]])
    om = math.sqrt(max(k_spr * 4, 0.5 * E * t1) / m)
    dt = 0.04 / om
    plate = Surface(segp, thick=t1, kseg=E * t1)
    ct = Type25(plate, Surface(np.array([[4, 5, 6, 7]]), thick=t1, kseg=E * t1), vis_s=0.)
    v = np.zeros((8, 3))
    v[4:] = [1.0, 0.3, -2.0]
    model = CrashModel(X0=X, blocks=[Masses(np.r_[np.ones(4), m * np.ones(4)], dt / 0.9),
                                     Truss(conn, k_spr, dt / 0.9)],
                       contacts=[ct], v0=v, prescribed=[Prescribed(np.arange(4), (0, 1, 2))], T=0.45)
    s = CrashSolver(model)
    ke0 = s.E['ALLKE']
    err = []
    touched = False
    while s.t < model.T * (1 - 1e-12):
        s.step()
        touched |= ct.npairs > 0
        err.append(abs(s.E['ALLKE'] + s.E['ALLIE'] + s.E['ALLCT'] - ke0) / ke0)
    assert touched and ct.npairs == 0
    assert float(s.v[4:, 2].mean()) > 0                      # rebounded
    assert max(err) < 2e-3
    assert abs(s.E['ALLCT']) < 2e-3 * ke0


class _State:
    """Minimal solver state for one call of ``forces``"""

    def __init__(self, X, v, m):
        self.X0 = torch.as_tensor(X, dtype=DT)
        self.nn = len(X)
        self.u = torch.zeros_like(self.X0)
        self.v = torch.as_tensor(v, dtype=DT)
        self.mass = torch.as_tensor(m, dtype=DT)
        self.fcont = torch.zeros_like(self.X0)
        self.dev, self.dtype, self.t, self.dt = torch.device('cpu'), DT, 0., 1e-3


def _pair_forces(kind, X, v, fric=0.3, projection='closest'):
    m = np.ones(len(X))
    seg = Surface(np.array([[0, 1, 2, 3]]), thick=0.2, kseg=1e3)
    sec = Surface(np.array([[4, 5, 6, 6]]), thick=0.2, kseg=1e3)
    if kind == 'type7':
        ct = Type7([4, 5, 6], seg, fric=fric, iform=2, gap_min=0.2, projection=projection)
    else:
        ct = Type25(seg, sec, fric=fric)
    s0 = _State(X, 0 * v, m)          # set up without penetration history
    s0.X0 = torch.as_tensor(X, dtype=DT) + torch.tensor([0., 0., 5.], dtype=DT) * \
        (torch.arange(len(X)) >= 4)[:, None]
    ct.setup(s0)
    s = _State(X, v, m)
    s.u = torch.as_tensor(X, dtype=DT) - s0.X0
    s.X0 = s0.X0
    ct.forces(s, 1e-3)
    return s.fcont.numpy(), ct.npairs


@pytest.mark.parametrize('kind', ['type7', 'type25'])
def test_rigid_motion_invariance_and_balance(kind):
    r"""The contact forces of a penetrating pair are in balance and turn with a rigid motion of the
    pair (1e-10 of the largest force, round-off).

    Without friction forces and moments balance; with friction only the forces are checked, because
    the tangential force and its reaction are offset by the gap. The OpenRadioss projection of
    TYPE7 is checked for force balance and invariance."""
    g = np.random.default_rng(5)
    seg = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0.1], [0, 1, 0]])
    tri = np.array([[0.3, 0.4, 0.12], [0.7, 0.3, 0.05], [0.5, 0.7, 0.09]])
    X = np.vstack([seg, tri])
    v = 0.1 * g.standard_normal((7, 3))
    # frictionless: force and moment balance (normal forces along x_s - x_c)
    F, npairs = _pair_forces(kind, X, v, fric=0.)
    assert npairs >= 3
    assert np.allclose(F.sum(0), 0., atol=1e-10 * np.abs(F).max())
    assert np.allclose(np.cross(X, F).sum(0), 0., atol=1e-10 * np.abs(F).max())
    # with friction: force balance (the tangential force and its reaction are offset by the gap)
    F, npairs = _pair_forces(kind, X, v)
    assert np.abs(F).max() > 0
    assert np.allclose(F.sum(0), 0., atol=1e-10 * np.abs(F).max())
    # rigid rotation + translation of positions and velocities
    a = g.standard_normal(3)
    a /= np.linalg.norm(a)
    th = 0.7
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K
    X2 = X @ R.T + np.array([3., -2., 1.])
    F2, _ = _pair_forces(kind, X2, v @ R.T)
    assert np.allclose(F2, F @ R.T, atol=1e-10 * np.abs(F).max())
    if kind == 'type7':
        # OpenRadioss projection: force balance and invariance, but no moment balance (the
        # blended normal is not along the node-to-point direction)
        F, _ = _pair_forces(kind, X, v, fric=0., projection='radioss')
        assert np.allclose(F.sum(0), 0., atol=1e-10 * np.abs(F).max())
        F2, _ = _pair_forces(kind, X2, v @ R.T, fric=0., projection='radioss')
        assert np.allclose(F2, F @ R.T, atol=1e-10 * np.abs(F).max())


@pytest.mark.parametrize('kind', ['type25', 'type7'])
def test_folding_strip_self_contact(kind):
    r"""A flap folding onto its own strip lands on it without passing through and conserves energy
    to 2 %.

    There is no contact before 80 % of the time of a half turn. The flap stays above half the gap
    with the linear TYPE25 penalty and above 0.2 of the gap with the stiffening TYPE7 penalty."""
    # strip of nx x 1 quads along x, fixed for x <= 0, flap 0 < x <= L hinged at x = 0
    nx, L, w, t, m = 6, 1.2, 0.4, 0.04, 0.05
    xs = np.linspace(-L, L, 2 * nx + 1)
    X = np.array([[x, y, 0.] for x in xs for y in (0., w)])
    nid = lambda i, j: 2 * i + j
    segs = np.array([[nid(i, 0), nid(i + 1, 0), nid(i + 1, 1), nid(i, 1)] for i in range(2 * nx)])
    flap = np.array([n for n in range(len(X)) if X[n, 0] > 1e-12])
    fixed = np.array([n for n in range(len(X)) if X[n, 0] <= 1e-12])
    conn = []
    for i in range(nx, 2 * nx):
        a, b, c, d = segs[i]
        conn += [[a, b], [b, c], [c, d], [d, a], [a, c], [b, d]]
    conn = np.unique(np.sort(np.array(conn), 1), axis=0)
    k_spr, E = 2e4, 1e6
    om_spr = math.sqrt(4 * k_spr / m)
    dt = 0.05 / om_spr
    omega = 6.                                         # flap angular velocity about the hinge (y)
    v = np.zeros_like(X)
    # rotation about y through the hinge, folding the flap upwards: v = omega e_y x r
    v[flap] = omega * np.cross(np.array([0., -1., 0.]), X[flap])
    surf = Surface(segs, thick=t, kseg=E * t)
    if kind == 'type25':
        ct = Type25(surf, vis_s=0.)
        gap = t
    else:
        ct = Type7(np.arange(len(X)), surf, vis_s=0., igap=1, gap_min=1e-6)
        gap = t
    model = CrashModel(X0=X, blocks=[Masses(m * np.ones(len(X)), dt / 0.9), Truss(conn, k_spr, dt / 0.9)],
                       contacts=[ct], v0=v, prescribed=[Prescribed(fixed, (0, 1, 2))],
                       T=1.25 * math.pi / omega)
    s = CrashSolver(model)
    ke0 = s.E['ALLKE']
    err, zmin_fold, first_contact = [], [], None
    while s.t < model.T * (1 - 1e-12):
        s.step()
        x = (s.X0 + s.u).numpy()
        err.append(abs(s.E['ALLKE'] + s.E['ALLIE'] + s.E['ALLCT'] - ke0) / ke0)
        if ct.npairs and first_contact is None:
            first_contact = s.t
        # flap nodes that are folded over the fixed half (x < 0) must stay above it
        over = flap[x[flap, 0] < -0.1]
        if len(over):
            zmin_fold.append(x[over, 2].min())
    assert first_contact is not None and first_contact > 0.8 * math.pi / omega   # no spurious contact
    assert min(zmin_fold) > 0.                                  # no pass-through
    # penetration: TYPE25 (linear) below half the gap; TYPE7 (stiffening) leaves part of the gap
    assert min(zmin_fold) > (0.5 if kind == 'type25' else 0.2) * gap
    assert max(err) < 0.02


def test_edge_to_edge_crossing_plates():
    r"""Two crossing plates that meet only at their edges: the falling rigid plate rebounds with
    ``iedge=1`` and passes through with ``iedge=1000``.

    The contact starts at the distance `t/2` and lasts `\pi \sqrt{M/k}` (both to two time steps);
    the rebound speed equals the impact speed (0.3 %)."""
    from crashproof.explicit.rigid import RigidBody
    E, t, h, v0, Mn = 1e5, 0.1, 0.3, 1.0, 0.25
    A = np.array([[-1., 0, -1], [1, 0, -1], [1, 0, 0], [-1, 0, 0]])            # fixed, top edge z = 0
    B = np.array([[0., -1, h], [0, 1, h], [0, 1, h + 1], [0, -1, h + 1]])        # falling, edge z = h
    X = np.vstack([A, B, [[0., 0., h + 0.5]]])                                    # node 8: master of B
    surfA = Surface(np.array([[0, 1, 2, 3]]), thick=t, kseg=E * t)
    surfB = Surface(np.array([[4, 5, 6, 7]]), thick=t, kseg=E * t)
    M = 4 * Mn
    k0 = 0.5 * E * t
    om = math.sqrt(k0 / M)
    dt = 0.01 / om
    # square gap (ishape 1): the main gap does not extend beyond the free edge of the fixed
    # plate, so the edges touch at the secondary gap t/2 (as OpenRadioss, verif/crash/contact)
    gap = 0.5 * t
    v = np.zeros((9, 3))
    v[4:, 2] = -v0
    T = (h - gap) / v0 + 1.5 * math.pi / om
    res = {}
    for iedge in (1000, 1):
        ct = Type25(surfA, surfB, iedge=iedge, vis_s=0.)
        rb = RigidBody(8, [4, 5, 6, 7], ispher=1)
        model = CrashModel(X0=X, blocks=[Masses(np.r_[np.ones(4), Mn * np.ones(4), 0.], dt / 0.9)],
                           rigid=[rb], contacts=[ct], v0=v,
                           prescribed=[Prescribed(np.arange(4), (0, 1, 2))], T=T)
        s = CrashSolver(model)
        on = []
        while s.t < model.T * (1 - 1e-12):
            s.step()
            if ct.npairs:
                on.append(s.t)
        res[iedge] = (float(s.v[4:8, 2].mean()), on, ct)
    vz, on, _ = res[1000]
    assert not on and vz < 0                                   # no edge contact: passes through
    vz, on, ct = res[1]
    assert on
    assert abs(on[0] - (h - gap) / v0) < 2 * dt                # contact at the distance t/2
    assert abs(vz - v0) < 3e-3 * v0                            # rebound
    tc = on[-1] - on[0] + dt
    assert abs(tc - math.pi / om) < 2 * dt


def _node_on_segment(z, kind='type7', vis_s=0., projection='closest', xy=(0.3, 0.6)):
    """One node at (0.3, 0.6, z) over the unit segment (thickness 0.2, gap 0.2), forces once"""
    X = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [xy[0], xy[1], z]])
    seg = Surface(np.array([[0, 1, 2, 3]]), thick=0.2, kseg=1e3)
    if kind == 'type7':
        ct = Type7([4], seg, gap_min=0.2, vis_s=vis_s, projection=projection)
    else:
        ct = Type25(seg, Surface(np.array([[4, 4, 4, 4]]), thick=0.2, kseg=1e3), vis_s=vis_s)
    s0 = _State(X, 0 * X, np.ones(5))
    s0.X0 = torch.as_tensor(X, dtype=DT) + torch.tensor([0., 0., 5.], dtype=DT) * \
        (torch.arange(5) == 4)[:, None]
    ct.setup(s0)
    s = _State(X, np.c_[np.zeros((5, 2)), np.r_[0, 0, 0, 0, -0.1]], np.ones(5))
    s.X0 = s0.X0
    s.u = torch.as_tensor(X, dtype=DT) - s0.X0
    ct.forces(s, 1e-3)
    return ct, s.fcont.numpy()


def test_type7_nodal_stiffness_tangent_and_distribution():
    r"""``nodal_stiffness`` of a TYPE7 pair against the finite-difference slope of its normal force
    (1e-5).

    The secondary node gets this tangent stiffness (without damping), the main nodes the same times
    the absolute closest-point weights, those of the force distribution (1e-12). With ``VIS_S`` the
    damping coefficient over the increment is added (1e-9)."""
    z, dz = 0.12, 1e-7
    ct, F = _node_on_segment(z)
    _, F2 = _node_on_segment(z - dz)
    k = ct.nodal_stiffness().numpy()
    kt = (F2[4, 2] - F[4, 2]) / dz
    assert abs(k[4] / kt - 1.) < 1e-5
    h = np.abs(F[:4, 2]) / abs(F[4, 2])
    assert abs(h.sum() - 1.) < 1e-12
    assert np.allclose(k[:4], k[4] * h, rtol=1e-12)
    ctv, Fv = _node_on_segment(z, vis_s=0.05)
    c = (Fv[4, 2] - F[4, 2]) / 0.1           # damping force c * (-vn), vn = -0.1
    assert abs(ctv.nodal_stiffness()[4].item() - (k[4] + c / 1e-3)) < 1e-9 * k[4]


def test_type7_radioss_projection_lateral_force_near_diagonal():
    r"""Lateral force of the OpenRadioss projection on a flat segment near its diagonal, against the
    ratio `F_x/F_z = 483.5/9467.7` of an OpenRadioss probe (0.1 %).

    At the distance `\delta` from the diagonal `y = x`, `d` above the plane, within `\sqrt{g^2 -
    d^2}` of it, the force gets the lateral component `F_x = -F_y` of the blend; on the diagonal and
    away from the diagonals and the centre it is normal (1e-12). Probe: gap 1, `d` = 0.91, 100 x 100
    segment, node at (19.25, 19.05), i.e. `0.2/\sqrt{2}` from the diagonal, far from the centre and
    the edges. Here the lengths of the probe are scaled by the gap 0.2."""
    d, dl, x0 = 0.91 * 0.2, 0.2 / math.sqrt(2.) * 0.2, 0.3
    _, F = _node_on_segment(d, projection='radioss',
                            xy=(x0 + dl / math.sqrt(2.), x0 - dl / math.sqrt(2.)))
    fx, fy, fz = F[4]
    assert abs(fx + fy) < 1e-12 * abs(fz)
    assert abs(abs(fx / fz) / (483.5 / 9467.7) - 1.) < 1e-3
    _, F0 = _node_on_segment(d, projection='radioss', xy=(x0, x0))
    assert abs(F0[4, 0]) < 1e-12 * abs(F0[4, 2])
    _, F1 = _node_on_segment(d, projection='radioss', xy=(0.5, 0.15))
    assert abs(F1[4, 0]) < 1e-12 * abs(F1[4, 2]) and abs(F1[4, 1]) < 1e-12 * abs(F1[4, 2])


def test_type7_radioss_projection_sums_segments():
    r"""Without friction every segment within the gap acts: a node above the edge shared by two
    flat segments gets twice the force of a node above the interior of one (OpenRadioss probes:
    -18299 on a shared edge of four 50 x 50 segments against about half on one segment)."""
    X = np.array([[0., 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0], [0, 0, 0.]])
    segs = np.array([[0, 1, 4, 3], [1, 2, 5, 4]])

    def force(xy, projection):
        X[6] = (xy[0], xy[1], 0.15)
        ct = Type7([6], Surface(segs, thick=0.2, kseg=1e3), gap_min=0.2, vis_s=0.,
                   projection=projection)
        s0 = _State(X, 0 * X, np.ones(7))
        s0.X0 = torch.as_tensor(X, dtype=DT) + torch.tensor([0., 0., 5.], dtype=DT) * \
            (torch.arange(7) == 6)[:, None]
        ct.setup(s0)
        s = _State(X, 0 * X, np.ones(7))
        s.X0 = s0.X0
        s.u = torch.as_tensor(X, dtype=DT) - s0.X0
        ct.forces(s, 1e-3)
        return s.fcont.numpy()[6], ct.npairs
    f_in, n_in = force((0.5, 0.15), 'radioss')
    f_edge, n_edge = force((1.0, 0.5), 'radioss')
    f_closest, n_closest = force((1.0, 0.5), 'closest')
    assert n_in == 1 and n_edge == 2 and n_closest == 1
    assert abs(f_edge[2] / f_in[2] - 2.) < 1e-12 and abs(f_closest[2] / f_in[2] - 1.) < 1e-12


def test_type7_repeated_secondary_nodes():
    r"""Repeated secondary nodes are removed with a warning: forces bitwise those of the list without them
    (before: n copies, n times the force); a per-node ``ks`` follows; the order of the first entries stays"""
    seg = lambda: Surface(np.array([[0, 1, 2, 3]]), thick=0.2, kseg=1e3)
    X = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.3, 0.4, 0.12], [0.7, 0.3, 0.15]])

    def force(sec, ks):
        ct = Type7(sec, seg(), ks=ks, istf=2, gap_min=0.2, vis_s=0., projection='closest')
        s = _State(X, np.zeros((6, 3)), np.ones(6))
        ct.setup(s)
        ct.forces(s, 1e-3)
        return ct, s.fcont
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        warnings.filterwarnings('ignore', message='.*2 of 2 secondary nodes penetrate at the start')
        ct, f = force([5, 4], np.array([3e3, 1e3]))
    assert ct.secondary_np.tolist() == [5, 4]
    for sec, ks in (([5, 5, 4, 5, 4], np.array([3e3, 9., 1e3, 9., 9.])), ([5, 4, 4], torch.tensor([3e3, 1e3, 9.], dtype=DT))):
        with pytest.warns(UserWarning, match=r'repeated entries of the secondary nodes removed, nodes \(0-based\) \[.*4'):
            ct2, f2 = force(sec, ks)
        assert ct2.secondary_np.tolist() == [5, 4] and torch.equal(f, f2)
    assert float(f[4].abs().max()) > 0 and float(f[5].abs().max()) > 0
    from crashproof.explicit.contact_extra import Type24
    with pytest.warns(UserWarning, match='2 repeated entries'):
        ct = Type24(None, seg(), nodes=[5, 4, 5, 4], ks_nodes=[3e3, 1e3, 1., 1.])
    assert ct.nodes_np.tolist() == [5, 4] and list(ct.ks_nodes) == [3e3, 1e3]
    from crashproof.explicit.tied_rupture import TiedType2Rupture
    lim = ([0., 1e3], [1e9, 1e9])
    with pytest.raises(ValueError, match='repeated secondary nodes'):
        TiedType2Rupture([4, 4], np.array([[0, 1, 2, 3]]), lim, lim, 1e6, area=1.)


def test_type7_warnings_at_the_start():
    r"""Self-contact of a flat plate of 1 mm squares: with a gap of the thickness (2.5 mm) all nodes are in contact at the start, which is
    named in a warning; a gap limited by the mesh size gives none and no force. A block that penetrates a plate gives the other
    warning, unless ``inacti`` treats it."""
    n = 6
    x, y = np.meshgrid(np.arange(n + 1.), np.arange(n + 1.), indexing='ij')
    X = np.stack([x.ravel(), y.ravel(), 0. * x.ravel()], 1)
    i = (np.arange(n)[:, None] * (n + 1) + np.arange(n)[None]).ravel()
    segs = np.stack([i, i + n + 1, i + n + 2, i + 1], 1)

    def setup(X, segs, sec, **kw):
        s, surf = _State(X, 0. * X, np.ones(len(X))), Surface(segs, 2.5, 2e5)
        c = Type7(sec, surf, secondary_surface=surf if len(sec) == len(X) else None, **kw)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            c.setup(s)
        return [str(q.message) for q in w]
    everything = np.arange(len(X))
    for inacti in (1000, 5):
        w = setup(X, segs, everything, igap=1, inacti=inacti)
        assert len(w) == 1 and 'larger than the elements at %d secondary nodes' % len(X) in w[0] and 'igap = 3' in w[0]
    assert setup(X, segs, everything, igap=3) == []
    Y = np.concatenate([X, [[2.4, 2.6, 0.5], [3.3, 3.4, 9.]]])           # one node inside a gap of 1.25, one far away
    w = setup(Y, segs, np.array([len(X), len(X) + 1]), igap=1)
    assert len(w) == 1 and '1 of 2 secondary nodes penetrate at the start, by up to 0.75 with a gap of 1.25' in w[0]
    assert setup(Y, segs, np.array([len(X), len(X) + 1]), igap=1, inacti=5) == []
