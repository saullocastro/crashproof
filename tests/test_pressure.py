"""Follower pressure /PLOAD (:mod:`crashproof.explicit.pressure`).

- nodal load vectors: a quarter (quadrilateral) or a third (triangle) of the area vector of the
  current segment, along the normal of the node numbering; they rotate with the segment;
- open thin cylinder (Shell4, 24 x 2 elements) inflated by a pressure ramped smoothly over ten
  breathing periods: hoop stress p R / t, radial displacement p R^2 / (E t) (both exact for the
  polygon with nodes on the circle), inflation work = strain energy = pi p^2 R^3 L / (E t), and
  the solver's external work equals the work of the pressure;
- free plate of point masses: kinetic energy = work of the pressure; a function of time and a
  sensor gate the load; Idel switches off segments of eroded elements;
- reading /PLOAD with a /FUNCT from a deck.
"""
import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from crashproof.explicit.model import Amplitude, CrashModel  # noqa: E402
from crashproof.explicit.plane_stress import ElasticPlaneStress  # noqa: E402
from crashproof.explicit.pressure import Pressure, ploads_from_deck, segment_load_vectors  # noqa: E402
from crashproof.explicit.shell4 import Shell4  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.radioss import read_starter  # noqa: E402

DT = 1e-4


class FixedStep:
    def setup(self, s):
        self.nn, self.dtype = s.nn, s.dtype
        self.eint = torch.zeros(1, dtype=s.dtype)

    def masses(self, scale):
        z = torch.zeros(self.nn, dtype=self.dtype)
        return z, z.clone()

    def stable_dt(self):
        return torch.full((1,), DT / 0.9, dtype=self.dtype)

    def forces(self, s, dt):
        pass


def rot(axis, ang):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def test_segment_vectors_quad_triangle_and_rotation():
    r"""Nodal loads of a unit pressure on a quadrilateral and a triangle, against hand values

    A quarter or a third of the area vector per node; the loads turn with the segment and grow with
    its area. The tolerance is that of ``np.allclose``."""
    X = np.array([[0., 0., 0.], [2., 0., 0.], [2., 1., 0.], [0., 1., 0.], [3., 0., 0.], [3., 1., 0.]])
    segs = torch.tensor([[0, 1, 2, 3], [1, 4, 5, 5]])
    x = torch.as_tensor(X)
    f = segment_load_vectors(x, segs).numpy()
    assert np.allclose(f[0], [[0, 0, 0.5]] * 4)                     # area 2, quarter each, +z
    assert np.allclose(f[1, :3], [[0, 0, 1. / 6.]] * 3) and np.allclose(f[1, 3], 0.)
    Q = rot([1., 2., 0.5], 0.7)
    fr = segment_load_vectors(torch.as_tensor(X @ Q.T), segs).numpy()
    assert np.allclose(fr, f @ Q.T)                                 # follows the rotation
    # stretched segment: the load grows with the area
    f2 = segment_load_vectors(torch.as_tensor(X * [2., 1., 1.]), segs[:1]).numpy()
    assert np.allclose(f2[0], [[0, 0, 1.0]] * 4)


def cylinder(R, L, nt, nz):
    th = 2 * np.pi * np.arange(nt) / nt
    z = np.linspace(0., L, nz + 1)
    X = np.array([[R * math.cos(a), R * math.sin(a), zz] for zz in z for a in th])
    conn = np.array([[j * nt + i, j * nt + (i + 1) % nt, (j + 1) * nt + (i + 1) % nt, (j + 1) * nt + i]
                     for j in range(nz) for i in range(nt)])
    return X, conn


def test_pressurised_cylinder_hoop_stress_and_work():
    r"""Thin open cylinder under a slowly ramped pressure against membrane theory

    The mesh is a polygon of `n = 24` sides: hoop stress `p R/t` and radial displacement `p R^2/(E t)` are those of
    its inner radius, times `\cos(\pi/n)`, and the work `\pi p^2 R^3 L/(E t)` has the factor `\cos(\pi/n) \sin(2\pi/n) /
    (2\pi/n)` with its area. The rest is the change of geometry: 3 and 4 times the hoop strain `w/R = 4.8e-4`.
    Internal plus kinetic energy equal the work to 1e-5 (measured 1.7e-6, inertia of the ramp). The
    external work of the solver is that of the pressure (1e-3), and the resultant on the closed
    surface vanishes."""
    R, L, t, E, nu, rho = 10., 5., 0.1, 210000., 0.3, 7.8e-9
    p = 1.0
    X, conn = cylinder(R, L, 24, 2)
    b = Shell4(conn, t, ElasticPlaneStress(E, nu, rho))
    period = 2 * np.pi * R / math.sqrt(E / (rho * (1 - nu ** 2)))
    Tr = 10 * period
    pr = Pressure(conn, value=p, amplitude=Amplitude('smooth', T=Tr))
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[b], loads=[pr], T=Tr + 2 * period)
    s = CrashSolver(m)
    ur, sh = [], []
    while s.t < m.T * (1 - 1e-12):
        s.step()
        if s.t > Tr:
            x = (s.X0 + s.u).numpy()
            ur.append(np.hypot(x[:, 0], x[:, 1]).mean() - R)
            sg = b.sig.numpy().mean(1)                   # (ne, 3) mid-surface mean
            c = 0.5 * (sg[:, 0] + sg[:, 1])
            r = np.sqrt((0.5 * (sg[:, 0] - sg[:, 1])) ** 2 + sg[:, 2] ** 2)
            sh.append((c + r).mean())
    w_ex = p * R * R / (E * t)
    s_ex = p * R / t
    c, a, strain = math.cos(math.pi / 24), 2 * math.pi / 24, w_ex / R
    assert abs(np.mean(ur) / (c * w_ex) - 1) < 3 * strain, np.mean(ur) / w_ex
    assert abs(np.mean(sh) / (c * s_ex) - 1) < 3 * strain, np.mean(sh) / s_ex
    W_ex = math.pi * p * p * R ** 3 * L / (E * t)
    assert abs(pr.work / (W_ex * c * math.sin(a) / a) - 1) < 4 * strain, pr.work / W_ex
    assert abs(s.E['ALLWK'] - pr.work) < 1e-9 * W_ex + 1e-3 * abs(pr.work)
    assert abs((s.E['ALLIE'] + s.E['ALLKE']) / pr.work - 1) < 1e-5
    # the resultant on the closed cylinder vanishes; the loaded area is the current one of the
    # polygon: hoop strain w / R, axial strain -nu w / R
    assert abs(float(pr.f.sum(0).norm())) < 1e-9 * p * R * L
    A0 = 24 * 2 * R * math.sin(np.pi / 24) * L
    assert abs(pr.area / (A0 * (1 + (1 - nu) * w_ex / R)) - 1) < 0.05 * w_ex / R


def test_free_plate_kinetic_energy_sensor_and_idel():
    r"""Free plate of point masses under a constant pressure; load gated by time; eroded segment

    The final half-step velocity is `p A/M (T - dt/2)` to 1e-9 and the kinetic energy the work to
    1e-3. A load that starts at 0.05 gives half the velocity, within two increments. With ``Idel``
    the segment of an eroded element gives no load."""
    X = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
    mass = np.full(4, 0.25)
    p = 2.0
    pr = Pressure([[0, 1, 2, 3]], value=p)
    m = CrashModel(X0=X, blocks=[FixedStep()], loads=[pr], added_mass=mass, T=0.1)
    s = CrashSolver(m)
    s.run()
    # constant acceleration p A / M along +z (the plate stays flat)
    assert np.allclose(s.v[:, :2].numpy(), 0.)
    assert abs(float(s.v[0, 2]) - (p * 1. / 1.) * (0.1 - 0.5 * DT)) < 1e-9
    assert abs(s.E['ALLKE'] - pr.work) / pr.work < 1e-3
    assert abs(s.E['ALLWK'] - pr.work) / pr.work < 1e-9

    # sensor gate (SensorAmplitude-like callable): no load before activation
    class Gate:
        def __init__(self):
            self.on = False

        def __call__(self, t):
            return 1. if t >= 0.05 else 0.
    pr2 = Pressure([[0, 1, 2, 3]], value=p, amplitude=Gate())
    s2 = CrashSolver(CrashModel(X0=X, blocks=[FixedStep()], loads=[pr2], added_mass=mass, T=0.1))
    s2.run()
    assert abs(float(s2.v[0, 2]) - p * 0.05) < 2 * p * DT

    # Idel: the segment of an eroded element is no longer loaded
    class Blk:
        active = torch.tensor([False])
    pr3 = Pressure([[0, 1, 2, 3]], value=p, elements=[(Blk(), np.array([0]), np.array([0]))], idel=1)
    s3 = CrashSolver(CrashModel(X0=X, blocks=[FixedStep()], loads=[pr3], added_mass=mass, T=0.01))
    s3.run()
    assert float(s3.v.abs().max()) == 0.


def _f(*v):
    return ''.join('%20s' % repr(float(x)) for x in v)


DECK = '\n'.join([
    '#RADIOSS STARTER', '/BEGIN', 'pl', '      2026         0',
    '%20s%20s%20s' % ('kg', 'm', 's'), '%20s%20s%20s' % ('kg', 'm', 's'),
    '/NODE'] + ['%10d' % (i + 1) + _f(*X) for i, X in
                enumerate([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])] + [
    '/FUNCT/7', 'ramp', _f(0., 0.), _f(1., 1.),
    '/PLOAD/3', 'press', '%10d%10d%10d%10d%10d%10d' % (5, 7, 0, 0, 1, 1) + _f(2., 3.),
    '/END', ''])


def test_deck_reading(tmp_path):
    r"""``/PLOAD`` with a ``/FUNCT`` read from a deck: surface, ``Idel`` and scale factors

    The abscissa scale of 2 stretches the ramp, so its value at `t` of 1 is 0.5 (1e-12)."""
    path = tmp_path / 'P_0000.rad'
    path.write_text(DECK)
    deck = read_starter(str(path))
    got = {}

    def surf(sid):
        got['sid'] = sid
        return np.array([[0, 1, 2, 3]]), []
    pl = ploads_from_deck(deck, surf)
    assert got['sid'] == 5 and list(pl) == [3]
    P = pl[3]
    assert P.idel == 1 and P.value_np[0] == 3.
    # Ascale_x = 2 multiplies the abscissae of the function: f(1) = 0.5
    assert abs(P.amplitude(1.0) - 0.5) < 1e-12
