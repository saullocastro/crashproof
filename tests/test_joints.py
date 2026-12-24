"""Tests of the penalty joints (crashproof.explicit.joints.KJoint2) on closed-form cases"""
import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from crashproof.explicit.joints import KJoint2, joint_frame
from crashproof.explicit.model import CrashModel, Load, Prescribed
from crashproof.explicit.rigid import RigidBody
from crashproof.explicit.solver import CrashSolver

G, L, MB, IC = 9.81, 1.0, 1.0, 0.01       # SI units: pendulum of a 1 kg bob on a 1 m arm


class _Ground:
    """Mass and rotary inertia at one node, no forces (stands for the fixed ground)"""

    def __init__(self, node, nn):
        self.node, self.nn = node, nn

    def setup(self, s):
        self.eint = torch.zeros(1, dtype=s.dtype)

    def masses(self, scale):
        m = torch.zeros(self.nn, dtype=torch.float64)
        m[self.node] = 1.
        return m, m.clone()

    def stable_dt(self):
        return torch.full((1,), np.inf, dtype=torch.float64)

    def forces(self, s, dt):
        pass


def pendulum(theta0, jtype=2, cr=-1., kn=1e6, scf=0.01, T=4.5, axis_node=True):
    """Physical pendulum: ground node 0 (fixed), pivot node 1 (slave of the bob body), bob node
    2 (master, card mass and inertia), axis node 3 on the y axis; joint between 0 and 1; weight
    on the bob. Returns the solver, the joint, the body and the history (t, angle, energies)."""
    X = np.array([[0., 0., 0.], [0., 0., 0.], [L * np.sin(theta0), 0., -L * np.cos(theta0)],
                  [0., 1., 0.]])
    conn = [0, 1, 3] if axis_node else [0, 1]
    jt = KJoint2(conn, jtype, kn=kn, scf=scf, cr=cr)
    body = RigidBody(2, [1], mass=MB, J=(IC, IC, IC, 0., 0., 0.), ispher=3)
    m = CrashModel(X0=X, rot=np.zeros(4, bool), blocks=[_Ground(0, 4), jt], rigid=[body],
                   prescribed=[Prescribed(np.array([0]), (0, 1, 2, 3, 4, 5))],
                   loads=[Load(np.array([2]), 2, -MB * G)], T=T)
    s = CrashSolver(m)
    H = dict(t=[0.], th=[theta0], ke=[s.E['ALLKE']], ie=[0.], wk=[0.])
    while s.t < T * (1 - 1e-12):
        s.step()
        xb = (s.X0[2] + s.u[2]).numpy()
        H['t'].append(s.t)
        H['th'].append(np.arctan2(xb[0], -xb[2]))
        H['ke'].append(s.E['ALLKE'])
        H['ie'].append(s.E['ALLIE'])
        H['wk'].append(s.E['ALLWK'])
    return s, jt, body, {k: np.array(v) for k, v in H.items()}


def crossings(t, y):
    """Times of the upward zero crossings of y (linear interpolation)"""
    i = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    return t[i] - y[i] * (t[i + 1] - t[i]) / (y[i + 1] - y[i])


def test_frame_rules():
    r"""Axes of the joint frame for separate and coincident nodes against hand-computed directions.

    The frame is orthonormal and right-handed. A revolute joint of coincident nodes without an axis
    node raises ``ValueError``; joint type 5 and zero stiffness raise ``NotImplementedError``."""
    # two separate nodes: x along 1 -> 2; y = (-ax, ay..) rule
    E = joint_frame([0, 0, 0], [0, 0, 2.], jtype=7)
    assert np.allclose(E[0], [0, 0, 1]) and np.allclose(E @ E.T, np.eye(3))
    assert np.allclose(np.cross(E[0], E[1]), E[2])
    E = joint_frame([0, 0, 0], [0, 0, 0], [3., 0, 0], jtype=2)
    assert np.allclose(E, np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1.]]))
    E = joint_frame([0, 0, 0], [0, 0, 0], [0, 1., 0], [0, 1., 1.], jtype=2)
    assert np.allclose(E[0], [0, 1, 0]) and np.allclose(E[1], [0, 0, 1])
    # spherical joint of two nodes: global axes, as OpenRadioss (case joint of verif/crash/conventions, J1N2)
    for x2 in ([0, 0, 0], [0, 0, 2.], [1, 2, 3], [-2, 1, -2]):
        assert np.array_equal(joint_frame([0, 0, 0], x2, jtype=1), np.eye(3))
    # with a third node or a skew it follows these
    assert np.allclose(joint_frame([0, 0, 0], [1, 0, 0], [1, 2, 3], jtype=1)[0], np.array([1, 2, 3]) / 14 ** 0.5)
    S = np.array([[0., 0, 1], [1, 0, 0], [0, 1, 0]])
    assert np.array_equal(joint_frame([0, 0, 0], [1, 0, 0], jtype=1, axes=S), S.T)
    with pytest.raises(ValueError):
        joint_frame([0, 0, 0], [0, 0, 0], jtype=2)
    with pytest.raises(NotImplementedError):
        KJoint2([0, 1], 5, kn=1.)
    with pytest.raises(NotImplementedError):
        KJoint2([0, 1], 2, kn=0.)


def test_pendulum_small_amplitude_period_and_energy():
    r"""Period of a pendulum on a revolute joint against
    `2 pi sqrt(I / (m g L)) (1 + theta0^2 / 16)`.

    It agrees to 1e-3 at 0.05 rad. The energy balance closes to 1e-4 of the initial potential energy,
    and the joint opens by less than `3 m g / kn`."""
    s, jt, body, H = pendulum(0.05)
    Ip = IC + MB * L ** 2
    T_exact = 2 * np.pi * np.sqrt(Ip / (MB * G * L))
    tc = crossings(H['t'], -H['th'])
    T_num = np.diff(tc).mean()
    # small-amplitude correction (1 + theta0^2/16) and the joint compliance are below 2e-4
    assert abs(T_num / (T_exact * (1 + 0.05 ** 2 / 16)) - 1) < 1e-3
    # energy balance: kinetic + joint energy - work of the weight (no damping: cr < 0)
    bal = H['ke'] + H['ie'] - H['wk']
    # (central differences: about (omega dt)^2 of it from the stiff joint modes; 1e-5 measured)
    assert np.abs(bal).max() < 1e-4 * MB * G * L * 0.05 ** 2 / 2
    # the pivot stays on the axis: joint opening tiny (weight / kn)
    assert float(jt.D.abs().max()) < 3 * MB * G / jt.kn


def test_pendulum_large_amplitude_against_ode():
    r"""Pendulum released at 1 rad against a fine integration of its equation of motion (scipy).

    The angle agrees to 2e-3 of the amplitude over 2.5 s and the energy balance closes to 1e-4
    `m g L`. The blocked rotations stay below 1e-8 rad."""
    th0 = 1.0
    s, jt, body, H = pendulum(th0, T=2.5)
    Ip = IC + MB * L ** 2
    sol = solve_ivp(lambda t, y: [y[1], -MB * G * L / Ip * np.sin(y[0])], (0, 2.5), [th0, 0.],
                    rtol=1e-11, atol=1e-12, dense_output=True)
    ref = sol.sol(H['t'])[0]
    assert np.abs(H['th'] - ref).max() < 2e-3 * th0
    bal = H['ke'] + H['ie'] - H['wk']
    assert np.abs(bal).max() < 1e-4 * MB * G * L
    # the out-of-plane rotations stay blocked
    assert float(jt.TH[:, 1:].abs().max()) < 1e-8


@pytest.mark.parametrize('jtype', [1, 3])
def test_spherical_and_cylindrical_swing_freely(jtype):
    r"""Spherical and cylindrical joints give the same in-plane swing as the revolute joint.

    The angle agrees to 1e-4 of the amplitude over 1 s, interpolated to common times because the
    increments differ."""
    # in-plane swing: the spherical joint (all rotations free) and the cylindrical joint (free
    # rotation and sliding along the axis y) give the same pendulum as the revolute one
    _, _, _, H2 = pendulum(0.3, jtype=2, T=1.)
    _, jt, _, H = pendulum(0.3, jtype=jtype, T=1.)
    # (the increments differ with the blocked dofs: compare at common times)
    assert np.abs(np.interp(H2['t'], H['t'], H['th']) - H2['th']).max() < 1e-4 * 0.3


def test_damping_dissipates_only_blocked_motion():
    r"""Damping of the blocked motions of a revolute joint leaves the free swing undamped.

    The amplitude in the second half of 2 s is the initial one to 1e-3, and the energy balance
    closes to 1e-4 `m g L`."""
    # critical damping of the blocked dofs: the swing (free rotation) keeps its energy
    _, jt, _, H = pendulum(0.3, cr=0.05, T=2.)
    bal = H['ke'] + H['ie'] - H['wk']
    assert np.abs(bal).max() < 1e-4 * MB * G * L
    amp = np.abs(H['th'][len(H['th']) // 2:]).max()
    assert abs(amp / 0.3 - 1) < 1e-3


def test_translational_joint_slides_without_rotation():
    r"""On a translational joint a body slides along the axis with `F t^2 / (2 m)` (1e-6).

    The transverse force is carried by the joint (displacement below twice the static one, `F / kn` and the
    twist `M / k` at the lever arm), and the
    rotations stay at the elastic twist of the joint (below 3 times `M / k`)."""
    # two point bodies on a translational joint along x: a force along x slides body 2
    # freely (a = F/m), a force along y is carried by the joint (no relative motion)
    X = np.array([[0., 0., 0.], [0., 0., 0.], [1., 0., 0.], [0.5, 0., 0.]])
    jt = KJoint2([0, 1, 2], 6, kn=1e6, scf=1., cr=-1.)
    body = RigidBody(3, [1], mass=2., J=(0.1, 0.1, 0.1, 0., 0., 0.), ispher=3)
    m = CrashModel(X0=X, rot=np.zeros(4, bool), blocks=[_Ground(0, 4), jt], rigid=[body],
                   prescribed=[Prescribed(np.array([0]), (0, 1, 2, 3, 4, 5))],
                   loads=[Load(np.array([3]), 0, 4.), Load(np.array([3]), 1, 3.)], T=0.5)
    s = CrashSolver(m)
    s.run()
    ux = float(s.u[3, 0])
    assert abs(ux / (0.5 * 4. / 2. * 0.5 ** 2) - 1) < 1e-6
    # a load applied at once gives at most twice its static deflection: F / kn and the elastic twist M / kr at
    # the lever arm, M = F arm, arm = 0.5 at the start and 0.75 at the end of the slide, kn = kr = 1e6
    arm = 0.5 + 0.25
    assert abs(float(s.u[3, 1])) < 2. * (3. / 1e6 + arm * 3. * arm / 1e6)
    # rotations blocked: only the elastic twist of the joint under the moment 3 x 0.5
    assert float(jt.TH.abs().max()) < 3 * 1.5 / 1e6
