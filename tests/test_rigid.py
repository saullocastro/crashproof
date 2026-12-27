"""Rigid bodies (:mod:`crashproof.explicit.rigid`) in the central-difference solver.

Point-mass bodies (masses lumped at the slave nodes by a test block) are checked against closed
forms and against accurate ODE solutions (scipy, rtol 1e-11) of the Newton-Euler equations:

- mass properties for ICoG 1-4 and Ispher 1-3 (hand values);
- torque-free spin of an asymmetric body: kinetic energy and angular momentum conserved to
  round-off over 2000 increments, rigidity of the slaves exact, slave trajectory within
  O(dt^2) of the ODE solution; spin near the intermediate axis flips (instability) as in the ODE;
- free fall (gravity as nodal loads on the slaves): the centre follows ``v0 t - g t^2 / 2`` to
  round-off (central differences with the initial acceleration are exact for a constant force)
  and the angular momentum is unchanged;
- body on a spring attached at an off-centre slave: coupled translation and rotation against the
  ODE; energy balance ALLKE + ALLIE = initial kinetic energy;
- master with boundary conditions: pendulum about a fixed master (ICoG 3) against the ODE,
  prescribed spin of an unbalanced body: reaction moment ``w x (I w)``, spin-up reaction
  ``I_zz wdot`` and the work of the reaction equal to the kinetic energy;
- rigid bodies sharing nodes raise ``ValueError``.
"""
import os
import sys

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.rigid import RigidBody, expso3  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


class PointMasses:
    """Lumped masses at nodes, no forces, a fixed element time step; optional gravity (fext)"""

    def __init__(self, nodes, m, dt_elem, g=None):
        self.nodes, self.m, self.dt_elem = np.asarray(nodes), np.asarray(m, float), dt_elem
        self.g = None if g is None else np.asarray(g, float)

    def setup(self, s):
        self.c = torch.as_tensor(self.nodes, device=s.dev)
        self.eint = torch.zeros(1, dtype=s.dtype, device=s.dev)
        self.nn, self.dev, self.dtype = s.nn, s.dev, s.dtype

    def masses(self, scale):
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        m[self.c] = torch.as_tensor(self.m, dtype=self.dtype)
        return m, torch.zeros_like(m)

    def stable_dt(self):
        return torch.full((1,), self.dt_elem, dtype=self.dtype)

    def forces(self, s, dt):
        if self.g is not None:
            s.fext[self.c] += s.mass[self.c, None] * torch.as_tensor(self.g, dtype=self.dtype)


class Spring:
    """Linear spring between node pairs, force k (u_b - u_a) (as in test_explicit_framework)"""

    def __init__(self, conn, k):
        self.conn, self.k = np.asarray(conn), k

    def setup(self, s):
        self.c = torch.as_tensor(self.conn, device=s.dev)
        self.eint = torch.zeros(len(self.conn), dtype=s.dtype, device=s.dev)

    def masses(self, scale):
        return 0., 0.

    def stable_dt(self):
        return torch.full((len(self.conn),), np.inf, dtype=torch.float64)

    def forces(self, s, dt):
        d = s.u[self.c[:, 1]] - s.u[self.c[:, 0]]
        f = self.k * d
        s.fint.index_add_(0, self.c[:, 1], f)
        s.fint.index_add_(0, self.c[:, 0], -f)
        self.eint = 0.5 * self.k * (d ** 2).sum(1)


# an asymmetric body: 5 point masses around the origin, rotated
RHO = np.array([[0.6, 0.0, 0.0], [-0.3, 0.25, 0.0], [-0.3, -0.25, 0.1], [0.0, 0.0, 0.35],
                [0.1, -0.4, -0.2]])
MS = np.array([1.0, 2.0, 1.5, 0.7, 1.2])
ROT0 = Rotation.from_rotvec([0.3, -0.5, 0.7]).as_matrix()


def body_model(dt, T, w0, v0=(0., 0., 0.), g=None, extra_nodes=(), blocks=(), **kw):
    """Master node 0 (no mass) + slaves 1..5 at ROT0 @ RHO + (1, 2, 3)"""
    xc = np.array([1., 2., 3.])
    X = np.vstack([xc + [0.05, -0.02, 0.01], xc + RHO @ ROT0.T] + [np.atleast_2d(e) for e in extra_nodes])
    nn = len(X)
    v = np.zeros((nn, 3)); v[0] = v0
    w = np.zeros((nn, 3)); w[0] = w0
    pm = PointMasses(np.arange(1, 6), MS, dt / 0.9, g=g)
    rb = RigidBody(0, np.arange(1, 6), **kw)
    model = CrashModel(X0=X, blocks=[pm] + list(blocks), rigid=[rb], v0=v, w0=w, T=T)
    return model, rb


def inertia_about(xg, X, m):
    d = X - xg
    return sum(mi * ((di @ di) * np.eye(3) - np.outer(di, di)) for di, mi in zip(d, m))


def euler_ode(I0, w0, T, t_eval, xc0=None, V=None, f_ext=None, rho=None, M=None):
    """Rigid body ODE in global form: state (x_c, V, R (9), pi); returns the solution"""
    Ib = I0.copy()  # inertia in the initial (global) configuration: I_g = R Ib R^T

    def rhs(t, y):
        x, Vv, R, pi = y[:3], y[3:6], y[6:15].reshape(3, 3), y[15:18]
        Ig = R @ Ib @ R.T
        w = np.linalg.solve(Ig, pi)
        F = np.zeros(3); Mo = np.zeros(3)
        if f_ext is not None:
            F, Mo = f_ext(x, R)
        dR = np.cross(w[:, None], R, axis=0)
        return np.concatenate([Vv, F / M if M else np.zeros(3), dR.ravel(), Mo])
    y0 = np.concatenate([xc0 if xc0 is not None else np.zeros(3), V if V is not None else np.zeros(3),
                         np.eye(3).ravel(), I0 @ w0])
    return solve_ivp(rhs, (0, T), y0, t_eval=t_eval, rtol=1e-11, atol=1e-13, method='DOP853')


# ---------------------------------------------------------------------------------------------
def test_mass_properties_icog_ispher():
    r"""Mass, centre and inertia of a rigid body for ICoG 1 to 4 and Ispher 1 to 3, against hand values

    Principal moments to 1e-12 relative and the tensor to 1e-13. For collinear slaves Ispher 1 gives
    the mean moment, 2 raises the small one by a tenth of the largest, and 3 raises ``ValueError``."""
    X = np.array([[0.1, 0.2, 0.0], [1., 0., 0.], [-1., 0., 0.], [0., 2., 0.], [0., 0., 0.5]])
    m = np.array([0.5, 1.0, 1.0, 2.0, 1.5])
    J = (0.1, 0.2, 0.3, 0.01, 0.02, 0.03)
    Jm = np.array([[0.1, 0.01, 0.03], [0.01, 0.2, 0.02], [0.03, 0.02, 0.3]])
    madd = 0.25
    for icog in (1, 2, 3, 4):
        model = CrashModel(X0=X.copy(), blocks=[PointMasses(np.arange(5), m, 1e-3)],
                           rigid=[RigidBody(0, [1, 2, 3, 4], mass=madd, J=J, icog=icog, ispher=3)])
        s = CrashSolver(model)
        rb = model.rigid[0]
        mm = m[0] + madd
        if icog == 1:
            M = m.sum() + madd
            xg = (mm * X[0] + (m[1:, None] * X[1:]).sum(0)) / M
            I = Jm + inertia_about(xg, X, np.r_[mm, m[1:]])
        elif icog == 2:
            M = m.sum() + madd
            xg = (m[1:, None] * X[1:]).sum(0) / m[1:].sum()
            I = Jm + inertia_about(xg, X[1:], m[1:])
        elif icog == 3:
            M = m.sum() + madd
            xg = X[0]
            I = Jm + inertia_about(xg, X[1:], m[1:])
        else:
            M, xg, I = mm, X[0], Jm
        assert abs(rb.M - M) < 1e-14
        assert np.allclose(s.X0[0].numpy(), xg, atol=1e-14)
        assert np.allclose(np.sort(rb.Jp.numpy()), np.linalg.eigvalsh(I), rtol=1e-12)
        R = rb.R.numpy()
        assert np.allclose(R @ np.diag(rb.Jp.numpy()) @ R.T, I, atol=1e-13)
        assert np.linalg.det(R) > 0
    # Ispher 1 (mean), 2 (small moment increased by 0.1 of the largest)
    Xl = np.array([[0., 0., 0.], [-1., 0., 0.], [1., 0., 0.]])
    for isph, ref in ((1, [4. / 3] * 3), (2, [0.2, 2., 2.]), (3, [0., 2., 2.])):
        model = CrashModel(X0=Xl, blocks=[PointMasses([1, 2], [1., 1.], 1e-3)],
                           rigid=[RigidBody(0, [1, 2], ispher=isph)])
        if isph == 3:
            with pytest.raises(ValueError):
                CrashSolver(model)
            continue
        CrashSolver(model)
        assert np.allclose(np.sort(model.rigid[0].Jp.numpy()), ref, atol=1e-14)


def test_shared_nodes_error():
    r"""Two rigid bodies that share a slave node raise ``ValueError``"""
    X = np.zeros((4, 3)); X[:, 0] = np.arange(4)
    model = CrashModel(X0=X, blocks=[PointMasses(np.arange(4), np.ones(4), 1e-3)],
                       rigid=[RigidBody(0, [1, 2]), RigidBody(3, [2])])
    with pytest.raises(ValueError, match='sharing'):
        CrashSolver(model)


def _run_torque_free(w0, dt, T, nrec):
    model, rb = body_model(dt, T, w0, v0=(0.3, -0.1, 0.2))
    s = CrashSolver(model)
    xs0 = (s.X0 + s.u)[1:].numpy()
    xg0 = s.X0[0].numpy().copy()
    I0 = rb.I0.numpy()
    rec = []
    while s.t < T * (1 - 1e-12):
        s.step()
        if s.inc % nrec == 0:
            rec.append((s.t, s.E['ALLKE'], rb.angular_momentum().numpy().copy(),
                        (s.X0 + s.u).numpy().copy(), rb.w.numpy().copy()))
    return s, rb, rec, xs0, xg0, I0


def test_torque_free_conservation_and_ode():
    r"""Torque-free asymmetric body: conservation, rigidity, and the ODE solution

    Kinetic energy, angular momentum (both to 1e-12 relative) and slave distances (1e-12) are kept
    to round-off over 2000 increments. The slave positions are within 2e-4 of the ODE, and half the
    time step divides the error by 3.5 to 4.5 (second order)."""
    w0 = np.array([1.0, -2.0, 3.0])
    dt, T = 2e-3, 4.0
    s, rb, rec, xs0, xg0, I0 = _run_torque_free(w0, dt, T, 20)
    ke0 = 0.5 * rb.M * (0.3 ** 2 + 0.1 ** 2 + 0.2 ** 2) + 0.5 * w0 @ I0 @ w0
    ke = np.array([r[1] for r in rec])
    L = np.array([r[2] for r in rec])
    assert np.abs(ke - ke0).max() < 1e-12 * ke0
    assert np.abs(L - I0 @ w0).max() < 1e-12 * np.linalg.norm(I0 @ w0)
    # rigidity
    x = rec[-1][3]
    d0 = np.linalg.norm(xs0[:, None] - xs0[None], axis=2)
    d1 = np.linalg.norm(x[1:, None] - x[None, 1:], axis=2)
    assert np.abs(d1 - d0).max() < 1e-12
    # ODE: slave positions
    t = np.array([r[0] for r in rec])
    sol = euler_ode(I0, w0, T, t)
    err = 0.
    for k, r in enumerate(rec):
        R = sol.y[6:15, k].reshape(3, 3)
        xref = xg0 + np.array([0.3, -0.1, 0.2]) * r[0] + (xs0 - xg0) @ R.T
        err = max(err, np.abs(r[3][1:] - xref).max())
    # second order: error ~ (|w| dt)^2 * |w| T * radius
    assert err < 2e-4, err
    s2, rb2, rec2, *_ = _run_torque_free(w0, dt / 2, T, 40)
    err2 = 0.
    for k, r in enumerate(rec2):
        R = sol.y[6:15, k].reshape(3, 3)
        xref = xg0 + np.array([0.3, -0.1, 0.2]) * r[0] + (xs0 - xg0) @ R.T
        err2 = max(err2, np.abs(r[3][1:] - xref).max())
    assert 3.5 < err / err2 < 4.5, (err, err2)


def test_intermediate_axis_instability():
    r"""Spin close to the intermediate axis flips, as in the ODE solution

    The spin component along that axis reaches both signs, and the time of the first flip agrees
    with the ODE to one increment (error `dt/2`: the spin is stored at the half step)."""
    model, rb = body_model(1e-3, 0., np.zeros(3))
    CrashSolver(model)
    R0, J = rb.R.numpy(), rb.Jp.numpy()
    i = np.argsort(J)[1]
    w0 = 5.0 * R0[:, i] + 1e-3 * R0[:, np.argsort(J)[0]]
    dt, T = 1e-3, 12.0
    model, rb = body_model(dt, T, w0)
    s = CrashSolver(model)
    I0 = rb.I0.numpy()
    t, wi = [], []
    while s.t < T * (1 - 1e-12):
        s.step()
        t.append(s.t)
        wi.append(float(rb.R[:, i] @ rb.w))         # body component along the intermediate axis
    wi = np.array(wi)
    assert wi.min() < -4.0 and wi.max() > 4.0          # flips
    k = np.argmax(wi < 0)
    tq = np.array(t[k - 20:k + 20])                    # the ODE around the first flip
    sol = euler_ode(I0, w0, T, tq)
    wref = []
    for q in range(len(tq)):
        R = sol.y[6:15, q].reshape(3, 3)
        wg = np.linalg.solve(R @ I0 @ R.T, sol.y[15:18, q])
        wref.append(wg @ (R @ R0[:, i]))
    # zero crossings, interpolated; the spin is that of the half step: dt / 2 late
    tf = np.interp(0., [-wi[k - 1], -wi[k]], t[k - 1:k + 1])
    tfr = np.interp(0., -np.array(wref), tq)
    assert abs(tf - tfr) < dt, (tf, tfr)


def test_free_fall():
    r"""Spinning body under gravity: the centre follows `v_0 t + g t^2/2` to 1e-12

    Central differences are exact for a constant force. The angular momentum is unchanged (1e-12)
    and kinetic energy minus external work is constant to round-off (1e-12), as the work is that of
    the same constant force."""
    g = np.array([0., 0., -9.81])
    dt, T = 1e-3, 0.5
    w0 = np.array([0., 0., 4.])
    model, rb = body_model(dt, T, w0, v0=(1., 0., 2.))
    model.loads = [Load(nodes=np.arange(1, 6), dof=2, value=MS * g[2])]
    s = CrashSolver(model)
    xg0 = s.X0[0].numpy().copy()
    ke = []
    while s.t < T * (1 - 1e-12):
        s.step()
        ke.append(s.E['ALLKE'] - s.E['ALLWK'])
    t = s.t
    xref = xg0 + np.array([1., 0., 2.]) * t + 0.5 * g * t * t     # exact for a constant force
    assert np.allclose(s.u[0].numpy() + xg0, xref, atol=1e-12)
    # angular momentum unchanged by gravity (moment about the centre of mass is zero)
    assert np.allclose(rb.angular_momentum().numpy(), rb.I0.numpy() @ w0, atol=1e-12)
    # energy: kinetic - work of gravity
    assert np.ptp(ke) < 1e-12 * abs(ke[0])


def test_spring_attached_body():
    r"""Body on a spring at an off-centre slave: coupled translation and rotation against the ODE

    Second order in the increment: the slave positions agree to 3e-6 (measured 6.9e-7), and the energy
    balance holds to 5e-6 of the initial kinetic energy (measured 1.5e-6) at every increment."""
    # spring from slave 1 to an extra fixed node 6
    dt, T, k = 5e-4, 2.0, 200.
    w0 = np.array([0.5, 0.2, -0.4])
    xc = np.array([1., 2., 3.])
    x6 = xc + ROT0 @ RHO[0]
    model, rb = body_model(dt, T, w0, v0=(0.2, 0.5, -0.3), extra_nodes=[x6],
                           blocks=[Spring([[6, 1]], k)])
    model.prescribed = [Prescribed(nodes=np.array([6]), dofs=(0, 1, 2))]
    s = CrashSolver(model)
    xg0 = s.X0[0].numpy().copy()
    X1 = s.X0[1].numpy().copy()
    rho1 = X1 - xg0
    I0 = rb.I0.numpy()
    M = rb.M
    ke0 = s.E['ALLKE']

    def fext(x, R):
        u1 = x + R @ rho1 - X1
        F = -k * u1
        return F, np.cross(R @ rho1, F)
    t, xs, eb = [], [], []
    while s.t < T * (1 - 1e-12):
        s.step()
        eb.append(s.E['ALLKE'] + s.E['ALLIE'] - s.E['ALLWK'] - ke0)
        if s.inc % 100 == 0:
            t.append(s.t)
            xs.append((s.X0 + s.u)[1:6].numpy().copy())
    sol = euler_ode(I0, w0, T, np.array(t), xc0=xg0, V=np.array([0.2, 0.5, -0.3]), f_ext=fext, M=M)
    err = 0.
    for kk in range(len(t)):
        R = sol.y[6:15, kk].reshape(3, 3)
        xref = sol.y[:3, kk] + (s.X0[1:6].numpy() - xg0) @ R.T
        err = max(err, np.abs(xs[kk] - xref).max())
    assert err < 3e-6, err
    assert max(abs(e) for e in eb) < 5e-6 * ke0


def test_pendulum_fixed_master():
    r"""Physical pendulum about a fixed master (ICoG 3) against the ODE of its angle

    The final angle agrees to 3e-7 rad (error 7.3e-8, a quarter of it at half the increment: second
    order; the weights are loads, which also give the acceleration at the start) and the distance to the pivot to 1e-12. The reaction force is
    the weight only (1e-10), because the centre is taken at the master."""
    # physical pendulum: master fixed at the pivot (ICoG 3, centre at the master), gravity
    g = 9.81
    X = np.array([[0., 0., 0.], [0.5, 0., 0.], [1.0, 0., 0.]])
    m = np.array([0., 1., 2.])
    dt, T = 2e-4, 2.0
    model = CrashModel(X0=X, blocks=[PointMasses([1, 2], m[1:], dt / 0.9)],
                       loads=[Load(np.array([i]), 2, -g * m[i]) for i in (1, 2)],
                       rigid=[RigidBody(0, [1, 2], icog=3, ispher=3, J=(1e-2, 1e-2, 1e-2, 0, 0, 0))],
                       prescribed=[Prescribed(nodes=np.array([0]), dofs=(0, 1, 2, 3, 5))], T=T)
    s = CrashSolver(model)
    rb = model.rigid[0]
    Ip = 1e-2 + 0.25 + 2.0           # about y through the pivot
    mgl = g * (0.5 * 1 + 1.0 * 2)
    sol = solve_ivp(lambda t, y: [y[1], mgl / Ip * np.cos(y[0])], (0, T), [0., 0.],
                    t_eval=[T], rtol=1e-12, atol=1e-14)
    # angle phi measured downwards from +x about +y: x2 = (cos phi, 0, -sin phi)
    s.run()
    x2 = (s.X0 + s.u)[2].numpy()
    phi = np.arctan2(-x2[2], x2[0])
    assert abs(phi - sol.y[0, -1]) < 3e-7
    assert np.abs(x2[1]) < 1e-14 and abs(np.linalg.norm(x2) - 1.) < 1e-12
    # reaction of the fixed translations: -F (ICoG 3 convention: the centre is the master)
    assert np.allclose(rb.rf.numpy(), [0., 0., g * 3.], atol=1e-10)


def test_prescribed_spin_reactions():
    r"""Unbalanced body with a prescribed spin: reaction moment and work against the closed form

    The moment is `I \dot w + w \times (I w)` in the spin-up and `w \times (I w)` at constant spin,
    to 1e-3. The work of the reaction equals the kinetic energy `I_{zz} \Omega^2/2` to 1e-3, and the
    slaves move on circles (1e-12)."""
    # unbalanced body spun about global z through the master (translations fixed)
    X = np.array([[0., 0., 0.], [0.3, 0., 0.4], [-0.3, 0., -0.4], [0., 0.2, 0.]])
    m = np.array([0., 1., 1., 0.5])
    dt, T, Om, Tr = 1e-4, 0.6, 20., 0.2
    amp = Amplitude('table', t=np.array([0., Tr, 10.]), f=np.array([0., 1., 1.]))
    model = CrashModel(X0=X, blocks=[PointMasses([1, 2, 3], m[1:], dt / 0.9)],
                       rigid=[RigidBody(0, [1, 2, 3], icog=3, ispher=3)],
                       prescribed=[Prescribed(nodes=np.array([0]), dofs=(0, 1, 2, 3, 4)),
                                   Prescribed(nodes=np.array([0]), dofs=(5,), kind='velocity',
                                              value=Om, amplitude=amp)], T=T)
    s = CrashSolver(model)
    rb = model.rigid[0]
    I0 = rb.I0.numpy()
    work, rec = 0., []
    rm_old = np.zeros(3)
    while s.t < T * (1 - 1e-12):
        wh = rb.w.numpy().copy() if s.inc else np.zeros(3)
        s.step()
        work += 0.5 * (rm_old + rb.rm.numpy()) @ (s.dt * rb.w.numpy())
        rm_old = rb.rm.numpy().copy()
        if abs(s.t - 0.1) < 0.5 * dt or abs(s.t - T) < 0.5 * dt:
            rec.append((s.t, rb.rm.numpy().copy(), rb.R.numpy().copy(), rb.w.numpy().copy()))
    # spin-up: RM_z = I_zz wdot, plus the gyroscopic part
    t, rm, R, w = rec[0]
    Ig = R @ np.diag(rb.Jp.numpy()) @ R.T
    wdot = Om / Tr
    wz = Om * t / Tr
    ref = Ig @ np.array([0., 0., wdot]) + np.cross([0, 0, wz], Ig @ [0, 0, wz])
    assert np.allclose(rm, ref, rtol=1e-3, atol=1e-6 * abs(ref).max())
    # steady spin: RM = w x (I w) (rotating), RM_z = 0
    t, rm, R, w = rec[1]
    Ig = R @ np.diag(rb.Jp.numpy()) @ R.T
    ref = np.cross([0, 0, Om], Ig @ [0, 0, Om])
    assert np.allclose(rm, ref, rtol=1e-3, atol=1e-8 * abs(ref).max())
    assert abs(rm[2]) < 1e-8 * abs(ref).max()
    # slaves on circles; work of the reaction moment = kinetic energy
    x = (s.X0 + s.u).numpy()
    assert np.allclose(np.hypot(x[1:, 0], x[1:, 1]), np.hypot(X[1:, 0], X[1:, 1]), atol=1e-12)
    assert np.allclose(x[1:, 2], X[1:, 2], atol=1e-12)
    ke = 0.5 * I0[2, 2] * Om ** 2
    assert abs(s.E['ALLKE'] - ke) < 1e-10 * ke
    assert abs(work - ke) < 1e-3 * ke
    assert abs(s.E['ALLWK'] - ke) < 1e-3 * ke       # solver reaction work (rigid.reactions hook)


def test_expso3():
    r"""Rotation matrix of a rotation vector against scipy, for a finite and a small angle

    Absolute tolerance 1e-15, and 1e-17 for the small angle."""
    th = torch.tensor([0.3, -1.2, 0.5], dtype=torch.float64)
    assert np.allclose(expso3(th).numpy(), Rotation.from_rotvec(th.numpy()).as_matrix(), atol=1e-15)
    th = torch.tensor([1e-6, 2e-6, -1e-6], dtype=torch.float64)
    assert np.allclose(expso3(th).numpy(), Rotation.from_rotvec(th.numpy()).as_matrix(), atol=1e-17)


def _plate_with_body(icog=1, free=False, elements_in_body=False):
    r"""2 x 2 shells; the body holds nodes 1, 2, 4, 5, 7 and 8 (the two left elements are outside), or all; the main node is one of them or free"""
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    from crashproof.explicit.shell4 import Shell4
    X = np.array([[10. * i, 10. * j, 0.] for j in range(3) for i in range(3)] + [[60., 5., 0.]])
    b = Shell4(np.array([[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]]), 1., ElasticPlaneStress(70000., 0.3, 2.7e-9))
    b.part_id, b.elem_id = 3, 101 + np.arange(4)
    s = [0, 1, 2, 3, 5, 6, 7, 8] if elements_in_body else [2, 5, 7, 8]
    m = 9 if free else 4 if elements_in_body else 1
    r = RigidBody(m, [q for q in s + [4] if q != m], icog=icog, name='clamp')
    return CrashModel(X0=X, rot=np.ones(10, bool), blocks=[b], rigid=[r], added_mass=np.full(10, 1e-6), T=1e-4)


def _moved(f):
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        f()
    return [str(q.message) for q in w if 'moves the main node' in str(q.message)]


def test_warning_main_node_of_elements():
    r"""The set-up moves a main node that elements outside the body use: one warning with the body, the node, the part and what to do"""
    for icog in (1, 2):
        w = _moved(lambda: CrashSolver(_plate_with_body(icog)))
        assert len(w) == 1 and w[0].startswith('clamp: icog = %d moves the main node, node 1 (0-based)' % icog)
        assert '1 element outside the rigid body uses it' in w[0] and 'part 3 (Shell4): element 101)' in w[0] and 'icog = 3' in w[0]


def test_no_warning_main_node():
    r"""No warning when the node stays in place, when no element uses it, and when all elements at it belong to the body"""
    for kw in (dict(icog=3), dict(icog=4), dict(free=True), dict(elements_in_body=True)):
        assert _moved(lambda: CrashSolver(_plate_with_body(**kw))) == [], kw


def test_warning_main_node_batch():
    r"""In a batch the warning names the design"""
    from crashproof.explicit.batch_models import BatchSolver
    w = _moved(lambda: BatchSolver([_plate_with_body(free=True), _plate_with_body()], names=['free', 'corner']))
    assert len(w) == 1 and w[0].startswith('design corner: clamp: ')


def _main_node_job(rank, path):
    from crashproof.explicit.distributed import DistributedSolver
    w = _moved(lambda: DistributedSolver(_plate_with_body()))
    with open('%s/%d' % (path, rank), 'w') as f:
        f.write('\n'.join(w))


def test_warning_main_node_decomposed():
    r"""In a decomposed run the first process warns, with the elements of the whole model"""
    import tempfile
    from crashproof.explicit.distributed import spawn
    with tempfile.TemporaryDirectory() as path:
        spawn(_main_node_job, 2, (path,), threads=1)
        a, b = [open(os.path.join(path, str(k))).read() for k in (0, 1)]
    assert 'element 101)' in a and b == ''
