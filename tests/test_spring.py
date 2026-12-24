r"""
Tests of the spring blocks (:mod:`crashproof.explicit.spring`)
============================================================

Closed-form checks of :class:`~crashproof.explicit.spring.Spring4` (``/PROP/TYPE4``) and
:class:`~crashproof.explicit.spring.Spring13` (``/PROP/TYPE13``) in the solver
:class:`~crashproof.explicit.solver.CrashSolver`: the element time step, the discrete free
vibration of a spring-mass, the decay of a damped spring, the energy balance of a nonlinear
spring, the hardening flags, a spring that turns rigidly, the stiffness of the six degrees of
freedom of the beam-type spring and its energy balance under large rotation. The comparison with
OpenRadioss runs is in ``verif/crash/connectors/spring/or_spring_compare.py``.

Notes
-----
For an undamped linear oscillator `\ddot u = -\omega^2 u` the central-difference scheme of the
solver (``v^{1/2} = v^0 + \tfrac12 \Delta t a^0``) gives exactly
`u_n = v_0 \Delta t \sin(n \tilde\omega \Delta t) / \sin(\tilde\omega \Delta t)` with
`\sin(\tilde\omega \Delta t / 2) = \omega \Delta t / 2`, the closed form used below.
"""
import math

import numpy as np
import pytest
import torch

from crashproof.explicit.model import Amplitude, CrashModel, Prescribed
from crashproof.explicit.solver import CrashSolver
from crashproof.explicit.spring import Spring4, Spring13, SpringLaw


def _run(model, rec=None):
    s = CrashSolver(model)
    out = []
    while s.t < model.T * (1 - 1e-12):
        s.step()
        if rec is not None:
            out.append(rec(s))
    return s, np.asarray(out)


def _pair(d=(1., 0., 0.), L=1.):
    d = np.asarray(d, float)
    return np.array([[0., 0., 0.], L * d / np.linalg.norm(d)])


# ---------------------------------------------------------------------------------------------
def test_time_step_type4():
    r"""Element time step `m / (\sqrt{c^2 + m k} + c)` with `k = A K_u` (largest curve slope)"""
    m, k, c = 0.02, 2., 0.005
    b = Spring4([[0, 1]], m, SpringLaw(K=k, C=c))
    s = CrashSolver(CrashModel(X0=_pair(), blocks=[b]))
    assert math.isclose(float(b.stable_dt()[0]), m / (math.sqrt(c * c + m * k) + c), rel_tol=1e-14)
    assert math.isclose(s.dt, 0.9 * m / (math.sqrt(c * c + m * k) + c), rel_tol=1e-14)
    # a curve steeper than K raises the stiffness of the time step; A scales it
    law = SpringLaw(K=1., A=2., fct=([0., 1., 2.], [0., 3., 4.]), Ascale=0.5)
    b = Spring4([[0, 1]], m, law)
    CrashSolver(CrashModel(X0=_pair(), blocks=[b]))
    assert math.isclose(float(b.stable_dt()[0]), math.sqrt(m / (2. * 3. / 0.5)), rel_tol=1e-14)


def test_time_step_type13():
    r"""Beam-type spring: minimum of the translational and rotational steps, `k_r` with `L^2 K_{shear}`"""
    L, m, I = 2., 1e-3, 3e-3
    laws = [SpringLaw(K=k) for k in (12., 5., 7., 3., 4., 6.)]
    b = Spring13([[0, 1]], m, I, laws)
    CrashSolver(CrashModel(X0=_pair(L=L), rot=np.ones(2, bool), blocks=[b]))
    dt_t = math.sqrt(m / 12.)
    dt_r = math.sqrt(I / (6. + 7. * L * L))
    assert math.isclose(float(b.stable_dt()[0]), min(dt_t, dt_r), rel_tol=1e-14)


def test_spring_mass_discrete_frequency():
    r"""Free vibration of a fixed-free spring (mass `m/2` at the free node), any direction:
    the closed form of the central-difference solution to round-off"""
    m, k, v0 = 2., 50., 0.3
    d = np.array([1., 2., -0.5]) / np.linalg.norm([1., 2., -0.5])
    b = Spring4([[0, 1]], m, SpringLaw(K=k))
    v = np.zeros((2, 3))
    v[1] = v0 * d
    model = CrashModel(X0=_pair(d, 3.), blocks=[b], prescribed=[Prescribed(np.array([0]), (0, 1, 2))],
                       v0=v, T=5., dt_factor=0.3)
    s, u = _run(model, lambda s: (s.t, float((s.u[1] * torch.as_tensor(d)).sum())))
    w = math.sqrt(k / (m / 2))
    dt = s.dt
    wt = 2. * math.asin(w * dt / 2.) / dt
    u = u[:-1]                            # the last increment is shortened to end at T
    ref = v0 * dt * np.sin(wt * u[:, 0]) / math.sin(wt * dt)
    assert np.abs(u[:, 1] - ref).max() < 1e-12 * v0 / w


def test_damped_decay():
    r"""Damped spring-mass `\tfrac m2 \ddot u + c \dot u + k u = 0`: decay and frequency of the
    closed form

    First order in the increment: the damping force of the half-step rate lags by `dt/2`, which changes the
    apparent mass by `c\, dt / 2` and so the phase by `\omega_0 T c\, dt / (4 M)`. The energy is of second order,
    at most `(\omega_0 dt)^2 / 4`."""
    m, k, c, v0 = 2., 50., 0.4, 1.
    b = Spring4([[0, 1]], m, SpringLaw(K=k, C=c))
    v = np.zeros((2, 3))
    v[1, 0] = v0
    model = CrashModel(X0=_pair(), blocks=[b], prescribed=[Prescribed(np.array([0]), (0, 1, 2))],
                       v0=v, T=3., dt_factor=0.02)
    s, u = _run(model, lambda s: (s.t, float(s.u[1, 0]), s.E['ALLIE'] + s.E['ALLKE']))
    M = m / 2
    w0 = math.sqrt(k / M)
    z = c / (2 * M * w0)
    wd = w0 * math.sqrt(1 - z * z)
    ref = v0 / wd * np.exp(-z * w0 * u[:, 0]) * np.sin(wd * u[:, 0])
    assert np.abs(u[:, 1] - ref).max() < w0 * 3. * c * s.dt / (4 * M) * v0 / w0
    # the spring energy holds the damping work: internal + kinetic stays the initial kinetic
    assert np.abs(u[:, 2] - 0.5 * M * v0 ** 2).max() < (w0 * s.dt) ** 2 / 4 * 0.5 * M * v0 ** 2


def test_nonlinear_energy_balance():
    r"""Nonlinear elastic curve (``H = 0``): energy conserved, internal energy = curve integral"""
    x = np.array([-2., -0.5, 0., 0.5, 2.])
    y = np.array([-40., -5., 0., 5., 40.])
    law = SpringLaw(K=10., fct=(x, y), Ascale=2.)              # f(delta / 2)
    b = Spring4([[0, 1]], 1., law)
    v = np.zeros((2, 3))
    v[1, 0] = 3.
    model = CrashModel(X0=_pair(L=5.), blocks=[b], prescribed=[Prescribed(np.array([0]), (0, 1, 2))],
                       v0=v, T=2., dt_factor=0.05)
    s, h = _run(model, lambda s: (float(s.u[1, 0]), s.E['ALLIE'], s.E['ALLKE'], float(b.f[0])))
    e0 = 0.5 * 0.5 * 9.
    assert np.abs(h[:, 1] + h[:, 2] - e0).max() < 1e-3 * e0
    xs = np.linspace(0., h[:, 0].max(), 2001)
    def work(d):
        xx = xs[xs <= d]
        ff = np.interp(xx / 2., x, y)
        return float(((ff[1:] + ff[:-1]) * np.diff(xx)).sum() / 2.)
    i = np.argmax(h[:, 0])
    assert abs(h[i, 1] - work(h[i, 0])) < 1e-3 * e0
    assert np.allclose(h[:, 3], np.interp(h[:, 0] / 2., x, y), rtol=0, atol=1e-12)


def _cyclic(law, path, T=10.):
    r"""Force history of a spring along x whose node 2 follows the piecewise-linear ``path``"""
    t, d = path
    b = Spring4([[0, 1]], 1e-6, law)
    amp = Amplitude('table', np.asarray(t, float), np.asarray(d, float))
    model = CrashModel(X0=_pair(L=10.), blocks=[b], T=T, prescribed=[
        Prescribed(np.array([0]), (0, 1, 2)), Prescribed(np.array([1]), (1, 2)),
        Prescribed(np.array([1]), (0,), 'displacement', 1., amp)])
    model.dt_min_target = 1e-3
    s, h = _run(model, lambda s: (s.t, float(s.u[1, 0]), float(b.f[0])))
    return h


BIL = (np.array([-10., -1., 0., 1., 10.]), np.array([-28., -10., 0., 10., 28.]))   # 10 then 2


@pytest.mark.parametrize('H', [1, 2])
def test_hardening_isotropic_and_decoupled(H):
    r"""``H = 1`` (isotropic) and ``H = 2`` (decoupled): elastic unloading at `K`, yield on the curve"""
    law = SpringLaw(K=10., fct=BIL, H=H)
    h = _cyclic(law, ([0., 4., 6., 10.], [0., 2., 0., -3.]))
    f_at = lambda tt: h[np.argmin(abs(h[:, 0] - tt)), 2]
    assert abs(f_at(4.) - 12.) < 1e-6                          # on the curve at delta = 2
    assert abs(f_at(5.) - (12. - 10. * 1.)) < 1e-6             # unloading at K: delta = 1
    if H == 1:
        # isotropic: compression yields on the curve at the equivalent deformation -dp + f/K,
        # beyond the initial yield -10
        assert h[-1, 2] < -10. - 1e-6
    else:
        # decoupled: tension offset 0.8, compression offset 0: no force in between
        assert abs(f_at(5.5)) < 1e-12
        assert abs(f_at(10.) - np.interp(-3., *BIL)) < 1e-6


def test_hardening_isotropic_exact():
    r"""``H = 1``: after tension to `\delta = 2` and reversal, compression yields at the curve
    evaluated at the equivalent deformation `-\delta_p + f/K` (isotropic expansion)"""
    law = SpringLaw(K=10., fct=BIL, H=1)
    h = _cyclic(law, ([0., 4., 10.], [0., 2., -3.]))
    # tension: plastic offset 0.8 at delta = 2 (f = 12 = 10 (2 - 0.8)); compression with new
    # plastic q: f = K (delta - 0.8 + q), cumulated dp = 0.8 + q, so the curve abscissa
    # -dp + f/K = delta - 1.6 does not depend on q: f = curve(-4.6) = -17.2 at delta = -3
    assert abs(h[-1, 1] + 3.) < 1e-12
    assert abs(h[-1, 2] - np.interp(-4.6, *BIL)) < 1e-9


def test_hardening_kinematic():
    r"""``H = 4``: the force stays between the lower and the upper curve, unloading at `K`"""
    up = ([-10., 0., 10.], [-5., 5., 25.])
    lo = ([-10., 0., 10.], [-25., -5., 5.])
    h = _cyclic(SpringLaw(K=10., fct=up, H=4, fct3=lo), ([0., 4., 10.], [0., 2., -3.]))
    U = np.interp(h[:, 1], *up)
    Lo = np.interp(h[:, 1], *lo)
    assert np.all(h[:, 2] <= U + 1e-9) and np.all(h[:, 2] >= Lo - 1e-9)
    i = np.argmin(abs(h[:, 0] - 4.))
    assert abs(h[i, 2] - 9.) < 1e-6
    j = np.argmin(abs(h[:, 0] - 5.))
    assert abs(h[j, 2] - (9. - 10. * (2. - h[j, 1]))) < 1e-6


def test_failure():
    r"""``DeltaMax`` (times ``Ascale``): no force from the increment after the elongation passes it"""
    law = SpringLaw(K=10., dmax=0.5, Ascale=2.)
    h = _cyclic(law, ([0., 2.], [0., 2.]), T=2.)
    br = h[:, 1] > 1. + 2e-3
    assert np.all(h[br, 2] == 0.) and h[~br, 2].max() > 9.9


def test_rigid_rotation_no_force():
    r"""A spring turned rigidly (large rotation, node velocities of a rotation about node 1) keeps
    its length to second order and its force stays at the round-off of the step"""
    b = Spring4([[0, 1]], 1., SpringLaw(K=100.))
    X = _pair(L=2.)
    w = 1.
    amp_t = np.linspace(0., 3., 3001)
    model = CrashModel(X0=X, blocks=[b], T=3., prescribed=[
        Prescribed(np.array([0]), (0, 1, 2)),
        Prescribed(np.array([1]), (0, 1), 'displacement', np.array([[1., 1.]]),
                   Amplitude('table', amp_t, amp_t))])
    # node 2 on the circle: u = (2 cos(wt) - 2, 2 sin(wt)); one displacement per dof
    model.prescribed[1] = Prescribed(np.array([1]), (0,), 'displacement', 2.,
                                     Amplitude('table', amp_t, np.cos(w * amp_t) - 1.))
    model.prescribed.append(Prescribed(np.array([1]), (1,), 'displacement', 2.,
                                       Amplitude('table', amp_t, np.sin(w * amp_t))))
    model.prescribed.append(Prescribed(np.array([1]), (2,)))
    s, f = _run(model, lambda s: float(b.f[0]))
    assert np.abs(f).max() < 100. * 2. * 1e-6                 # chord error of the table only


# ---------------------------------------------------------------------------------------------
def _beam_spring(dof, K=(12., 5., 7., 3., 4., 6.), L=2., value=0.01):
    r"""Spring along x, node 1 fixed, node 2 given ``value`` in ``dof`` (others fixed) slowly"""
    laws = [SpringLaw(K=k) for k in K]
    b = Spring13([[0, 1]], 1e-3, 1e-3, laws)
    others = tuple(j for j in range(6) if j != dof)
    model = CrashModel(X0=_pair(L=L), rot=np.ones(2, bool), blocks=[b], T=1., prescribed=[
        Prescribed(np.array([0]), tuple(range(6))), Prescribed(np.array([1]), others),
        Prescribed(np.array([1]), (dof,), 'displacement', value, Amplitude('smooth', T=1.))])
    s, _ = _run(model)
    return s, b


@pytest.mark.parametrize('dof', range(6))
def test_type13_stiffness_each_dof(dof):
    r"""Static deformation of each dof: local force or moment `K_i \delta_i`, nodal reactions in
    equilibrium (the shear forces carry the moment `L F` between the nodes)"""
    K = (12., 5., 7., 3., 4., 6.)
    L, val = 2., 0.01
    s, b = _beam_spring(dof, K, L, val)
    f = b.f[0].numpy()
    exp = np.zeros(6)
    exp[dof] = K[dof] * val
    if dof in (1, 2):                     # transverse: the spring also stretches
        exp[0] = K[0] * (math.hypot(L, val) - L)
    elif dof == 4:                        # end rotation with fixed ends: shear L theta / 2
        exp[2] = K[2] * L * val / 2
    elif dof == 5:
        exp[1] = -K[1] * L * val / 2
    assert np.allclose(f, exp, rtol=2e-5, atol=1e-12)
    r = torch.cat([s.rf, s.rm], 1).numpy()
    # equilibrium of the reactions (inertia of the end of the smooth step: ~1e-7)
    X = (s.X0 + s.u).numpy()
    tol = 1e-5 * K[dof] * val
    assert np.abs(r[:, :3].sum(0)).max() < tol
    mom = r[:, 3:].sum(0) + np.cross(X[1], r[1, :3])
    assert np.abs(mom).max() < tol
    if dof == 1:                          # shear: end moments L/2 F at each node (current L)
        Lc = np.linalg.norm(X[1] - X[0])
        assert abs(r[0, 5] + Lc / 2 * f[1]) < tol and abs(r[1, 5] + Lc / 2 * f[1]) < tol


def test_type13_free_energy_and_rotation():
    r"""Free motion of a beam-type spring thrown with large rotation: energy balance and a
    rigid spin about the spring axis that leaves no force"""
    laws = [SpringLaw(K=k) for k in (4., 2., 3., 0.5, 0.8, 0.6)]
    b = Spring13([[0, 1, 2]], 0.01, 0.02, laws)
    X = np.array([[0., 0., 0.], [3., 2., 1.], [0., 0., 5.]])
    v0 = np.zeros((3, 3))
    w0 = np.zeros((3, 3))
    v0[1] = (0.3, -0.5, 0.8)
    w0[1] = (0.4, 0.2, -0.3)
    model = CrashModel(X0=X, rot=np.array([True, True, False]), blocks=[b], v0=v0, w0=w0, T=10.,
                       dt_factor=0.3, prescribed=[Prescribed(np.array([0]), tuple(range(6)))])
    s, e = _run(model, lambda s: s.E['ALLIE'] + s.E['ALLKE'])
    assert np.abs(e - e[0]).max() < 2e-3 * e[0]
    # rigid spin about the axis: both nodes free, equal angular velocity along e_x
    d = X[1] / np.linalg.norm(X[1])
    w = np.zeros((3, 3))
    w[:2] = 2. * d
    b2 = Spring13([[0, 1]], 0.01, 0.02, laws)
    model = CrashModel(X0=X, rot=np.array([True, True, False]), blocks=[b2], w0=w, T=3.)
    s, f = _run(model, lambda s: b2.f[0].abs().max().item())
    assert f.max() < 1e-12


DECK = """#RADIOSS STARTER
/BEGIN
springs
      2024         0
                  kg                  mm                  ms
                  kg                  mm                  ms
/NODE
         1                   0                   0                   0
         2                  10                   0                   0
         3                   0                   5                   0
         4                  10                   5                   0
/PART/1
p1
         1         0         0
/PART/2
p2
         2         0         0
/PROP/SPRING/1
s4
                0.02                                       0         0         0
                   2               0.005                   0                   0                   0
         7         1         0         0         0                            -1                   3
                   0                   0                 0.5                   0
/PROP/SPR_BEAM/2
s13
                0.01                0.02         0         0         0         0         0         0
""" + "".join("""%20s%20s                   0                   0                   0
         0         0         0         0         0                             0                   0
                   0                   0                   0                   0
""" % (k, 0.001) for k in (4, 2, 3, 0.5, 0.8, 0.6)) + """                   0                   0                   0         0
""" + "                   0                   0                   1                   2\n" * 6 + """/SPRING/1
         1         1         2
/SPRING/2
         2         3         4
/FUNCT/7
f
                  -1                 -20
                   0                   0
                   1                  20
/END
"""


def test_springs_from_deck(tmp_path):
    r"""Blocks, laws and rotational nodes read from ``/SPRING``, ``/PROP/SPRING``, ``/PROP/SPR_BEAM``"""
    import warnings
    from crashproof.explicit.spring import springs_from_deck
    from crashproof.radioss import read_starter
    fn = tmp_path / 'springs_0000.rad'
    fn.write_text(DECK)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        deck = read_starter(str(fn))
    blocks, rot = springs_from_deck(deck)
    b4, b13 = blocks
    assert isinstance(b4, Spring4) and isinstance(b13, Spring13)
    assert b4.conn.tolist() == [[0, 1]] and b4.mass == 0.02
    p = b4.law.normalised()
    assert (p.K, p.C, p.H, p.Ascale) == (2., 0.005, 1, 0.5)
    assert p.dmin == -0.5 and p.dmax == 1.5
    assert np.allclose(p.fct[1], [-20., 0., 20.])
    assert b13.conn[:, :2].tolist() == [[2, 3]] and b13.inertia == 0.02
    assert [l.K for l in b13.laws] == [4., 2., 3., 0.5, 0.8, 0.6]
    assert all(l.C == 0.001 for l in b13.laws)
    assert rot.tolist() == [2, 3]
