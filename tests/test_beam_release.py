r"""Released rotations at the ends of beams and the temperature of fibre beams and trusses.

Both beam blocks (:class:`crashproof.explicit.beam.Beam`, :class:`crashproof.explicit.fibre_beam.FibreBeam`) with the same
square section, units kg, mm, ms (kN, GPa, J). References are closed forms of Timoshenko beam theory (force
method, written out in the tests), the uniaxial adiabatic heat balance, and end forces of OpenRadioss
(``verif/crash/connectors/fibre``, deck ``RELE``). The loads of the static cases are applied
slowly over many periods; their tolerances cover the residual vibration.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.beam import Beam  # noqa: E402
from crashproof.explicit.beam_sections import points_section  # noqa: E402
from crashproof.explicit.fibre_beam import FibreBeam  # noqa: E402
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import AdiabaticHeating, JohnsonCookHardening  # noqa: E402
from crashproof.explicit.restart import load_restart, save_restart  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.truss import Truss  # noqa: E402

E, NU, RHO = 210., 0.3, 7.85e-6
G = E / (2 * (1 + NU))
B = 10.
ALL = (0, 1, 2, 3, 4, 5)
KINDS = ['beam', 'fibre']
SY, SB, SN = 0.3, 0.5, 0.5


def square():
    """Square of side B: 4 x 4 points with the exact second moments"""
    c = B * (np.arange(4) - 1.5) / 4 * math.sqrt(16. / 15.)
    y, z = (a.ravel() for a in np.meshgrid(c, c))
    return points_section(y, z, np.full(16, B * B / 16), dy=np.zeros(16), dz=np.zeros(16))


def block(kind, conn, release=None, plastic=False, **kw):
    """Beam or FibreBeam with the section constants of :func:`square`"""
    sec = square()
    if kind == 'fibre':
        h = JohnsonCookHardening(SY, SB, SN) if plastic else None
        return FibreBeam(conn, sec, E, NU, RHO, h, release=release, **kw)
    p = dict(yield_a=SY, hard_b=SB, hard_n=SN) if plastic else {}
    return Beam(conn, sec.area, sec.Iyy, sec.Izz, sec.J, E, NU, RHO, release=release, df=kw.pop('df', 1e-30), **p, **kw)


A, I = B * B, B ** 4 / 12
KGA = 5. / 6. * G * A


def flex(a, P=1., M=0.):
    """Deflection and slope at the tip of a cantilever of length ``a`` under a tip force and a tip moment (Timoshenko)"""
    return P * a ** 3 / (3 * E * I) + P * a / KGA + M * a * a / (2 * E * I), P * a * a / (2 * E * I) + M * a / (E * I)


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('released', [False, True])
def test_propped_cantilever(kind, released):
    r"""Beam clamped at one node; the other end held by a clamped node, with its bending rotation released or not

    Load `P` at mid-span, applied slowly. Force method: the cantilever deflection at the load less that of the end
    reaction `R` (and end moment `M` when not released), chosen for zero deflection (and slope) at the
    end. The released end moment is zero to round-off, the reaction is `R`. Both cases need the release to be
    right: their deflections differ by a factor of more than two."""
    L, P, a = 100., 0.02, 50.
    ne = 2
    rel = np.zeros((ne, 2, 3), bool)
    rel[-1, 1, 1] = released
    X, conn = np.c_[np.linspace(0, L, ne + 1), np.zeros((ne + 1, 2))], np.c_[np.arange(ne), np.arange(1, ne + 1)]
    b = block(kind, conn, rel)
    T = 24.
    s = CrashSolver(CrashModel(X0=X, rot=np.ones(ne + 1, bool), blocks=[b], T=T, prescribed=[Prescribed([0, ne], ALL)],
                               loads=[Load([1], 2, P, Amplitude('smooth', T=T / 2))]))
    s.run()
    d, th = flex(a)                                             # load P = 1 at mid-span: at mid-span, and at the end
    de, the = d + th * (L - a), th
    fR, fM = flex(L), flex(L, 0., 1.)
    if released:
        R, M = P * de / fR[0], 0.
    else:
        R, M = np.linalg.solve([[fR[0], fM[0]], [fR[1], fM[1]]], [P * de, P * the])
    w = P * d - (R * (a ** 2 * (3 * L - a) / (6 * E * I) + a / KGA) + M * a * a / (2 * E * I))
    assert float(s.u[1, 2]) == pytest.approx(w, rel=1e-3)
    assert -float(s.fint[ne, 2]) == pytest.approx(R, rel=1e-3)
    end = float(s.mint[ne, 1].abs())
    assert end < 1e-10 * P * L if released else end == pytest.approx(abs(M), rel=1e-3)


@pytest.mark.parametrize('kind', KINDS)
def test_frame_with_hinged_girder(kind):
    r"""Portal frame, girder hinged to both clamped columns, slow side load `H` at the left knee

    The joints carry no moment: each column is a cantilever with the stiffness `k = 1/(h^3/3EI + h/kGA)` and the girder a
    spring `k_g = EA/l` between them, so that the knees move by `H (k + k_g)/(k (k + 2 k_g))` and `H k_g/(k (k + 2
    k_g))`. The moments at the knees are zero to round-off, those at the feet are the shear times `h`."""
    h, l, H = 60., 80., 0.02
    X = np.array([[0., 0, 0], [0, 0, h], [l, 0, h], [l, 0, 0]])
    rel = np.zeros((3, 2, 3), bool)
    rel[1] = [[False, True, True], [True, True, True]]          # also torsion at one end: the girder turns freely
    b = block(kind, [[0, 1], [1, 2], [2, 3]], rel)
    T = 24.
    s = CrashSolver(CrashModel(X0=X, rot=np.ones(4, bool), blocks=[b], T=T, prescribed=[
        Prescribed([0, 3], ALL), Prescribed([1, 2], (1,))], loads=[Load([1], 0, H, Amplitude('smooth', T=T / 2))]))
    s.run()
    k, kg = 1. / flex(h)[0], E * A / l
    u = H * np.array([k + kg, kg]) / (k * (k + 2 * kg))
    assert s.u[[1, 2], 0].numpy() == pytest.approx(u, rel=1e-3)
    ends = [float((b.M[e, 1] + f * float(b.L0[e]) * b.F[e, 2] / 2).abs()) for e, f in ((1, -1), (1, 1))]
    assert max(ends) < 1e-10 * H * h
    assert s.mint[[0, 3], 1].abs().numpy() == pytest.approx(k * u * h, rel=2e-3)


@pytest.mark.parametrize('kind', KINDS)
def test_hinge_turns_freely(kind):
    r"""Bar on a hinge, one and a half turns: no bending, axial force of the rotation

    The bending rotation is released at the clamped node. The free node starts with the velocity of a rigid
    rotation, so the bar goes round with constant angular velocity; the only steady force is `N = m \omega^2 L` of the
    free node. The sudden start makes the axial force oscillate between 0 and `2 N`; the length changes by `N/EA`
    and with it the angular velocity, which leaves a small bending moment. It is required to be below `10^{-2} N L`;
    without the release it would be `E I \theta/L`, more than `10^4` times this limit."""
    L, turns, T = 50., 1.5, 20.
    om = 2 * math.pi * turns / T
    rel = [[False, True, False], [False, False, False]]
    b = block(kind, [[0, 1]], rel)
    v0, w0 = np.array([[0., 0, 0], [0, 0, -om * L]]), np.array([[0., 0, 0], [0, om, 0]])
    s = CrashSolver(CrashModel(X0=np.array([[0., 0, 0], [L, 0, 0]]), rot=np.ones(2, bool), blocks=[b], T=T, v0=v0, w0=w0,
                               prescribed=[Prescribed([0], ALL)]))
    N, top = [], 0.
    while s.t < T * (1 - 1e-9):
        s.step()
        N.append(float(b.F[0, 0]))
        top = max(top, float(b.M.abs().max()), L * float(b.F[0, 1:].abs().max()))
    m = RHO * A * L / 2
    x = (s.X0 + s.u)[1].numpy()
    ang = om * s.t
    assert np.allclose(x, [L * math.cos(ang), 0., -L * math.sin(ang)], atol=2e-3 * L)
    assert np.mean(N) == pytest.approx(m * om ** 2 * L, rel=1e-2)
    assert top < 1e-2 * m * om ** 2 * L * L < 1e-4 * E * I * ang / L


@pytest.mark.parametrize('kind', KINDS)
def test_plastic_with_release(kind):
    r"""Tip driven far beyond yield with a released root: no end moment, closed energy balance

    The condition holds in every increment also when the section yields (axial force with bending), for the damping
    moments included (``df``), and the released rotation takes no energy."""
    rel = [[False, True, False], [False, False, True]]
    b = block(kind, [[0, 1]], rel, plastic=True, df=0.02)
    v = (0.4, 1.5, -2., 0.02, 0.12, 0.05)
    s = CrashSolver(CrashModel(X0=np.array([[0., 0, 0], [40., 0, 0]]), rot=np.ones(2, bool), blocks=[b], T=2., prescribed=[
        Prescribed([0], ALL)] + [Prescribed([1], (d,), 'velocity', x, Amplitude('table', [0., .1, 9.], [0., 1., 1.])) for d, x in enumerate(v)]))
    worst = 0.
    while s.t < 2. * (1 - 1e-9):
        s.step()
        F, M, L = (b.F + b.Fd)[0], (b.M + b.Md)[0], float(b.Lold[0])
        worst = max(worst, abs(float(-M[1] + L / 2 * F[2])), abs(float(M[2] - L / 2 * F[1])))
    Mp = SY * B ** 3 / 4
    assert worst < 1e-8 * Mp
    assert float(b.peeq()[0]) > 0.02 and float(b.M[0, 1:].abs().max()) > 0.2 * Mp
    e = s.E
    assert e['ALLIE'] + e['ALLKE'] + float(b.edamp.sum()) == pytest.approx(e['ALLWK'], rel=5e-3)


@pytest.mark.parametrize('kind', KINDS)
def test_torsion_released_at_both_ends(kind):
    r"""A bar released in torsion at both ends carries no torque, and its axes turn with the mean of its ends"""
    b = block(kind, [[0, 1]], [[True, False, False]] * 2)
    s = CrashSolver(CrashModel(X0=np.array([[0., 0, 0], [40., 0, 0]]), rot=np.ones(2, bool), blocks=[b], T=0.5, prescribed=[
        Prescribed([0], ALL), Prescribed([1], (0, 1, 2, 4, 5)), Prescribed([1], (3,), 'velocity', 0.4)]))
    s.run()
    assert float(b.M[0, 0].abs()) < 1e-10 * G * B ** 4 * 0.2 / 40.
    e2 = b.triad[0, 1].numpy()
    assert math.atan2(e2[2], e2[1]) == pytest.approx(0.1, abs=2e-3)       # half of 0.4 x 0.5


@pytest.mark.parametrize('kind', KINDS)
def test_time_step_with_releases(kind):
    r"""The released element is stable at its unreduced time step: random velocities do not grow in 500 increments

    The leapfrog energy fluctuates near the limit, so the largest speeds of the two halves are compared (factor
    1.3, as in ``test_fibre_beam.py``)."""
    rng = np.random.default_rng(0)
    v0, w0 = 1e-4 * rng.normal(size=(2, 3)), 1e-5 * rng.normal(size=(2, 3))
    b = block(kind, [[0, 1]], [[False, True, False], [True, True, True]])
    s = CrashSolver(CrashModel(X0=np.array([[0., 0, 0], [15., 0, 0]]), rot=np.ones(2, bool), blocks=[b], v0=v0, w0=w0,
                               dt_factor=0.98, T=1e9))
    top = []
    for _ in range(500):
        s.step()
        top.append(float(s.v.abs().max() + 15. * s.w.abs().max()))
    assert max(top[250:]) < 1.3 * max(top[:250])


@pytest.mark.parametrize('kind', KINDS)
def test_no_release_is_the_plain_element(kind):
    r"""An all-False release takes the path without releases; an element without released ends in a block that has some
    gives the results of the plain element (1e-12 of the largest value: the block then evaluates its forces twice)"""
    assert block(kind, [[0, 1]], np.zeros((2, 3), bool)).release is None
    out = []
    for rel in (None, np.array([[[0, 0, 0], [0, 0, 0]], [[0, 1, 0], [0, 0, 0]]], bool)):
        b = block(kind, [[0, 1], [2, 3]], rel, plastic=True)
        X = np.array([[0., 0, 0], [40., 0, 0], [0., 90, 0], [40., 90, 0]])
        s = CrashSolver(CrashModel(X0=X, rot=np.ones(4, bool), blocks=[b], T=0.5, prescribed=[Prescribed([0, 2], ALL)] + [
            Prescribed([1, 3], (d,), 'velocity', x) for d, x in enumerate((1., .5, -3., .1, .2, 0.))]))
        s.run()
        out.append(torch.cat((b.F, 0.1 * b.M), 1))
    a, c = out
    assert torch.allclose(a[0], c[0], rtol=0., atol=1e-12 * float(a[0].abs().max()))
    assert not torch.allclose(a[1], c[1], rtol=1e-2)


# -- temperature ---------------------------------------------------------------------------------
HOT = JohnsonCookHardening(SY, SB, SN, m=1., t_melt=1800., t_ref=298.)
RCP = 3.6e-4                                       # GPa/K, a tenth of steel, to make the softening large


@pytest.mark.parametrize('kind', ['fibre', 'truss'])
def test_adiabatic_heating(kind):
    r"""Bar in tension: temperature and stress of the adiabatic heat balance

    `\rho c_p\,dT = \eta\,\sigma\,d\bar\varepsilon_p` with `\sigma = (a + b\bar\varepsilon_p^n)(1 - (T - T_r)/(T_m - T_r))` integrates to
    `\hat T = 1 - \exp(-\eta W/(\rho c_p (T_m - T_r)))`, `W = a\bar\varepsilon_p + b\bar\varepsilon_p^{n+1}/(n+1)`. The increments use the
    temperature of their start, an error of first order (strain increments of 1e-4). Without heat capacity the
    temperature stays, and above the initial temperature the flow stress is reduced from the start."""
    def run(th):
        X = np.array([[0., 0, 0], [50., 0, 0]])
        if kind == 'truss':
            b = Truss([[0, 1]], A, E, NU, RHO, HOT, area='constant', thermal=th)
        else:
            b = FibreBeam([[0, 1]], square(), E, NU, RHO, HOT, thermal=th)
        free = () if kind == 'truss' else (Prescribed([0, 1], (3, 4, 5)),)
        s = CrashSolver(CrashModel(X0=X, rot=np.full(2, kind != 'truss'), blocks=[b], T=2., prescribed=[
            Prescribed([0], (0, 1, 2)), Prescribed([1], (1, 2)), Prescribed([1], (0,), 'velocity', 5.), *free]))
        s.run()
        return b, float(b.F.reshape(-1)[0]) / A, float(b.peeq()[0]), float(b.temp.max())
    eta = 0.9
    b, sg, ep, T = run(AdiabaticHeating(298., rho_cp=RCP, eta=eta))
    W = SY * ep + SB * ep ** (SN + 1) / (SN + 1)
    hot = 1. - math.exp(-eta * W / (RCP * 1502.))
    assert hot > 0.1                                            # the softening is large against the tolerance
    assert (T - 298.) / 1502. == pytest.approx(hot, rel=2e-3)
    assert sg == pytest.approx((SY + SB * ep ** SN) * (1. - hot), rel=2e-3)
    b, sg, ep, T = run(AdiabaticHeating(673.5))                 # a quarter of the way to melting
    assert T == 673.5 and sg == pytest.approx(0.75 * (SY + SB * ep ** SN), rel=1e-6)


def test_temperature_needs_heating():
    r"""The temperature term without ``thermal`` is refused, not ignored"""
    for make in (lambda: Truss([[0, 1]], A, E, NU, RHO, HOT), lambda: FibreBeam([[0, 1]], square(), E, NU, RHO, HOT)):
        with pytest.raises(ValueError, match='temperature term'):
            make()


def test_implicit_rate_with_temperature():
    r"""Rate term solved within the return mapping (``vp = 1``, no filter) together with a constant temperature

    Uniaxial: `\sigma = (a + b\bar\varepsilon_p^n)(1 + c\ln(\dot{\bar\varepsilon}_p/\dot\varepsilon_0))(1 - \hat T)` at the plastic strain rate of
    the end, taken from the last two plastic strains."""
    h = JohnsonCookHardening(SY, SB, SN, c=0.05, eps_dot0=1e-3, vp=1, fcut=math.inf, m=1., t_melt=1800., t_ref=298.)
    b = Truss([[0, 1]], A, E, NU, RHO, h, area='constant', thermal=AdiabaticHeating(673.5))
    s = CrashSolver(CrashModel(X0=np.array([[0., 0, 0], [50., 0, 0]]), rot=np.zeros(2, bool), blocks=[b], T=1., prescribed=[
        Prescribed([0], (0, 1, 2)), Prescribed([1], (1, 2)), Prescribed([1], (0,), 'velocity', 5.)]))
    old = 0.
    while s.t < 1. - 1e-9:
        old, t0 = float(b.epsp[0]), s.t
        s.step()
    ep = float(b.epsp[0])
    rate = (ep - old) / (s.t - t0)
    assert float(b.stress[0]) == pytest.approx(0.75 * (SY + SB * ep ** SN) * (1 + 0.05 * math.log(rate / 1e-3)), rel=1e-6)


@pytest.mark.parametrize('kind', KINDS)
def test_restart_with_releases_and_temperature(kind, tmp_path):
    """A run stopped half way in plastic flow, saved and loaded, equals the run without the stop bit for bit"""
    def mk():
        th = AdiabaticHeating(298., rho_cp=RCP, eta=0.9)
        kw = dict(thermal=th) if kind == 'fibre' else {}
        b = block(kind, [[0, 1]], [[False, True, False], [False, False, True]], plastic=True, df=0.02, **kw)
        t = Truss([[0, 1]], A, E, NU, RHO, HOT, area='constant', thermal=th)
        v = (0.4, 1.5, -2., 0.02, 0.12, 0.05)
        return CrashSolver(CrashModel(X0=np.array([[0., 0, 0], [40., 0, 0]]), rot=np.ones(2, bool), blocks=[b, t], T=2., prescribed=[
            Prescribed([0], ALL)] + [Prescribed([1], (d,), 'velocity', x, Amplitude('table', [0., .1, 9.], [0., 1., 1.])) for d, x in enumerate(v)]))
    a, b, c = mk(), mk(), mk()
    for _ in range(120):
        a.step()
    for _ in range(60):
        b.step()
    assert float(b.model.blocks[0].peeq()[0]) > 0. and float(b.model.blocks[1].temp.max()) > 298.
    save_restart(b, str(tmp_path / 'r.rst'))
    load_restart(c, str(tmp_path / 'r.rst'))
    for _ in range(60):
        c.step()
    assert c.t == a.t and torch.equal(c.u, a.u) and torch.equal(c.w, a.w)
    for x, y in zip(a.model.blocks, c.model.blocks):
        for k in ('F', 'M', 'Q', 'temp', 'edamp'):
            if hasattr(x, k):
                assert torch.equal(getattr(x, k), getattr(y, k)), k
        assert torch.equal(x.peeq(), y.peeq())


@pytest.mark.parametrize('kind, plastic, most', [('beam', False, 1.), ('fibre', False, 2.01), ('beam', True, 7.), ('fibre', True, 7.)])
def test_cost_of_releases(kind, plastic, most, monkeypatch):
    r"""Only the released elements of a block are evaluated again, and few times

    Ten bars, two of them with a hinge, driven into bending and torsion. The other eight have the forces of a block without
    releases, bit for bit but for the plastic ``FibreBeam`` (1e-12: its return mapping iterates until all points have converged).
    Evaluations of the section forces per increment, the one of the whole block included: 1 for the linear ``Beam``,
    whose hinge has a closed form, 2 for the elastic ``FibreBeam``, below 7 on average in plastic flow (before: up to 21)."""
    n = 10
    X = np.zeros((2 * n, 3))
    X[1::2, 0], X[:, 1] = 50., np.repeat(np.arange(n) * 100., 2)
    conn = np.arange(2 * n).reshape(-1, 2)
    rel = np.zeros((n, 2, 3), bool)
    rel[3, 1, 1] = rel[7, 0, 2] = True

    def run(release):
        b = block(kind, conn, release, plastic)
        amp = Amplitude('table', [0., .05, 9.], [0., 1., 1.])
        s = CrashSolver(CrashModel(X0=X, rot=np.ones(2 * n, bool), blocks=[b], T=.5, prescribed=[Prescribed(conn[:, 0], ALL)] + [
            Prescribed(conn[:, 1], (d,), 'velocity', x, amp) for d, x in enumerate((.1, 1., -3., .1, .2, .1))]))
        rows, f = [], type(b)._section_forces
        monkeypatch.setattr(type(b), '_section_forces', lambda o, L, *a: (rows.append(len(L)), f(o, L, *a))[1])
        s.run()
        monkeypatch.setattr(type(b), '_section_forces', f)
        return s, b, rows
    s0, b0, r0 = run(None)
    s1, b1, r1 = run(rel)
    free = ~rel.any((1, 2))
    assert s0.inc == s1.inc
    for x, y in ((b0.F, b1.F), (b0.M, b1.M)):
        assert torch.allclose(x[free], y[free], rtol=0., atol=(1e-12 if kind == 'fibre' and plastic else 0.) * float(x.abs().max()))
    assert set(r0) == {n} and set(r1) <= {n, 2} and r1.count(n) == r0.count(n)
    assert len(r1) <= most * len(r0)
    assert float((b1.triad[3] @ s1.mint[7])[1].abs()) < 1e-8 * float(b1.M.abs().max())
    assert not plastic or float(b1.peeq()[3]) > 1e-3


def test_release_with_finite_twist():
    r"""Hinge about ``y`` at the second end of a ``Beam`` with the strain of finite twist, plastic: no moment at the hinge"""
    b = block('beam', [[0, 1]], [[False] * 3, [False, True, False]], True, twist_axial='average')
    amp = Amplitude('table', [0., .1, 9.], [0., 1., 1.])
    s = CrashSolver(CrashModel(X0=np.array([[0., 0, 0], [50., 0, 0]]), rot=np.ones(2, bool), blocks=[b], T=1., prescribed=[
        Prescribed([0], ALL)] + [Prescribed([1], (d,), 'velocity', x, amp) for d, x in enumerate((.1, 1., -3., .4, .2, .1))]))
    s.run()
    m = b.triad[0] @ s.mint[1]
    assert float(b.epsp[0]) > 5e-3 and float(b.twist[0]) == pytest.approx(.4 * .95 / 50., rel=.02)
    assert float(m[1].abs()) < 1e-8 * float(m.abs().max())
