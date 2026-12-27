r"""Transverse shear of laminates and sandwich sections (:mod:`crashproof.explicit.interlaminar`) and the rules ``'interlaminar'`` and
``'core_shear'`` of the strength assessment: closed forms, the exact solution of Pagano (1969), equilibrium, shells with a given
shear strain in all element types and orientations, solid and cohesive elements, and the messages without strengths."""
import importlib.util
import math
import os

import numpy as np
import pytest
import torch

from crashproof.explicit.cohesive import BilinearTractionSeparation, Cohesive8
from crashproof.explicit.composite import LayeredSection, OrthotropicPlaneStress, Ply
from crashproof.explicit.failure_index import Rule, StrengthAssessment
from crashproof.explicit.fused_shell import fuse_model
from crashproof.explicit.hex8r import ElasticSolid, Hex8R
from crashproof.explicit.interlaminar import CoreShear, Interlaminar, TransverseShear
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed
from crashproof.explicit.plane_stress import ElasticPlaneStress
from crashproof.explicit.shell3 import Shell3
from crashproof.explicit.shell4 import Shell4, ShellQEPH
from crashproof.explicit.shell4fi import Shell4FI
from crashproof.explicit.solver import CrashSolver
from crashproof.explicit.tshell import TShell8

torch.set_default_dtype(torch.float64)
_trapz = getattr(np, 'trapezoid', None) or np.trapz
_p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'interlaminar', 'pagano.py')
_s = importlib.util.spec_from_file_location('pagano_strip', _p)
pagano = importlib.util.module_from_spec(_s)
_s.loader.exec_module(pagano)

CFRP = dict(E1=135e3, E2=9e3, nu12=0.3, G12=5e3, rho=1.6e-9, G13=5e3, G23=3e3)


def ply(**kw):
    return OrthotropicPlaneStress(**dict(CFRP, **kw))


def laminate(angles, t=0.25, m=None, ref=(1., 0., 0.), npt=1):
    m = m or ply()
    return LayeredSection([Ply(t, a, m, npt) for a in angles], ref=ref)


def sandwich(tf=1., tc=20., angles=(0., 0.), ref=(1., 0., 0.), face=None, foam=None):
    face, foam = face or ply(), foam or ElasticPlaneStress(70., 0.3, 5e-11)
    return LayeredSection([Ply(tf, angles[0], face, 2), Ply(tc, 0., foam, 2), Ply(tf, angles[1], face, 2)], ref=ref), face, foam


# ------------------------------------------------------------------------------------- distribution
def test_homogeneous_and_sandwich_closed_forms():
    r"""Homogeneous section: `1.5 (1 - 4\zeta^2) V/h`, also when it is divided into plies, and the shear factor 5/6. Sandwich with a
    core without stiffness: `V E_f t_f d/(2D)` in the core, `D = E_f(t_f^3/6 + t_f d^2/2)`, which is `V/d` to `(t_f/d)^2/3`, and
    the shear stiffness `G_c d^2/t_c` of thin faces"""
    s = laminate([0.] * 5)
    r = TransverseShear(s)
    for z in np.linspace(-0.5, 0.5, 23):
        assert np.allclose(r.coefficients(z), 1.5 * (1 - 4 * z * z) * np.eye(2), atol=1e-12)
    assert r.shear_factor(s) == pytest.approx([5 / 6, 5 / 6], rel=1e-12)
    tf, tc, V = 0.5, 20., 7.
    sec = sandwich(tf, tc, foam=ElasticPlaneStress(1e-3, 0., 5e-11))[0]
    h, d = tc + 2 * tf, tc + tf
    D = tf ** 3 / 6 + tf * d * d / 2
    q = TransverseShear(sec)
    for z in (-0.5 + tf / h, 0., 0.3):
        t = q.stress([V, 0.], h, z)
        assert t[0] == pytest.approx(V * tf * d / (2 * D), rel=1e-6) and t[1] == pytest.approx(0., abs=1e-12)
        assert t[0] == pytest.approx(V / d, rel=(tf / d) ** 2 / 3 * 1.01)
    assert q.stiffness(h)[0, 0] == pytest.approx(1e-3 / 2 * d * d / tc, rel=2e-3)
    assert q.shear_factor(sec)[0] < 1e-4                     # the mean modulus is that of the faces


@pytest.mark.parametrize('angles', [(0., 90.), (0., 30., -60., 90., 45.), (45., -45., -45., 45.)])
def test_equilibrium(angles):
    r"""For any layup: no shear stress at both surfaces, `\int\boldsymbol f\,dz = \boldsymbol I` (the shear force is recovered),
    continuity at the interfaces, `d\boldsymbol f/dz` equal to the stress gradients of lamination theory (independent numpy
    solution of the two bending modes)"""
    sec = laminate(angles)
    r = TransverseShear(sec)
    assert np.abs(r.coefficients(0.5)).max() < 1e-12 and np.abs(r.coefficients(-0.5)).max() == 0.
    g, w = np.polynomial.legendre.leggauss(3)
    tot = np.zeros((2, 2))
    for k in range(r.n):
        a, b = r.zeta[k:k + 2]
        tot += sum(0.5 * (b - a) * y * r.coefficients(0.5 * (a + b) + 0.5 * (b - a) * x, k) for x, y in zip(g, w))
        if k:
            assert np.allclose(r.coefficients(a, k - 1), r.coefficients(a, k), atol=1e-12)
    assert np.allclose(tot, np.eye(2), atol=1e-12)
    # stresses for M = (1, 0, 0) and (0, 1, 0), N = 0: their gradients balance the slope of the shear stress
    m = ply()
    d = 1 - m.nu12 ** 2 * m.E2 / m.E1
    Q0 = np.array([[m.E1, m.nu12 * m.E2, 0], [m.nu12 * m.E2, m.E2, 0], [0, 0, d * m.G12]]) / d
    Q = []
    for a in np.radians(angles):
        c, s = math.cos(a), math.sin(a)
        T = np.array([[c * c, s * s, c * s], [s * s, c * c, -c * s], [-2 * c * s, 2 * c * s, c * c - s * s]])
        Q.append(T.T @ Q0 @ T)
    K = np.zeros((6, 6))
    for k in range(r.n):
        a, b = r.zeta[k:k + 2]
        for i in range(2):
            for j in range(2):
                K[3 * i:3 * i + 3, 3 * j:3 * j + 3] += Q[k] * (b ** (i + j + 1) - a ** (i + j + 1)) / (i + j + 1)
    for k in range(r.n):
        z = 0.5 * (r.zeta[k] + r.zeta[k + 1])
        e = 1e-5
        slope = (r.coefficients(z + e, k) - r.coefficients(z - e, k)) / (2 * e)
        s1, s2 = [Q[k] @ (x[:3] + z * x[3:]) for x in (np.linalg.solve(K, np.eye(6)[3]), np.linalg.solve(K, np.eye(6)[4]))]
        assert np.allclose(slope, -np.array([[s1[0], s2[2]], [s1[2], s2[1]]]), rtol=1e-8, atol=1e-7)


@pytest.mark.parametrize('case, limits', [('homogeneous', (0.03, 0.002)), ('[0/90/0]', (0.17, 0.007)), ('[0/90]', (0.017, 0.0015)),
                                          ('[0/90]s', (0.024, 0.0015)), ('[90/0/90]', (0.012, 0.0015)), ('sandwich 1/20/1', (0.016, 0.001)),
                                          ('sandwich 1/20/2', (0.026, 0.0015))])
def test_against_pagano(case, limits):
    r"""Exact solution of a strip in cylindrical bending under a sine pressure, spans of 10 and 50 thicknesses: error at the
    interfaces divided by the largest exact stress. The limits are the errors of lamination theory, rounded up; they
    fall with the square of the span"""
    plies = pagano.CASES[case]
    for S, lim in zip((10, 50), limits):
        z, t = pagano.exact(plies, S)
        assert _trapz(t, z) == pytest.approx(1., rel=1e-3)
        i = np.arange(1, len(plies)) * 41 if len(plies) > 1 else [20]
        assert np.abs(pagano.recovered(plies, z[i]) - t[i]).max() / t.max() < lim


# ------------------------------------------------------------------------------------- criteria
def test_criteria():
    r"""Values by hand, `f(RF\,\sigma) = 1`, no part of a compressive normal stress, and the errors for wrong strengths"""
    c = Interlaminar(S13=80., S23=50., ZT=40.)
    s = torch.tensor([[40., 0., 0.], [0., 30., -500.], [40., 25., 20.], [8., 0., 36.]])
    f = c.exposure(s)[0]
    assert np.allclose(f[:, 0], [0.5, 0.6, math.sqrt(0.75), 0.]) and np.allclose(f[:, 1], [0., 0., 0., math.sqrt(0.01 + 0.81)])
    assert np.allclose(c.exposure(s / f.max(1)[0][:, None])[0].max(1)[0], 1.)
    assert np.allclose(Interlaminar(S=80.).exposure(s)[0][:, 1], 0.)
    assert np.allclose(CoreShear(S=2.).exposure(torch.tensor([[3., 4., 9.]]))[0], [[2.5]])
    for q in (dict(), dict(S13=1.), dict(S=1., S13=2.), dict(S13=1., S23=0.), dict(S=1., ZT=-1.)):
        with pytest.raises(ValueError):
            Interlaminar(**q)


# ------------------------------------------------------------------------------------- shells
def sheared(section, cls=ShellQEPH, g=(1e-3, 0.), turn=0., roll=0, n=2, T=1e-4, fuse=False):
    r"""Square patch with the constant transverse shear strains ``g`` in global axes: `w = g_1 x + g_2 y` without rotations. ``turn``
    rotates the patch in its plane (degrees), ``roll`` starts the connectivity at another corner."""
    x, y = np.meshgrid(np.linspace(0, 10, n + 1), np.linspace(0, 10, n + 1), indexing='ij')
    a = math.radians(turn)
    X = np.stack([x.ravel() * math.cos(a) - y.ravel() * math.sin(a), x.ravel() * math.sin(a) + y.ravel() * math.cos(a), 0 * x.ravel()], 1)
    i = np.arange(len(X)).reshape(n + 1, n + 1)
    c = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    c = np.roll(c, roll, 1)
    if cls is Shell3:
        c = np.concatenate((c[:, [0, 1, 2]], c[:, [0, 2, 3]]))
    b = cls(c, sum(p.t for p in section.plies), section)
    al, z = np.arange(len(X)), np.zeros((len(X), 3))
    u = z.copy()
    u[:, 2] = g[0] * X[:, 0] + g[1] * X[:, 1]
    amp = Amplitude('table', [0., T], [0., 1.])
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[b], T=T,
                   prescribed=[Prescribed(al, (0, 1, 2), 'displacement', u, amp), Prescribed(al, (3, 4, 5), 'displacement', z, amp)])
    if fuse:
        assert fuse_model(m) == 1
    return m


def assess(model, rules, **kw):
    s = CrashSolver(model)
    a = StrengthAssessment(rules, every=10 ** 6, **kw)
    a.setup(s)
    s.run()
    a.evaluate()
    return a, a.envelope(0), a.summary()


def by_hand(angles, g, strengths, tp=0.25, k=5 / 6):
    r"""Reserve factor and interface of a laminate of :data:`CFRP` for the shear strain ``g``: shear force of the shell from the
    mean moduli, distribution from :class:`TransverseShear` (checked above), criterion written out"""
    G = sum(np.array([[c * c, c * s], [c * s, s * s]]) * CFRP['G13'] + np.array([[s * s, -c * s], [-c * s, c * c]]) * CFRP['G23']
            for c, s in [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in angles]) / len(angles)
    r = TransverseShear(laminate(angles, tp))
    h = tp * len(angles)
    V = k * h * G @ np.asarray(g)
    best = (0., None)
    for i in range(len(angles) - 1):
        for q in (i, i + 1):
            c, s = math.cos(math.radians(angles[q])), math.sin(math.radians(angles[q]))
            t = np.array([[c, s], [-s, c]]) @ r.stress(V, h, r.zeta[i + 1])
            f = math.hypot(t[0] / strengths['S13'], t[1] / strengths['S23'])
            best = max(best, (f, i))
    return 1. / best[0], best[1]


@pytest.mark.parametrize('cls, fuse', [(Shell4, False), (ShellQEPH, False), (Shell4FI, False), (Shell3, False), (Shell4, True),
                                       (ShellQEPH, True), (Shell3, True)])
def test_shells_with_given_shear_strain(cls, fuse):
    r"""[0/45/-45/90] under two shear strains, all shell elements, torch and compiled: the reserve factor and the interface found by
    hand (1e-4, the strain is 1e-3), whatever the orientation of the patch and the first node of the elements"""
    ang, S = (0., 45., -45., 90.), dict(S13=90., S23=50.)
    for turn, roll in ((0., 0), (35., 1), (-70., 2)):
        g = (1e-3, 4e-4)
        a, e, sm = assess(sheared(laminate(ang), cls, g, turn, roll, fuse=fuse), Rule('interlaminar', S))
        # interior points: the middle of the plies and the maxima, never above both neighbours by much; only interfaces here
        rf, k = by_hand(ang, g, S)
        i = e['interface'] >= 0
        assert (e['rf'] <= rf * (1 + 1e-4)).all()
        assert np.allclose(e['rf'][i], rf, rtol=1e-4) and (e['interface'][i] == k).all()
        r = sm['parts'][0]
        assert r['criterion'] == 'interlaminar' and r['mode'] == 'shear' and r['point'] is None and -0.5 < r['zeta'] < 0.5
        assert [x['check'] for x in sm['not_assessed']] == ['in-plane']


def test_interior_of_a_ply():
    r"""[90/0/90]: the largest shear stress is in the middle of the 0 ply, `RF = S_{13}/\tau_{max}`; it is reported as the ply, without an
    interface"""
    ang, g, S = (90., 0., 90.), (1e-3, 0.), dict(S13=90., S23=90.)
    a, e, sm = assess(sheared(laminate(ang), g=g), Rule('interlaminar', S))
    r = TransverseShear(laminate(ang))
    V = 5 / 6 * 0.75 * (5e3 + 2 * 3e3) / 3 * g[0]
    assert np.allclose(e['rf'], 90. / r.stress([V, 0.], 0.75, 0.)[0], rtol=1e-4)
    p = sm['parts'][0]
    assert (p['ply'], p['interface'], p['zeta']) == (1, None, pytest.approx(0., abs=1e-12))


def test_sandwich_core_and_notes():
    r"""Sandwich panel: core shear stress `V/d` against its strength (to `(t_f/d)^2/3` and the bending of the core), the interfaces of
    the core belong to the core rule, and a note on the shear stiffness gives a factor that brings it to `G_c d^2/t_c`"""
    sec, face, foam = sandwich(0.5, 20.)
    a, e, sm = assess(sheared(sec), [Rule('core_shear', dict(S=0.1), material=foam), Rule('interlaminar', dict(S=80.))])
    V = float(a.solver.model.blocks[0].Qres[0].norm())
    assert np.allclose(e['rf'], 0.1 * 20.5 / V, rtol=5e-3)
    p = sm['parts'][0]
    assert (p['criterion'], p['ply']) == ('core_shear', 1) and p['n_below'] == 4
    assert [x['check'] for x in sm['not_assessed']] == ['in-plane', 'in-plane']
    t, = [x for x in sm['notes'] if 'too stiff' in x]
    k = float(t.split('shear_factor=')[1].split()[0])
    m = sheared(sandwich(0.5, 20.)[0])
    m.blocks[0].kshear = k
    s = CrashSolver(m)
    s.run()
    assert float(s.model.blocks[0].Qres[0].norm()) == pytest.approx(70. / 2.6 * 20.5 ** 2 / 20. * 1e-3, rel=1e-2)
    # an orthotropic core that no core rule covers
    core = ply(E1=100., E2=100., G12=40., G13=40., G23=25.)
    a, e, sm = assess(sheared(sandwich(foam=core)[0]), Rule('interlaminar', dict(S=80.)))
    assert any('look like a core' in x for x in sm['notes'])


def test_no_strengths_no_check():
    r"""Without strengths the check is not made and the output says so, for laminates and for sandwich cores; wrong rules raise"""
    S = dict(XT=2200., XC=1200., YT=60., YC=150., SL=80.)
    a, e, sm = assess(sheared(laminate((0., 90.))), Rule('max_stress', S))
    x, = sm['not_assessed']
    assert x['check'] == 'interlaminar' and 'no strengths S13, S23' in x['reason'] and '1 of 1' in x['reason']
    assert sm['parts'][0]['interface'] is None and len(a.FIELDS) == 6 and 'RF_interface' not in a.fields()
    a, e, sm = assess(sheared(laminate((0., 90.))), [Rule('max_stress', S), Rule('interlaminar')])
    assert [x['check'] for x in sm['not_assessed']] == ['interlaminar']
    a, e, sm = assess(sheared(sandwich()[0]), Rule('max_stress', S))
    assert [x['check'] for x in sm['not_assessed']] == ['core_shear', 'in-plane'] and 'plies [1]' in sm['not_assessed'][0]['reason']
    one = lambda r: StrengthAssessment(r).setup(CrashSolver(sheared(sandwich()[0])))
    for r, t in ((Rule('core_shear', dict(S=1.)), 'name the core'), (Rule('core_shear', dict(S=1.), plies=[7]), 'plies 0 to 2'),
                 (Rule('core_shear', dict(S=1., ZT=1.), plies=[1]), 'unknown strengths'), (Rule('interlaminar', dict(S13=1.)), 'S23 missing')):
        with pytest.raises(ValueError, match=t):
            one(r)
    with pytest.raises(ValueError, match='plies is for'):
        Rule('hashin', S, plies=[0])
    a, e, sm = assess(sheared(laminate((0., 90., 90., 0.))), Rule('interlaminar', dict(S=80., ZT=40.)))
    assert any('ZT is not used' in x for x in sm['notes']) and (e['interface'] == 1).all()
    assert set(a.fields()['RF_interface']) == {1} and a.FIELDS[-1][0] == 'RF_interface'


def test_strip_under_sine_pressure():
    r"""Whole chain in a run: simply supported strip [0/90/0], span 20 thicknesses, plane strain, sine load applied slowly with
    damping. The interlaminar stress at the interface near the support against the exact solution of Pagano: the shell adds the error of its
    mesh to that of lamination theory (4.4 % here), together below 6 %"""
    n, L, t = 20, 20., 1.
    m = ply(E1=25e3, E2=1e3, nu12=0.25, G12=500., G13=500., G23=200., rho=1e-9)
    x = np.linspace(0., L, n + 1)
    X = np.concatenate([np.stack([x, 0 * x + y, 0 * x], 1) for y in (0., 1.)])
    c = np.stack([np.arange(n), np.arange(n) + 1, np.arange(n) + n + 2, np.arange(n) + n + 1], 1)
    b = ShellQEPH(c, t, LayeredSection([Ply(t / 3, a, m, 3) for a in (0., 90., 0.)]))
    al = np.arange(2 * n + 2)
    q0, T = 1e-3, 4e-3
    F = q0 * np.sin(np.pi * X[:, 0] / L) * (L / n) * 0.5
    amp = Amplitude('smooth', T=0.75 * T)
    mod = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[b], T=T, loads=[Load(al, 2, F, amp)],
                     prescribed=[Prescribed(al, (1, 3, 5)), Prescribed([0, n, n + 1, 2 * n + 1], (2,)), Prescribed([0, n + 1], (0,))])
    fuse_model(mod)
    a, e, sm = assess(mod, Rule('interlaminar', dict(S=1.), plies=[0, 1, 2]))
    z, tau = pagano.exact([(1., k, dict(E1=25e3, E2=1e3, nu12=0.25, G12=500., G23=200., nu23=0.25)) for k in (0, 90, 0)], 20)
    V = q0 * L / math.pi * math.cos(math.pi * 0.5 / n)       # mean of the first element, at its centre
    ref = t / (V * tau.max())
    assert e['rf'][0] == pytest.approx(ref, rel=0.06) and e['rf'][0] == pytest.approx(e['rf'][-1], rel=1e-2)
    assert sm['parts'][0]['element'] in (0, n - 1)


# ------------------------------------------------------------------------------------- solids and cohesive elements
def test_solid_and_cohesive_elements():
    r"""One element with given shear and opening: shear and normal stress on the plane of the layer, also when the layer is turned in
    space (1e-3 for the strain 1e-4), and the strengths of the cohesive law"""
    X = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
    c = np.arange(8)[None]
    a = 0.7
    R = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    E, nu = 1e4, 0.
    d = np.array([3e-5, 4e-5, 1e-4])                         # shear and opening of the top face
    amp = Amplitude('table', [0., 1e-4], [0., 1.])
    ref = math.sqrt((E / 2 * 5e-5 / 2.) ** 2 + (E * 1e-4 / 3.) ** 2)
    for kind in ('hex', 'tshell', 'cohesive'):
        for M in (np.eye(3), R):
            law = BilinearTractionSeparation(EN=E, ES=E / 2, TN=3., TS=2., GIC=1., GIIC=1.) if kind == 'cohesive' else ElasticSolid(E, nu, 1e-9)
            b = {'hex': Hex8R, 'tshell': TShell8, 'cohesive': lambda c, m: Cohesive8(c, m, rho=1e-9)}[kind](c, law)
            Y = X * [1, 1, 0.] if kind == 'cohesive' else X
            u = np.zeros((8, 3))
            u[4:] = d
            mod = CrashModel(X0=Y @ M.T, rot=np.zeros(8, bool), blocks=[b], T=1e-4,
                             prescribed=[Prescribed(np.arange(8), (0, 1, 2), 'displacement', u @ M.T, amp)])
            rule = Rule('interlaminar') if kind == 'cohesive' else Rule('interlaminar', dict(S=2., ZT=3.), blocks=[0])
            an, e, sm = assess(mod, rule)
            assert e['rf'][0] == pytest.approx(1. / ref, rel=1e-3), (kind, e['rf'])
            assert (sm['parts'][0]['mode'], sm['parts'][0]['ply']) == ('tension', None)
    with pytest.raises(ValueError, match='no element of the selected'):   # solids only when the rule names them
        StrengthAssessment(Rule('interlaminar', dict(S=2.))).setup(CrashSolver(CrashModel(
            X0=X, rot=np.zeros(8, bool), blocks=[Hex8R(c, ElasticSolid(E, nu, 1e-9))], T=1.)))


def test_restart_keeps_the_interface(tmp_path):
    r"""The envelope continues from a restart file: reserve factor, interface, ply and position are those of the run without a stop"""
    from crashproof.explicit.restart import load_restart, save_restart
    rule = lambda: StrengthAssessment(Rule('interlaminar', dict(S13=90., S23=50.)), every=5)

    def start():
        s = CrashSolver(sheared(laminate((0., 45., -45., 90.)), g=(1e-3, 4e-4)))
        a = rule()
        a.setup(s)
        s.model.monitors.append(a)
        return s, a
    s, a = start()
    for _ in range(20):
        s.step()
    save_restart(s, str(tmp_path / 'r.pt'))
    t, b = start()
    load_restart(t, str(tmp_path / 'r.pt'))
    x, y = a.envelope(0), b.envelope(0)
    assert b.n_eval == a.n_eval == 4 and (x['interface'] >= -1).all() and np.isfinite(x['zeta']).all()
    for k in x:
        assert np.array_equal(x[k], y[k], equal_nan=x[k].dtype.kind == 'f'), k
