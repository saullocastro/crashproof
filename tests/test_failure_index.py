r"""Strength assessment (:mod:`crashproof.explicit.failure_index`): criteria against independent formulas, laminates against
classical lamination theory, the envelope over time and the output in the run folder.

The laminate tests prescribe the motion of every node, so the strains are known and there is no vibration: the reference
is written out in numpy from the ply stiffness, without the code of the module.
"""
import json
import math
import subprocess
import sys

import numpy as np
import pytest
import torch
from scipy.optimize import brentq

from crashproof.explicit.agent_output import AgentOutput
from crashproof.explicit.composite import LayeredSection, OrthotropicPlaneStress, Ply
from crashproof.explicit.failure_index import (MaxStrain, MaxStress, Rule, StrengthAssessment, TsaiWu, VonMises,
                                               margin_of_safety, material_strengths, reserve_factor)
from crashproof.explicit.failure import FailureMaterial, TabulatedFailure
from crashproof.explicit.fused_shell import fuse_model
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed
from crashproof.explicit.plane_stress import ElasticPlaneStress, J2JohnsonCookPlaneStress, JohnsonCookHardening
from crashproof.explicit.ply_damage import HashinCriterion, PlyDamage, PuckCriterion
from crashproof.explicit.shell4 import Shell4, ShellQEPH
from crashproof.explicit.shell4fi import Shell4FI
from crashproof.explicit.solver import CrashSolver
from crashproof.explicit.truss import Truss

torch.set_default_dtype(torch.float64)
S = dict(XT=2200., XC=1200., YT=60., YC=150., SL=80.)
E1, E2, NU12, G12, RHO = 135e3, 9e3, 0.3, 5e3, 1.6e-9


def stresses(n=400, seed=0):
    g = np.random.default_rng(seed)
    return g.uniform(-1, 1, (n, 3)) * np.array([1500., 100., 90.])


# ------------------------------------------------------------------------------------- criteria
def test_tsai_wu_reserve_factor_is_the_load_factor():
    r"""The reserve factor against a root of the Tsai-Wu polynomial found by bisection, and against 1/F.

    `F(\lambda\sigma) = 1` is solved with brentq (relative tolerance 1e-13) on the polynomial written here. The closed
    form agrees to 1e-10, also for stresses where the linear part is negative and dominates."""
    s = stresses()
    s[:50, 1] = -np.abs(s[:50, 1])
    s[:50, 0], s[:50, 2] = 0., 1e-3
    f12 = -0.5
    F1, F2 = 1 / S['XT'] - 1 / S['XC'], 1 / S['YT'] - 1 / S['YC']
    F11, F22, F66 = 1 / S['XT'] / S['XC'], 1 / S['YT'] / S['YC'], 1 / S['SL'] ** 2

    def F(x):
        return F1 * x[0] + F2 * x[1] + F11 * x[0] ** 2 + F22 * x[1] ** 2 + F66 * x[2] ** 2 \
            + 2 * f12 * math.sqrt(F11 * F22) * x[0] * x[1]
    c = TsaiWu(**S)
    f = c.exposure(torch.as_tensor(s))[0]
    assert ((f > 0).sum(1) == 1).all()
    rf = reserve_factor(f.max(1)[0]).numpy()
    ref = np.array([brentq(lambda q: F(q * x) - 1., 1e-6, 1e9, rtol=1e-13, maxiter=500) for x in s])
    assert np.allclose(rf, ref, rtol=1e-10)
    idx = np.array([F(x) for x in s])
    assert np.allclose(c.index(torch.as_tensor(s)).numpy(), idx, rtol=1e-10, atol=1e-12)
    pos = idx > 0.
    assert np.abs(1. / idx[pos] / ref[pos] - 1.).max() > 0.2       # 1/F is another number


@pytest.mark.parametrize('crit', [MaxStress(**S), MaxStrain(**S), TsaiWu(**S), TsaiWu(f12=0., **S), HashinCriterion(**S),
                                  HashinCriterion(ST=70., alpha=1., **S), PuckCriterion(**S), VonMises(280., 350.)],
                         ids=lambda c: type(c).__name__)
def test_scaled_stress_is_on_the_failure_surface(crit):
    r"""`f(RF\,\sigma) = 1` for all criteria: exact up to round-off, as the exposures are homogeneous"""
    s = torch.as_tensor(stresses(seed=1))
    f = crit.exposure(s)[0].max(1)[0]
    rf = reserve_factor(f)
    one = crit.exposure(rf[:, None] * s)[0].max(1)[0]
    assert torch.allclose(one, torch.ones_like(one), rtol=1e-9)
    assert torch.allclose(margin_of_safety(rf), rf - 1.)


def test_hand_values():
    r"""Values worked out by hand, and the reserve factor of a point without stress"""
    f = MaxStress(**S).exposure(torch.tensor([[1100., -75., 40.]]))[0]
    assert torch.allclose(f, torch.tensor([[0.5, 0., 0., 0.5, 0.5]]))
    q = HashinCriterion(**S).exposure(torch.tensor([[0., 30., 40.]]))[0]      # matrix tension: sqrt(1/4 + 1/4)
    assert float(q.max()) == pytest.approx(math.sqrt(0.5), rel=1e-12)
    v = VonMises(300., 600.).exposure(torch.tensor([[100., 0., 0., 100., 0., 0.]]))[0]
    assert torch.allclose(v, torch.tensor([[200. / 300., 200. / 600.]]))
    assert torch.isinf(reserve_factor(torch.zeros(1)))
    with pytest.raises(ValueError, match='positive'):
        MaxStress(XT=1., XC=1., YT=-1., YC=1., SL=1.)
    with pytest.raises(ValueError, match='f12'):
        TsaiWu(f12=-1.2, **S)


# ------------------------------------------------------------------------------------- laminates
def plate(section, cls=ShellQEPH, t=None, n=2, u=None, th=None, T=1e-4, amp=None, part=None):
    r"""Square of side 10 with the motion of all nodes prescribed: ``u(X)``, ``th(X)`` (nn, 3) at the end"""
    x, y = np.meshgrid(np.linspace(0, 10, n + 1), np.linspace(0, 10, n + 1), indexing='ij')
    X = np.stack([x.ravel(), y.ravel(), 0 * x.ravel()], 1)
    i = np.arange(len(X)).reshape(n + 1, n + 1)
    c = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    b = cls(c, t if t is not None else sum(p.t for p in section.plies), section)
    if part is not None:
        b.part_id = part
    al = np.arange(len(X))
    z = np.zeros((len(X), 3))
    amp = amp or Amplitude('table', [0., T], [0., 1.])
    P = [Prescribed(al, (0, 1, 2), 'displacement', z if u is None else u(X), amp),
         Prescribed(al, (3, 4, 5), 'displacement', z if th is None else th(X), amp)]
    return CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[b], prescribed=P, T=T)


ANGLES = (0., 45., -45., 90.)
TP = 0.25


def clt(strain, curv, angles=ANGLES, tp=TP):
    r"""Ply stresses (n, 3) in the ply axes at the middle of the plies, by hand"""
    d = 1. - NU12 ** 2 * E2 / E1
    Q = np.array([[E1, NU12 * E2, 0], [NU12 * E2, E2, 0], [0, 0, d * G12]]) / d
    out = []
    for k, a in enumerate(angles):
        z = (k + 0.5) * tp - len(angles) * tp / 2
        e = np.asarray(strain) + z * np.asarray(curv)
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        T = np.array([[c * c, s * s, c * s], [s * s, c * c, -c * s], [-2 * c * s, 2 * c * s, c * c - s * s]])
        out.append(Q @ T @ e)
    return np.array(out)


@pytest.mark.parametrize('cls', [Shell4, ShellQEPH, Shell4FI])
@pytest.mark.parametrize('case', ['membrane', 'bending'])
@pytest.mark.parametrize('crit', ['max_stress', 'tsai_wu', 'hashin', 'max_strain'])
def test_laminate_against_lamination_theory(cls, case, crit):
    r"""[0/45/-45/90] under a given membrane strain or curvature: reserve factor, critical ply and mode.

    The strains are 2e-4, so the finite-strain terms of the shell are of that relative size: tolerance 1e-3."""
    e = np.array([2e-4, -0.5e-4, 1e-4])
    k = np.array([4e-4, 1e-4, 0.])
    sec = LayeredSection([Ply(TP, a, OrthotropicPlaneStress(E1, E2, NU12, G12, RHO)) for a in ANGLES])
    if case == 'membrane':
        mod = plate(sec, cls, u=lambda X: np.c_[e[0] * X[:, 0] + e[2] / 2 * X[:, 1], e[2] / 2 * X[:, 0] + e[1] * X[:, 1], 0 * X[:, 0]])
        sig = clt(e, 0 * k)
    else:                                                       # rotation theta_y gives u = z theta_y, theta_x gives v = -z theta_x
        mod = plate(sec, cls, th=lambda X: np.c_[-k[1] * X[:, 1], k[0] * X[:, 0], 0 * X[:, 0]])
        sig = clt(0 * e, k)
    given = S
    if crit == 'max_strain':
        given = dict(XT=0.015, XC=0.01, YT=0.006, YC=0.02, SL=0.016)
        d = np.stack([sig[:, 0] / E1 - NU12 / E1 * sig[:, 1], sig[:, 1] / E2 - NU12 / E1 * sig[:, 0], sig[:, 2] / G12], 1)
    else:
        d = sig
    r = np.stack([d[:, 0] / given['XT'], -d[:, 0] / given['XC'], d[:, 1] / given['YT'], -d[:, 1] / given['YC'],
                  np.abs(d[:, 2]) / given['SL']], 1)
    names = ('ft', 'fc', 'mt', 'mc', 's')
    if crit in ('max_stress', 'max_strain'):
        ref = r.max(1)
        ply = int(ref.argmax())
        mode = names[r[ply].argmax()]
    elif crit == 'tsai_wu':
        a = sig[:, 0] ** 2 / (S['XT'] * S['XC']) + sig[:, 1] ** 2 / (S['YT'] * S['YC']) + sig[:, 2] ** 2 / S['SL'] ** 2 \
            - sig[:, 0] * sig[:, 1] / math.sqrt(S['XT'] * S['XC'] * S['YT'] * S['YC'])
        b = sig[:, 0] * (1 / S['XT'] - 1 / S['XC']) + sig[:, 1] * (1 / S['YT'] - 1 / S['YC'])
        ref = 1. / ((-b + np.sqrt(b * b + 4 * a)) / (2 * a))
        ply = int(ref.argmax())
        mode = names[r[ply].argmax()]
    else:                                                        # Hashin 1980 with alpha = 0, ST = YC/2: tension modes and fc
        assert (sig[:, 1] > 0).any()
        f = np.stack([np.maximum(sig[:, 0], 0) / S['XT'], np.maximum(-sig[:, 0], 0) / S['XC'],
                      np.where(sig[:, 1] > 0, np.hypot(sig[:, 1] / S['YT'], sig[:, 2] / S['SL']), 0.)], 1)
        ref = f.max(1)
        ply = int(ref.argmax())
        mode = names[f[ply].argmax()]
    s = CrashSolver(mod)
    a = StrengthAssessment(Rule(crit, given), every=1000)
    a.setup(s)
    s.run()
    a.evaluate()
    env = a.envelope(0)
    row = a.summary()['parts'][0]
    assert np.allclose(env['rf'], 1. / ref.max(), rtol=1e-3)
    assert (env['ply'] == ply).all() and (env['point'] == ply).all()
    assert (row['ply'], row['criterion'], row['mode']) == (ply, crit, mode)
    assert row['min_rf'] == pytest.approx(1. / ref.max(), rel=1e-3) and row['time'] == pytest.approx(1e-4)


def damaged_ply(**kw):
    return PlyDamage(E1, E2, 0., G12, RHO, HashinCriterion(ST=75., **S), (12., 10., 0.6, 1.2), **kw)


@pytest.mark.parametrize('fused', [False, True])
def test_damaged_ply_uses_the_effective_stress(fused):
    r"""Tension across the fibres to three times the initiation strain: the reserve factor goes on falling.

    Without coupling (`\nu_{12} = 0`) it is the initiation strain divided by the strain, 1/3, while the nominal stress has
    dropped below the strength and would give a factor above 1. The strain is measured in the shell (0.2 % finite-strain
    difference allowed)."""
    e0 = S['YT'] / E2
    mod = plate(LayeredSection([Ply(0.5, 0., damaged_ply())]), u=lambda X: np.c_[0 * X[:, 0], 3 * e0 * X[:, 1], 0 * X[:, 0]], T=2e-4)
    if fused and not fuse_model(mod):
        pytest.skip('no compiled blocks')
    s = CrashSolver(mod)
    a = StrengthAssessment(dt=1e-5)
    a.setup(s)
    s.model.monitors.append(a)
    s.run()
    r = a.summary()
    nominal = float(s.model.blocks[0].sig[..., 1].max())
    assert nominal < 0.9 * S['YT']
    e = float(np.log(1 + 3 * e0))
    assert r['min_rf'] == pytest.approx(e0 / e, rel=2e-2) and r['parts'][0]['mode'] == 'mt'
    assert 20 <= r['evaluations'] <= 21


# ------------------------------------------------------------------------------------- envelope and metals
def test_envelope_over_time_and_metal():
    r"""A metal plate stretched, relaxed and stretched less: the envelope keeps the first peak and its time.

    Uniaxial strain in a plate in plane stress: `\sigma_{vM} = E\varepsilon\sqrt{1 - \nu + \nu^2}/(1 - \nu^2)`. The peak at 0.4 ms lies on a
    multiple of the interval; the evaluation comes at the first increment after it, less than 1 % of the ramp later."""
    E, nu, e = 70e3, 0.3, 1e-3
    met = J2JohnsonCookPlaneStress(E, nu, 2.7e-9, JohnsonCookHardening(200., 300., 0.5))
    mod = plate(met, Shell4, t=1., u=lambda X: np.c_[e * X[:, 0], 0 * X[:, :2]], part=7, T=1e-3,
                amp=Amplitude('table', [0., 4e-4, 6e-4, 1e-3], [0., 1., 0., .7]))
    s = CrashSolver(mod)
    a = StrengthAssessment(Rule('von_mises'), dt=1e-4, required_rf=3.)
    a.setup(s)
    s.model.monitors.append(a)
    s.run()
    r = a.summary()
    vm = E * e * math.sqrt(1 - nu + nu ** 2) / (1 - nu ** 2)
    assert material_strengths(met) == {'yield': 200.}
    assert r['min_rf'] == pytest.approx(200. / vm, rel=1.5e-2)
    p = r['parts'][0]
    assert p['time'] == pytest.approx(4e-4, rel=1e-2) and p['part'] == 7 and p['mode'] == 'yield' and p['ply'] is None
    assert r['passed'] is False and p['n_below'] == p['n_elements'] == 4 and p['ms'] == pytest.approx(p['min_rf'] - 1.)


def test_rules_and_refusals():
    r"""Rules that match nothing, unknown names, missing strengths, and blocks that are reported as not assessed"""
    ort = OrthotropicPlaneStress(E1, E2, NU12, G12, RHO)
    s = CrashSolver(plate(LayeredSection([Ply(0.5, 0., ort)]), part=1))
    with pytest.raises(ValueError, match='nothing to check'):
        StrengthAssessment().setup(s)
    with pytest.raises(ValueError, match='no element'):
        StrengthAssessment(Rule('von_mises', {'yield': 1.})).setup(s)
    with pytest.raises(ValueError, match='no element'):
        StrengthAssessment(Rule('hashin', S, parts=[2])).setup(s)
    with pytest.raises(ValueError, match='has no strengths'):
        StrengthAssessment(Rule('hashin', parts=[1])).setup(s)
    with pytest.raises(ValueError, match='strengths YC, SL missing'):
        StrengthAssessment(Rule('puck', dict(XT=1., XC=1., YT=1.))).setup(s)
    with pytest.raises(ValueError, match='unknown criterion'):
        Rule('hoffman')
    mod = plate(LayeredSection([Ply(0.5, 0., ort), Ply(2., 0., ElasticPlaneStress(70., 0.3, 1e-10)), Ply(0.5, 0., ort)]))
    a = StrengthAssessment(Rule('hashin', S))
    a.setup(CrashSolver(mod))
    assert [(x['material'], x['check']) for x in a.not_assessed] == [('LayeredSection', 'core_shear'), ('ElasticPlaneStress', 'in-plane')]


@pytest.mark.parametrize('fused', [False, True])
def test_own_strengths_of_a_damage_model(fused):
    r"""The default rules take the criterion object of the damage model, compiled or not, with the same envelope"""
    mod = plate(LayeredSection([Ply(0.25, a, damaged_ply()) for a in (0., 90.)]), u=lambda X: 1e-3 * X)
    if fused and not fuse_model(mod):
        pytest.skip('no compiled blocks')
    s = CrashSolver(mod)
    a = StrengthAssessment()
    a.setup(s)
    s.run()
    a.evaluate()
    assert np.allclose(a.envelope(0)['rf'], S['YT'] / (E2 * 1e-3), rtol=2e-3)       # equal strain in all directions
    assert a.summary()['parts'][0]['criterion'] == 'hashin'


def test_softening_metal_and_truss():
    r"""Failure model with stress softening, and a truss.

    The same motion is prescribed with and without the failure model: the reserve factor against the ultimate stress is equal
    (same undamaged stress, 1e-12), although the nominal stress has dropped. Truss: `RF = \sigma_y/(E \ln(1 + \varepsilon))`,
    exact up to the Poisson term of the area, below 1e-3 at this strain."""
    E, e = 70e3, 0.05
    rf, nominal = [], []
    for soft in (False, True):
        mat = J2JohnsonCookPlaneStress(E, 0.3, 2.7e-9, JohnsonCookHardening(200., 300., 0.5))
        if soft:
            mat = FailureMaterial(mat, [TabulatedFailure([([-1., 1.], [0.07, 0.07])], ecrit=0.02, fade_exp=1., dd=0.5)])
        mod = plate(mat, Shell4, t=1., u=lambda X: np.c_[e * X[:, 0], 0 * X[:, :2]], T=1e-4)
        s = CrashSolver(mod)
        a = StrengthAssessment(Rule('von_mises', {'ultimate': 500.}))
        a.setup(s)
        s.run()
        a.evaluate()
        rf.append(a.envelope(0)['rf'])
        nominal.append(float(s.model.blocks[0].sig[..., 0].max()))
    assert np.allclose(rf[0], rf[1], rtol=1e-12) and nominal[1] < 0.9 * nominal[0]
    e = 1e-3
    X = np.array([[0., 0., 0.], [10., 0., 0.]])
    b = Truss([[0, 1]], 2., E, 0.3, 2.7e-9, JohnsonCookHardening(200., 300., 0.5))
    s = CrashSolver(CrashModel(X0=X, blocks=[b], T=1e-4, prescribed=[
        Prescribed([0], (0, 1, 2)), Prescribed([1], (0, 1, 2), 'displacement', np.array([[10 * e, 0., 0.]]),
                                               Amplitude('table', [0., 1e-4], [0., 1.]))]))
    a = StrengthAssessment()
    a.setup(s)
    s.run()
    a.evaluate()
    p = a.summary()['parts'][0]
    assert p['min_rf'] == pytest.approx(200. / (E * math.log(1 + e)), rel=1e-3) and p['mode'] == 'yield'


# ------------------------------------------------------------------------------------- run folder
def test_run_folder(tmp_path):
    r"""Fields, summary, check and command line; the run itself is bitwise the same with and without the assessment"""
    h5py = pytest.importorskip('h5py')
    from crashproof.results import Run, validate
    def make():
        mod = plate(LayeredSection([Ply(0.25, a, damaged_ply()) for a in (0., 90.)]), part=5, T=3e-4)
        n = np.arange(len(mod.X0))
        mod.prescribed = [Prescribed(n[mod.X0[:, 0] == 0], (0, 1, 2, 3, 4, 5))]
        mod.loads = [Load(n[mod.X0[:, 0] == 10], 0, 50.), Load(n[mod.X0[:, 0] == 10], 2, 1.)]
        return CrashSolver(mod)
    a, b = make(), make()
    a.run()
    out = AgentOutput(b, str(tmp_path / 'r'), hist_dt=3e-5, fields_dt=1e-4, handle_signals=False,
                      strength=StrengthAssessment(required_rf=1.5), quasi_static=True)
    sm = out.run()
    for k in ('u', 'v', 'th', 'fint', 'rf'):
        assert torch.equal(getattr(a, k), getattr(b, k)), k
    assert a.E == b.E
    st = sm['strength']
    chk = {c['name']: c for c in sm['checks']}
    assert chk['reserve_factor']['value'] == st['min_rf'] and chk['reserve_factor']['threshold'] == 1.5
    assert chk['reserve_factor']['passed'] == st['passed'] == (st['min_rf'] >= 1.5)
    assert chk['quasi_static']['passed'] is False                   # a sudden load
    assert validate(str(tmp_path / 'r')) == []
    with h5py.File(str(tmp_path / 'r' / 'fields.h5'), 'r') as f:
        rf, ply, mode = (f['element/' + k][()] for k in ('RF', 'RF_ply', 'RF_mode'))
        assert (np.diff(rf, axis=0) <= 0.).all() and ply.dtype.kind == 'i'
    p = st['parts'][0]
    assert rf[-1].min() == pytest.approx(st['min_rf']) and rf[-1].argmin() == p['element']
    assert st['labels'][mode[-1][p['element']]] == '%s %s' % (p['criterion'], p['mode']) and ply[-1][p['element']] == p['ply']
    t = subprocess.run([sys.executable, '-m', 'crashproof.results', str(tmp_path / 'r')], stdout=subprocess.PIPE,
                       universal_newlines=True, check=True).stdout
    assert 'strength min RF' in t and 'part 5' in t and 'NOT QUASI-STATIC' in t
    j = json.loads(subprocess.run([sys.executable, '-m', 'crashproof.results', '--json', str(tmp_path / 'r')],
                                  stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout)
    assert j['strength']['min_rf'] == pytest.approx(st['min_rf']) and Run(str(tmp_path / 'r')).summary['strength']['parts'][0]['part'] == 5
