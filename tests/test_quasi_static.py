r"""Quasi-static assessment (:mod:`crashproof.explicit.quasi_static`): the vibration formula against the exact response of one
mode, the criteria on made-up histories, and a cantilever loaded at three rates against its static deflection."""
import math

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from crashproof.explicit.agent_output import AgentOutput, Probe, node_probe
from crashproof.explicit.fused_shell import fuse_model
from crashproof.explicit.hex8r import ElasticSolid, Hex8R
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed
from crashproof.explicit.modes import lowest_modes
from crashproof.explicit.plane_stress import ElasticPlaneStress, J2JohnsonCookPlaneStress, JohnsonCookHardening
from crashproof.explicit.quasi_static import QuasiStatic, assess, load_curve, vibration
from crashproof.explicit.rwall import RigidWallPlane
from crashproof.explicit.shell4 import ShellQEPH
from crashproof.explicit.solver import CrashSolver

torch.set_default_dtype(torch.float64)
E, RHO = 70e3, 2.7e-9


# ------------------------------------------------------------------------------------- load curve
@pytest.mark.parametrize('n', [0.7, 3., 12.])
def test_vibration_of_a_ramp(n):
    r"""Linear ramp of `n` periods: `1/(2\pi n)`; a sudden load: 1 (closed forms, round-off)"""
    t, g = load_curve(Amplitude('table', [0., n], [0., 1.]), n)
    assert vibration(t, g, 1.) == pytest.approx(1. / (2 * np.pi * n), rel=1e-10)
    t, g = load_curve(Amplitude(), n, 'force')
    assert vibration(t, g, 1.) == pytest.approx(1., rel=1e-12)
    t, g = load_curve(Amplitude(), n, 'velocity')                       # constant velocity: a ramp of the displacement
    assert vibration(t, g, 1.) == pytest.approx(1. / (2 * np.pi * n), rel=1e-10)


@pytest.mark.parametrize('n', [0.4, 1.3])
def test_vibration_of_a_jump(n):
    r"""A jump after `n` periods acts as a sudden load: 1. A ramp to 1/2 and then a jump of 1/2: sum of the two phasors.
    Times that differ by round-off only are merged by ``load_curve``"""
    t, g = np.array([0., n, n, n + 2.]), np.array([0., 0., 1., 1.])
    assert vibration(t, g, 1.) == pytest.approx(1., rel=1e-12)
    w = 2 * np.pi
    q = 0.5 / n * (1. - np.exp(-1j * w * n)) / (1j * w) + 0.5 * np.exp(-1j * w * n)
    assert vibration(t, np.array([0., 0.5, 1., 1.]), 1.) == pytest.approx(max(abs(q), 0.5 / n / w), rel=1e-12)
    T = 1e-3
    t, g = load_curve(Amplitude('table', [0., 0.3 * T * (1 + 2e-16), T], [0., 1., 1.]), T, 'force')
    assert np.diff(t).min() > 1e-9 * T and np.isfinite(vibration(t * 1.05 ** 7, g, T))


@pytest.mark.parametrize('amp', [Amplitude('smooth', T=2.), Amplitude('table', [0., 1., 1.4, 3.], [0., 1., 0.3, 0.8])],
                         ids=['smooth', 'table'])
def test_vibration_against_time_integration(amp):
    r"""The largest vibration against the response of one undamped mode integrated in time.

    Runge-Kutta with tolerance 1e-10 on `\ddot x + \omega^2 x = \omega^2 g`. The function gives the amplitude of the vibration, the
    integration `\sqrt{y^2 + (\dot y/\omega)^2}` with `y = x - g`. The curve is linear between 3000 points, the smooth one differs
    from that by less than 1e-5: tolerance 2 %, which includes the 400 output times of the integration."""
    T, w = 3., 2 * np.pi
    t, g = load_curve(amp, T, n=3000)
    f = lambda x: np.interp(x, t, g)
    te = np.linspace(0., T, 4001)
    kinks = [0.] + ([1., 1.4] if amp.kind == 'table' else []) + [T]
    y0, best = [0., 0.], 0.
    for a, b in zip(kinks[:-1], kinks[1:]):
        x = te[(te >= a) & (te <= b)]
        s = solve_ivp(lambda q, y: [y[1], w * w * (f(q) - y[0])], (a, b), y0, t_eval=np.unique(np.r_[x, b]), rtol=1e-10, atol=1e-12, max_step=0.01)
        y0 = s.y[:, -1]
        gm = np.gradient(f(s.t), s.t)
        best = max(best, np.hypot(s.y[0] - f(s.t), (s.y[1] - gm) / w)[1:-1].max())
    assert vibration(t, g, 1.) == pytest.approx(best, rel=2e-2)


# ------------------------------------------------------------------------------------- criteria
def histories(ke=1e-4, res=1e-3, n=201):
    t = np.linspace(0., 1., n)
    return dict(time=t, kinetic=ke * np.ones(n) * (t > 0), internal=t ** 2, applied=t, resultant=np.c_[res * t, 0 * t, 0 * t])


def test_criteria_and_recommendations():
    r"""Each criterion fails on its own on made-up histories, with the factor that the scaling laws give"""
    ramp = [load_curve(Amplitude('table', [0., 1.], [0., 1.]), 1.)]
    smooth = [load_curve(Amplitude('smooth', T=1.), 1.)]
    q = assess(curves=smooth, period=0.05, added_mass=1., **histories())
    assert q['verdict'] == 'quasi-static' and q['passed'] and not q['failed'] and not q['not_evaluated']
    assert q['faster_factor'] > 1. and q['slower_factor'] is None
    # kinetic energy: largest ratio after 20 % of the ramp is ke/0.04; factor sqrt(ratio/limit) with 10 % margin
    q = assess(curves=smooth, period=0.05, **histories(ke=0.04 * 0.45))
    assert q['failed'] == ['kinetic_ratio'] and 3.3 <= q['slower_factor'] <= 3.31 and q['smooth_amplitude'] is False
    q = assess(curves=smooth, period=0.05, **histories(res=0.1))
    assert q['failed'] == ['force_balance'] and 2.2 <= q['slower_factor'] <= 2.21
    q = assess(curves=smooth, period=0.2, **histories())
    assert q['failed'] == ['loading_time'] and 2.2 <= q['slower_factor'] <= 2.21 and q['loading_time'] == 1.
    q = assess(curves=smooth, period=0.05, added_mass=8., **histories())
    assert q['failed'] == ['added_mass'] and q['less_mass_scaling'] and q['slower_factor'] is None
    # a sudden load: no loading time to scale, ramp it over 10 periods
    q = assess(curves=[load_curve(Amplitude(), 1., 'force')], period=0.05, **histories())
    assert q['failed'] == ['loading_time', 'load_curve'] and q['smooth_amplitude'] and 'at least 0.5' in q['recommendation']
    # a short linear ramp: 1/(2 pi 2.5) = 6.4 %; the smooth curve would do with the same time
    q = assess(curves=ramp, period=0.4, limits=dict(loading_time=None), **histories())
    assert q['failed'] == ['load_curve'] and q['smooth_amplitude'] and q['slower_factor'] is None
    # a smooth curve over one period is worse than a ramp, and stays smooth in the recommendation
    q = assess(curves=smooth, period=1., limits=dict(loading_time=None), **histories())
    assert q['failed'] == ['load_curve'] and not q['smooth_amplitude'] and 2.4 < q['slower_factor'] < 2.8
    q = assess(**histories())
    assert q['verdict'] == 'quasi-static' and q['not_evaluated'] == ['loading_time', 'load_curve', 'added_mass']
    h = histories()
    h['kinetic'][150] = np.nan
    q = assess(**h)
    assert q['verdict'] == 'not quasi-static' and 'not finite' in q['recommendation']
    with pytest.raises(ValueError, match='unknown'):
        assess(limits=dict(speed=1.), **histories())
    with pytest.raises(ValueError, match='unknown'):
        QuasiStatic(speed=1.)
    with pytest.raises(ValueError, match='period'):
        QuasiStatic(period='first')


# ------------------------------------------------------------------------------------- runs
L, B, H, N = 40., 5., 2., 8


def cantilever(T, kind='table', F=1., mat=None):
    x, y = np.meshgrid(np.linspace(0, L, N + 1), [0., B], indexing='ij')
    X = np.stack([x.ravel(), y.ravel(), 0 * x.ravel()], 1)
    c = np.array([[2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1] for i in range(N)])
    amp = Amplitude('smooth', T=T) if kind == 'smooth' else Amplitude('table', [0., T], [0., 1.])
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[ShellQEPH(c, H, mat or ElasticPlaneStress(E, 0., RHO))], T=T,
                   prescribed=[Prescribed([0, 1], (0, 1, 2, 3, 4, 5))], loads=[Load([2 * N, 2 * N + 1], 2, F / 2, amp)])
    fuse_model(m)
    return CrashSolver(m)


def test_three_loading_rates(tmp_path):
    r"""Cantilever loaded over 0.75, 3.25 and 12.25 periods of its lowest mode: only the slowest run is quasi-static and it agrees with the
    closed form.

    Static tip deflection `FL^3/(3EI)`; one-point shells give it times `1 - 1/(4n^2)` for `n` elements (the curvature is constant
    in an element). One mode under a ramp of `n` periods ends at `1 - \sin(2\pi n)/(2\pi n)` times the static value; at these durations
    the sine is +-1, the largest deviation: 21 %, 4.9 % and 1.3 %. The higher modes add little: the runs agree with that within
    1 % of the static deflection, and the slow one with the static value within 2 %."""
    s = cantilever(1.)
    T1 = lowest_modes(s, 1).period[0]
    w = 1. * L ** 3 / (3 * E * B * H ** 3 / 12) * (1 - 1 / (4 * N ** 2))
    out = {}
    for k in (0.75, 3.25, 12.25):
        s = cantilever(k * T1)
        a = AgentOutput(s, str(tmp_path / ('r%g' % k)), arrays=False, handle_signals=False, quasi_static=True,
                        probes=[node_probe('tip', [2 * N], comp=2),
                                Probe('ma', lambda q: (q.mass[:, None] * q.a).sum(0).numpy(), 'force', shape=(3,))])
        sm = a.run()
        q = out[k] = sm['quasi_static']
        # Newton's second law: the resultant of all external forces is the sum of mass times acceleration
        r, ma = a.w.history.array('QS_resultant')[1:], a.w.history.array('ma')[1:]
        assert np.allclose(r, ma, atol=1e-10)
        assert np.allclose(a.w.history.array('QS_applied')[1:], a.w.history.array('time')[1:] / (k * T1), rtol=1e-10)
        q['ratio'] = sm['metrics']['tip']['final'] / w
        assert q['ratio'] == pytest.approx(1. - math.sin(2 * np.pi * k) / (2 * np.pi * k), abs=0.01)
        assert q['period'] == pytest.approx(T1, rel=1e-12) and q['loading_time'] == pytest.approx(k * T1)
        assert {c['name']: c['passed'] for c in sm['checks']}['quasi_static'] == q['passed']
    assert [out[k]['passed'] for k in (0.75, 3.25, 12.25)] == [False, False, True]
    assert abs(out[12.25]['ratio'] - 1.) < 0.02 and abs(out[0.75]['ratio'] - 1.) > 0.2
    assert 'loading_time' in out[3.25]['failed'] and out[3.25]['smooth_amplitude']
    assert out[3.25]['slower_factor'] >= 10. / 3.25 and out[0.75]['slower_factor'] >= 10. / 0.75


def test_wall_reaction(tmp_path):
    r"""A block pressed slowly on a rigid wall: the wall force enters the balance with the right sign.

    At the end of a smooth load the reaction of the wall on the model is minus the applied force; the vibration that is left
    is below 5 %."""
    X = np.array([[x, y, z] for z in (0, 1) for x in (0, 1) for y in (0, 1)], float)
    c = [[0, 2, 3, 1, 4, 6, 7, 5]]
    T = 1e-4
    m = CrashModel(X0=X, blocks=[Hex8R(c, ElasticSolid(E, 0.3, RHO), hourglass='physical')], T=T,
                   loads=[Load([4, 5, 6, 7], 2, -10., Amplitude('smooth', T=T))], walls=[RigidWallPlane((0., 0., 1.), nodes=[0, 1, 2, 3])])
    a = AgentOutput(CrashSolver(m), str(tmp_path / 'w'), arrays=False, handle_signals=False, quasi_static=QuasiStatic(period=None))
    q = a.run()['quasi_static']
    rea, res = a.w.history.array('QS_reaction'), a.w.history.array('QS_resultant')
    assert rea[-1, 2] == pytest.approx(40., rel=5e-2) and abs(res[-1, 2]) < 2.
    assert q['not_evaluated'][:2] == ['loading_time', 'load_curve'] and 'give the period' in q['recommendation']


def test_notes_and_driven_motion(tmp_path):
    r"""Driven supports: the applied force is their resultant; a rate-dependent metal and a large model leave notes"""
    s = cantilever(1e-5, mat=J2JohnsonCookPlaneStress(E, 0.3, RHO, JohnsonCookHardening(200., 300., 0.5, c=0.02)))
    s.model.loads = []
    s.model.prescribed.append(Prescribed([2 * N, 2 * N + 1], (0,), 'velocity', 100.))
    s = CrashSolver(s.model)
    a = AgentOutput(s, str(tmp_path / 'd'), arrays=False, handle_signals=False, hist_every=1, quasi_static=QuasiStatic(max_nodes=5))
    q = a.run()['quasi_static']
    assert any('strain rate' in n for n in q['notes']) and any('not computed' in n for n in q['notes'])
    assert q['period'] is None and q['loading_time'] == pytest.approx(1e-5, rel=1e-9)
    f = float(s.rf[[2 * N, 2 * N + 1], 0].sum())
    assert a.w.history.array('QS_applied')[-1] == pytest.approx(abs(f), rel=1e-12) and f > 0.
    assert a.w.history.array('QS_reaction')[-1, 0] == pytest.approx(float(s.rf[[0, 1], 0].sum()), rel=1e-12)


def test_run_folder_with_gravity_and_time_step_cap(tmp_path):
    r"""Models of a deck with ``/GRAV`` and ``/DTIX`` hold blocks without elements: run folder, VTK file, strength, frequencies
    and quasi-static check work, and the frequencies are those of the model without them"""
    from crashproof.explicit.failure_index import StrengthAssessment
    from crashproof.explicit.from_radioss import _FixedStep, _Gravity
    from crashproof.explicit.vtk_out import write_vtu
    from crashproof.results import open_run
    met = J2JohnsonCookPlaneStress(E, 0., RHO, JohnsonCookHardening(200., 300., 0.5))
    T = 2e-4
    s0 = cantilever(T, mat=met)
    m = cantilever(T, mat=met).model
    for b in m.blocks:
        b.__dict__.pop('dev', None)
    g = _Gravity(np.arange(2, 2 * N + 2), 2, -9.81e6, Amplitude())
    m.loads = [g]
    m.blocks = [cantilever(T, mat=met).model.blocks[0], g, _FixedStep(1e-6, m.dt_factor)]
    s = CrashSolver(m)
    assert lowest_modes(s, 2).frequency == pytest.approx(lowest_modes(s0, 2).frequency, rel=1e-9)
    sm = AgentOutput(s, str(tmp_path / 'r'), hist_every=10, fields_every=50, handle_signals=False,
                     strength=StrengthAssessment(every=10), quasi_static=True).run()
    assert 1. < sm['strength']['min_rf'] < 100. and sm['strength']['not_assessed'] == [] and sm['quasi_static']['period'] > 0.
    write_vtu(s, str(tmp_path / 'a.vtu'))
    r = open_run(str(tmp_path / 'r'))
    assert r.summary['state'] == sm['state']
    assert float(s.u[2 * N, 2]) < 0.


def test_repeated_node_in_a_load_is_refused():
    r"""Only one of the values would act"""
    m = cantilever(1e-4).model
    m.blocks = cantilever(1e-4).model.blocks
    m.loads = [Load([2 * N, 2 * N], 2, 1.)]
    with pytest.raises(ValueError, match='more than once'):
        CrashSolver(m)
