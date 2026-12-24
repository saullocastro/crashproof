"""Tests of the truss block :class:`crashproof.explicit.truss.Truss`.

Units kg, mm, ms (kN, GPa). Checked: elastic force and energy against the closed form of the three area
rules, large rotation, Johnson-Cook flow stress with its rate term, failure and erosion, the gap,
masses and time step (free vibration of one element at the limit), and end forces of OpenRadioss runs
(``verif/crash/connectors/fibre``, deck TRU).
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.model import Amplitude, CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import JohnsonCookHardening  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.truss import Truss  # noqa: E402

E, NU, RHO, A, L = 210., 0.3, 7.85e-6, 60., 50.
JC = dict(a=0.3, b=0.5, n=0.5)


def pull(v, T=2., hard=None, vy=0., device='cpu', **kw):
    """One truss, node 2 driven at the velocity (v, vy) after a ramp of 0.04 ms"""
    b = Truss([[0, 1]], A, E, NU, RHO, hard, **kw)
    amp = Amplitude('table', [0., 0.04, 1e3], [0., 1., 1.])
    m = CrashModel(X0=np.array([[0., 0, 0], [L, 0, 0]]), rot=np.zeros(2, bool), blocks=[b], T=T,
                   prescribed=[Prescribed([0], (0, 1, 2)), Prescribed([1], (0,), 'velocity', v, amp),
                               Prescribed([1], (1,), 'velocity', vy, amp), Prescribed([1], (2,))])
    s = CrashSolver(m, device=device)
    s.run()
    return s, b


@pytest.mark.parametrize('rule', ['constant', 'incompressible', 'poisson'])
@pytest.mark.parametrize('v', [5., -5.])
def test_elastic_area_rules(rule, v):
    s, b = pull(v, area=rule)
    e = math.log(float(b.Lold[0]) / L)
    F = {'constant': E * A * e, 'incompressible': E * A * e * math.exp(-e),
         'poisson': E * A * (1. - math.exp(-2 * NU * e)) / (2 * NU)}[rule]     # dF = E A de, A = A0 exp(-2 nu e)
    assert float(b.F[0]) == pytest.approx(F, rel=5e-4)
    assert float(b.axial_strain(s)[0]) == pytest.approx(e, rel=1e-12)
    if rule == 'constant':                              # int F dL = E A L0 [l ln l - l + 1], l = L/L0
        lam = math.exp(e)
        assert float(b.eint[0]) == pytest.approx(E * A * L * (lam * math.log(lam) - lam + 1.), rel=1e-4)


def test_rigid_rotation_and_free_flight():
    """A stress-free truss spinning ten turns keeps its length and its energy"""
    b = Truss([[0, 1]], A, E, NU, RHO)
    w = 2 * math.pi / 0.5
    v0 = np.array([[0., -w * L / 2, 0], [0., w * L / 2, 0]])
    s = CrashSolver(CrashModel(X0=np.array([[0., 0, 0], [L, 0, 0]]), rot=np.zeros(2, bool), blocks=[b], v0=v0, T=5.))
    s.run()
    m = RHO * A * L / 2
    eps = m * w * w * (L / 2) / (E * A)                 # centrifugal strain of the spinning pair
    assert float(b.Lold[0]) / L - 1. == pytest.approx(eps, abs=1.1 * eps)
    assert abs(float(s.v.norm(dim=1)[0]) / (w * L / 2) - 1.) < 2.5 * eps


@pytest.mark.parametrize('sign', [1., -1.])
def test_openradioss_plastic(sign):
    """End forces of OpenRadioss 2026 (/PROP/TRUSS, LAW2 a = 0.3, b = 0.5, n = 0.5), t = 2 ms"""
    s, b = pull(2. * sign, hard=JohnsonCookHardening(**JC))
    assert float(b.F[0]) == pytest.approx(24.94 if sign > 0 else -27.75, rel=5e-3)
    assert float(b.edis[0]) < float(b.eint[0])
    assert s.E['ALLIE'] + s.E['ALLKE'] == pytest.approx(s.E['ALLWK'], rel=1e-3)
    assert s.E['ALLPD'] == pytest.approx(float(b.edis[0]))


def test_rate_term_vp1_is_implicit():
    """Plastic strain rate without a filter: flow stress (a + b ep^n)(1 + c ln(rate/rate0)), no oscillation"""
    h = JohnsonCookHardening(c=0.05, eps_dot0=1e-3, vp=1, fcut=math.inf, **JC)
    s, b = pull(2., hard=h, area='constant')
    ep = float(b.epsp[0])
    rate = 2. / float(b.Lold[0])                       # total rate; the elastic part is about 1 %
    sy = (0.3 + 0.5 * math.sqrt(ep)) * (1. + 0.05 * math.log(rate / 1e-3))
    assert float(b.stress[0]) == pytest.approx(sy, rel=1e-3)


def test_failure():
    s, b = pull(2., hard=JohnsonCookHardening(eps_max=0.03, **JC))
    assert not bool(b.active[0]) and float(b.F[0]) == 0. and 0.03 <= float(b.epsp[0]) < 0.0305
    assert float(b.failed_fraction()[0]) == 1. and math.isinf(float(b.stable_dt_current(s)[0]))
    s, b = pull(-2., eps_t=0.01)
    assert bool(b.active[0])
    s, b = pull(-2., eps_c=0.01)
    assert not bool(b.active[0])


def test_gap():
    s, b = pull(2., gap=1.)
    assert float(b.F[0]) == 0.
    s, b = pull(-2., gap=1., area='constant')           # closes at L0 - 1
    assert float(b.F[0]) == pytest.approx(E * A * math.log(float(b.Lold[0]) / (L - 1.)), rel=2e-3)


def test_time_step_limit():
    """Free axial vibration: bounded at 0.999 of the element limit L/c, unstable beyond it"""
    for f, ok in ((0.999, True), (1.02, False)):
        b = Truss([[0, 1]], A, E, NU, RHO, area='constant')
        m = CrashModel(X0=np.array([[0., 0, 0], [L, 0, 0]]), rot=np.zeros(2, bool), blocks=[b],
                       v0=np.array([[-1e-4, 0, 0], [1e-4, 0, 0]]), T=5., dt_factor=f)
        s = CrashSolver(m)
        assert float(b.stable_dt()[0]) == pytest.approx(L / math.sqrt(E / RHO), rel=1e-12)
        s.run()
        assert (float(s.v.abs().max()) < 1e-2) == ok
    assert float(s.mass.sum()) == pytest.approx(RHO * A * L)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_cuda():
    h = JohnsonCookHardening(c=0.05, eps_dot0=1e-3, vp=1, fcut=math.inf, **JC)
    a, b = pull(2., hard=h, vy=5.)[1], pull(2., hard=h, vy=5., device='cuda')[1]
    assert float(a.F[0]) == pytest.approx(float(b.F[0]), rel=1e-10)
