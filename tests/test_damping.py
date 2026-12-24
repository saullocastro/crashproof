"""Damping and relaxation (:mod:`crashproof.explicit.damping`) on a mass-spring.

A mass m on a linear spring k (node 0 fixed) released with velocity v0: with Rayleigh damping
c = alpha m + beta k the closed form is x = v0 / omega_d exp(-zeta omega t) sin(omega_d t),
zeta = alpha / (2 omega) + beta omega / 2, omega_d = omega sqrt(1 - zeta^2). Central
differences with omega dt = 0.05 follow it to O((omega dt)^2) in phase; the stiffness term
uses the rate of the force (the decay of beta = 0.81 dt is within 1.1 % of the closed form,
first order in dt); mass damping is second order (4e-4 of the amplitude). The damping work closes the energy balance ALLKE + ALLIE = ALLWK + KE0. Dynamic and
kinetic relaxation bring a constant-load spring to its static deflection F / k.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crashproof.explicit.damping import (DynamicRelaxation, KineticRelaxation,  # noqa: E402
                                       RayleighDamping, add_damping)
from crashproof.explicit.model import CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from test_explicit_framework import Spring  # noqa: E402

M, K, V0 = 2.0, 50.0, 1.0
OM = np.sqrt(K / M)
DT = 0.05 / OM


def spring_model(v0=V0, load=0., T=None):
    X0 = np.array([[0., 0., 0.], [1., 0., 0.]])
    v = np.zeros((2, 3))
    v[1, 0] = v0
    loads = [Load(nodes=np.array([1]), dof=0, value=load)] if load else []
    return CrashModel(X0=X0, blocks=[Spring([[0, 1]], K, M, DT / 0.9)], v0=v, loads=loads,
                      prescribed=[Prescribed(nodes=np.array([0]), dofs=(0, 1, 2))],
                      T=T or 6 * 2 * np.pi / OM)


def run_damped(alpha, beta, refine=1):
    m = spring_model()
    m.blocks[0].dt_elem /= refine
    d, = add_damping(m, RayleighDamping(nodes=[1], alpha=alpha, beta=beta))
    s = CrashSolver(m)
    zeta = alpha / (2 * OM) + beta * OM / 2
    wd = OM * np.sqrt(max(1 - zeta ** 2, 1e-12))   # (beta above the cap: not compared)
    err, ebal = 0., 0.
    ke0 = 0.5 * M * V0 ** 2
    while s.t < m.T * (1 - 1e-12):
        s.step()
        x = V0 / wd * np.exp(-zeta * OM * s.t) * np.sin(wd * s.t)
        err = max(err, abs(float(s.u[1, 0]) - x))
        ebal = max(ebal, abs(s.E['ALLKE'] + s.E['ALLIE'] - s.E['ALLWK'] - ke0))
    return err * OM / V0, ebal / ke0, d, s, zeta


def test_mass_damping_decay():
    r"""Mass-proportional damping (`zeta = 0.1`) against the closed-form decay of the mass-spring.

    The displacement error is below 1e-3 of `V0 / omega` and falls by a factor 3.5 to 4.5 when the
    increment is halved (second order). The energy balance closes to 1e-3 of the initial energy, of
    which the damping takes more than 90 %."""
    err, ebal, d, s, zeta = run_damped(alpha=0.2 * OM, beta=0.)
    assert zeta == 0.1
    assert err < 1e-3
    assert ebal < 1e-3
    err2 = run_damped(alpha=0.2 * OM, beta=0., refine=2)[0]
    assert 3.5 < err / err2 < 4.5          # second order in the increment
    assert d.work < -0.9 * 0.5 * M * V0 ** 2     # most of the energy dissipated (exp(-2 zeta omega T))


def test_stiffness_damping_decay():
    r"""Stiffness-proportional damping, `beta` below the increment, against the closed-form decay.

    Displacement (relative to `V0 / omega`) and energy balance (relative to the initial energy) are
    within 2 %; the error is first order in the increment, because the term uses the rate of the
    force."""
    # beta well below the (damping-shortened) increment, so that the OpenRadioss cap
    # beta* = min(beta, dt) does not bind and the analytic decay with beta applies
    err, ebal, d, s, zeta = run_damped(alpha=0., beta=0.3 * DT * 0.9)
    assert err < 2e-2
    assert ebal < 2e-2
    assert d.work < 0.


def test_stiffness_damping_capped_at_increment():
    """beta above the increment is replaced by the increment (OpenRadioss rule)"""
    e1 = run_damped(alpha=0., beta=10.)[3].u[1, 0]
    e2 = run_damped(alpha=0., beta=DT)[3].u[1, 0]       # the increment of the solver is DT
    assert float(e1) == float(e2)


def test_time_window():
    r"""Damping whose window has not started (``tstart`` after the end of the run) changes nothing.

    The final displacement is bitwise equal to that of the run without damping."""
    m = spring_model(T=2 * np.pi / OM)
    add_damping(m, RayleighDamping(alpha=1.0 * OM, tstart=1e9))
    s = CrashSolver(m)
    m0 = spring_model(T=2 * np.pi / OM)
    s0 = CrashSolver(m0)
    s.run()
    s0.run()
    assert float(s.u[1, 0]) == float(s0.u[1, 0])


def test_dynamic_relaxation_static_deflection():
    r"""Dynamic relaxation brings a spring under a constant load to its static deflection `F / k`.

    The deflection is within 1e-6 after 40 periods. The work of the load, `F^2 / k`, goes half into
    the spring and half into the relaxation: the damping work is `-F^2 / (2 k)` to 1e-2, and the
    energy balance closes to 1e-3 of ALLIE."""
    F = 3.0
    m = spring_model(v0=0., load=F, T=40 * 2 * np.pi / OM)
    d, = add_damping(m, DynamicRelaxation(T=2 * np.pi / OM, beta=1.0))
    s = CrashSolver(m)
    s.run()
    assert abs(float(s.u[1, 0]) - F / K) < 1e-6 * F / K
    # energy: the work of the load F x goes into the spring (F x / 2) and the relaxation
    assert abs(s.E['ALLKE'] + s.E['ALLIE'] - s.E['ALLWK']) < 1e-3 * s.E['ALLIE']
    assert abs(d.work + 0.5 * F * F / K) < 1e-2 * 0.5 * F * F / K


def test_kinetic_relaxation_static_deflection():
    r"""Kinetic relaxation stops a spring under a constant load at its static deflection `F / k`.

    The first velocity reset comes at a quarter period, within two increments. The deflection is
    within 5e-3: the reset at the first energy maximum leaves an error of order `(omega dt)^2`."""
    F = 3.0
    m = spring_model(v0=0., load=F, T=10 * 2 * np.pi / OM)
    d, = add_damping(m, KineticRelaxation())
    s = CrashSolver(m)
    s.run()
    # the first reset at the first maximum (x = F/k) leaves an error of order (omega dt)^2
    assert len(d.resets) >= 1
    assert abs(d.resets[0] - 0.5 * np.pi / OM) < 2 * DT
    assert abs(float(s.u[1, 0]) - F / K) < 5e-3 * F / K
