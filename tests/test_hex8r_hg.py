r"""Hex8R: plastic scaling of the hourglass stiffness (``hg_plastic``), the time step on the
current geometry (``time_step``), the well-conditioned ``pressure='radioss'`` and the element
length that the solid blocks pass to the failure criteria."""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.hex8r import Hex8R, ElasticSolid  # noqa: E402
from crashproof.explicit.solid_materials import J2JohnsonCookSolid  # noqa: E402
from crashproof.explicit.plane_stress import JohnsonCookHardening  # noqa: E402
from crashproof.explicit.failure import FailureMaterial, TabulatedFailure  # noqa: E402
from crashproof.explicit.tetpenta import Tet4  # noqa: E402

E, NU, RHO = 210000., 0.3, 7.85e-9


def _mesh(nx, ny, nz, size=(1., 1., 1.)):
    xs, ys, zs = (np.linspace(0, s, n + 1) for s, n in zip(size, (nx, ny, nz)))
    idx = lambda i, j, k: (k * (ny + 1) + j) * (nx + 1) + i
    X = np.array([[x, y, z] for z in zs for y in ys for x in xs])
    conn = [[idx(i, j, k), idx(i + 1, j, k), idx(i + 1, j + 1, k), idx(i, j + 1, k),
             idx(i, j, k + 1), idx(i + 1, j, k + 1), idx(i + 1, j + 1, k + 1), idx(i, j + 1, k + 1)]
            for k in range(nz) for j in range(ny) for i in range(nx)]
    return X, np.array(conn)


def j2(pressure='radioss', b=500.):
    return J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(a=300., b=b, n=1.), pressure=pressure)


def cantilever(material, T=4e-5, v=1.5e4, **kw):
    r"""10 x 2 x 2 mm cantilever (distorted interior), clamped at x = 0, tip velocity in z"""
    X, conn = _mesh(10, 2, 2, (10., 2., 2.))
    rng = np.random.default_rng(5)
    inner = (X[:, 0] > 0) & (X[:, 0] < 10)
    X[inner] += 0.04 * rng.standard_normal((int(inner.sum()), 3))
    fix = np.nonzero(X[:, 0] == 0.)[0]
    tip = np.nonzero(X[:, 0] == 10.)[0]
    blk = Hex8R(conn, material, hourglass='physical', stress_update='jaumann', **kw)
    pres = [Prescribed(fix, (0, 1, 2)), Prescribed(tip, (2,), 'velocity', np.full((len(tip), 1), v))]
    m = CrashModel(X0=X, blocks=[blk], prescribed=pres, T=T, dt_factor=0.9)
    s = CrashSolver(m)
    while s.t < T * (1 - 1e-12):
        s.step()
    return s, blk


# ---------------------------------------------------------------------------------------------
def test_tangent_hourglass_leaves_elastic_runs_unchanged():
    """ElasticSolid, and a J2 material that stays elastic: 'tangent' is bitwise 'elastic'"""
    for mk, v in ((lambda: ElasticSolid(E, NU, RHO), 1.5e4), (lambda: j2(), 50.)):
        s1, b1 = cantilever(mk(), v=v, hg_plastic='elastic')
        s2, b2 = cantilever(mk(), v=v, hg_plastic='tangent', hg_min=0.05)
        assert torch.equal(s1.u, s2.u) and torch.equal(b1.hgs, b2.hgs)
        assert abs(float(b2.edis.sum())) < 1e-15            # round-off of the elastic J2 steps


def test_tangent_hourglass_softer_in_plastic_zone():
    """Plastic cantilever: the hourglass stresses grow less with 'tangent'; the modulus of each
    increment is in [hg_min G, G] and is G in elastic increments"""
    s1, b1 = cantilever(j2(), hg_plastic='elastic')
    s2, b2 = cantilever(j2(), hg_plastic='tangent', hg_min=0.05)
    assert float(b1.edis.sum()) > 0.
    assert float(b2.hgs.abs().sum()) < 0.9 * float(b1.hgs.abs().sum())
    # the modulus of one increment, directly
    G = b2.material.G
    n = 5
    deps = torch.zeros(n, 6, dtype=torch.float64)
    deps[:, 0] = 1e-3
    deps[:, 1] = deps[:, 2] = -0.5e-3
    so = torch.zeros(n, 6, dtype=torch.float64)
    so[:, 0] = torch.linspace(0., 400., n, dtype=torch.float64)   # elastic .. beyond yield
    sv = b2.material.sv0(n).to(torch.float64)
    sv[:, 0] = 0.
    sn, _, dener = b2.material.update(deps, so, sv, 1e-7)
    act = torch.ones(n, dtype=torch.bool)
    Ge = b2._hg_modulus(deps, so, sn, dener, act)
    assert float(Ge[0]) == G                               # elastic increment
    assert bool((Ge >= 0.05 * G).all()) and bool((Ge <= G).all())
    assert float(Ge[-1]) < 0.1 * G                         # plastic, nearly perfectly plastic


def test_hg_min_bounds_the_modulus():
    r"""With perfect plasticity (b = 0) the tangent hourglass modulus is at its lower bound: exactly
    ``hg_min G`` for one plastic increment from the yield stress (1e-14, round-off)."""
    b = Hex8R(np.arange(8)[None], j2(b=0.), hourglass='physical', hg_plastic='tangent', hg_min=0.2)
    deps = torch.tensor([[1e-2, -5e-3, -5e-3, 0., 0., 0.]], dtype=torch.float64)
    so = torch.tensor([[300., 0., 0., 0., 0., 0.]], dtype=torch.float64)
    sn, _, dener = b.material.update(deps, so, b.material.sv0(1).to(torch.float64), 1e-7)
    Ge = b._hg_modulus(deps, so, sn, dener, torch.ones(1, dtype=torch.bool))
    assert float(Ge[0]) == pytest.approx(0.2 * b.material.G, rel=1e-14)


def test_defaults():
    """'tangent' by default; the time step on the current geometry for inelastic materials
    only (elastic blocks keep the initial step, so their results do not move)"""
    b = Hex8R(np.arange(8)[None], j2(), hourglass='physical')
    assert b.hg_plastic == 'tangent' and b.hg_min == 0.03 and b.time_step_mode() == 'current'
    assert Hex8R(np.arange(8)[None], ElasticSolid(E, NU, RHO)).time_step_mode() == 'initial'


def test_options_validated():
    r"""An unknown ``hg_plastic`` or ``time_step`` raises ``ValueError``."""
    with pytest.raises(ValueError):
        Hex8R(np.arange(8)[None], j2(), hg_plastic='secant')
    with pytest.raises(ValueError):
        Hex8R(np.arange(8)[None], j2(), time_step='now')


# ---------------------------------------------------------------------------------------------
def _cube_solver(time_step, v=-2e4):
    X, conn = _mesh(1, 1, 1)
    blk = Hex8R(conn, j2(), hourglass='physical', time_step=time_step, bulk_viscosity=(0.06, 1.2),
                bv_form='abaqus')
    top = np.nonzero(X[:, 2] == 1.)[0]
    bot = np.nonzero(X[:, 2] == 0.)[0]
    pres = [Prescribed(bot, (2,)), Prescribed([0], (0, 1)), Prescribed([1], (1,)),
            Prescribed(top, (2,), 'velocity', np.full((len(top), 1), v))]
    return CrashSolver(CrashModel(X0=X, blocks=[blk], prescribed=pres, T=2e-5, dt_factor=0.9)), blk


def test_current_time_step():
    """At rest it equals the initial step; it falls as the element is crushed (shorter length,
    higher density, quadratic bulk viscosity); 'initial' keeps the step of the start"""
    s, b = _cube_solver('current')
    d0 = float(b.stable_dt()[0])
    assert float(b.stable_dt_current(s)[0]) == pytest.approx(d0, rel=1e-14)
    assert s.dt == pytest.approx(0.9 * d0, rel=1e-14)
    while s.t < 2e-5 * (1 - 1e-12):
        s.step()
    h = 1. + float(s.u[:, 2].min())                      # current height
    assert h < 0.65
    dc = float(b.stable_dt_current(s)[0])
    assert dc < 0.9 * d0
    # no quadratic term at rest: the step is the length/wave-speed formula of the current state
    s.v.zero_()
    L = float(b.char_length((s.X0 + s.u)[b.c])[0])
    c = math.sqrt(b.material.wave_modulus * float(b.V[0]) / (RHO * float(b.V0[0])))
    f = math.sqrt(1. + 0.06 ** 2) - 0.06
    assert float(b.stable_dt_current(s)[0]) == pytest.approx(L / c * f, rel=1e-12)
    s2, b2 = _cube_solver('initial')
    assert not hasattr(b2, 'stable_dt_current')


# ---------------------------------------------------------------------------------------------
def test_radioss_pressure_well_conditioned():
    """K (exp(-ev) - 1) evaluated as K expm1(-ev): the Taylor series for small ev"""
    m = j2()
    for ev in (1e-12, 1e-9, 1e-6, -3e-7):
        deps = torch.tensor([[ev / 3.] * 3 + [0.] * 3], dtype=torch.float64)
        sig, sv, _ = m.update(deps, torch.zeros(1, 6, dtype=torch.float64), m.sv0(1).to(torch.float64), 1e-7)
        p = -float(sig[0, :3].mean())
        x = float(deps[0, :3].sum())
        ref = m.K * (-x + x * x / 2. - x ** 3 / 6.)
        assert p == pytest.approx(ref, rel=1e-14, abs=0.)


# ---------------------------------------------------------------------------------------------
def test_tabulated_failure_size_function_on_solids():
    """/FAIL/TAB1 with an element-size function on Hex8R and Tet4: the criteria get the element
    length V^(1/3) (before: 0), and the failure strain is scaled by g(V^(1/3) / el_ref)"""
    h = 2.
    X, conn = _mesh(1, 1, 1, (h, h, h))
    crit = lambda: TabulatedFailure([([-1., 1.], [0.2, 0.2])], size_fn=([0., 1., 4.], [1., 1., 0.5]),
                                    el_ref=1.)
    fm = FailureMaterial(j2(), [crit()])
    assert fm.charlen_source == 'volume'
    blk = Hex8R(conn, fm, hourglass='physical')
    top = np.nonzero(X[:, 2] == h)[0]
    bot = np.nonzero(X[:, 2] == 0.)[0]
    pres = [Prescribed(bot, (2,)), Prescribed([0], (0, 1)), Prescribed([1], (1,)),
            Prescribed(top, (2,), 'velocity', np.full((len(top), 1), 2e3))]
    s = CrashSolver(CrashModel(X0=X, blocks=[blk], prescribed=pres, T=3e-4, dt_factor=0.9))
    s.step()
    # V^(1/3) at the end of the first increment (stored from then on)
    assert float(blk.sv[0, fm.i_lc]) == pytest.approx(float(blk.V[0]) ** (1. / 3.), rel=1e-12)
    assert float(blk.sv[0, fm.i_lc]) == pytest.approx(h, rel=1e-3)
    while s.t < 3e-4 * (1 - 1e-12) and bool(blk.active[0]):
        s.step()
    assert not bool(blk.active[0])
    # failure strain 0.2 g(2) = 0.2 (1 - 0.5 / 3) = 0.1667: failed before the unscaled 0.2
    ep = float(blk.sv[0, 0])
    assert 0.16 < ep < 0.19
    # Tet4 (element pressure) gets the same length, V^(1/3) of the tetrahedron
    Xt = np.array([[0., 0., 0.], [h, 0., 0.], [0., h, 0.], [0., 0., h]])
    t = Tet4(np.arange(4)[None], FailureMaterial(j2(), [crit()]))
    st = CrashSolver(CrashModel(X0=Xt, blocks=[t], prescribed=[Prescribed([0, 1, 2], (0, 1, 2))],
                                v0=np.array([[0., 0., 0.]] * 3 + [[0., 0., 10.]]), T=1e-6, dt_factor=0.9))
    st.step()
    fmt = t.material
    assert float(t.sv.reshape(-1, t.sv.shape[-1])[0, fmt.i_lc]) == pytest.approx(
        (h ** 3 / 6.) ** (1. / 3.), rel=1e-12)


def test_shell_failure_keeps_timestep_length():
    r"""A failure material around a plane-stress (shell) material keeps the element length of the
    time step (``charlen_source`` is ``'timestep'``), unlike the solids, which use the volume."""
    from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress as J2PlaneStress
    fm = FailureMaterial(J2PlaneStress(E, NU, RHO, JohnsonCookHardening(a=300., b=500., n=1.)),
                         [TabulatedFailure([([-1., 1.], [0.2, 0.2])])])
    assert fm.charlen_source == 'timestep'
