r"""Energy balance and motion with selective mass scaling, and small points checked in the same study

Rigid walls, contacts, nodal damping and deletion with :class:`crashproof.explicit.ams.AMS`; the work of nodal damping at nodes of rigid
bodies; the time step of thick :class:`~crashproof.explicit.tshell.TShell8`; the strength envelope in restart files; the order of the
blocks. References are closed forms of the discrete scheme, or the initial energy as an upper bound; the models come from ``verif/crash/matrix``.
"""
import os
import sys
import warnings

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'tests'), os.path.join(ROOT, 'verif', 'crash', 'matrix')]
import matrix as X  # noqa: E402
import models as M  # noqa: E402
from crashproof.explicit.ams import AMS  # noqa: E402
from crashproof.explicit.contact import Type7, Type25  # noqa: E402
from crashproof.explicit.damping import RayleighDamping, add_damping  # noqa: E402
from crashproof.explicit.model import CrashModel  # noqa: E402
from crashproof.explicit.rwall import RigidWallPlane  # noqa: E402
from crashproof.explicit.shell4 import Shell4  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from test_ams import chain  # noqa: E402

total = lambda s: s.E['ALLKE'] + s.E['ALLIE'] + s.E['ALLCT'] - s.E['ALLWK']


def error(m):
    r"""Change of the energy balance after the first increment, relative to the energy at the end"""
    s = CrashSolver(m)
    s.step()
    b = total(s)
    s.run()
    return (total(s) - b) / max(s.E['ALLKE'] + s.E['ALLIE'], abs(s.E['ALLWK']))


@pytest.mark.parametrize('fac', [2., 5., 20.])
def test_wall_impulse_of_two_nodes(fac):
    r"""One of two nodes joined by added mass hits a wall: `\Delta v_2 = v \kappa / (m + \kappa)`, impulse `v (m + \kappa - \kappa^2/(m + \kappa))`

    Closed form of `(M + \Lambda) \Delta v = J` with `\Lambda = \kappa [1, -1; -1, 1]`. The kinetic energy decreases by the work of the
    wall; stopping the node alone would increase it for `\kappa > m`. To 1e-10 (solver tolerance 1e-26)."""
    m = chain(1, T=1e9, v0=np.array([[-1., 0., 0.]] * 2))
    m.ams = AMS(0.9 * fac * float(np.sqrt(2 * 0.5 / 100.)), tsca=0.9, tol=1e-26, res_floor=0.)
    m.walls = [RigidWallPlane((1., 0., 0.), (0., 0., 0.), nodes=[0])]
    s = CrashSolver(m)
    ms, k = float(s.mass[0]), float(m.ams.kappa[0][0])
    s.step()
    assert k > ms or fac < 3.
    assert abs(float(s.v[0, 0])) < 1e-12
    assert float(s.v[1, 0]) == pytest.approx(-1. + k / (ms + k), abs=1e-10)
    assert float(m.walls[0].imp_n[0]) == pytest.approx(-(ms + k - k * k / (ms + k)), rel=1e-10)
    ke = lambda v: 0.5 * float((v * m.ams.matvec(s, v)).sum())
    assert ke(s.v) - ms == pytest.approx(m.walls[0].work, rel=1e-10)
    assert m.walls[0].work < 0.


@pytest.mark.parametrize('damped', [False, True])
def test_discrete_energy_identity(damped):
    r"""Free chain with random velocities: ``ALLKE + ALLIE - ALLWK - dt^2 a.(M + Lambda) a / 8`` is constant to 1e-9 for a constant increment

    Identity of central differences for the trapezoidal work of the forces, with the matrix of the scaled mass; the internal
    energy of the linear bars is exact in this rule. With mass damping the work of the damping forces is part of ``ALLWK``."""
    v0 = np.zeros((9, 3))
    v0[:, 0] = np.random.default_rng(3).uniform(-1e-3, 1e-3, 9)
    dte = float(np.sqrt(2 * 0.5 / 100.))
    m = chain(8, T=100 * dte, v0=v0)
    m.ams = AMS(4. * dte, tsca=0.9, tol=1e-26, res_floor=0., update=False)
    if damped:
        add_damping(m, RayleighDamping(alpha=0.5))
    s, q, wk = CrashSolver(m), [], []
    while s.t < 0.95 * m.T:
        s.step()
        q.append(total(s) - s.dt_prev ** 2 / 8. * float((s.a * m.ams.matvec(s, s.a)).sum()))
        wk.append(s.E['ALLWK'])
    if damped:
        assert wk[-1] < -0.25 * q[0]                               # a third of the energy at the end is dissipated
    assert np.ptp(q) < 1e-9 * abs(q[0])


def plates(kind, **kw):
    XA, XB = M.plate(6, 6, 5., (0., 0., 0.)), M.plate(4, 4, 4.3, (0.7, 0.4, 1.35), 0.2)
    n, el = len(XA), lambda: M.ps.ElasticPlaneStress(M.E, M.NU, M.RHO)
    a, b = Shell4(M.grid(6, 6), 1., el(), N=3), Shell4(M.grid(4, 4) + n, 1., el(), N=3)
    v0 = np.zeros((n + len(XB), 3))
    v0[n:, 2] = -1e4
    sa, sb = M._surface(a, 'a'), M._surface(b, 'b')
    c = Type7(np.arange(n, n + len(XB)), sa, secondary_surface=sb, igap=1) if kind == 'type7' else Type25(sa, sb)
    return CrashModel(X0=np.vstack((XA, XB)), rot=np.ones(len(v0), bool), blocks=[a, b], contacts=[c], v0=v0, T=1e-4, ams=AMS(**kw))


@pytest.mark.parametrize('kind', ['type7', 'type25'])
def test_flat_impact(kind):
    r"""A plate falls flat on another at 8 times the element step: energy below 1.05 of the initial one by default; more than 20 times
    without the contact time step, with a negative contact energy and a warning

    The bound is the conservation of energy (elastic plates, no external work); 5 % for the band of central differences."""
    m = plates(kind, dtmin=4.8e-6)
    e0 = 0.5 * 1e8 * 24 * 4.3 ** 2 / 24 * 16 * M.RHO
    s = CrashSolver(m)
    s.run()
    assert m.ams.contact_dt
    assert s.E['ALLKE'] + s.E['ALLIE'] < 1.05 * e0
    assert s.E['ALLCT'] > -0.05 * e0
    s = CrashSolver(plates(kind, dtmin=4.8e-6, contact_dt=False))
    with pytest.warns(UserWarning, match='longer than the contacts allow'):
        s.run()
    assert s.E['ALLKE'] > 20. * e0 and s.E['ALLCT'] < -10. * e0


@pytest.mark.parametrize('row,limit', [
    (dict(contact='type7'), 0.03), (dict(contact='type11'), 0.03), (dict(contact='type24'), 0.03), (dict(wall='plane'), 0.12),
    (dict(wall='sphere'), 0.12), (dict(delete='dt-erosion', solid='hex', smat='elastic'), 0.12), (dict(hook='rayleigh'), 0.12)])
def test_balance_of_an_assembly(row, limit):
    r"""Assemblies of ``verif/crash/matrix`` at 1.5 times the element step: errors of 1 to 9 % (before: 11 to 97 %)

    The limits leave the second-order term of the first increments, which :func:`test_discrete_energy_identity` checks."""
    (f, v), = [q for q in row.items() if q[0] in ('contact', 'wall', 'delete', 'hook')]
    assert abs(error(M.build({**X.single(f, v), **row, 'dt': 'ams'}))) < limit


@pytest.mark.parametrize('kin', ['rigid', 'rigid-moved'])
def test_damping_work_at_rigid_bodies(kin):
    r"""Rayleigh damping of all nodes with a rigid body, without mass scaling: balance to 0.5 % at half the increment (before: 2.5 % and 6.5 %)

    The acceleration of a body node is that of the body, so a damping force there does no work."""
    m = M.build({**X.single('hook', 'rayleigh'), 'kin': kin})
    m.dt_factor *= 0.5
    assert abs(error(m)) < 5e-3


def test_thick_tshell_warns():
    r"""``length='radioss'`` warns for a cube and not for a thin element; the frequency of a cube is `4 (3\lambda + 2\mu)/(\rho a^2)` (1e-12)"""
    from crashproof.explicit.hex8r import ElasticSolid
    from crashproof.explicit.tshell import TShell8

    def make(t, **kw):
        x, c = M.hexes(1, 1, 1, np.array([1., 1., t]))
        return CrashSolver(CrashModel(X0=x, rot=np.zeros(8, bool), blocks=[TShell8(c, ElasticSolid(1., 0.3, 1.), N=3, **kw)], T=1.))
    with pytest.warns(UserWarning, match='1 of 1 elements are so thick'):
        s = make(1.)
    b = s.model.blocks[0]
    mu, la = 1. / 2.6, 0.3 / (1.3 * 0.4)
    assert float(b.strain_frequency(b.X0[b.c])[0]) ** 2 == pytest.approx(4. * (3. * la + 2. * mu), rel=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        make(0.5)
        make(1., length='fb')


@pytest.mark.parametrize('late', [False, True])
def test_strength_envelope_in_restart(tmp_path, late):
    r"""The envelope of a continued run equals that of one run, with the assessment set up before or after the file is read; other rules warn"""
    from crashproof.explicit.failure_index import Rule, StrengthAssessment
    from crashproof.explicit.restart import load_restart, save_restart

    def solver(rules=None, setup=True):
        s = CrashSolver(M.build({**X.single('load', 'force'), 'mat': 'hashin'}))
        a = StrengthAssessment(rules, every=2)
        if setup:
            a.setup(s)
            s.model.monitors.append(a)
        return s, a
    s, a = solver()
    while s.inc < 40:
        s.step()
        if s.inc == 20:
            save_restart(s, str(tmp_path / 'r.rst'))
    q, b = solver(setup=not late)
    load_restart(q, str(tmp_path / 'r.rst'))
    if late:
        b.setup(q)
        q.model.monitors.append(b)
    while q.inc < 40:
        q.step()
    for e, f in zip(a._env, b._env):
        for k in e or ():
            assert torch.equal(e[k], f[k])
    q, b = solver(setup=False)
    load_restart(q, str(tmp_path / 'r.rst'))
    b.rules = [Rule('hashin', blocks=[0])]
    with pytest.warns(UserWarning, match='envelope starts at'):
        b.setup(q)


def test_joint_before_the_elements():
    r"""Massless springs before or after the shells in ``model.blocks``: the same increments (1e-12, other order of the sums)"""
    dt = []
    for first in (False, True):
        m = M.build(X.single('line', 'spring4-massless'))
        if first:
            m.blocks.sort(key=lambda b: not getattr(b, 'dt_of_others', False))
            assert getattr(m.blocks[0], 'dt_of_others', False)
        s, d = CrashSolver(m), []
        for _ in range(40):
            s.step()
            d.append(s.dt_prev)
        dt.append(d)
    assert np.allclose(*dt, rtol=1e-12, atol=0.)
