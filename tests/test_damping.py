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
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'distributed'))
from crashproof.explicit.damping import (DynamicRelaxation, KineticRelaxation,  # noqa: E402
                                       RayleighDamping, add_damping)
from crashproof.explicit.model import CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from test_explicit_framework import Spring  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'fused'))
import check_devloads as cdl  # noqa: E402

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


def test_kinetic_relaxation_restarts_from_rest():
    r"""Two increments after a reset follow the closed form of a start from rest, `u^{n+k} = u^n cos(k theta)`

    `sin(theta / 2) = omega dt / 2` with `omega dt = 1.8` (`dt_factor` 0.9 of the stability limit), to round-off.
    With a zero half-step velocity instead, the first increment would give `(1 - 1.8^2) u^n = -2.24 u^n`."""
    m = spring_model(T=100. / OM)
    m.blocks[0].dt_elem = 2. / OM
    d, = add_damping(m, KineticRelaxation())
    s = CrashSolver(m)
    while not d.resets:
        s.step()
    assert s.dt_prev * OM == pytest.approx(1.8, rel=1e-12)
    u0, th = float(s.u[1, 0]), 2. * np.arcsin(0.9)
    s.step()
    assert float(s.u[1, 0]) == pytest.approx(u0 * np.cos(th), rel=1e-12)
    n = len(d.resets)
    s.step()
    if len(d.resets) == n:
        assert float(s.u[1, 0]) == pytest.approx(u0 * np.cos(2. * th), rel=1e-12)


@pytest.mark.parametrize('case', ['mixed', 'ties', 'shells', 'solids'])
def test_kinetic_relaxation_creates_no_energy(case):
    r"""Unloaded models at `dt_factor` 0.9: the internal energy never exceeds its value at a reset

    Shells and solids together (``mixed``), with ties, RBE2, RBE3 and a rigid body (``ties``), shells only, solids only
    (models of ``verif/crash/distributed/check_distributed.py``). At a reset the model starts from rest, so without
    loads the internal energy at that time bounds all later ones. The bound has 1 % of the initial energy for the
    second-order error of the balance. That balance, `ALLKE + ALLIE - ALLWK`, stays within 1 % of the initial energy
    (0.05 to 0.5 % measured, the same without relaxation). Before the restart at the full step it was off by a factor of 6
    (``mixed``), and the internal energy grew to 2.5 times the initial energy."""
    import check_distributed as cd
    m = getattr(cd, case)(False) if case == 'mixed' else getattr(cd, case)()
    m.loads = []
    if case in ('mixed', 'ties'):
        m.v0 *= 0.3
    assert m.dt_factor == 0.9 and all(p.kind == 'fixed' for p in m.prescribed)
    d, = add_damping(m, KineticRelaxation())
    s = CrashSolver(m)
    e0, bound = s.E['ALLKE'] + s.E['ALLIE'], np.inf
    for _ in range(120):
        n = len(d.resets)
        s.step()
        E = s.E
        assert E['ALLIE'] <= bound + 0.01 * e0
        assert abs(E['ALLKE'] + E['ALLIE'] + E['ALLCT'] - E['ALLWK'] - e0) < 0.01 * e0
        if len(d.resets) > n:
            bound = min(bound, E['ALLIE'])
    assert len(d.resets) >= 5


@pytest.mark.parametrize('mk', [lambda: RayleighDamping(alpha=100.), lambda: RayleighDamping(beta=1e-4),
                                lambda: RayleighDamping(alpha=60., beta=3e-4), lambda: DynamicRelaxation(T=.02)])
def test_no_damping_work_at_prescribed_dofs(mk):
    """One node held at v = 1: no damping force, no work (ALLWK was -1.61 with alpha = 100); a free dof is damped"""
    from test_tied import PointMasses
    out = []
    for damped in (True, False):
        m = CrashModel(X0=np.zeros((1, 3)), rot=np.zeros(1, bool), blocks=[PointMasses([1.], [0.])], T=1.,
                       v0=np.array([[1., 2., 0.]]), prescribed=[Prescribed(np.array([0]), (0,), 'velocity', 1.)])
        if damped:
            d, = add_damping(m, mk())
        s = CrashSolver(m)
        for _ in range(20):
            s.step()
        out.append(s)
    s, f = out
    assert s.v[0, 0] == f.v[0, 0] == 1. and s.rf[0, 0] == 0.
    if isinstance(d, RayleighDamping) and not d.alpha.any():
        assert s.E['ALLWK'] == 0.                 # stiffness damping, no force anywhere
        return
    # the work is that of the free dof alone
    m = CrashModel(X0=np.zeros((1, 3)), rot=np.zeros(1, bool), blocks=[PointMasses([1.], [0.])], T=1.,
                   v0=np.array([[0., 2., 0.]]))
    add_damping(m, mk())
    g = CrashSolver(m)
    for _ in range(20):
        g.step()
    assert g.E['ALLWK'] < 0. and s.E['ALLWK'] == pytest.approx(g.E['ALLWK'], rel=1e-12)


@pytest.mark.parametrize('damper', ['mass', 'both', 'dyrel'])
def test_energy_balance_with_damped_driven_node(damper):
    """Spring pulled by a damped node with prescribed velocity: ALLKE + ALLIE = ALLWK, error of second order"""
    err = []
    for r in (1, 2, 4):
        m = spring_model(v0=0., T=6 * np.pi / OM)
        m.prescribed = [Prescribed(np.array([0]), (0, 1, 2), 'velocity', np.array([[.5, 0., 0.]])),
                        Prescribed(np.array([1]), (1, 2))]
        m.v0 = np.array([[.5, 0., 0.], [0., 0., 0.]])
        m.blocks[0].dt_elem /= r
        add_damping(m, {'mass': lambda: RayleighDamping(alpha=.2 * OM), 'both': lambda: RayleighDamping(
            alpha=.2 * OM, beta=.1 * DT), 'dyrel': lambda: DynamicRelaxation(T=40. / OM)}[damper]())
        s, e, emax = CrashSolver(m), 0., 0.
        ke0 = None
        while s.t < m.T * (1 - 1e-12):
            s.step()
            b = s.E['ALLKE'] + s.E['ALLIE'] - s.E['ALLWK']
            ke0 = b if ke0 is None else ke0
            e, emax = max(e, abs(b - ke0)), max(emax, s.E['ALLIE'])
        err.append(e / emax)
    assert err[2] < 2e-3 and err[0] > 1.8 * err[1] > 3. * err[2], err


# --- damping at the nodes of kinematic ties and RBE2 / RBE3 ------------------------------------
XK = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [.5, .4, .3], [.7, .6, .2]])
MK, IK = np.array([.1, .2, .15, .1, .05, .03]), np.array([.01, .02, .01, .015, .004, .002])
DAMPERS = {'mass': lambda n: RayleighDamping(n, alpha=100.), 'stiffness': lambda n: RayleighDamping(n, beta=4e-4),
           'both': lambda n: RayleighDamping(n, alpha=60., beta=3e-4), 'dyrel': lambda n: DynamicRelaxation(T=.02, nodes=n)}


def test_kinetic_relaxation_restart_file_at_a_reset(tmp_path):
    r"""A restart file written between a reset and the increment that starts from rest continues bit for bit"""
    import check_distributed as cd
    from crashproof.explicit.restart import load_restart, save_restart

    def new():
        m = cd.ties()
        m.loads = []
        return add_damping(m, KineticRelaxation())[0], CrashSolver(m)
    (d, s), (e, q) = new(), new()
    while not d.resets:
        s.step()
    assert d._restart
    save_restart(s, str(tmp_path / 'r.pt'))
    load_restart(q, str(tmp_path / 'r.pt'))
    for _ in range(20):
        s.step(), q.step()
    assert torch.equal(s.u, q.u) and torch.equal(s.v, q.v) and torch.equal(s.w, q.w) and s.E == q.E
    assert d.work == e.work and d.resets == e.resets


def _constrained(kind, damper=None, nodes=None, fused=False, device='cpu', **kw):
    """Six point masses, free or with nodes 4 and 5 tied to the square or the element of ``kind`` on them"""
    from test_tied import PointMasses
    from crashproof.explicit.rbe import RBE2, RBE3
    from crashproof.explicit.tied import TiedType2
    r = {'free': lambda: [], 'tie': lambda: [TiedType2([4, 5], [[0, 1, 2, 3]], dsearch=1.)],
         'two ties': lambda: [TiedType2([4], [[0, 1, 2, 3]], dsearch=1.), TiedType2([5], [[0, 1, 2, 3]], dsearch=1.)],
         'rbe2': lambda: [RBE2(4, [0, 1, 2, 3, 5])], 'rbe3': lambda: [RBE3(4, [(1., [0, 1, 2, 3])])],
         'tie on rbe2': lambda: [TiedType2([5], [[0, 1, 2, 3]], dsearch=1.), RBE2(4, [0, 1, 2, 3])],
         'tie on rbe3': lambda: [TiedType2([5], [[0, 1, 2, 3]], dsearch=1.), RBE3(4, [(1., [0, 1, 2, 3])])]}[kind]()
    pm = PointMasses(MK, IK)
    pm.masses = lambda scale: (torch.as_tensor(MK, device=device), torch.as_tensor(IK, device=device))
    m = CrashModel(X0=XK, rot=np.ones(6, bool), blocks=[pm], rigid=r, **dict(dict(T=1.), **kw))
    if fused:
        from crashproof.explicit.fused_tied import fuse_ties
        assert fuse_ties(m, strict=True) == sum(isinstance(x, TiedType2) for x in r)
    if damper:
        add_damping(m, DAMPERS[damper](nodes))
    return CrashSolver(m, device=device)


KINDS = [('tie', False), ('tie', True), ('two ties', False), ('two ties', True), ('rbe2', False), ('rbe3', False),
         ('tie on rbe2', False), ('tie on rbe3', False), ('tie on rbe3', True)]


@pytest.mark.parametrize('damper', list(DAMPERS))
@pytest.mark.parametrize('kind, fused', KINDS)
def test_damped_motion_at_constrained_nodes(kind, fused, damper):
    """Uniform motion (translation, or equal spin of the main nodes of a tie): decay as without the constraint"""
    v0 = np.tile([3., -2., 1.], (6, 1))
    s, f = [_constrained(k, damper, fused=fu, v0=v0) for k, fu in ((kind, fused), ('free', False))]
    ke0 = s.E['ALLKE'] if 'rbe2' not in kind else 0.5 * MK.sum() * 14.
    for _ in range(40):
        s.step(), f.step()
        assert torch.allclose(s.v, f.v, rtol=1e-12, atol=1e-13)
        assert abs(s.E['ALLKE'] - f.E['ALLKE']) < 1e-12 * ke0
        assert abs(s.E['ALLWK'] - f.E['ALLWK']) < 1e-12 * ke0       # the damping work: with the moved masses
    if 'tie' == kind or 'two ties' == kind:
        w0 = np.tile([0., 0., 2.], (6, 1))
        # the tied nodes orbit with their offsets (in the plane of the square, too): only w is compared
        s, f = [_constrained(k, damper, fused=fu, w0=w0) for k, fu in ((kind, fused), ('free', False))]
        for _ in range(40):
            s.step(), f.step()
        assert torch.allclose(s.w[:4], f.w[:4], rtol=1e-12, atol=1e-13)
        assert (float(s.w[0, 2]) < 1.8) == (damper != 'stiffness')


@pytest.mark.parametrize('damper', list(DAMPERS))
@pytest.mark.parametrize('kind, fused', KINDS)
def test_damped_momentum_under_load(kind, fused, damper):
    """Varying force on a tied, reference or independent node: the momentum of the damped model is that of
    one damped free node with the whole mass (the damping is linear in the nodal equations of motion)"""
    amp = lambda t: 1. + 0.8 * np.sin(400. * t)
    ld = lambda n: [Load(np.array([n]), 0, 2., amp), Load(np.array([n]), 2, -1., amp)]
    s = _constrained(kind, damper, fused=fused, loads=ld(4))
    m = CrashModel(X0=XK[:1], rot=np.zeros(1, bool), blocks=[s.model.blocks[0].__class__([MK.sum()], [0.])], loads=ld(0), T=1.)
    add_damping(m, DAMPERS[damper](None))
    f = CrashSolver(m)
    mass = s.mass.clone()
    if 'rbe2' in kind:                                              # the element holds the mass of its nodes
        mass[:] = 0.
        mass[4] = s.model.rigid[-1].M
    for _ in range(40):
        s.step(), f.step()
        p = (mass[:, None] * s.v).sum(0)
        assert torch.allclose(p, MK.sum() * f.v[0], rtol=1e-11, atol=1e-14)


@pytest.mark.parametrize('kind, fused', KINDS[:4] + KINDS[4:5])
def test_damping_of_dependent_nodes_only_has_no_effect(kind, fused):
    r"""Damping given only to nodes without an equation of motion of their own changes nothing.

    The nodes are a dependent node of an RBE2, or the secondary nodes of the tied interfaces. The velocities after 10 increments are bitwise those of the undamped model, and the work
    stays below 1e-14 (the initial kinetic energy is of order 1 or more)."""
    dep = [5] if kind == 'rbe2' else [4, 5]
    v0 = np.tile([3., 0., 0.], (6, 1))
    s, f = _constrained(kind, 'mass', dep, fused, v0=v0), _constrained(kind, None, None, fused, v0=v0)
    for _ in range(10):
        s.step(), f.step()
    assert torch.equal(s.v, f.v) and abs(s.E['ALLWK']) < 1e-14


@pytest.mark.parametrize('kind', ['tie', 'rbe2', 'rbe3'])
def test_damping_energy_balance_at_constrained_nodes(kind):
    """Rotating and translating bodies of point masses: kinetic energy lost = damping work, second order"""
    err = []
    for r in (1, 2, 4):
        s = _constrained(kind, 'mass', v0=np.tile([3., -2., 1.], (6, 1)), T=0.01)
        s.model.blocks[0].dt_elem = 1e-3 / r
        ke0 = 0.5 * MK.sum() * 14.
        s = CrashSolver(s.model)
        s.run()
        err.append(abs(s.E['ALLKE'] - s.E['ALLWK'] - ke0) / ke0)
    assert err[2] < 1e-3 and err[0] > 3. * err[1] > 9. * err[2]


@pytest.mark.parametrize('kind', ['tie', 'rbe2'])
def test_damped_constrained_nodes_restart(kind, tmp_path):
    r"""A damped model with a tie or an RBE2 continues bitwise from a restart file.

    Property: 5 increments, a restart and 10 more give the velocities, angular velocities and energies
    of the uninterrupted run. The bodies translate and rotate, so both parts of the damping act."""
    from crashproof.explicit.restart import load_restart, save_restart
    new = lambda: _constrained(kind, 'both', w0=np.tile([1., 0., 2.], (6, 1)), v0=np.tile([3., -2., 1.], (6, 1)))
    s, q = new(), new()
    for _ in range(5):
        s.step()
    save_restart(s, str(tmp_path / 'r.pt'))
    load_restart(q, str(tmp_path / 'r.pt'))
    for _ in range(10):
        s.step(), q.step()
    assert torch.equal(s.v, q.v) and torch.equal(s.w, q.w) and s.E == q.E


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA')
@pytest.mark.parametrize('kind, fused', KINDS)
def test_damped_constrained_nodes_cuda(kind, fused):
    r"""Damped models with ties, RBE2 or RBE3 give the same velocities on the CPU and on CUDA.

    The relative tolerance of 1e-10 after 40 increments allows for sums in a different order."""
    s, c = [_constrained(kind, 'both', fused=fused, device=d, w0=np.tile([1., 0., 2.], (6, 1)),
                         v0=np.tile([3., -2., 1.], (6, 1))) for d in ('cpu', 'cuda')]
    for _ in range(40):
        s.step(), c.step()
    assert torch.allclose(s.v, c.v.cpu(), rtol=1e-10, atol=1e-11)
    assert torch.allclose(s.w, c.w.cpu(), rtol=1e-10, atol=1e-11)


# -- conventional mass scaling ----------------------------------------------------------------------
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA')
MODES = ['default', 'device', pytest.param('cuda', marks=GPU), pytest.param('graph', marks=GPU)]
ALPHA, BETA = 1e4, 1e-7


def _scaled(damp=True, size=1., **kw):
    r"""The scaled shell plate of ``check_devloads.py`` with Rayleigh damping"""
    m = cdl.build('bt/scaled/table')
    m.X0 = np.asarray(m.X0) * np.array([size, size, 1.])
    if damp:
        add_damping(m, RayleighDamping(alpha=ALPHA, beta=BETA, **kw))
    return m


def _mode(mode):
    return dict(device='cuda' if mode in ('cuda', 'graph') else 'cpu', device_time=mode != 'default', cuda_graph=mode == 'graph')


def _reduced(dt, first=False):
    r"""Increment ``dt`` reduced once: `\Delta t (\sqrt{1 + \xi^2} - \xi)`, see ``RayleighDamping.limit_dt``"""
    xi = 0.5 * ALPHA * dt + (0. if first else min(BETA, dt) / dt)
    return dt * (np.sqrt(1. + xi * xi) - xi)


@pytest.mark.parametrize('mode', MODES)
def test_scaled_increment_is_reduced_once(mode):
    r"""Conventional mass scaling with Rayleigh damping: every increment is the constant one reduced once.

    The expected value is the closed form of the stability limit, equal to 1e-14 in every one of 150 increments. An increment that the
    caller chooses does not change the following ones."""
    s = CrashSolver(_scaled(), **_mode(mode))
    dt = s.dt
    assert s.dt_const == dt == pytest.approx(s.model.dt_min_target, rel=1e-12)
    for k in range(150):
        s.step(0.4 * dt if k == 50 else None)
        if k != 50:
            assert s.dt_prev == pytest.approx(_reduced(dt, k == 0), rel=1e-14)
        assert s.dt == pytest.approx(_reduced(dt, k == 0), rel=1e-14) and s.dt_const == dt
    assert s.dt_prev < 0.99 * dt


@pytest.mark.parametrize('mode', MODES)
def test_scaled_increment_outside_the_window(mode):
    r"""The increment is the constant one again, bit for bit, after the end of the damping"""
    T = cdl.build('bt/scaled/table').T
    s = CrashSolver(_scaled(tstart=0.2 * T, tstop=0.5 * T), **_mode(mode))
    dt, seen = s.dt, set()
    while s.t < 0.9 * T:
        s.step()
        seen.add(s.dt_prev)
    assert len(seen) == 2 and max(seen) == dt == s.dt_prev


@pytest.mark.parametrize('mode', ['default', 'device', pytest.param('cuda', marks=GPU)])
@pytest.mark.parametrize('damp', [True, False])
def test_scaled_restart_and_old_file(damp, mode, tmp_path):
    r"""A run continues bit for bit from a restart file, also from one of an earlier version.

    Such a file has no constant increment, and with damping its increment is too small. The run continues with the constant increment of
    the new solver. Without damping the increment of the file is the constant one."""
    from crashproof.explicit.restart import load_restart, save_restart
    a, b, c, d = [CrashSolver(_scaled(damp), **_mode(mode)) for _ in range(4)]
    for _ in range(40):
        a.step(), b.step()
    f, g = str(tmp_path / 'new.rst'), str(tmp_path / 'old.rst')
    save_restart(b, f)
    x = torch.load(f, weights_only=False)
    k = x['keys'].index((('r', 'solver'), ('a', '_dtc')))
    del x['keys'][k], x['values'][k]
    if damp:
        k = x['keys'].index((('r', 'solver'), ('a', '_dt')))
        x['values'][k] = 0.3 * x['values'][k]
    torch.save(x, g)
    load_restart(c, f), load_restart(d, g)
    for _ in range(40):
        a.step(), c.step(), d.step()
    for q in (c, d):
        assert q.t == a.t and q.dt == a.dt and q.dt_const == a.dt_const and torch.equal(q.u, a.u) and torch.equal(q.v, a.v)
    assert dict(c.E) == dict(d.E) == dict(a.E)


def test_scaled_increment_assigned():
    r"""An increment assigned to ``solver.dt`` is the new constant one, as before without damping"""
    for mode in ('default', 'device'):
        s = CrashSolver(_scaled(), **_mode(mode))
        s.step()
        dt = s.dt = 0.5 * s.dt_const
        s.step(), s.step()
        assert s.dt_const == dt and s.dt_prev == pytest.approx(_reduced(dt), rel=1e-14)


@pytest.mark.parametrize('mode', MODES)
def test_scaled_increment_in_a_batch(mode):
    r"""Designs with conventional mass scaling, two of them damped, in one batch.

    In the device-time mode every design takes the increments of its own run, bit for bit. In the default mode all designs advance with one
    increment, which every damping object reduces: here the constant one reduced twice, in every increment."""
    from crashproof.explicit.batch_models import BatchSolver
    new = lambda: [_scaled(True), _scaled(False, 1.05), _scaled(True, 0.95)]
    ms = new()
    for m in ms:
        m.dt_min_target = max(x.dt_min_target for x in ms)
    s = BatchSolver(ms, **_mode(mode))
    dt = s.dt_const
    if mode == 'default':
        for k in range(60):
            s.step()
            assert s.dt_const == dt and s.dt_prev == pytest.approx(_reduced(_reduced(dt, k == 0), k == 0), rel=1e-14)
        return
    s.run()
    for i, v in enumerate(s.views):
        m = new()[i]
        m.dt_min_target = ms[0].dt_min_target
        o = CrashSolver(m, **dict(_mode(mode), cuda_graph=False))
        o.run()
        assert v.inc == o.inc and v.dt_const == o.dt_const
        assert torch.equal(v.u, o.u) and torch.equal(v.v, o.v)
