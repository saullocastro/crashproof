r"""Lowest natural frequencies (:mod:`crashproof.explicit.modes`) against closed forms, and the proof that the
state of the solver is put back exactly.

References: Euler-Bernoulli cantilever and simply supported Kirchhoff plate, a stretched strip (geometric
stiffness), the exact frequencies of a lumped bar chain, a beam with a tip mass, and equivalent models
(RBE2 against a rigid body, a tied strip against a continuous one).
"""
import copy
import math

import numpy as np
import pytest
import torch

from crashproof.explicit.beam import Beam
from crashproof.explicit.composite import LayeredSection, Ply
from crashproof.explicit.fused_shell import fuse_model
from crashproof.explicit.hex8r import ElasticSolid, Hex8R
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed
from crashproof.explicit.modes import TangentProduct, lowest_modes
from crashproof.explicit.plane_stress import ElasticPlaneStress, J2JohnsonCookPlaneStress, JohnsonCookHardening
from crashproof.explicit.ply_damage import HashinCriterion, PlyDamage
from crashproof.explicit.rbe import RBE2, RBE3
from crashproof.explicit.rigid import RigidBody
from crashproof.explicit.shell4 import Shell4, ShellQEPH
from crashproof.explicit.shell4fi import Shell4FI
from crashproof.explicit.solid_materials import J2JohnsonCookSolid
from crashproof.explicit.solver import CrashSolver
from crashproof.explicit.tied import TiedType2

E, NU, RHO = 70e3, 0.3, 2.7e-9            # aluminium in t, mm, s
DOF6 = (0, 1, 2, 3, 4, 5)


def grid(nx, ny, a, b, x0=0., n0=0):
    x, y = np.meshgrid(x0 + np.linspace(0, a, nx + 1), np.linspace(0, b, ny + 1), indexing='ij')
    X = np.stack([x.ravel(), y.ravel(), 0 * x.ravel()], 1)
    i = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1) + n0
    return X, np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)


def shell_model(X, blocks, prescribed=(), **kw):
    return CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=blocks, prescribed=list(prescribed), T=1., **kw)


def cantilever(cls, n=20, L=100., b=5., h=2., nu=0., **kw):
    X, c = grid(n, 2, L, b)
    return shell_model(X, [cls(c, h, ElasticPlaneStress(E, nu, RHO))], [Prescribed(np.nonzero(X[:, 0] == 0)[0], DOF6)], **kw)


def beam_f1(L, h, k=1.8751040687):
    r"""First bending frequency of an Euler-Bernoulli beam of rectangular section"""
    return k ** 2 / (2 * np.pi * L ** 2) * math.sqrt(E * h ** 2 / 12 / RHO)


@pytest.mark.parametrize('cls', [Shell4, ShellQEPH, Shell4FI])
def test_cantilever_strip(cls):
    r"""First bending mode of a strip clamped at one end, 20 elements, against Euler-Bernoulli.

    0.12 % measured with 20 elements and 0.06 % with 40, from the element, the lumped mass, and the shear deformation and
    rotary inertia that the reference leaves out; the limit is 0.4 %. The first mode of a cantilever has the effective mass
    0.613 m; the half element at the clamp, 1/40 of the mass, cannot move and is not in the reference mass."""
    m = lowest_modes(CrashSolver(cantilever(cls)), 2)
    assert m.frequency[0] == pytest.approx(beam_f1(100., 2.), rel=4e-3)
    assert m.period[0] == 1. / m.frequency[0]
    assert m.mass_fraction[0, 2] == pytest.approx(0.613 / (1. - 1. / 40.), rel=5e-3)
    assert m.structural() == 0 and m.n_negative == 0 and m.n_zero == 0
    assert m.product_error < 1e-8 and m.asymmetry < 1e-8 and m.residual < 1e-8


@pytest.mark.parametrize('cls', [Shell4, ShellQEPH, Shell4FI])
def test_simply_supported_plate_converges(cls):
    r"""Four lowest modes of a simply supported square plate against Kirchhoff, on two meshes.

    `f_{mn} = \pi/2 (m^2 + n^2)/a^2 \sqrt{D/\rho t}`. The first frequency has 1.5 to 2 % error with 10 elements per side
    and 0.4 to 0.5 % with 20 (measured), second order: the ratio of the errors is about 4 (limit 3)."""
    a, t = 100., 1.
    ref = np.pi / 2 * np.array([2, 5, 5, 8]) / a ** 2 * math.sqrt(E * t ** 2 / 12 / (1 - NU ** 2) / RHO)
    err = []
    for n in (10, 20):
        X, c = grid(n, n, a, a)
        ex, ey = (X[:, 0] == 0) | (X[:, 0] == a), (X[:, 1] == 0) | (X[:, 1] == a)
        P = [Prescribed(np.nonzero(ex | ey)[0], (0, 1, 2)), Prescribed(np.nonzero(ex)[0], (3,)),
             Prescribed(np.nonzero(ey)[0], (4,))]
        m = lowest_modes(CrashSolver(shell_model(X, [cls(c, t, ElasticPlaneStress(E, NU, RHO))], P)), 4)
        err.append(np.abs(m.frequency / ref - 1.))
    assert err[1][0] < 6e-3 and err[1].max() < 2.5e-2
    assert err[0][0] / err[1][0] > 3.


@pytest.mark.parametrize('force', [0.5, -0.5, -1.5])
def test_geometric_stiffness(force):
    r"""Simply supported strip with an axial stress: `\omega^2 = \omega_0^2 (1 + N/N_{cr})`.

    The stress is put into the elements, so this also checks that the current state is used. The factor is exact for a
    beam; the strip has the same discretisation error with and without the force, so the ratio agrees to 0.4 %
    (measured, at half the Euler load; the mesh changes that load by about 0.2 %): limit 0.6 %. Beyond the
    Euler load the eigenvalue is negative: it is reported and left out."""
    L, b, h = 100., 5., 2.
    X, c = grid(20, 2, L, b)
    ends = np.nonzero((X[:, 0] == 0) | (X[:, 0] == L))[0]
    f, neg = [], []
    for q in (0., force):
        blk = ShellQEPH(c, h, ElasticPlaneStress(E, 0., RHO))
        s = CrashSolver(shell_model(X, [blk], [Prescribed(ends, (0, 1, 2, 3, 5)), Prescribed(np.arange(len(X)), (1, 5))]))
        blk.sig[..., 0] = q * np.pi ** 2 * E * h ** 2 / 12 / L ** 2      # share of the Euler stress
        m = lowest_modes(s, 1)
        f.append(m.frequency[0]), neg.append(m.n_negative)
    if force > -1.:
        assert neg == [0, 0]
        assert (f[1] / f[0]) ** 2 == pytest.approx(1. + force, rel=6e-3)
    else:
        assert neg == [0, 1]


def test_bar_chain_solids():
    r"""Axial modes of a fixed-free row of hexahedra: the exact frequencies of a lumped chain.

    With all lateral displacements held the row is a chain of `n` equal springs and masses: `\omega_k = (2c/h) \sin((2k -
    1)\pi h/(4L))`, with the speed `c` for zero lateral strain. Only the finite differences are left: agreement to 1e-6."""
    n, L = 12, 60.
    h = L / n
    nu = 0.25
    yz = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * h
    X = np.concatenate([np.c_[np.full(4, i * h), yz] for i in range(n + 1)])
    c = np.array([np.r_[4 * i + np.arange(4), 4 * i + 4 + np.arange(4)] for i in range(n)])
    P = [Prescribed(np.arange(4), (0, 1, 2)), Prescribed(np.arange(len(X)), (1, 2))]
    s = CrashSolver(CrashModel(X0=X, blocks=[Hex8R(c, ElasticSolid(E, nu, RHO), hourglass='physical')], prescribed=P, T=1.))
    m = lowest_modes(s, 3 * n)
    k = np.argsort(-m.mass_fraction[:, 0])[:2]                    # the modes that move in x as a whole
    cc = math.sqrt(E * (1 - nu) / (1 + nu) / (1 - 2 * nu) / RHO)
    ref = 2 * cc / h * np.sin((2 * np.arange(1, 3) - 1) * np.pi * h / (4 * L)) / (2 * np.pi)
    assert np.allclose(np.sort(m.frequency[k]), ref, rtol=1e-6)


def test_beams():
    r"""Cantilever of resultant beams in its two bending planes against Euler-Bernoulli.

    20 elements, slender (L/h = 50); the error of the lumped mass is of second order, limit 0.5 %."""
    L, w, h, n = 100., 3., 2., 20
    X = np.c_[np.linspace(0, L, n + 1), np.zeros((n + 1, 2))]
    c = np.c_[np.arange(n), np.arange(1, n + 1)]
    b = Beam(c, w * h, w * h ** 3 / 12, h * w ** 3 / 12, w * h * (w * w + h * h) / 12, E, NU, RHO)
    m = lowest_modes(CrashSolver(shell_model(X, [b], [Prescribed([0], DOF6)])), 2)
    assert np.allclose(m.frequency, [beam_f1(L, h), beam_f1(L, w)], rtol=5e-3)


@pytest.mark.parametrize('kind', ['rigid', 'rbe2'])
def test_tip_mass(kind):
    r"""Strip with a heavy rigid tip against the beam with a tip mass.

    `\omega^2 = 3EI/(L^3 (M + 33/140\,m))` (Rayleigh, static deflection shape) is accurate to far better than 0.1 % for `M =
    50 m`. The rigid tip has no length, its rotary inertia is negligible; the mesh error is below 0.3 % with 20 elements."""
    L, b, h = 100., 5., 2.
    mod = cantilever(ShellQEPH)
    tip = np.nonzero(mod.X0[:, 0] == L)[0]
    ms = RHO * L * b * h
    M = 50. * ms
    add = np.zeros(mod.nn)
    add[tip[1]] = M
    mod.added_mass = add
    sl = np.delete(tip, 1)
    mod.rigid = [RigidBody(tip[1], sl) if kind == 'rigid' else RBE2(tip[1], sl)]
    m = lowest_modes(CrashSolver(mod), 1)
    ref = math.sqrt(3 * E * b * h ** 3 / 12 / (L ** 3 * (M + 33. / 140. * ms))) / (2 * np.pi)
    assert m.frequency[0] == pytest.approx(ref, rel=5e-3)


def test_tied_strip():
    r"""Two strips joined by a TYPE2 tie against one continuous strip.

    The nodes of the second strip lie on the last row of elements of the first one, in the middle of the elements. The
    overlap of half an element makes the pair stiffer and heavier there: the first two frequencies agree to 3 %."""
    L, b, h = 100., 5., 2.
    one = lowest_modes(CrashSolver(cantilever(ShellQEPH)), 2)
    X1, c1 = grid(11, 2, 55., b)
    X2, c2 = grid(10, 2, 50., b, x0=52.5, n0=len(X1))
    X2[:, 0] = np.where(X2[:, 0] < 53., 52.5, 50. + (X2[:, 0] - 52.5))
    X = np.concatenate((X1, X2))
    mod = shell_model(X, [ShellQEPH(np.concatenate((c1, c2)), h, ElasticPlaneStress(E, 0., RHO))],
                      [Prescribed(np.nonzero(X[:, 0] == 0)[0], DOF6)])
    sec = len(X1) + np.nonzero(X2[:, 0] == 52.5)[0]
    mod.rigid = [TiedType2(sec, c1[-2:], dsearch=1.)]
    two = lowest_modes(CrashSolver(mod), 2)
    assert np.allclose(two.frequency, one.frequency, rtol=3e-2)


# ------------------------------------------------------------------------------------- the state
def _ply(X, c):
    crit = HashinCriterion(2200., 1200., 60., 150., 80., 75.)
    m = PlyDamage(135e3, 9e3, 0.3, 5e3, 1.6e-9, crit, (12., 10., 0.6, 1.2))
    return ShellQEPH(c, 1., LayeredSection([Ply(0.25, a, m) for a in (0., 90., 90., 0.)]))


def _metal(X, c):
    return Shell4(c, 1., J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(200., 300., 0.5, c=0.02, eps_dot0=1.)))


STATE = {'plies': (_ply, False, 60.), 'plies, compiled': (_ply, True, 60.), 'metal': (_metal, False, 30.),
         'metal, compiled': (_metal, True, 30.)}


def _loaded(case):
    f, fused, p = STATE[case]
    X, c = grid(4, 3, 20., 15.)
    mod = shell_model(X, [f(X, c)], [Prescribed(np.nonzero(X[:, 0] == 0)[0], DOF6)])
    tip = np.nonzero(X[:, 0] == 20.)[0]
    mod.loads = [Load(tip, 2, p), Load(tip, 0, 20. * p)]
    if fused and not fuse_model(mod):
        pytest.skip('no compiled blocks')
    return CrashSolver(mod)


def _arrays(s):
    out = {k: v.clone() for k, v in s.__dict__.items() if isinstance(v, torch.Tensor)}
    for b in s.model.blocks:
        out.update({'b.' + k: v.clone() for k, v in b.__dict__.items() if isinstance(v, torch.Tensor)})
    out['E'] = torch.tensor([s.E[k] for k in sorted(s.E)])
    return out


@pytest.mark.parametrize('case', sorted(STATE))
def test_run_afterwards_is_bitwise_the_same(case):
    r"""Modes at the start and in the middle of a run change no bit of the state nor of the rest of the run.

    The load is sudden and large, so plies are damaged and the metal yields (checked): the history variables, thickness,
    energies and the internal buffers of the compiled blocks all matter."""
    a, b = _loaded(case), _loaded(case)
    lowest_modes(b, 2)
    for i in range(3):
        for _ in range(60):
            a.step(), b.step()
        before = _arrays(b)
        try:
            lowest_modes(b, 2)
        except (ValueError, NotImplementedError):                    # a damaged state may be refused, not changed
            pass
        after, ref = _arrays(b), _arrays(a)
        assert before.keys() == after.keys()
        for k in before:
            assert torch.equal(torch.nan_to_num(before[k]), torch.nan_to_num(after[k])), k
        for k in ref:
            assert torch.equal(torch.nan_to_num(ref[k]), torch.nan_to_num(after[k])), k
    assert a.E['ALLDMD' if 'plies' in case else 'ALLPD'] > 1e-2 * a.E['ALLIE']


def test_solid_run_is_bitwise_the_same():
    r"""The same for a plastic solid block with a stiffness hourglass control and bulk viscosity"""
    def make():
        X = np.array([[x, y, z] for x in (0, 1, 2) for y in (0, 1) for z in (0, 1)], float)
        n = lambda i, j, k: 4 * i + 2 * j + k
        c = [[n(i, 0, 0), n(i + 1, 0, 0), n(i + 1, 1, 0), n(i, 1, 0), n(i, 0, 1), n(i + 1, 0, 1), n(i + 1, 1, 1), n(i, 1, 1)]
             for i in range(2)]
        mat = J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(200., 300., 0.5))
        mod = CrashModel(X0=X, blocks=[Hex8R(c, mat, hourglass='physical')], T=1., loads=[Load(np.arange(8, 12), 2, 40.)],
                         prescribed=[Prescribed(np.arange(4), (0, 1, 2))])
        return CrashSolver(mod)
    a, b = make(), make()
    for i in range(3):
        for _ in range(60):
            a.step(), b.step()
        try:
            lowest_modes(b, 2)
        except NotImplementedError:                                 # at a yielding point the forces are not smooth
            assert b.E['ALLPD'] > 0.
        x, y = _arrays(a), _arrays(b)
        for k in x:
            assert torch.equal(torch.nan_to_num(x[k]), torch.nan_to_num(y[k])), k
    assert a.E['ALLPD'] > 0.


def test_matrix_and_products():
    r"""The product is linear and symmetric to the accuracy of the finite differences, and it restores the solver"""
    s = CrashSolver(cantilever(Shell4, n=4))
    d = dict(s.__dict__)
    g = torch.Generator().manual_seed(3)
    x, y = (torch.rand(s.nn, 6, generator=g, dtype=torch.float64) for _ in range(2))
    with TangentProduct(s) as P:
        kx, ky = P.product(x), P.product(y)
        assert float((y * kx).sum()) == pytest.approx(float((x * ky).sum()), rel=1e-7)
        assert torch.allclose(P.product(2. * x), 2. * kx, rtol=1e-6, atol=1e-6 * float(kx.abs().max()))
        assert P.n_forces == 6
    assert all(s.__dict__[k] is v for k, v in d.items())


# ------------------------------------------------------------------------------------- refusals
def test_refusals_and_notes():
    r"""What is not supported stops with a message, what is left out is named"""
    mod = cantilever(ShellQEPH, n=4)
    tip = np.nonzero(mod.X0[:, 0] >= 75.)[0]
    k = mod.nn
    mod.X0 = np.concatenate((mod.X0, [[100., 2.5, 5.]]))
    mod.rot = np.ones(k + 1, bool)
    mod.added_mass = np.r_[np.zeros(k), 1e-6]
    mod.rigid = [RBE3(k, [(1., tip)])]
    sv = CrashSolver(mod)
    assert lowest_modes(sv, 1).frequency[0] > 0.                      # RBE3: tests/test_modes_joints.py
    hook = type('Hook', (), dict(setup=lambda self, s: None))()
    sv.model.walls = list(sv.model.walls) + [hook]
    with pytest.raises(NotImplementedError, match='the hook Hook .* Compute the modes of a solver without it'):
        lowest_modes(sv, 1)
    X = np.array([[x, y, z] for x in (0, 1, 2, 3) for y in (0, 1) for z in (0, 1)], float)
    n = lambda i, j, k: 4 * i + 2 * j + k
    c = [[n(i, 0, 0), n(i + 1, 0, 0), n(i + 1, 1, 0), n(i, 1, 0), n(i, 0, 1), n(i + 1, 0, 1), n(i + 1, 1, 1), n(i, 1, 1)]
         for i in range(3)]
    s = CrashSolver(CrashModel(X0=X, blocks=[Hex8R(c, ElasticSolid(E, NU, RHO), hourglass='viscous')], T=1.,
                               prescribed=[Prescribed(np.arange(4), (0,)), Prescribed([0], (0, 1, 2)), Prescribed([2], (2,))]))
    m = lowest_modes(s, 1)                                            # the viscous control gives no stiffness
    assert m.n_zero > 0
    with pytest.raises(ValueError, match='n must'):
        lowest_modes(s, 0)
    from crashproof.explicit.agent_output import AgentOutput
    from crashproof.explicit.distributed import _View
    v = object.__new__(_View)                                         # what a distributed run gives to its output
    v.model = None
    with pytest.raises(NotImplementedError, match='decomposed'):
        lowest_modes(v, 1)
    for k in ('strength', 'quasi_static'):
        with pytest.raises(NotImplementedError, match='distributed'):
            AgentOutput(v, 'none', **{k: True})
    s = CrashSolver(cantilever(ShellQEPH, n=4, dt_min_target=1e-6))
    m = lowest_modes(s, 1)
    assert any('mass scaling' in t for t in m.notes)
    assert 'shapes' not in m.as_dict()
