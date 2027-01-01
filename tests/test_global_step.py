r"""Increment from the assembled solid blocks (crashproof/explicit/global_step.py): against the eigenvalues of whole small meshes, with matrices taken from
the forces of the blocks, and in runs with plastic flow, erosion and contact"""
import copy
import math
import types

import numpy as np
import pytest
import torch
from test_step_bound import HEX, RHO, SOLIDS, critical, solver

from crashproof.explicit.fused_solid import fuse_solids
from crashproof.explicit.global_step import GlobalStep, set_global_step
from crashproof.explicit.hex8r import ElasticSolid, Hex8R
from crashproof.explicit.model import CrashModel, Prescribed
from crashproof.explicit.plane_stress import JohnsonCookHardening
from crashproof.explicit.solid_materials import J2JohnsonCookSolid
from crashproof.explicit.solver import CrashSolver
from crashproof.explicit.tetpenta import Penta6, Tet4, Tet10M, box_mesh

KIND = {Hex8R: 'hex', Tet4: 'tet4', Tet10M: 'tet10', Penta6: 'penta6'}


def grid(cls, n, size=5., thin=1., shake=0.):
    r"""Box of n x n x n cells, one layer thinner; nodes moved at random"""
    if cls is Hex8R:
        k = np.arange(n + 1)
        X = np.stack(np.meshgrid(k, k, k, indexing='ij'), -1).reshape(-1, 3).astype(float)
        at = lambda c: c[..., 0] * (n + 1) ** 2 + c[..., 1] * (n + 1) + c[..., 2]
        cell = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing='ij'), -1).reshape(-1, 1, 3)
        conn = at(cell + HEX.astype(int)[None])
    else:
        X, conn = box_mesh(n, n, n, kind=KIND[cls])[:2]
        X = X * n / X.max(0)
    X = X * size
    X[:, 0] -= np.clip(X[:, 0] - size, 0., size) * (1. - thin)                 # the second layer
    X = X + shake * size * thin * np.random.default_rng(3).uniform(-1., 1., X.shape)
    return X, conn


def assembled(b, s, h=1e-6):
    r"""K and C of the mesh at the state of the block, M^-1/2 on both sides: columns of the forces of increments from that state, moduli elastic"""
    nn = s.nn
    m, _ = b.masses(torch.ones(len(b.conn), dtype=torch.float64))
    f = []
    for dt in (1e-3, 2e-3):
        cols = []
        for k in range(3 * nn):
            for sign in (1., -1.):
                t = solver(s.X0.numpy())
                q = copy.deepcopy(b)
                t.u = s.u.clone()
                t.v.view(-1)[k] = sign * h
                t.u = t.u + dt * t.v
                q.forces(t, dt)
                cols.append(t.fint.reshape(-1).clone())
        f.append(torch.stack([(p - q) / (2. * h) for p, q in zip(cols[::2], cols[1::2])], 1))
    K, C = (f[1] - f[0]) / 1e-3, 2. * f[0] - f[1]
    r = m.repeat_interleave(3).rsqrt()
    K, C = (q * r[:, None] * r[None] for q in (K, C))
    return (.5 * (K + K.T))[None], (.5 * (C + C.T))[None]


def estimator(b, s, **k):
    s.model, s.inc, b.dt_bound = types.SimpleNamespace(blocks=[b]), 0, 'element'
    return GlobalStep(s, **k)


@pytest.mark.parametrize('thin', (1., .4))
@pytest.mark.parametrize('case', SOLIDS)
def test_estimate_against_the_eigenvalues_of_the_mesh(case, thin):
    r"""Never above the critical increment of the mesh, and close to it"""
    cls, k = SOLIDS[case]
    X, conn = grid(cls, 2, thin=thin, shake=.08)
    b, s = cls(conn, ElasticSolid(70., .3, RHO), **k), solver(X)
    b.setup(s)
    exact = float(critical(*assembled(b, s))[0])
    f = estimator(b, s)
    te = b.stable_dt()
    g = f(s, [te], float(te.min()))
    print('%-14s %.1f  worst element %.3f  assembled %.3f of the critical increment' % (case, thin, float(te.min()) / exact, g / exact))
    assert g < exact * (1. + 1e-6)
    assert g > (.75 if case == 'tet4-nodal' else .9) * exact                    # nodal pressures are bounded by those of the elements


@pytest.mark.parametrize('law', ('elastic', 'plastic'))
@pytest.mark.parametrize('case', SOLIDS)
def test_compiled_parts(case, law):
    r"""Product with a random vector, drift and growth of the coefficients of the compiled blocks against torch, for every instruction set; one
    element deleted before the estimate and one after it, block of a length that no vector divides"""
    cls, k = SOLIDS[case]
    X, conn = grid(cls, 3 if cls is Hex8R else 2, shake=.05)
    conn = conn[:-1]
    mat = ElasticSolid(70., .3, RHO) if law == 'elastic' else J2JohnsonCookSolid(70., .3, RHO, JohnsonCookHardening(.2, .3, .4))
    rng = np.random.default_rng(2)
    move, vel, y = (torch.as_tensor(a * rng.uniform(-1., 1., X.shape)) for a in (.1, 30., 1.))
    out = {}
    for isa in ('torch', 'base', 'avx2', 'avx512'):
        m = types.SimpleNamespace(blocks=[cls(conn, copy.deepcopy(mat), **k)])
        if isa != 'torch':
            assert fuse_solids(m)[0] == 1
        b, s = m.blocks[0], solver(X)
        b.setup(s)
        if isa != 'torch':
            try:
                b._blk.isa = isa
            except RuntimeError:                                                # not on this processor
                continue
        f = estimator(b, s)
        s.v = vel.clone()
        b.active[1] = False
        f._estimate(s, 4e-4)
        y1 = f._times(y)
        s.u, s.v = move.clone(), 1.5 * vel
        b.active[2] = False
        out[isa] = y1, torch.tensor(f._bound(s)), torch.tensor(f.q0)
    assert set(out) >= {'torch', 'base'}
    for isa, r in out.items():
        for p, q in zip(r, out['torch']):
            assert float((p - q).abs().max()) < 1e-11 * float(q.abs().max()), isa
        assert all(torch.equal(p, q) for p, q in zip(r[:2], out['base'][:2])) or isa == 'torch'
    assert float(out['base'][1][0]) > .01 and float(out['base'][1][1]) >= 1.


@pytest.mark.parametrize('case', ('hex-viscous', 'hex-stiff20', 'hex-physical', 'tet4', 'tet10', 'penta6'))
def test_drift_bounds_a_changed_mesh(case):
    r"""Without a new estimate the increment stays below the critical one of a deformed mesh in motion"""
    cls, k = SOLIDS[case]
    X, conn = grid(cls, 2, shake=.05)
    b, s = cls(conn, ElasticSolid(70., .3, RHO), **k), solver(X)
    b.setup(s)
    f = estimator(b, s, every=10 ** 9, check=1, drift=1e9)
    first = f(s, [b.stable_dt()], 1e-4)
    rng = np.random.default_rng(5)
    for a in (.003, .01, .03):
        s.u = torch.as_tensor(a * 5. * rng.uniform(-1., 1., X.shape) + X * (-2. * a, a, 0.))
        s.inc += 1
        P = [f._parts(s, 0)]
        f.last = f._bound(s)                                                    # no extrapolation of one large jump
        g = f._step_of(*f.last)
        q = copy.deepcopy(f)                                                    # the largest eigenvalue at the present state
        q._estimate(s, first)
        fresh = q._step_of(0., 1.)
        print('%-13s moved %.3f: drift %.3f growth %.3f, increment %.3f of a new estimate' % (case, a, *f.last, g / fresh))
        assert g < fresh * 1.011 and P[0][0].shape[0] == len(conn)
        assert g < critical(*assembled(b, s))[0] * (1. + 1e-6) if cls is not Tet10M else True
    assert f.estimates == 2


def crush(cls, n=4, jc=True, fail=False, contact=False, every=None, factor=.9, fuse=False, v=5., T=.6, seed=0, **k):
    r"""Block between a fixed base and a top that moves down fast: plastic flow with large strains"""
    X, conn = grid(cls, n, shake=.05)
    mat = J2JohnsonCookSolid(70., .3, RHO, JohnsonCookHardening(.2, .3, .4)) if jc else ElasticSolid(70., .3, RHO)
    if fail:
        from crashproof.explicit.failure import FailureMaterial, JohnsonCookFailure
        mat = FailureMaterial(mat, [JohnsonCookFailure(fail, ifail_so=1)])
    z, top = X[:, 2], 1.
    zero = lambda i: Prescribed(np.where(i)[0], (0, 1, 2))
    m = CrashModel(X, blocks=[cls(conn, mat, **k)], T=T, dt_factor=factor,
                   prescribed=[zero(z < top), Prescribed(np.where(z > z.max() - top)[0], (0, 1, 2), 'velocity', (0., 0., -v))])
    if every:
        assert set_global_step(m, every=every) == 1
    if fuse:
        assert fuse_solids(m)[0] == 1
    return m


def exact(s, t):
    r"""Largest eigenvalue of `M^{-1} A(t)` at the state of the solver, iterated until nothing changes: the increment is stable up to 1"""
    f = GlobalStep(s)
    f.store(s, t)
    return f.largest(kmax=400, tol=1e-7)


def energy(s):
    return s.E['ALLKE'] + s.E['ALLIE'] + s.E['ALLCT'] - s.E['ALLWK']


RUNS = {'hex': (Hex8R, dict(v=12.)), 'hex-physical': (Hex8R, dict(hourglass='physical', v=12.)), 'hex-elastic': (Hex8R, dict(v=2., jc=False)),
        'hex-erosion': (Hex8R, dict(v=12., fail=.2)), 'tet4': (Tet4, dict(v=12.)), 'tet10': (Tet10M, dict(n=1, v=3.)), 'penta6': (Penta6, dict(v=9.))}


@pytest.mark.parametrize('fuse', (False, True))
@pytest.mark.parametrize('case', RUNS)
def test_crushed_block(case, fuse):
    r"""Every 7th increment against the converged eigenvalue of the state it starts from; the energies of the run with element steps in fewer increments"""
    cls, k = RUNS[case]
    k = dict(dict(n=3, T=.3, fuse=fuse), **k)
    E, n, top = [], [], 0.
    for every in (None, 100):
        s = CrashSolver(crush(cls, every=every, **k))
        while s.t < s.model.T * (1. - 1e-9):
            if every and s.inc % 7 == 6:
                s.next_dt()                                                     # the increment of the state at hand, which step() takes
                top = max(top, exact(s, s.dt / s.model.dt_factor))
            s.step()
        E.append((s.E['ALLIE'], energy(s)))
        n.append(s.inc)
        if 'fail' in k:
            assert not bool(s.model.blocks[0].active.all())
    g = s.global_step
    print('%-13s increments %d and %d, largest eigenvalue %.4f, internal energy %.5g and %.5g, balance %.1e and %.1e of it, %d estimates with %d products'
          % (case, *n, top, E[0][0], E[1][0], E[0][1] / E[0][0], E[1][1] / E[1][0], g.estimates, g.products))
    assert .7 < top <= 1. and n[1] < .8 * n[0]
    assert E[1][0] == pytest.approx(E[0][0], rel=5e-3) and abs(E[1][1]) < 3e-3 * E[1][0]


def impact(cls, every=None, tie=False, law='plastic', lift=15.3):
    r"""A cube that falls on a larger fixed one, contact by penalty; or a skin of shells tied to the top of the fixed one between them"""
    from crashproof.explicit.contact import Surface, Type25
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    from crashproof.explicit.shell4 import Shell4
    from crashproof.explicit.tied import TiedType2
    X1, c1 = grid(Hex8R, 3)
    X2, c2 = grid(cls, 2, size=5.)
    X2 = X2 + (2.5, 2.5, lift)
    top = lambda X, c, z, up: np.array([q for q in quads(c) if np.allclose(X[q, 2], z, atol=1e-4) and np.cross(X[q[1]] - X[q[0]], X[q[2]] - X[q[0]])[2] * up > 0.])
    X, blocks, walls = np.vstack((X1, X2)), [], []
    mat = lambda: J2JohnsonCookSolid(70., .3, RHO, JohnsonCookHardening(.2, .3, .4)) if law == 'plastic' else ElasticSolid(70., .3, RHO)
    blocks = [Hex8R(c1, mat()), cls(c2 + len(X1), mat())]
    lower = top(X, c1, 15., 1.)
    rigid = []
    if tie:
        n = np.unique(lower)
        new = -np.ones(len(X), int)
        new[n] = len(X) + np.arange(len(n))
        X = np.vstack((X, X[n]))
        skin = new[lower]
        blocks.append(Shell4(skin, .4, ElasticPlaneStress(70., .3, RHO), N=3))
        rigid.append(TiedType2(new[n], lower))
        lower = skin
    upper = top(X, c2 + len(X1), lift, -1.)
    k = 70. / (3. * .34) * 5.                                                   # bulk modulus times area^2 / volume of a brick
    v0 = np.zeros_like(X)
    v0[len(X1):len(X1) + len(X2), 2] = -20.
    m = CrashModel(X, blocks=blocks, rigid=rigid, contacts=[Type25(Surface(lower, kseg=k), Surface(upper, kseg=k), fric=.2)], v0=v0, T=.25, dt_factor=.9,
                   prescribed=[Prescribed(np.where(X[:, 2] < 1e-6)[0], (0, 1, 2))])
    if every:
        assert set_global_step(m, every=every) == 2
    return m


def quads(c):
    r"""The six faces of bricks, normals outwards (tetrahedra: not used)"""
    f = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    return np.concatenate([c[:, list(q)] for q in f])


@pytest.mark.parametrize('case', ('contact', 'contact-elastic', 'tied-skin'))
def test_impact(case):
    r"""Contact, a tied skin of shells and solids in one model: the motion of the run with element steps, and the energy balance"""
    out = []
    for every in (None, 100):
        s = CrashSolver(impact(Hex8R, every, tie=case == 'tied-skin', law='elastic' if 'elastic' in case else 'plastic'))
        e0, hit = float(.5 * (s.mass[:, None] * s.v ** 2).sum()), 0.
        off = 0.
        while s.t < s.model.T * (1. - 1e-9):
            s.step()
            hit = max(hit, s.E['ALLCT'])
            off = max(off, abs(energy(s) - e0) / e0)
        n = 64 + 27
        out.append((s.inc, off, s.v[64:n, 2].mean().item(), s.E['ALLIE'] / e0, hit / e0))
        print('%-16s %-5s increments %d, energy error %.2e, rebound %.3f, internal %.4f, contact %.2e' % (case, every, *out[-1]))
    a, b = out
    assert b[0] < .95 * a[0] and b[1] < max(2. * a[1], 5e-3) and b[4] > 1e-4
    assert b[2] == pytest.approx(a[2], abs=.4) and b[3] == pytest.approx(a[3], abs=.02)


def test_touch_in_the_first_increment():
    r"""Bodies that nearly touch at the start: no search has seen a pair yet, but the first increment is that of the elements with the contact (it gave 5 times the energy error)"""
    err = []
    for every in (None, 100):
        s = CrashSolver(impact(Hex8R, every, law='elastic', lift=15.004))
        e0 = float(.5 * (s.mass[:, None] * s.v ** 2).sum())
        s.step()
        s.step()
        assert s.E['ALLCT'] > 0.
        for _ in range(8):
            s.step()
        err.append(abs(energy(s) - e0) / e0)
    print('energy error after the first touch: %.2e with element steps, %.2e' % tuple(err))
    assert err[1] < 1.5 * err[0] + 1e-5


def test_settings_and_refusals():
    from crashproof.explicit.batch_models import why_not
    m = crush(Hex8R, n=2, every=50)
    s = CrashSolver(m)
    from crashproof.explicit.distributed import why_not as decomposed
    assert any('dt_global' in x for x in why_not([m])) and any('dt_global' in x for x in decomposed(m))
    assert s.global_step.every == 50 and not s.device_time_support()[0] and 'dt_global' in s.device_time_support()[1]
    m.dt_nodal = 'interface'
    with pytest.raises(ValueError, match='dt_global'):
        CrashSolver(m)
    with pytest.raises(ValueError, match='mass scaling'):
        set_global_step(m)
    with pytest.raises(ValueError, match='no solid block'):
        set_global_step(CrashModel(m.X0, blocks=[]))


def test_layer_without_mass_between_two_blocks():
    r"""Two blocks joined by stiff cohesive elements without mass, in free vibration at 0.99 of the increment: the energy stays, and it grows if the smaller one of
    the two steps is taken instead of that of the sum of the stiffnesses"""
    from crashproof.explicit.cohesive import BilinearTractionSeparation, Cohesive8
    X1, c1 = grid(Hex8R, 2)
    n = len(X1)
    X = np.vstack((X1, X1 + (0., 0., 10.)))
    low = np.array([[a for a in q if abs(X1[a, 2] - 10.) < 1e-9] for q in c1 if (np.abs(X1[q, 2] - 10.) < 1e-9).any()])
    top = np.array([[n + a for a in q if abs(X1[a, 2]) < 1e-9] for q in c1 if (np.abs(X1[q, 2]) < 1e-9).any()])
    grow = {}
    for what in ('sum', 'smaller'):
        layer = Cohesive8(np.hstack((low, top)), BilinearTractionSeparation(EN=16., ES=16., TN=1e9, TS=1e9, GIC=1e18, GIIC=1e18))
        rng = np.random.default_rng(1)
        m = CrashModel(X, blocks=[Hex8R(np.vstack((c1, c1 + n)), ElasticSolid(70., .3, RHO), hourglass='physical', dn=0., bulk_viscosity=(0., 0.)), layer], T=1., dt_factor=.99,
                       v0=1e-3 * rng.standard_normal(X.shape))
        assert set_global_step(m) == 1
        s = CrashSolver(m)
        assert s.global_step.massless == [1]
        if what == 'smaller':
            s.global_step.massless = []
        e0 = float(.5 * (s.mass[:, None] * s.v ** 2).sum())
        for _ in range(800):
            s.step()
            if s.E['ALLKE'] > 1e3 * e0:
                break
        grow[what] = s.E['ALLKE'] / e0
        print(what, 'increment %.3e, solids %.3e, layer %.3e, kinetic energy %.3g of the first' % (s.dt, s.global_step.now, float(layer.stable_dt_current(s).min()), grow[what]))
    assert grow['sum'] < 1.5 and grow['smaller'] > 1e3


@pytest.mark.parametrize('fuse', (False, True))
def test_restart_continues_with_the_same_increments(fuse, tmp_path):
    from crashproof.explicit.restart import load_restart, save_restart
    make = lambda: CrashSolver(crush(Tet4, n=2, v=12., every=60, fuse=fuse))
    a, b, f = make(), make(), str(tmp_path / 'state')
    for k in range(260):
        if k == 173:                                                            # between two evaluations of the drift
            save_restart(a, f)
            load_restart(b, f)
        if k >= 173:
            b.step()
        a.step()
    assert a.global_step.estimates > 3 and b.global_step.estimates == a.global_step.estimates
    assert a.t == b.t and torch.equal(a.u, b.u) and a.E['ALLIE'] == b.E['ALLIE']
