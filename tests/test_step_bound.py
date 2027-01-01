r"""Closer bound of the time step (dt_bound = 'element', crashproof/explicit/step_bound.py): against the eigenvalues of single elements and
of small meshes, stiffness and damping matrices taken from the forces of the blocks themselves"""
import math
import copy
import types

import numpy as np
import pytest
import torch

from crashproof.explicit.composite import LayeredSection, OrthotropicPlaneStress, Ply
from crashproof.explicit.fused_solid import fuse_solids
from crashproof.explicit.hex8r import ElasticSolid, Hex8R
from crashproof.explicit.plane_stress import ElasticPlaneStress, JohnsonCookHardening
from crashproof.explicit.shell3 import Shell3
from crashproof.explicit.shell4 import Shell4, ShellQEPH
from crashproof.explicit.shell4fi import Shell4FI
from crashproof.explicit.solid_materials import J2JohnsonCookSolid
from crashproof.explicit.step_bound import one_point, set_step_bound, settle_bounds, step, trace_norm
from crashproof.explicit.tetpenta import Penta6, Tet4, Tet10M, box_mesh

RHO = 2.7e-6
HEX = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
SOLIDS = {'hex-viscous': (Hex8R, {}), 'hex-stiffness': (Hex8R, dict(hourglass='stiffness')), 'hex-physical': (Hex8R, dict(hourglass='physical')),
          'hex-stiff20': (Hex8R, dict(hourglass='stiffness', hs=1.)), 'hex-none': (Hex8R, dict(hourglass='none')),
          'tet4': (Tet4, {}), 'tet4-nodal': (Tet4, dict(pressure='nodal')), 'tet10': (Tet10M, {}), 'tet10-mean': (Tet10M, dict(volumetric='mean')),
          'penta6': (Penta6, {}), **{'hex-' + k: (Hex8R, dict(hourglass=k, stress_update='jaumann')) for k in ('abaqus', 'abaqus_stiffness', 'enhanced')}}


def cells(cls, n, seed=0, size=5., flat=1.):
    r"""n separate distorted elements, up to edges folded nearly flat"""
    rng = np.random.default_rng(seed)
    base = HEX if cls is Hex8R else (lambda q: q[0][q[1][0]])(box_mesh(1, 1, 1, kind={Tet4: 'tet4', Tet10M: 'tet10', Penta6: 'penta6'}[cls]))
    x = base[None] * np.exp(flat * rng.uniform(-1.5, 1.5, (n, 1, 3)))
    amp = np.linspace(0., .1 if cls is Tet10M else .35, n)[:, None, None]
    x = x + amp * x.std(1, keepdims=True) * rng.standard_normal(x.shape)
    F = np.eye(3) + .3 * flat * rng.standard_normal((n, 3, 3))
    F[np.linalg.det(F) < .1] = np.eye(3)
    return size * np.einsum('eij,eaj->eai', F, x)


def solver(X):
    X = torch.as_tensor(X.reshape(-1, 3))
    z = lambda: torch.zeros_like(X)
    return types.SimpleNamespace(dev=torch.device('cpu'), dtype=torch.float64, nn=len(X), X0=X, u=z(), v=z(), w=z(), fint=z(), mint=z(),
                                 _setup_order=0)


def good(cls, x):
    r"""The elements of x with positive volumes"""
    b = cls(np.arange(x[..., 0].size).reshape(len(x), -1), ElasticSolid(1., .3, 1.))
    X = torch.as_tensor(x)
    if cls is Hex8R:
        b.dev, b.dtype = X.device, X.dtype
        s = solver(x)
        try:
            b.setup(s)
            return x
        except ValueError as e:
            bad = [int(k) for k in str(e).split('[')[1].split(']')[0].split(',')]
            return good(cls, np.delete(x, bad, 0))
    b._tables(X.device, X.dtype)
    return x[b._geom(X)['ok'].numpy()]


def matrices(make, X, conn, h=1e-7):
    r"""Block, its solver, and per element (or for the mesh) K and C, M^-1/2 on both sides: columns of the forces of one increment of 1 and of
    very small length for unit velocities of one node direction in all elements"""
    nen = conn.shape[1]
    s, b = solver(X), make(conn)
    b.setup(s)
    m, _ = b.masses(torch.ones(len(conn), dtype=torch.float64))
    c = torch.as_tensor(conn)
    f = []
    for dt in (1e-3, 2e-3):                              # f = C v + dt K v for a start without stress
        rows = []
        for a in range(nen):
            for i in range(3):
                t, q = solver(X), make(conn)
                q.setup(t)
                t.v[c[:, a], i] = h
                t.u = dt * t.v
                q.forces(t, dt)
                rows.append(t.fint[c].reshape(len(conn), -1) / h)
        f.append(torch.stack(rows, 2))
    K, C = (f[1] - f[0]) / 1e-3, 2. * f[0] - f[1]
    r = m[c].repeat_interleave(3, 1).rsqrt()
    K, C = (q * r[:, :, None] * r[:, None] for q in (K, C))
    return s, b, .5 * (K + K.transpose(1, 2)), .5 * (C + C.transpose(1, 2))


def critical(K, C):
    r"""Largest dt with dt^2 K / 4 + dt C / 2 <= 1, by bisection"""
    top = lambda t: torch.linalg.eigvalsh(t[:, None, None] ** 2 / 4. * K + t[:, None, None] / 2. * C)[:, -1]
    hi = 2. / torch.linalg.eigvalsh(K)[:, -1].sqrt()
    lo = 0. * hi
    for _ in range(45):
        mid = .5 * (lo + hi)
        ok = top(mid) <= 1.
        lo, hi = torch.where(ok, mid, lo), torch.where(ok, hi, mid)
    return lo


def bounded(cls, conn, nu=.3, bound='element', **k):
    b = cls(conn, ElasticSolid(70., nu, RHO), **k)
    b.dt_bound = bound
    return b


@pytest.mark.parametrize('nu', (0., .3, .49))
@pytest.mark.parametrize('case', SOLIDS)
def test_single_elements(case, nu):
    r"""The step is never above that of the element with its bulk viscosity and hourglass control, and close to it for good shapes"""
    cls, k = SOLIDS[case]
    x = good(cls, cells(cls, 60, 1))
    conn = np.arange(x[..., 0].size).reshape(len(x), -1)
    s, b, K, C = matrices(lambda c: bounded(cls, c, nu, **k), x, conn)
    r = b.stable_dt() / critical(K, C)
    assert float(r.max()) < 1. + 1e-6
    good_shape = float(r[0])                             # the first one is not distorted
    assert good_shape > (.93 if cls in (Tet10M, Penta6) else .97)
    assert float(r.min()) > .6


@pytest.mark.parametrize('case', SOLIDS)
def test_small_random_meshes(case):
    r"""The smallest step of the elements is below that of the mesh"""
    cls, k = SOLIDS[case]
    n = 2
    if cls is Hex8R:
        g = np.stack(np.meshgrid(*[np.arange(n + 1.)] * 3, indexing='ij'), 3).reshape(-1, 3)
        i = np.array([(a * 3 + b) * 3 + c for a in range(n) for b in range(n) for c in range(n)])
        conn = i[:, None] + np.array([0, 9, 12, 3, 1, 10, 13, 4])
    else:
        g, conn = box_mesh(n, n, n, (2., 2., 2.), kind={Tet4: 'tet4', Tet10M: 'tet10', Penta6: 'penta6'}[cls])
    X = g * (1., 1.5, .7) + (.03 if cls is Tet10M else .1) * np.random.default_rng(3).standard_normal(g.shape)
    s, dt, nn = solver(X), 1e-3, len(X)
    b = bounded(cls, conn, **k)
    b.setup(s)
    m = b.masses(torch.ones(len(conn), dtype=torch.float64))[0].repeat_interleave(3)
    f = []
    for dt in (1e-3, 2e-3):
        A = torch.zeros(3 * nn, 3 * nn, dtype=torch.float64)
        for j in range(3 * nn):
            t, q = solver(X), bounded(cls, conn, **k)
            q.setup(t)
            t.v.view(-1)[j] = 1e-7
            t.u = dt * t.v
            q.forces(t, dt)
            A[:, j] = t.fint.view(-1) / 1e-7
        f.append(A * m.rsqrt()[:, None] * m.rsqrt())
    K, C = (f[1] - f[0]) / 1e-3, 2. * f[0] - f[1]
    t = critical(.5 * (K + K.T)[None], .5 * (C + C.T)[None])
    assert float(b.stable_dt().min()) <= float(t) * (1. + 1e-6)


def test_eigenvalue_bounds():
    rng = np.random.default_rng(0)
    A = torch.as_tensor(rng.standard_normal((200, 3, 4)) * np.exp(2. * rng.standard_normal((200, 3, 1))))
    G = A @ A.transpose(1, 2)
    g = torch.linalg.eigvalsh(G)
    for lam, mu in ((0., 1.), (1.5, 1.), (300., 1.)):
        H = lam * g.sqrt()[:, :, None] * g.sqrt()[:, None] + 2. * mu * torch.diag_embed(g)
        x = one_point(G, lam, mu) / torch.linalg.eigvalsh(H)[:, -1]
        assert 1. - 1e-9 < float(x.min()) and float(x.max()) < 1.002             # never below
    x = trace_norm(G) / g[:, -1]
    assert 1. - 1e-12 < float(x.min()) and float(x.max()) <= 3. ** .125
    w2, be = torch.tensor([4.]).double(), torch.tensor([.24]).double()
    assert float(step(w2, be)) == pytest.approx(math.sqrt(1. + .06 ** 2) - .06)


STATE = {'hex-viscous': (Hex8R, {}), 'hex-stiffness': (Hex8R, dict(hourglass='stiffness', stress_update='jaumann', hg_plastic='elastic')),
         'hex-physical': (Hex8R, dict(hourglass='physical')), 'tet4': (Tet4, {}), 'tet4-nodal': (Tet4, dict(pressure='nodal')), 'tet10': (Tet10M, {}),
         'penta6': (Penta6, {}), **{k: SOLIDS[k] for k in ('hex-abaqus', 'hex-abaqus_stiffness', 'hex-enhanced')}}


@pytest.mark.parametrize('law', ('radioss', 'hypo', 'elastic'))
@pytest.mark.parametrize('case', STATE)
def test_compiled_steps(case, law):
    r"""Scalar and vector loops against torch, on a flowing, compressed state, in motion"""
    cls, k = STATE[case]
    x = good(cls, cells(cls, 21, 5, flat=.3))
    conn = np.arange(x[..., 0].size).reshape(len(x), -1)
    out = {}
    for q in ('torch', 'scalar', 'base', 'avx2', 'avx512'):
        h = JohnsonCookHardening(.4, .7, .7, c=.02, eps_dot0=1e-3)
        b = cls(conn, ElasticSolid(70., .3, RHO) if law == 'elastic' else J2JohnsonCookSolid(70., .3, RHO, h, pressure=law), **k)
        b.dt_bound = 'element'
        s = solver(x)
        if q != 'torch':
            fuse_solids(types.SimpleNamespace(blocks=[b]), strict=True)
        b.setup(s)
        if q != 'torch':
            try:
                b.isa = q
            except RuntimeError:
                continue
        first = b.stable_dt()
        s.v = -40. * s.X0 + 20. * torch.as_tensor(np.random.default_rng(2).standard_normal(s.X0.shape))
        for _ in range(20):
            s.u = s.u + 1e-4 * s.v
            b.forces(s, 1e-4)
        kept = b.stable_dt_current(s).clone()
        if q not in ('torch', 'scalar'):
            b._dt_of = None
            assert torch.equal(b.stable_dt_current(s), kept)      # written with the forces or evaluated on its own
        out[q] = kept
    ref = out.pop('torch')
    assert bool((ref < first).any()) and bool(torch.isfinite(ref).any())
    for q, y in out.items():
        assert torch.equal(torch.isfinite(y), torch.isfinite(ref))
        ok = torch.isfinite(ref)
        assert float((y[ok] / ref[ok] - 1.).abs().max()) < 1e-10, q
        assert q == 'scalar' or torch.equal(y, out.get('base', y))


def section(name):
    a = {'quasi': (0, 45, -45, 90, 90, -45, 45, 0), 'cross': (0, 90, 90, 0), 'ud': (0,) * 4, 'angle': (30, -30, -30, 30)}[name]
    ply = OrthotropicPlaneStress(130., 9., .3, 5., 1.6e-6, 5., 3.5)
    return LayeredSection([Ply(.25, t, ply) for t in a])


@pytest.mark.parametrize('cls', (Shell3, Shell4, Shell4FI))
@pytest.mark.parametrize('name', ('quasi', 'cross', 'ud', 'angle'))
def test_laminates(cls, name):
    r"""Membrane, bending and shear modes of single elements at the start: the step is not above the frequency of element_frequencies"""
    from crashproof.explicit.section_shear import element_frequencies
    rng = np.random.default_rng(4)
    n = 3 if cls is Shell3 else 4
    x = np.array([[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0]], float)[None, :n] * np.exp(rng.uniform(-1, 1, (30, 1, 3)))
    x[1:, :, :2] += .4 * rng.standard_normal((29, n, 2))
    conn = np.arange(30 * n).reshape(30, n)
    b, c = (cls(conn, 2., section(name), N=8 if name == 'quasi' else 4) for _ in range(2))
    b.dt_bound = 'element'
    for q in (b, c):
        q.setup(solver(x))
    w = element_frequencies(b, torch.as_tensor(x))[0]
    assert float((b.stable_dt() * w).max()) <= 2. * (1. + 1e-9)
    if name == 'quasi':
        assert float((b.stable_dt() / c.stable_dt()).median()) > 1.05


@pytest.mark.parametrize('cls', (Shell3, Shell4, Shell4FI))
def test_laminates_with_the_whole_stiffness(cls):
    r"""The same against stiffness and damping from the forces of the blocks: hourglass control, drill and shear stiffness"""
    rng, n = np.random.default_rng(4), 3 if cls is Shell3 else 4
    x = np.array([[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0]], float)[None, :n] * np.concatenate((np.ones((1, 1, 3)), np.exp(rng.uniform(-1, 1, (24, 1, 3)))))
    x[1:, :, :2] += .3 * rng.standard_normal((24, n, 2))
    conn = np.arange(25 * n).reshape(25, n)
    c = torch.as_tensor(conn)

    def make(s):
        b = cls(conn, 2., section('quasi'), N=8)
        b.dt_bound = 'element'
        b.setup(s)
        return b
    b, f = make(solver(x)), []
    m, Ir = b.masses(torch.ones(25, dtype=torch.float64))
    for dt in (1e-3, 2e-3):
        col = []
        for a in range(n):
            for i in range(6):
                s = solver(x)
                q = make(s)
                (s.v if i < 3 else s.w)[c[:, a], i % 3] = 1e-8
                s.u = dt * s.v
                q.forces(s, dt)
                col.append(torch.cat((s.fint[c], s.mint[c]), 2).reshape(25, -1) / 1e-8)
        f.append(torch.stack(col, 2))
    r = torch.cat((m[c][:, :, None].expand(-1, -1, 3), Ir[c][:, :, None].expand(-1, -1, 3)), 2).reshape(25, -1).rsqrt()
    K, C = ((q + q.transpose(1, 2)) / 2. * r[:, :, None] * r[:, None] for q in ((f[1] - f[0]) / 1e-3, 2. * f[0] - f[1]))
    x = b.stable_dt() / critical(K, C)
    assert float(x[0]) > .95 and float(x.max()) < 1. + 1e-4


def test_contact_adds_to_the_elements():
    r"""A mass on an element and a penalty spring, each at its own limit: the smaller step is unstable, that of the sum is not"""
    k, m = 3., 2.
    de = dc = 2. / math.sqrt(k / m)
    def largest(dt):
        u, v, top = 1e-3, 0., 0.
        for _ in range(400):
            v -= dt * 2. * k / m * u
            u += dt * v
            top = max(top, abs(u))
        return top
    from crashproof.explicit.solver import CrashSolver
    s = types.SimpleNamespace(_sum_dt=True)
    d = CrashSolver._join_dt(s, de, dc)
    assert d == pytest.approx(de / math.sqrt(2.)) and largest(.9 * d) < .01 and largest(.9 * min(de, dc)) > 1e6
    t = lambda x: torch.tensor(x, dtype=torch.float64)
    for a, b in ((de, 5.), (de, math.inf), (math.inf, dc), (math.inf, math.inf), (de, 0.)):
        assert float(CrashSolver._join_dt(s, t(a), t(b))) == pytest.approx(CrashSolver._join_dt(s, a, b))
    s._sum_dt = False
    assert CrashSolver._join_dt(s, de, 5.) == min(de, 5.)


def test_settings():
    conn = np.arange(4)[None]
    h = types.SimpleNamespace(blocks=[Tet4(conn, ElasticSolid(1., .3, 1.)), Shell4(conn, 1., section('ud'), N=4), Shell4(conn, 1., ElasticPlaneStress(1., .3, 1.))])
    assert set_step_bound(h) == 2 and [b.dt_bound for b in h.blocks] == ['element', 'element', 'standard']
    with pytest.raises(ValueError, match='one material'):
        set_step_bound(h, blocks=h.blocks[2:])
    q = types.SimpleNamespace(blocks=[ShellQEPH(conn, 1., section('ud'), N=4)])
    with pytest.warns(UserWarning, match='ShellQEPH'):
        assert set_step_bound(q) == 0
    with pytest.raises(ValueError, match='bound must be'):
        set_step_bound(h, 'exact')
    assert set_step_bound(h, 'standard') == 3 and h.blocks[0].dt_bound == 'standard'


def test_material_with_a_failure_model():
    r"""The wrapped material counts: the same step as without the failure model (the wrapper was asked for an attribute that it does not have)"""
    from crashproof.explicit.failure import FailureMaterial, JohnsonCookFailure
    mat = lambda: J2JohnsonCookSolid(70., .3, RHO, JohnsonCookHardening(.2, .3, .4))
    X = np.array([[0., 0, 0], [5, 0, 0], [0, 4, 0], [0, 0, 6]])
    dt = []
    for m in (mat(), FailureMaterial(mat(), [JohnsonCookFailure(0.02, ifail_so=1)])):
        b = Tet4(np.arange(4)[None], m)
        assert set_step_bound(types.SimpleNamespace(blocks=[b])) == 1
        b.setup(solver(X))
        dt.append(float(b.stable_dt()[0]))
    assert dt[0] == dt[1] > 0.


def tetrahedra(contact=True, law=None, v=-20., **k):
    r"""A cube of Tet10M that falls on another one"""
    from crashproof.explicit.contact import Surface, Type25
    from crashproof.explicit.model import CrashModel, Prescribed
    X, c = box_mesh(2, 2, 2, (10.,) * 3, kind='tet10')
    n = len(X)
    f = lambda z: np.array([np.r_[q, q[-1]] for e in c for q in (e[[0, 2, 1]], e[[0, 1, 3]], e[[1, 2, 3]], e[[0, 3, 2]]) if np.allclose(X[q, 2], z)])
    law = law or (lambda: J2JohnsonCookSolid(70., .3, RHO, JohnsonCookHardening(.2, .3, .4)))
    v0 = np.zeros((2 * n, 3))
    v0[n:, 2] = v
    return CrashModel(np.vstack((X, X + (1., 2., 10.2))), blocks=[Tet10M(c, law()), Tet10M(c + n, law())], T=.03, v0=v0, dt_factor=.9,
                      contacts=[Type25(Surface(f(10.), kseg=300.), Surface(f(0.) + n, kseg=300.), fric=.2)] if contact else [],
                      prescribed=[Prescribed(np.flatnonzero(X[:, 2] < 1e-6), (0, 1, 2))], **k)


def test_default_of_the_ten_node_tetrahedron():
    r"""The closer bound where it is one, the standard step elsewhere; the choice of the user stays"""
    from crashproof.explicit.cohesive import Cohesive8
    from crashproof.explicit.hyperelastic import neo_hooke
    from crashproof.explicit.solver import CrashSolver
    m = tetrahedra()
    assert m.blocks[0].dt_bound == 'auto'
    CrashSolver(m)
    assert [b.dt_bound for b in m.blocks] == ['element', 'element']
    m.dt_nodal = True                                         # the same model again with another setting
    settle_bounds(m)
    assert m.blocks[0].dt_bound == 'standard'
    m.dt_nodal = None
    settle_bounds(m)
    assert m.blocks[0].dt_bound == 'element'
    set_step_bound(m, 'standard')
    settle_bounds(m)
    assert m.blocks[0].dt_bound == 'standard'
    m = tetrahedra(law=lambda: neo_hooke(.5, .2, RHO))
    settle_bounds(m)
    assert m.blocks[0].dt_bound == 'standard'
    m = tetrahedra()
    m.blocks.append(Cohesive8.__new__(Cohesive8))
    settle_bounds(m)
    assert m.blocks[0].dt_bound == 'standard'


@pytest.mark.parametrize('fuse,mode', ((False, 'host'), (True, 'host'), (True, 'device')))
def test_batch_with_contact(fuse, mode):
    r"""Two designs in one batch take the increments and the motion of their own runs, with the stiffness of the contacts added to that of the elements"""
    from crashproof.explicit.batch_models import BatchSolver
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.solver import CrashSolver

    def new():
        ms = [tetrahedra(v=v) for v in ((-20., -20.) if mode == 'host' else (-20., -35.))]
        for m in ms if fuse else ():
            fuse_solids(m)
            fuse_contacts(m)
        return ms
    k = dict(device_time=mode == 'device')
    s = BatchSolver(new(), **k)
    s.run()
    for d, m in enumerate(new()):
        o = CrashSolver(m, **k)
        o.run()
        q = s.views[d]
        assert o.E['ALLCT'] > 0. and m.blocks[0].dt_bound == 'element'
        torch.testing.assert_close(q.u, o.u, rtol=1e-9, atol=1e-12)


def test_batch_keeps_the_choice_of_its_designs():
    r"""A beam, which a batch evaluates on its own, does not take the closer bound from the tetrahedra; with mass scaling they got other masses than alone"""
    from crashproof.explicit.batch_models import BatchSolver
    from crashproof.explicit.beam import Beam
    from crashproof.explicit.solver import CrashSolver

    def new():
        m = tetrahedra(v=-20.)
        m.blocks.append(Beam(np.array([[0, 1]]), 2., 1., 1., 2., 70., .3, RHO))
        m.rot = np.ones(len(m.X0), bool)
        m.dt_min_target = 3. * CrashSolver(copy.deepcopy(m)).dt
        return m
    o, s = CrashSolver(new()), BatchSolver([new(), new()])
    assert {b.dt_bound for m in (o.model, s.model) for b in m.blocks if isinstance(b, Tet10M)} == {'element'}
    assert torch.equal(s.mass[:o.nn], o.mass) and torch.equal(s.mass[o.nn:], o.mass)
