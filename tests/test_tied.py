"""Kinematic tied interface (:mod:`crashproof.explicit.tied`, OpenRadioss /INTER/TYPE2) in the
central-difference solver.

- projection at time 0: parametric coordinates of points on a flat parallelogram and a triangle
  recovered to round-off, offset points, closest-segment choice, search distance and ``Ignore``;
- mass transfer: total mass and the main-node increments ``H2 m_s`` (clipped coordinates);
- static pull: a force and a moment on an offset secondary node over a clamped main segment give
  main-node reactions ``-H_j f`` and ``-H_j (m + d x f)``;
- rigid motion: two shell plates joined by the tie in free uniform translation (secondary nodes
  follow exactly, no strain); main nodes of a quadrilateral and a triangle in prescribed rigid
  rotation (0.48 turn in 100 increments): offset secondary nodes on the rigid motion to round-off;
- conservation: the free lap joint with smooth initial velocities keeps its linear momentum to
  round-off; its energy error decreases with the square of the increment (as without the tie);
- ``Spotflag`` 4: the secondary rotation stays free (own inertia), no moment reaches the main nodes;
- several ties with common main nodes: motion, momentum and reactions as with one tie;
- prescribed secondary nodes and nodes tied twice raise ``ValueError``.
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.model import CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import ElasticPlaneStress  # noqa: E402
from crashproof.explicit.shell4 import Shell4  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.tied import TiedType2, TieRupture, project_nodes, shape4  # noqa: E402

MAT = ElasticPlaneStress(210., 0.3, 7.85e-6)


class PointMasses:
    """Lumped masses and rotary inertias at all nodes, no forces, a fixed element time step"""

    def __init__(self, m, Ir, dt_elem=1e-3):
        self.m, self.Ir, self.dt_elem = np.asarray(m, float), np.asarray(Ir, float), dt_elem

    def setup(self, s):
        self.eint = torch.zeros(1, dtype=s.dtype)

    def masses(self, scale):
        return torch.as_tensor(self.m), torch.as_tensor(self.Ir)

    def stable_dt(self):
        return torch.full((1,), self.dt_elem, dtype=torch.float64)

    def forces(self, s, dt):
        pass


def grid(x0, x1, nx, y0, y1, ny, z, off):
    xs, ys = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    X = np.array([[x, y, z] for y in ys for x in xs])
    conn = np.array([[j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1,
                      (j + 1) * (nx + 1) + i] for j in range(ny) for i in range(nx)]) + off
    return X, conn


def lap_joint():
    """Plate 1 (4 x 2 shells, z = 0) and plate 2 (5 x 3 shells, z = 1) overlapping on 15 <= x <= 20"""
    X1, c1 = grid(0, 20, 4, 0, 10, 2, 0., 0)
    X2, c2 = grid(15, 35, 5, 0, 10, 3, 1., len(X1))
    X = np.vstack([X1, X2])
    sec = [len(X1) + k for k in range(len(X2)) if X2[k, 0] <= 20 + 1e-9]
    main = c1[[e for e in range(len(c1)) if X1[c1[e]][:, 0].min() >= 15 - 1e-9]]
    return X, np.vstack([c1, c2]), sec, main


def test_projection():
    """Parametric coordinates on a parallelogram and a triangle, offsets, choice and search"""
    Xn = np.array([[0, 0, 0], [4, 1, 0], [5, 4, 0], [1, 3, 0.],      # parallelogram
                   [10, 0, 0], [13, 0, 0], [10, 2, 0.]])               # triangle
    segs = np.array([[0, 1, 2, 3], [4, 5, 6, 6]])
    rng = np.random.default_rng(1)
    st = rng.uniform(-1, 1, (20, 2))
    Pq = shape4(st[:, 0], st[:, 1]) @ Xn[:4] + np.array([0, 0, 0.3])
    lam = rng.dirichlet(np.ones(3), 10)
    Pt = lam @ Xn[4:7] - np.array([0, 0, 0.2])
    iseg, H, stp, dist = project_nodes(np.vstack([Pq, Pt]), Xn, segs, 1.)
    assert (iseg[:20] == 0).all() and (iseg[20:] == 1).all()
    assert np.allclose(stp[:20], st, atol=1e-13)
    assert np.allclose(H[20:, :3], lam, atol=1e-13) and np.all(H[20:, 3] == 0)
    assert np.allclose(dist, [0.3] * 20 + [0.2] * 10, atol=1e-13)
    # a point beyond the edge: (s, t) extrapolated, distance to the edge
    iseg, H, stp, dist = project_nodes([[4.5 + 0.1, 2.5 - 0.4, 0.]], Xn, segs, 1.)
    assert iseg[0] == 0 and stp[0, 0] > 1 and dist[0] > 0
    # search distance and Ignore
    far = np.array([[2.5, 2., 3.]])
    assert project_nodes(far, Xn, segs, 1.)[0][0] == -1
    m = CrashModel(X0=np.vstack([Xn, far]), blocks=[PointMasses(np.ones(8), np.zeros(8))],
                   rigid=[TiedType2([7], segs[:1], dsearch=1.)], T=1.)
    with pytest.raises(ValueError):
        CrashSolver(m)
    m.rigid = [TiedType2([7], segs[:1], dsearch=1., ignore=1)]
    s = CrashSolver(m)
    assert len(m.rigid[0].sec) == 0 and float(s.mass.sum()) == 8.


def test_mass_transfer():
    """Total mass kept; main nodes get ``H2 m_s`` with the clipped coordinates (Iproj 1)"""
    X, conn, sec, main = lap_joint()
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[Shell4(conn, 1., MAT, N=3)],
                   rigid=[TiedType2(sec, main, t_main=1., t_sec=1.)], T=1.)
    s0 = CrashSolver(CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[Shell4(conn, 1., MAT, N=3)]))
    s = CrashSolver(m)
    tie = m.rigid[0]
    assert abs(float(s.mass.sum() - s0.mass.sum())) < 1e-15 * float(s0.mass.sum())
    assert float(s.mass[tie.sec].abs().max()) == 0. and not bool(s.ke_mask[tie.sec].any())
    dm = torch.zeros_like(s.mass)
    dm.index_add_(0, tie.seg.reshape(-1), (tie.H2 * s0.mass[tie.sec, None]).reshape(-1))
    keep = torch.ones(len(X), dtype=torch.bool)
    keep[tie.sec] = False
    assert torch.allclose(s.mass[keep], s0.mass[keep] + dm[keep], rtol=1e-14)
    # rotary inertia: own inertia + |d|^2 m_s (d = 1 mm offset), total kept
    Itot0 = float(s0.Ir.sum() + s0.mass[tie.sec].sum() * 1.0)
    assert abs(float(s.Ir.sum()) - Itot0) < 1e-12 * Itot0


def test_static_pull():
    """Force and moment on an offset secondary node: main reactions ``-H f``, ``-H (m + d x f)``"""
    Xn = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0], [0.5, 1.5, 0.4]])
    n = len(Xn)
    blk = PointMasses(np.full(n, 0.1), np.full(n, 0.01))
    f = np.array([0.3, -0.2, 0.5])
    mo = np.array([0.05, 0.02, -0.01])
    loads = [Load(np.array([4]), k, f[k]) for k in range(3)] + [Load(np.array([4]), 3 + k, mo[k]) for k in range(3)]
    tie = TiedType2([4], [[0, 1, 2, 3]], dsearch=1.)
    m = CrashModel(X0=Xn, rot=np.ones(n, bool), blocks=[blk], rigid=[tie], loads=loads, T=0.01,
                   prescribed=[Prescribed(np.arange(4), (0, 1, 2, 3, 4, 5))])
    s = CrashSolver(m)
    s.run()
    H = shape4(-0.5, 0.5)
    d = np.array([0, 0, 0.4])
    assert np.allclose(s.u.numpy(), 0., atol=1e-15)
    assert np.allclose(s.rf[:4].numpy(), -H[:, None] * f, rtol=1e-12, atol=1e-15)
    assert np.allclose(s.rm[:4].numpy(), -H[:, None] * (mo + np.cross(d, f)), rtol=1e-12, atol=1e-15)
    assert np.allclose(tie.force, f, rtol=1e-12)


def _free_lap(v0=None, w0=None, T=0.05, spotflag=0):
    X, conn, sec, main = lap_joint()
    tie = TiedType2(sec, main, t_main=1., t_sec=1., spotflag=spotflag)
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[Shell4(conn, 1., MAT, N=3)],
                   rigid=[tie], v0=v0, w0=w0, T=T)
    return m, tie


def test_rigid_translation():
    """Uniform translation: secondary nodes move exactly with the main surface, no strain"""
    X, _, sec, _ = lap_joint()
    v = np.array([1.0, -0.5, 2.0])
    m, tie = _free_lap(v0=np.tile(v, (len(X), 1)))
    s = CrashSolver(m)
    s.run()
    assert np.allclose(s.u.numpy(), v * s.t, rtol=1e-13, atol=1e-16)
    assert abs(s.E['ALLIE']) < 1e-20


class _RotAmp:
    """Displacement of a node under the rigid rotation ``om t`` about z through ``c``"""

    def __init__(self, X, c, om, k):
        self.X, self.c, self.om, self.k = X, c, om, k

    def __call__(self, t):
        th = self.om * t
        R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
        return float((self.c + R @ (self.X - self.c) - self.X)[self.k])


def test_rigid_spin():
    """Main nodes in prescribed rigid rotation: an offset secondary node follows it to round-off"""
    Xn = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0], [0.5, 1.5, 0.4],
                   [3, 1, 0], [3, 1, 0.]])
    segs = [[0, 1, 2, 3], [1, 5, 2, 2]]
    sec = [4, 6]
    Xn[6] = [2.3, 1.1, -0.3]                  # over the triangle, below its plane
    n = len(Xn)
    c, om = np.array([1., -0.5, 0.]), 3.
    pres = [Prescribed(np.array([j]), (k,), 'displacement', 1., _RotAmp(Xn[j], c, om, k))
            for j in (0, 1, 2, 3, 5) for k in range(3)]
    pres.append(Prescribed(np.array([0, 1, 2, 3, 5]), (5,), 'displacement', 1., lambda t: om * t))
    tie = TiedType2(sec, segs, dsearch=1.)
    m = CrashModel(X0=Xn, rot=np.ones(n, bool), blocks=[PointMasses(np.full(n, 0.1), np.full(n, 0.01), 1e-2)],
                   rigid=[tie], prescribed=pres, T=1.)
    s = CrashSolver(m)
    s.run()
    R = np.array([[np.cos(om), -np.sin(om), 0], [np.sin(om), np.cos(om), 0], [0, 0, 1]])
    xr = c + (Xn - c) @ R.T
    assert np.allclose(Xn + s.u.numpy(), xr, rtol=0, atol=1e-12)
    assert np.allclose(s.th[sec, 2].numpy(), om, rtol=1e-12)


def test_momentum_energy():
    """Free lap joint: momentum to round-off, energy error second order in the increment"""
    X, _, sec, _ = lap_joint()
    v0 = np.zeros_like(X)
    v0[:, 2] = np.sin(np.pi * X[:, 0] / 35.)
    v0[:, 0] = 0.3 * np.cos(np.pi * X[:, 1] / 10)
    w0 = np.zeros_like(X)
    w0[:, 1] = -np.pi / 35 * np.cos(np.pi * X[:, 0] / 35.)
    err = []
    for f in (0.8, 0.2):
        m, tie = _free_lap(v0=v0, w0=w0, T=0.05)
        m.dt_factor = f
        s = CrashSolver(m)
        s.step()
        p0 = (s.mass[:, None] * s.v).sum(0)        # half-step momentum (no external force)
        E0 = s.E['ALLKE'] + s.E['ALLIE']
        e = 0.
        while s.t < m.T * (1 - 1e-12):
            s.step()
            p = (s.mass[:, None] * s.v).sum(0)
            assert torch.allclose(p, p0, rtol=0, atol=1e-13 * float(p0.abs().max()))
            e = max(e, abs(s.E['ALLKE'] + s.E['ALLIE'] - E0) / E0)
        err.append(e)
        assert s.E['ALLIE'] > 0.1 * E0              # the joint deforms
    assert err[0] < 5e-3 and err[0] / err[1] > 8.


def test_spotflag4_free_rotation():
    """Spotflag 4: a moment on the secondary node spins it alone; main nodes get no moment"""
    Xn = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0], [0.5, 1.5, 0.4]])
    n = len(Xn)
    blk = PointMasses(np.full(n, 0.1), np.full(n, 0.01))
    tie = TiedType2([4], [[0, 1, 2, 3]], dsearch=1., spotflag=4)
    m = CrashModel(X0=Xn, rot=np.ones(n, bool), blocks=[blk], rigid=[tie], T=0.01,
                   loads=[Load(np.array([4]), 5, 0.02)],
                   prescribed=[Prescribed(np.arange(4), (0, 1, 2, 3, 4, 5))])
    s = CrashSolver(m)
    s.run()
    assert abs(float(s.th[4, 2]) - 0.5 * 0.02 / 0.01 * s.t ** 2) < 1e-12
    assert float(s.rm.abs().max()) == 0.
    assert float(s.mass[4]) == 0. and float(s.Ir[4]) == 0.01


def test_errors():
    """Prescribed secondary nodes and nodes tied twice are rejected"""
    Xn = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0], [1, 1, 0.]])
    blk = PointMasses(np.ones(5), np.zeros(5))
    m = CrashModel(X0=Xn, blocks=[blk], rigid=[TiedType2([4], [[0, 1, 2, 3]])],
                   prescribed=[Prescribed(np.array([4]), (0,))])
    with pytest.raises(ValueError):
        CrashSolver(m)
    m = CrashModel(X0=Xn, blocks=[blk], rigid=[TiedType2([4], [[0, 1, 2, 3]]),
                                               TiedType2([4], [[0, 1, 2, 3]])])
    with pytest.raises(ValueError):
        CrashSolver(m)
    with pytest.raises(NotImplementedError):
        TiedType2([4], [[0, 1, 2, 3]], spotflag=25)


# ---- chained ties ----
def _strip(ties, fused=False, presc=(), device='cpu', **kw):
    """Point masses with rotations on a strip of three quadrilaterals (nodes 0-7) and four nodes above it
    (8-11), tied by ``ties`` = lists of (secondary node, segment); loads on the tied nodes from t = 0"""
    X = np.array([[x, y, 0.] for y in (0., 1.) for x in (0., 1., 2., 3.)]
                 + [[.4, .5, .3], [1.6, .3, .2], [2.5, .6, -.4], [.7, .8, .5]])
    segs = [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6]]
    n = len(X)
    rng = np.random.default_rng(4)
    pm = PointMasses(rng.uniform(.05, .15, n), rng.uniform(.01, .03, n))
    F, M = rng.uniform(-1, 1, (4, 3)), rng.uniform(-.3, .3, (4, 3))
    loads = [Load(np.arange(8, 12), d + k, x[:, d]) for k, x in ((0, F), (3, M)) for d in range(3)]
    rigid = [TiedType2([p for p, _ in t], [segs[k] for k in sorted({k for _, k in t})], dsearch=1.,
                       name='T%d' % i, **kw) for i, t in enumerate(ties)]
    if fused:
        for r in rigid:
            r.__class__ = pytest.importorskip('crashproof.explicit.fused_tied').FusedTiedType2
    if device != 'cpu':
        pm.masses = lambda scale: (torch.as_tensor(pm.m, device=device), torch.as_tensor(pm.Ir, device=device))
    m = CrashModel(X0=X, rot=np.ones(n, bool), blocks=[pm], rigid=rigid, loads=loads, prescribed=list(presc), T=1.)
    return CrashSolver(m, device=device), F, M


ONE = [[(8, 0), (9, 1), (10, 2), (11, 0)]]
#: the same connections as ties that share main nodes: two and two; one each (the last again on the first segment)
SHARED = {'2': [[(8, 0), (11, 0)], [(9, 1), (10, 2)]], '4': [[(8, 0)], [(9, 1)], [(10, 2)], [(11, 0)]]}


@pytest.mark.parametrize('fused', [False, True])
@pytest.mark.parametrize('ties', ['2', '4'])
def test_ties_with_common_main_nodes(ties, fused):
    """Ties whose segments share nodes with rotations: the inertias and moments of all ties add up. The
    motion is that of one tie with all the secondary nodes, and the rate of the linear and angular momentum
    (lumped inertias) is the applied force and moment"""
    ref = _strip(ONE)[0]
    s, F, M = _strip(SHARED[ties], fused)
    assert float((s.Ir - ref.Ir).abs().max()) < 1e-14 * float(ref.Ir.max())
    for _ in range(50):
        ref.step()
        s.step()
        for k in ('u', 'v', 'w', 'a', 'wdot', 'mass', 'Ir'):
            x, y = getattr(s, k), getattr(ref, k)
            assert float((x - y).abs().max()) <= 1e-11 * float(y.abs().max()), k
        x = s.X0 + s.u
        ma = (s.mass[:, None] * s.a).numpy()
        assert np.allclose(ma.sum(0), F.sum(0), atol=1e-13)
        mom = np.cross(x.numpy(), ma) + (s.Ir[:, None] * s.wdot).numpy()
        assert np.allclose(mom.sum(0), (np.cross(x[8:].numpy(), F) + M).sum(0), atol=1e-12)
    assert abs(s.E['ALLKE'] - s.E['ALLWK']) < 1e-7 * s.E['ALLWK']      # measured 7e-9, second order


@pytest.mark.parametrize('fused', [False, True])
def test_ties_with_common_main_nodes_reactions(fused):
    """The same strip with all main nodes clamped: the reactions balance the forces and moments"""
    s, F, M = _strip(SHARED['4'], fused, [Prescribed(np.arange(8), tuple(range(6)))])
    for _ in range(3):
        s.step()
    X = s.X0.numpy()
    assert np.allclose(s.rf.numpy().sum(0), -F.sum(0), atol=1e-13)
    mom = np.cross(X[:8], s.rf.numpy()[:8]) + s.rm.numpy()[:8]
    assert np.allclose(mom.sum(0), -(np.cross(X[8:], F) + M).sum(0), atol=1e-13)


@pytest.mark.parametrize('fused', [False, True])
@pytest.mark.parametrize('ties', ['1', '2', '4'])
def test_first_half_step_has_the_tied_forces(ties, fused):
    """Loads on tied nodes from ``t = 0``: the momentum after the first half step is ``F dt/2``, and the
    centre of mass follows ``F t^2 / 2M``"""
    s, F, M = _strip(dict(SHARED, **{'1': ONE})[ties], fused)
    m0 = s.mass.numpy()[:, None]
    for _ in range(20):
        s.step()
        t0 = s.t - .5 * s.dt_prev                              # time of the half-step velocities
        assert np.allclose((m0 * s.v.numpy()).sum(0), F.sum(0) * t0, rtol=1e-12, atol=1e-15)
    assert np.allclose((m0 * s.u.numpy()).sum(0), .5 * F.sum(0) * s.t ** 2, rtol=1e-12, atol=1e-15)


def test_tie_with_common_main_nodes_released():
    """A tie that breaks gives its share of the inertia back and leaves that of the other tie"""
    s, F, M = _strip(SHARED['2'], rupture=TieRupture(fn_max=1e9, fs_max=1e9))
    s.step()
    a, b = s.model.rigid
    a.rupture = TieRupture(fn_max=1e-6, fs_max=1e-6)
    s.step()
    s.step()
    assert not bool(a.tied.any()) and bool(b.tied.all())
    one = _strip([SHARED['2'][1]])[0]
    assert np.allclose(s.mass, one.mass, atol=1e-15)
    q = b.mn
    d2 = float((s.Ir[q] - one.Ir[q]).abs().max())
    assert d2 < 1e-4 * float(one.Ir[q].max())              # the offsets of b turned by three increments


@pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA device')
@pytest.mark.parametrize('fused', [False, True])
def test_ties_with_common_main_nodes_cuda(fused):
    """Ties with common main nodes on CUDA against the CPU"""
    ref, s = _strip(SHARED['4'])[0], _strip(SHARED['4'], fused, device='cuda')[0]
    for _ in range(50):
        ref.step()
        s.step()
    for k in ('u', 'v', 'w', 'a', 'wdot', 'Ir'):
        x, y = getattr(s, k).cpu(), getattr(ref, k)
        assert float((x - y).abs().max()) <= 1e-11 * float(y.abs().max()), k


def _stack():
    r"""Base hexahedron (nodes 0-7), a free layer (8-11) on its top face and a node (12) on the layer"""
    q = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    X = np.vstack([q, q + [0, 0, 1.], q + [0, 0, 1.], [[.5, .5, 1.]]])
    from crashproof.explicit.hex8r import ElasticSolid, Hex8R
    return X, Hex8R(np.arange(8)[None], ElasticSolid(210000., .3, 7.85e-9))


@pytest.mark.parametrize('fused', [False, True])
@pytest.mark.parametrize('order', ['outer first', 'inner first'])
def test_chained_ties_refused(order, fused):
    r"""A node tied to nodes that are themselves tied raises ``ValueError`` with both ties named.

    Checked in both orders of the ties, with the torch and the compiled interface."""
    X, blk = _stack()
    outer = TiedType2([12], [[8, 9, 10, 11]], name='OUTER')
    inner = TiedType2(np.arange(8, 12), [[4, 5, 6, 7]], name='INNER')
    m = CrashModel(X0=X, blocks=[blk], rigid=[outer, inner] if order == 'outer first' else [inner, outer], T=1.,
                   added_mass=np.r_[np.zeros(8), np.full(5, 1e-9)])
    if fused:
        from crashproof.explicit.fused_tied import fuse_ties
        assert fuse_ties(m) == 2
    with pytest.raises(ValueError, match=r'chained ties: secondary nodes \[12\] of the tie OUTER .*nodes '
                                         r'\[8, 9, 10, 11\], which are secondary nodes of the tie INNER'):
        CrashSolver(m)


def test_tie_beside_tied_nodes_is_no_chain():
    r"""A node on the free edge of a segment whose other nodes are tied takes no part of them"""
    X, blk = _stack()
    X = np.vstack([X, [[1., 0., 1.], [1., 1., 1.]]])
    X[12] = [1., .5, 1.]
    # segment 8-13-14-11: nodes 8 and 11 tied to the base, the node 12 on the edge 13-14
    m = CrashModel(X0=X, blocks=[blk], T=1., added_mass=np.r_[np.zeros(8), np.full(7, 1e-9)],
                   rigid=[TiedType2([8, 11], [[4, 5, 6, 7]]), TiedType2([12], [[8, 13, 14, 11]])])
    CrashSolver(m)


ABQ_CHAIN = """
*Node
1, 0., 0., 0.
2, 1., 0., 0.
3, 1., 1., 0.
4, 0., 1., 0.
11, 0., 0., 0.1
12, 1., 0., 0.1
13, 1., 1., 0.1
14, 0., 1., 0.1
21, 0.1, 0.1, 0.2
22, 0.9, 0.1, 0.2
23, 0.9, 0.9, 0.2
24, 0.1, 0.9, 0.2
*Element, type=S4R, elset=A
1, 1, 2, 3, 4
*Element, type=S4R, elset=B
2, 11, 12, 13, 14
*Element, type=S4R, elset=C
3, 21, 22, 23, 24
*Elset, elset=ALL
A, B, C
*Shell Section, elset=ALL, material=STEEL
0.1, 5
*Surface, name=SA
A, SPOS
*Surface, name=SBL
B, SNEG
*Surface, name=SBU
B, SPOS
*Surface, name=SC
C, SNEG
*Material, name=STEEL
*Density
7.85e-9,
*Elastic
210000., 0.3
*Tie, name=T1, position tolerance=0.2
SBL, SA
*Tie, name=T2, position tolerance=0.2
SC, SBU
*Step, name=s, nlgeom=YES
*Dynamic, Explicit
, 1e-5
*End Step
"""


def test_chained_ties_abaqus(tmp_path):
    r"""Two chained ``*TIE`` of an Abaqus deck: the reader orders them, and the three plates move as one body

    A push on the outer plate gives all three the velocity of the impulse over the whole mass."""
    import warnings
    from crashproof.explicit.from_abaqus import AbaqusWarning, model_from_abaqus
    p = str(tmp_path / 'chain.inp')
    with open(p, 'w') as f:
        f.write(ABQ_CHAIN.strip('\n').replace('*End Step', '*Cload\nN, 1, 2.\n*End Step').replace(
            '*Shell Section', '*Nset, nset=N\n21, 22, 23, 24\n*Shell Section') + '\n')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', AbaqusWarning)
        m = model_from_abaqus(p)
    assert [t.name for t in m.rigid] == ['level 2 of tie T2', 'level 1 of tie T1']
    s = CrashSolver(m)
    s.run()
    v = float((torch.where(s.mass > 0, s.mass, torch.zeros_like(s.mass))[:, None] * s.v).sum(0)[0] / s.mass.sum())
    q = float(sum((ld.amplitude(s.t) if ld.amplitude else 1.) * ld.value * len(ld.nodes) for ld in m.loads))
    a = q / float(s.mass.sum())
    assert abs(float((s.mass[:, None] * s.a).sum(0)[0] / s.mass.sum()) / a - 1.) < 1e-9
    assert v > 0. and float((s.v[:, 0] - v).abs().max()) < 0.2 * v


# ---- ties on rigid bodies ----
def _tied_to_a_body(order='tie first', reverse=False, tie=None):
    r"""A free rigid plate (nodes 0-3, master 4, 0.4 kg) and a node (5) of 0.1 kg on it"""
    from crashproof.explicit.rigid import RigidBody
    X = np.array([[0., 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0], [1, 1, 0], [1, 1, 0.]])
    if reverse:         # the secondary node is a slave of the body, the segment is free
        X = np.vstack([X, X[:4] + [0, 0, 0.]])
        tie, sl = TiedType2([5], [[6, 7, 8, 9]], name='T'), [0, 1, 2, 3, 5]
    else:
        tie, sl = tie or TiedType2([5], [[0, 1, 2, 3]], name='T'), [0, 1, 2, 3]
    body = RigidBody(4, sl, name='PLATE')
    pen = not isinstance(tie, TiedType2)
    r = [body] if pen else [tie, body] if order == 'tie first' else [body, tie]
    return CrashModel(X0=X, blocks=[PointMasses(np.r_[np.full(4, 0.1), 0., np.full(len(X) - 5, 0.1)], np.zeros(len(X)))]
                      + ([tie] if pen else []), rigid=r, T=0.02, loads=[Load(np.array([5]), 2, 5.)])


@pytest.mark.parametrize('fused', [False, True])
@pytest.mark.parametrize('order', ['tie first', 'body first'])
def test_tie_on_a_rigid_body_refused(order, fused, monkeypatch):
    r"""Main nodes that are slaves of a rigid body: refused in both orders (without the check the force
    of the tied node is lost: the plate does not move)"""
    from crashproof.explicit import tied

    def model(**kw):
        m = _tied_to_a_body(order, **kw)
        if fused:
            from crashproof.explicit.fused_rigid import fuse_rigid
            from crashproof.explicit.fused_tied import fuse_ties
            assert fuse_ties(m) == 1 and fuse_rigid(m) == 1
        return m
    with pytest.raises(ValueError, match=r'secondary nodes \[5\] of the tie T are tied to segments with the nodes '
                                         r'\[0, 1, 2, 3\] of the rigid body PLATE; the forces of the tie would be lost'):
        CrashSolver(model())
    with pytest.raises(ValueError, match=r'secondary nodes \[5\] of the tie T are nodes of the rigid body PLATE'):
        CrashSolver(model(reverse=True))
    monkeypatch.setattr(tied, 'check_rigid_ties', lambda s: None)
    s = CrashSolver(model())
    s.run()
    assert float(s.u[:4].abs().max()) == 0.


def test_penalty_tie_on_a_rigid_body():
    r"""The penalty tie adds its forces to the nodal forces, which the body collects: the plate and the
    node move with F / (M + m), and oscillate against each other on the undamped penalty `k`: the load on
    the node (mass 0.1) and the inertia of the plate (0.4) stretch it by `0.8 F / k` in the mean and twice that at
    most, shared as 0.8 (node) and 0.2 (plate)"""
    from crashproof.explicit.tied_rupture import TiedType2Rupture
    lim = ([0., 1e3], [1e9, 1e9])
    m = _tied_to_a_body(tie=TiedType2Rupture([5], np.array([[0, 1, 2, 3]]), lim, lim, 1e6, area=1., dsearch=1.))
    s = CrashSolver(m)
    s.run()
    assert float(s.t) == pytest.approx(0.02)
    ref = 0.5 * 5. / 0.5 * s.t ** 2
    gap = 2. * 0.8 * 5. / 1e6 * (1. + 1e-2)              # 1 %: phase of the largest displacement
    assert np.allclose(s.u[:4, 2].numpy(), ref, rtol=0., atol=0.2 * gap) and abs(float(s.u[5, 2]) - ref) < 0.8 * gap
