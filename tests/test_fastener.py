"""Tests of the mesh-independent fasteners :mod:`crashproof.explicit.fastener`.

Units N, mm, t, s. The comparisons with Abaqus/Explicit models are in ``verif/crash/fastener``;
these tests need no external program (the single-connector Abaqus histories are in
``tests/data/fastener_law_abaqus.csv``).

- damage laws (linear, exponential, energy, coupled criterion) against Abaqus single connectors;
- coupling weights: tributary areas, participation factors, radial weighting, at least 3 nodes;
- load distribution: resultant force and moment of the coupling forces;
- fastening points and frames on non-matching meshes, sorted and unsorted surfaces;
- rigid motion (translation and a large rotation): no connector force or moment;
- time step: conservative bound of the exact critical step of the massless connector;
- lap-shear solver run: failure, energy balance, ALLDMD, mesh independence of the response,
  three-layer fastener, run-folder output.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.fastener import FastenerLaw, Fasteners, coupling_weights  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                'verif', 'crash', 'fastener'))
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'fastener_law_abaqus.csv')


def plate(nx, ny, L, W, x0=0., y0=0., z=0., off=0):
    xs, ys = np.linspace(x0, x0 + L, nx + 1), np.linspace(y0, y0 + W, ny + 1)
    P = np.array([[x, y, z] for y in ys for x in xs])
    conn = np.array([[j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1,
                      (j + 1) * (nx + 1) + i] for j in range(ny) for i in range(nx)]) + off
    return P, conn


class _State:
    """Minimal stand-in for the solver in direct calls of ``setup`` and ``forces``"""

    def __init__(self, X0, mass=None):
        tt = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)
        self.X0 = tt(X0)
        self.u = torch.zeros_like(self.X0)
        self.v = torch.zeros_like(self.X0)
        self.nn = len(X0)
        self.dev, self.dtype = torch.device('cpu'), torch.float64
        self.fint = torch.zeros(self.nn, 3, dtype=torch.float64)
        self.mass = torch.ones(self.nn, dtype=torch.float64) if mass is None else tt(mass)
        self.model = CrashModel(np.asarray(X0, float))
        self.t = 0.


def lap(nx1=6, ny1=4, nx2=6, ny2=4, t=1., law=None, pts=((22.3, 9.1, 0.5),), **kw):
    P1, c1 = plate(nx1, ny1, 30., 20.)
    P2, c2 = plate(nx2, ny2, 30., 20., x0=15., z=t, off=len(P1))
    X = np.vstack([P1, P2])
    law = law or FastenerLaw(kn=5e4, ks=5e4, fn_max=4000., fs_max=3000., evolution='linear', du_f=0.3)
    fa = Fasteners(list(pts), [c1, c2], law, radius=3., **kw)
    return X, P1, P2, c1, c2, fa


# ------------------------------------------------------------------------------------- laws
@pytest.mark.parametrize('case', ['lin', 'expo', 'energy', 'mixlin'])
def test_law_against_abaqus_connector(case):
    """Force-displacement of the four damage laws within 0.5 % of the force at initiation of
    the Abaqus/Explicit single connectors (output every 20 increments), same failure motion"""
    from compare_law import LAWS, run_law
    a = np.genfromtxt(DATA, delimiter=',', names=True, dtype=None, encoding=None)
    a = a[a['case'] == case]
    U = np.stack([a['u1'], 0 * a['u1'], a['u3']], 1)
    law = FastenerLaw(kn=1e4, ks=1e4, **LAWS[case])
    F, E = run_law(law, U)
    Fa = a['F']
    assert np.abs(F - Fa).max() < 5e-3 * Fa.max()
    ia = np.argmax((Fa < 1e-6 * Fa.max()) & (np.arange(len(Fa)) > np.argmax(Fa)))
    ic = np.argmax((F < 1e-6 * F.max()) & (np.arange(len(F)) > np.argmax(F)))
    assert ia == ic
    assert abs(E[-1] / a['ALLDMD'][-1] - 1) < 0.02


def test_law_criterion_and_brittle():
    r"""Initiation criterion `(F_n / F_n^{max})^a + (F_s / F_s^{max})^b` against hand-computed
    values.

    With `a = 1.5` and `b = 3`, for mixed, compressive and shear forces (1e-12 relative);
    compression does not count. Without an evolution law the damage is 1 at once."""
    law = FastenerLaw(kn=1., ks=1., fn_max=2., fs_max=1., a=1.5, b=3., evolution='none')
    fe = torch.tensor([[0.6, 0.8, 1.0], [0., 0., -50.], [0.3, 0.4, 0.]], dtype=torch.float64)
    c = law.criterion(fe)
    assert math.isclose(float(c[0]), 0.5 ** 1.5 + 1., rel_tol=1e-12)
    assert float(c[1]) == 0.                  # compression does not damage
    assert math.isclose(float(c[2]), 0.5 ** 3, rel_tol=1e-12)
    d = law.damage(torch.tensor([1.]), torch.tensor([1.]), torch.tensor([1.]))
    assert float(d) == 1.


# ---------------------------------------------------------------------------------- couplings
def test_coupling_weights_areas_and_participation():
    r"""Weights of the distributing coupling on a grid of unit squares against tributary areas.

    With radius 1 the centre, edge and corner nodes get 1/4, 1/8 and 1/16 (1e-12 relative), sum 1. A
    radius of 1.2 reaches more nodes, linear weighting drops the farthest ones, and a radius below
    the node spacing still gives at least 3 nodes; for these only the number of nodes is checked."""
    P, c = plate(4, 4, 4., 4.)                # unit squares
    # radius 1: the four facets around node (2, 2) with p = 1/sqrt(2), the others p = 0
    n, w, r = coupling_weights([2., 2., 0.], c, P, radius=1.)
    assert len(n) == 9 and math.isclose(w.sum(), 1., rel_tol=1e-14)
    # tributary areas: centre node 4 x 1/4, edge nodes 2 x 1/4, corners 1/4 (of a total of 4)
    W = dict(zip(n.tolist(), w))
    assert math.isclose(W[12], 0.25, rel_tol=1e-12) and math.isclose(W[13], 0.125, rel_tol=1e-12)
    assert math.isclose(W[18], 0.0625, rel_tol=1e-12)
    # partial participation: radius 1.2 -> facets with rmin = 0 and rmax = sqrt(2): p = 1.2/sqrt(2)
    # for the four inner facets; the outer facets (rmin = 1) get p = 0.2 / (rmax - 1)
    n2, w2, _ = coupling_weights([2., 2., 0.], c, P, radius=1.2)
    assert len(n2) > 9
    # linear weighting: the farthest node gets zero weight and is dropped
    n3, w3, _ = coupling_weights([2., 2., 0.], c, P, radius=1., weighting='linear')
    assert len(n3) == 5 and 12 in n3.tolist()
    # radius below the node spacing: the facet of the point, then at least 3 nodes
    n4, w4, _ = coupling_weights([2.3, 2.6, 0.], c, P, radius=0.1, iface=10)
    assert len(n4) >= 3


def test_distribution_resultant():
    r"""The nodal forces of a coupling have the force and moment applied at the fastening point.

    Random force and moment on both sheets: resultant to 1e-12 and moment about the origin to 1e-10
    absolute."""
    X, P1, P2, c1, c2, fa = lap()
    s = _State(X)
    fa.setup(s)
    xc = s.X0[fa.cn]
    xbar = (fa.cw[..., None] * xc).sum(1)
    xF = xbar + fa.rF0
    g = torch.Generator().manual_seed(1)
    F = torch.randn(1, 3, generator=g, dtype=torch.float64)
    M = torch.randn(1, 3, generator=g, dtype=torch.float64)
    for c in (fa.ca, fa.cb):
        Fn = fa._distribute(xc, xbar, xF, c, F, M)[0]
        assert torch.allclose(Fn.sum(0), F[0], atol=1e-12)
        mom = torch.linalg.cross(xc[c][0], Fn, dim=1).sum(0)
        assert torch.allclose(mom, torch.linalg.cross(xF[c][0], F[0], dim=0) + M[0], atol=1e-10)


@pytest.mark.parametrize('sort', [True, False])
def test_fastening_points_and_frame(sort):
    r"""Fastening points on two non-matching meshes are the projections of the given point.

    Sorted surfaces give the lower sheet first and the normal +z, unsorted ones the order of the
    list and the normal -z. The coupling weights sum to 1 (1e-13)."""
    X, P1, P2, c1, c2, fa = lap(nx1=7, ny1=5, nx2=4, ny2=3, sort=sort)
    if not sort:
        fa.surfaces = fa.surfaces[::-1]
    fa.build_geometry(X)
    xf = fa.xf[0]
    if sort:
        assert np.allclose(xf, [[22.3, 9.1, 0.], [22.3, 9.1, 1.]])
        assert np.allclose(fa.E0_np[0, 2], [0, 0, 1]) and np.allclose(fa.E0_np[0, 0], [1, 0, 0])
    else:                                     # first fastening point on the first listed surface
        assert np.allclose(xf, [[22.3, 9.1, 1.], [22.3, 9.1, 0.]])
        assert np.allclose(fa.E0_np[0, 2], [0, 0, -1])
    for j in range(2):                        # fastening point = centre + offset, weights sum to 1
        w, n = fa.cloud_w[j], fa.cloud_nodes[j]
        assert math.isclose(w.sum(), 1., rel_tol=1e-13)


# ------------------------------------------------------------------------------ kinematics
def _rot(axis, ang):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def test_rigid_motion_no_force():
    r"""A rigid translation and a rotation of 1.3 rad in 200 steps give no connector force.

    The relative displacement and rotation stay below 1e-10 and the nodal forces below 1e-5
    (stiffness up to 2e5). The connector frame turns with the plates (1e-10)."""
    law = FastenerLaw(kn=5e4, ks=4e4, kr=1e5, kt=2e5)
    X, P1, P2, c1, c2, fa = lap(nx1=7, ny1=5, nx2=4, ny2=3, law=law)
    s = _State(X)
    fa.setup(s)
    nstep = 200
    for i in range(1, nstep + 1):
        R = _rot([1., 2., 0.5], 1.3 * i / nstep)
        u = (X - 10.) @ R.T + 10. + np.array([3., -2., 5.]) * i / nstep - X
        s.u = torch.as_tensor(u)
        s.fint.zero_()
        fa.forces(s, 1e-3)
    assert float(fa.u.abs().max()) < 1e-10
    assert float(fa.phi.abs().max()) < 1e-10
    assert float(s.fint.abs().max()) < 1e-5
    # the frame turned with the plates
    assert np.allclose(fa.R[0].numpy(), _rot([1., 2., 0.5], 1.3), atol=1e-10)


def test_relative_motion_local_components():
    """Upper plate moved by (0.01, 0, 0.02): shear u1 and normal u3 in the local frame, forces
    ks u1, kn u3 on the upper cloud (-) and the lower cloud (+)"""
    law = FastenerLaw(kn=5e4, ks=4e4)
    X, P1, P2, c1, c2, fa = lap(law=law)
    s = _State(X)
    fa.setup(s)
    u = np.zeros_like(X)
    u[len(P1):] = [0.01, 0., 0.02]
    s.u = torch.as_tensor(u)
    fa.forces(s, 1e-3)
    assert np.allclose(fa.u[0].numpy(), [0.01, 0., 0.02], atol=1e-12)
    f2 = -s.fint[len(P1):].sum(0).numpy()            # force of the connector on the upper plate
    assert np.allclose(f2, [-400., 0., -1000.], rtol=1e-10)


# -------------------------------------------------------------------------------- time step
def test_time_step_bound():
    """Connector alone (combine_dt off) on two clouds with unequal masses: the bound is below the
    exact critical step of the assembled connector stiffness (finite differences), within 3x"""
    law = FastenerLaw(kn=3e4, ks=1e4, kr=2e5, kt=1e5)
    X, P1, P2, c1, c2, fa = lap(nx1=7, ny1=5, nx2=4, ny2=3, law=law, combine_dt=False,
                                radius_influence=7.)
    rng = np.random.default_rng(0)
    mass = rng.uniform(1e-6, 3e-6, len(X))
    s = _State(X, mass)
    fa.setup(s)
    nodes = np.unique(fa.cloud_nodes)
    dofs = [(n, k) for n in nodes for k in range(3)]
    h = 1e-7
    Kmat = np.zeros((len(dofs), len(dofs)))
    for j, (n, k) in enumerate(dofs):
        cols = []
        for sg in (1., -1.):
            f2 = Fasteners(fa.points, [c1, c2], law, radius=3., radius_influence=7., combine_dt=False)
            st = _State(X, mass)
            f2.setup(st)
            u = np.zeros_like(X)
            u[n, k] = sg * h
            st.u = torch.as_tensor(u)
            f2.forces(st, 1e-3)
            cols.append(st.fint.numpy()[nodes].reshape(-1))
        Kmat[:, j] = (cols[0] - cols[1]) / (2 * h)
    Kmat = 0.5 * (Kmat + Kmat.T)
    m = np.repeat(mass[nodes], 3)
    lam = np.linalg.eigvalsh(Kmat / np.sqrt(np.outer(m, m))).max()
    dt_exact = 2. / math.sqrt(lam)
    dt = float(fa.stable_dt_current(s).min())
    assert dt <= dt_exact * (1 + 1e-6)
    assert dt >= dt_exact / 3.


# ---------------------------------------------------------------------------------- solver
def _lap_model(nx1, ny1, nx2, ny2, law=None, T=2.5e-3, v=200., **kw):
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    from crashproof.explicit.shell4 import Shell4
    X, P1, P2, c1, c2, fa = lap(nx1, ny1, nx2, ny2, law=law, **kw)
    mat = ElasticPlaneStress(210000., 0.3, 7.85e-9)
    left = np.where(np.isclose(P1[:, 0], 0.))[0]
    right = len(P1) + np.where(np.isclose(P2[:, 0], 45.))[0]
    model = CrashModel(X, rot=np.ones(len(X), bool), blocks=[Shell4(c1, 1., mat), Shell4(c2, 1., mat), fa],
                       prescribed=[Prescribed(left, (0, 1, 2, 3, 4, 5)),
                                   Prescribed(right, (0, 1, 2, 3, 4, 5), kind='velocity',
                                              value=v * np.array([1, 0, 0, 0, 0, 0.]))], T=T)
    return model, fa, right


def test_lap_shear_run_energy_and_failure():
    r"""Lap-shear run of one fastener with the energy law: failure, damage energy and energy
    balance.

    The damage energy is `G` plus the elastic energy at initiation (3e-3; the error 1.4e-3 is of first order in the increment), ``ALLDMD`` is the sum over
    the fasteners (1e-12), and external work equals internal plus kinetic energy within 2e-5 of the
    work (measured 5e-6). The peak force lies between 3000 (the shear limit) and 3600."""
    law = FastenerLaw(kn=5e4, ks=5e4, fn_max=4000., fs_max=3000., evolution='energy', G=600.)
    model, fa, right = _lap_model(6, 4, 6, 4, law=law)
    s = CrashSolver(model)
    fmax = 0.
    while s.t < model.T * (1 - 1e-12):
        s.step()
        fmax = max(fmax, float(s.rf[right, 0].sum()))
    E = s.E
    assert not bool(fa.active[0]) and math.isfinite(float(fa.t_fail[0]))
    assert float(fa.d[0]) == 1.
    # damage energy: G plus the elastic energy at initiation (Abaqus TYPE=ENERGY)
    F0 = float(fa.F0[0])
    assert math.isclose(float(fa.edis[0]), 600. + 0.5 * F0 * float(fa.ubar0[0]), rel_tol=3e-3)
    assert math.isclose(E['ALLDMD'], float(fa.edis.sum()), rel_tol=1e-12)
    assert abs(E['ALLWK'] - E['ALLIE'] - E['ALLKE']) < 2e-5 * E['ALLWK']
    assert 3000. < fmax < 3600.                         # peak at initiation (shear limit)


def test_mesh_independence_lap_shear():
    r"""Same fastener in two non-matching meshes: failure criterion and failure time of the closed form

    The connector fails when its force reaches `(F_s / 3000)^2 + (F_n / 4000)^2 = 1` (2e-3: one increment of
    loading) and is gone `du_f = 0.2` later: at the joint displacement `3000 / k_s + 0.2 = 0.35`, or 1.75e-3 s, to
    1 % (the sheets are stiff against the connector). The reaction at the grip is not compared: it holds
    the elastic waves of the sheets and does not converge with the mesh."""
    for mesh in ((6, 4, 6, 4), (9, 7, 11, 5)):
        law = FastenerLaw(kn=2e4, ks=2e4, fn_max=4000., fs_max=3000., evolution='linear', du_f=0.2)
        model, fa, right = _lap_model(*mesh, law=law, radius_influence=6.)
        s = CrashSolver(model)
        crit = 0.
        while s.t < model.T * (1 - 1e-12) and bool(fa.active[0]):
            s.step()
            f = fa.f[0].tolist()
            crit = max(crit, math.sqrt((f[0] ** 2 + f[1] ** 2) / 3000. ** 2 + max(f[2], 0.) ** 2 / 4000. ** 2))
        assert crit == pytest.approx(1., abs=2e-3)
        assert float(fa.t_fail[0]) == pytest.approx((3000. / 2e4 + 0.2) / 200., rel=1e-2)


def test_three_layers_rigid_and_pull():
    r"""A fastener through three sheets makes two connectors, sorted along the normal.

    Lifting the top sheet by 0.03 opens only the upper connector by 0.03 (1e-12 absolute), and the
    nodal forces sum to zero (1e-9)."""
    P1, c1 = plate(4, 4, 20., 20.)
    P2, c2 = plate(5, 3, 20., 20., z=1., off=len(P1))
    P3, c3 = plate(3, 5, 20., 20., z=2.5, off=len(P1) + len(P2))
    X = np.vstack([P1, P2, P3])
    law = FastenerLaw(kn=1e4, ks=1e4)
    fa = Fasteners([[9., 11., 1.2]], [c3, c1, c2], law, radius=2.)
    s = _State(X)
    fa.setup(s)
    assert fa.ne == 2
    assert np.allclose(fa.xf[0][:, 2], [0., 1., 2.5])         # sorted along the normal
    u = np.zeros_like(X)
    u[len(P1) + len(P2):] = [0., 0., 0.03]                    # top sheet pulled up
    s.u = torch.as_tensor(u)
    fa.forces(s, 1e-3)
    assert np.allclose(fa.u.numpy(), [[0, 0, 0], [0, 0, 0.03]], atol=1e-12)
    assert np.allclose(s.fint.sum(0).numpy(), 0., atol=1e-9)


def test_agent_output_histories(tmp_path):
    r"""The run folder has the force, failure count and damage histories of the fastener.

    In a lap-shear run without an evolution law the fastener has failed at the end: count 1, damage
    1."""
    pytest.importorskip('h5py')
    from crashproof.explicit.agent_output import AgentOutput
    law = FastenerLaw(kn=5e4, ks=5e4, fn_max=4000., fs_max=3000., evolution='none')
    model, fa, right = _lap_model(6, 4, 6, 4, law=law, T=1.5e-3)
    s = CrashSolver(model)
    out = AgentOutput(s, str(tmp_path / 'run'), hist_every=100, arrays=True)
    out.run()
    import h5py
    with h5py.File(str(tmp_path / 'run' / 'history.h5'), 'r') as f:
        assert f['fastener2_force'].shape[1:] == (1, 3)
        assert f['fastener2_failed_count'][-1] == 1.
        assert f['fastener2_damage'][-1, 0] == 1.
