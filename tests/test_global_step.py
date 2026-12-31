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
    g = f(s, [te])
    print('%-14s %.1f  worst element %.3f  assembled %.3f of the critical increment' % (case, thin, float(te.min()) / exact, g / exact))
    assert g < exact * (1. + 1e-6)
    assert g > (.75 if case == 'tet4-nodal' else .9) * exact                    # nodal pressures are bounded by those of the elements


@pytest.mark.parametrize('case', ('hex-viscous', 'hex-stiff20', 'hex-physical', 'tet4', 'tet10', 'penta6'))
def test_drift_bounds_a_changed_mesh(case):
    r"""Without a new estimate the increment stays below the critical one of a deformed mesh in motion"""
    cls, k = SOLIDS[case]
    X, conn = grid(cls, 2, shake=.05)
    b, s = cls(conn, ElasticSolid(70., .3, RHO), **k), solver(X)
    b.setup(s)
    f = estimator(b, s, every=10 ** 9, check=1, drift=1e9)
    first = f(s, [b.stable_dt()])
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
    z = X[:, 2]
    zero = lambda i: Prescribed(np.where(i)[0], (0, 1, 2), 0.)
    m = CrashModel(X, blocks=[cls(conn, mat, **k)], T=T, dt_factor=factor,
                   prescribed=[zero(z < 1e-6), Prescribed(np.where(z > z.max() - 1e-6)[0], (0, 1, 2), (0., 0., -v))])
    if every:
        assert set_global_step(m, every=every) == 1
    if fuse:
        assert fuse_solids(m) == 1
    return m
