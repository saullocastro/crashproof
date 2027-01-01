"""C3D8R and C3D10M of Abaqus decks against single elements with prescribed motion in Abaqus/Explicit 2021 (double precision, ``verif/crash/solid_element``)."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'solid_element'))
import paths  # noqa: E402
from crashproof.explicit import c3d8r_hourglass as hg  # noqa: E402
from crashproof.explicit.c3d10m import C3D10M, _tables, add_internal_nodes  # noqa: E402
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.hex8r import ElasticSolid, Hex8R  # noqa: E402

E, NU = 200., .3
DEV = np.diag([.5, .5, -1.])
BOTH = pytest.mark.parametrize('compiled', [False, True])


def brick(control, hard=((.3, 0.), (.302, 2.)), patterns=((0, 0, 1.),), rate=1.3, at=(0, 10, 20, 60), w=(0., 0., .01, .04)):
    """Hourglass pattern on the elastic element, then flow, then the pattern goes back while the element flows"""
    u = np.zeros((4, 8, 3))
    for k, h in enumerate((0., 1., 1., 1. - 4. * rate)):
        u[k] = w[k] * paths.BRICK @ DEV.T
        for a, i, s in patterns:
            u[k][:, i] += s * h * .01 * paths.GAMMA[a]
    return dict(X=paths.BRICK, type='C3D8R', material=(E, NU, 7.8e-8, None if hard is None else list(hard)), controls=control, at=at, u=u)


def run(cases, compiled):
    return paths.ours(cases, fuse_model if compiled else None)


# force of the pattern after 5, 20, 24, 25, 40 and 59 increments in Abaqus: elastic, entering the flow, before and after the force is reset, and on
LOOKS = [5, 20, 24, 25, 40, 59]
ABAQUS = {'STIFFNESS': [0.07692, 0.15362, 0.11828, -0.11828, -0.14823, -0.18596], 'ENHANCED': [0.25641, 0.51475, 0.30748, -0.3076, -0.32953, -0.3575],
          'RELAX STIFFNESS': [0.07675, 0.15252, 0.12266, -0.12266, -0.15247, -0.18945]}


@BOTH
def test_hourglass_controls_of_c3d8r(compiled):
    F, _ = run([brick('HOURGLASS=' + k) for k in ABAQUS], compiled)
    for f, ref in zip(F, ABAQUS.values()):
        np.testing.assert_allclose(paths.modes(f)[LOOKS, 0, 0], ref, rtol=2e-3)


def test_default_control_is_relax_stiffness():
    F, _ = run([brick(None)], False)
    np.testing.assert_allclose(paths.modes(F[0])[LOOKS, 0, 0], ABAQUS['RELAX STIFFNESS'], rtol=2e-3)


@BOTH
def test_relaxation(compiled):
    """Force of a pattern held still: 0.1 + 0.9 exp(-n/1000)"""
    c = brick(None, None)
    c.update(at=(0, 1, 400), u=np.stack([np.zeros((8, 3))] + 2 * [c['u'][1]]))
    f = paths.modes(run([c], compiled)[0][0])[:, 0, 0]
    n = np.arange(1, 401)
    np.testing.assert_allclose(f[1:] / f[1], (.1 + .9 * np.exp(-(n - .5) / 1000)) / (.1 + .9 * np.exp(-.5 / 1000)), rtol=1e-10)


def test_trilinear_patterns_of_a_cube():
    """1/f = 1/((1 + nu)(1 - 2 nu)/(1 - nu) + ...) of a cube, and no dependence on the size"""
    a = torch.tensor([[1., 1., 1.], [3., 3., 3.]], dtype=torch.float64)
    t = hg.trilinear(a, 0.)
    np.testing.assert_allclose(t, 2. / 3. * np.ones((2, 3)), rtol=1e-12)


def test_work_of_hourglass_forces_stays_positive():
    one = lambda x: torch.full((1, 1, 1), x, dtype=torch.float64)
    floor = torch.zeros(1, dtype=torch.float64)
    Q, W = hg.positive_work(one(2.), one(1.9), one(-.1), one(.5), floor)                             # enough work left: untouched
    assert float(Q) == 1.9 and float(W) == pytest.approx(.5 - .195)
    Q, W = hg.positive_work(one(2.), one(1.9), one(-.1), one(.05), floor)
    assert float(W) == 0. and float(Q) == pytest.approx(-1.) and .05 + .5 * (2. + float(Q)) * -.1 == pytest.approx(0.)


@BOTH
def test_c3d10m_large_plastic_strain(compiled):
    """Large plastic strain with a random motion of the nodes: nodal forces (corner 1, two mid-edge nodes) after 100 and 200 increments in Abaqus"""
    X = paths.TET * 2.
    c = 2. * np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)], float)
    kuhn = np.vstack((c, [.5 * (c[i] + c[j]) for i, j in ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))]))
    R = np.random.default_rng(0).uniform(-1, 1, (10, 3))
    sh = np.zeros((3, 3))
    sh[0, 2] = 1.
    cases = []
    for x, h, g in ((kuhn, .5, sh), (X, 1e-6, DEV * .5)):
        u = np.zeros((2, 10, 3))
        u[1] = x @ g.T + .15 * R
        cases.append(dict(X=x, type='C3D10M', material=(E, NU, 7.8e-6, [(.3, 0.), (.3 + 4 * h, 4.)]), controls=None, at=(0, 200), u=u))
    F, _ = run(cases, compiled)
    ref = [[[[-1.9983, -0.0606, 0.8317], [0.156, -5.2717, 0.1205], [-0.029, 5.0007, -0.2335]], [[-1.8426, 0.0299, 1.4395], [0.2535, -4.1181, 0.1458], [-0.0547, 3.6973, -0.4168]]],
           [[[-1.6455, -1.9142, -2.4202], [0.5029, -5.0087, -6.7402], [-0.3839, 4.7409, 6.9532]], [[-0.4292, -0.6214, -0.971], [0.3404, -1.3977, -2.5655], [-0.2796, 1.1594, 2.7641]]]]
    for f, r in zip(F, ref):
        for n, q, tol in zip((100, 200), r, (.03, .07)):                       # the pressure differs by the order of the increment, see Notes of C3D10M
            assert np.abs(f[n][[0, 4, 9]] - q).max() < tol * np.abs(q).max()


def block(X=None):
    X = paths.TET * 2. if X is None else X
    b = C3D10M(np.arange(10)[None], ElasticSolid(E, NU, 1.))
    X, parents = add_internal_nodes([b], X)
    b._tables('cpu', torch.float64)
    return b, X, parents


def test_c3d10m_strain_operator():
    """Gradient vectors of the right-angled tetrahedron at the first point, times 135, in Abaqus"""
    b, X, parents = block()
    g = b._geom(torch.as_tensor(X)[None])
    np.testing.assert_allclose(g['W'], 1. / 3. * np.ones((1, 4)), rtol=1e-12)
    np.testing.assert_allclose(4. * 135. * g['B'][0, 0, :, 0], [-112, -9, -2.5, -2.5, 104, 27, -50, -50, 27, -12, 80], atol=1e-9)
    assert parents.tolist() == [[4, 5, 6, 7, 8, 9]] and np.allclose(X[10], X[4:10].mean(0))


def test_c3d10m_patch_and_masses():
    """Linear fields are exact on curved elements, and the masses add up"""
    rng = np.random.default_rng(1)
    b, X, _ = block(paths.TET * 2. + rng.uniform(-.1, .1, (10, 3)))
    g, G = b._geom(torch.as_tensor(X)[None]), rng.uniform(-1, 1, (3, 3))
    H = np.einsum('ai,gaj->gij', X @ G.T, g['B'][0]) / g['W'][0][:, None, None].numpy()
    np.testing.assert_allclose(H, np.broadcast_to(G, (4, 3, 3)), atol=1e-12)
    m = b._mass_fractions(torch.as_tensor(X)[None])
    V = float(g['W'].sum())
    assert float(m.sum()) == pytest.approx(V) and np.allclose(m[0, [0, 4, 10]] / V, [1 / 32, 17 / 128, 5 / 64])


def test_older_controls_keep_their_state():
    for h, n in (('viscous', (1, 3, 4)), ('stiffness', (1, 3, 4)), ('physical', (1, 3, 4)), ('abaqus', (1, 37)), ('enhanced', (1, 25))):
        s = paths.solver([brick(None)], lambda m, h=h: setattr(next(b for b in m.blocks if isinstance(b, Hex8R)), 'hourglass', h))
        assert tuple(next(b for b in s.model.blocks if isinstance(b, Hex8R)).hgs.shape) == n
    assert _tables()[0].sum() == pytest.approx(32.)


@BOTH
def test_time_step_of_c3d10m_is_stable(compiled):
    """The standard step is below 2/omega of the largest frequency of the element, hourglass stiffness and internal node included"""
    X = paths.TET * 2.
    c = [dict(X=X, type='C3D10M', material=(E, NU, 1., None), controls=None, at=(0, 1), u=1e-6 * np.eye(30)[k].reshape(1, 10, 3) * np.array([0., 1.])[:, None, None]) for k in range(30)]
    F, _ = run(c, compiled)
    K = np.array([f[1].ravel() for f in F]).T / 1e-6
    m = np.repeat([1 / 32.] * 4 + [17 / 128.] * 6, 3) * 4 / 3
    w2 = np.linalg.eigvalsh(.5 * (K + K.T) / np.sqrt(np.outer(m, m)))[-1]
    s = paths.solver(c[:1], fuse_model if compiled else None)
    b = next(b for b in s.model.blocks if isinstance(b, C3D10M))
    assert float(b.stable_dt()[0]) < 2. / np.sqrt(w2)
