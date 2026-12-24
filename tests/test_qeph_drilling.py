r"""Drilling rotations of Zhu and Zacharia (1996) in the QEPH shell
(:class:`~crashproof.explicit.shell4.ShellQEPH`, ``drilling_model = 'zhu'``, OpenRadioss
``Ishell = 24`` with ``Idrill = 1``); theory in ``doc/source/explicit_qeph_drilling.rst``.

Element tests on the tangent of one increment (finite differences of the internal forces of a
fresh block with respect to the nodal velocities): the stiffness that ``Idrill = 1`` adds
against OpenRadioss, rank (zero-energy modes) and symmetry, the time step, the membrane patch
test with free rotations, rigid motion and the energy balance. The structural benchmarks are in
``verif/crash/shell4/drill_bench.py`` and ``drill_zhu_cases.py``, the comparison with
OpenRadioss on the D118 cases in ``drill_gap.py``.
"""
import types

import numpy as np
import pytest
import torch

from crashproof.explicit.shell4 import ShellQEPH, ElasticPlaneStress
from crashproof.explicit.model import CrashModel, Prescribed
from crashproof.explicit.solver import CrashSolver

E, NU, RHO = 210., 0.3, 7.85e-6
SQ = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0.]])
RE = np.array([[0, 0, 0], [20, 0, 0], [20, 10, 0], [0, 10, 0.]])
DI = np.array([[0, 0, 0], [10, 0, 0], [12, 9, 0], [1, 11, 0.]])
WA = np.array([[0, 0, 0.3], [10, 0, -0.3], [10, 10, 0.3], [0, 10, -0.3]])
INPLANE = (0, 1, 5)


def _block(X, conn, t=1., **kw):
    X = torch.as_tensor(np.asarray(X, float))
    b = ShellQEPH(np.asarray(conn), t, ElasticPlaneStress(E, NU, RHO), N=5, dn=0., dm=0., **kw)
    b.setup(types.SimpleNamespace(dev='cpu', dtype=torch.float64, nn=len(X), X0=X))
    return b, X


def stiffness(X, conn=((0, 1, 2, 3),), dofs=range(6), t=1., h=1e-7, **kw):
    r"""Tangent of one increment, ``K[(n, i), (m, j)] = d f_{n,i} / d (v_{m,j} dt)`` (dofs
    ``0..5`` = x, y, z, rx, ry, rz), from central differences on fresh blocks"""
    dofs = list(dofs)
    nn = len(X)
    idx = [(n, d) for n in range(nn) for d in dofs]
    K = np.zeros((len(idx), len(idx)))
    dt = 1e-3
    for c, (n, d) in enumerate(idx):
        f = []
        for sgn in (1., -1.):
            b, Xt = _block(X, conn, t, **kw)
            z = lambda: torch.zeros(nn, 3, dtype=torch.float64)
            s = types.SimpleNamespace(X0=Xt, u=z(), v=z(), w=z(), fint=z(), mint=z())
            (s.v if d < 3 else s.w)[n, d % 3] = sgn * h / dt
            b.forces(s, dt)
            F = torch.cat((s.fint, s.mint), 1).numpy()
            f.append(np.array([F[m, e] for m, e in idx]))
        K[:, c] = (f[0] - f[1]) / (2. * h)
    return K


def test_stiffness_against_openradioss():
    r"""In-plane stiffness added by ``Idrill`` 1 against columns measured with OpenRadioss

    Square, rectangle and distorted element (latest-20260615), to 1e-4 of the largest entry of the
    column. The diagonal entries are left out: the damping of the probe lowers them by 1.5 %."""
    # K(Idrill 1) - K(Idrill 0) of OpenRadioss latest-20260615 / (G t), in-plane dofs (x, y, rz
    # per node), measured column by column with prescribed motions
    # (verif/crash/shell4/drill_zhu_probe.py; diagonal entries left out: the mass-proportional
    # damping of the probe lowers them by 1.5 %); square, rectangle, distorted quadrilateral
    ref = {'sq': (SQ, [0.08218, -0.00006, -0.41739, -0.08329, 0.00006, 0.41615, 0.08329, 0.00006, 0.41614,
                       -0.08342, -0.00006, -0.41740],
                  [-0.41740, 0.41740, 4.11189, 0.41615, -0.41740, 0.00625, -0.41615, 0.41615, -4.16145, 0.41740,
                   -0.41615, 0.00625]),
           're': (RE, [0.16404, -0.00006, -0.83478, -0.16658, 0.00006, 0.83229, 0.16658, 0.00006, 0.83229,
                       -0.16683, -0.00006, -0.83480],
                  [-0.83479, 0.41740, 8.20799, 0.83229, -0.41740, 0.01250, -0.83229, 0.41615, -8.32293, 0.83479,
                   -0.41615, 0.01250]),
           'di': (DI, [0.07921, -0.00494, -0.32955, -0.09586, 0.00588, 0.37389, 0.08573, -0.00515, 0.36633,
                       -0.07025, 0.00422, -0.41292],
                  [-0.32956, 0.59781, 4.58234, 0.53946, -0.73480, 0.08166, -0.48259, 0.53097, -4.50586, 0.27270,
                   -0.39398, -0.19865])}
    G = E / (2. * (1. + NU))
    for name, (X, cx, cr) in ref.items():
        # drill_coupling='radioss': the constant-strain term of OpenRadioss (distorted element)
        kw = dict(drilling_model='zhu', drill_coupling='radioss')
        dK = (stiffness(X, dofs=INPLANE, **kw) - stiffness(X, dofs=INPLANE)) / G
        for col, r in ((0, cx), (2, cr)):
            mask = np.arange(12) != col
            assert np.abs(dK[mask, col] - np.array(r)[mask]).max() < 1e-4 * np.abs(r).max(), (name, col)


@pytest.mark.parametrize('X, nzero', [(SQ, 7), (RE, 7), (DI, 6), (WA, 7)])
def test_rank_and_symmetry(X, nzero):
    r"""Symmetry and number of zero-energy modes of the element stiffness with drilling

    Symmetric to 1e-9 and no negative eigenvalue. Six rigid modes, plus the alternating drilling
    mode for the square, the rectangle and the warped element; without drilling there are ten. Equal
    rotations of all nodes have stiffness."""
    # free element: six rigid modes, plus for a parallelogram the alternating drilling mode
    # (rotations +1, -1, +1, -1 about the normal, no translation), which no part of the
    # formulation sees; without drilling four more (all rotations about the normal free)
    K = stiffness(X, drilling_model='zhu')
    assert np.abs(K - K.T).max() < 1e-9 * np.abs(K).max()
    lam = np.linalg.eigvalsh(0.5 * (K + K.T))
    tol = 1e-9 * lam.max()
    assert (lam > -tol).all()
    assert int((np.abs(lam) < tol).sum()) == nzero
    K0 = stiffness(X)
    lam0 = np.linalg.eigvalsh(0.5 * (K0 + K0.T))
    assert int((np.abs(lam0) < 1e-9 * lam0.max()).sum()) == 10
    # the equal-rotation mode of Allman-type elements has stiffness (constant drilling strain)
    e = np.zeros(24)
    e[5::6] = 1.
    assert e @ K @ e > 1e-6 * lam.max()


def test_zero_mode_without_constant_coupling():
    r"""The alternating drilling mode of a rectangle has no in-plane forces, to 1e-9 of the stiffness

    With the constant-strain coupling the mode could combine with a uniform stretch into a
    mechanism; this is why that coupling is left out."""
    # the alternating drilling mode of a rectangle, alone and with the uniform strains the
    # constant-strain coupling of Eq. (68a) would give it, is free: the reason that coupling is
    # left out (with it the mode would combine with a uniform stretch into a mechanism)
    K = stiffness(RE, dofs=INPLANE, drilling_model='zhu')
    e = np.zeros(12)
    e[2::3] = (1., -1., 1., -1.)
    assert np.abs(K @ e).max() < 1e-9 * np.abs(K).max()


@pytest.mark.parametrize('X, t', [(SQ, 1.), (RE, 1.), (DI, 1.), (WA, 1.), (SQ, 0.1)])
def test_stable_time_step_unchanged(X, t):
    r"""The drilling terms leave the highest frequency of the element unchanged within 2e-3

    The largest change is 1.1e-3 (round-off for flat parallelograms). The element time step stays
    below 1.1 times the critical one, so it is stable with the factor 0.9."""
    # the drilling terms leave the highest frequency of the element (and the QEPH time step,
    # unchanged as in OpenRadioss) alone
    b, _ = _block(X, ((0, 1, 2, 3),), t)
    m, Ir = b.masses(torch.ones(1))
    Md = np.concatenate([[float(m[i])] * 3 + [float(Ir[i])] * 3 for i in range(4)])
    w = []
    for kw in ({}, dict(drilling_model='zhu')):
        K = stiffness(X, t=t, **kw)
        lam = np.linalg.eigvalsh(0.5 * (K + K.T) / np.sqrt(np.outer(Md, Md)))
        w.append(np.sqrt(lam.max()))
    assert abs(w[1] / w[0] - 1.) < 2e-3                    # 1e-16 (flat parallelograms) to 1.1e-3
    assert float(b.stable_dt()[0]) * w[1] / 2. < 1.1          # QEPH time step x 0.9 is stable


def test_membrane_patch_free_rotations():
    r"""Membrane patch test on an irregular mesh with free rotations about the normal

    Interior translations and all rotations equal those of the linear field to 1e-9; hourglass and
    drilling stresses are round-off (1e-12), and the constant drilling stress is second order in the
    strain increment (1e-3). The OpenRadioss coupling leaves moments at the interior nodes."""
    # irregular patch of MacNeal and Harder (1985): boundary translations of a linear field,
    # all rotations about the normal free; the interior translations are exact and every
    # rotation equals the rotation of the field; no drilling or hourglass stress
    X = np.array([[0., 0, 0], [0.24, 0, 0], [0.24, 0.12, 0], [0, 0.12, 0],
                  [0.04, 0.02, 0], [0.18, 0.03, 0], [0.16, 0.08, 0], [0.08, 0.08, 0]])
    conn = ((0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7))
    K = stiffness(X, conn, dofs=INPLANE, t=0.001, drilling_model='zhu')
    a, b, c, d = 1e-3, 2e-3, 0.5e-3, -1.5e-3            # u = a x + b y, v = c x + d y
    ux = a * X[:, 0] + b * X[:, 1]
    uy = c * X[:, 0] + d * X[:, 1]
    spin = 0.5 * (c - b)
    full = np.ravel(np.column_stack((ux, uy, np.full(8, spin))))
    fixed = np.zeros(24, bool)
    for n in range(4):
        fixed[3 * n:3 * n + 2] = True
    free = ~fixed
    x = np.zeros(24)
    x[fixed] = full[fixed]
    x[free] = np.linalg.solve(K[np.ix_(free, free)], -K[np.ix_(free, fixed)] @ x[fixed])
    assert np.abs(x - full).max() < 1e-9 * np.abs(full).max()
    # the drilling and hourglass stresses of the exact field vanish
    blk, Xt = _block(X, conn, 0.001, drilling_model='zhu')
    z = torch.zeros(8, 3, dtype=torch.float64)
    v = torch.as_tensor(np.column_stack((ux, uy, np.zeros(8))))
    w = torch.zeros(8, 3, dtype=torch.float64)
    w[:, 2] = spin
    s = types.SimpleNamespace(X0=Xt, u=z.clone(), v=v / 1e-3, w=w / 1e-3, fint=z.clone(), mint=z.clone())
    blk.forces(s, 1e-3)
    sig = float(blk.Nres.abs().max()) / 0.001
    # hourglass, shear, twisting and drilling hourglass stresses: round-off; the constant
    # drilling stress is second order in the strain increment (the in-plane velocities are
    # turned back by half the rotation of the increment, which changes their spin)
    assert float(blk.hgd[:, [0, 1, 2, 3, 5, 6]].abs().max()) < 1e-12 * sig
    assert float(blk.hgs.abs().max()) < 1e-12 * sig
    assert float(blk.hgd[:, 4].abs().max()) < 1e-3 * sig
    # the constant-strain term of OpenRadioss (drill_coupling='radioss') leaves drilling moments
    # at the interior nodes of this irregular patch (0.3 % of the nodal forces times the size)
    K = stiffness(X, conn, dofs=INPLANE, t=0.001, drilling_model='zhu', drill_coupling='radioss')
    f = K @ full
    assert np.abs(f[14::3]).max() > 1e-3 * np.abs(f[[0, 1, 3, 4]]).max() * 0.1


def _turn(X, axis, nsteps, **kw):
    r"""Turn one element rigidly by 90 degrees about ``axis`` in ``nsteps`` increments, with the
    nodal rotations of the motion; returns the block"""
    b, Xt = _block(X, ((0, 1, 2, 3),), 1., **kw)
    Om = 0.5 * np.pi / nsteps
    c0 = X.mean(0)
    Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rot = lambda th: np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
    for n in range(nsteps):
        x1 = c0 + (X - c0) @ rot(Om * (n + 1)).T
        x0 = c0 + (X - c0) @ rot(Om * n).T
        z = torch.zeros(4, 3, dtype=torch.float64)
        s = types.SimpleNamespace(X0=Xt, u=torch.as_tensor(x1 - X), v=torch.as_tensor(x1 - x0),
                                  w=torch.as_tensor(np.tile(axis * Om, (4, 1))), fint=z.clone(), mint=z.clone())
        b.forces(s, 1.)
    return b


def test_rigid_rotation():
    r"""Warped element turned rigidly by 90 degrees: drilling stresses vanish with the increment

    They are of first order in the increment: ten times more increments reduce them to a tenth, with 5 %
    for the second-order part (3.3 % at 200 increments). Their size, 7.7e-6 `G`, has no closed form;
    the limit 1e-5 `G` keeps this value. And the internal energy changes by less
    than 1e-3. For a turn about the normal the drilling stresses stay below 1e-7 `G`."""
    # a warped, distorted element turned rigidly by 90 degrees about an oblique axis with the
    # nodal rotations of the motion: the drilling stresses are of the order of the rotation
    # increment (as the strains of the element without drilling) and vanish with it, and they
    # add nothing noticeable to the internal energy; about the normal they stay at round-off
    # (warped: 2e-8 G after 90 degrees; constant part: second order in the increment)
    X = DI + np.array([[0, 0, 0.3], [0, 0, -0.3], [0, 0, 0.3], [0, 0, -0.3]])
    axis = np.array([1., 2., 3.]) / np.sqrt(14.)
    G = E / (2. * (1. + NU))
    h = []
    for n in (200, 2000):
        b0 = _turn(X, axis, n)
        b1 = _turn(X, axis, n, drilling_model='zhu')
        h.append(float(b1.hgd.abs().max()))
        assert abs(float(b1.eint.sum()) / float(b0.eint.sum()) - 1.) < 1e-3
        assert abs(float(b1.edrill.sum())) < 1e-6 * float(b0.eint.sum())
    assert abs(h[1] / h[0] / 0.1 - 1.) < 0.05 and h[0] < 1e-5 * G
    b1 = _turn(X, np.array([0., 0., 1.]), 200, drilling_model='zhu')
    assert float(b1.hgd[:, [0, 1, 2, 3, 5, 6]].abs().max()) < 1e-7 * G
    assert float(b1.hgd[:, 4].abs().max()) < 1e-4 * 1e-3 * G       # drilling strain < 1e-4 rad


def test_energy_balance():
    r"""Free vibration of a warped two-element strip without damping: the total energy is constant

    The variation stays below 3e-4 and below 1.5 times that without drilling, the `O(dt^2)` error of
    central differences. The drilling terms carry more than 10 % of the energy at some time."""
    # free vibration of a distorted, warped two-element strip with random initial velocities
    # and angular velocities (also about the normal), no damping: internal + kinetic energy is
    # constant to the O(dt^2) error of central differences (the same as without drilling)
    X = np.array([[0, 0, 0], [10, 0, 0.2], [21, 1, 0], [-1, 11, 0], [9, 10, -0.2], [20, 12, 0]], float)
    conn = np.array([[0, 1, 4, 3], [1, 2, 5, 4]])
    rng = np.random.default_rng(3)
    v0 = rng.normal(0., 0.05, (6, 3))
    w0 = rng.normal(0., 0.005, (6, 3))
    w0[:, 2] += rng.normal(0., 0.02, 6)
    var = {}
    for kw in ({}, dict(drilling_model='zhu')):
        blk = ShellQEPH(conn, 1., ElasticPlaneStress(E, NU, RHO), N=5, dn=0., dm=0., **kw)
        m = CrashModel(X0=X, rot=np.ones(6, bool), blocks=[blk], v0=v0, w0=w0, T=0.1, dt_factor=0.03)
        s = CrashSolver(m)
        tot = []
        while s.t < m.T * (1 - 1e-12):
            s.step()
            tot.append(s.E['ALLIE'] + s.E['ALLKE'] - s.E['ALLWK'])
        tot = np.array(tot)
        var[bool(kw)] = (tot.max() - tot.min()) / tot.mean()
        if kw:
            assert float(blk.estab.max()) > 0.1 * tot.mean()      # the drilling terms are loaded
    assert var[True] < 3e-4 and var[True] < 1.5 * var[False], var


def test_idrill_switch():
    r"""``idrill=1`` selects the Zhu and Zacharia drilling with ``kdrill`` 1e-3

    Together with the drilling penalty it raises ``ValueError``."""
    b = ShellQEPH(np.array([[0, 1, 2, 3]]), 1., ElasticPlaneStress(E, NU, RHO), idrill=1)
    assert b.zhu and b.kdrill == 1e-3
    with pytest.raises(ValueError):
        ShellQEPH(np.array([[0, 1, 2, 3]]), 1., ElasticPlaneStress(E, NU, RHO), drilling=1.,
                  drilling_model='zhu')
