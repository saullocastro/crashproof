r"""Properties of the torch :class:`crashproof.solver.Solver` that hold for any mesh: patch test,
invariance of the stress under a rigid rotation, energy balance.

The models are built programmatically (:func:`block`): blocks of C3D8 elements whose nodes are
moved randomly from a regular grid, isotropic elasticity (or J2 plasticity for the energy
balance), units N, mm, s, tonne/mm^3.

Notes
-----
Strain increment of a point (module Notes of :mod:`crashproof.solver`):
:math:`\Delta\varepsilon = \mathrm{sym}(\partial \Delta u / \partial x_{n+1/2})`, with the
volumetric part replaced by the element mean, rotated to the frame :math:`T` of the point.

*Patch test.* A displacement linear in :math:`X` is reproduced exactly by the C3D8
interpolation (see ``tests/test_hex8.py``), so if the free interior nodes follow the linear
field every point has the same strain and the same stress, and the internal forces of the
interior nodes vanish. In an explicit dynamic analysis the interior nodes follow it only up to
the inertia of the loading: with a smooth step of duration :math:`T` the residual decreases as
:math:`t_w / T` decreases, :math:`t_w` the time a dilatational wave needs to cross the block.
Measured on
this block (``H`` of size 1e-8): stress error 1.3e-4 for :math:`T = 30 t_w` and 1.9e-6 for
:math:`T = 100 t_w` (decay close to :math:`(t_w/T)^3`). The geometric nonlinearity adds a
relative error of the order of :math:`|H|`, negligible for :math:`|H| = 10^{-8}`. The test uses
:math:`T = 100 t_w` and a tolerance of 1e-5 relative to the largest stress component.

*Rigid rotation.* For a rigid increment :math:`x_{n+1} = Q x_n`,
:math:`\partial \Delta u / \partial x_{n+1/2} = 2 (Q - I)(Q + I)^{-1}`, which is skew (the
Cayley transform of :math:`Q`); hence :math:`\Delta\varepsilon = 0` exactly for any increment
size, and the material-frame stress does not change. For the Jaumann frame the Hughes-Winget
increment :math:`(I - W/2)^{-1}(I + W/2)` with :math:`W = 2 (Q - I)(Q + I)^{-1}` equals
:math:`Q` exactly (inverse Cayley transform); for the Green-Naghdi frame :math:`T = R(F) Q_0`
with :math:`R` the rotation of the polar decomposition. In both frames the Cauchy stress
:math:`T s T^T` therefore rotates with the body, to round-off, whatever the angle per increment.

*Energy balance.* :math:`W_{ext}` (ALLWK, trapezoidal rule on the reactions of the prescribed
dofs times their displacement increments) should equal :math:`E_{int} + E_{kin} + E_{vd}`
(ALLIE, ALLKE, ALLVD). ALLWK and ALLIE are accumulated to :math:`t_{n+1}`, whereas ALLKE is
:math:`\frac12 \sum m v^2` with the half-step velocity :math:`v_{n+1/2}`, i.e. the kinetic
energy at :math:`t_{n+1/2}`; the balance therefore holds only to
:math:`O(\Delta t \, dE_{kin}/dt)`, first order in the increment. Measured on the bar of
:func:`test_energy_balance` (80 increments): largest residual 1.2 % of the final ALLWK with the
stable increment, 0.61 % and 0.31 % with half and a quarter of it (elastic bar: 2.1 %, 1.0 %,
0.5 %). The test asserts the residual below 2 % and its first-order decay.

References
----------
.. [1] Hughes, T. J. R., Winget, J., Finite rotation effects in numerical integration of rate
   constitutive equations arising in large-deformation analysis, International Journal for
   Numerical Methods in Engineering, 15(12), 1862-1867, 1980.
   https://doi.org/10.1002/nme.1620151210
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof import hex8  # noqa: E402
from crashproof.materials.basic import ElasticIso, J2PerfectPlastic  # noqa: E402
from crashproof.solver import Model, Solver, rot_from_frame, sym_to_voigt, voigt_to_sym  # noqa: E402

E, NU, RHO = 1000., 0.3, 1e-9


def block(nx, ny, nz, L=(1., 1., 1.), amp=0.15, seed=0):
    r"""Nodes, connectivity and boundary-node mask of an ``nx x ny x nz`` block of C3D8 of size
    ``L`` (mm), every node moved randomly by up to ``amp`` times the element size in each
    direction (fixed ``seed``)."""
    rng = np.random.default_rng(seed)
    g = np.stack(np.meshgrid(*[np.linspace(0, L[i], n + 1) for i, n in enumerate((nx, ny, nz))],
                             indexing='ij'), -1)
    idx = np.arange(g[..., 0].size).reshape(g.shape[:3])
    bnd = np.zeros(g.shape[:3], bool)
    bnd[0] = bnd[-1] = True
    bnd[:, 0] = bnd[:, -1] = True
    bnd[:, :, 0] = bnd[:, :, -1] = True
    h = np.array([L[0] / nx, L[1] / ny, L[2] / nz])
    X = g.reshape(-1, 3) + amp * h * rng.uniform(-1, 1, (g[..., 0].size, 3))
    conn = [[idx[i, j, k], idx[i+1, j, k], idx[i+1, j+1, k], idx[i, j+1, k],
             idx[i, j, k+1], idx[i+1, j, k+1], idx[i+1, j+1, k+1], idx[i, j+1, k+1]]
            for i in range(nx) for j in range(ny) for k in range(nz)]
    return X, np.array(conn), bnd.ravel()


def cauchy(s):
    r"""Cauchy stress (ne, 8, 3, 3) in global axes, ``T s T^T`` (bulk-viscosity pressure not
    included)"""
    T = torch.empty(s.ne, 8, 3, 3, dtype=s.dtype)
    x = s.X0 + s.u
    for g in s.groups:
        idx = g['idx']
        if g['mat'].frame == 'gn':
            F = torch.einsum('eai,egaj->egij', x[s.conn][idx], s.dNdX0[idx])
            T[idx] = hex8.polar_rotation(F) @ s.Q[idx][:, None]
        else:
            T[idx] = g['Tj']
    return rot_from_frame(T, voigt_to_sym(s.stress))


def test_patch():
    r"""Patch test: 3x3x3 distorted C3D8 with boundary displacements ``u = H X``
    have a uniform stress.

    Elastic isotropic (E = 1000 MPa, nu = 0.3), all 56 boundary nodes prescribed (``|H|`` = 1e-8,
    non-symmetric) with a smooth step of duration 100 wave transit times, the 8 interior nodes free.
    At the end every point has the Cauchy stress ``C : sym(H)`` to 1e-5 of its largest component,
    and the interior nodes are at ``H X`` to 1e-5 of the largest displacement (tolerances from the
    dynamic content, module Notes)."""
    X, conn, bnd = block(3, 3, 3)
    mat = ElasticIso(E, NU, RHO)
    H = 1e-8 * np.array([[1., 2., -0.5], [0.3, -1., 0.7], [-0.2, 0.4, 0.5]])
    m = Model(X, conn, [mat], np.zeros(len(conn), int))
    nb = np.nonzero(bnd)[0]
    for d in range(3):
        m.prescribe(nb, d, (X[nb] @ H.T)[:, d])
    t_w = 1.0 / np.sqrt(mat.wave_modulus / RHO)
    m.T = m.T_amp = 100 * t_w
    s = Solver(m)
    while s.t < m.T * (1 - 1e-12):
        s.step()
    eps = 0.5 * (H + H.T)
    sig = 2 * mat.mu * eps + mat.lam * np.trace(eps) * np.eye(3)
    err = (cauchy(s) - torch.as_tensor(sig)).abs().max()
    assert float(err) < 1e-5 * np.abs(sig).max()
    free = ~bnd
    uerr = np.abs(s.u.numpy()[free] - X[free] @ H.T).max()
    assert uerr < 1e-5 * np.abs(X @ H.T).max()


def rotate(frame, n_inc=50, pre=1e-3):
    r"""One distorted elastic C3D8, all nodes prescribed: increment 1 applies the stretch
    ``U = diag(1 + pre, 1 - 0.3 pre, 1 + 0.5 pre)``, increments 2 to ``n_inc + 1`` rotate the
    stretched element rigidly by 90 degrees about z. Returns the Cauchy stress after the
    stretch and at the end, and the rotation."""
    X, conn, _ = block(1, 1, 1, seed=4)
    mat = ElasticIso(E, NU, RHO)
    mat.frame = frame
    m = Model(X, conn, [mat], [0])
    m.prescribe(np.arange(8), slice(None), 0.)
    m.T_amp = 1e-30          # amplitude 1 from the first increment on: pval is the displacement
    s = Solver(m)
    Xc = X - X.mean(0)
    U = np.diag([1 + pre, 1 - 0.3 * pre, 1 + 0.5 * pre])

    def Rz(t):
        return np.array([[np.cos(t), -np.sin(t), 0.], [np.sin(t), np.cos(t), 0.], [0., 0., 1.]])
    s0 = None
    for k in range(n_inc + 1):
        F = Rz(0.5 * np.pi * k / n_inc) @ U
        s.pval = torch.as_tensor(Xc @ F.T - Xc)
        s.step(1e-3)
        if k == 0:
            s0 = cauchy(s).clone()
    return s0, cauchy(s), torch.as_tensor(Rz(0.5 * np.pi))


def test_rigid_rotation_no_stress():
    r"""A rigid rotation of 90 degrees in 50 increments of an unstressed elastic
    element gives no stress.

    Green-Naghdi and Jaumann frames: largest component below 1e-12 MPa (round-off of displacements
    of order 1 mm times E = 1000 MPa); exact for any increment size (module Notes)."""
    for frame in ('gn', 'jaumann'):
        _, s1, _ = rotate(frame, pre=0.)
        assert float(s1.abs().max()) < 1e-12, frame


def test_rigid_rotation_objective():
    r"""A rigid rotation of a stretched element rotates its Cauchy stress,
    ``sigma_1 = Q sigma_0 Q^T``.

    Stretch of 1e-3 (stress about 1.5 MPa), then 90 degrees in 10 and in 50 increments; 1e-12
    relative, Green-Naghdi and Jaumann (Hughes-Winget) frames (module Notes and References)."""
    for frame in ('gn', 'jaumann'):
        for n in (10, 50):
            s0, s1, Q = rotate(frame, n_inc=n)
            ref = Q @ s0 @ Q.T
            assert float((s1 - ref).abs().max()) < 1e-12 * float(s0.abs().max()), (frame, n)


def bar_balance(f):
    r"""Largest |ALLWK - ALLIE - ALLKE - ALLVD| over the increments, final ALLWK, largest ALLKE
    and final ALLPD of the dynamic bar of :func:`test_energy_balance`, with ``f`` times the
    stable increment."""
    X, conn, _ = block(1, 1, 6, L=(1., 1., 6.), seed=7)
    mat = J2PerfectPlastic(E, NU, 5.0, RHO)
    m = Model(X, conn, [mat], np.zeros(len(conn), int))
    bot = np.nonzero(np.isclose(np.round(X[:, 2]), 0.))[0]
    top = np.nonzero(np.isclose(np.round(X[:, 2]), 6.))[0]
    m.prescribe(bot, slice(None), 0.)
    m.prescribe(top, slice(None), 0.)
    m.prescribe(top, 2, 0.05)
    t_w = 6.0 / np.sqrt(mat.wave_modulus / RHO)
    m.T_amp = 3 * t_w
    m.T = 6 * t_w
    s = Solver(m)
    dt = f * s.dt
    res, ke = [], []
    while s.t < m.T * (1 - 1e-12):
        s.step(dt)
        h = s.history()
        res.append(h['ALLWK'] - h['ALLIE'] - h['ALLKE'] - h['ALLVD'])
        ke.append(h['ALLKE'])
    return np.abs(res).max(), h['ALLWK'], max(ke), h['ALLPD']


def test_energy_balance():
    r"""Energy balance ALLWK = ALLIE + ALLKE + ALLVD on a dynamic, plastic run of a bar, below 2 %.

    A 1 x 1 x 6 bar of six distorted C3D8, J2 perfectly plastic (E = 1000 MPa, nu = 0.3, yield 5
    MPa), bottom face fixed, top face pulled by 0.05 mm (axial strain 0.8 %, beyond yield) with a
    smooth step of 3 wave transit times, then held for 3 more: stress waves, plastic dissipation and
    bulk viscosity (linear and quadratic) all present (ALLKE above 1 % of ALLWK, ALLPD > 0). The
    residual, checked at every increment, is below 2 % of the final ALLWK with the stable increment
    and decays to first order: halving the increment divides it by 2 +- 20 % (module Notes: ALLKE is
    taken at the half step)."""
    r1, wk, ke, pd = bar_balance(1.0)
    assert wk > 0 and pd > 0 and ke > 1e-2 * wk
    assert r1 < 2e-2 * wk
    r2, wk2, _, _ = bar_balance(0.5)
    assert 1.6 < r1 / r2 < 2.4
