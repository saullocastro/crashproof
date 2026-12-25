"""Tests of the four-node shell block :class:`crashproof.explicit.shell4.Shell4`.

Units kg, mm, ms (forces kN, stresses GPa, energies J); steel E = 210 GPa, nu = 0.3,
rho = 7.85e-6 kg/mm^3. The comparisons with OpenRadioss are in ``verif/crash/shell4``; these
tests need no external program and run in a few seconds each.
"""
import math
import os
import sys
import types

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.model import CrashModel, Prescribed, Amplitude, Load  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ShellQEPH, ElasticPlaneStress, thickness_rule  # noqa: E402

E, NU, RHO = 210., 0.3, 7.85e-6
SQ = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0.]])
DIST = np.array([[0, 0, 0], [10, 0, 0], [12, 9, 0], [1, 11, 0.]])


def mat():
    return ElasticPlaneStress(E, NU, RHO)


def rotation(a, b, c):
    """Rotation matrix from three angles (rad), x then y then z"""
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


class _State:
    """Minimal stand-in for the solver in direct calls of ``Shell4.forces``"""

    def __init__(self, X0, u, v, w):
        tt = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)
        self.X0, self.u, self.v, self.w = tt(X0), tt(u), tt(v), tt(w)
        self.nn = len(X0)
        self.dev, self.dtype = torch.device('cpu'), torch.float64
        self.fint = torch.zeros(self.nn, 3, dtype=torch.float64)
        self.mint = torch.zeros(self.nn, 3, dtype=torch.float64)


def _block(conn, X, cls=None, **kw):
    b = (cls or Shell4)(conn, kw.pop('t', 1.0), kw.pop('material', mat()), **kw)
    b.setup(_State(X, 0 * X, 0 * X, 0 * X))
    return b


def _forces(b, X0, u, v, w, dt):
    s = _State(X0, u, v, w)
    b.forces(s, dt)
    return s.fint.numpy(), s.mint.numpy()


# ---------------------------------------------------------------------------------------------
def test_thickness_rule_matches_theory_manual_table():
    """Weights of the Radioss Theory Manual (Forces and Moments Calculation, Table 4), printed
    there with 3-4 digits: tolerance 1e-4."""
    z, wN, wM = thickness_rule(3)
    assert np.allclose(z, [-0.5, 0, 0.5]) and np.allclose(wN, [0.25, 0.5, 0.25])
    assert np.allclose(wM, [-0.0833, 0, 0.0833], atol=1e-4)
    z, wN, wM = thickness_rule(5)
    assert np.allclose(wN, [0.125, 0.25, 0.25, 0.25, 0.125])
    assert np.allclose(wM, [-0.0521, -0.0625, 0, 0.0625, 0.0521], atol=1e-4)
    z, wN, wM = thickness_rule(4)
    assert np.allclose(wM, [-0.0648, -0.0556, 0.0556, 0.0648], atol=1e-4)
    for N in range(2, 11):
        z, wN, wM = thickness_rule(N)
        # exact for a stress linear through the thickness: sum w = 1, sum wM z = 1/12
        assert abs(wN.sum() - 1) < 1e-14 and abs((wM * z).sum() - 1. / 12.) < 1e-14


def test_masses_and_time_step():
    r"""Mass, rotary inertia and time step against closed forms and the OpenRadioss starter.

    The lumped mass is rho t A / 4, rotary inertia m (A/9 + t^2/12) and time step L/c with L =
    max(A/dmax, lmin) and c = sqrt(E/rho), as printed by the OpenRadioss starter for the same 10 x
    10 x 1 element (inertia 2.84126e-2 about the centroid, element time step 1.9334154e-3 ms): exact
    formulas, tolerance 1e-12."""
    b = _block([[0, 1, 2, 3]], SQ)
    m, Ir = b.masses(torch.ones(1, dtype=torch.float64))
    m0 = RHO * 100. / 4.
    assert np.allclose(m.numpy(), m0, rtol=1e-12)
    assert np.allclose(Ir.numpy(), m0 * (100. / 9. + 1. / 12.), rtol=1e-12)
    Ixx = 4 * m0 * 25. + 4 * float(Ir[0])           # about the centroid, as the starter prints
    assert abs(Ixx - 2.8412638888889e-2) < 1e-12
    assert abs(float(b.stable_dt()[0]) - 1.9334154333964e-3) < 1e-12
    # distorted element: L = max(A/dmax, lmin)
    b = _block([[0, 1, 2, 3]], DIST)
    A = 0.5 * abs(12 * 11 - (1 - 10) * 9)
    d = max(math.hypot(12, 9), math.hypot(-9, 11))
    lmin = min(10, math.hypot(2, 9), math.hypot(11, 2), math.hypot(1, 11), d, math.hypot(12, 9))
    assert abs(float(b.char_length()[0]) - max(A / d, lmin)) < 1e-12


@pytest.mark.parametrize('X', [SQ, DIST])
def test_rigid_motion_gives_no_strain_and_no_force(X):
    r"""Rigid velocity fields give zero forces and moments on a flat element, to round-off.

    Rigid translation plus rotation velocity fields (v = V + omega x r, nodal angular velocity
    omega) on an arbitrarily oriented flat element: all strain rates and hourglass rates vanish
    identically (they are linear in v and orthogonal to rigid fields), so the forces are zero to
    round-off: tolerance 1e-12 relative to the forces of a unit strain rate."""
    Q = rotation(0.3, -0.7, 1.1)
    Xr = X @ Q.T + np.array([3., -2., 5.])
    b = _block([[0, 1, 2, 3]], Xr, rotation_correction='none')
    V, om = np.array([0.3, -0.1, 0.7]), np.array([0.2, -0.5, 0.4])
    v = V + np.cross(om, Xr - Xr.mean(0))
    w = np.tile(om, (4, 1))
    f, mm = _forces(b, Xr, 0 * Xr, v, w, 1e-3)
    ref = E * 1. * 10. * 1e-3        # forces of a strain increment 1e-3
    assert np.abs(f).max() < 1e-12 * ref and np.abs(mm).max() < 1e-12 * ref * 10
    assert float(b.eint.abs().max()) < 1e-25


def test_warped_rigid_rotation_ishell4():
    r"""Rigid rotation of a warped element: free of forces with ``ishell = 4``, not with 1.

    A warped element (nodes 2, 4 raised by 0.5) in rigid rotation about an in-plane axis: ishell = 4
    removes the in-plane velocities of the warp (zero forces, tolerance 1e-12 as above); ishell = 1
    does not, and its hourglass control resists the rotation (the known defect of the flat
    Belytschko-Tsay element on warped geometry)."""
    Xw = np.array([[0, 0, 0], [10, 0, 0.5], [10, 10, 0], [0, 10, 0.5]])
    om = np.array([0.3, -0.4, 0.])
    v = np.cross(om, Xw - Xw.mean(0))
    w = np.tile(om, (4, 1))
    ref = E * 10. * 1e-3
    b4 = _block([[0, 1, 2, 3]], Xw, ishell=4, rotation_correction='none')
    f4, m4 = _forces(b4, Xw, 0 * Xw, v, w, 1e-3)
    assert np.abs(f4).max() < 1e-12 * ref and np.abs(m4).max() < 1e-11 * ref
    b1 = _block([[0, 1, 2, 3]], Xw, ishell=1, rotation_correction='none')
    f1, _ = _forces(b1, Xw, 0 * Xw, v, w, 1e-3)
    assert np.abs(f1).max() > 1e-6 * ref


def _run(model, block, every=None):
    s = CrashSolver(model)
    hist = []
    while s.t < model.T * (1 - 1e-12):
        s.step()
        hist.append((s.t, s.E['ALLIE'], s.E['ALLKE'], s.E['ALLHG'], s.E['ALLWK']))
    return s, np.array(hist)


@pytest.mark.parametrize('om', [(0.5, 0., 0.), (0.3, 0.4, 0.), (0., 0., 1.), (0.2, -0.3, 0.5)])
def test_free_spin_large_rotation(om):
    r"""A free element in large rotation keeps its energy and its shape.

    The element spins by 0.5 to 1 rad (T = 1 ms, about 1000 increments; time-step factor 0.5, see
    the free-element note in ``verif/crash/shell4/cases.py``). With the incremental Almansi strain
    the strain energy stays bounded at the level set by the start (the initial velocity omega x r is
    tangent, the half-step chord velocity is not: a strain of order (omega dt)^2): below 1e-5 of the
    kinetic energy and not growing (last half of the run below twice the first tenth). KE + IE is
    conserved to 2e-5 (a spin about a non-principal axis precesses and exchanges a little energy
    with the deformation; the integration error is of the same order); the sides keep their lengths
    to 1e-5 mm (measured up to 4e-6 mm)."""
    om = np.array(om)
    r = SQ - SQ.mean(0)
    b = Shell4([[0, 1, 2, 3]], 1.0, mat())
    m = CrashModel(X0=SQ, rot=np.ones(4, bool), blocks=[b], v0=np.cross(om, r), dt_factor=0.5,
                   w0=np.tile(om, (4, 1)), T=1.0)
    s, h = _run(m, b)
    ke0 = h[0, 2]
    n = len(h)
    assert np.max(h[:, 1]) < 1e-5 * ke0
    assert np.max(h[n // 2:, 1]) < 2 * np.max(h[:n // 10, 1])
    assert np.max(np.abs(h[:, 1] + h[:, 2] - ke0)) < 2e-5 * ke0
    x = (s.X0 + s.u).numpy()
    assert abs(np.linalg.norm(x[1] - x[0]) - 10.) < 1e-5
    assert abs(np.linalg.norm(x[2] - x[0]) - 10 * 2 ** .5) < 1e-5


def _patch_mesh():
    """4 x 4 distorted mesh of a 20 x 20 square (interior nodes moved by up to 15 % of h)"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    'verif', 'crash', 'shell4'))
    from cases import plate
    return plate(4, 20., 0.15)


def test_membrane_patch_distorted():
    """Patch test of the membrane: a linear velocity field on a distorted mesh gives the same
    strain increment in every element, no hourglass rate, and internal forces that cancel at the
    interior nodes (one-point quadrature is exact for constant stress). Round-off: 1e-11."""
    X, conn, edge = _patch_mesh()
    Q = rotation(0.4, 0.2, -0.3)
    Xr = X @ Q.T
    b = _block(conn, Xr, rotation_correction='none')
    G = np.array([[1e-3, 4e-4, 0.], [-2e-4, -5e-4, 0.], [0., 0., 0.]])   # local velocity gradient
    v = (X @ G.T) @ Q.T
    f, mm = _forces(b, Xr, 0 * Xr, v, 0 * v, 1.0)
    de = np.array([1e-3, -5e-4, 4e-4 - 2e-4])
    # resultants in element axes: compare invariants (the element axes differ by element)
    Nexp = E * 1. / (1 - NU ** 2) * np.array([de[0] + NU * de[1], NU * de[0] + de[1], 0.5 * (1 - NU) * de[2]])
    N = b.Nres.numpy()
    tr, trexp = N[:, 0] + N[:, 1], Nexp[0] + Nexp[1]
    det = N[:, 0] * N[:, 1] - N[:, 2] ** 2
    detexp = Nexp[0] * Nexp[1] - Nexp[2] ** 2
    assert np.allclose(tr, trexp, rtol=1e-11) and np.allclose(det, detexp, rtol=1e-10)
    assert float(b.ehg.abs().max()) < 1e-20
    inner = [k for k in range(len(X)) if k not in set(edge)]
    assert np.abs(f[inner]).max() < 1e-11 * np.abs(f).max()


def test_bending_patch_distorted():
    r"""Bending patch test on a distorted mesh against the exact constant moments.

    With the transverse shear switched off, the angular velocity field omega_y = k1 x + k3 y,
    omega_x = -k2 y gives the constant curvature rates (k1, k2, k3) in every element of the
    distorted mesh, and the moments cancel at the interior nodes. Round-off: 1e-11."""
    X, conn, edge = _patch_mesh()
    b = _block(conn, X, shear_factor=0., rotation_correction='none', hr=0.)
    k1, k2, k3 = 1e-3, -4e-4, 3e-4
    w = np.zeros_like(X)
    w[:, 1] = k1 * X[:, 0] + k3 * X[:, 1]
    w[:, 0] = -k2 * X[:, 1]
    f, mm = _forces(b, X, 0 * X, 0 * X, w, 1.0)
    D = E / (12 * (1 - NU ** 2))
    Mexp = D * np.array([k1 + NU * k2, NU * k1 + k2, 0.5 * (1 - NU) * k3])
    M = b.Mres.numpy()
    tr = M[:, 0] + M[:, 1]
    det = M[:, 0] * M[:, 1] - M[:, 2] ** 2
    assert np.allclose(tr, Mexp[0] + Mexp[1], rtol=1e-11)
    assert np.allclose(det, Mexp[0] * Mexp[1] - Mexp[2] ** 2, rtol=1e-10)
    inner = [k for k in range(len(X)) if k not in set(edge)]
    assert np.abs(mm[inner]).max() < 1e-11 * np.abs(mm).max()


@pytest.mark.parametrize('X', [SQ, DIST])
def test_hourglass_modes_of_free_element_are_resisted(X):
    r"""Every hourglass mode of a free element is resisted, with the total energy conserved.

    The element is given each hourglass pattern of velocity (membrane x, y, out-of-plane z,
    rotations about x, y): the hourglass energy becomes positive and the total energy is conserved
    (no external work; the viscous part dissipates into ALLHG, counted in ALLIE): KE + IE stays
    within 1e-2 of the initial KE, the start-up error of the first half step, of order (omega dt)^2
    = 5e-3 for the membrane mode (omega = 73 rad/ms, dt = 1e-3 ms). The rotational modes have only
    the viscous resistance (as in OpenRadioss)."""
    G = np.array([1., -1., 1., -1.])
    for mode in range(5):
        v0, w0 = np.zeros((4, 3)), np.zeros((4, 3))
        if mode < 3:
            v0[:, mode] = 0.05 * G
        else:
            w0[:, mode - 3] = 0.005 * G
        b = Shell4([[0, 1, 2, 3]], 1.0, mat())
        m = CrashModel(X0=X, rot=np.ones(4, bool), blocks=[b], v0=v0, w0=w0, T=0.2, dt_factor=0.5)
        s, h = _run(m, b)
        assert h[-1, 3] > 0, mode
        assert np.max(np.abs(h[:, 1] + h[:, 2] - h[0, 2])) < 1e-2 * h[0, 2], mode


def test_cantilever_tip_load_against_beam_theory():
    r"""Cantilever strip with a tip load against beam theory with shear.

    Strip L = 50, b = 10, t = 2 mm, 5 x 1 elements, tip load P = 0.01 kN on the two tip nodes,
    ramped smoothly over 15 ms (10 periods of the first mode, 1.5 ms) then held: tip deflection P
    L^3 / (3 E I) (1 + shear: 3 E I/(k G A L^2) ~ 1e-3), I = b t^3 / 12. The one-point element is
    exact for constant curvature; with a moment linear along the strip the coarse mesh is 1.5 %
    stiff, the dynamic residue of the ramp is ~0.5 %: tolerance 3 %."""
    L, B, t, n = 50., 10., 2., 5
    xs = np.linspace(0, L, n + 1)
    X = np.array([[x, y, 0.] for x in xs for y in (0., B)])
    conn = np.array([[2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1] for i in range(n)])
    P = 0.01
    b = Shell4(conn, t, mat())
    amp = Amplitude('smooth', T=15.)
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[b],
                   prescribed=[Prescribed(np.array([0, 1]), (0, 1, 2, 3, 4, 5))],
                   loads=[Load(np.array([2 * n, 2 * n + 1]), 2, P / 2, amp)], T=20.)
    s = CrashSolver(m)
    tip = []
    while s.t < m.T * (1 - 1e-12):
        s.step()
        if s.t > 15.:
            tip.append(float(s.u[2 * n:, 2].mean()))
    I = B * t ** 3 / 12
    G = E / (2 * (1 + NU))
    d = P * L ** 3 / (3 * E * I) + P * L / (5. / 6. * G * B * t)
    assert abs(np.mean(tip) / d - 1) < 0.03, np.mean(tip) / d


def test_clamped_plate_uniform_load():
    r"""Clamped square plate under uniform load against the Kirchhoff centre deflection.

    Plate a = 100 mm, t = 2 mm, uniform load q = 1e-6 kN/mm^2 as nodal forces on an 8 x 8 mesh,
    ramped smoothly over 6 ms (11 periods) then held 2 ms: centre deflection against the Kirchhoff
    series solution of the clamped square plate w = 0.00126 q a^4 / D, Mindlin correction ~1 % for
    a/t = 50. Coarse-mesh error of the one-point element and the dynamic residue: tolerance 6 %."""
    a, t, n = 100., 2., 8
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    'verif', 'crash', 'shell4'))
    from cases import plate
    X, conn, edge = plate(n, a, 0.)
    q = 1e-6
    h = a / n
    inner = np.array([k for k in range(len(X)) if k not in set(edge)])
    b = Shell4(conn, t, mat())
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[b],
                   prescribed=[Prescribed(edge, (0, 1, 2, 3, 4, 5))],
                   loads=[Load(inner, 2, q * h * h, Amplitude('smooth', T=6.))], T=8.)
    s = CrashSolver(m)
    c = (n // 2) * (n + 1) + n // 2
    wc = []
    while s.t < m.T * (1 - 1e-12):
        s.step()
        if s.t > 6.:
            wc.append(float(s.u[c, 2]))
    D = E * t ** 3 / (12 * (1 - NU ** 2))
    wk = 0.00126 * q * a ** 4 / D
    assert abs(np.mean(wc) / wk - 1) < 0.06, np.mean(wc) / wk


def test_j2_johnson_cook_points_and_progressive_erosion():
    r"""J2 Johnson-Cook points in membrane tension, then the progressive erosion of the element.

    Membrane tension of one element with the J2 Johnson-Cook material of
    :mod:`crashproof.explicit.plane_stress` (a = 0.3 GPa, b = 0.4 GPa, n = 0.3, eps_max = 0.02):
    (i) before failure the membrane force per unit length equals t times the stress of the
    points, which is the same at all five (pure membrane state, round-off 1e-12); (ii) after the
    first failed point the element factor is 0.8, 0.64, ... and the element is deleted once it
    falls below 0.1 (12 increments), then gives no force."""
    from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening
    mj = J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(0.3, 0.4, 0.3, eps_max=0.02))
    b = Shell4([[0, 1, 2, 3]], 1.0, mj)
    amp = Amplitude('table', t=np.array([0., 0.01, 100.]), f=np.array([0., 1., 1.]))
    m = CrashModel(X0=SQ, rot=np.ones(4, bool), blocks=[b], T=0.6,
                   prescribed=[Prescribed(np.array([0, 3]), (0,)), Prescribed(np.array([0]), (1,)),
                               Prescribed(np.arange(4), (2, 3, 4, 5)),
                               Prescribed(np.array([1, 2]), (0,), 'velocity', 0.5, amp)])
    s = CrashSolver(m)
    offs = []
    while s.t < m.T * (1 - 1e-12):
        s.step()
        offs.append(float(b.off[0]))
        if offs[-1] == 1.:
            assert torch.allclose(b.Nres[0], b.sig[0, 2], rtol=1e-12, atol=1e-15)
            assert torch.allclose(b.sig[0], b.sig[0, 2].expand(5, 3), rtol=1e-12, atol=1e-15)
    offs = np.array(offs)
    k = int(np.argmax(offs < 1.))
    assert k > 0 and abs(offs[k] - 0.8) < 1e-14
    assert np.allclose(offs[k:k + 10], 0.8 ** np.arange(1, 11), rtol=1e-12)
    assert offs[k + 10] < 0.1 and offs[k + 11] == 0. and not bool(b.active[0])
    s.step()
    assert float(s.fint.abs().max()) == 0. and float(s.mint.abs().max()) == 0.


# ---------------------------------------------------------------------------------------------
# QEPH (Ishell = 24)
WARP = np.array([[0, 0, 0], [10, 0, 0.5], [10, 10, 0], [0, 10, 0.5]])


def test_qeph_masses_and_time_step():
    r"""QEPH mass and inertia against closed forms, time step against the OpenRadioss starter.

    The mass is rho t A / 4, rotary inertia m (A + t^2)/12; time step of the 10 x 10 x 1 square with
    the default damping (dn = dm = 0.015) as printed by the OpenRadioss starter for Ishell = 24
    (1.7037411172872e-3 ms): agreement 2.5e-8 (tolerance 1e-7; the starter rounds a constant or the
    sound speed differently)."""
    b = _block([[0, 1, 2, 3]], SQ, cls=ShellQEPH)
    m, Ir = b.masses(torch.ones(1, dtype=torch.float64))
    m0 = RHO * 100. / 4.
    assert np.allclose(m.numpy(), m0, rtol=1e-12)
    assert np.allclose(Ir.numpy(), m0 * (100. + 1.) / 12., rtol=1e-12)
    assert abs(float(b.stable_dt()[0]) / 1.7037411172872e-3 - 1.) < 1e-7


@pytest.mark.parametrize('X', [SQ, DIST, WARP])
def test_qeph_rigid_motion_gives_no_force(X):
    r"""Rigid velocity fields give no forces on a flat, distorted or warped QEPH element.

    Rigid translation and rotation velocities on an arbitrarily oriented element (flat, distorted,
    warped): the rates vanish (for the warped element after the projection of Belytschko and
    Leviathan), forces below 1e-12 of those of a unit strain rate. The half-step rotation of the
    velocities leaves a strain of order (omega dt)^2: dt = 1e-9, and the membrane damping (a stress
    proportional to that strain over dt) is off."""
    Q = rotation(0.3, -0.7, 1.1)
    Xr = X @ Q.T + np.array([3., -2., 5.])
    b = _block([[0, 1, 2, 3]], Xr, cls=ShellQEPH, dm=0.)
    V, om = np.array([0.3, -0.1, 0.7]), np.array([0.2, -0.5, 0.4])
    v = V + np.cross(om, Xr - Xr.mean(0))
    w = np.tile(om, (4, 1))
    f, mm = _forces(b, Xr, 0 * Xr, v, w, 1e-9)
    ref = E * 1. * 10. * 1e-3
    assert np.abs(f).max() < 1e-12 * ref and np.abs(mm).max() < 1e-11 * ref


def test_qeph_warped_without_projection_resists_rigid_rotation():
    """Without the projection the same warped element resists a rigid rotation (the reason
    for the projection)."""
    om = np.array([0.3, -0.4, 0.])
    v = np.cross(om, WARP - WARP.mean(0))
    b = _block([[0, 1, 2, 3]], WARP, cls=ShellQEPH, projection=False)
    f, _ = _forces(b, WARP, 0 * WARP, v, np.tile(om, (4, 1)), 1e-3)
    assert np.abs(f).max() > 1e-6 * E * 10. * 1e-3


def test_qeph_power_is_exact():
    """Nodal forces are the transpose of the rate operator: for random velocities and a
    random state, sum(f . v + m . w) equals the power of the generalised forces (A N, A M,
    A Q, F_hg) on the 14 rates, to round-off (1e-12), flat and warped (with the projection)."""
    rng = np.random.default_rng(3)
    for X in (DIST, WARP):
        b = _block([[0, 1, 2, 3]], X, cls=ShellQEPH, dm=0.)
        # load a state: one increment with random velocities
        _forces(b, X, 0 * X, rng.normal(size=(4, 3)), rng.normal(size=(4, 3)) * 0.01, 1e-3)
        v, w = rng.normal(size=(4, 3)), rng.normal(size=(4, 3)) * 0.01
        x0 = torch.as_tensor(X[None], dtype=torch.float64)
        g = b._geom(x0)
        B = b._bmatrix(g)
        R = g['R'][0].numpy()
        xl = torch.as_tensor(np.concatenate((v @ R.T, w @ R.T), 1)[None], dtype=torch.float64)
        if not bool(g['flat'][0]):
            W = b._rigid_basis(g)
            xl = b._project(W, xl, ~g['flat'])
        r = torch.einsum('ekin,ein->ek', B, xl)[0].numpy()
        F = torch.randn(1, 14, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
        fl = torch.einsum('ekin,ek->ein', B, F)
        if not bool(g['flat'][0]):
            fl = b._project(W, fl, ~g['flat'])
        P1 = float((fl[0].numpy() * xl[0].numpy()).sum())
        P2 = float((F[0].numpy() * r).sum())
        assert abs(P1 - P2) < 1e-12 * np.abs(F.numpy()).sum() * np.abs(r).max()


def test_qeph_membrane_and_bending_patch_distorted():
    r"""QEPH membrane and bending patch tests on a distorted mesh.

    On the 4 x 4 mesh (membrane damping off, transverse shear off for bending): linear velocity
    fields give the exact constant strain and curvature increments in every element, zero
    hourglass rates, and forces and moments that cancel at the interior nodes (round-off 1e-11).
    The moments are compared with the exact values, the membrane stresses are not."""
    X, conn, edge = _patch_mesh()
    inner = [k for k in range(len(X)) if k not in set(edge)]
    b = _block(conn, X, cls=ShellQEPH, dm=0.)
    G = np.array([[1e-3, 4e-4, 0.], [-2e-4, -5e-4, 0.], [0., 0., 0.]])
    f, mm = _forces(b, X, 0 * X, X @ G.T, 0 * X, 1e-9)
    assert float(b.estab.abs().max()) < 1e-30 and float(b.hgs.abs().max()) < 1e-20
    assert np.abs(f[inner]).max() < 1e-11 * np.abs(f).max()
    b = _block(conn, X, cls=ShellQEPH, dm=0., shear_factor=0.)
    k1, k2, k3 = 1e-3, -4e-4, 3e-4
    w = np.zeros_like(X)
    w[:, 1] = k1 * X[:, 0] + k3 * X[:, 1]
    w[:, 0] = -k2 * X[:, 1]
    f, mm = _forces(b, X, 0 * X, 0 * X, w, 1.0)
    D = E / (12 * (1 - NU ** 2))
    Mexp = D * np.array([k1 + NU * k2, NU * k1 + k2, 0.5 * (1 - NU) * k3])
    M = b.Mres.numpy()          # element axes differ by element: compare invariants
    assert np.allclose(M[:, 0] + M[:, 1], Mexp[0] + Mexp[1], rtol=1e-11)
    assert np.allclose(M[:, 0] * M[:, 1] - M[:, 2] ** 2, Mexp[0] * Mexp[1] - Mexp[2] ** 2, rtol=1e-10)
    assert float(b.hgs[:, 4:8].abs().max()) < 1e-12 * E
    assert np.abs(mm[inner]).max() < 1e-11 * np.abs(mm).max()


@pytest.mark.parametrize('X', [SQ, DIST])
def test_qeph_hourglass_modes_are_stiff(X):
    r"""QEPH stores elastic energy in every hourglass mode of a free element.

    The element is given each hourglass pattern of velocity (membrane x, y, out-of-plane z,
    rotations about x, y): the physical stabilisation stores elastic energy in every mode,
    rotational ones included (unlike the perturbation control of Shell4), and the energy is
    conserved: KE + IE within 0.1 of the initial KE. The hourglass frequencies are high (omega dt up
    to 0.55 at the time-step factor 0.5), and the kinetic energy of the full-step velocity differs
    from the energy that central differences conserve by (omega dt)^2/4 of the elastic energy (8 %
    here, measured 6 % at most)."""
    G = np.array([1., -1., 1., -1.])
    for mode in range(5):
        v0, w0 = np.zeros((4, 3)), np.zeros((4, 3))
        if mode < 3:
            v0[:, mode] = 0.05 * G
        else:
            w0[:, mode - 3] = 0.005 * G
        b = ShellQEPH([[0, 1, 2, 3]], 1.0, mat())
        m = CrashModel(X0=X, rot=np.ones(4, bool), blocks=[b], v0=v0, w0=w0, T=0.1, dt_factor=0.5)
        s = CrashSolver(m)
        emax = 0.
        while s.t < m.T * (1 - 1e-12):
            s.step()
            emax = max(emax, float(b.estab.sum()))
        ke0 = 0.5 * float((s.mass[:, None] * torch.as_tensor(v0) ** 2).sum()
                          + (s.Ir[:, None] * torch.as_tensor(w0) ** 2).sum())
        assert emax > 0.1 * ke0, mode
        assert abs(s.E['ALLIE'] + s.E['ALLKE'] - ke0) < 0.1 * ke0, mode


def test_qeph_free_spin_of_warped_element():
    """Warped element spinning freely by 0.5 rad about an in-plane axis (T = 1 ms): with the
    projection the strain energy stays below 1e-4 of the kinetic energy and KE + IE is
    conserved to 1e-4."""
    om = np.array([0.3, 0.4, 0.])
    r = WARP - WARP.mean(0)
    b = ShellQEPH([[0, 1, 2, 3]], 1.0, mat())
    m = CrashModel(X0=WARP, rot=np.ones(4, bool), blocks=[b], v0=np.cross(om, r), dt_factor=0.5,
                   w0=np.tile(om, (4, 1)), T=1.0)
    s, h = _run(m, b)
    ke0 = h[0, 2]
    assert np.max(h[:, 1]) < 1e-4 * ke0
    assert np.max(np.abs(h[:, 1] + h[:, 2] - ke0)) < 1e-4 * ke0


def test_qeph_cantilever_tip_load_against_beam_theory():
    """The cantilever of :func:`test_cantilever_tip_load_against_beam_theory` with QEPH: tip
    deflection within 3 % of beam theory (the physical stabilisation makes the coarse strip
    close to exact for a linear moment)."""
    L, B, t, n = 50., 10., 2., 5
    xs = np.linspace(0, L, n + 1)
    X = np.array([[x, y, 0.] for x in xs for y in (0., B)])
    conn = np.array([[2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1] for i in range(n)])
    P = 0.01
    b = ShellQEPH(conn, t, mat())
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[b],
                   prescribed=[Prescribed(np.array([0, 1]), (0, 1, 2, 3, 4, 5))],
                   loads=[Load(np.array([2 * n, 2 * n + 1]), 2, P / 2, Amplitude('smooth', T=15.))],
                   T=20.)
    s = CrashSolver(m)
    tip = []
    while s.t < m.T * (1 - 1e-12):
        s.step()
        if s.t > 15.:
            tip.append(float(s.u[2 * n:, 2].mean()))
    I = B * t ** 3 / 12
    G = E / (2 * (1 + NU))
    d = P * L ** 3 / (3 * E * I) + P * L / (5. / 6. * G * B * t)
    assert abs(np.mean(tip) / d - 1) < 0.03, np.mean(tip) / d


def test_qeph_plastic_hourglass_factors():
    r"""Plastic factors of the QEPH stabilisation against their exact formulas.

    With J2 Johnson-Cook points, in uniaxial tension of one element beyond yield the factor is the
    mean of E_t/E = H/(H + E), H at the plastic strain of the start of the increment, and the yield
    stress the mean flow stress of the start (exact formulas, round-off 1e-14). At zero plastic
    strain, where H is infinite, the slope is that at 1e-7. An elastic material has none."""
    from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening
    h = JohnsonCookHardening(0.3, 0.4, 0.3)
    amp = Amplitude('table', t=np.array([0., 0.01, 100.]), f=np.array([0., 1., 1.]))
    b = ShellQEPH([[0, 1, 2, 3]], 1.0, J2JohnsonCookPlaneStress(E, NU, RHO, h), dm=0.)
    m = CrashModel(X0=SQ, rot=np.ones(4, bool), blocks=[b], T=0.1,
                   prescribed=[Prescribed(np.array([0, 3]), (0,)), Prescribed(np.array([0]), (1,)),
                               Prescribed(np.arange(4), (2, 3, 4, 5)),
                               Prescribed(np.array([1, 2]), (0,), 'velocity', 0.5, amp)])
    s = CrashSolver(m)
    for _ in range(40):
        s.step()
    ep = b._sv_old[0, :, 0]
    assert bool((b.sv[0, :, 0] > ep).all()) and float(ep.min()) > 1e-6
    Ht = 0.3 * 0.4 * ep ** (0.3 - 1.)
    lm, flow, sy = b._plastic_factors()
    assert bool(flow[0])
    assert abs(float(lm[0]) - float((Ht / (Ht + E)).mean())) < 1e-14
    assert abs(float(sy[0]) - float((0.3 + 0.4 * ep ** 0.3).mean())) < 1e-14
    b._sv_old = 0. * b._sv_old
    H0 = 0.3 * 0.4 * 1e-7 ** (0.3 - 1.)
    lm, _, sy = b._plastic_factors()
    assert abs(float(lm[0]) - H0 / (H0 + E)) < 1e-14 and abs(float(sy[0]) - 0.3) < 1e-14
    b = ShellQEPH([[0, 1, 2, 3]], 1.0, ElasticPlaneStress(E, NU, RHO))
    b.setup(types.SimpleNamespace(dev='cpu', dtype=torch.float64, nn=4, X0=torch.as_tensor(SQ)))
    assert b._plastic_factors() is None


def test_qeph_hourglass_loading_rule():
    r"""Factors of the hourglass increments: loading, unloading and saturation (rule of the Notes).

    Five elements with given trial stresses, work signs and plastic factors, exact values: the mean
    tangent ratio (membrane) and 1e-3 (bending) while points flow, 1 when the stresses unload, 1 while
    nothing yields, and max(1 - Qm, 1e-3) and 1e-3 where only the criterion is exceeded.  The first
    element has the state of an OpenRadioss single-element run (two of five points flowing, H = E/5),
    whose measured membrane factor is 0.667 in loading and 1.000 in unloading."""
    b = ShellQEPH([[0, 1, 2, 3]], 1.0, ElasticPlaneStress(E, NU, RHO))
    b.thk = torch.ones(5, dtype=torch.float64)
    z = torch.zeros(5, 3, dtype=torch.float64)
    S = torch.zeros(5, 8, dtype=torch.float64)
    S[3:, 0], S[3:, 4] = 0.5, 4.               # X = 0.5 (membrane), 2 (bending, z = t/2), Y = 0
    qm = 0.722 * 0.25
    assert qm + 0.282 * 4. > 1.
    T, F = True, False
    lm = torch.tensor([(3. + 2. / 6.) / 5., 2. / 3., 1., 1., 1.], dtype=torch.float64)
    flow, one = torch.tensor([T, T, F, F, F]), torch.ones(5, dtype=torch.float64)
    w = torch.tensor([1., -1., 1., 1., -1.], dtype=torch.float64)
    fm, fb = b._hourglass_factors(S, z, z, w, w, lm, flow, one)
    assert torch.allclose(fm, torch.tensor([2. / 3., 1., 1., 1. - qm, 1.], dtype=torch.float64), rtol=1e-14)
    assert torch.allclose(fb, torch.tensor([1e-3, 1., 1., 1e-3, 1.], dtype=torch.float64), rtol=1e-14)
    # work exactly zero is loading; shear (0, 1) and twist (2, 3) stresses enter as 3 (d0^2 + d1^2)
    Sd = torch.tensor([[0.1, 0.2, 0.4, 0.6]], dtype=torch.float64).expand(5, 4)
    fm, _ = b._hourglass_factors(S, z, z, 0. * w, w, lm, flow, one, Sd)
    assert abs(float(fm[0]) - 2. / 3.) < 1e-14
    assert abs(float(fm[3]) - (1. - 0.722 * (0.25 + 3. * 0.05))) < 1e-14
    Q0, Q1 = (b._hourglass_criterion(S, z, z, one, x)[0][3] for x in (None, Sd))
    assert abs(float(Q1 - Q0) - 3. * (0.722 * 0.05 + 0.282 * 0.13)) < 1e-14


@pytest.mark.parametrize('mode, weight, radioss', [('membrane', 0.722, 0.9985),
                                                   ('bending', 0.282, 1.5971)])
def test_qeph_hourglass_saturation(mode, weight, radioss):
    r"""Hourglass stress of an element driven only in one hourglass mode, perfect plasticity.

    The stress at the edge (eta = 1, z = t/2 in bending) grows elastically and stops where the
    criterion of the element reaches 1: S = sy / sqrt(w (1 + nu + nu^2)), w the weight of the
    membrane or bending hourglass stresses. The increments are 1/400 of the drive, the last elastic
    one is lost in bending (tolerance 1 %). OpenRadioss (single-element run, nu = 0.3) stops at 0.9985
    and 1.5971 times the yield stress: within 1 % too."""
    from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening
    sy, a, t, n = 0.3, 10., 1., 400
    b = ShellQEPH([[0, 1, 2, 3]], t, J2JohnsonCookPlaneStress(E, 0.3, RHO, JohnsonCookHardening(sy)), dn=0.,
                  dm=0.)
    X = torch.tensor([[-5., -5., 0.], [5., -5., 0.], [5., 5., 0.], [-5., 5., 0.]], dtype=torch.float64)
    b.setup(types.SimpleNamespace(dev='cpu', dtype=torch.float64, nn=4, X0=X))
    g = torch.tensor([1., -1., 1., -1.], dtype=torch.float64)
    eps, dt = 4. * sy / E, 1. / n                     # edge strain of the whole drive
    z = lambda: torch.zeros(4, 3, dtype=torch.float64)
    v, w, u = z(), z(), z()
    if mode == 'membrane':
        v[:, 0] = g * eps * a / 2.
    else:
        w[:, 1] = g * eps * a / t
    for _ in range(n):
        u = u + v * dt
        s = types.SimpleNamespace(X0=X, u=u, v=v, w=w, fint=z(), mint=z())
        b.forces(s, dt)
    if mode == 'membrane':       # generalised force t A/3 (2/a) S
        S = float((g * s.fint[:, 0]).sum()) / (t * a * a / 3. * 2. / a)
    else:                        # t^3/12 A/3 (2/a) S 2/t
        S = float((g * s.mint[:, 1]).sum()) / (t ** 3 / 12. * a * a / 3. * 2. / a) * t / 2.
    exact = 1. / np.sqrt(weight * (1. + 0.3 + 0.09))
    assert abs(S / sy - exact) < 0.01 * exact
    assert abs(S / sy - radioss) < 0.01 * radioss


def test_rotation_correction_radioss_ishell1():
    r"""Strain left by a rigid rotation with ``rotation_correction = 'radioss'``, closed form.

    ``rotation_correction = 'radioss'`` (OpenRadioss ``Ishell = 1``): a rectangle (20 x 12, elastic,
    N = 1) turned rigidly by theta = 0.02 about the x axis in one increment, velocities (x_end -
    x_start)/dt, axes of the end configuration. The strain increment is H_yy - H_zy^2 = (1 - cos
    theta) - sin^2 theta, exactly (-theta^2/2 to leading order), so N_yy = t A11 and N_xx = t nu A11
    times it (tolerance 1e-10 relative); 'full' (incremental Almansi strain) gives zero to
    round-off."""
    Xr = np.array([[0, 0, 0], [20, 0, 0], [20, 12, 0], [0, 12, 0.]])
    th, dt, t = 0.02, 1e-3, 1.0
    c = Xr.mean(0)
    Q = rotation(th, 0., 0.)
    Xe = (Xr - c) @ Q.T + c
    v = (Xe - Xr) / dt
    w = np.tile([th / dt, 0., 0.], (4, 1))
    A11 = E / (1. - NU ** 2)
    de = (1. - math.cos(th)) - math.sin(th) ** 2
    b = _block([[0, 1, 2, 3]], Xr, N=1, rotation_correction='radioss')
    _forces(b, Xr, Xe - Xr, v, w, dt)
    Nr = b.Nres[0].numpy()
    assert abs(Nr[1] - t * A11 * de) < 1e-10 * abs(t * A11 * de)
    assert abs(Nr[0] - t * NU * A11 * de) < 1e-10 * abs(t * A11 * de)
    assert abs(Nr[2]) < 1e-10 * abs(t * A11 * de)
    bf = _block([[0, 1, 2, 3]], Xr, N=1, rotation_correction='full')
    _forces(bf, Xr, Xe - Xr, v, w, dt)
    assert np.abs(bf.Nres[0].numpy()).max() < 1e-12 * abs(t * A11 * de)


def test_radioss_return_map_first_yield():
    r"""The OpenRadioss return map (``Iplas = 1``) against the converged one at first yield.

    J2 Johnson-Cook point (a 337, b 343 MPa, n 0.41, aluminium), uniaxial-stress strain increment of
    twice the yield strain from a virgin state: ``return_map = 'converged'`` ends on the yield
    surface (1e-10); ``'radioss'`` (OpenRadioss Iplas = 1: two Newton updates with the hardening
    slope at the plastic strain of the start plus 1e-7) underestimates the plastic strain and leaves
    the stress outside (above the flow stress by more than 5 %). From a plastic strain of 0.05,
    where the slope varies slowly, with an increment of 0.2 yield strains, both agree to 1e-6
    (stress, flow stress) and 1e-5 (plastic strain increment)."""
    from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress
    Ea, nua = 70000., 0.3
    mk = lambda rm: J2JohnsonCookPlaneStress.from_radioss(Ea, nua, 2.7e-9, iplas=1, a=337., b=343.,
                                                          n=0.41, return_map=rm)
    tt = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)
    ey = 337. / Ea
    deps = tt([[2. * ey, -nua * 2. * ey, 0.]])
    res = {}
    for rm in ('converged', 'radioss'):
        m = mk(rm)
        for ep0 in (0., 0.05):
            sv = tt([[ep0, 0., 337.]])
            sig0 = tt([[337. + 343. * ep0 ** 0.41, 0., 0.]]) if ep0 else tt([[0., 0., 0.]])
            sig, sv1, _, _ = m.update(deps if ep0 == 0. else 0.1 * deps, sig0, sv, 1e-3)
            s = sig[0].numpy()
            sb = math.sqrt(s[0] ** 2 + s[1] ** 2 - s[0] * s[1] + 3 * s[2] ** 2)
            sy = 337. + 343. * float(sv1[0, 0]) ** 0.41
            res[rm, ep0] = (sb, sy, float(sv1[0, 0]) - ep0)
    sb, sy, _ = res['converged', 0.]
    assert abs(sb - sy) < 1e-10 * sy
    sb, sy, dep = res['radioss', 0.]
    assert sb > 1.05 * sy and dep < res['converged', 0.][2]
    for k, tol in ((0, 1e-6), (1, 1e-6), (2, 1e-5)):
        assert abs(res['radioss', 0.05][k] - res['converged', 0.05][k]) < tol * abs(res['converged', 0.05][k])


# ---------------------------------------------------------------------------------------------
# drilling penalty (drilling = 1: the drill stiffness of Abaqus/Explicit S4R and S4RS)
def _kdrill(X, t):
    A = 0.5 * np.linalg.norm(np.cross(X[2] - X[0], X[3] - X[1]))
    G = E / (2. * (1. + NU))
    return 5. / 6. * G * t ** 3 * A / (2. * (A + 10. * t * t))


@pytest.mark.parametrize('cls', [Shell4, ShellQEPH])
@pytest.mark.parametrize('X', [SQ, DIST])
@pytest.mark.parametrize('t', [1., 2.])
def test_drilling_penalty_law(cls, X, t):
    r"""Drilling moment and energy of one rotated node against the closed-form stiffness.

    A rotation rate about the normal at one node, all other velocities zero: moment k w dt at that
    node only, k = kappa G t^3 A / (2 (A + 10 t^2)) (the law identified on Abaqus/Explicit S4R and
    S4RS single elements to 1e-6, verif/crash/shell4/drill_element.py); the in-plane forces balance
    the moment (no net force, no net moment about the normal)."""
    b = _block([[0, 1, 2, 3]], X, cls=cls, drilling=1., t=t)
    w = np.zeros((4, 3))
    w[0, 2] = 0.3
    dt = 1e-3
    f, mm = _forces(b, X, 0 * X, 0 * X, w, dt)
    k = _kdrill(X, t)
    assert np.allclose(b.mdr[0].numpy(), [k * 0.3 * dt, 0., 0., 0.], rtol=1e-12, atol=1e-18)
    assert np.allclose(mm[:, 2], b.mdr[0].numpy(), rtol=1e-12, atol=1e-18)
    assert np.abs(mm[:, :2]).max() < 1e-12 * k * 0.3 * dt
    assert np.abs(f.sum(0)).max() < 1e-12 * np.abs(f).max()
    xc = X - X.mean(0)
    torque = (xc[:, 0] * f[:, 1] - xc[:, 1] * f[:, 0]).sum() + mm[:, 2].sum()
    assert abs(torque) < 1e-12 * k * 0.3 * dt
    assert abs(float(b.edrill[0]) - 0.5 * k * (0.3 * dt) ** 2) < 1e-12 * k * (0.3 * dt) ** 2


@pytest.mark.parametrize('cls', [Shell4, ShellQEPH])
@pytest.mark.parametrize('X', [DIST, WARP])
def test_drilling_rigid_motion_is_free(cls, X):
    """Rigid translations and rotations about any axis (in-plane rotation with the same nodal
    rotation about the normal, flat and warped) give no drilling moment and no drilling energy
    (1e-13 of the moment of a 1 rad/ms mismatch)."""
    Q = rotation(0.3, -0.5, 0.8)
    Xr = X @ Q.T
    rng = np.random.default_rng(5)
    for _ in range(3):
        V, Om = rng.normal(size=3), rng.normal(size=3)
        v = V + np.cross(Om, Xr - Xr.mean(0))
        w = np.tile(Om, (4, 1))
        b = _block([[0, 1, 2, 3]], Xr, cls=cls, drilling=1.)
        _forces(b, Xr, 0 * Xr, v, w, 1e-6)
        k = _kdrill(X, 1.)
        assert float(b.mdr.abs().max()) < 1e-13 * k * 1e-6
        assert abs(float(b.edrill.sum())) < 1e-13 * k * 1e-12


@pytest.mark.parametrize('cls', [Shell4, ShellQEPH])
def test_drilling_membrane_patch(cls):
    r"""Membrane patch test with the drilling penalty.

    A linear velocity field on the distorted 4 x 4 mesh (rotated in space) with the nodal rotation
    rate about the normal equal to the spin of the field leaves no drilling moment, and the internal
    forces and moments cancel at the interior nodes (1e-10). QEPH uses the velocities of the
    increment for the spin (not those rotated back by half the rotation of the element, which differ
    by second-order terms)."""
    X, conn, edge = _patch_mesh()
    Q = rotation(0.4, 0.2, -0.3)
    Xr = X @ Q.T
    kw = dict(rotation_correction='none') if cls is Shell4 else dict(dm=0.)
    b = _block(conn, Xr, cls=cls, drilling=1., **kw)
    G = np.array([[1e-3, 4e-4, 0.], [-2e-4, -5e-4, 0.], [0., 0., 0.]])
    v = (X @ G.T) @ Q.T
    spin = 0.5 * (G[1, 0] - G[0, 1])
    w = np.tile(Q @ np.array([0., 0., spin]), (len(X), 1))
    dt = 1e-9      # small: QEPH rotates the velocities back by half the increment rotation
    f, mm = _forces(b, Xr, 0 * Xr, v, w, dt)
    assert float(b.mdr.abs().max()) < 1e-13 * _kdrill(SQ, 1.) * 1e-3 * dt
    inner = [k for k in range(len(X)) if k not in set(edge)]
    assert np.abs(f[inner]).max() < 1e-10 * np.abs(f).max()
    assert np.abs(mm[inner]).max() < 1e-10 * np.abs(f).max() * 5.


@pytest.mark.parametrize('cls', [Shell4, ShellQEPH])
def test_drilling_energy_balance_free_element(cls):
    r"""The drilling penalty keeps the energy balance and the time step of a free element.

    The distorted element starts with initial velocities in all hourglass modes and rotation rates
    about the normal at the nodes: with the drilling penalty the drilling moments exchange energy
    with the motion (drilling energy above 0.1 % of the kinetic energy), the run stays stable at the
    time step without drilling (dt not changed by the penalty), and the drilling term adds less than
    1e-4 of the initial kinetic energy to the error of the energy balance ALLKE + ALLIE - ALLWK =
    ALLKE(0) (QEPH with dn = dm = 0; the balance error of the block itself, 5e-2 for QEPH and 5e-4
    for Shell4 in this violent free oscillation, is unchanged)."""
    G = np.array([1., -1., 1., -1.])
    v0 = np.zeros((4, 3))
    v0[:, 0], v0[:, 1], v0[:, 2] = 0.05 * G, -0.03 * G, 0.05 * G
    w0 = np.zeros((4, 3))
    w0[:, 0], w0[:, 1] = 0.004 * G, -0.003 * G
    w0[:, 2] = 0.004 * np.array([1., 0.5, -0.7, 0.2]) + 0.002 * G
    kw = dict(dn=0., dm=0.) if cls is ShellQEPH else dict(hg_energy='trapezoid')
    res = {}
    for drl in (0., 1.):
        blk = cls([[0, 1, 2, 3]], 1.0, mat(), drilling=drl, **kw)
        m = CrashModel(X0=DIST.astype(float), rot=np.ones(4, bool), blocks=[blk], v0=v0, w0=w0, T=0.2,
                       dt_factor=0.5)
        s = CrashSolver(m)
        ke0 = s.E['ALLKE']
        emax, err = 0., 0.
        while s.t < m.T * (1 - 1e-12):
            s.step()
            emax = max(emax, float(blk.edrill.sum()))
            err = max(err, abs(s.E['ALLKE'] + s.E['ALLIE'] - s.E['ALLWK'] - ke0))
        res[drl] = (emax, err / ke0, float(blk.stable_dt().min()), s.E['ALLKE'])
    assert res[0.][0] == 0. and res[1.][0] > 1e-3 * res[1.][3]
    assert abs(res[1.][1] - res[0.][1]) < 1e-4
    assert res[0.][2] == res[1.][2]


def _drill_crush_cycle(cls, geometry, n=200, squash=0.02):
    """Drilling cycle of a single square element (no material stiffness acts on the drilling
    rotation): (1) rotate node 0 about the normal by phi with the element fixed, (2) squash the
    element across y to ``squash`` of its height with no drilling rate (wz = spin = 0), (3) rotate
    node 0 back by phi, (4) restore the height. Returns the drilling energy and moment at the end
    and the energy stored after (1)."""
    X = SQ.astype(float)
    b = _block([[0, 1, 2, 3]], X, cls=cls, drilling=1.)
    b.drill_geometry = geometry
    phi, T = 0.02, 1e-3
    dt = T / n
    u = 0 * X
    zero = 0 * X
    w = np.zeros((4, 3))
    for _ in range(n):                                   # (1)
        w[0, 2] = phi / T
        _forces(b, X, u, zero, w, dt)
    e1 = float(b.edrill[0])
    w[0, 2] = 0.
    vy = np.zeros((4, 3))
    vy[2:, 1] = -(1. - squash) * 10. / T                 # top nodes down: uniform y squash
    for _ in range(n):                                   # (2)
        u = u + dt * vy
        _forces(b, X, u, vy, w, dt)
    for _ in range(n):                                   # (3)
        w[0, 2] = -phi / T
        _forces(b, X, u, zero, w, dt)
    w[0, 2] = 0.
    for _ in range(n):                                   # (4)
        u = u - dt * vy
        _forces(b, X, u, -vy, w, dt)
    return float(b.edrill[0]), float(b.mdr.abs().max()), e1


@pytest.mark.parametrize('cls', [Shell4, ShellQEPH])
def test_drilling_closed_cycle_with_crushing(cls):
    r"""A closed drilling cycle through a crushed geometry returns its energy to zero.

    A closed drilling cycle through a crushed geometry (element squashed to 2 % of its height while
    the drilling spring is loaded, unloaded there, then restored) must return the drilling energy
    and moments to zero. With the stiffness on the current area (``drill_geometry = 'current'``, the
    incremental moment of the original formulation) the spring loaded at k(A0) and unloaded at k(A)
    gives back more than it stored: the cycle ends with a negative drilling energy and a residual
    moment (the source of the PlyDamage blow-up of the impact demonstrator,
    ``verif/crash/ply_blowup``). With the stiffness on the initial geometry (the default since
    2026-12) the energy and moment return to zero (round-off)."""
    e, m, e1 = _drill_crush_cycle(cls, 'initial')
    assert e1 > 0.
    assert abs(e) < 1e-10 * e1 and m < 1e-10 * _kdrill(SQ, 1.) * 0.02
    e, m, e1 = _drill_crush_cycle(cls, 'current')
    assert e < -0.5 * e1 and m > 0.5 * _kdrill(SQ, 1.) * 0.02


# ---------------------------------------------------------------------------------------------
def test_bending_free_section_warns():
    """A section with all points on the mid-surface (N = 1) has no bending stiffness: setup
    warns; N = 2 does not."""
    with pytest.warns(UserWarning, match='no bending stiffness'):
        _block([[0, 1, 2, 3]], SQ, N=1)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        _block([[0, 1, 2, 3]], SQ, N=2)


def test_hourglass_energy_kept_after_deletion():
    """Free element in the membrane and out-of-plane hourglass patterns: once deleted
    (``active`` False, ``off`` 0) it gives no force and its hourglass energy stays in ``ehg``
    and ``eint`` (the stored elastic part is not lost from the balance)."""
    G = np.array([1., -1., 1., -1.])
    v = np.zeros((4, 3))
    v[:, 0] = 0.05 * G
    v[:, 2] = 0.05 * G
    b = _block([[0, 1, 2, 3]], SQ, N=3)
    u = np.zeros((4, 3))
    dt = 1e-3
    for _ in range(20):
        u = u + v * dt
        f, m = _forces(b, SQ, u, v, 0 * v, dt)
    ehg, eint = float(b.ehg[0]), float(b.eint[0])
    assert ehg > 0 and np.abs(f).max() > 0
    b.active[:] = False
    b.off[:] = 0.
    for _ in range(5):
        u = u + v * dt
        f, m = _forces(b, SQ, u, v, 0 * v, dt)
        assert np.abs(f).max() == 0. and np.abs(m).max() == 0.
    assert float(b.ehg[0]) == ehg and float(b.eint[0]) == eint
