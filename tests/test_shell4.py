"""Tests of the four-node shell block :class:`fextorch.explicit.shell4.Shell4`.

Units kg, mm, ms (forces kN, stresses GPa, energies J); steel E = 210 GPa, nu = 0.3,
rho = 7.85e-6 kg/mm^3. The comparisons with OpenRadioss are in ``verif/crash/shell4``; these
tests need no external program and run in a few seconds each.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fextorch.explicit.model import CrashModel, Prescribed, Amplitude, Load  # noqa: E402
from fextorch.explicit.solver import CrashSolver  # noqa: E402
from fextorch.explicit.shell4 import Shell4, ElasticPlaneStress, thickness_rule  # noqa: E402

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


def _block(conn, X, **kw):
    b = Shell4(conn, kw.pop('t', 1.0), kw.pop('material', mat()), **kw)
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
    """Lumped mass rho t A / 4, rotary inertia m (A/9 + t^2/12) and time step L/c with
    L = max(A/dmax, lmin) and c = sqrt(E/rho), as printed by the OpenRadioss starter for the
    same 10 x 10 x 1 element (inertia 2.84126e-2 about the centroid, element time step
    1.9334154e-3 ms): exact formulas, tolerance 1e-12."""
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
    """Rigid translation plus rotation velocity fields (v = V + omega x r, nodal angular
    velocity omega) on an arbitrarily oriented flat element: all strain rates and hourglass rates
    vanish identically (they are linear in v and orthogonal to rigid fields), so the forces are
    zero to round-off: tolerance 1e-12 relative to the forces of a unit strain rate."""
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
    """A warped element (nodes 2, 4 raised by 0.5) in rigid rotation about an in-plane axis:
    ishell = 4 removes the in-plane velocities of the warp (zero forces, tolerance 1e-12 as above);
    ishell = 1 does not, and its hourglass control resists the rotation (the known defect of the
    flat Belytschko-Tsay element on warped geometry)."""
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
    """Free element spinning by 0.5 to 1 rad (T = 1 ms, about 1000 increments; time-step factor
    0.5, see the free-element note in ``verif/crash/shell4/cases.py``). With the incremental
    Almansi strain the strain energy stays bounded at the level set by the start (the initial
    velocity omega x r is tangent, the half-step chord velocity is not: a strain of order
    (omega dt)^2): below 1e-5 of the kinetic energy and not growing (last half of the run below
    twice the first tenth). KE + IE is conserved to 2e-5 (a spin about a non-principal axis
    precesses and exchanges a little energy with the deformation; the integration error is of
    the same order); the sides keep their lengths to 1e-5 mm (measured up to 4e-6 mm)."""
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
    """Patch test of the bending operator (transverse shear switched off): the angular velocity
    field omega_y = k1 x + k3 y, omega_x = -k2 y gives the constant curvature rates (k1, k2, k3)
    in every element of the distorted mesh, and the moments cancel at the interior nodes.
    Round-off: 1e-11."""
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
    """Free element given each hourglass pattern of velocity (membrane x, y, out-of-plane z,
    rotations about x, y): the hourglass energy becomes positive and the total energy is
    conserved (no external work; the viscous part dissipates into ALLHG, counted in ALLIE):
    KE + IE stays within 1e-2 of the initial KE, the start-up error of the first half step,
    of order (omega dt)^2 = 5e-3 for the membrane mode (omega = 73 rad/ms, dt = 1e-3 ms).
    The rotational modes have only the viscous resistance (as in OpenRadioss)."""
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
    """Cantilever strip L = 50, b = 10, t = 2 mm, 5 x 1 elements, tip load P = 0.01 kN on the two
    tip nodes, ramped smoothly over 15 ms (10 periods of the first mode, 1.5 ms) then held:
    tip deflection P L^3 / (3 E I) (1 + shear: 3 E I/(k G A L^2) ~ 1e-3), I = b t^3 / 12.
    The one-point element is exact for constant curvature; with a moment linear along the
    strip the coarse mesh is 1.5 % stiff, the dynamic residue of the ramp is ~0.5 %:
    tolerance 3 %."""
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
    """Clamped square plate a = 100 mm, t = 2 mm, uniform load q = 1e-6 kN/mm^2 as nodal forces
    on an 8 x 8 mesh, ramped smoothly over 6 ms (11 periods) then held 2 ms: centre deflection
    against the Kirchhoff series solution of the clamped square plate w = 0.00126 q a^4 / D, Mindlin correction ~1 % for a/t = 50. Coarse-mesh error of the one-point element
    and the dynamic residue: tolerance 6 %."""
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
    """Membrane tension of one element with the J2 Johnson-Cook material of
    :mod:`fextorch.explicit.plane_stress` (a = 0.3 GPa, b = 0.4 GPa, n = 0.3, eps_max = 0.02):
    (i) before failure the membrane force per unit length equals t times the stress of the
    material driven directly with the same strain increments (same law at all five points of a
    pure membrane state, round-off 1e-12); (ii) after the first failed point the element factor
    is 0.8, 0.64, ... and the element is deleted once it falls below 0.1 (12 increments), then
    gives no force."""
    from fextorch.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening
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
