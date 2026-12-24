"""Tests of the integrated beam :class:`crashproof.explicit.fibre_beam.FibreBeam` and its sections.

Units kg, mm, ms (kN, GPa). Checked against closed-form solutions: section constants, exact elastic
stiffness of a Timoshenko beam (all section families, offset sections included), cantilever tip
load, plastic moments of a rectangle and of a pipe, Euler buckling load; rigid rotation, energy balance,
failure of points, time-step limit. Against programs: integration points and section constants printed by
OpenRadioss (latest-20260615) and Abaqus 2023, end forces of plastic single elements of both
(``verif/crash/connectors/fibre``).
"""
import math
import os
import sys

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.beam_sections import abaqus_section, points_section, radioss_section, rect_torsion  # noqa: E402
from crashproof.explicit.fibre_beam import FibreBeam, j2_uniaxial_shear  # noqa: E402
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import JohnsonCookHardening  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

E, NU, RHO = 210., 0.3, 7.85e-6
G = E / (2 * (1 + NU))
ALL = (0, 1, 2, 3, 4, 5)


def chain(n, L):
    return np.c_[np.linspace(0., L, n + 1), np.zeros((n + 1, 2))], np.c_[np.arange(n), np.arange(1, n + 1)]


def drive(sec, v, T=2., L=50., hard=None, ramp=0.04, device='cpu', **kw):
    """One element, node 1 clamped, the six velocities ``v`` of node 2 imposed (``None``: free) after a ramp"""
    X, conn = chain(1, L)
    b = FibreBeam(conn, sec, E, NU, RHO, hard, **kw)
    amp = Amplitude('table', [0., ramp, 1e3], [0., 1., 1.])
    m = CrashModel(X0=X, rot=np.ones(2, bool), blocks=[b], T=T, prescribed=[Prescribed([0], ALL)] + [
        Prescribed([1], (d,), 'velocity', x, amp) for d, x in enumerate(v) if x is not None])
    s = CrashSolver(m, device=device)
    s.run()
    return s, b


# -- sections ------------------------------------------------------------------------------------
@pytest.mark.parametrize('kind, dims, A, I11, I22, I12, J', [
    ('RECT', (10., 20.), 200., 20000. / 3, 5000. / 3, 0., 4573.6),
    ('CIRC', (10.,), math.pi * 100, math.pi * 2500, math.pi * 2500, 0., math.pi * 5000),
    ('PIPE', (10., 2.), 36 * math.pi, 1458 * math.pi, 1458 * math.pi, 0., 2916 * math.pi)])
def test_abaqus_section_constants(kind, dims, A, I11, I22, I12, J):
    """Simple shapes: exact area, moments of inertia (pipe: thin wall, as Abaqus) and torsion constant"""
    s = abaqus_section(kind, dims)
    assert (s.area, s.Iyy, s.Izz, s.Iyz) == pytest.approx((A, I11, I22, I12), rel=2e-3 if kind == 'CIRC' else 1e-9, abs=1e-9)
    assert s.J == pytest.approx(J, rel=1e-4 if kind == 'RECT' else 2e-3 if kind == 'CIRC' else 1e-9)


def test_abaqus_shear_centres():
    """Printed by Abaqus 2023 for the box with unequal walls and the I-section; the corner of the L"""
    s = abaqus_section('BOX', (20., 30., 1., 2., 3., 1.5))
    assert (s.ys, s.zs) == pytest.approx((-4.795611, 1.442400), abs=5e-5)
    s = abaqus_section('I', (12., 30., 20., 16., 2., 3., 1.5))
    assert (s.ys, s.zs) == pytest.approx((0., 0.9457014), abs=1e-6)
    s = abaqus_section('ARBITRARY', (((0., 0.), (20., 0.), (20., 30.)), (2., 1.)))
    assert (s.ys, s.zs) == pytest.approx((20., 0.), abs=1e-9)
    b, h, tf, tw = 20., 30., 2., 1.5                    # channel, e = 3 b^2 tf/(h tw + 6 b tf)
    s = abaqus_section('ARBITRARY', (((b, 0.), (0., 0.), (0., h), (b, h)), (tf, tw, tf)))
    assert (s.ys, s.zs) == pytest.approx((-3 * b * b * tf / (h * tw + 6 * b * tf), h / 2), rel=1e-4)


def test_rect_torsion():
    """Square: J = 0.140577 a^4, largest shear 0.675 G k a (Timoshenko and Goodier, Art. 109)"""
    J, ty, tz = rect_torsion(1., 1., np.array([0.5, 0.]), np.array([0., 0.5]))
    assert J == pytest.approx(0.140577, rel=1e-5)
    assert (abs(tz[0]), abs(ty[1])) == pytest.approx((0.675, 0.675), rel=1e-3)
    assert rect_torsion(1., 10., 0., 0.)[0] == pytest.approx(3.123, rel=1e-3)


@pytest.mark.parametrize('isect, n, L, npt, area', [
    (1, 3, (10., 6.), 9, 60.), (2, 2, (5.,), 4, 25 * math.pi), (2, 4, (5.,), 7, 25 * math.pi), (4, 17, (5.,), 17, 25 * math.pi),
    (4, 25, (5.,), 25, 25 * math.pi), (5, 9, (5.,), 9, 25 * math.pi), (10, 2, (20., 2., 30., 1.5), 21, 119.),
    (12, 2, (20., 2., 30., 1.5), 9, 82.), (13, 2, (20., 2., 30., 1.5), 17, 82.), (17, 2, (5.,), 100, 25 * math.pi)])
def test_radioss_sections(isect, n, L, npt, area):
    s = radioss_section(isect, n, L)
    assert s.np == npt and s.area == pytest.approx(area)
    if s.radius:                                        # every circle rule has the exact inertia, but the uniform cells
        assert float(s.A @ s.z ** 2) == pytest.approx(math.pi * 625 / 4, rel=0.03 if isect == 17 else 1e-9)
    if isect == 12:                                     # origin in the middle of the bounding box (OpenRadioss)
        assert (s.yc, s.zc) == pytest.approx((-4.7378, -6.3171), abs=1e-4)
    with pytest.raises(NotImplementedError):
        radioss_section(21, n, L)


# -- point material ------------------------------------------------------------------------------
@pytest.mark.parametrize('radial', [False, True])
def test_return_mapping(radial):
    """On the yield surface afterwards; associated flow: d eps_p = dp s/sy, d gamma_p = 3 dp t/sy"""
    h = JohnsonCookHardening(0.3, 0.5, 0.5)
    s = torch.tensor([0.5, 0.1, -0.6, 0.0], dtype=torch.float64)
    t = torch.tensor([0.1, 0.4, 0.3, 0.05], dtype=torch.float64)
    ep = torch.tensor([0., 0.01, 0.2, 0.], dtype=torch.float64)
    fs, ft, dp, sy = j2_uniaxial_shear(s, t * t, ep, torch.ones(4, dtype=torch.float64), h, E, G, radial)
    on = dp > 0
    assert on.tolist() == [True, True, True, False]
    seq = torch.sqrt((fs * s) ** 2 + 3 * (ft * t) ** 2)
    assert torch.allclose(seq[on], sy[on], rtol=1e-10) and torch.allclose(h.flow(ep + dp, 1.)[0][on], sy[on], rtol=1e-10)
    if radial:
        assert torch.equal(fs, ft)
    else:
        assert torch.allclose((s - fs * s) / E, dp * fs * s / sy, rtol=1e-9)
        assert torch.allclose((t - ft * t) / G, 3 * dp * ft * t / sy, rtol=1e-9)


# -- elastic element -----------------------------------------------------------------------------
@pytest.mark.parametrize('sec', [
    radioss_section(3, 5, (10., 6.)), radioss_section(12, 2, (20., 2., 30., 1.5)), abaqus_section('RECT', (10., 20.)),
    abaqus_section('BOX', (20., 30., 1., 2., 3., 1.5)), abaqus_section('I', (12., 30., 20., 16., 2., 3., 1.5)),
    abaqus_section('L', (20., 30., 2., 3.)), points_section([0., 4., -3., 6.], [0., 1., 5., -4.], [20., 15., 25., 10.], (2., 1.))],
    ids=['or-rect', 'or-L', 'rect', 'box', 'I', 'L', 'points'])
@pytest.mark.parametrize('shear', ['integrated', 'elastic'])
def test_elastic_stiffness(sec, shear):
    """One small increment of an oblique element: symmetric stiffness without energy in rigid motions, and
    the section stiffness of an offset section (tension-bending coupling, shear at the shear centre)"""
    L = 40.
    R = Rotation.from_rotvec([0.4, -0.3, 0.8]).as_matrix()
    X = np.array([[0., 0, 0], [L, 0, 0]]) @ R.T
    b = FibreBeam([[0, 1]], sec, E, NU, RHO, yaxis=[R[:, 1]], shear=shear)
    s = CrashSolver(CrashModel(X0=X, rot=np.ones(2, bool), blocks=[b]))
    st = {k: v.clone() for k, v in b.__dict__.items() if torch.is_tensor(v)}
    K = np.zeros((12, 12))
    for j in range(12):
        q = np.zeros(12)
        q[j] = 1e-7
        b.__dict__.update({k: v.clone() for k, v in st.items()})
        s.u = torch.as_tensor(q.reshape(2, 6)[:, :3] @ R.T)
        s.w = torch.as_tensor(q.reshape(2, 6)[:, 3:] @ R.T)
        s.fint.zero_(), s.mint.zero_()
        b.forces(s, 1.)
        K[:, j] = np.c_[s.fint.numpy() @ R, s.mint.numpy() @ R].reshape(-1) / 1e-7
    scale = np.abs(K).max()
    assert np.allclose(K, K.T, atol=2e-6 * scale)
    w = np.linalg.eigvalsh(0.5 * (K + K.T))
    assert (np.abs(w) < 1e-5 * w[-1]).sum() == 6 and w[0] > -1e-5 * w[-1]
    k = K[6:, 6:]                                       # node 2 with node 1 clamped
    e = np.linalg.solve(k, [1., 0, 0, 0, 0, 0])         # axial force on the line of the nodes
    A, yc, zc = sec.area, sec.yc, sec.zc
    pts = np.c_[np.ones(sec.np), sec.z, -sec.y]
    D = E * pts.T @ (sec.A[:, None] * pts)              # (N, My, Mz) of (eps, ky, kz) from the points
    assert np.allclose(e[[0, 4, 5]] / L, np.linalg.solve(D, [1., 0, 0]), rtol=1e-5, atol=1e-10)
    if shear == 'integrated' and abs(yc) + abs(zc) < 1e-9:      # tip force: exact Timoshenko deflection
        d = np.linalg.solve(k, [0., 0, 1., 0, 0, 0])[2]
        assert d == pytest.approx(L ** 3 / (3 * D[1, 1]) + L / (sec.kz * G * A), rel=2e-3)
    if shear == 'elastic':                              # a force through the shear centre does not twist
        tw = np.linalg.solve(k, [0., 0, 1., sec.ys, 0, 0])[3]
        assert abs(tw) < 1e-6 * np.linalg.solve(k, [0., 0, 1., sec.ys + 1., 0, 0])[3]


def test_static_cantilever():
    """Four elements, slowly applied tip force: P L^3/(3 E I) + P L/(k G A)"""
    X, conn = chain(4, 100.)
    sec = abaqus_section('RECT', (6., 10.))
    b = FibreBeam(conn, sec, E, NU, RHO)
    P = 0.02
    m = CrashModel(X0=X, rot=np.ones(5, bool), blocks=[b], T=8., prescribed=[Prescribed([0], ALL)],
                   loads=[Load([4], 2, P, Amplitude('smooth', T=5.))])
    s = CrashSolver(m)
    s.run()
    assert float(s.u[4, 2]) == pytest.approx(P * 1e6 / (3 * E * 500.) + P * 100. / (0.85 * G * 60.), rel=2e-3)
    assert float(b.M[0, 1].abs()) == pytest.approx(P * 87.5, rel=5e-3)        # mid-length of the root element


# -- plasticity ----------------------------------------------------------------------------------
@pytest.mark.parametrize('name', ['rect', 'pipe', 'or-tube'])
def test_plastic_hinge(name):
    """Pure bending far beyond yield, perfectly plastic: M_p = sy b h^2/4, sy (Do^3 - Di^3)/6"""
    sy = 0.3
    sec, Mp = {'rect': (abaqus_section('RECT', (6., 10.), (3, 21)), sy * 6 * 100 / 4),
               'pipe': (abaqus_section('PIPE', (10., 1.), (32,)), sy * 4 * 9.5 ** 2 * 1.),
               'or-tube': (radioss_section(18, 2, (10., 8.)), sy * (20. ** 3 - 16. ** 3) / 6)}[name]
    assert sec.plastic_moments(sy)[0] == pytest.approx(Mp, rel=0.02)
    w, L = 0.1, 20.
    s, b = drive(sec, (None, 0, -w * L / 2, 0, w, 0), hard=JohnsonCookHardening(sy), T=1., L=L)
    assert float(b.M[0, 1]) == pytest.approx(sec.plastic_moments(sy)[0], rel=0.015)
    assert s.E['ALLIE'] + s.E['ALLKE'] == pytest.approx(s.E['ALLWK'], rel=2e-3)


def test_openradioss_plastic_elements():
    """OpenRadioss 2026, /PROP/TYPE18 Isect 14 and 1, LAW2: axial, bending with shear, torsion, curvature"""
    h = lambda: JohnsonCookHardening(0.3, 0.5, 0.5)
    kw = dict(scf=0., df=0.01, rotary_inertia='radioss', flow='radial')
    box = radioss_section(14, 2, (20., 2., 30., 1.5))
    b = drive(box, (0., 0, 0, 0, .1, 0), hard=h(), **kw)[1]
    assert (float(b.F[0, 2]), float(b.M[0, 1])) == pytest.approx((33.63, 410.1), rel=3e-3)
    b = drive(box, (0., 0, 0, .2, 0, 0), hard=h(), **kw)[1]
    assert float(b.M[0, 0]) == pytest.approx(524.1, rel=3e-3)
    b = drive(radioss_section(1, 3, (10., 6.)), (0., 0, -2.5, 0, .1, 0), hard=h(), T=1., ramp=0.02, **kw)[1]
    assert (float(b.F[0, 0]), float(b.M[0, 1])) == pytest.approx((6.974, 25.31), rel=1.2e-2)   # sampled at 0.99 ms


def test_abaqus_plastic_elements():
    """Abaqus/Explicit 2023, B31 with SECTION=PIPE and RECT (N, mm, t, s): end forces at 2 ms"""
    def run(sec, v):
        X, conn = chain(1, 50.)
        T = 2e-3
        b = FibreBeam(conn, sec, 210000., 0.3, 7.85e-9, JohnsonCookHardening(300., 500., 0.5), yaxis=[[0., 0, -1.]],
                      shear='elastic', scf=0.25, twist_axial=True)
        amp = Amplitude('table', [0., 4e-5, 1.], [0., 1., 1.])
        s = CrashSolver(CrashModel(X0=X, rot=np.ones(2, bool), blocks=[b], T=T, prescribed=[Prescribed([0], ALL)] + [
            Prescribed([1], (d,), 'velocity', x / T, amp) for d, x in enumerate(v)]))
        s.run()
        return np.r_[s.fint[1].numpy(), s.mint[1].numpy()]
    pipe, rect = abaqus_section('PIPE', (10., 2.)), abaqus_section('RECT', (10., 20.))
    r = run(pipe, (0., 0, 0, .3, 0, 0))                 # the twist stretches the fibres
    assert (r[0], r[3]) == pytest.approx((3788., 2.276e5), rel=4e-3)
    r = run(pipe, (0., 0, -5., 0, .2, 0))
    assert (r[0], r[4]) == pytest.approx((9973., 2.524e5), rel=4e-3)
    r = run(rect, (0., 5., 0, 0, 0, .2))
    assert (r[0], r[5]) == pytest.approx((1.253e4, 4.202e5), rel=5e-3)


@pytest.mark.parametrize('kind', ['I', 'L'])
def test_large_twist_of_open_sections(kind):
    r"""I and L twisted by 0.3 rad in 50 mm against Abaqus/Explicit 2023: the documented differences do not grow

    ``twist_axial='average'`` is the assumption of the Abaqus Theory Guide (3.5.2). The axial force, which it alone sets,
    agrees to 0.6 % at every angle. The torque and the end bending moments do not: Abaqus adds an elastic term, not in
    its guide, that grows with the cube of the twist (``doc/source/beams_springs.rst``). The limits are the
    measured differences of that table, rounded up in their second digit: this is a guard, not an accuracy claim. With the
    strain at each point the axial force is off by more than 10 % at the end."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'connectors', 'fibre'))
    import twist_error
    e = twist_error.errors(kind, 'average')
    top = {'I': ([.0050, .013, .025, .040, .060], [.045, .084, .11, .16, .22]),
           'L': ([.015, .051, .095, .16, .23], [.17, .17, .17, .25, .34])}[kind]
    assert e[:, 0] == pytest.approx([.057, .117, .177, .237, .297])
    assert e[:, 1].max() < 6e-3
    assert (e[:, 2] < top[0]).all() and (e[:, 3] < top[1]).all()
    assert twist_error.errors(kind, True)[-1, 1] > 0.1


def test_failure_of_points():
    """Points fail from the outside; the element goes with the last one, or with the first (Radioss)"""
    h = lambda: JohnsonCookHardening(0.3, 0.5, 0.5, eps_max=0.02)
    sec = radioss_section(18, 2, (10., 8.))
    v = (None, 0, -10., 0, .4, 0)
    b = drive(sec, v, hard=h(), T=1.)[1]
    f = float(b.failed_fraction()[0])
    assert bool(b.active[0]) and 0. < f < 1.
    dead = ~b.alive[0].numpy()
    assert np.abs(sec.z[dead]).mean() > np.abs(sec.z[~dead]).mean() + 2. and float(b.sigf[0][~b.alive[0]].abs().max()) == 0.
    b = drive(sec, v, hard=h(), T=1., fail_fraction=1e-9)[1]
    assert not bool(b.active[0]) and float(b.F.abs().max()) == 0.
    b = drive(sec, (4., 0, 0, 0, 0, 0), hard=h(), T=1.)[1]
    assert not bool(b.active[0]) and float(b.failed_fraction()[0]) == 1.


def test_rate_term():
    """Uniaxial, total strain rate: sy = (a + b ep^n)(1 + c ln(rate/rate0))"""
    h = JohnsonCookHardening(0.3, 0.5, 0.5, c=0.05, eps_dot0=1e-3, vp=2)
    s, b = drive(radioss_section(1, 2, (10., 6.)), (2., 0, 0, 0, 0, 0), hard=h, T=1.)
    ep, rate = float(b.peeq()[0]), 2. / float(b.Lold[0])
    assert float(b.sigf[0, 0, 0]) == pytest.approx((0.3 + 0.5 * math.sqrt(ep)) * (1 + 0.05 * math.log(rate / 1e-3)), rel=1e-3)


# -- dynamics ------------------------------------------------------------------------------------
def test_euler_buckling():
    """Pinned column with a small bow, end shortened slowly: the axial force levels off at pi^2 E I/L^2"""
    n, L = 10, 300.
    X, conn = chain(n, L)
    X[:, 2] = 0.3 * np.sin(math.pi * X[:, 0] / L)
    sec = abaqus_section('RECT', (10., 6.))
    b = FibreBeam(conn, sec, E, NU, RHO, df=0.02)
    P = math.pi ** 2 * E * (10 * 6 ** 3 / 12.) / L ** 2
    m = CrashModel(X0=X, rot=np.ones(n + 1, bool), blocks=[b], T=40., prescribed=[
        Prescribed([0], (0, 1, 2, 3, 5)), Prescribed([n], (1, 2, 3, 5)), Prescribed([n], (0,), 'velocity', -0.025)])
    s = CrashSolver(m)
    N = []
    while s.t < m.T * (1 - 1e-9):
        s.step()
        if s.t > 30.:
            N.append(-float(b.F[:, 0].mean()))
    assert float(s.u[n // 2, 2]) > 5.
    assert np.mean(N) == pytest.approx(P, rel=0.02)


def test_rigid_rotation():
    """One and a half turns about an oblique axis, all degrees of freedom prescribed: no strain"""
    X, conn = chain(2, 40.)
    sec = abaqus_section('L', (20., 30., 2., 3.))
    b = FibreBeam(conn, sec, E, NU, RHO, shear='elastic', scf=0.25)
    s = CrashSolver(CrashModel(X0=X, rot=np.ones(3, bool), blocks=[b]))
    ax = np.array([1., 2., -0.5]) / np.linalg.norm([1., 2., -0.5])
    n = 300
    for k in range(1, n + 1):
        R = Rotation.from_rotvec(ax * 3 * math.pi * k / n).as_matrix()
        s.u = torch.as_tensor(X @ R.T - X)
        s.w = torch.as_tensor(np.tile(ax * 3 * math.pi / n, (3, 1)))
        s.fint.zero_(), s.mint.zero_()
        b.forces(s, 1.)
    assert float(b.F.abs().max()) < 1e-9 * E * sec.area and float(b.M.abs().max()) < 1e-9 * E * sec.Iyy


@pytest.mark.parametrize('sec, kw', [
    (radioss_section(12, 2, (20., 2., 30., 1.5)), dict(scf=0., rotary_inertia='radioss', df=0.01)),
    (radioss_section(3, 3, (10., 6.)), dict(rotary_inertia='section')),
    (abaqus_section('BOX', (20., 30., 1., 2., 3., 1.5)), dict(shear='elastic', scf=0.25)),
    (abaqus_section('L', (20., 30., 2., 3.)), dict(shear='elastic', scf=0.25))], ids=['or-L', 'section', 'box', 'L'])
@pytest.mark.parametrize('L', [10., 60.])
def test_time_step_stable(sec, kw, L):
    """Free element with random velocities at 0.98 of the limit: no growth (leapfrog energies fluctuate
    near the limit, so the largest speeds of two halves of the run are compared); 1.3 times the limit grows"""
    X, conn = chain(1, L)
    rng = np.random.default_rng(0)
    v0, w0 = 1e-4 * rng.normal(size=(2, 3)), 1e-5 * rng.normal(size=(2, 3))
    for f, ok in ((0.98, True), (1.3, False)):
        b = FibreBeam(conn, sec, E, NU, RHO, **kw)
        s = CrashSolver(CrashModel(X0=X, rot=np.ones(2, bool), blocks=[b], v0=v0, w0=w0, dt_factor=f, T=1e9))
        top = []
        for _ in range(500 if ok else 100):
            s.step()
            top.append(float(s.v.abs().max() + L * s.w.abs().max()))
        n = len(top) // 2
        assert max(top[n:]) < 1.3 * max(top[:n]) if ok else max(top) > 1e3 * top[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_cuda():
    h = JohnsonCookHardening(0.3, 0.5, 0.5, c=0.05, eps_dot0=1e-3, vp=1, fcut=math.inf)
    v = (.3, .2, -2.5, .05, .1, -.03)
    a, b = (drive(abaqus_section('BOX', (20., 30., 1., 2., 3., 1.5)), v, hard=h, device=d, shear='elastic', scf=0.25,
                  twist_axial=True)[1] for d in ('cpu', 'cuda'))
    assert torch.allclose(a.F, b.F.cpu(), rtol=1e-9) and torch.allclose(a.M, b.M.cpu(), rtol=1e-9)
