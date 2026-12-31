"""Tests of the fully integrated four-node shell :class:`crashproof.explicit.shell4fi.Shell4FI`.

Units kg, mm, ms (forces kN, stresses GPa, energies J) unless stated; steel E = 210 GPa,
nu = 0.3, rho = 7.85e-6 kg/mm^3. The comparisons with OpenRadioss (``Ishell = 12``) and the
benchmark tables are in ``verif/crash/shell4fi``; these tests need no external program.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'shell4fi'))
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ElasticPlaneStress  # noqa: E402
from crashproof.explicit.shell4fi import Shell4FI  # noqa: E402
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress  # noqa: E402
import benchmarks as B  # noqa: E402

E, NU, RHO = 210., 0.3, 7.85e-6
SQ = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0.]])
DIST = np.array([[0, 0, 0], [10, 0, 0], [12, 9, 0], [1, 11, 0.]])
WARP = np.array([[0, 0, 0], [10, 0, 0.5], [10, 10, 0], [0, 10, 0.5]])


def mat():
    return ElasticPlaneStress(E, NU, RHO)


def rotation(a, b, c):
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


class _State:
    """Minimal stand-in for the solver in direct calls of ``forces``"""

    def __init__(self, X0, u, v, w):
        tt = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)
        self.X0, self.u, self.v, self.w = tt(X0), tt(u), tt(v), tt(w)
        self.nn = len(X0)
        self.dev, self.dtype = torch.device('cpu'), torch.float64
        self.fint = torch.zeros(self.nn, 3, dtype=torch.float64)
        self.mint = torch.zeros(self.nn, 3, dtype=torch.float64)


def _block(X, cls=Shell4FI, conn=((0, 1, 2, 3),), **kw):
    b = cls(np.array(conn), kw.pop('t', 1.0), kw.pop('material', mat()), **kw)
    b.setup(_State(X, 0 * X, 0 * X, 0 * X))
    return b


def _forces(b, X0, u, v, w, dt):
    s = _State(X0, u, v, w)
    b.forces(s, dt)
    return s.fint.numpy(), s.mint.numpy()


# ---------------------------------------------------------------------------------------------
def test_masses_and_time_step_against_openradioss_starter():
    r"""Masses rho t A / 4, rotary inertia m (A/12 + t^2/12) (Theory Manual, f = 12 for QBAT);
    element time steps times c equal to those printed by the OpenRadioss starter for
    Ishell = 12 (dn not applied by the starter) to 3e-8"""
    starter = {'sq': (SQ, 8.66120334), 'rect10x5': (np.array([[0, 0, 0], [10, 0, 0], [10, 5, 0], [0, 5, 0.]]), 4.89951649),
               'rect10x2': (np.array([[0, 0, 0], [10, 0, 0], [10, 2, 0], [0, 2, 0.]]), 1.96137633),
               'dist': (DIST, 8.42308001),
               'trap': (np.array([[0, 0, 0], [10, 0, 0], [7, 10, 0], [3, 10, 0.]]), 6.19631721)}
    c = math.sqrt(E / RHO)
    for name, (X, ref) in starter.items():
        b = _block(X, t=2., dn=0.)
        assert abs(float(b.stable_dt()[0]) * c / ref - 1.) < 5e-8, name
    # the engine applies dn = 0.001 (the QBAT default): dt * c of the square 8.66120334 * (sqrt(1 + 1e-6) - 1e-3)
    b = _block(SQ, t=2.)
    assert abs(float(b.stable_dt()[0]) * c / (8.66120334 * (math.sqrt(1. + 1e-6) - 1e-3)) - 1.) < 5e-8
    m, Ir = b.masses(torch.ones(1, dtype=torch.float64))
    me = RHO * 2. * 100. / 4.
    assert np.allclose(m.numpy(), me, rtol=1e-14)
    assert np.allclose(Ir.numpy(), me * (100. / 12. + 4. / 12.), rtol=1e-14)


@pytest.mark.parametrize('X', [SQ, DIST, WARP])
def test_rigid_motion_gives_no_strain_and_no_force(X):
    r"""A finite rigid rotation and translation in one increment (exact rigid velocities): no
    strain, no stress, no force (incremental Almansi strain, exact director field)"""
    R = rotation(0.3, -0.2, 0.5)
    dt = 1.
    x1 = (X - X.mean(0)) @ R.T + X.mean(0) + np.array([1., 2., -3.])
    u = x1 - X
    v = u / dt
    om = np.array([0.2, -0.1, 0.3])
    for vv, ww in ((v, 0 * X), (np.cross(om, x1 - x1.mean(0)), np.tile(om, (4, 1)))):
        # rigid velocities: the first-order strain increment vanishes exactly
        b = _block(X, dn=0., rotation_correction='full' if vv is v else 'none')
        f, m = _forces(b, X, u, vv, ww, dt if vv is v else 1e-3)
        if vv is v:
            # the rotation of the director is not in the velocities: only the membrane part is exact
            assert np.abs(b.Ng.numpy()).max() < 1e-10
        else:
            assert np.abs(f).max() < 1e-10 and np.abs(m).max() < 1e-10
            assert np.abs(b.sig.numpy()).max() < 1e-10 and np.abs(b.tau.numpy()).max() < 1e-12


@pytest.mark.parametrize('X', [SQ, DIST, WARP])
def test_no_hourglass_modes(X):
    r"""Stiffness from the forces: symmetric; 6 rigid-body modes plus the 4 drilling rotations
    (five degrees of freedom per node) have zero energy, all other 14 modes are stiff; with
    the drilling stiffness all 18 deformation modes are stiff"""
    for drill, nzero in ((0., 10), (1e-2, 6)):
        K = B.element_stiffness(X, [[0, 1, 2, 3]], lambda c: Shell4FI(c, 1., mat(), dn=0., drilling=drill))[0]
        assert np.abs(K - K.T).max() < 1e-7 * np.abs(K).max()
        ev = np.sort(np.linalg.eigvalsh(0.5 * (K + K.T))) / np.abs(K).max()
        assert np.all(np.abs(ev[:nzero]) < 1e-12)
        assert ev[nzero] > 1e-4


def test_patch_tests_distorted():
    r"""Patch of MacNeal and Harder (Fig. 1): constant membrane strain and constant curvature
    (Kirchhoff rotations, no transverse shear) reproduced at the inner nodes"""
    mk = B.makers(1e6, 0.25, 0.001, ('Shell4FI',))['Shell4FI']
    assert B.patch(mk, B.PATCH_FIELDS['membrane'], reg=1e-12) < 1e-12
    assert B.patch(mk, B.PATCH_FIELDS['bending'], reg=1e-12) < 1e-7


def test_mitc4_shear_vanishes_in_pure_bending_and_is_exact_for_constant_shear():
    r"""Distorted element: a constant-curvature Kirchhoff field gives constant moments and no
    transverse shear at the four Gauss points; w linear with zero rotations gives the exact
    constant transverse shear"""
    b = _block(DIST, dn=0.)
    fld = B.PATCH_FIELDS['bending']
    U = np.array([np.concatenate(fld(x)) for x in DIST])
    h = 1e-6
    _forces(b, DIST, 0 * DIST, U[:, :3], U[:, 3:], h)
    Mg = b.Mg.numpy()
    assert np.abs(Mg - Mg[:, :1]).max() < 1e-10 * np.abs(Mg).max()
    assert np.abs(b.Qg.numpy()).max() < 1e-9 * np.abs(Mg).max()
    b = _block(DIST, dn=0.)
    v = np.zeros((4, 3))
    v[:, 2] = 1e-3 * (DIST[:, 0] + 2. * DIST[:, 1])
    _forces(b, DIST, 0 * DIST, v, 0 * v, h)
    G = E / (2. * (1. + NU))
    R = b._kinematics(torch.as_tensor(DIST)[None])['R'][0, :2, :2].numpy()     # element axes
    assert np.allclose(b.tau.numpy()[0] / h, 5. / 6. * G * R @ np.array([1e-3, 2e-3]), rtol=1e-10)


def test_benchmarks_twisted_beam_scordelis_lo_pinched_cylinder():
    r"""MacNeal-Harder twisted beam (12x2) within 1.6 % of the reference, Scordelis-Lo roof
    (16x16, with the drilling stiffness 1e-3 G) within 0.1 % of 0.3024, pinched cylinder (32x32)
    within 1 % of 1.8248e-5"""
    mk = B.makers(29e6, 0.22, 0.32, ('Shell4FI',))['Shell4FI']
    r = B.twisted_beam(mk, 12, 2)
    for k in r:
        assert abs(r[k] / B.MH_TWISTED[k] - 1.) < 0.016, (k, r[k])
    mk = B.makers(4.32e8, 0., 0.25, ('Shell4FI',), drilling=1e-3)['Shell4FI']
    assert abs(B.scordelis_lo(mk, 16) / 0.3024 - 1.) < 1e-3
    mk = B.makers(3e6, 0.3, 3., ('Shell4FI',))['Shell4FI']
    assert abs(B.pinched_cylinder(mk, 32) / 1.8248e-5 - 1.) < 0.01


def test_straight_cantilever_no_shear_locking():
    r"""MacNeal-Harder straight cantilever, regular mesh: extension, in-plane shear (constant
    in-plane shear strain, no parasitic shear) and out-of-plane shear within 10 % of the
    references"""
    mk = B.makers(1e7, 0.3, 0.1, ('Shell4FI',))['Shell4FI']
    r = B.straight_cantilever(mk, 'regular')
    for k in r:
        assert abs(r[k] / B.MH_STRAIGHT[k] - 1.) < 0.1, (k, r[k])
    # the same element without the constant in-plane shear locks
    mk = lambda c: Shell4FI(c, 0.1, ElasticPlaneStress(1e7, 0.3, 1.), dn=0., inplane_shear='full')
    assert B.straight_cantilever(mk, 'regular')['in-plane shear'] / B.MH_STRAIGHT['in-plane shear'] < 0.6


def test_energy_balance_plate_impulse():
    r"""Clamped 4x4 plate with an initial velocity: internal plus kinetic energy equals the initial
    kinetic energy to 1 %.

    The internal energy contains the work of the numerical damping. The time step factor is 0.3: the
    central-difference error of the full-step kinetic energy of the highest modes is about 10 % at
    the factor 0.9, the same with :class:`Shell4`."""
    xs = np.linspace(0, 20., 5)
    X = np.array([[x, y, 0.] for x in xs for y in xs])
    nid, conn = B.grid(4, 4)
    edge = [k for k in range(len(X)) if X[k, 0] in (0, 20.) or X[k, 1] in (0, 20.)]
    v0 = np.zeros_like(X)
    v0[[k for k in range(len(X)) if k not in edge], 2] = 1.
    for dn in (0., 0.001):
        blk = Shell4FI(conn, 1., mat(), dn=dn)
        m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[blk],
                       prescribed=[Prescribed(np.array(edge), (0, 1, 2, 3, 4, 5))], v0=v0, T=0.1,
                       dt_factor=0.3)
        s = CrashSolver(m)
        ke0 = s.E['ALLKE']
        s.run()
        assert abs(s.E['ALLIE'] + s.E['ALLKE'] - ke0) < 1e-2 * ke0
        assert s.E['ALLIE'] > 0.2 * ke0
        if dn:
            assert float(blk.edamp.sum()) > 0.


def test_numerical_damping_viscous_membrane_stress():
    r"""Viscous membrane stress of the numerical damping ``dn`` against its closed form (1e-5) and
    the coefficient 0.6434 measured on OpenRadioss (1e-4).

    The stress is (dn/sqrt 2) rho c sqrt(A) (de11 + nu de22, de22 + nu de11, de12 / (2 (1 + nu))) /
    dt, the form found on OpenRadioss Ishell = 12 runs (verif/crash/shell4fi). With nu = 0.3 the
    coefficient of de11 / dt in sigma_11 is 0.6434 dn sqrt(A) E / c."""
    b = _block(SQ, dn=0.01)
    b0 = _block(SQ, dn=0.)
    h = 1e-4
    v = np.zeros((4, 3))
    v[:, 0] = 1e-2 * SQ[:, 0]
    for blk in (b, b0):
        _forces(blk, SQ, 0 * SQ, v, 0 * v, h)
    dN = (b.Nres - b0.Nres).numpy()[0]
    c = math.sqrt(E / RHO)
    k = dN[0] / (E / (1 - NU ** 2) * 1e-2)
    assert abs(k / (0.01 * (1 - NU ** 2) / math.sqrt(2.) * 10. / c) - 1.) < 1e-5
    assert abs(k * c / (0.01 * 10.) - 0.6434) < 1e-4
    assert abs(dN[1] / dN[0] - NU) < 1e-12


def test_layered_section_matches_shell4_resultants():
    r"""[0/90/45/-45] layered section bound to the Gauss point axes: the resultants of uniform
    membrane strain and curvature states equal those of :class:`Shell4` with the same section"""
    from crashproof.explicit.composite import LayeredSection, Ply, OrthotropicPlaneStress
    ortho = lambda: OrthotropicPlaneStress(140., 10., 0.3, 5., 1.6e-6, G13=5., G23=3.5)
    sec = lambda: LayeredSection([Ply(0.5, a, ortho()) for a in (0., 90., 45., -45.)])
    h = 1e-6
    fld = B.PATCH_FIELDS['bending']
    U = np.array([np.concatenate(fld(x)) for x in DIST])
    U[:, 0] += 1e-3 * (DIST[:, 0] + 0.3 * DIST[:, 1])
    U[:, 1] += 1e-3 * (0.2 * DIST[:, 0] - 0.5 * DIST[:, 1])
    b = _block(DIST, material=sec(), t=2., dn=0.)
    _forces(b, DIST, 0 * DIST, U[:, :3], U[:, 3:], h)
    s4 = _block(DIST, cls=Shell4, material=sec(), t=2., rotation_correction='none')
    _forces(s4, DIST, 0 * DIST, U[:, :3], U[:, 3:], h)
    for g in range(4):
        assert np.allclose(b.Ng.numpy()[0, g], s4.Nres.numpy()[0], rtol=1e-6, atol=1e-9 * h)
        assert np.allclose(b.Mg.numpy()[0, g], s4.Mres.numpy()[0], rtol=1e-6, atol=1e-9 * h)


def test_j2_points_and_erosion():
    r"""J2 Johnson-Cook points (eps_max reached in tension): the element is removed
    progressively (factor 0.8 per increment) and then gives no force"""
    m = J2JohnsonCookPlaneStress.from_radioss(70000., 0.3, 2.7e-3, iplas=1, a=337., b=343., n=0.41,
                                              eps_max=0.05, sig_max=0.)
    blk = Shell4FI([[0, 1, 2, 3]], 1., m)
    X = SQ.copy()
    mdl = CrashModel(X0=X, rot=np.ones(4, bool), blocks=[blk],
                     prescribed=[Prescribed(np.array([0, 3]), (0,)), Prescribed(np.array([0]), (1,)),
                                 Prescribed(np.array([0, 1, 2, 3]), (2, 3, 4, 5)),
                                 Prescribed(np.array([1, 2]), (0,), 'velocity', 1.)], T=2.)
    s = CrashSolver(mdl)
    s.run()
    assert not bool(blk.active[0])
    assert float(blk.edis[0]) > 0.
    s.fint.zero_()
    blk.forces(s, 1e-3)      # (the solver time step is infinite once no element is left)
    assert float(s.fint.abs().max()) == 0.


# moment per radian (kN mm, mm, GPa) of single S4 elements in Abaqus/Explicit 2021, E = 210, nu = 0.3: one node turned by 1e-3 about
# the normal, all other degrees of freedom held (own runs, decks as verif/crash/shell4/drill_element.py writes them for S4R)
DRILL_ABAQUS = [(SQ, 1., 0.3, 30.5944), (SQ, 2., 0.3, 192.308), (2. * SQ, 1., 0.3, 32.8330), (SQ * [2., 1., 1.], 1., 0.3, 32.0513),
                (np.array([[0, 0, 0], [10, 0, 0], [12, 9, 0], [1, 11, 0.]]), 1., 0.3, 30.7651), (SQ, 1., 0., 39.7727)]


@pytest.mark.parametrize('X, t, nu, k', DRILL_ABAQUS)
def test_nodal_drill_penalty_is_that_of_abaqus_s4(X, t, nu, k):
    r"""One node turned: a moment at this node alone; the element turned with the nodes held: the moment of all nodes, opposite; both
    turned: none; the energy is that of four springs"""
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    X = X - X.mean(0)
    th, zero = 1e-3, np.zeros((4, 3))
    turn = np.stack((-X[:, 1], X[:, 0], 0. * X[:, 0]), 1)
    one, all_ = zero.copy(), zero.copy()
    one[0, 2], all_[:, 2] = 1., 1.
    for v, w, want in ((zero, one, [k, 0., 0., 0.]), (turn, zero, [-k] * 4), (turn, all_, [0.] * 4)):
        b = _block(X, material=ElasticPlaneStress(210., nu, 7.85e-6), t=t, dn=0., drilling=1., drill_model='nodal')
        f, m = _forces(b, X, 0. * X, th * v, th * w, 1.)[:2]
        m = np.asarray(m)
        assert np.abs(m[:, 2] / th - want).max() < 1e-5 * k
        assert abs(float(b.edrill.sum()) - 0.5 * th * float(np.abs(m[:, 2]).sum())) < 1e-9 * k * th
        assert np.abs(np.asarray(f).sum(0)).max() < 1e-12 * k                     # no resultant force
        assert abs((np.asarray(f)[:, 1] * X[:, 0] - np.asarray(f)[:, 0] * X[:, 1]).sum() + m[:, 2].sum()) < 1e-6 * k * th


def test_nodal_drill_penalty_keeps_the_energy():
    r"""A plate shaken in its plane and out of it, drill penalty on: kinetic and internal energy balance as without it"""
    xs = np.linspace(0, 20., 5)
    X = np.array([[x, y, 0.3 * math.sin(x + y)] for x in xs for y in xs])
    nid, conn = B.grid(4, 4)
    rng = np.random.default_rng(3)
    for kw in ({}, dict(drilling=1., drill_model='nodal')):
        blk = Shell4FI(conn, 1., mat(), dn=0., **kw)
        s = CrashSolver(CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[blk], v0=rng.standard_normal(X.shape),
                                   w0=0.3 * rng.standard_normal(X.shape), T=0.05, dt_factor=0.1))
        ke0 = s.E['ALLKE']
        s.run()
        assert abs(s.E['ALLIE'] + s.E['ALLKE'] - ke0) < 1e-2 * ke0
    assert 1e-4 * ke0 < float(blk.edrill.sum()) < s.E['ALLIE']


def test_drill_model_is_checked():
    for kw in (dict(drill_model='abaqus'), dict(drilling=-1.)):
        with pytest.raises(ValueError, match='drill'):
            Shell4FI([[0, 1, 2, 3]], 1., mat(), **kw)


def test_folding_profiles_against_abaqus_s4(monkeypatch):
    r"""Two steel profiles folded by 6 mm as an Abaqus deck of S4 (``verif/crash/shell4/drill_fold.py``; no contact yet). Internal energy and drill energy (ALLAE)
    of Abaqus/Explicit 2021 at 0.6 ms: 3.563e8 and 2.08e7 microjoule; with 0.001 times the drill stiffness 3.250e8 and 1.668e6.
    The bound of 1 % on the drill energy holds for the kinematics 'qbat' only: there the energy is a sixteenth of that of Abaqus"""
    sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'shell4'))
    import drill_fold
    r = drill_fold.run(drill_fold.deck(crush=6.), n=1)[-1]
    assert abs(r[1] / 3.563e8 - 1.) < 0.015 and abs(r[2] / 2.08e7 - 1.) < 0.04
    r0 = drill_fold.run(drill_fold.deck(crush=6., drill=1e-3), n=1)[-1]
    assert abs(r0[1] / 3.250e8 - 1.) < 0.008                    # 1.9 % with the kinematics 'qbat'
    assert 0.5 * 1.668e6 < r0[2] < 1.668e6                     # ALLAE of Abaqus, that also holds its stabilisation of the transverse shear
    former = Shell4FI.__init__
    monkeypatch.setattr(Shell4FI, '__init__', lambda self, *a, **kw: former(self, *a, **dict(kw, kinematics='qbat')))
    r0 = drill_fold.run(drill_fold.deck(crush=6., drill=1e-3), n=1)[-1]
    assert abs(r0[1] / 3.250e8 - 1.) < 0.02 and r0[2] < 1e-2 * r[2]
