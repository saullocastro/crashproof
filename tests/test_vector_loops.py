r"""Vector loops of the CPU: Hex8R (csrc/fex_solid_v.h), Tet4, Tet10M and Penta6 (csrc/fex_solid_pt_v.h), TShell8 (csrc/fex_solid_tsh_v.h) and the points of shells with J2 plasticity or PlyDamage plies (csrc/fex_shell_pts.h)

Every instruction set gives the same bits; the loops for one element at a time, which CUDA compiles, give the same to round-off. The
comparison with the torch blocks is in test_fused_solid.py, test_fused_shell.py and test_fused_shell3.py, which run these loops."""
import types

import numpy as np
import pytest
import torch

from crashproof.explicit.composite import LayeredSection, OrthotropicPlaneStress, Ply
from crashproof.explicit.ductile import DamageEvolution, DuctileDamage, DuctileInitiation
from crashproof.explicit.failure import FailureMaterial, JohnsonCookFailure
from crashproof.explicit.foam import CurveTable, Hex8RAxes, Honeycomb, TabulatedFoam
from crashproof.explicit.fused_shell import fuse_model
from crashproof.explicit.hex8r import ElasticSolid, Hex8R
from crashproof.explicit.hyperelastic import Viscoelastic, neo_hooke
from crashproof.explicit.plane_stress import AdiabaticHeating, J2JohnsonCookPlaneStress, JohnsonCookHardening
from crashproof.explicit.ply_damage import HashinCriterion, PlyDamage, PuckCriterion
from crashproof.explicit.shell3 import Shell3
from crashproof.explicit.shell4 import Shell4, ShellQEPH
from crashproof.explicit.solid_materials import J2JohnsonCookSolid
from crashproof.explicit.tabulated import TabulatedHardening, TabulatedJ2Solid
from crashproof.explicit.tetpenta import Penta6, Tet4, Tet10M, box_mesh
from crashproof.explicit.tshell import TShell8

E, NU, RHO = 73., .33, 2.78e-6


def hardening(**k):
    return JohnsonCookHardening(**{**dict(a=.42, b=.683, n=.73, c=.02, eps_dot0=1e-3), **k})


def fields(X, shell):
    rng = np.random.default_rng(1)
    T = torch.as_tensor
    s = types.SimpleNamespace(dev=torch.device('cpu'), dtype=torch.float64, nn=len(X), X0=T(X), u=torch.zeros(len(X), 3, dtype=torch.float64))
    s.v = T(np.outer(X[:, 0], (6., -2., 1.)) / X.max() * 3. + 1.5 * rng.standard_normal(X.shape))
    s.w = T(.3 * rng.standard_normal(X.shape))
    s.fint, s.mint = torch.zeros_like(s.X0), torch.zeros_like(s.X0)
    return s


def hexes(n=3):
    g = np.stack(np.meshgrid(*[np.arange(n + 1)] * 3, indexing='ij'), 3).reshape(-1, 3)
    k = lambda i, j, l: (i * (n + 1) + j) * (n + 1) + l
    i, j, l = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing='ij'), 3).reshape(-1, 3).T
    conn = np.stack([k(i, j, l), k(i + 1, j, l), k(i + 1, j + 1, l), k(i, j + 1, l), k(i, j, l + 1), k(i + 1, j, l + 1), k(i + 1, j + 1, l + 1),
                     k(i, j + 1, l + 1)], 1)
    return g * 5. + 0.6 * np.random.default_rng(0).standard_normal(g.shape), conn


def sheet(n=5):
    x, y = np.meshgrid(np.arange(n + 1.) * 5, np.arange(n + 1.) * 5, indexing='ij')
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    a = (i * (n + 1) + j).ravel()
    X = np.stack((x, y, 2. * np.sin(x / 9.) * np.cos(y / 8.)), 2).reshape(-1, 3)
    return X, np.stack((a, a + n + 1, a + n + 2, a + 1), 1)


def run(block, X, isa, steps=60, dt=2e-4, squeeze=0.):
    s = fields(X, False)
    s.v[:, 1] -= squeeze * s.X0[:, 1]
    fuse_model(types.SimpleNamespace(blocks=[block]), strict=True)
    block.setup(s)
    if isa:
        block.isa = isa
    out = []
    for _ in range(steps):
        s.u = s.u + dt * s.v
        s.fint.zero_(), s.mint.zero_()
        block.forces(s, dt)
        out.append(s.fint.clone())
        out.append(s.mint.clone())
    f = getattr(block, 'stable_dt_current', None)
    dte = f(s).clone() if f else torch.zeros(1)
    state = [getattr(block, k).clone() for k in ('sig', 'sv', 'eint', 'edis', 'ehg', 'active', 'thk', 'off') if hasattr(block, k)]
    return s, block, [torch.stack(out), dte] + state


def available(block):
    out = []
    for q in ('avx512', 'avx2', 'base'):
        try:
            block.isa = q
            out.append(q)
        except RuntimeError:
            pass
    return out


def compare(make, X, tol=1e-10, floor=0., **k):
    _, b, first = run(make(), X, None, **k)
    sets = available(b)
    assert 'base' in sets
    for q in sets:
        for x, y in zip(first, run(make(), X, q, **k)[2]):
            assert torch.equal(x, y), q
    for x, y in zip(first, run(make(), X, 'scalar', **k)[2]):
        if x.dtype == torch.bool:
            assert torch.equal(x, y)
        elif x.numel():
            ok = torch.isfinite(y)                    # infinite: time step of a deleted element
            assert torch.equal(torch.isfinite(x), ok) and not torch.isnan(x).any()
            assert float((x[ok] - y[ok]).abs().max()) <= tol * max(floor, float(y[ok].abs().max()))
    return first


HEX = {'elastic': (lambda: ElasticSolid(E, NU, RHO), dict(stress_update='jaumann')),
       'jaumann': (lambda: J2JohnsonCookSolid(E, NU, RHO, hardening()), dict(stress_update='jaumann', hourglass='stiffness', bv_form='abaqus')),
       'corotational': (lambda: J2JohnsonCookSolid(E, NU, RHO, hardening(eps_max=.005)), dict(hourglass='physical', bv_energy='trapezoid')),
       'hypo': (lambda: J2JohnsonCookSolid(E, NU, RHO, hardening(n=1., sig_max=.5), pressure='hypo', return_mapping='linearised'),
                dict(hourglass='none', length='radioss')),
       'viscous': (lambda: J2JohnsonCookSolid(E, NU, RHO, hardening(c=0.)), dict(hg_plastic='elastic', time_step='current'))}


CURVE = ([0., .02, .05, .1, .3], [.42, .46, .50, .55, .70])
FAST = (CURVE[0], [1.3 * y for y in CURVE[1]])
FOAM = CurveTable([0., .1, .5, .9], [0., .1, .3, 2.]), CurveTable([0., .1, .5, .9], [0., .05, .2, 2.])


def failing(m, *c):
    return lambda: FailureMaterial(m(), [k() for k in c])


def radioss(isolid, **k):
    r"""Settings of a block of a Radioss deck (gradient = 'centre')"""
    return lambda conn, mat: (Hex8RAxes if isinstance(mat, Honeycomb) else Hex8R).radioss(conn, mat, isolid=isolid, **k)


JCM = lambda: J2JohnsonCookSolid(E, NU, RHO, hardening())
TABM = lambda: TabulatedJ2Solid(E, NU, RHO, TabulatedHardening([CURVE]))
#: material, block, whether a plastic strain is the first state variable
ALL = {'radioss 24 elastic': (lambda: ElasticSolid(E, NU, RHO), radioss(24), 0), 'radioss 24 JC': (JCM, radioss(24, icpre=1), 1),
       'radioss 1 JC': (JCM, radioss(1), 1), 'radioss 1 corotational': (JCM, radioss(1, iframe=2), 1),
       'centre stiffness': (JCM, lambda c, m: Hex8R(c, m, gradient='centre', hourglass='stiffness', bv_energy='trapezoid', length='fb'), 1),
       'centre none': (JCM, lambda c, m: Hex8R(c, m, gradient='centre', hourglass='none', stress_update='jaumann'), 1),
       'tabulated': (TABM, Hex8R, 1),
       'tabulated rates': (lambda: TabulatedJ2Solid(E, NU, RHO, TabulatedHardening([CURVE, FAST], rates=[1e-3, 10.])), Hex8R, 1),
       'tabulated log rates': (lambda: TabulatedJ2Solid(E, NU, RHO, TabulatedHardening([CURVE, FAST], rates=[1e-3, 10.], log_interp=True)), radioss(24), 1),
       'heating': (lambda: J2JohnsonCookSolid(E, NU, RHO, hardening(m=1., t_melt=900., t_ref=300.), thermal=AdiabaticHeating(300., .9, 9e2)), radioss(24), 1),
       'failure': (failing(JCM, lambda: JohnsonCookFailure(.006)), radioss(24), 1), 'tabulated failure': (failing(TABM, lambda: JohnsonCookFailure(.004, .004, -1.)), Hex8R, 1),
       'damage': (failing(JCM, lambda: DuctileDamage([(DuctileInitiation([(.004, 0.)]), DamageEvolution('displacement', .004))])), Hex8R, 1),
       'neo-Hooke': (lambda: neo_hooke(.5, .2, 1.1e-6), lambda c, m: Hex8R(c, m, stress_update='jaumann'), 0),
       'neo-Hooke centre': (lambda: neo_hooke(.5, .2, 1.1e-6), radioss(24), 0),
       'viscoelastic': (lambda: Viscoelastic(neo_hooke(.5, .2, 1.1e-6), [.3], [0.], [.1]), Hex8R, 0),
       'linear viscoelastic': (lambda: Viscoelastic(ElasticSolid(E, NU, RHO), [.3], [.1], [.1]), lambda c, m: Hex8R(c, m, stress_update='jaumann'), 0),
       'foam': (lambda: TabulatedFoam(1e-7, 1., 0., FOAM[0], iflag=0, unload=FOAM[1]), radioss(24), 0),
       'honeycomb': (lambda: Honeycomb(1e-7, (1.,) * 3, (.5,) * 3, [CurveTable([-1., 0., .5, 1.], [.1, .1, .2, 1.])] * 6), radioss(1, iframe=2), 0)}


@pytest.mark.parametrize('case', ALL)
def test_hex8r_settings_of_radioss_and_all_materials(case):
    r"""Every Hex8R runs in the vector loops: gradients of the centre, tabulated hardening, and the other materials lane by lane inside them"""
    mat, blk, plastic = ALL[case]
    X, conn = hexes()
    out = compare(lambda: blk(conn, mat()), X, floor=1e-6)      # a dissipation may be round-off
    assert float(out[0].abs().max()) > 0.
    if plastic:
        assert float(out[3][..., 0].max()) > 4e-3
    if 'failure' in case or case == 'damage':
        assert 0 < int(out[-1].sum()) < len(conn)


@pytest.mark.parametrize('case', HEX)
def test_hex8r(case):
    mat, opt = HEX[case]
    X, conn = hexes()                                 # 27 elements: the last batch is not full
    out = compare(lambda: Hex8R(conn, mat(), **opt), X)
    if case != 'elastic':
        assert float(out[3][:, 0].max()) > 5e-3       # they flow
    if case == 'corotational':
        assert 0 < int(out[-1].sum()) < len(conn)     # some are deleted


def test_hex8r_time_step_with_the_forces():
    r"""The time steps written with the forces are those evaluated on their own, and are not kept when something has changed"""
    X, conn = hexes()
    s, b, out = run(Hex8R(conn, J2JohnsonCookSolid(E, NU, RHO, hardening()), time_step='current'), X, None)
    kept = b._dt_of
    assert kept is not None and torch.equal(b.stable_dt_current(s), out[1]) and b._dt_of == kept
    b._dt_of = None
    assert torch.equal(b.stable_dt_current(s), out[1])            # else a restart would not continue with the same bits
    s, b, out = run(Hex8R(conn, J2JohnsonCookSolid(E, NU, RHO, hardening()), time_step='current'), X, None)
    b.active[3] = False
    assert b.stable_dt_current(s)[3] == np.inf
    s.v *= -3.                                        # compression: the bulk viscosity shortens them
    assert not torch.equal(b.stable_dt_current(s)[4:], out[1][4:])


TET = {'elastic': (Tet4, lambda: ElasticSolid(E, NU, RHO), {}),
       'elastic-nodal': (Tet4, lambda: ElasticSolid(E, NU, RHO), dict(pressure='nodal', bv_form='radioss', stress_update='corotational')),
       'jaumann': (Tet4, lambda: J2JohnsonCookSolid(E, NU, RHO, hardening()), dict(bv_energy='trapezoid')),
       'corotational': (Tet4, lambda: J2JohnsonCookSolid(E, NU, RHO, hardening(eps_max=.01)), dict(stress_update='corotational')),
       'nodal': (Tet4, lambda: J2JohnsonCookSolid(E, NU, RHO, hardening()), dict(pressure='nodal')),
       'nodal-deleted': (Tet4, lambda: J2JohnsonCookSolid(E, NU, RHO, hardening(eps_max=.01)), dict(pressure='nodal', stress_update='corotational', bv_energy='trapezoid')),
       'elastic-10': (Tet10M, lambda: ElasticSolid(E, NU, RHO), dict(stress_update='corotational')),
       'jaumann-10': (Tet10M, lambda: J2JohnsonCookSolid(E, NU, RHO, hardening()), {}),
       'mean-10': (Tet10M, lambda: J2JohnsonCookSolid(E, NU, RHO, hardening(n=1., sig_max=.5), pressure='hypo'), dict(volumetric='mean', bv_energy='trapezoid')),
       'any-10': (Tet10M, lambda: J2JohnsonCookSolid(E, NU, RHO, hardening(eps_max=.016)), dict(stress_update='corotational', bv_form='radioss')),
       'all-10': (Tet10M, lambda: J2JohnsonCookSolid(E, NU, RHO, hardening(eps_max=.0075)), dict(erosion='all'))}


def tets(cls, n=2):
    r"""5 or 6 tetrahedra per cell of a disturbed grid, mid-edge nodes off the edges: no multiple of 8 elements"""
    X, conn = box_mesh(n, n, n, (5. * n,) * 3, kind={Tet4: 'tet4', Tet10M: 'tet10', Penta6: 'penta6'}[cls])
    X = X + (.15 if cls is Tet10M else .6) * np.random.default_rng(0).standard_normal(X.shape)
    conn = conn[:len(conn) - (len(conn) % 8 == 0) * 3]
    return X, conn


@pytest.mark.parametrize('case', TET)
def test_tetrahedra(case):
    cls, mat, opt = TET[case]
    X, conn = tets(cls)
    out = compare(lambda: cls(conn, mat(), **opt), X)
    if 'elastic' not in case:
        assert float(out[3][..., 0].max()) > 5e-3
    if opt.get('erosion') or any(q in case for q in ('corotational', 'deleted', 'any')):
        assert 0 < int(out[-1].sum()) < len(conn)


@pytest.mark.parametrize('cls', (Tet4, Tet10M))
def test_tetrahedra_time_step_with_the_forces(cls):
    X, conn = tets(cls)
    s, b, out = run(cls(conn, J2JohnsonCookSolid(E, NU, RHO, hardening())), X, None)
    kept = b._dt_of
    assert kept is not None and torch.equal(b.stable_dt_current(s), out[1]) and b._dt_of == kept
    b._dt_of = None
    assert torch.equal(b.stable_dt_current(s), out[1])
    s.u = 1.1 * s.u                                              # other positions: evaluated again
    assert not torch.equal(b.stable_dt_current(s), out[1])


PTS = {'tabulated': (TABM, 1), 'failure': (failing(JCM, lambda: JohnsonCookFailure(.012)), 1), 'neo-Hooke': (lambda: neo_hooke(.5, .2, 1.1e-6), 0),
       'JC': (JCM, 1), 'elastic': (lambda: ElasticSolid(E, NU, RHO), 0),
       'damage': (failing(JCM, lambda: DuctileDamage([(DuctileInitiation([(.004, 0.)]), DamageEvolution('displacement', .02))])), 1),
       'linear viscoelastic': (lambda: Viscoelastic(ElasticSolid(E, NU, RHO), [.3], [.1], [.1]), 0), 'foam': (ALL['foam'][0], 0)}


@pytest.mark.parametrize('su', ('jaumann', 'corotational'))
@pytest.mark.parametrize('case', PTS)
@pytest.mark.parametrize('cls', (Tet4, Tet10M, Penta6))
def test_tetrahedra_and_wedges_with_all_materials(cls, case, su):
    mat, plastic = PTS[case]
    if case == 'foam' and cls is not Tet4:
        pytest.skip('foams run on Hex8R and Tet4 only')
    X, conn = tets(cls)

    def make():
        m = mat()
        if isinstance(m, FailureMaterial):
            m = FailureMaterial(m.material, m.criteria, npts=cls.ng)
        return cls(conn, m, stress_update=su, **(dict(bv_energy='trapezoid') if su == 'jaumann' else {}))
    out = compare(make, X, floor=1e-6)
    if plastic:
        assert float(out[3][..., 0].max()) > 4e-3
    if case == 'failure':
        assert 0 < int(out[-1].sum()) < len(conn)


SHELLS = {'elastic': (lambda: ElasticSolid(E, NU, RHO), dict(N=2), 0), 'JC': (JCM, dict(N=5), 1), 'elastic modulus': (JCM, dict(N=3, hg_plastic='elastic', gradient='centre'), 1),
          'tabulated': (TABM, dict(N=3, bv_energy='trapezoid', length='fb', gradient='centre'), 1), 'all points': (lambda: J2JohnsonCookSolid(E, NU, RHO, hardening(eps_max=.0035)), dict(N=3, erosion='all'), 1),
          'failure volume': (failing(JCM, lambda: JohnsonCookFailure(.006)), dict(N=3), 1), 'failure area': (failing(TABM, lambda: JohnsonCookFailure(.006)), dict(N=3, charlen_source='area'), 1),
          'failure timestep': (failing(JCM, lambda: JohnsonCookFailure(.006)), dict(N=3, charlen_source='timestep', erosion='all'), 1),
          'damage': (failing(JCM, lambda: DuctileDamage([(DuctileInitiation([(.004, 0.)]), DamageEvolution('displacement', .02))])), dict(N=2), 1),
          'linear viscoelastic': (lambda: Viscoelastic(ElasticSolid(E, NU, RHO), [.3], [.1], [.1]), dict(N=2), 0)}


@pytest.mark.parametrize('case', SHELLS)
def test_thick_shells(case):
    mat, opt, plastic = SHELLS[case]
    X, conn = hexes()

    def make():
        m, k = mat(), dict(opt)
        if isinstance(m, FailureMaterial):
            m = FailureMaterial(m.material, m.criteria, npts=k['N'])
            m.charlen_source = k.pop('charlen_source', m.charlen_source)
        return TShell8(conn, m, **k)
    out = compare(make, X, floor=1e-6)
    if plastic:
        assert float(out[3][..., 0].max()) > 4e-3
    if 'failure' in case or case == 'all points':
        assert 0 < int(out[-1].sum()) < len(conn)


def test_every_solid_has_the_time_step_with_the_forces():
    X, conn = hexes()
    for b in (TShell8(conn, JCM(), N=3), Hex8R.radioss(conn, JCM(), isolid=24), Penta6(conn[:, [0, 1, 2, 4, 5, 6]], TABM())):
        s, b, out = run(b, X, None)
        kept = b._dt_of
        assert kept is not None and torch.equal(b.stable_dt_current(s), out[1]) and b._dt_of == kept
        b._dt_of = None
        assert torch.equal(b.stable_dt_current(s), out[1])


@pytest.mark.parametrize('kind', ['bt', 'qeph', 'tri'])
@pytest.mark.parametrize('N', [3, 9])
def test_points_of_shells(kind, N):
    X, conn = sheet()
    if kind == 'tri':
        conn = np.concatenate((conn[:, [0, 1, 2]], conn[:, [0, 2, 3]]))
    cls = dict(bt=Shell4, qeph=ShellQEPH, tri=Shell3)[kind]
    for k in (dict(), dict(c=0., n=1.), dict(eps_max=.05)):
        out = compare(lambda: cls(conn, 1.6, J2JohnsonCookPlaneStress(E, NU, RHO, hardening(**k)), N=N), X)
        assert float(out[3][..., 0].max()) > 5e-3


@pytest.mark.parametrize('kind', ['bt', 'qeph', 'tri', 'hex', 'tet4'])
def test_constant_hardening(kind):
    r"""Exponent n = 0, flow stress a + b also at zero plastic strain: the loop for one element and the vector loop agree"""
    h = hardening(a=.3, b=.2, n=0., c=0.)
    if kind in ('hex', 'tet4'):
        X, conn = hexes()
        mat = J2JohnsonCookSolid(E, NU, RHO, h)
        blk = (lambda: Hex8R(conn, mat)) if kind == 'hex' else (lambda: Tet4(conn[:, [0, 1, 3, 4]], mat, stress_update='corotational'))
    else:
        X, conn = sheet()
        blk = lambda: dict(bt=Shell4, qeph=ShellQEPH, tri=Shell3)[kind](conn[:, :3] if kind == 'tri' else conn, 1., J2JohnsonCookPlaneStress(E, NU, RHO, h))
    a, b = run(blk(), X, 'scalar')[2], run(blk(), X, None)[2]
    assert float(a[3][..., 0].max()) > 1e-3
    assert float((a[0] - b[0]).abs().max()) < 1e-10 * float(a[0].abs().max())


@pytest.mark.parametrize('k', [dict(), dict(eps_max=.01)])
def test_points_of_several_elements_together(k):
    r"""Shell4 updates the points of eight elements together: an element has the same bits whatever elements are beside it in the loop, flowing, elastic or deleted"""
    X, conn = sheet()                                 # 25 elements: the last group has one
    rng = np.random.default_rng(3)

    def state(order):
        b = Shell4(conn[order], 1.6, J2JohnsonCookPlaneStress(E, NU, RHO, hardening(**k)), N=5)
        s = fields(X, True)
        s.v[X[:, 0] < 12.] *= 1e-3                    # these elements stay elastic
        fuse_model(types.SimpleNamespace(blocks=[b]), strict=True)
        b.setup(s)
        for _ in range(60):
            s.u = s.u + 2e-4 * s.v
            b.forces(s, 2e-4)
        back = torch.as_tensor(np.argsort(order))
        return [getattr(b, q)[back] for q in ('sig', 'sv', 'eint', 'edis', 'thk', 'off', 'active', 'fe', 'dte')]
    ref = state(np.arange(len(conn)))
    ep = ref[1][..., 0].reshape(len(conn), -1).max(1).values
    assert float(ep.min()) == 0. and float(ep.max()) > 5e-3
    if k:
        assert 0 < int(ref[6].sum()) < len(conn)
    for order in (rng.permutation(len(conn)), np.arange(len(conn))[::-1].copy()):
        for x, y in zip(ref, state(order)):
            assert torch.equal(x, y)


PLIES = {'hashin': lambda: PlyDamage(135., 9., .3, 5., 1.6e-6, HashinCriterion(2., 1.2, .06, .15, .08), (.012, .010, .0006, .0012)),
         'viscous': lambda: PlyDamage(135., 9., .3, 5., 1.6e-6, HashinCriterion(2., 1.2, .06, .15, .08, alpha=1.), (.012, .010, .0006, .0012),
                                      eta=(1e-3, 0., 2e-3, 1e-3), shear='tensor', dmax=.95, erosion='progressive'),
         'puck': lambda: PlyDamage(135., 9., .3, 5., 1.6e-6, PuckCriterion(2., 1.2, .06, .15, .08), (.012, .010, .0006, .0012),
                                   failure='fibre+matrix')}


@pytest.mark.parametrize('kind', ['bt', 'qeph'])
@pytest.mark.parametrize('law', PLIES)
def test_damaged_plies(kind, law):
    r"""Plies with PlyDamage: groups of 9, 1 and 2 consecutive plies with an elastic one between them; the scalar loop gives the same bits"""
    X, conn = sheet()
    mat = PLIES[law]

    def make():
        m, orth, m2 = mat(), OrthotropicPlaneStress(135., 9., .3, 5., 1.6e-6), PLIES['hashin']()
        angles = (0., 45., -45., 90., 90., -45., 45., 0., 30., 10., 0., 60., 90.)
        sec = LayeredSection([Ply(.2, a, orth if k == 9 else m2 if k == 10 else m) for k, a in enumerate(angles)])
        return dict(bt=Shell4, qeph=ShellQEPH)[kind](conn, 2.6, sec, N=sec.N)
    out = compare(make, X, tol=0., squeeze=3.)
    d = out[3][..., 12:16].reshape(-1, 4).max(0).values
    assert (d > 0.).all(), d                          # every mode softens
    if law == 'puck':
        assert set(out[3][..., 25].unique().tolist()) >= {0., 1., 2., 3.}    # and every mode of the inter-fibre fracture is met
