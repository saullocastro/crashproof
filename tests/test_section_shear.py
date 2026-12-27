r"""Transverse shear stiffness of layered shells: ``shear_factor='section'``, the warning at the set-up, the time step, and the
compiled plies of :class:`ElasticPlaneStress` (:mod:`crashproof.explicit.section_shear`)"""
import math
import os
import sys
import warnings

import numpy as np
import pytest
import torch

VERIF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash')
sys.path[:0] = [os.path.join(VERIF, 'section_shear'), os.path.join(VERIF, 'distributed')]
import element_modes as em  # noqa: E402
import check_distributed as cd  # noqa: E402

from crashproof.explicit.batch_models import BatchSolver  # noqa: E402
from crashproof.explicit.composite import LayeredSection, OrthotropicPlaneStress, Ply  # noqa: E402
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.handover import apply_state, state_from_solver  # noqa: E402
from crashproof.explicit.interlaminar import TransverseShear  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.modes import lowest_modes  # noqa: E402
from crashproof.explicit.plane_stress import ElasticPlaneStress  # noqa: E402
from crashproof.explicit.restart import load_restart, save_restart  # noqa: E402
from crashproof.explicit.shell3 import Shell3  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ShellQEPH  # noqa: E402
from crashproof.explicit.shell4fi import Shell4FI  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
KINDS = [Shell4, ShellQEPH, Shell4FI, Shell3]
AL = ElasticPlaneStress(70e3, 0.3, 2.7e-9)


def honeycomb(tf=1., tc=18., G13=100., G23=40.):
    r"""Aluminium faces, core with different shear moduli in its two directions and almost no other stiffness"""
    core = OrthotropicPlaneStress(1., 1., 0., 1., 5e-11, G13=G13, G23=G23)
    return LayeredSection([Ply(tf, 0., AL, 3), Ply(tc, 0., core, 2), Ply(tf, 0., AL, 3)])


def strip(cls, section, L=400., n=40, turn=0., factor='section', ends=True):
    r"""Simply supported strip, one element wide, free of anticlastic bending by its symmetry sides; the strip runs at the
    angle ``turn`` (degrees) from the 0 direction of the section, which is the global X"""
    h = L / n
    x, y = np.meshgrid(np.linspace(0, L, n + 1), [0., h], indexing='ij')
    i = np.arange(2 * n + 2).reshape(n + 1, 2)
    c = np.stack([i[:-1, 0], i[1:, 0], i[1:, 1], i[:-1, 1]], 1)
    if cls is Shell3:
        c = np.concatenate((c[:, [0, 1, 2]], c[:, [0, 2, 3]]))
    X = np.c_[x.ravel(), y.ravel(), 0. * x.ravel()]
    al = np.arange(len(X))
    P = [Prescribed(al, (0, 1, 3, 5)), Prescribed(np.r_[i[0], i[-1]], (2,))]
    if turn:                                                  # by a quarter: X -> Y
        X = np.c_[-X[:, 1], X[:, 0], X[:, 2]]
        P = [Prescribed(al, (0, 1, 4, 5)), P[1]]
    b = cls(c, sum(p.t for p in section.plies), section, shear_factor=factor)
    return CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[b], prescribed=P, T=1.)


@pytest.mark.parametrize('cls', KINDS)
def test_stiffness_of_the_section(cls):
    r"""``kshear Gts`` in the axes of the layup is the stiffness of :class:`TransverseShear` (round-off) for a skewed element
    with any first node, and the factor is 5/6 for one material, as a section or alone (exact)"""
    P = np.array(em.TRI['skewed'] if cls is Shell3 else em.QUAD['skewed']) * 10.
    X = np.c_[P, np.zeros(len(P))]
    lay = lambda: LayeredSection([Ply(1., 0., em.UD), Ply(1., 45., em.UD), Ply(3., 20., em.UD)], ref=(1., 0.3, 0.))
    want = TransverseShear(lay()).G
    a = math.atan(0.3)
    want = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ want @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    for roll in range(len(P)):
        b = cls(np.roll(np.arange(len(P)), roll)[None], 5., lay(), shear_factor='section')
        s = em.State(X)
        b.setup(s)
        if cls is Shell4FI:
            g = b._kinematics(s.X0[b.c])
            R = torch.einsum('epij,ejk->epik', g['Q'][:, :4], g['R'])[0, :, :2, :2].numpy()
        else:
            R = b.geometry(s.X0[b.c])[0][:, :2, :2].numpy()
        K = b.kshear * np.einsum('eji,ejk,ekl->eil', R, b.material.Gts.numpy(), R)
        assert np.allclose(K, want, rtol=0., atol=1e-10 * want.max())
        for m in (AL, LayeredSection([Ply(1., 0., AL), Ply(4., 30., AL)])):
            b = cls(np.arange(len(P))[None], 5., m, shear_factor='section')
            b.setup(s)
            assert b.kshear == pytest.approx(5. / 6., rel=1e-13) and b._dt_f is None
            assert isinstance(m, LayeredSection) or b.kshear == 5. / 6.


def test_section_used_again_and_arguments():
    r"""A section that served a block with the option gives the mean moduli again to a block with a number; N = 1 of
    :class:`ShellQEPH` has no shear stiffness; another string is refused; a given stiffness is used and must be positive definite"""
    sec = honeycomb()
    own, s = [], em.State(np.c_[np.array(em.QUAD['square']) * 10., np.zeros(4)])
    for f in (5. / 6., 'section', 5. / 6.):
        b = ShellQEPH([[0, 1, 2, 3]], 20., sec, shear_factor=f)
        b.setup(s)
        own.append(sec.Gts.clone())
    assert torch.equal(own[0], own[2]) and not torch.equal(own[0], own[1])
    b = ShellQEPH([[0, 1, 2, 3]], 1., LayeredSection([Ply(1., 0., AL, 1)]), shear_factor='section')
    with pytest.warns(UserWarning, match='no bending stiffness'):
        b.setup(s)
    assert b.kshear == 0.
    with pytest.raises(ValueError, match="'section'"):
        Shell4([[0, 1, 2, 3]], 1., AL, shear_factor='plies')
    sec.given_shear = [[50., 5.], [5., 40.]]
    b = Shell4([[0, 1, 2, 3]], 20., sec, shear_factor='section')
    b.setup(s)
    assert np.allclose(b.kshear * sec.Gts[0].numpy(), sec.given_shear, rtol=1e-13)
    sec.given_shear = [[50., 60.], [60., 40.]]
    with pytest.raises(ValueError, match='positive definite'):
        b.setup(s)


@pytest.mark.parametrize('factor', ['section', 5. / 6.])
@pytest.mark.parametrize('kind', list(em.KINDS))
@pytest.mark.parametrize('name', ['aluminium/foam 1-18-1', 'stiff faces, equal G', 'unsymmetric 0/90', 'CFRP/honeycomb'])
def test_time_step(kind, name, factor):
    r"""The highest frequency in closed form is that of the stiffness matrix of the element, assembled from the forces for unit velocities
    (0.7 %, the hourglass modes are left out), and the time step, with the option or a number, is stable for one free element where bending or shear
    governs: `\Delta t\,\omega/2 \le 1` with 0.7 % for the same reason. The factor acts in the thick elements of the sandwich."""
    reduced = 0
    for shape in em.QUAD:
        for tl in (0.05, 1., 2.):
            b, s = em.block(kind, name, shape, 10. * tl, factor)
            w = em.frequency(b, s)[0]
            top, mem = (float(x[0]) for x in em.element_frequencies(b, s.X0[b.c]))
            r = float(b.stable_dt()[0]) * w / 2.
            hg = kind == 'ShellQEPH' and top < w and r < 0.95      # a mode of the stabilisation, far from the limit
            assert hg or top == pytest.approx(w, rel=7e-3), (shape, tl, top / w)
            assert r <= 1.007 or top <= mem * (1. + 1e-6), (shape, tl, r)
            assert float(b.stable_dt_current(s)[0]) == pytest.approx(float(b.stable_dt()[0]), rel=1e-12)
            reduced += b._dt_f is not None
    if kind == 'Shell4' and name.startswith('aluminium/foam'):
        assert reduced >= 2


@pytest.mark.parametrize('cls', KINDS)
def test_thick_strip_is_stable(cls):
    r"""A sandwich strip twice as thick as its elements are long, factor 5/6, keeps its energy in free vibration over 600 increments (2 %). With
    the time step of the membrane waves it diverged after about 50"""
    m = strip(cls, honeycomb(), 200., 20, factor=5. / 6.)
    m.v0 = np.zeros_like(m.X0)
    m.v0[:, 2] = 1e3 * np.sin(np.pi * m.X0[:, 0] / 200.) * (1. + 1e-3 * np.random.default_rng(0).uniform(-1, 1, len(m.X0)))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        s = CrashSolver(m)
    assert s.model.blocks[0]._dt_f is not None
    s.step()
    E0 = s.E['ALLKE'] + s.E['ALLIE']
    for _ in range(600):
        s.step()
    assert s.E['ALLKE'] + s.E['ALLIE'] == pytest.approx(E0, rel=2e-2)


def test_time_step_without_elastic_constants():
    r"""A layered block with plies that have no elastic constants keeps the time step of the membrane waves"""
    class Bare(object):
        r"""Elastic ply that does not tell its constants"""

        def __init__(self):
            self.m = OrthotropicPlaneStress(70e3, 70e3, .3, 27e3, 2.7e-9)

        def __getattr__(self, k):
            if k in ('m', 'E1', 'E2', 'nu12', 'G12') or k.startswith('__'):
                raise AttributeError(k)
            return getattr(self.m, k)
    b = Shell4([[0, 1, 2, 3]], 20., LayeredSection([Ply(1., 0., AL, 3), Ply(18., 0., Bare(), 2), Ply(1., 0., AL, 3)]))
    b.setup(em.State(np.c_[np.array(em.QUAD['square']) * 10., np.zeros(4)]))
    assert b._dt_f is None


def reference(turn, L):
    r"""Sandwich beam in cylindrical bending: `D`, `S = G_c d^2/t_c` (thin-face formula) and the mass per area"""
    tf, tc, G = 1., 18., 40. if turn else 100.
    d = tf + tc
    D = 70e3 / 0.91 * (tf * d ** 2 / 2. + tf ** 3 / 6.)
    return D, G * d ** 2 / tc, 2 * tf * 2.7e-9 + tc * 5e-11


@pytest.mark.parametrize('turn', [0., 90.])
@pytest.mark.parametrize('cls', KINDS)
def test_frequency_of_a_sandwich_beam(cls, turn):
    r"""First frequency of a simply supported strip along and across the stiff direction of the core against the sandwich beam
    with shear, `\omega^2 = (\pi/L)^4 D/(m (1 + \pi^2 D/(L^2 S)))` (Allen 1969), within 1 %: rotary inertia (0.3 %), face shear and the mesh. The
    default 5/6 is more than 10 % too high."""
    L = 400.
    D, S, m = reference(turn, L)
    f = math.pi / (2 * L ** 2) * math.sqrt(D / m) / math.sqrt(1 + math.pi ** 2 * D / (L ** 2 * S))
    got = lowest_modes(CrashSolver(strip(cls, honeycomb(), L, turn=turn)), 1).frequency[0]
    assert got == pytest.approx(f, rel=1e-2)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert lowest_modes(CrashSolver(strip(cls, honeycomb(), L, turn=turn, factor=5. / 6.)), 1).frequency[0] > 1.1 * f


@pytest.mark.parametrize('name', ['fused', 'device time', 'restart', 'hand-over'])
def test_ways_to_run(tmp_path, name):
    r"""Thick sandwich plate of three shell types with ply damage in the faces: compiled blocks, device time, and restart give the
    torch run (1e-9 of the largest displacement; the restart bitwise the run without it); after a hand-over the motion goes on as without it (1e-3)"""
    n = 120

    def go(s, k):
        for _ in range(k):
            s.step()
        return s
    fuse = lambda m: (fuse_model(m, strict=True), m)[1]
    kw = dict(damage=False, speed=1e4) if name == 'hand-over' else {}          # the state of damaged plies cannot be handed over
    a = go(CrashSolver(cd.sandwich(**kw)), n)
    assert all(b._dt_f is not None for b in a.model.blocks) and a.E['ALLIE'] > 0.
    if name in ('fused', 'device time'):
        b = go(CrashSolver(fuse(cd.sandwich()), device_time=name == 'device time'), n)
    else:
        q = go(CrashSolver(fuse(cd.sandwich(**kw))), n // 2)
        m = cd.sandwich(**kw)
        if name == 'hand-over':
            apply_state(m, state_from_solver(q))
        b = CrashSolver(fuse(m))
        if name == 'restart':
            save_restart(q, str(tmp_path / 'r.rst'))
            load_restart(b, str(tmp_path / 'r.rst'))
        for x, y in zip(q.model.blocks, b.model.blocks):
            assert torch.allclose(x.tau, y.tau, rtol=1e-12, atol=0.)
            # the handed-over model starts on the deformed shape, whose element axes turn a little against the ply axes
            tol = 0. if name == 'restart' else 2e-3
            assert x.kshear == y.kshear and torch.allclose(x._dt_f, y._dt_f, rtol=tol, atol=0.)
            assert torch.allclose(x.material.Gts, y.material.Gts, rtol=0., atol=tol * float(x.material.Gts.max()))
        if name == 'hand-over':                               # the motion afterwards is that of a new run (first half step)
            assert torch.equal(b.X0 + b.u, q.X0 + q.u) and torch.allclose(b.v, q.v + 0.5 * q.dt_prev * q.a, rtol=1e-14, atol=0.)
            # without the viscous hourglass forces of the last increment, which follow from the velocities again
            assert float((b.fint - q.fint).abs().max()) < 1e-2 * float(q.fint.abs().max())
            x1, h = (q.X0 + q.u).clone(), 0.999 * q.dt
            for s, t1 in ((q, float(q.t)), (b, 0.)):          # the same times in both runs
                for k in range(60):
                    s.step(t1 + (k + 1) * h - float(s.t))
            assert float((b.X0 + b.u - q.X0 - q.u).abs().max()) < 1e-3 * float((q.X0 + q.u - x1).abs().max())
            return
        go(b, n // 2)
        assert torch.equal(b.u, go(q, n // 2).u)
    assert float(b.t) == pytest.approx(float(a.t), rel=1e-10)
    assert float((a.u - b.u).abs().max()) < 1e-9 * float(a.u.abs().max())
    for x, y in zip(a.model.blocks, b.model.blocks):
        assert torch.allclose(x.tau, y.tau, rtol=0., atol=1e-9 * float(x.tau.abs().max()))


def test_batch():
    r"""Designs of two element sizes, whose time steps are reduced by different factors, give in one batch the elements the time
    steps of a run alone (bitwise)"""
    mk = [lambda: cd.sandwich(), lambda: cd.sandwich(scale=1.3)]
    fuse = lambda m: (fuse_model(m, strict=True), m)[1]
    s = BatchSolver([fuse(f()) for f in mk])
    assert s.model.joined == 3
    for v, f in zip(s.views, mk):
        a = CrashSolver(fuse(f()))
        for x, y in zip(a.model.blocks, v.model.blocks):
            assert x.kshear == y.kshear
            assert torch.equal(x.stable_dt_current(a), y.stable_dt_current(v)) and torch.equal(x.material.Gts, y.material.Gts)


def test_warning_at_the_setup():
    r"""One warning per block with a sandwich and a number as factor, with the block, both values and the option, not repeated by a second
    set-up; none with the option, for one material, for a solid laminate and for a factor of zero"""
    def caught(*blocks):
        X = np.c_[np.array(em.QUAD['square']) * 10., np.zeros(4)]
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            m = CrashModel(X0=X, rot=np.ones(4, bool), blocks=list(blocks), T=1.)
            CrashSolver(m), CrashSolver(m)
        return [str(x.message) for x in w if 'times as stiff' in str(x.message)]
    c = [[0, 1, 2, 3]]
    ud = lambda *a: LayeredSection([Ply(.25, x, em.UD) for x in a])
    t = caught(ShellQEPH(c, 1., AL), Shell4(c, 20., honeycomb()), Shell4FI(c, 20., honeycomb()))
    assert len(t) == 2 and all(x in t[0] for x in ('block 1', '0.8333', "shear_factor='section'")) and 'block 2' in t[1]
    k = float(t[0].split('whose factor is ')[1].split(';')[0])
    b = Shell4(c, 20., honeycomb(), shear_factor='section')
    assert not caught(b) and b.kshear == pytest.approx(k, rel=1e-3)
    assert not caught(ShellQEPH(c, 2., ud(0, 90, 45, -45, -45, 45, 90, 0)), Shell4(c, 1., ud(0, 90, 90, 0)), Shell4(c, .5, ud(0, 90)),
                      Shell4(c, 20., honeycomb(), shear_factor=0.), Shell4(c, 5., LayeredSection([Ply(5., 0., AL)])))
    assert 'times as stiff' in caught(Shell4(c, 1., ud(0, 0), shear_factor=0.1))[0]


def test_abaqus_reader(tmp_path):
    r"""Composite sections of S4R, S4 and S3R take the stiffness of the plies, S4RS keeps 5/6; the values of ``*TRANSVERSE SHEAR STIFFNESS``
    (force per length) replace it; a homogeneous section keeps 5/6 and takes a given stiffness as its factor"""
    from crashproof.explicit.from_abaqus import AbaqusWarning, model_from_abaqus

    def read(kind, section):
        p = tmp_path / 'a.inp'
        p.write_text('*Node\n1, 0, 0, 0\n2, 10, 0, 0\n3, 10, 10, 0\n4, 0, 10, 0\n*Element, type=%s, elset=E\n1, 1, 2, 3%s\n%s'
                     '*Material, name=AL\n*Density\n2.7e-9,\n*Elastic\n70000., 0.3\n%s'
                     '*Step\n*Dynamic, Explicit\n, 1e-3\n*End Step\n' % (kind, '' if '3' in kind[:2] else ', 4', section, core if 'CO' in section else ''))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', AbaqusWarning)
            b = model_from_abaqus(str(p)).blocks[0]
        b.setup(em.State(np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]], float)))
        return b
    core = '*Material, name=CO\n*Density\n1e-10,\n*Elastic\n70., 0.3\n'
    comp = '*Shell Section, elset=E, composite\n1., 3, AL, 0.\n18., 3, CO, 0.\n1., 3, AL, 0.\n'
    given = '*Transverse Shear Stiffness\n900., 700., 20.\n'
    for kind in ('S4R', 'S4', 'S3R'):
        b = read(kind, comp)
        assert np.allclose(b.kshear * b.material.Gts[0].numpy(), TransverseShear(b.material).G, rtol=1e-12, atol=1e-10)
        b = read(kind, comp + given)
        R = b.kshear * b.material.Gts[0] * 20.
        assert np.allclose(np.linalg.eigvalsh(R.numpy()), np.linalg.eigvalsh([[900., 20.], [20., 700.]]), rtol=1e-12)
    assert read('S4RS', comp).shear_factor == 5. / 6.
    hom = '*Shell Section, elset=E, material=AL\n2., 5\n'
    assert read('S4R', hom).kshear == 5. / 6.
    b = read('S4R', hom + '*Transverse Shear Stiffness\n30000., 30000., 0.\n')
    assert b.kshear * AL.G * 2. == pytest.approx(30000., rel=1e-12)


@pytest.mark.parametrize('cls', [Shell4, ShellQEPH, Shell3])
def test_elastic_plies_compile(cls):
    r"""A sandwich with :class:`ElasticPlaneStress` plies compiles and follows torch (1e-11), with thickness changes"""
    def run(fuse):
        m = strip(cls, LayeredSection([Ply(1., 0., AL, 2), Ply(18., 0., ElasticPlaneStress(70., 0.3, 1e-10), 2), Ply(1., 0., AL, 2)]), n=10)
        m.blocks[0].ithick = True
        m.v0 = np.zeros_like(m.X0)
        m.v0[:, 2] = 1e4 * np.sin(np.pi * m.X0[:, 0] / 400.)
        if fuse:
            assert fuse_model(m, strict=True) == 1
        s = CrashSolver(m)
        for _ in range(200):
            s.step()
        return s
    a, b = run(False), run(True)
    assert float(a.u.abs().max()) > 0.1
    assert float((a.u - b.u).abs().max()) < 1e-11 * float(a.u.abs().max())
    x, y = a.model.blocks[0], b.model.blocks[0]
    assert torch.allclose(x.thk, y.thk, rtol=1e-13, atol=0.) and float((x.sig - y.sig).abs().max()) < 1e-10 * float(x.sig.abs().max())


@cuda
@pytest.mark.parametrize('graph', [False, True])
def test_cuda(graph):
    r"""The compiled sandwich plate on CUDA is that of the CPU (1e-9), and increments replayed from a CUDA graph are bitwise the
    eager ones, with one capture"""
    from crashproof.explicit.determinism import set_deterministic
    prev = set_deterministic(True)

    def go(dev, **kw):
        m = cd.sandwich()
        fuse_model(m, strict=True)
        s = CrashSolver(m, device=dev, **kw)
        for _ in range(200):
            s.step()
        return s
    try:
        a = go('cuda', device_time=True, cuda_graph=graph)
        b = go('cuda', device_time=True, cuda_graph=False) if graph else go('cpu')
        if graph:
            assert a._graph.captures == 1 and torch.equal(a.u, b.u) and torch.equal(a.model.blocks[0].tau, b.model.blocks[0].tau)
        assert float((a.u.cpu() - b.u.cpu()).abs().max()) < 1e-9 * float(b.u.abs().max())
    finally:
        set_deterministic(prev)
