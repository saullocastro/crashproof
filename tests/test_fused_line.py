r"""Compiled trusses and beams (:mod:`crashproof.explicit.fused_line`) against the torch blocks.

Every case is a small lattice of line elements, clamped at the bottom, whose other nodes start with random
velocities. Whole runs are compared, so that every state of the blocks (yield, gap, failure, removal) is reached.
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'connectors', 'fibre'))

from crashproof.explicit import fused_line as fl
from crashproof.explicit.beam import Beam
from crashproof.explicit.beam_sections import abaqus_section, radioss_section
from crashproof.explicit.failure import JohnsonCookFailure
from crashproof.explicit.fibre_beam import FibreBeam
from crashproof.explicit.fused_shell import fuse_model
from crashproof.explicit.model import CrashModel, Prescribed
from crashproof.explicit.plane_stress import AdiabaticHeating, JohnsonCookHardening
from crashproof.explicit.restart import load_restart, save_restart
from crashproof.explicit.sections import Section, attach_sections
from crashproof.explicit.solver import CrashSolver
from crashproof.explicit.quadratic_beam import QuadraticBeam
from crashproof.explicit.spring import Spring4, Spring13, SpringLaw
from crashproof.explicit.tabulated import TabulatedHardening
from crashproof.explicit.truss import Truss

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
E, NU, RHO = 210., 0.3, 7.85e-6          # kN, mm, ms, kg
B = 5.                                   # side of the square section
SEC = (B * B, B ** 4 / 12., B ** 4 / 12., 0.141 * B ** 4)
N = 200
STATE = ('F', 'M', 'Fd', 'Md', 'triad', 'Lold', 'stress', 'epsp', 'rate', 'area_now', 'temp', 'eint', 'edis', 'edamp', 'off',
         'active', 'twist', 'damage', 'alive', 'sigf', 'svf', 'Fel', 'Mel', 'f', 'd', 'dl', 'ey', 'gam')

jc = lambda **k: JohnsonCookHardening(0.3, 0.5, 0.4, **k)
RATE = dict(c=0.05, eps_dot0=1e-3)
HEAT = dict(m=1.1, t_melt=1500., t_ref=20.)
heat = lambda: AdiabaticHeating(20., rho_cp=3.6e-3)
_c = lambda f: (np.array([0., 0.05, 0.2, 1.]), f * np.array([0.3, 0.38, 0.45, 0.6]))
tab = lambda **k: TabulatedHardening([_c(1.), _c(1.2), _c(1.5)], rates=[1e-3, 1., 100.], **k)
fail = lambda: JohnsonCookFailure(0.02, 0.05, -1.5, d4=0.02, eps_dot0=1e-3)


def _hinges(ne):
    r = np.zeros((ne, 2, 3), bool)
    r[::3, 0, 1:] = True                 # hinge about y and z at node 1
    r[1::6, :, 0] = True                 # torsion at both ends
    r[4::6] = True, True, False
    r[2::9, 1, 2] = True
    return r


truss = lambda **k: lambda c: Truss(c, SEC[0], E, NU, RHO, **k)
beam = lambda **k: lambda c: Beam(c, *SEC, E, NU, RHO, **k)
PL = dict(yield_a=0.3, hard_b=0.5, hard_n=0.4)
B31 = dict(df=1e-30, shear_factors=(0.85, 0.8), scf=0.25)
TRUSS = {
    't_el': truss(),
    't_gap': truss(area='constant', gap=0.3),
    't_jc': truss(hardening=jc(eps_max=0.12)),
    't_rate': truss(hardening=jc(vp=1, **RATE), area='incompressible', eps_t=0.15, eps_c=0.2),
    't_filter': truss(hardening=jc(vp=3, fcut=50., **RATE), gap=0.1),
    't_heat': truss(hardening=jc(vp=1, fcut=50., **RATE, **HEAT), thermal=heat()),
    't_tab': truss(hardening=tab(vp=1)),
    't_tab_log': truss(hardening=tab(vp=2, fcut=80., log_interp=True)),
}
BEAM = {
    'b_el': beam(),
    'b_euler': beam(ishear=1, dm=0.05, df=0.02),
    'b_rel': beam(release='hinges'),
    'b_pl': beam(eps_max=0.1, sig_max=0.45, **PL),
    'b_rate': beam(hard_c=0.05, eps_dot0=1e-3, icc=2, sig_max=0.5, **PL),
    'b_fail': beam(failure=fail(), hard_c=0.02, eps_dot0=1e-3, **PL),
    'b_b31': beam(twist_axial='average', **B31),
    'b_b31_pl': beam(twist_axial='average', **B31, **PL),
    'b_factors': beam(shear_factors=(0.85, 0.8), **PL),
    'b_b31_rel': beam(release='hinges', **B31),
    'b_inertia': beam(rotary_inertia='section', dm=0.05, **PL),
    'b_sec_el': beam(shear_axes='section', dm=0.05, df=0.02),
    'b_sec_b31': beam(shear_axes='section', twist_axial='average', rotary_inertia='section', **B31, **PL),
    'b_sec_fail': beam(shear_axes='section', failure=fail(), hard_c=0.02, eps_dot0=1e-3, **PL),
}
box = lambda: radioss_section(1, 3, (B, B))
fibre = lambda sec=box, **k: lambda c: FibreBeam(c, sec(), E, NU, RHO, **k)
FIBRE = {
    'f_el': fibre(),
    'f_t18': fibre(hardening=jc(eps_max=0.1), scf=0., df=0.01, dm=0.01, rotary_inertia='radioss'),
    'f_elshear': fibre(hardening=jc(vp=3, fcut=50., **RATE), shear='elastic', fail_fraction=0.5),
    'f_rate': fibre(hardening=jc(vp=1, eps_max=0.15, **RATE), twist_axial=True, scf=0.25, fail_points=3),
    'f_heat': fibre(hardening=jc(vp=1, **RATE, **HEAT), thermal=heat(), twist_axial='average', section_poisson=0.5),
    'f_fail': fibre(hardening=jc(), failure=fail(), flow='radial', section_poisson=0.3),
    'f_tab': fibre(hardening=tab(vp=2)),
    'f_open': fibre(lambda: abaqus_section('I', (4., 8., 6., 5., 0.8, 0.7, 0.6)), hardening=jc(eps_max=0.1), shear='elastic',
                    rotary_inertia='section'),
    'f_sec_el': fibre(shear_axes='section', df=0.02),
    'f_sec_b31': fibre(shear_axes='section', hardening=jc(), scf=0.25, shear='elastic', twist_axial='average'),
    'f_sec_open': fibre(lambda: abaqus_section('I', (4., 8., 6., 5., 0.8, 0.7, 0.6)), shear_axes='section', hardening=jc(eps_max=0.1),
                        scf=0.25, shear='elastic', twist_axial='average'),
}


def _springs():
    r"""Springs with the stiffness of the beams; the five laws of ``Spring4`` in turn, all of them in ``Spring13``"""
    x = np.array([-60., -10., -0.5, 0., 0.5, 10., 60.])
    y = np.array([-12., -9., -7., 0., 7.5, 10., 14.])
    c, low, g = (x, y), (x, 0.4 * y - 0.5), (np.array([-300., 0., 300.]), np.array([0.3, 0., 0.4]))
    ax = {0: SpringLaw(K=14., fct=c, H=0), 1: SpringLaw(K=20., C=0.002, fct=c, H=1), 2: SpringLaw(K=20., fct=c, H=2, B=0.1, D=2.),
          4: SpringLaw(K=20., fct=c, fct3=low, H=4, fct2=g, F=1.3, E=0.8),
          7: SpringLaw(K=20., A=1.1, fct=c, fct3=low, H=7, Ascale=0.9)}
    out = {'s4_lin': lambda e: Spring4(e, 0.01, SpringLaw(K=20., C=0.01, dmin=-1.5, dmax=2.))}
    for h, q in ax.items():
        out['s4_h%d' % h] = lambda e, q=q: Spring4(e, 0.01, q, ileng=False)
    out['s4_ileng'] = lambda e: Spring4(e, 2e-4, SpringLaw(K=900., fct=(x / 50., y), H=1), ileng=True)
    lin = [SpringLaw(K=k, C=c1) for k, c1 in ((8., 0.001), (7., 0.), (900., 0.02), (2e3, 0.), (2.5e3, 0.))]
    out['s13_lin'] = lambda e: Spring13(e, 0.01, 6., [SpringLaw(K=20.)] + lin)
    rot = lambda h: SpringLaw(K=3e3, fct=(x / 60., 60. * y), fct3=(x / 60., 24. * y), H=h, dmin=-0.015, dmax=0.015)
    out['s13_pl'] = lambda e: Spring13(e, 0.01, 6., [ax[1], ax[2], ax[4], rot(1), rot(7), rot(1)])
    out['s13_ileng'] = lambda e: Spring13(e, 2e-4, 0.12, [SpringLaw(K=900., fct=(x / 50., y), H=1)]
                                          + [SpringLaw(K=50. * q.K, C=50. * q.C) for q in lin], ileng=True)
    return out


SPRING = _springs()
CASES = {**TRUSS, **BEAM, **FIBRE, **SPRING}
#: rate terms without a filter, and springs that change stiffness at zero, amplify round-off (two torch runs that start 1e-14 apart are 5e-4 apart in ``v``
#: after 300 increments of t_rate``), so these cases are compared after 60 increments
SHORT = ('t_rate', 't_heat', 'b_rate', 'f_rate', 'f_heat', 's4_h0', 's4_h2')
#: largest difference from the torch block; two torch runs whose start velocities differ in the last bit are up to 3.5e-8 (``f_rate``)
#: and 7e-9 (``f_heat``) apart after these 60 increments
TOL = dict(f_rate=1e-7, f_heat=1e-7)
#: cases that lose elements or section points in the increments compared
REMOVED = ('t_jc', 't_rate', 'b_pl', 'b_fail', 'f_t18', 'f_rate', 'f_fail', 'f_open', 'b_sec_fail',
           'f_sec_open', 's4_lin', 's13_pl')


def model(name, seed=1, speed=None):
    r"""Lattice of 2 x 2 x 3 cells of 50 mm with diagonals, one block of the case ``name``"""
    n = (3, 2, 2)
    ids = np.arange((n[0] + 1) * (n[1] + 1) * (n[2] + 1)).reshape([i + 1 for i in n])
    X = 50. * np.stack(np.meshgrid(*[np.arange(i + 1.) for i in n], indexing='ij')[::-1], 3).reshape(-1, 3)
    p = lambda a, b: np.c_[a.ravel(), b.ravel()]
    c = np.vstack([p(ids[:-1], ids[1:]), p(ids[1:, :, :-1], ids[1:, :, 1:]), p(ids[1:, :-1], ids[1:, 1:]),
                   p(ids[:-1, :, :-1], ids[1:, :, 1:]), p(ids[:-1, :-1], ids[1:, 1:]), p(ids[1:, :-1, :-1], ids[1:, 1:, 1:])])
    rng = np.random.default_rng(seed)
    X = X + rng.uniform(-3., 3., X.shape)
    base = ids[0].ravel()
    v0 = rng.uniform(-1., 1., X.shape) * (speed or (30. if '_el' in name or 'rel' in name or name == 'b_euler' else 60. if name[0] == 's' else 120.))
    v0[base] = 0.
    blk = CASES[name](c)
    if getattr(blk, 'release', None) is not None:       # 'hinges' stands for the pattern of _hinges
        blk.set_release(_hinges(len(c)))
    rot = not name.startswith(('t_', 's4'))
    w0 = None
    if name.startswith('s13'):                          # rotations large enough for the rotational laws
        w0 = rng.uniform(-2., 2., X.shape)
        w0[base] = 0.
    return CrashModel(X0=X, rot=np.ones(len(X), bool) if rot else None, blocks=[blk], v0=v0, w0=w0, T=1e3, dt_factor=0.8,
                      prescribed=[Prescribed(base, (0, 1, 2, 3, 4, 5) if rot else (0, 1, 2))])


def state(s):
    r"""Copies of the solver and block states"""
    out = {k: getattr(s, k) for k in ('u', 'v', 'w', 'a', 'rf', 'fint', 'mint') if torch.is_tensor(getattr(s, k, None))}
    for i, b in enumerate(s.model.blocks):
        out.update({'%d.%s' % (i, k): getattr(b, k) for k in STATE if torch.is_tensor(getattr(b, k, None))})
        out.update({'%d.st.%s' % (i, k): v for k, v in getattr(b, 'st', {}).items() if k != 'e'})
    out['E'] = torch.tensor([float(s.E[k]) for k in sorted(s.E)] + [float(s.t), float(s.dt)])
    return {k: v.detach().cpu().clone() for k, v in out.items()}


def run(name, fused, n=N, device='cpu', **kw):
    r"""Solver after ``n`` increments of a case"""
    m = model(name)
    if fused:
        assert fuse_model(m, strict=True) == 1 and type(m.blocks[0]).__name__.startswith('Fused')
    s = CrashSolver(m, device=device, **kw)
    for _ in range(n):
        s.step()
    return s


def differences(a, b):
    r"""Largest difference of each state over its largest value (flags: number of different entries)"""
    assert a.keys() == b.keys()
    d = {}
    for k in a:
        x, y = a[k].double(), b[k].double()
        assert torch.isfinite(x).all() and torch.isfinite(y).all(), k
        d[k] = float((x - y).abs().max()) / (1. if a[k].dtype == torch.bool else max(float(x.abs().max()), 1e-12))
    return d


def close(a, b, tol):
    d = differences(a, b)
    bad = {k: v for k, v in d.items() if not v <= tol}
    assert not bad, bad


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=cuda)])
@pytest.mark.parametrize('name', CASES)
def test_run_equals_torch(name, device):
    r"""Every state of the solver and of the block equals that of the torch block: 1e-8 (``TOL``: 1e-7) of the largest entry after
    200 increments, or 60 (``SHORT``). The cases are not trivial: plastic strain with a hardening, removal in
    ``REMOVED``."""
    n = 60 if name in SHORT else N
    s = run(name, True, n, device)
    close(state(run(name, False, n, device)), state(s), TOL.get(name, 1e-8))
    b = s.model.blocks[0]
    if getattr(b, 'hardening', None) is not None or getattr(b, 'plastic', False):
        assert float(b.peeq().max()) > 0.02
    if '_sec_' in name:
        assert float(b.gam.abs().max()) > 2e-3
    if name in ('s4_h1', 's4_h2', 's4_ileng', 's13_pl', 's13_ileng'):
        assert float(b.st['dp'].abs().max(0).values[-1 if name == 's13_pl' else 0]) > 1e-3
    gone = int((~b.active).sum()) + (int((~b.alive).sum()) if hasattr(b, 'alive') else 0)
    assert (gone > 0) == (name in REMOVED), gone


def _modes(s):
    r"""Frequencies of the lowest modes; None when refused because the state yields (the forces are not smooth)"""
    from crashproof.explicit.modes import lowest_modes
    try:
        return np.asarray(lowest_modes(s, 4).frequency)
    except NotImplementedError as e:
        assert 'not smooth' in ' '.join(str(e).split())
        return None


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=cuda)])
@pytest.mark.parametrize('name', ['t_el', 't_jc', 'b_el', 'b_rel', 'b_b31', 'b_pl', 'b_sec_el', 'f_el', 'f_t18', 'f_sec_el', 's4_lin',
                                  's13_lin'])
def test_modes_and_strength(name, device):
    r"""The design checks read and put back the compiled state.

    Natural frequencies after 40 increments equal those of the torch block to 1e-5; the run that continues after
    ``lowest_modes`` is bitwise that without it; the reserve factors of blocks with a von Mises stress agree to 1e-8."""
    from crashproof.explicit.failure_index import Rule, StrengthAssessment
    s, ref = run(name, True, 40, device), run(name, False, 40)
    f, g = _modes(s), _modes(ref)
    if f is None or g is None:
        b = ref.model.blocks[0]
        assert f is g and (getattr(b, 'hardening', None) is not None or getattr(b, 'plastic', False)), (f, g)
    else:
        assert g.min() > 0. and np.allclose(f, g, rtol=1e-5, atol=0.), (f, g)
    for _ in range(40):
        s.step()
    a, b = state(run(name, True, 80, device)), state(s)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    if hasattr(ref.model.blocks[0], 'mises'):
        rf = []
        for q in (s, run(name, False, 80)):
            r = StrengthAssessment(Rule('von_mises', {'yield': 0.3}))
            r.setup(q)
            r.evaluate()
            rf.append(r.envelope(0)['rf'])
        assert np.isfinite(rf[1]).any() and np.allclose(rf[0], rf[1], rtol=1e-8, atol=0., equal_nan=True)


@pytest.mark.parametrize('name', ['t_filter', 'b_pl', 'b_rel', 'b_sec_b31', 'f_t18', 'f_sec_b31', 's13_pl'])
def test_threads(name):
    r"""The result does not depend on the number of threads, bit for bit"""
    n0 = torch.get_num_threads()
    out = []
    try:
        for k in (1, 3):
            torch.set_num_threads(k)
            m = model(name)
            m.blocks = [CASES[name](np.tile(m.blocks[0].conn, (3, 1)))]     # above the size that runs on one thread
            if name == 'b_rel':
                m.blocks[0].set_release(_hinges(m.blocks[0].ne))
            fuse_model(m, strict=True)
            s = CrashSolver(m)
            for _ in range(100):
                s.step()
            out.append(state(s))
    finally:
        torch.set_num_threads(n0)
    assert all(torch.equal(out[0][k], out[1][k]) for k in out[0])


@pytest.mark.parametrize('device, graph', [('cpu', False), pytest.param('cuda', False, marks=cuda),
                                           pytest.param('cuda', True, marks=cuda)])
@pytest.mark.parametrize('name', CASES)
def test_device_time(name, device, graph):
    r"""Time increment kept on the device, and replayed CUDA graphs: the states of the default mode to 1e-8 (``TOL``: 1e-7)"""
    n = 60 if name in SHORT else 100
    s = run(name, True, n, device, device_time=True, cuda_graph=graph)
    assert s.device_time and (not graph or s._graph.replays > 0)
    close(state(run(name, True, n, device, device_time=False)), state(s), TOL.get(name, 1e-8))


@pytest.mark.parametrize('name', ['t_heat', 'b_fail', 'b_b31_pl', 'b_rel', 'b_sec_b31', 'f_heat', 'f_t18', 'f_sec_b31', 's4_h1',
                                  's13_pl'])
def test_restart(name, tmp_path):
    r"""A run continued from a restart file equals the uninterrupted run bit for bit; the file of a torch run
    continues with compiled blocks (1e-8 of the largest entry, ``TOL``: 1e-7)"""
    path = str(tmp_path / 'a.rst')
    n = 60 if name in SHORT else 100
    ref = state(run(name, True, n))
    for fused, tol in ((True, 0.), (False, TOL.get(name, 1e-8))):
        save_restart(run(name, fused, 40), path)
        s = run(name, True, 0)
        load_restart(s, path)
        for _ in range(n - 40):
            s.step()
        close(ref, state(s), tol)


@pytest.mark.parametrize('name', ['t_jc', 'b_pl', 'b_sec_b31', 'f_t18', 'f_sec_b31', 's4_h1', 's13_pl'])
def test_section(name):
    r"""A section through the elements gives the force and moment of the torch blocks (1e-8)"""
    out = []
    for fused in (False, True):
        m = model(name)
        blk, z = m.blocks[0], m.X0[:, 2]
        cut = np.nonzero((z[blk.conn].min(1) < 60.) & (z[blk.conn].max(1) > 60.))[0]
        nodes = np.unique(blk.conn[cut])
        sec = Section(nodes[z[nodes] < 60.], [(blk, cut)], iframe=3)
        if fused:
            fuse_model(m, strict=True)
        attach_sections(m, [sec])
        m.monitors = [sec]
        s = CrashSolver(m)
        for _ in range(60):
            s.step()
        out.append([np.array([np.atleast_1d(h[1][k]) for h in sec.history]) for k in ('F', 'Mg')])
    for a, b in zip(*out):
        assert np.abs(a).max() > 0. and np.abs(a - b).max() < 1e-8 * np.abs(a).max()


def test_time_step():
    r"""Element time steps on a given geometry equal those of the torch blocks, also after ``u`` changed"""
    for name in ('t_jc', 'b_pl', 'b_b31', 'b_inertia', 'b_sec_b31', 'f_t18', 'f_open', 's13_pl', 's13_ileng'):
        a, b = run(name, False, 0), run(name, True, 0)
        for k in range(2):
            du = torch.as_tensor(np.random.default_rng(k).uniform(-2., 2., a.u.shape))
            x, y = [s.model.blocks[0].stable_dt_current(s) for s in (a, b)]
            assert float(((x - y) / x).abs().max()) < 1e-13
            a.u += du
            b.u += du


@pytest.mark.parametrize('kind', ['truss', 'beam', 'spring4', 'spring13'])
def test_time_step_erosion_finds_the_same_blocks(kind):
    r"""``TimeStepErosion`` deletes the elements of blocks with ``stable_dt_current``: compiled blocks have it where the torch blocks have.
    ``Spring4`` with a mass has a constant step and no such method; its compiled version had one and lost all its springs here."""
    from crashproof.explicit.failure import TimeStepErosion
    X = np.array([[0., 0., 0.], [10., 0., 0.], [20., 0., 0.]])
    c = np.array([[0, 1], [1, 2]])
    law = SpringLaw(K=2.)
    mk = dict(truss=lambda: Truss(c, 25., E, NU, RHO), beam=lambda: Beam(c, *SEC, E, NU, RHO), spring4=lambda: Spring4(c, 1e-3, law),
              spring13=lambda: Spring13(c, 1e-3, 1e-2, [law] * 6))[kind]
    out = []
    for fused in (False, True):
        m = CrashModel(X0=X, rot=np.ones(3, bool), blocks=[mk()], v0=np.zeros((3, 3)), T=1.)
        if fused:
            assert fl.fuse_lines(m, strict=True)[0] == 1
        s = CrashSolver(m)
        s.step()
        TimeStepErosion(1e3)(s)                                # above every step
        out.append((s.model.blocks[0].active.tolist(), s.next_dt()))
    assert out[0][0] == out[1][0] == [kind == 'spring4'] * 2
    assert out[1][1] == pytest.approx(out[0][1], rel=1e-12)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=cuda)])
def test_abaqus_deck(tmp_path, device):
    r"""An Abaqus deck of ``B31`` in combined motion, read and compiled: the reactions of the torch blocks, 1e-8 of the largest

    The 21 elements of ``verif/crash/connectors/fibre/abqaxes.py``: elastic general sections without and with ``I12``, and plastic
    rectangles, all with the axes of the section."""
    import abqaxes
    from crashproof.explicit.from_abaqus import model_from_abaqus, solver_from_abaqus
    f = tmp_path / 'comb.inp'
    f.write_text(abqaxes.deck())
    out = []
    for fused in (False, True):
        m = model_from_abaqus(str(f), strict=False)
        assert len(m.blocks) == 21 and all(b.shear_axes == 'section' for b in m.blocks)
        if fused:
            assert fuse_model(m, strict=True) == 21
        s = solver_from_abaqus(m, device=device)
        s.run()
        assert min(float(b.gam.abs().max()) for b in m.blocks if float(b.gam.abs().max()) > 0.) > 1e-3
        out.append([x.cpu().clone() for x in (s.fint, s.mint, torch.cat([b.gam for b in m.blocks]), torch.cat([b.eint for b in m.blocks]))])
    for a, b in zip(*out):
        assert float(a.abs().max()) > 0. and float((a - b).abs().max()) < 1e-8 * float(a.abs().max())


SMALL_INERTIA = {
    'elastic': beam(rotary_inertia='section'),
    'plastic': beam(rotary_inertia='section', hard_c=0.05, eps_dot0=1e-3, icc=2, sig_max=0.5, **PL),
    'euler': beam(rotary_inertia='section', ishear=1),
    'axes': beam(rotary_inertia='section', shear_axes='section', **B31),
    'fibre': fibre(rotary_inertia='section', hardening=jc()),
    'fibre_axes': fibre(rotary_inertia='section', shear_axes='section', scf=0.25, shear='elastic'),
}


@pytest.mark.parametrize('fused', [False, True])
@pytest.mark.parametrize('name', SMALL_INERTIA)
def test_section_inertia_is_stable(name, fused, monkeypatch):
    r"""With the rotary inertia of the section and ``dt_factor`` 0.9 the energy of the lattice does not grow

    No external work, so internal plus kinetic energy stays at the start value less the damping. The bound is 1.05, because
    the energy of undamped central differences fluctuates with the square of the increment: up to 3.5 % here, 0.4 % at
    ``dt_factor`` 0.3, no trend in 3000 increments. With the time step of the default inertia the velocities grew 20 times in 120."""
    monkeypatch.setitem(CASES, name, SMALL_INERTIA[name])
    m = model(name, speed=120. if name in ('plastic', 'fibre') else 30.)
    m.dt_factor = 0.9
    if fused:
        assert fuse_model(m, strict=True) == 1
    s = CrashSolver(m)
    e0 = 0.5 * float((s.mass[:, None] * s.v ** 2).sum())
    top = 0.
    for _ in range(600):
        s.step()
        top = max(top, float(s.E['ALLIE'] + s.E['ALLKE']))
    assert 0.5 * e0 < top < 1.05 * e0


def test_why_not():
    r"""Blocks without a compiled version stay in torch with the reason, or raise with ``strict``"""
    c = np.array([[0, 1], [1, 2]])
    hinge = np.zeros((2, 2, 3), bool)
    hinge[0, 0, 1] = True

    class MyBeam(Beam):
        pass

    class MyHardening(JohnsonCookHardening):
        pass
    sec = (*SEC, E, NU, RHO)
    odd = jc()
    odd.option = 1
    bad = {'released': Beam(c, *sec, release=hinge, **PL), 'twist_axial': Beam(c, *sec, release=hinge, twist_axial='average'),
           'FibreBeam': FibreBeam(c, box(), E, NU, RHO, release=hinge), 'MyBeam': MyBeam(c, *sec),
           "shear_axes='section'": Beam(c, *sec, release=hinge, shear_axes='section'),
           'MyHardening': Truss(c, 1., E, NU, RHO, MyHardening(0.3)), 'option': Truss(c, 1., E, NU, RHO, odd),
           'QuadraticBeam': QuadraticBeam(np.array([[0, 1, 2]]), box(), E, NU, RHO)}
    assert fl.supported(Spring4(c, 0., SpringLaw(K=1.)))       # without mass: tests/test_fused_joint.py
    good = [Beam(c, *sec, release=hinge), Beam(c, *sec, **PL), Truss(c, 1., E, NU, RHO, jc())]
    assert all(fl.supported(b) for b in good + [Beam(c, *sec, shear_axes='section'), FibreBeam(c, box(), E, NU, RHO, shear_axes='section')])
    for word, b in bad.items():
        assert word in fl.why_not(b) and not fl.supported(b)
        m = CrashModel(X0=np.eye(3), rot=np.ones(3, bool), blocks=[b], T=1.)
        rep = []
        assert fuse_model(m, report=rep) == 0 and rep[0][0] == 0 and word in rep[0][2]
        if word not in ('MyBeam', 'QuadraticBeam'):                           # not one of the classes that strict covers
            with pytest.raises(NotImplementedError, match=word):
                fuse_model(m, strict=True)
    m = CrashModel(X0=np.eye(3), rot=np.ones(3, bool), T=1., blocks=good + [QuadraticBeam(np.array([[0, 1, 2]]), box(), E, NU, RHO)])
    rep = []
    assert fuse_model(m, lines=False, report=rep) == 0 and [r[2] for r in rep[:3]] == ['not compiled (lines=False)'] * 3
    rep = []
    assert fuse_model(m, report=rep) == 3 and [r[:2] for r in rep] == [(3, 'QuadraticBeam')]
    assert [type(b) for b in m.blocks[:3]] == [fl.FusedBeam, fl.FusedBeam, fl.FusedTruss]
