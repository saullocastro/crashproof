r"""Connectors between two nodes (crashproof.explicit.connector) and their Abaqus keywords"""
import math
import os
import warnings

import numpy as np
import pytest
import torch

from crashproof.explicit.connector import Connectors, PointInertia, _exp, _log
from crashproof.explicit.from_abaqus import model_from_abaqus
from crashproof.explicit.fused_line import fuse_lines
from crashproof.explicit.model import Amplitude, CrashModel, Prescribed
from crashproof.explicit.rbe import RBE3
from crashproof.explicit.solver import CrashSolver

OB = np.array([[.6, .8, 0.], [-.48, .36, .8], [.64, -.48, .6]])
A = (4e3, 9e3, 16e3)
WA, WB, VB = (3., 5., -4.), (6., 10., -20.), (1., 2., 3.)


def pair(turn=(0., 0., 0.), spin=None, off=(0., 0., 0.), swap=False, T=.2, free=False, **kw):
    r"""Node 0 with a prescribed turning rate (or free), node 1 with a mass of 2 and the velocity VB"""
    B = [Connectors([[1, 0] if swap else [0, 1]], **kw)]
    if spin is not None or free:
        B.append(PointInertia([0, 1], 2.))
    pr = [] if free else [Prescribed([0], range(6), 'velocity', [[0., 0., 0., *turn]], Amplitude('const'))]
    return CrashModel(X0=np.array([[0., 0., 0.], off]), rot=np.zeros(2, bool), blocks=B, prescribed=pr, v0=np.array([[0.] * 3, VB]),
                      w0=np.array([[0.] * 3, spin or [0.] * 3]), added_mass=np.full(2, 2.), T=T, dt_factor=.9)


def run(m, dt, n, fused=True, **kw):
    if fused:
        assert fuse_lines(m, strict=True)[0] == 1
    s = CrashSolver(m, **kw)
    for _ in range(n):
        s.step(dt)
    return s


@pytest.mark.parametrize('turn', [(0., 0., 0.), WA])
def test_equal_stiffness_is_an_equal_spring_in_all_directions(turn):
    s = run(pair(turn, k=(4e3,) * 3), 5e-5, 1000)
    w = np.sqrt(4e3 / 2.)
    np.testing.assert_allclose(s.u[1].numpy(), np.array(VB) * np.sin(w * .05) / w, rtol=2e-6)


def test_damped_oblique_axes_against_the_closed_formula():
    k, c, m, t = np.array(A), np.array((20., 30., 40.)), 2., .05
    s = run(pair(k=A, c=c, axes=OB), 5e-6, 10000)
    b, v = c / (2 * m), OB @ np.array(VB)
    w = np.sqrt(k / m - b * b)
    np.testing.assert_allclose(OB @ s.u[1].numpy(), v * np.exp(-b * t) * np.sin(w * t) / w, atol=2e-6)


#: displacement and angular velocity of the mass at 0.2 s in Abaqus/Explicit 2021, increment 2e-5, double precision
ABAQUS = {
    'ANITURN': ([0.0108646, 0.0195278, -0.0358993], None), 'OFF': ([0.406834, -0.5862336, -0.5166481], None),
    'SWAP': ([0.0111833, 0.0194496, -0.0356384], [3.0176122, 5.0685582, -3.957058]),
    'ROT': ([0.0345183, 0.0114025, -0.0044602], [-2.6140645, 13.3190222, -4.0847831]),
    'CARD': ([0.0345183, 0.0114025, -0.0044602], [-3.3491592, 14.0094681, -4.4230657]),
    'CARDC': ([0.0123803, 0.0042504, -0.004196], [0.5427842, 6.0967226, -3.9497094]),
    'ROTANI': ([0.0103358, 0.0223995, -0.0274962], [1.6791805, -5.2441897, -14.2016687])}


@pytest.mark.parametrize('name', list(ABAQUS))
def test_against_abaqus(name):
    kw = dict(ANITURN=dict(turn=WA, k=A), OFF=dict(turn=WA, k=A, off=(.3, .4, .5)), SWAP=dict(k=A, spin=WA, swap=True),
              ROT=dict(turn=WA, spin=WB, k=A, kr=A, rotation='rotation', axes=OB), CARD=dict(turn=WA, spin=WB, k=A, kr=A, rotation='cardan', axes=OB),
              CARDC=dict(turn=WA, spin=WB, k=A, kr=A, c=(20., 30., 40.), cr=(20., 30., 40.), rotation='cardan', axes=OB),
              ROTANI=dict(spin=WB, k=A, kr=(400., 900., 1600.), rotation='rotation'))[name]
    s = run(pair(**kw), 2.5e-5, 8000)
    u, w = ABAQUS[name]
    tol = 2e-3 if name == 'CARDC' else 1e-4                     # the damping is implicit in Abaqus
    assert np.abs(s.u[1].numpy() - u).max() < tol * .05
    if w is not None:
        assert np.abs((s.w + .5 * s.dt_prev * s.wdot)[1].numpy() - w).max() < tol * 25.


@pytest.mark.parametrize('rotation', ['none', 'cardan', 'rotation'])
def test_compiled_equals_torch(rotation):
    kr = {} if rotation == 'none' else dict(kr=A, cr=(2., 3., 4.))
    mk = lambda: pair(WA, spin=WB, off=(.3, .4, .5), k=A, c=(20., 30., 40.), rotation=rotation, axes=OB, **kr)
    a, b = run(mk(), None, 60, False), run(mk(), None, 60)
    for k in ('u', 'v', 'w', 'fint', 'mint'):
        x, y = getattr(a, k), getattr(b, k)
        assert float((x - y).abs().max()) <= 1e-12 * float(x.abs().max())
    p, q = a.model.blocks[0].history(), b.model.blocks[0].history()
    for k in p:
        np.testing.assert_allclose(q[k], p[k], rtol=1e-11, atol=1e-12 * (1. + np.abs(p[k]).max()))
    assert a.dt == pytest.approx(b.dt, rel=1e-13)


@pytest.mark.parametrize('rotation', ['none', 'cardan'])
def test_balance_of_force_moment_and_energy(rotation):
    kr = {} if rotation == 'none' else dict(kr=(400., 900., 1600.))
    s = CrashSolver(pair(spin=WB, free=True, off=(.3, .4, .5), k=A, rotation=rotation, axes=OB, **kr))
    e0 = s.E['ALLKE']
    for _ in range(4000):
        s.step(2.5e-5)
    x, big = s.X0 + s.u, float(s.fint.abs().max())
    assert float(s.fint.sum(0).abs().max()) < 1e-12 * big
    assert float((s.mint + torch.linalg.cross(x, s.fint)).sum(0).abs().max()) < 1e-11 * big
    b = s.model.blocks[0]
    assert abs(s.E['ALLKE'] + s.E['ALLIE'] - e0) < 1e-5 * e0
    assert float((b.eint - b.ese).abs().max()) < 1e-5 * e0


def test_rotation_vector_close_to_a_half_turn_and_over_whole_turns():
    g = torch.Generator().manual_seed(1)
    d = torch.nn.functional.normalize(torch.randn(60, 3, dtype=torch.float64, generator=g), dim=1)
    a = torch.tensor([1e-9, 1e-4, 1., 3., np.pi - 1e-9, np.pi - 1e-4], dtype=torch.float64).repeat(10)
    assert float((_log(_exp(d * a[:, None])) - d * a[:, None]).abs().max()) < 1e-8
    for rotation in ('cardan', 'rotation'):
        for fused in (False, True):
            m = pair(spin=(0., 0., 100.), k=(1., 1., 1.), cr=(0., 0., 1e-9), rotation=rotation)
            s = run(m, 1e-3, 200, fused)
            assert float(s.model.blocks[0].phi[0, 2]) == pytest.approx(20., rel=1e-6)


def seat(k, c=0., n=2, dt_factor=.99):
    r"""A mass of 100 on ``n`` connectors on the reference node of a coupling with four masses of 0.01"""
    X = np.array([[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.], [0., 0., 0.], [0., 0., 0.]])
    v = np.zeros((6, 3))
    v[5] = VB
    return CrashModel(X0=X, rot=np.zeros(6, bool), blocks=[Connectors([[4, 5]] * n, k=(k,) * 3, c=(c,) * 3)], rigid=[RBE3(4, [(1., [0, 1, 2, 3])])],
                      v0=v, added_mass=np.array([.01] * 4 + [0., 100.]), T=1., dt_factor=dt_factor)


@pytest.mark.parametrize('c', [0., 3.])
def test_time_step_counts_the_masses_of_the_coupling(c):
    k, n = 1e4, 2
    s = CrashSolver(seat(k, c, n))
    s.next_dt()
    q = 1. / .04 + 1. / 100.
    w2, b = n * k * q, .5 * n * c * q
    exact = 2. / (np.sqrt(w2 + b * b) + b)
    assert .999 * exact < s.dt / .99 <= exact * (1 + 1e-9)       # centred load: the bound is the exact step
    e0 = s.E['ALLKE']
    for _ in range(1500):
        s.step()
    e = s.E['ALLKE'] + s.E['ALLIE']
    assert e < 1.1 * e0
    if not c:                                                       # 3 % above the critical one the motion grows without limit
        s = CrashSolver(seat(k, c, n))
        s.model.T, i = 1e9, 0
        while s.E['ALLKE'] < 100. * e0 and i < 300:
            s.step(1.03 * exact)
            i += 1
        assert i < 300


@pytest.mark.parametrize('k', [(1e4,) * 3, (1e4, 2e4, 4e4)])
@pytest.mark.parametrize('off', [0., .7])
def test_increment_stays_stable_when_the_connector_sets_it(k, off):
    m = seat(1., dt_factor=.9)
    m.blocks = [Connectors([[4, 5]], k=k, axes=OB)]
    m.X0[5] = off
    s = CrashSolver(m)
    e0 = s.E['ALLKE']
    for _ in range(1500):
        s.step()
    assert s.E['ALLKE'] + s.E['ALLIE'] < 1.1 * e0


def test_restart_and_device_time(tmp_path):
    from crashproof.explicit.restart import load_restart, save_restart
    mk = lambda: pair(WA, spin=WB, k=A, kr=A, c=(20., 30., 40.), rotation='cardan', axes=OB, T=1.)
    ref = run(mk(), None, 40)
    a = run(mk(), None, 20)
    save_restart(a, str(tmp_path / 'r.pt'))
    b = run(mk(), None, 0)
    load_restart(b, str(tmp_path / 'r.pt'))
    for _ in range(20):
        b.step()
    assert torch.equal(ref.u, b.u) and torch.equal(ref.w, b.w) and torch.equal(ref.model.blocks[0].eint, b.model.blocks[0].eint)
    d = run(mk(), None, 40, device_time=True)
    assert float((d.u - ref.u).abs().max()) <= 1e-13 * float(ref.u.abs().max())
    assert d.E['ALLIE'] == pytest.approx(ref.E['ALLIE'], rel=1e-12)
    m = seat(1e4)
    fuse_lines(m)
    with pytest.raises(Exception, match='RBE3'):                 # the coupling, not the connector, has no device-time mode
        CrashSolver(m, device_time=True)


def test_batch_equals_single_runs():
    from crashproof.explicit.batch_models import BatchSolver

    def mk(f):
        m = pair(k=tuple(f * x for x in A), T=.02)
        m.dt_factor = .02
        return m
    b = BatchSolver([mk(1.), mk(2.)])
    b.run()
    assert float((b.views[0].u - b.views[1].u).abs().max()) > 1e-4
    for f, v in zip((1., 2.), b.views):
        s = CrashSolver(mk(f))
        s.run()
        np.testing.assert_allclose(v.u.numpy(), s.u.numpy(), atol=1e-4 * float(s.u.abs().max()))


@pytest.mark.parametrize('kw, text', [(dict(k=(-1., 0., 0.)), 'negative'), (dict(kr=(1., 0., 0.)), 'rotational constants'),
                                      (dict(rotation='euler'), 'euler'), (dict(axes=np.ones((3, 3))), 'orthonormal')])
def test_wrong_arguments(kw, text):
    with pytest.raises(ValueError, match=text):
        Connectors([[0, 1]], **kw)


def test_nodes_without_mass_or_inertia_are_refused():
    m = pair(k=A, swap=True)
    with pytest.raises(ValueError, match='rotary inertia'):
        CrashSolver(m).step()
    m = pair(k=A)
    m.added_mass = None
    with pytest.raises(ValueError, match='no mass'):
        CrashSolver(m).step()
    m = seat(1e8)
    m.dt_min_target = 1.
    with pytest.raises(ValueError, match='mass scaling'):
        CrashSolver(m).step()


# ---------------------------------------------------------------------------------------------
DECK = """*HEADING
*NODE, NSET=NALL
1, 0., 0., 0.
2, 10., 0., 0.
3, 10., 10., 0.
4, 0., 10., 0.
5, 5., 5., 0.
*NODE, NSET=SEAT
6, 5., 5., 0.
*ELEMENT, TYPE=S4R, ELSET=PLATE
1, 1, 2, 3, 4
*ELEMENT, TYPE=MASS, ELSET=MASS
2, 6
*MASS, ELSET=MASS
0.5
%(inertia)s*ELEMENT, TYPE=CONN3D2, ELSET=SPRING
3, 5, 6
*ORIENTATION, NAME=OB
0.6, 0.8, 0., -0.48, 0.36, 0.8
*ORIENTATION, NAME=OTHER
0., 1., 0., -1., 0., 0.
*CONNECTOR SECTION, ELSET=SPRING, BEHAVIOR=SOFT
%(types)s
%(ori)s
*CONNECTOR BEHAVIOR, NAME=SOFT
%(beh)s
*NSET, NSET=PAT
1, 2, 3, 4
*SURFACE, TYPE=NODE, NAME=PAT
PAT, 1.
*COUPLING, CONSTRAINT NAME=C, REF NODE=5, SURFACE=PAT
*DISTRIBUTING
*MATERIAL, NAME=M
*DENSITY
2.7e-6
*ELASTIC
7.e7, 0.3
*SHELL SECTION, ELSET=PLATE, MATERIAL=M
1., 5
*STEP
*DYNAMIC, EXPLICIT
, 1e-4
*DLOAD
%(load)s, GRAV, 9810., 0., 0., -1.
*OUTPUT, HISTORY, TIME INTERVAL=5e-5
*ENERGY OUTPUT
ALLIE
*OUTPUT, HISTORY, TIME INTERVAL=1e-5
*NODE OUTPUT, NSET=SEAT
A, V, U
*END STEP
"""
EL = '*CONNECTOR ELASTICITY, COMPONENT=1\n4000.,\n*CONNECTOR ELASTICITY, COMPONENT=3\n9000.,\n*CONNECTOR DAMPING, COMPONENT=2\n7.,'


def read(tmp_path, types='CARTESIAN,', ori='OB,', beh=EL, load='', inertia='', strict=True):
    p = tmp_path / 'd.inp'
    p.write_text(DECK % dict(types=types, ori=ori, beh=beh, load=load, inertia=inertia))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return model_from_abaqus(str(p), strict=strict)


@pytest.mark.parametrize('load', ['', 'MASS'])
def test_deck(tmp_path, load):
    from crashproof.explicit.from_abaqus import agent_output_from_abaqus
    m = read(tmp_path, load=load)
    b = m.abaqus.blocks['SPRING:CONN3D2']
    assert type(b) is Connectors and b.rotation == 'none' and b.conn.tolist() == [[4, 5]]
    np.testing.assert_allclose(b.axes, OB, atol=1e-12)
    assert b.K.tolist() == [4000., 0., 9000., 0., 0., 0.] and b.C.tolist() == [0., 7., 0., 0., 0., 0.]
    s = CrashSolver(m)
    out = agent_output_from_abaqus(s, str(tmp_path / 'run'))
    out.run()
    # component 2 has only a dashpot; the spring gives way far slower than 1e-4 s, so the mass falls freely
    assert float(s.u[5, 2]) == pytest.approx(-.5 * 9810. * 1e-8, rel=2e-2)
    import h5py
    with h5py.File(str(tmp_path / 'run' / 'history.h5')) as f:
        names = []
        f.visit(names.append)
        for q in ('A3', 'V3', 'U3'):
            k = next(n for n in names if n.split('/')[-1] == q + '_SEAT')
            assert len(f[k]) >= 10                              # its own interval, the shorter one


def test_deck_with_rotations(tmp_path):
    beh = EL + '\n*CONNECTOR ELASTICITY, COMPONENT=4\n50.,\n*CONNECTOR DAMPING, COMPONENT=6\n2.,'
    rin = '*ELEMENT, TYPE=ROTARYI, ELSET=RI\n9, 6\n*ROTARY INERTIA, ELSET=RI\n3., 3., 3.\n'
    for types, kind in (('CARTESIAN, CARDAN', 'cardan'), ('ROTATION, CARTESIAN', 'rotation')):
        m = read(tmp_path, types, beh=beh, inertia=rin)
        b = m.abaqus.blocks['SPRING:CONN3D2']
        assert b.rotation == kind and b.K[3] == 50. and b.C[5] == 2.
        CrashSolver(m).step()
    with pytest.raises(NotImplementedError, match='three equal values'):
        read(tmp_path, 'CARTESIAN, CARDAN', beh=beh, inertia=rin.replace('3., 3., 3.', '3., 3., 4.'))


E1 = '*CONNECTOR ELASTICITY, COMPONENT=1'


@pytest.mark.parametrize('kw, text', [
    (dict(types='AXIAL,'), 'AXIAL'), (dict(types='JOIN,'), 'JOIN'), (dict(types='BUSHING,'), 'BUSHING'), (dict(types='CARTESIAN, EULER'), 'EULER'),
    (dict(types='PROJECTION CARTESIAN,'), 'PROJECTION CARTESIAN'), (dict(ori='OB, OTHER'), 'second node'), (dict(ori='NONE,'), 'NONE not defined'),
    (dict(types='CARDAN,', ori=''), 'needs an orientation'), (dict(beh='*CONNECTOR ELASTICITY, COMPONENT=4\n1.,'), 'component 4'),
    (dict(beh=E1 + ', NONLINEAR\n-1., -1.\n1., 1.'), 'NONLINEAR'), (dict(beh='*CONNECTOR ELASTICITY\n1., 0., 1., 0., 0., 1.'), 'coupled'),
    (dict(beh=E1 + ', RIGID'), 'RIGID'), (dict(beh=E1 + '\n1., , 20.'), 'one constant value'), (dict(beh=E1 + '\n-1.,'), 'negative'),
    (dict(beh=E1 + '\n1.,\n*CONNECTOR FAILURE, COMPONENT=1\n, , , 3.'), 'FAILURE'),
    (dict(beh='*CONNECTOR DAMPING, COMPONENT=1, TYPE=STRUCTURAL\n1.,'), 'STRUCTURAL')])
def test_what_is_refused(tmp_path, kw, text):
    with pytest.raises(NotImplementedError, match=text):
        read(tmp_path, **kw)


def seats_deck(sections):
    """Strip of three shells with a seat on each; `sections`: (ELSET, BEHAVIOR, orientation) of each connector"""
    L = ['*NODE, NSET=NALL'] + ['%d, %g, %g, 0.' % (1 + 2 * i + j, 10. * i, 10. * j) for i in range(4) for j in range(2)]
    L += ['%d, %g, 5., 0.' % (11 + 10 * i + j, 10. * i + 5.) for i in range(3) for j in range(2)]
    L += ['*ELEMENT, TYPE=S4R, ELSET=PLATE'] + ['%d, %d, %d, %d, %d' % (i + 1, 2 * i + 1, 2 * i + 3, 2 * i + 4, 2 * i + 2) for i in range(3)]
    L += ['*ORIENTATION, NAME=OB', '0.6, 0.8, 0., -0.48, 0.36, 0.8']
    for i, (name, behavior, ori) in enumerate(sections):
        n = ', '.join(str(2 * i + k) for k in (1, 2, 3, 4))
        L += ['*ELEMENT, TYPE=MASS, ELSET=M%d' % i, '%d, %d' % (10 + i, 12 + 10 * i), '*MASS, ELSET=M%d' % i, '0.5',
              '*ELEMENT, TYPE=CONN3D2, ELSET=%s' % name, '%d, %d, %d' % (20 + i, 11 + 10 * i, 12 + 10 * i),
              '*CONNECTOR SECTION, ELSET=%s, BEHAVIOR=%s' % (name, behavior), 'CARTESIAN,', ori,
              '*NSET, NSET=P%d' % i, n, '*SURFACE, TYPE=NODE, NAME=P%d' % i, 'P%d, 1.' % i,
              '*COUPLING, CONSTRAINT NAME=C%d, REF NODE=%d, SURFACE=P%d' % (i, 11 + 10 * i, i), '*DISTRIBUTING']
    for name in ('SOFT', 'TWIN', 'HARD'):
        for i in (1, 3):
            L += (['*CONNECTOR BEHAVIOR, NAME=' + name] if i == 1 else []) + ['*CONNECTOR ELASTICITY, COMPONENT=%d' % i, '9000.' if name == 'HARD' else '%d000.' % (3 + i)]
    L += ['*MATERIAL, NAME=M', '*DENSITY', '2.7e-6', '*ELASTIC', '7.e7, 0.3', '*SHELL SECTION, ELSET=PLATE, MATERIAL=M', '1., 5',
          '*BOUNDARY', '1, 1, 3', '*STEP', '*DYNAMIC, EXPLICIT', ', 1e-4', '*DLOAD', ', GRAV, 98100., 0., 0., -1.', '*END STEP', '']
    return '\n'.join(L)


def test_sections_with_the_same_law_are_one_block(tmp_path, monkeypatch):
    import crashproof.explicit.from_abaqus as fa
    p = tmp_path / 'seats.inp'

    def run(sections, merge=True):
        p.write_text(seats_deck(sections))
        with warnings.catch_warnings(), monkeypatch.context() as q:
            warnings.simplefilter('ignore')
            if not merge:
                q.setattr(fa, '_merge_connectors', lambda blocks: blocks)
            m = model_from_abaqus(str(p))
        s = CrashSolver(m)
        for _ in range(60):
            s.step()
        return [b for b in m.blocks if isinstance(b, Connectors)], s, m

    same = [('S0', 'SOFT', ''), ('S1', 'TWIN', ''), ('S2', 'SOFT', '')]
    (b,), s, m = run(same)
    assert b.ne == 3 and b.elem_id.tolist() == [20, 21, 22] and len(b.abaqus_elements) == 3
    assert m.abaqus.blocks['S0 and 2 more:CONN3D2'] is b
    apart, r, _ = run(same, merge=False)
    assert len(apart) == 3 and s.t == pytest.approx(r.t, rel=1e-12)
    np.testing.assert_allclose(s.u.numpy(), r.u.numpy(), atol=1e-12 * float(r.u.abs().max()))
    np.testing.assert_allclose(b.f.numpy(), torch.cat([x.f for x in apart]).numpy(), atol=1e-9 * float(b.f.abs().max()))
    # another stiffness or other axes: blocks of their own
    blocks, _, _ = run([('S0', 'SOFT', ''), ('S1', 'HARD', ''), ('S2', 'SOFT', 'OB,')])
    assert [x.ne for x in blocks] == [1, 1, 1]


def axial_deck(kind, ori='', damping='', at=0.):
    """A mass and a free body of the same place on a spring, in an assembly with instance names in the element"""
    k = [1] if kind == 'AXIAL' else [1, 2, 3]
    L = ['*PART, NAME=P', '*NODE, NSET=ALL', '1, 0., 0., 0.', '2, %g, 0., 0.' % at, '*END PART', '*ASSEMBLY, NAME=A', '*INSTANCE, NAME=Seat-1, PART=P', '*END INSTANCE',
         '*ELEMENT, TYPE=CONN3D2, ELSET=C', '1, Seat-1.1, Seat-1.2', '*CONNECTOR SECTION, ELSET=C, BEHAVIOR=B', kind + ',', ori,
         '*ELEMENT, TYPE=MASS, ELSET=M', '2, Seat-1.2', '*MASS, ELSET=M', '100.', '*ELEMENT, TYPE=MASS, ELSET=N', '3, Seat-1.1', '*MASS, ELSET=N', '40.',
         '*ELEMENT, TYPE=ROTARYI, ELSET=R', '4, Seat-1.1', '*ROTARY INERTIA, ELSET=R', '1000., 1000., 1000.',
         '*ORIENTATION, NAME=O', '0.6, 0.8, 0., -0.8, 0.6, 0.', '*NSET, NSET=TOP, INSTANCE=Seat-1', '2,', '*END ASSEMBLY', '*CONNECTOR BEHAVIOR, NAME=B']
    for i in k:
        L += ['*CONNECTOR ELASTICITY, COMPONENT=%d' % i, '370000.']
    L += (['*CONNECTOR DAMPING, COMPONENT=1', damping] if damping else [])
    L += ['*MATERIAL, NAME=UNUSED', '*DENSITY', '1.', '*ELASTIC', '1., 0.3', '*INITIAL CONDITIONS, TYPE=VELOCITY', 'TOP, 1, 300.', 'TOP, 3, -7000.',
          '*STEP', '*DYNAMIC, EXPLICIT, DIRECT USER CONTROL', '1e-4, 0.1', '*END STEP']
    return '\n'.join(r for r in L if r) + '\n'


def test_axial_between_nodes_at_one_place(tmp_path):
    """AXIAL at one place: the length starts at zero, so k l along the line is an equal spring in all directions; orientation without effect"""
    p = tmp_path / 'axial.inp'

    def run(*args, **kw):
        p.write_text(axial_deck(*args, **kw))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            m = model_from_abaqus(str(p))
        s = CrashSolver(m)
        s.run()
        return s
    a, c = run('AXIAL', 'O,'), run('CARTESIAN')
    assert torch.equal(a.u, c.u)
    # two bodies on a spring: exact solution for the relative motion, from rest length zero
    w = math.sqrt(370000. * (1. / 100. + 1. / 40.))
    d = (a.u[1] - a.u[0]).numpy()
    np.testing.assert_allclose(d[[0, 2]], np.array([300., -7000.]) * math.sin(w * a.t) / w, rtol=2e-2)
    for kw, what in ((dict(damping='5.'), 'damping'), (dict(at=10.), 'different places')):
        p.write_text(axial_deck('AXIAL', **kw))
        with pytest.raises(NotImplementedError, match=what):
            model_from_abaqus(str(p))


def test_mass_of_nodes_in_several_couplings(tmp_path):
    """Nodes of k distributing couplings get 0.3266 (k - 1) of their shell mass with the option, and the report says so; one coupling adds nothing"""
    from crashproof.explicit.from_abaqus import CLOUD_MASS
    p = tmp_path / 'cloud.inp'

    def model(sections, **kw):
        t = seats_deck(sections)
        p.write_text(t.replace('*NSET, NSET=P1\n3, 4, 5, 6', '*NSET, NSET=P1\n1, 2, 3, 4'))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            m = model_from_abaqus(str(p), **kw)
        return m, CrashSolver(m)
    s3 = [('S0', 'SOFT', ''), ('S1', 'SOFT', ''), ('S2', 'SOFT', '')]
    (m0, a), (m1, b) = model(s3), model(s3, coupling_added_mass=True)
    shell = 2.7e-6 * 100. / 4.                      # a quarter of one face; nodes 3 and 4 have two
    d = m1.added_mass - (0. if m0.added_mass is None else m0.added_mass)
    np.testing.assert_allclose(d[:4], CLOUD_MASS * shell * np.array([1., 1., 2., 2.]), rtol=1e-12)
    assert not d[4:].any()
    assert float(b.mass.sum() - a.mass.sum()) == pytest.approx(6. * CLOUD_MASS * shell, rel=1e-9)
    assert any('several distributing couplings' in r['message'] for r in m1.abaqus.report)
