r"""Ties surface to surface: weights, masses and place of the pin against scenes of Abaqus/Explicit 2021 (``verif/crash/tie_average``), compiled tie against torch"""
import importlib.util
import os
import warnings

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
# by its path: verif/crash/contact_force has a scenes.py too, and in one run of all tests the first one imported would serve both
_spec = importlib.util.spec_from_file_location('tie_average_scenes', os.path.join(os.path.dirname(HERE), 'verif', 'crash', 'tie_average', 'scenes.py'))
scenes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scenes)

from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.tied import TiedType2  # noqa: E402

BOUND = {'weights s': 1e-6, 'weights n': 1e-6, 'mass': 1e-6, 'forces': 1e-6, 'pin s': 2e-5, 'pin n': 2e-5}


def test_scenes_of_abaqus():
    r"""Same tied nodes, weights to 1e-6, masses and forces of the main nodes to 1e-6, motion with rotations to 2e-5

    One scene node to surface lies on distorted quadrilaterals, where the projection of ``TiedType2`` is a piecewise linear approximation: 2 %."""
    rows = scenes.errors()
    assert len(rows) == 48
    for kind, tag, e, _ in rows:
        assert e < (0.02 if (kind, tag) == ('weights n', 'turned') else BOUND[kind]), (kind, tag, e)


def test_scenes_tell_the_types_apart():
    r"""Control: the shape functions at the projection of the node miss the motion of a tie surface to surface by more than 5 %"""
    s = next(s for s in scenes.load()['weights'] if s['type'] == 's' and s['tag'] == 'unequal')
    n, H = scenes.average(dict(s, type='n'))
    assert abs(H @ s['val'] - s['u'][n]).max() > 0.05


def test_linear_fields_are_exact():
    r"""The weights sum to 1 and give a field linear in the plane without error, also with a part of the faces beside the main surface"""
    for s in scenes.load()['weights']:
        if s['type'] == 's' and np.ptp(s['X1'][:, 2]) == 0. and np.ptp(s['X2'][:, 2]) == 0. and s['tied'].any():
            n, H = scenes.average(s)
            assert abs(H.sum(1) - 1.).max() < 1e-12
            if s['tied'].all() and not s['tag'].startswith(('over', 'corner', 'turned over', 'triangles over', 'strip', 'hole')):
                assert abs(H @ s['X1'][:, :2] - s['X2'][n, :2]).max() < 1e-9, s['tag']


# ---- decks ----
def _deck(path, T=2e-5, extra=', TYPE=SURFACE TO SURFACE, NO ROTATION', chain=True, gap=1.2, push=True):
    r"""Two or three plates of different meshes, tied; a push on the last one"""
    N, E, k = [], [], 0
    sizes = [('A', 4, 1.5, 0., 0.), ('B', 5, 0.5, gap, 1.7)] + ([('C', 3, 0.8, 2. * gap, 3.1)] if chain else [])
    for name, n, _, z, shift in sizes:
        b = 100 * k + 1
        w = 40. - 2. * shift
        N += ['*Node, nset=N%s' % name] + ['%d, %.12g, %.12g, %.12g' % (b + i + (n + 1) * j, shift + w * i / n, shift + w * j / n, z) for j in range(n + 1) for i in range(n + 1)]
        E += ['*Element, type=S4, elset=%s' % name] + ['%d, %d, %d, %d, %d' % (b + i + n * j, *(b + i + d + (n + 1) * (j + g) for d, g in ((0, 0), (1, 0), (1, 1), (0, 1)))) for j in range(n) for i in range(n)]
        k += 1
    L = ['*Heading', 'plates'] + N + E
    for name, _, h, _, _ in sizes:
        L += ['*Shell Section, elset=%s, material=AL' % name, '%g, 5' % h]
    for a, b in zip(sizes[:-1], sizes[1:]):
        L += ['*Surface, name=%s%sM' % (a[0], b[0]), '%s, SPOS' % a[0], '*Surface, name=%s%sS' % (a[0], b[0]), '%s, SNEG' % b[0]]
    L += ['*Material, name=AL', '*Density', '2.78e-6,', '*Elastic', '73e6, 0.33']
    for a, b in zip(sizes[:-1], sizes[1:]):
        L += ['*Tie, name=T%s, position tolerance=1.4, adjust=NO%s' % (b[0], extra), '%s%sS, %s%sM' % (a[0], b[0], a[0], b[0])]
    L += ['*Step, nlgeom=YES', '*Dynamic, Explicit', ', %g' % T, '*Bulk Viscosity', '0., 0.']
    L += ['*Cload', '%d, 3, 9e4' % (100 * (k - 1) + 2), '%d, 1, 5e4' % (100 * (k - 1) + 1)] if push else []
    with open(path, 'w') as f:
        f.write('\n'.join(L + ['*End Step']) + '\n')
    return str(path)


def _model(path, **kw):
    from crashproof.explicit.from_abaqus import AbaqusWarning, model_from_abaqus
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', AbaqusWarning)
        return model_from_abaqus(path, **kw)


@pytest.mark.parametrize('extra', [', TYPE=SURFACE TO SURFACE, NO ROTATION', ', TYPE=SURFACE TO SURFACE'], ids=['pinned', 'rotations'])
@pytest.mark.parametrize('chain', [False, True], ids=['one', 'chain'])
@pytest.mark.parametrize('added', [False, True], ids=['mass kept', 'mass of Abaqus'])
def test_compiled_equals_torch(tmp_path, extra, chain, added):
    r"""Motion and energies after 150 increments, compiled ties against torch: 1e-10; energy balance 1e-3; momentum of the push"""
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.fused_tied import fuse_ties
    p = _deck(tmp_path / 'a.inp', extra=extra, chain=chain)
    S = []
    for compiled in (False, True):
        m = _model(p, tie_added_mass=added)
        ties = [t for t in m.rigid if isinstance(t, TiedType2)]
        assert len(ties) == 1 + chain and all(t.average is not None and t.add_mass is added for t in ties)
        fuse_model(m)
        if compiled:
            fuse_ties(m, strict=True)
        s = CrashSolver(m)
        for _ in range(150):
            s.step(1e-7)
        S.append(s)
    a, b = S
    for f in ('u', 'v', 'w', 'a'):
        x, y = getattr(a, f), getattr(b, f)
        assert float((x - y).abs().max()) <= 1e-10 * float(x.abs().max()), f
    assert abs(a.E['ALLKE'] - b.E['ALLKE']) <= 1e-10 * a.E['ALLKE'] and a.E['ALLKE'] > 0.
    for s in S:
        assert abs(s.E['ALLKE'] + s.E['ALLIE'] - s.E['ALLWK']) < 1e-3 * s.E['ALLWK']
        free = s.mass[:, None] * s.v
        q = torch.tensor([5e4, 0., 9e4], dtype=s.dtype) * (s.t - 0.5e-7)
        assert float((free.sum(0) - q).abs().max()) < 1e-9 * float(q.abs().max())


def test_mass_of_the_model(tmp_path):
    r"""The mass of the model is kept; with ``tie_added_mass`` it grows by the sum of ``added_mass``, as in Abaqus"""
    p = _deck(tmp_path / 'a.inp', chain=False)
    total = 2.78e-6 * (1.5 * 40. ** 2 + 0.5 * 36.6 ** 2)
    a, b = CrashSolver(_model(p)), CrashSolver(_model(p, tie_added_mass=True))
    assert float(a.mass.sum()) == pytest.approx(total, rel=1e-12) and abs(a.model.rigid[0].added_mass) < 1e-12 * total
    extra = b.model.rigid[0].added_mass
    assert extra > 0.02 * total and float(b.mass.sum()) == pytest.approx(total + extra, rel=1e-12)


@pytest.mark.parametrize('added', [False, True])
def test_undamped_plates_keep_their_energy(tmp_path, added):
    r"""3000 increments of three free plates with random velocities: no drift, so negative weights do not make the motion unstable

    The energy of the central differences fluctuates by some percent at the full increment (also with ties node to surface); its mean over 500 increments stays within 0.1 %."""
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.fused_tied import fuse_ties
    m = _model(_deck(tmp_path / 'a.inp', push=False, T=1.), tie_added_mass=added)
    fuse_model(m)
    fuse_ties(m, strict=True)
    s = CrashSolver(m)
    s.v += torch.as_tensor(np.random.default_rng(1).normal(size=tuple(s.v.shape)) * 100.)
    s.step(1e-7)
    e = []
    for _ in range(3000):
        s.step(s.next_dt())
        e.append(s.E['ALLKE'] + s.E['ALLIE'])
    e = np.array(e).reshape(6, -1).mean(1)
    assert abs(e / e[0] - 1.).max() < 1e-3


def test_reader_tells_the_types_apart(tmp_path):
    r"""``TYPE=SURFACE TO SURFACE`` averages, ``TYPE=NODE TO SURFACE`` interpolates; the report says so"""
    a = _model(_deck(tmp_path / 'a.inp', chain=False))
    b = _model(_deck(tmp_path / 'b.inp', chain=False, extra=', TYPE=NODE TO SURFACE, NO ROTATION'))
    assert a.rigid[0].average is not None and b.rigid[0].average is None
    text = lambda m: ' '.join(r['message'] for r in m.abaqus.report if r['keyword'] == '*TIE')
    assert 'averaged' in text(a) and 'node to surface' in text(b) and 'averaged' not in text(b)


def test_reader_default_type_and_tolerance(tmp_path):
    r"""Without ``TYPE`` a tie is node to surface, the default of Abaqus/Explicit; the ``POSITION TOLERANCE`` counts from face to face for both types

    Plates of 1.5 mm and 0.5 mm, tolerance 1.4 mm: tied up to 2.4 mm between the reference surfaces, with ``NO THICKNESS`` up to 1.4 mm."""
    a = _model(_deck(tmp_path / 'a.inp', chain=False, extra=', NO ROTATION'))
    assert a.rigid[0].average is None
    for extra in (', TYPE=SURFACE TO SURFACE, NO ROTATION', ', NO ROTATION'):
        for gap, more, n in ((2.39, '', 36), (2.41, '', 0), (1.39, ', NO THICKNESS', 36), (1.41, ', NO THICKNESS', 0)):
            m = _model(_deck(tmp_path / 'b.inp', chain=False, gap=gap, extra=extra + more), strict=False)
            CrashSolver(m)
            assert sum(len(t.sec) for t in m.rigid if isinstance(t, TiedType2)) == n, (extra, gap, more)


def test_reader_refuses_another_place_of_the_pin(tmp_path):
    r"""``CONSTRAINT RATIO`` moves the pin of a tie without rotations in Abaqus: refused, not dropped"""
    p = _deck(tmp_path / 'a.inp', chain=False, extra=', TYPE=SURFACE TO SURFACE, NO ROTATION, CONSTRAINT RATIO=0.5')
    with pytest.raises(NotImplementedError, match='CONSTRAINT RATIO'):
        _model(p)


@pytest.mark.parametrize('extra', [', TYPE=SURFACE TO SURFACE, NO ROTATION', ', NO ROTATION', ', TYPE=SURFACE TO SURFACE'], ids=['averaged, pinned', 'pinned at the face', 'averaged, rotations'])
def test_modes_of_tied_plates(tmp_path, extra):
    r"""The lowest frequency of two free tied plates is that of the motion that starts with the velocities of its mode, within 0.1 % (before the arm of the pin was in the modes: 37 % too low surface to surface)"""
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.modes import lowest_modes
    m = _model(_deck(tmp_path / 'a.inp', push=False, chain=False, T=1., extra=extra))
    fuse_model(m)
    s = CrashSolver(m)
    r = lowest_modes(s, n=1)
    f, shape = float(np.asarray(r.frequency)[0]), np.asarray(r.shapes)[0].reshape(s.nn, 6)
    q = shape / abs(shape[:, :3]).max()                                    # mm/s: small motion
    s.v[:], s.w[:] = torch.as_tensor(q[:, :3]), torch.as_tensor(q[:, 3:])
    p, t, u = q[:, :3] * s.mass.numpy()[:, None], [], []
    while s.t < 1.3 / f:
        s.step(s.next_dt())
        t.append(s.t), u.append(float((p * s.u.numpy()).sum()))
    t, u = np.array(t), np.array(u)
    k = np.flatnonzero(u[1:] * u[:-1] < 0.)[:2]
    zero = t[k] - u[k] * (t[k + 1] - t[k]) / (u[k + 1] - u[k])
    assert 0.5 / (zero[1] - zero[0]) == pytest.approx(f, rel=1e-3)


def _two(rank, path, out):
    from crashproof.explicit.distributed import DistributedSolver
    torch.set_num_threads(1)
    s = DistributedSolver(_model(path), fuse='all')
    for _ in range(150):
        s.step(1e-7)
    q = s.gather_nodal(('u', 'v', 'w'))
    if rank == 0:
        np.savez(out, ranks=s.size, **{k: np.asarray(v) for k, v in q.items()})


def test_two_processes_equal_one(tmp_path):
    r"""A chain of averaged ties whose plates are split over two processes: the motion of one process, bit by bit"""
    from crashproof.explicit import distributed as D
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.fused_tied import fuse_ties
    p, out = _deck(tmp_path / 'a.inp'), str(tmp_path / 'two.npz')
    try:
        D.spawn(_two, 2, (p, out), threads=1)
    except OSError:
        pytest.skip('no processes on this machine')
    m = _model(p)
    fuse_model(m)
    fuse_ties(m, strict=True)
    s = CrashSolver(m)
    for _ in range(150):
        s.step(1e-7)
    r = np.load(out)
    assert int(r['ranks']) == 2 and abs(r['u']).max() > 0.
    for k in 'uvw':
        assert np.array_equal(r[k], getattr(s, k).numpy()), k


def _spin_deck(path, extra):
    r"""A solid plate on a shell plate of another mesh, tied half a shell thickness above the reference surface, free"""
    N, E = ['*Node'], ['*Element, type=S4, elset=A']
    q = lambda n, i, j: [(i + d) + (n + 1) * (j + g) + 1 for d, g in ((0, 0), (1, 0), (1, 1), (0, 1))]
    N += ['%d, %g, %g, 0.' % (1 + i + 5 * j, 10. * i, 10. * j) for j in range(5) for i in range(5)]
    E += ['%d, %d, %d, %d, %d' % (1 + i + 4 * j, *q(4, i, j)) for j in range(4) for i in range(4)]
    E += ['*Element, type=C3D8R, elset=B']
    N += ['%d, %.12g, %.12g, %g' % (101 + i + 4 * j + 16 * k, 3. + 34. * i / 3., 3. + 34. * j / 3., 1. + 5. * k) for k in range(2) for j in range(4) for i in range(4)]
    E += ['%d, ' % (101 + i + 3 * j) + ', '.join('%d' % (100 + 16 * k + c) for k in range(2) for c in q(3, i, j)) for j in range(3) for i in range(3)]
    L = ['*Heading', 'brick on a shell'] + N + E + ['*Shell Section, elset=A, material=AL', '2., 5', '*Solid Section, elset=B, material=AL', '1.,',
         '*Material, name=AL', '*Density', '2.78e-6,', '*Elastic', '73e6, 0.33', '*Surface, name=M', 'A, SPOS', '*Surface, name=S', 'B, S1',
         '*Tie, name=T, position tolerance=0.5, adjust=NO' + extra, 'S, M', '*Step, nlgeom=YES', '*Dynamic, Explicit', ', 1.', '*Bulk Viscosity', '0., 0.', '*End Step']
    with open(path, 'w') as f:
        f.write('\n'.join(L) + '\n')
    return str(path)


@pytest.mark.parametrize('extra', [', TYPE=SURFACE TO SURFACE, NO ROTATION', ', TYPE=SURFACE TO SURFACE', ', NO ROTATION'], ids=['averaged, pinned', 'averaged', 'node to surface, pinned'])
def test_solid_on_shell_turns_as_one_body(tmp_path, extra):
    r"""Two free tied parts, a solid on a shell, that turn as one body by 0.5 rad: the offset of the solid nodes, which have no rotations, turns too

    Before the repair the averaged tie without rotations kept the offset fixed in space: strain energy 1.7e-3 of the kinetic energy, 0.4 mm out of shape."""
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.fused_tied import fuse_ties
    m = _model(_spin_deck(tmp_path / 'a.inp', extra))
    fuse_model(m)
    fuse_ties(m, strict=True)
    s = CrashSolver(m)
    X, om = s.X0 - s.X0.mean(0), torch.tensor([0., 4000., 0.], dtype=s.dtype)
    s.v[:], s.w[:] = torch.linalg.cross(om.expand_as(X), X), om * s.rot[:, None]
    while s.t * 4000. < 0.5:
        s.step()
    c, z = np.cos(s.t * 4000.), np.sin(s.t * 4000.)
    e = X + s.u - X @ torch.tensor([[c, 0., -z], [0., 1., 0.], [z, 0., c]], dtype=s.dtype)
    assert s.E['ALLIE'] < 5e-4 * s.E['ALLKE']
    assert float((e - e.mean(0)).norm(dim=1).max()) < 0.02


def test_arm_counts_in_the_inertia_of_a_chain(tmp_path):
    r"""Plates A, B, C in a chain, node to surface without rotations: the inertia of the nodes of B is that of their shells, `m_s r^2` of their arms and the share of C

    Before the repair the tie of C set the inertia of these nodes in each increment, without the arms."""
    m = _model(_deck(tmp_path / 'a.inp', extra=', NO ROTATION', gap=2., push=False))
    s = CrashSolver(m)
    hang, tie = [t for t in m.rigid if isinstance(t, TiedType2)]
    free = _model(_deck(tmp_path / 'b.inp', extra=', NO ROTATION', gap=2., push=False))
    free.rigid = [t for t in free.rigid if not isinstance(t, TiedType2)]
    own, arm = CrashSolver(free).Ir[tie.sec], tie.ms * (tie._arm ** 2).sum(1)
    j = torch.isin(tie.sec, hang.mn)
    assert bool(j.any()) and float((arm / own)[j].min()) > 0.01
    for _ in range(2):
        assert float((s.Ir[tie.sec] / (own + arm + hang._Iadd[tie.sec]) - 1.).abs().max()) < 1e-9
        s.step(1e-7)


@pytest.mark.parametrize('extra', [', TYPE=SURFACE TO SURFACE, NO ROTATION', ', NO ROTATION'], ids=['averaged', 'node to surface'])
@pytest.mark.parametrize('panel, pad', [(1., 6.), (6., 1.), (3., 3.)])
def test_main_shells_of_unequal_thickness(tmp_path, extra, panel, pad):
    r"""A clip on a pad in the middle of a panel, one main surface: all 25 nodes are tied, and those node to surface are pinned at the face of the pad

    Before the repair the median thickness of the main surface counted: no node was tied to a thick pad, and the pin at a thin one was 3 mm deep in place of 0.5 mm."""
    q = lambda b, n, i, j: ', '.join('%d' % (b + i + d + (n + 1) * (j + g)) for d, g in ((0, 0), (1, 0), (1, 1), (0, 1)))
    row = lambda k, *x: '%d, ' % k + ', '.join('%.12g' % y for y in x)
    L = ['*Heading', 'pad', '*Node'] + [row(1 + i + 9 * j, 10. * i, 10. * j, 0.) for j in range(9) for i in range(9)]
    L += [row(1001 + i + 5 * j, 25. + 7.5 * i, 25. + 7.5 * j, 0.5 * pad + 0.5) for j in range(5) for i in range(5)]
    for name in ('PANEL', 'PAD'):
        L += ['*Element, type=S4, elset=%s' % name] + ['%d, ' % (1 + i + 8 * j) + q(1, 8, i, j) for j in range(8) for i in range(8) if (name == 'PAD') == (2 <= min(i, j) and max(i, j) < 6)]
    L += ['*Element, type=S4, elset=C'] + ['%d, ' % (1001 + i + 4 * j) + q(1001, 4, i, j) for j in range(4) for i in range(4)]
    for name, t in (('PANEL', panel), ('PAD', pad), ('C', 1.)):
        L += ['*Shell Section, elset=%s, material=AL' % name, '%g, 5' % t]
    L += ['*Material, name=AL', '*Density', '2.78e-6,', '*Elastic', '73e6, 0.33', '*Surface, name=M', 'PANEL, SPOS', 'PAD, SPOS', '*Surface, name=S', 'C, SNEG',
          '*Tie, name=T, position tolerance=0.2, adjust=NO' + extra, 'S, M', '*Step, nlgeom=YES', '*Dynamic, Explicit', ', 1.', '*End Step']
    p = tmp_path / 'a.inp'
    p.write_text('\n'.join(L) + '\n')
    m = _model(str(p))
    CrashSolver(m)
    t = next(t for t in m.rigid if isinstance(t, TiedType2))
    assert len(t.sec) == 25
    assert t._arm.norm(dim=1).numpy() == pytest.approx(0.5 * pad + 0.5 if t.average is not None else 0.5, abs=1e-9)


@pytest.mark.parametrize('extra', [', TYPE=SURFACE TO SURFACE, NO ROTATION', ', NO ROTATION'], ids=['averaged', 'node to surface'])
def test_secondary_shells_of_unequal_thickness(tmp_path, extra):
    r"""Secondary surface of a strip of 6 mm, which touches the main plate, and one of 0.5 mm, whose face is 2.75 mm away: with a tolerance of 0.2 mm only the 18 nodes of the thick strip are tied

    Before the repair the largest thickness of the secondary surface counted, and all 45 nodes were."""
    q = lambda b, n, i, j: ', '.join('%d' % (b + i + d + (n + 1) * (j + g)) for d, g in ((0, 0), (1, 0), (1, 1), (0, 1)))
    row = lambda k, *x: '%d, ' % k + ', '.join('%.12g' % y for y in x)
    L = ['*Heading', 'strips', '*Node'] + [row(1 + i + 9 * j, 5. * i, 5. * j, 3.5) for j in range(5) for i in range(9)]
    L += [row(1001 + i + 3 * j, 25. * i - 5., 15. * j - 5., 0.) for j in range(3) for i in range(3)]
    for name, rows in (('THICK', (0,)), ('THIN', (1, 2, 3))):
        L += ['*Element, type=S4, elset=%s' % name] + ['%d, ' % (1 + i + 8 * j) + q(1, 8, i, j) for j in rows for i in range(8)]
    L += ['*Element, type=S4, elset=M'] + ['%d, ' % (1001 + i + 2 * j) + q(1001, 2, i, j) for j in range(2) for i in range(2)]
    for name, t in (('THICK', 6.), ('THIN', 0.5), ('M', 1.)):
        L += ['*Shell Section, elset=%s, material=AL' % name, '%g, 5' % t]
    L += ['*Material, name=AL', '*Density', '2.78e-6,', '*Elastic', '73e6, 0.33', '*Surface, name=M', 'M, SPOS', '*Surface, name=S', 'THICK, SNEG', 'THIN, SNEG',
          '*Tie, name=T, position tolerance=0.2, adjust=NO' + extra, 'S, M', '*Step, nlgeom=YES', '*Dynamic, Explicit', ', 1.', '*End Step']
    p = tmp_path / 'a.inp'
    p.write_text('\n'.join(L) + '\n')
    m = _model(str(p))
    CrashSolver(m)
    t = next(t for t in m.rigid if isinstance(t, TiedType2))
    assert t.sec.tolist() == list(range(18))
