r"""Features of fuselage drop-test decks: grouped ties, their contact exclusions, gravity, energies of sets, contact force

The decks and the stored curves of Abaqus/Explicit are those of ``verif/crash/fuselage_drop``.
"""
import os
import sys
import warnings

import numpy as np
import pytest
import torch

from crashproof.explicit.from_abaqus import AbaqusWarning, SetEnergies, _general_contact_thickness, model_from_abaqus
from crashproof.explicit.model import CrashModel
from crashproof.explicit.plane_stress import ElasticPlaneStress
from crashproof.explicit.shell4 import ShellQEPH
from crashproof.explicit.solver import CrashSolver
from crashproof.explicit.tie_groups import TiedPairs, group_ties
from crashproof.explicit.tied import TiedType2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'fuselage_drop'))
import compare  # noqa: E402
import decks  # noqa: E402


def _model(tmp_path, case, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', AbaqusWarning)
        return model_from_abaqus(decks.write(str(tmp_path), case), **kw)


@pytest.mark.parametrize('case', ['tie_push_nodes', 'tie_chain_nodes', 'tie_spin'])
def test_ties_against_abaqus(case):
    """Curves of tied plates within the limits of ``compare.LIMITS``"""
    q, _ = compare.run(case, compiled=True, s4='qeph')
    for k, lim in compare.LIMITS[case].items():
        _, a, b = q[k]
        assert np.abs(a - b).max() <= lim * np.abs(a).max(), k


def test_node_tied_twice_keeps_the_momentum():
    """Plates that hang on a node tied twice all get the impulse over the whole mass, and the energy balance closes"""
    q, s = compare.run('tie_double', compiled=True, s4='qeph')
    v = compare.momentum('tie_double', 'low')
    for c in (0, 2, 4):
        assert abs(q['V1_%d' % c][2][-1] / v - 1.) < 5e-3
    assert abs(s.E['ALLKE'] + s.E['ALLIE'] - s.E['ALLWK']) < 1e-5 * s.E['ALLWK']


def test_gravity_against_abaqus():
    """Free fall and a clamped plate under the weight of a set with an amplitude"""
    q, _ = compare.run('gravity', compiled=True, s4='qeph')
    for k in ('U3_0', 'V3_0', 'U3_1', 'ALLWK'):
        _, a, b = q[k]
        assert np.abs(a - b).max() <= 0.03 * np.abs(a).max(), k


def test_gravity_of_a_set_and_of_tied_nodes(tmp_path):
    """The weight of a set is that of its elements; secondary nodes of ties carry theirs"""
    m = _model(tmp_path, 'gravity')
    s = CrashSolver(m)
    free, held = 2.78e-6 * 1600 * 1.5 * 9810., 2.78e-6 * 1600 * 1.5 * 98100.
    f = [float(np.sum(ld.value)) for ld in m.loads]
    assert np.allclose(sorted(f), sorted([-2 * free, -held]), rtol=1e-12)
    deck = decks.tie_push()
    deck[deck.index('*OUTPUT, HISTORY, TIME INTERVAL=4e-05'):1] = []
    i = next(k for k, x in enumerate(deck) if x.startswith('*CLOAD'))
    deck[i:i + 2] = ['*DLOAD', ', GRAV, 9810, 0, 0, -1']
    p = tmp_path / 'g.inp'
    p.write_text('\n'.join(deck) + '\n')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', AbaqusWarning)
        m = model_from_abaqus(str(p))
    s = CrashSolver(m)
    w = np.asarray(m.loads[0].value)
    assert np.all(w[63:] < 0) and np.isclose(w.sum(), -9810. * float(s.mass.sum()), rtol=1e-12)


@pytest.mark.parametrize('extra', [decks.NODES, ', TYPE=NODE TO SURFACE'])
def test_compiled_chain_equals_torch(tmp_path, monkeypatch, extra):
    """Three tied plates with a tilting push, free and coupled rotations: compiled against torch ties"""
    from crashproof.explicit.fused_tied import FusedTiedType2, fuse_ties
    monkeypatch.setitem(decks.CASES, 'c', lambda: decks.tie_chain('up', extra))
    r = []
    for fused in (False, True):
        m = _model(tmp_path, 'c', s4='qeph')
        if fused:
            assert fuse_ties(m) == 2 and all(type(t) is FusedTiedType2 for t in m.rigid)
        s = CrashSolver(m)
        s.w[:63] += torch.tensor([50., 20., 0.], dtype=torch.float64)
        for _ in range(60):
            s.step()
        r.append(s)
    for k in ('u', 'v', 'w', 'a', 'wdot', 'Ir'):
        x, y = getattr(r[0], k), getattr(r[1], k)
        assert float((x - y).abs().max()) <= 1e-9 * float(x.abs().max()), k


def _stack(n=3):
    """n unit plates 0.1 apart, each a little smaller than the one below, of four elements"""
    X, conn = [], []
    for k in range(n):
        g = np.linspace(0.1 * k, 2. - 0.1 * k, 3)
        X.append([[x, y, 0.1 * k] for y in g for x in g])
        conn += [[9 * k + a for a in (i + 3 * j, i + 1 + 3 * j, i + 4 + 3 * j, i + 3 + 3 * j)] for j in (0, 1) for i in (0, 1)]
    return np.array(X, float).reshape(-1, 3), np.array(conn)


def test_group_ties_levels_and_closed_chain():
    """The level of the chain orders the interfaces; a closed chain is refused; ties that do not meet stay as they are"""
    X, c = _stack()
    a, b = TiedType2(np.arange(9, 18), c[:4], dsearch=.15, name='a'), TiedType2(np.arange(18, 27), c[4:8], dsearch=.15, name='b')
    for ties in ([a, b], [b, a]):
        out, pen, links = group_ties(ties, X)
        assert [t.name for t in out] == ['level 2 of b', 'level 1 of a'] and not pen and len(links) == 2
    with pytest.raises(ValueError, match='closed chain'):
        group_ties([a, TiedType2([4], c[4:8], dsearch=.15, name='back')], X)
    same, pen, _ = group_ties([a], X)
    assert same[0] is a and not pen


def test_closed_chain_is_opened_by_penalties():
    """With a stiffness the nodes of the last tie in the loop, and only these, get penalties. The loop of a flat stack asks nothing new: the motion is that of the open chain"""
    X, c = _stack()
    ties = [TiedType2(np.arange(9, 18), c[:4], dsearch=.15, name='a'), TiedType2(np.arange(18, 27), c[4:8], dsearch=.15, name='b')]
    v0 = np.zeros((27, 3))
    v0[:9, 2] = 20. * X[:9, 0] ** 2

    def run(ties):
        out, pen, links = group_ties(ties, X, lambda t: 1e3)
        s = CrashSolver(CrashModel(X0=X, rot=np.ones(27, bool), blocks=[ShellQEPH(c, 0.05, ElasticPlaneStress(70e6, 0.3, 2.7e-6))] + pen, rigid=out, v0=v0, T=1.))
        for _ in range(200):
            s.step()
        return s, out, pen, links
    s, out, pen, links = run(ties + [TiedType2([4, 0], c[8:], dsearch=.45, name='back')])
    assert [t.name for t in out] == ['level 2 of b', 'level 1 of a'] and len(pen) == 1 and 'back' in pen[0].name
    assert pen[0].secondary.tolist() == links[2][1].tolist() and 4 in pen[0].secondary
    open_chain = run(ties)[0]
    assert float(s.u.abs().max()) > 1e-3
    np.testing.assert_allclose(s.u.numpy(), open_chain.u.numpy(), atol=1e-9 * float(s.u.abs().max()))


def test_tied_pairs_by_definition():
    """Every pair of a node and a segment against the definition: tied to a segment around the partner"""
    X, c = _stack()
    out = group_ties([TiedType2(np.arange(9, 18), c[:4], dsearch=.15), TiedType2(np.arange(18, 27), c[4:8], dsearch=.15)], X)[2]
    P = TiedPairs(out[:1], c)
    seg = dict(zip(out[0][1].tolist(), out[0][2].tolist()))
    near = lambda s: {n for e in c.tolist() if set(e) & set(seg[s]) for n in e}
    for n in range(27):
        for e in c.tolist():
            want = (n in seg and bool(near(n) & set(e))) or any(q in seg and n in near(q) for q in e)
            assert bool(P.exclude(torch.tensor([[n]]), torch.tensor([e]))[0]) == want


def test_contact_leaves_tied_pairs_out():
    """Tied plates closer than their thickness have no candidates in the contact, torch and compiled"""
    from crashproof.explicit.contact import Surface, Type25
    from crashproof.explicit.fused_contact import fuse_contacts
    X, c = _stack(2)
    X = np.vstack((X, X[:9] + [0, 0, .3]))
    c = np.vstack((c, c[:4] + 18))
    n = []
    for fused in (False, True):
        for tied in (False, True):
            t = TiedType2(np.arange(9, 18), c[:4], dsearch=.15, free_rotation=True)
            ct = Type25(Surface(c, thick=.15, kseg=1e4))
            if tied:
                ct.tied_pairs = TiedPairs(group_ties([t], X)[2], c)
            b = ShellQEPH(c, .15, ElasticPlaneStress(70000., .3, 2.7e-9))
            m = CrashModel(X0=X, rot=np.ones(27, bool), blocks=[b], rigid=[t], contacts=[ct], T=1e-4)
            if fused:
                assert fuse_contacts(m) == len(m.contacts)
            s = CrashSolver(m)
            for _ in range(3):
                s.step()
            p = ct.passes[0]
            n.append(set(zip(p.sec[p.cand[0]].tolist(), p.cand[1].tolist())))
            assert np.isfinite(float(s.v.abs().max()))
    P = ct.tied_pairs
    for all_, left in (n[:2], n[2:]):
        out = {k for k in all_ if bool(P.exclude(torch.tensor([[k[0]]]), torch.tensor([c[k[1]].tolist()]))[0])}
        assert out and left == all_ - out and all(k[0] < 18 and k[1] < 8 for k in out)


def test_contact_thickness_of_a_rectangle():
    """0.6 times the smallest height of the triangles: the factor 0.15818 that Abaqus reports for 40 x 38 and 104.5"""
    X = np.array([[0., 0, 0], [40, 0, 0], [40, 38, 0], [0, 38, 0]])
    th, f = _general_contact_thickness(np.array([[0, 1, 2, 3]]), np.array([104.5]), X)
    assert abs(f - 0.15818) < 1e-5 and abs(th[0] - 0.15818 * 104.5) < 1e-3


@pytest.mark.parametrize('s4', ['shell4fi', 'qeph', 'shell4'])
def test_options_and_outputs(tmp_path, s4):
    """The three blocks for S4, energies of sets that add up, and the probes of the output requests"""
    from crashproof.explicit.from_abaqus import agent_output_from_abaqus
    m = _model(tmp_path, 'thick', s4=s4)
    assert {type(b).__name__ for b in m.blocks} == {{'shell4fi': 'Shell4FI', 'qeph': 'ShellQEPH', 'shell4': 'Shell4'}[s4]}
    s = CrashSolver(m)
    out = m.abaqus.output
    assert [n for n, _ in out['contact_history']] == ['GROUND_BOTH'] and [n for n, _, _ in out['set_energies']] == ['BLOCK']
    e = SetEnergies(s, out['set_energies'][0][1])
    assert abs(e.ALLKE(s) / s.E['ALLKE'] - 1.) < 1e-9 and e.ALLIE(s) == 0.
    agent_output_from_abaqus(s, str(tmp_path / 'run'))
    s.step()


def test_rotating_velocity_on_two_lines(tmp_path):
    """The axis on the second data line, as the Keywords Guide has it: v = omega x r"""
    s = CrashSolver(_model(tmp_path, 'tie_spin'))
    r = s.X0 - torch.tensor([0., 30., 0.], dtype=torch.float64)
    v = torch.linalg.cross(torch.tensor([300., 0., 0.], dtype=torch.float64).expand_as(r), r)
    assert float((torch.as_tensor(s.model.v0) - v).abs().max()) < 1e-9


@pytest.mark.parametrize('fused', [False, True])
def test_contact_search_by_distance(tmp_path, fused):
    """``rebuild_every=0`` gives the motion of the search at every increment with a fraction of the searches"""
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_shell import fuse_model
    r = []
    for every, margin in ((1, 4.), (0, 4.)):
        m = _model(tmp_path, 'thick', s4='qeph')
        m.v0 = m.v0 * 3.
        c = m.contacts[0]
        c.rebuild_every, c.margin_user = every, margin
        fuse_model(m)
        if fused:
            assert fuse_contacts(m) == len(m.contacts)
        s, n = CrashSolver(m), [0]
        search = c._rebuild
        c._rebuild = lambda *a, f=search, n=n: (n.__setitem__(0, n[0] + 1), f(*a))[1]
        for _ in range(500):
            s.step()
        assert float(s.v[-9:, 2].mean()) > 0.                 # it has bounced
        r.append((s, n[0]))
    (a, na), (b, nb) = r
    assert na == 500 and 3 <= nb < 60
    assert float((a.u - b.u).abs().max()) < 1e-9 * float(a.u.abs().max())


def test_surface_pairs_take_nodes_half_an_edge_outside():
    """A sheet of 10 mm elements over the end of another: the row 4 mm outside is tied, the row 6 mm outside is not"""
    from crashproof.explicit.tie_groups import surface_pairs
    grid = lambda x, z: np.array([[a, 10. * b, z] for b in range(3) for a in x])
    c = np.array([[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]])
    for x, want in (([14., 24., 34.], [9, 10, 12, 13, 15, 16]), ([16., 26., 36.], [9, 12, 15])):
        X = np.vstack((grid([0., 10., 20.], 0.), grid(x, 1.)))
        n, seg = surface_pairs(X, c + 9, c, 1.1)
        assert n.tolist() == want and set(seg.ravel()) <= set(range(1, 9))
        assert not len(surface_pairs(X, c + 9, c, 0.9)[0])


def test_run_drop_continues_with_its_own_laws(tmp_path):
    r"""``run_drop.py`` on a plate that falls on a held one: the contact laws of a continued run are those of its options, by default those of
    the reader, and not those of the restart file. The audit accounts for the whole contact energy."""
    import importlib.util
    import json
    import shutil
    spec = importlib.util.spec_from_file_location('run_drop', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'fuselage_drop',
                                                                           'run_drop.py'))
    rd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rd)
    L = ['*NODE']
    for p, (h, z, a) in enumerate(((30., 0., 0.), (20., 1.3, 3.))):
        L += ['%d,%g,%g,%g' % (100 * p + 4 * j + i + 1, a + h * i / 3, a + h * j / 3, z) for j in range(4) for i in range(4)]
    for p, name in enumerate(('GROUND', 'SKIN')):
        L.append('*ELEMENT,TYPE=S4R,ELSET=%s' % name)
        L += ['%d,%d,%d,%d,%d' % (100 * p + 3 * j + i + 1, *(100 * p + 4 * j + i + 1 + k for k in (0, 1, 5, 4))) for j in range(3) for i in range(3)]
        L += ['*SHELL SECTION,ELSET=%s,MATERIAL=M' % name, '1.']
    L += ['*NSET,NSET=NG,GENERATE', '1,16', '*NSET,NSET=NS,GENERATE', '101,116', '*MATERIAL,NAME=M', '*DENSITY', '2.7E-9', '*ELASTIC', '70000.,0.3',
          '*INITIAL CONDITIONS,TYPE=VELOCITY', 'NS,3,-5000.', '*SURFACE INTERACTION,NAME=C', '*SURFACE BEHAVIOR,PRESSURE-OVERCLOSURE=HARD',
          '*BOUNDARY', 'NG,1,6', '*STEP', '*DYNAMIC,EXPLICIT', ',2E-4', '*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR', '*CONTACT PROPERTY ASSIGNMENT',
          ' , , C', '*END STEP']
    deck = tmp_path / 'd.inp'
    deck.write_text('\n'.join(L) + '\n')
    run = lambda out, until, *o: rd.main([str(deck), str(tmp_path / out), '--until', until, '--threads', '1', '--history', '1e-5', '--fields', '2e-5', *o])
    last = lambda out: {k: v['value'][-1] for k, v in json.load(open(tmp_path / out / 'curves.json'))['energies'].items()}
    assert run('one', '2e-4', '--audit') == 0 and run('two', '1e-4') == 0
    for out in ('same', 'other'):
        shutil.copytree(tmp_path / 'two', tmp_path / out)
    assert run('two', '2e-4') == 0 and run('same', '2e-4', '--jumps', 'shift', '--crossing', 'passage') == 0
    assert run('other', '2e-4', '--jumps', 'blend', '--crossing', 'normal') == 0
    assert run('device', '1e-4', '--device-time') == 0 and run('device', '2e-4', '--device-time') == 0
    with pytest.raises(SystemExit, match='--audit'):
        run('no', '2e-4', '--device-time', '--audit')
    a = last('one')
    d = last('device')                                          # the host stops at other increments for the samples, so not to the bit
    assert all(abs(d[k] - v) < 0.02 * a['ALLKE'] for k, v in last('two').items())
    assert last('two') == last('same') and abs(last('two')['ALLPW']) < 0.5 * a['ALLKE']
    changed = {q: 'contact law changed' in (tmp_path / q / 'status.txt').read_text() for q in ('two', 'same', 'other')}
    assert changed == dict(two=False, same=False, other=True)
    q = json.loads((tmp_path / 'one' / 'audit.json').read_text().splitlines()[-1])['contacts'][0]
    assert sum(q['count']['ns'].values()) > 0 and abs(sum(q['given']['ns'].values()) - a['ALLPW']) < 1e-6 * a['ALLKE']
    assert set(q['parts']['ns']) <= {'SKIN > GROUND', 'GROUND > SKIN'}


def test_default_tolerance_of_a_tie_surface_to_surface(tmp_path):
    """Without POSITION TOLERANCE a tie surface to surface reaches a tenth of the diagonal of the main faces from face to face, with the average of these ties, and not node to surface"""
    n = 5

    def held(gap, tol=''):
        node = lambda k, z, a: ['%d, %g, %g, %g' % (100 * k + 1 + i + n * j, a + 10. * i, a + 10. * j, z) for j in range(n) for i in range(n)]
        face = lambda k: ['%d, %d, %d, %d, %d' % tuple([100 * k + 1 + i + 4 * j] + [100 * k + 1 + q for q in (i + n * j, i + 1 + n * j, i + 1 + n * (j + 1), i + n * (j + 1))]) for j in range(4) for i in range(4)]
        L = ['*NODE'] + node(0, 0., 0.) + node(1, 1. + gap, 0.) + ['*ELEMENT, TYPE=S4, ELSET=LOW'] + face(0) + ['*ELEMENT, TYPE=S4, ELSET=UP'] + face(1)
        for s in ('LOW', 'UP'):
            L += ['*SHELL SECTION, ELSET=%s, MATERIAL=M' % s, '1., 5', '*SURFACE, TYPE=ELEMENT, NAME=S' + s, s + (', SPOS' if s == 'LOW' else ', SNEG')]
        L += ['*TIE, NAME=T, ADJUST=NO, NO ROTATION, TYPE=SURFACE TO SURFACE' + tol, 'SUP, SLOW', '*MATERIAL, NAME=M', '*DENSITY', '2.7e-6', '*ELASTIC', '7e7, 0.3', '*STEP', '*DYNAMIC, EXPLICIT', ', 1e-4', '*END STEP', '']
        p = tmp_path / 'tie.inp'
        p.write_text('\n'.join(L))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            m = model_from_abaqus(str(p))
        return len(m.abaqus.ties['tie T']['secondary']), m.rigid[0].average is not None
    d = 0.1 * 10. * 2 ** 0.5                        # 1.414
    assert held(d - 0.01) == (n * n, True) and held(d + 0.01)[0] == 0
    assert held(d + 0.01, ', POSITION TOLERANCE=2.') == (n * n, True)
