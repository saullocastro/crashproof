r"""Pairs of features in all ways to run (``verif/crash/matrix``): a reduced set of its rows, the inventory and the table of the documentation.

The reference of a row is its run with torch blocks in the default mode in one process. The other ways equal it bit for bit, or to
round-off where the compiled blocks or the partitions add in another order (``ways.ROUND``, or 100 times the change that a run with
coordinates disturbed by 1e-14 shows). The free rows have closed forms (momentum, centre of mass and external work under a constant
force), which would also show an error that all ways have in common.
"""
import json
import os
import sys
import warnings

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, 'verif', 'crash', 'matrix')
sys.path.insert(0, HERE)

import inventory  # noqa: E402
import matrix  # noqa: E402
import models  # noqa: E402
import ways  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

with open(os.path.join(HERE, 'rows_test.json')) as _f:
    ROWS = json.load(_f)


@pytest.fixture(autouse=True)
def _quiet():
    r"""One thread per process of the matrix; the warnings of the small models are not of interest"""
    prev = torch.get_default_dtype()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        yield
    torch.set_default_dtype(prev)


def test_every_class_has_a_model():
    r"""Every public class of ``crashproof.explicit`` is in the model of a level, or in the list of the others with a reason; the list
    names no class that does not exist"""
    there, held, other = set(inventory.classes()), set(inventory.reached()), set(inventory.other())
    assert there - held - other == set()
    assert other - there == set()


def test_table_of_the_documentation():
    r"""``doc/source/what_runs.rst`` is what the script writes from the checks of the code now"""
    with open(inventory.PAGE) as f:
        assert f.read() == inventory.table(), 'run verif/crash/matrix/inventory.py table'


#: smallest models of the differences that the full set found, with the way that differed
FOUND = [
    # time-step erosion: the limits of all blocks before the first deletion (fasteners read the time steps of the solids)
    (dict(solid='tet4-nodal', smat='ductile', joint='fasteners', delete='dt-erosion'), 'compiled'),
    # the contact behind a cohesive contact whose pairs the erosion has deleted acts again
    (dict(mat='hashin', solid='cohesive8', smat='viscoelastic', line='beam-released', joint='cohesive-contact', kin='rbe2', contact='type11',
          load='force-smooth', wall='mass-scaling-contact', hook='dynamic', delete='dt-erosion', dt='nodal'), 'compiled'),
    # erosion in a batch on the geometry after the increment, not before it
    (dict(shell='shell4fi', joint='tie-rupture', delete='dt-erosion'), 'batch-torch'),
    # energy of a contact switched by a sensor whose sums a hook has set to zero
    (dict(solid='hex', smat='j2-tab', contact='type7', hook='pretension-solid', sensor='gate-contact'), 'device'),
    # strength in a batch: time of the envelope, axes of the plies from a reference vector
    (dict(mat='tsaiwu', output='strength'), 'batch-device'),
    # time step of a cohesive contact before its penalty contact is set up
    (dict(joint='cohesive-contact', dt='ams'), 'torch'),
    # output of a run with a tied interface that can break, which has no elements of its own
    (dict(joint='tie-rupture', output='agent'), 'compiled'),
    # masses of an RBE2 in the force of a rigid wall
    (dict(kin='rbe2', wall='plane'), 'compiled'),
    # time steps of two joints with common nodes, which added to each other in every increment
    (dict(line='spring13-massless', joint='cohesive-contact', dt='nodal'), 'device'),
    (dict(line='spring4-massless', joint='fasteners'), 'batch-device'),
    # time steps of joints, and of blocks with a constant one, in a batch
    (dict(solid='hex', smat='j2', joint='fasteners', delete='dt-erosion'), 'batch-torch'),
    (dict(line='spring13-massless', joint='fasteners', delete='dt-erosion', dt='mass-scaling'), 'batch-torch'),
    # time step of a massless spring from those of the shells at its nodes on the current geometry, also with compiled shells
    (dict(mat='tsaiwu', line='spring4-massless', contact='type24', load='force', delete='dt-erosion', end=1.), 'compiled'),
    # joints that read the time steps of each other, some of them deleted
    (dict(line='spring4-massless', joint='cohesive-contact', delete='dt-erosion', end=1.), 'batch-compiled'),
    # restart at a very short increment: the end time is not passed
    (dict(line='spring13-massless', joint='cohesive-contact', hook='rayleigh', end=1.), 'dist2-restart'),
    # kinetic energy of a rigid body at t = 0 after a pretension, first row of the history
    (dict(line='beam', kin='rigid-moved', hook='pretension-line', output='agent'), 'compiled'),
    (dict(line='beam', kin='rigid-moved', hook='pretension-line', output='agent'), 'dist2-torch'),
    # directions of the plies at the integration points of a partition
    (dict(shell='shell4fi', mat='yld2000'), 'dist2-torch'),
    # restart of a decomposed run with joints
    (dict(joint='fasteners'), 'dist2-restart'),
    # gravity, whose block has no elements, with selective mass scaling of all blocks
    (dict(load='gravity', dt='ams'), 'torch'),
    # gravity with the nodes that a pretension adds
    (dict(solid='hex', smat='j2', load='gravity', hook='pretension-solid'), 'device'),
    (dict(line='beam', load='gravity', hook='pretension-line'), 'restart-compiled'),
    # the first time step, which deleted triangles keep, in the increment after a time-step erosion
    (dict(shell='shell3', delete='dt-erosion'), 'compiled'),
    # output of a deck, with the energies of element sets, in a decomposed run
    (dict(solid='hex', smat='j2', output='sets'), 'dist2-compiled'),
    # contact stiffness from the increment in a decomposed run: frequencies of the elements and loads of the pairs of all processes
    (dict(contact='increment'), 'dist2-compiled'),
    # the stiffnesses of two contacts add up in a step with the closer bound: several processes counted only the stiffer one
    (dict(shell='shell4fi', solid='hex', smat='elastic', contact='edges', load='force', dt='element-bound', end=1.), 'dist2-compiled'),
    # the same without a partner: the edges share the capacity of the nodes among themselves
    (dict(contact='increment-apart'), 'restart-compiled'),
    # round-off selects the segment of a node on a ridge, in the second design of the batch only: judged by the spread of the first one
    (dict(solid='hex', smat='polynomial', contact='increment', end=1.), 'batch-torch'),
]


def ways_of(i):
    r"""The ways of row ``i`` in one process: half of them in turn, to save time (the full set runs all)"""
    return ['torch', 'compiled'] + ways.GROUPS['one'][2 + i % 2::2]


@pytest.fixture(scope='module')
def results(tmp_path_factory):
    r"""All rows in all ways, four processes at a time"""
    from concurrent.futures import ThreadPoolExecutor
    tmp = tmp_path_factory.mktemp('matrix')

    def job(i):
        d = str(tmp / str(i))
        return {'one': matrix.call(ROWS[i], 'one', d, ways_of(i)), 'dist2': matrix.call(ROWS[i], 'dist2', d)}
    with ThreadPoolExecutor(4) as ex:
        return list(ex.map(job, range(len(ROWS))))


@pytest.fixture(scope='module')
def found(tmp_path_factory):
    r"""The rows of ``FOUND`` in the way that differed"""
    from concurrent.futures import ThreadPoolExecutor
    tmp = tmp_path_factory.mktemp('found')

    def job(i):
        row, way = {**matrix.BASE, 'end': 0.4, **FOUND[i][0]}, FOUND[i][1]
        x = matrix.call(row, 'one', str(tmp / str(i)), [way])
        return {**x, **matrix.call(row, 'dist2', str(tmp / str(i)), [way])} if way.startswith('dist2') else x
    with ThreadPoolExecutor(4) as ex:
        return list(ex.map(job, range(len(FOUND))))


@pytest.mark.parametrize('i', range(len(FOUND)))
def test_found(i, found):
    r"""Combinations that gave other results, or an error, before their correction"""
    assert {w: x for w, x in found[i].items() if x[0] not in matrix.GOOD} == {}


@pytest.mark.parametrize('group', ['one', 'dist2'])
@pytest.mark.parametrize('i', range(len(ROWS)))
def test_row(i, group, results):
    r"""No way differs from the reference or fails, and a way is refused only where the checks of the code say so; free rows satisfy the
    closed forms to 1e-12 (sums of some hundred terms over some hundred increments, 1e-14 found)"""
    row, out = ROWS[i], results[i][group]
    assert {w: x for w, x in out.items() if x[0] not in matrix.GOOD + ('refused',)} == {}
    no = inventory.reasons(row)
    assert {w for w, x in out.items() if x[0] == 'refused'} == {w for w in out if no.get(matrix.CHECK.get(w, ''), '')}
    if row.get('free'):
        assert max(x[2][k] for x in out.values() if x[0] != 'refused' for k in ('P', 'X', 'W')) < 1e-12


# ------------------------------------------------------------------------------------------------
# what the full set found
@pytest.mark.parametrize('level', [('wall', 'plane'), ('wall', 'plane-moving')])
def test_work_of_the_damping_with_a_wall(level):
    r"""Kinetic, internal and contact energy less the external work stay constant with nodal damping; its work left out the mass of a
    moving wall"""
    m = models.build({**matrix.BASE, 'hook': 'rayleigh', level[0]: level[1]})
    m.dt_factor *= 0.5
    s = CrashSolver(m)
    s.step()
    e0 = ways.balance(s.E)
    s.run()
    print('balance', level, (ways.balance(s.E) - e0) / abs(s.E['ALLWK']))
    assert abs(ways.balance(s.E) - e0) < 0.02 * abs(s.E['ALLWK'])


def _delete_every_third(s):
    r"""Delete elements 0, 3, ... of every block with the calls of ``TimeStepErosion``, whatever their time step; returns the numbers of
    the blocks that it finds"""
    s.current_dt()
    found = [i for i, b in enumerate(s.model.blocks) if hasattr(b, 'active') and hasattr(b, 'stable_dt_current')]
    for i in found:
        b = s.model.blocks[i]
        kill = b.active & (torch.arange(len(b.active)) % 3 == 0)
        b.active.copy_(b.active & ~kill)
        if hasattr(b, 'off'):
            b.off.copy_(torch.where(kill, torch.zeros_like(b.off), b.off))
        s.drop_dt(i, kill)
    return found


def test_designs_of_a_batch_have_their_own_spread():
    r"""The change of a design by round-off excuses a difference of this design only"""
    def state(x):
        return {'H': np.zeros((1, 2)), 'N': np.array([20., 1.]), 'E@': np.ones(8), 'n:u': np.array([1., x])}
    wide, close = [(state(1.), state(1.01))], [(state(1.), state(1. + 1e-14))]
    same, off = (state(1.), state(1.)), (state(1.), state(1.01))
    assert ways.judge_designs([(same, close), (same, wide)])[0] == 'bit'
    assert ways.judge_designs([(same, close), (off, wide)])[0] == 'chaos'
    assert ways.judge_designs([(off, close), (same, wide)])[0] == 'DIFF'
    assert ways.judge_designs([(off, close), (off, wide)])[0] == 'DIFF'


def test_batch_with_a_node_on_a_ridge(monkeypatch):
    r"""A node over the ridge between two segments is at the same distance from both, and round-off selects one. With ``istf=8`` the stiffness of the pair
    differs by 13 %, because the highest frequency counts all nodes of the face. When equal distances have a rule, a design in a batch equals the design
    alone to round-off: nothing else is behind the difference of 3e-2 that the row ``FOUND[-1]`` shows"""
    from crashproof.explicit import contact
    from crashproof.explicit.batch_models import BatchSolver
    first, ties = contact._scatter_first_min, []

    def rule(key, score, n, valid):
        sel = first(key, score, n, valid)
        best = torch.full((n,), float('inf'), dtype=score.dtype)
        best[key[sel]] = score[sel]
        near = valid & (score <= best[key] * (1. + 1e-11) + 1e-13)
        ties.append(int((torch.bincount(key[near], minlength=n) > 1).sum()))
        return first(key, torch.where(near, best[key], score), n, valid)
    monkeypatch.setattr(contact, '_scatter_first_min', rule)
    torch.set_default_dtype(torch.float64)
    row = dict(matrix.BASE, solid='hex', smat='polynomial', contact='increment')
    b = BatchSolver([ways.new(row, 'torch', scale=x) for x in (1., 1.1)], device_time=False)
    s, v = CrashSolver(ways.new(row, 'torch', scale=1.1)), b.views[1]
    while b.inc < 125:                                         # on the ridge from increment 121 on, the pair is under load
        b.step()
        s.step(b.dt_prev)
    assert sum(ties) > 5                                       # the model still has such a node
    for k in ('u', 'v', 'fint', 'fcont'):
        x, y = getattr(s, k), getattr(v, k)
        assert float((x - y).abs().max() / x.abs().max()) < 1e-9, k


@pytest.mark.parametrize('dt', [None, 'nodal'])
@pytest.mark.parametrize('level', [(f, v) for f in ('shell', 'solid', 'line', 'joint') for v in models.FACTORS[f] if v], ids=lambda q: q[1])
def test_increment_after_a_deletion(level, dt):
    r"""After a deletion by ``TimeStepErosion`` the torch and compiled blocks have the same elements left, the same time steps and
    the same next increment, for every element, line and joint

    With compiled blocks, deleted triangles and springs with six directions had an infinite step for one increment, and springs with an
    axial force and a mass were deleted, which torch blocks leave alone."""
    row = {**matrix.BASE, **matrix.single(*level), 'dt': dt}
    s = [CrashSolver(ways.new(row, k)) for k in ('torch', 'compiled')]
    for _ in range(3):
        d = s[0].next_dt()
        for q in s:
            q.step(d)
    assert _delete_every_third(s[0]) == _delete_every_third(s[1])
    for k in range(3):                                         # right after the deletion, then after the forces
        d = [q.next_dt() for q in s]
        assert d[1] == pytest.approx(d[0], rel=1e-9), k
        for i, (a, b) in enumerate(zip(*[q.model.blocks for q in s])):
            if hasattr(a, 'active'):
                assert torch.equal(a.active, b.active), (k, type(a).__name__)
            x, y = [torch.as_tensor(q._dt_last[i]) for q in s]
            assert torch.allclose(x, y, rtol=1e-9, atol=0.), (k, type(a).__name__)
        for q in s:
            q.step(d[0])


@pytest.mark.parametrize('kind', ['torch', 'compiled'])
@pytest.mark.parametrize('level', [('shell', 'shell3'), ('shell', 'shell4'), ('line', 'spring13'), ('line', 'spring4')], ids=lambda q: q[1])
def test_increment_after_a_deletion_in_a_batch(level, kind):
    r"""As :func:`test_increment_after_a_deletion`, for a design in a batch against the design alone, with common and with own blocks"""
    from crashproof.explicit.batch_models import BatchSolver
    row = {**matrix.BASE, **matrix.single(*level)}
    for others in ([row], [{**row, 'shell': 'qeph', 'line': None}]):
        b = BatchSolver([ways.new(q, kind) for q in [row] + others])
        s = CrashSolver(ways.new(row, kind))
        v = b.views[0]
        for _ in range(3):
            b.step()
            s.step(b.dt_prev)
        assert _delete_every_third(v) == _delete_every_third(s)
        for _ in range(3):
            b.next_dt()
            assert v.dt_own == pytest.approx(s.next_dt(), rel=1e-12)
            b.step()
            s.step(b.dt_prev)


def test_triangles_as_segments():
    r"""The connectivity of 3-node shells is a surface of triangles, whose third node is repeated. It was read four numbers at a time
    before, which gave quadrilaterals of unrelated nodes when the number of triangles was divisible by four."""
    from crashproof.explicit.model import quad_segments
    from crashproof.explicit.tied import TiedType2
    tri = np.arange(12).reshape(4, 3)
    quad = np.array([[0, 1, 2, 2], [3, 4, 5, 5], [6, 7, 8, 8], [9, 10, 11, 11]])
    assert np.array_equal(quad_segments(tri), quad) and np.array_equal(quad_segments(quad), quad)
    assert np.array_equal(quad_segments(quad.ravel()), quad) and quad_segments([]).shape == (0, 4)
    assert np.array_equal(models.Surface(tri, 1., 1.).segs_np, quad) and np.array_equal(TiedType2([20], tri).main, quad)
    for bad in (np.arange(8).reshape(4, 2), np.arange(6)):
        with pytest.raises(ValueError, match='segments with'):
            quad_segments(bad)


@pytest.mark.parametrize('user', ['contact', 'load', 'stop'])
def test_sensor_that_nobody_evaluates(user):
    r"""A sensor outside ``model.monitors`` is refused at the first increment; it left the contact or the load off for the whole run"""
    from crashproof.explicit import sensors as se
    m = models.build(dict(matrix.BASE, contact='type7'))
    x = se.TimeSensor(1e-6, name='late')
    if user == 'contact':
        m.contacts = [se.GatedContact(m.contacts[0], x)]
    elif user == 'load':
        m.loads = [models.Load(np.array([5]), 0, 1., se.SensorAmplitude(models.Amplitude(), x))]
    else:
        m.monitors = [se.StopCriteria(sensors=[x])]
    with pytest.raises(ValueError, match='late is not in model.monitors'):
        CrashSolver(m).step()


def test_ams_with_a_tie():
    r"""Selective mass scaling refuses a tied interface with a reason (it was an ``AttributeError``)"""
    with pytest.raises(NotImplementedError, match='tied interface'):
        CrashSolver(models.build(dict(matrix.BASE, kin='tied', dt='ams')))


@pytest.mark.parametrize('extra', [{}, dict(solid='hex', smat='j2', hook='pretension-solid'), dict(line='beam', hook='pretension-line'),
                                   dict(kin='tie-chain'), dict(dt='ams')])
def test_weight_of_the_elements(extra):
    r"""The weight is `g` times the mass of the elements with gravity, also with the nodes that a pretension adds and with selective mass
    scaling, whose default leaves out the block of the load"""
    m = models.build({**matrix.BASE, 'load': 'gravity', **extra})
    g = m.loads[-1]
    s = CrashSolver(m)
    want = sum(float((b.material.rho * (b.V0 if hasattr(b, 'V0') else b.A0 * b.thk))[k].sum()) for b, k in (
        (m.blocks[0], slice(None)), (m.blocks[1], slice(m.blocks[1].ne // 2)), *(((m.blocks[2], slice(None)),) if extra.get('solid') else ())))
    assert len(g.nodes) == len(g.value) == s.nn and abs(g.value.sum() / (models.GRAVITY * want) - 1.) < 1e-12
    if m.ams is not None:
        m.ams.block_ids = None
        assert m.ams.scaled_ids(m.blocks) == [0, 1] and m.blocks[2] is g


def test_contact_forces_of_a_deck_in_several_processes():
    r"""The probes ``CFT`` of a deck are refused in a decomposed run, which does not gather the contact forces"""
    from types import SimpleNamespace
    from crashproof.explicit.from_abaqus import agent_output_from_abaqus
    deck = SimpleNamespace(output=dict(contact_history=[('GROUND', [1, 2])]))
    with pytest.raises(NotImplementedError, match='CFT of GROUND'):
        agent_output_from_abaqus(SimpleNamespace(dec=None, global_model=SimpleNamespace(abaqus=deck)), 'unused')


@pytest.mark.parametrize('level, why', [('spring4', 'Spring4'), ('fasteners', 'Fasteners'), ('eps_max', 'deleted'), ('tet4', 'Tet4'),
                                        ('polynomial', 'stress-free'), ('jcfail', 'failure criteria')])
def test_state_that_would_be_lost(level, why):
    r"""``state_from_solver`` refuses a state that the file cannot hold; the forces of springs and fasteners, deleted elements and damage
    were left out before without a message"""
    from crashproof.explicit.handover import state_from_solver
    f = next(f for f, v in matrix.levels() if v == level)
    s = CrashSolver(models.build(matrix.single(f, level)))
    while float(s.t) < 0.7 * models.T:
        s.step()
    with pytest.raises(NotImplementedError, match=why):
        state_from_solver(s)
    with pytest.warns(UserWarning, match='would lose'):
        assert state_from_solver(s, missing='skip').nodes['u'].shape == (s.nn, 3)
