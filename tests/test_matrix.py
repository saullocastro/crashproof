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
    # output of a deck, with the energies of element sets, in a decomposed run
    (dict(solid='hex', smat='j2', output='sets'), 'dist2-compiled'),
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
