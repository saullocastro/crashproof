r"""Domain decomposition (:mod:`crashproof.explicit.distributed`) on the CPU with ``gloo``.

The cases of ``verif/crash/distributed/check_distributed.py`` in 2 and 4 processes
(``torch.multiprocessing`` spawn) against one process: nodal fields, element states and time increments
bit for bit with the compiled blocks and to round-off with the torch blocks, energies to round-off; the run folder of :class:`DistributedOutput` against
:class:`AgentOutput`; the partition; the models that are refused. Tests that need processes are skipped with
the reason if they cannot be started.
"""
import copy
import json
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'distributed'))
import check_distributed as cd  # noqa: E402
from crashproof.explicit import distributed as D  # noqa: E402
from crashproof.explicit.agent_output import AgentOutput, node_probe  # noqa: E402
from crashproof.explicit.model import Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

NPROCS = (2, 4)
UNITS = ('t', 'mm', 's')
#: run folders: time increment on the host with rows by increment, the same with rigid bodies and walls; device-time mode with rows by time
OUT = {'host': dict(hist_every=20, fields_every=100, units=UNITS),
       'hooks': dict(hist_every=20, fields_every=100, units=UNITS),
       'dev': dict(hist_dt=1e-5, fields_dt=4e-5, device_check_every=8, units=UNITS)}


def _probe():
    return [node_probe('tip', [300, 301, 302], 'U', 2), node_probe('rf', np.arange(77), 'RF')]


def _ping(rank):
    x = torch.ones(1)
    torch.distributed.all_reduce(x)
    assert x.item() == torch.distributed.get_world_size()


def _model_out(mode):
    m = cd.hooks() if mode == 'hooks' else cd.mixed(loads=mode == 'host')
    m.T = 1e-4
    return m


def _out(rank, tmp):
    n = torch.distributed.get_world_size()
    for mode, kw in OUT.items():
        s = D.DistributedSolver(_model_out(mode), fuse=True, device_time=mode == 'dev')
        summ = D.DistributedOutput(s, os.path.join(tmp, 'out_%s_%d' % (mode, n)), probes=_probe(), **kw).run()
        assert (summ is None) == (rank > 0)


def _ref_out(tmp):
    for mode, kw in OUT.items():
        s = CrashSolver(cd._fuse(_model_out(mode)), device_time=mode == 'dev')
        AgentOutput(s, os.path.join(tmp, 'out_%s_1' % mode), probes=_probe(), **kw).run()


def _jobs(rank, tmp):
    cd.job(rank, cd.CASES, tmp)
    _out(rank, tmp)


@pytest.fixture(scope='module')
def runs(tmp_path_factory):
    if not torch.distributed.is_gloo_available():
        pytest.skip('torch without gloo')
    try:
        D.spawn(_ping, 2, timeout=600.)
    except OSError as e:         # no new process or socket allowed; any other error is a failure
        pytest.skip('no processes on this machine: %s' % e)
    tmp = str(tmp_path_factory.mktemp('distributed'))
    for n in NPROCS:
        D.spawn(_jobs, n, (tmp,), threads=1)
    n0 = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        ref = {c: cd.one(c) for c in cd.CASES}
        _ref_out(tmp)
    finally:
        torch.set_num_threads(n0)
    return tmp, ref


@pytest.mark.parametrize('nprocs', NPROCS)
@pytest.mark.parametrize('case', cd.CASES)
def test_equal_to_one_process(runs, case, nprocs):
    r"""Every case in 2 and 4 processes gives the result of one process.

    Nodal fields, element states, time increments, rigid bodies and walls are equal bit for bit with
    the compiled blocks and to 1e-10 relative with the torch blocks, whose contractions round by the
    position in the block. The energies agree to 1e-12 relative."""
    tmp, ref = runs
    r = dict(np.load(os.path.join(tmp, '%s_%d.npz' % (case.replace('/', '-'), nprocs))))
    n, bad, rel = cd.compare(ref[case], r)
    assert n > 20 and r['info'][0] > 0
    assert rel.pop('E', 0.) < 1e-12
    if case.endswith('/torch'):            # torch contractions round by the position in the block
        assert max(rel.values(), default=0.) < 1e-10, rel
    else:
        assert bad == 0, rel


def test_cases_are_not_trivial(runs):
    r"""The compared cases dissipate energy, and the ones with deletion lose elements.

    In every element block with a dissipated energy it exceeds 1e-3 of the internal energy; the
    compiled mixed model and ply plate delete at least one element."""
    # plastic flow or damage in every case, element deletion in the mixed model and the ply plate
    ref = runs[1]
    for c, r in ref.items():
        for k in r:
            if k.endswith(':edis'):
                assert r[k].sum() > 1e-3 * r[k.replace('edis', 'eint')].sum(), (c, k)
    for c in ('mixed/fused', 'ply/fused'):
        gone = [int((~r).sum()) for k, r in ref[c].items() if k.endswith(':active')]
        assert sum(gone) > 0, c


@pytest.mark.parametrize('nprocs', NPROCS)
@pytest.mark.parametrize('mode', list(OUT))
def test_run_folder(runs, mode, nprocs):
    r"""The run folder written by several processes equals the one of ``AgentOutput`` in one
    process.

    Fields and histories are equal bit for bit except the wall-clock time, and the energies, which
    agree to 1e-11 relative. The model part of the manifest, the eroded elements, the time increment
    and the mass in the summary are equal, and the folder passes ``validate``."""
    h5py = pytest.importorskip('h5py')
    from crashproof.results import validate
    a, b = (os.path.join(runs[0], 'out_%s_%d' % (mode, n)) for n in (1, nprocs))
    validate(b)

    def arrays(d, f):
        out = {}
        with h5py.File(os.path.join(d, f), 'r') as h:
            h.visititems(lambda k, x: out.__setitem__(k, x[()]) if isinstance(x, h5py.Dataset) else None)
        return out
    x, y = arrays(a, 'fields.h5'), arrays(b, 'fields.h5')
    assert set(x) == set(y) and any('U' in k.split('/') for k in x)
    for k in x:
        assert np.array_equal(x[k], y[k], equal_nan=x[k].dtype.kind == 'f'), k
    x, y = arrays(a, 'history.h5'), arrays(b, 'history.h5')
    assert set(x) == set(y)
    for k in set(x) - {'wall_s'}:
        if x[k].dtype.kind != 'f':
            assert np.array_equal(x[k], y[k]), k
        elif k.startswith('ALL') or k == 'energy_error':
            assert np.allclose(x[k], y[k], rtol=1e-11, atol=1e-11 * np.nanmax(np.abs(x[k])), equal_nan=True), k
        else:
            assert np.array_equal(x[k], y[k]), k
    ma, mb = (json.load(open(os.path.join(d, 'manifest.json'))) for d in (a, b))
    assert ma['model'] == mb['model']
    dd = mb['solver']['distributed']
    assert dd['processes'] == nprocs and sum(dd['elements']) == ma['model']['n_elements']
    assert set(mb['solver']) == set(ma['solver']) | {'distributed'}
    sa, sb = (json.load(open(os.path.join(d, 'summary.json'))) for d in (a, b))
    assert set(sa) == set(sb) and sa['eroded'] == sb['eroded'] and sa['dt'] == sb['dt'] and sa['mass'] == sb['mass']


def test_bodies_and_walls_are_not_trivial(runs):
    r"""The case with rigid bodies and walls uses them, and the partitions cut them.

    Both bodies turn, all three walls are hit and do work. With 4 partitions the first body and
    the nodes of every wall lie in more than one partition, and each shared node has one owner."""
    # the bodies turn, every wall is hit, and the partitions cut the first body and the walls
    r = runs[1]['hooks/fused']
    for i in range(2):
        assert np.abs(r['r:%d:w' % i]).max() > 50. and r['r:%d:ke' % i] > 0.
    for i in (1, 2, 3):
        assert np.abs(r['w:%d:imp_n' % i]).max() > 0. and r['w:%d:work' % i] != 0.
    m = cd.hooks()
    d = D.Decomposition(m, D.partition_elements(m, 4), 4)
    sh = D.SharedNodes(m, d.local(0))
    for nd in [m.rigid[0].slaves] + [w.nodes for w in m.walls[1:]]:
        q = {p for p in range(4) if np.isin(d.local(p).nodes, nd).any()}
        assert len(q) > 1
    own = np.concatenate([q.nodes[q.own & np.isin(q.nodes, sh.nodes)] for q in map(d.local, range(4))])
    assert np.array_equal(np.sort(own), sh.nodes)


def test_partition():
    r"""Properties of the partition into 1, 2, 3, 5 and 8 parts.

    Part sizes differ by at most 2 elements, every node has one owner, every element is in one
    partition and keeps its nodes. With element weights (3, 1, 1) the two parts differ by at most 6
    in weight. More parts than elements, or an empty part, raise a ``ValueError``."""
    m = cd.mixed()
    ne = sum(b.ne for b in m.blocks)
    for n in (1, 2, 3, 5, 8):
        parts = D.partition_elements(m, n)
        d = D.Decomposition(m, parts, n)
        assert d.sizes.sum() == ne and d.sizes.max() - d.sizes.min() <= 2
        loc = [d.local(r) for r in range(n)]
        # every node counted once, every element in one partition, coordinates of the corners kept
        cnt = np.zeros(m.nn, int)
        for q in loc:
            np.add.at(cnt, q.nodes[q.own], 1)
            for i, b in zip(q.blocks, q.model.blocks):
                assert np.array_equal(q.nodes[b.conn], m.blocks[i].conn[q.elems[i]])
        assert (cnt == 1).all()
        for i, b in enumerate(m.blocks):
            assert np.array_equal(np.sort(np.concatenate([q.elems[i] for q in loc])), np.arange(b.ne))
    # weights: the elements of block 0 cost three times the others
    w = D.partition_elements(m, 2, weights=(3., 1., 1.))
    c = [sum(f * (p == r).sum() for f, p in zip((3., 1., 1.), w)) for r in (0, 1)]
    assert abs(c[0] - c[1]) <= 6.
    with pytest.raises(ValueError):
        D.partition_elements(m, ne + 1)
    with pytest.raises(ValueError):
        D.Decomposition(m, [np.zeros(b.ne, int) for b in m.blocks], 2)


def test_supports_and_loads_reach_every_copy():
    r"""Each partition gets every prescribed motion and load on all its copies of the loaded nodes.

    Nodes and values of the local objects are compared exactly with those of the whole model for 4
    partitions; a partition without loaded nodes gets no object."""
    m = cd.mixed()
    d = D.Decomposition(m, D.partition_elements(m, 4), 4)
    for r in range(4):
        q = d.local(r)
        for g, l in ((m.prescribed, q.model.prescribed), (m.loads, q.model.loads)):
            seen = {}
            for x in l:
                seen.setdefault(id(x.amplitude), []).append(x)
            for x in g:
                want = np.nonzero(np.isin(q.nodes, x.nodes))[0]
                got = [y for y in seen.get(id(x.amplitude), [])]
                if not len(want):
                    assert not got
                    continue
                assert len(got) == 1 and np.array_equal(np.sort(got[0].nodes), want)
                if isinstance(x, Prescribed):
                    v = np.broadcast_to(np.asarray(x.value, float), (len(x.nodes), len(x.dofs)))
                else:
                    v = np.broadcast_to(np.asarray(x.value, float), (len(x.nodes),))
                row = {int(n): i for i, n in enumerate(x.nodes)}
                assert np.array_equal(got[0].value, v[[row[int(n)] for n in q.nodes[got[0].nodes]]])


def test_not_covered():
    r"""``why_not`` names every feature that the distributed solver does not support.

    Contacts, ties, wall hooks, selective mass scaling, the nodal time step, cohesive elements,
    unknown block arrays and models already set up are reported; supported models give an empty
    list. A ``DistributedSolver`` without an initialised process group raises a ``RuntimeError``."""
    from crashproof.explicit.cohesive import BilinearTractionSeparation, Cohesive8
    m = cd.mixed()
    assert D.why_not(m) == []
    m.contacts, m.rigid, m.walls = [object()], [object()], [object()]
    m.ams, m.dt_nodal = object(), 'interface'
    m.blocks.append(Cohesive8(np.arange(8)[None], BilinearTractionSeparation(1e5, 50., 50., 1., 1.)))
    why = '; '.join(D.why_not(m))
    for w in ('contacts', 'ties, RBEs or compiled rigid bodies', 'hooks in model.walls', 'selective mass', 'nodal time step', 'Cohesive8'):
        assert w in why
    m = cd.hooks()
    assert D.why_not(m) == []
    CrashSolver(copy.deepcopy(m))
    assert D.why_not(m) == []
    CrashSolver(m)
    assert 'rigid bodies or walls that were already set up' in '; '.join(D.why_not(m))
    m = cd.mixed()
    CrashSolver(m)
    assert 'already set up' in '; '.join(D.why_not(m))
    m = cd.mixed()
    m.blocks[1].extra = np.zeros(m.blocks[1].ne)
    assert "unknown array 'extra'" in '; '.join(D.why_not(m))
    with pytest.raises(RuntimeError, match='not initialised'):
        D.DistributedSolver(cd.mixed())
