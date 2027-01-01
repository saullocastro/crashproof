r"""Domain decomposition (:mod:`crashproof.explicit.distributed`) on the CPU with ``gloo``.

The cases of ``verif/crash/distributed/check_distributed.py`` in 2 and 4 processes
(``torch.multiprocessing`` spawn) against one process: nodal fields, element states and time increments
bit for bit with the compiled blocks and to round-off with the torch blocks, energies to round-off; the run folder of :class:`DistributedOutput` against
:class:`AgentOutput`; restart files of 2 processes; the partition; the models that are refused. Tests that need processes are skipped with
the reason if they cannot be started.
"""
import copy
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'distributed'))
import check_distributed as cd  # noqa: E402
from crashproof.explicit import distributed as D  # noqa: E402
from crashproof.explicit.agent_output import AgentOutput, Probe, node_probe  # noqa: E402
from crashproof.explicit.model import Prescribed  # noqa: E402
from crashproof.explicit.sensors import Controls, TimeSensor  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.tied import TiedType2  # noqa: E402

NPROCS = (2, 4)
UNITS = ('t', 'mm', 's')
#: run folders: time increment on the host with rows by increment, the same with rigid bodies and walls; device-time mode with rows by time;
#: quadratic beams, whose results lie in a nested block; sensors, one of which stops the run; pretension; device-time mode with compiled contacts, rigid bodies and ties
OUT = {'host': dict(hist_every=20, fields_every=100, units=UNITS), 'quads': dict(hist_every=20, fields_every=100, units=UNITS),
       'hooks': dict(hist_every=20, fields_every=100, units=UNITS),
       'dev': dict(hist_dt=1e-5, fields_dt=4e-5, device_check_every=8, units=UNITS),
       'sensors': dict(hist_every=20, fields_every=100, units=UNITS), 'pretension': dict(hist_every=20, fields_every=100, units=UNITS),
       'tied25': dict(hist_dt=1e-5, fields_dt=4e-5, device_check_every=8, units=UNITS),
       'bolted': dict(hist_dt=1e-5, fields_dt=4e-5, device_check_every=8, units=UNITS)}
DEV = ('dev', 'tied25', 'bolted')


#: compiled Shell3, anisotropic shells and foams (cases of verif/crash/fused)
NEW = ['shell3:t_fld/fused', 'shell3:t_b89_multi/fused', 'shell3:q_yld_duc/fused', 'shell3:b_hill_fjc/fused', 'shell3:m_duc_two/fused',
       'foam:box_f4/fused', 'foam:box_cfail/fused', 'foam:t_c12/fused', 'sandwich/torch', 'sandwich/fused', 'sandwich/dev']
CASES = cd.CASES + cd.CASES2 + cd.CASES3 + cd.CASES_DEV + NEW
RESTART = ['fixed/dev', 'sandwich/dev', 'dampscaled/dev', 'links/alldev', 'pretension/alldev', 'layers/alldev', 'hooks/fused', 'ties/all', 'contact7/fused', 'contact24/fused', 'contact25/all', 'layers/fused', 'links/fused', 'shells_s4/fused',
           'bars/fused', 'quads/fused', 'tiesdt/all', 'sensors/fused', 'rigidsensor/fused', 'damped/all', 'kerel/fused', 'pressure/fused', 'ams/all', 'amspart/fused',
           'pretension/fused', 'tetnodal/fused', 'absolids/fused', 'contact7/all', 'contact7/alldev', 'contact24/alldev', 'contact25/alldev', 'tied25/alldev', 'mixed/dev', 'press25/alldev', 'planes/alldev', 'hooks/alldev', 'damped25/alldev',
           'kerel25/alldev', 'bolted/alldev']


def _probe(m):
    k = min(300, m.nn - 6)
    walls = [i for i, w in enumerate(m.walls) if hasattr(type(w), 'ncontact')]
    return [node_probe('tip', [k, k + 1, k + 2], 'U', 2), node_probe('rf', np.arange(77), 'RF')] + \
        [Probe('wall%d_%s' % (i, q), lambda s, i=i, q=q: float(getattr(s.model.walls[i], q)))
         for i in walls for q in ('work', 'ncontact', 'm_contact')]


def _ping(rank):
    x = torch.ones(1)
    torch.distributed.all_reduce(x)
    assert x.item() == torch.distributed.get_world_size()


@pytest.mark.skipif(not hasattr(os, 'sched_setaffinity'), reason='needs sched_setaffinity')
def test_processes_end_on_one_core():
    r"""The processes of ``spawn`` end when all share one core: the threads of gloo and destroy_process_group waited there for each other"""
    code = 'import os, sys; os.sched_setaffinity(0, [min(os.sched_getaffinity(0))]); sys.path[:0] = %r\n' % sys.path
    code += 'import test_distributed as t\nfor _ in range(2):\n    t.D.spawn(t._ping, 2, timeout=60.)\n'
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.dirname(os.path.abspath(__file__))] + [q for q in sys.path if q]))
    r = subprocess.run([sys.executable, '-c', code], env=env, timeout=150, stderr=subprocess.PIPE, universal_newlines=True)
    if r.returncode and 'OSError' in r.stderr:
        pytest.skip('no processes on this machine')
    assert r.returncode == 0, r.stderr[-2000:]


def _model_out(mode):
    m = getattr(cd, mode)() if mode in ('hooks', 'quads', 'sensors', 'pretension', 'tied25', 'bolted') else cd.mixed(loads=mode == 'host')
    m.T = 1e-4
    if mode == 'sensors':                  # the stop criterion ends the run before m.T
        late = TimeSensor(6e-5)
        m.monitors.insert(0, late)
        m.monitors[-1].sensors.append(late)
    return m


def _out(rank, tmp):
    n = torch.distributed.get_world_size()
    for mode, kw in OUT.items():
        m = _model_out(mode)
        s = D.DistributedSolver(m, fuse='all' if mode in ('tied25', 'bolted') else True, device_time=mode in DEV)
        summ = D.DistributedOutput(s, os.path.join(tmp, 'out_%s_%d' % (mode, n)), probes=_probe(m), **kw).run()
        assert (summ is None) == (rank > 0)


def _ref_out(tmp):
    for mode, kw in OUT.items():
        s = CrashSolver(cd._fuse(_model_out(mode), mode in ('tied25', 'bolted')), device_time=mode in DEV)
        AgentOutput(s, os.path.join(tmp, 'out_%s_1' % mode), probes=_probe(s.model), **kw).run()


def _jobs(rank, tmp):
    cd.job(rank, CASES, tmp)
    _out(rank, tmp)
    if torch.distributed.get_world_size() == 2:
        os.makedirs(os.path.join(tmp, 'restart'), exist_ok=True)
        cd.job(rank, RESTART, os.path.join(tmp, 'restart'), restart=True)
        _other_partition(rank, os.path.join(tmp, 'restart', 'other.rst'))
        _writer(rank, os.path.join(tmp, 'restart', 'w%03d.rst'))


def _other_partition(rank, path):
    from crashproof.explicit.restart import load_restart, rank_path, save_restart
    path = rank_path(path)
    assert path.endswith('other_r%dof2.rst' % rank)
    s = D.DistributedSolver(cd.mixed(False), fuse=True)
    s.step()
    save_restart(s, path)
    with pytest.raises(ValueError, match='partition'):
        load_restart(D.DistributedSolver(cd.mixed(False), fuse=True, weights=(3., 1., 1.)), path)
    if rank == 0:
        with pytest.raises(ValueError, match='partition'):
            load_restart(CrashSolver(cd._fuse(cd.mixed(False))), path)
    with pytest.raises(ValueError, match='nccl'):              # gloo exchanges through the host
        D.DistributedSolver(cd.mixed(False), fuse=True, device_time=True, cuda_graph=True)
    for change, why in ((lambda m: None, 'a load or prescribed motion is switched by a sensor'),
                        (lambda m: (m.loads.clear(), m.prescribed.__delitem__(slice(1, None))), 'a contact is switched by a sensor')):
        m = cd.sensors()                                       # evaluated by the host after every increment
        change(m)
        assert why.startswith('a load') or not any(hasattr(p.amplitude, 'sensor') for p in m.prescribed)
        with pytest.raises(ValueError, match=why):
            D.DistributedSolver(m, fuse='all', device_time=True)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'matrix'))
    import matrix
    import ways
    for contact, why in (('increment', 'istf = 8'), ('edges', 'edge to edge')):
        with pytest.raises(ValueError, match=why + '.* in a decomposed run'):
            D.DistributedSolver(ways.new({**matrix.BASE, 'contact': contact}, 'torch'), fuse='all', device_time=True)
    torch.distributed.barrier()


def _writer(rank, pattern):
    from crashproof.explicit.restart import RestartWriter, load_restart

    def new():
        m = cd.mixed(False)
        m.monitors.append(RestartWriter(pattern, every=4, keep=1))
        return D.DistributedSolver(m, fuse=True)
    s = new()
    with pytest.raises(NotImplementedError, match='model.monitors'):
        Controls(s)
    for _ in range(10):
        s.step()
    torch.distributed.barrier()
    names = sorted(f for f in os.listdir(os.path.dirname(pattern)) if f.startswith('w0'))
    assert names == ['w008_r0of2.rst', 'w008_r1of2.rst']          # keep=1: the files of increment 4 are deleted
    q = new()
    load_restart(q, os.path.join(os.path.dirname(pattern), names[rank]))
    q.step()
    q.step()
    assert q.inc == s.inc and torch.equal(q.u, s.u) and torch.equal(q.v, s.v)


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
        ref = {c: cd.one(c) for c in CASES}
        _ref_out(tmp)
    finally:
        torch.set_num_threads(n0)
    return tmp, ref


@pytest.mark.parametrize('nprocs', NPROCS)
@pytest.mark.parametrize('case', CASES)
def test_equal_to_one_process(runs, case, nprocs):
    r"""Every case in 2 and 4 processes gives the result of one process.

    Nodal fields, element states, time increments, rigid bodies and walls are equal bit for bit with
    the compiled blocks and to 1e-10 relative with the torch blocks, whose contractions round by the
    position in the block. The energies agree to 1e-12 relative."""
    _equal(runs[1][case], os.path.join(runs[0], '%s_%d.npz' % (case.replace('/', '-'), nprocs)), case)


@pytest.mark.parametrize('case', RESTART)
def test_restart(runs, case):
    r"""Two processes write their restart files half way and new solvers continue.

    The result is that of one process without interruption, with the limits of
    :func:`test_equal_to_one_process`."""
    _equal(runs[1][case], os.path.join(runs[0], 'restart', '%s_2.npz' % case.replace('/', '-')), case)


def _equal(ref, path, case):
    r"""Compare the stored run at ``path`` with the one-process reference ``ref``.

    Compiled cases must be equal in every bit, torch cases to 1e-10 relative; energies to 1e-12."""
    r = dict(np.load(path))
    n, bad, rel = cd.compare(ref, r)
    assert n > 20 and (r['info'][0] > 0 or len(r['info']) == 3)     # interface nodes, corners, elements of each process
    assert max([rel.pop(k) for k in list(rel) if k.startswith('E')]) < 1e-12
    if case.endswith('/torch'):            # torch contractions round by the position in the block
        assert max(rel.values(), default=0.) < 1e-10, rel
    else:
        assert bad == 0, rel


@pytest.mark.skipif(not (torch.cuda.is_available() and torch.distributed.is_nccl_available()), reason='needs a GPU and nccl')
@pytest.mark.parametrize('restart', [False, True])
@pytest.mark.parametrize('name', ['tied25', 'press25', 'planes', 'hooks', 'damped25', 'kerel25', 'bolted', 'links', 'pretension', 'layers', 'sandwich'])
def test_cuda_graphs(tmp_path, name, restart):
    r"""The decomposed solver with CUDA graphs (``nccl``, two processes if there are two GPUs, else one) gives the
    result of :class:`CrashSolver` (``tied25``: with the time increment on the host), also after a restart half way."""
    n, case = min(2, torch.cuda.device_count()), name + '/graph'
    D.spawn(cd.job, n, ([case], str(tmp_path), 'cuda', restart), backend='nccl', threads=1)
    _equal(cd.one(case, 'cuda'), str(tmp_path / ('%s-graph_%d.npz' % (name, n))), case)


def test_cases_are_not_trivial(runs):
    r"""The compared cases dissipate energy, and the ones with deletion lose elements.

    In every element block with a dissipated energy it exceeds 1e-3 of the internal energy; the
    compiled mixed model and ply plate delete at least one element."""
    # plastic flow or damage in every case, element deletion in the mixed model and the ply plate
    ref = runs[1]
    for c in cd.CASES:
        r = ref[c]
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

    Fields and histories, with the results of rigid walls and pretension sections, are equal bit for
    bit except the wall-clock time, and the energies, which agree to 1e-11 relative. The model part of the manifest, the eroded elements, the time increment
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
        else:                                                  # nan: the target of a locked pretension section
            assert np.array_equal(x[k], y[k], equal_nan=True), k
    if mode in ('hooks', 'pretension', 'bolted'):              # results of the hooks, copied to the output of process 0
        assert any(np.any(x[k] != 0.) for k in x if k.endswith('_work'))
    ma, mb = (json.load(open(os.path.join(d, 'manifest.json'))) for d in (a, b))
    assert ma['model'] == mb['model']
    dd = mb['solver']['distributed']
    whole = {p + k.__name__ for k in D.REPLICATED for p in ('', 'Fused')}     # evaluated by every process
    assert dd['processes'] == nprocs
    assert sum(dd['elements']) == sum(q['n_elements'] for q in ma['model']['blocks'] if q['type'] not in whole)
    assert set(mb['solver']) == set(ma['solver']) | {'distributed'}
    sa, sb = (json.load(open(os.path.join(d, 'summary.json'))) for d in (a, b))
    assert set(sa) == set(sb) and sa['eroded'] == sb['eroded'] and sa['dt'] == sb['dt'] and sa['mass'] == sb['mass']


def test_contacts_and_ties_are_not_trivial(runs):
    ref = runs[1]
    for c in cd.CASES2:                    # every contact has acted
        r = ref[c]
        hist = [k for k in r if k.startswith('E:c')]
        assert (len(hist) > 0) == c.startswith(('contact', 'layers')), c
        for k in hist:
            assert np.abs(r[k]).max() > 0., (c, k)
    assert ref['ties/fused']['r:0:tied'].sum() > 20 and ref['ties/fused']['r:1:tied'].sum() == 0     # the second one breaks
    gone = {c: sum(int((~x).sum()) for k, x in ref[c].items() if k.endswith(':active')) for c in cd.CASES2}
    for c in ('contact7/fused', 'contact11/fused', 'contact24/all', 'contact25/all', 'layers/fused'):
        assert gone[c] > 0, c
    r = ref['tied25/alldev']                # both interfaces act, the ties hold, elements are deleted
    assert all(np.abs(r[k]).max() > 0. for k in r if k.startswith('E:c')) and (~r['e:0:active']).any()
    # the partitions cut the contact surface
    m = cd.contact25()
    d = D.Decomposition(m, D.partition_elements(m, 2), 2)
    nd = np.unique(np.asarray(m.contacts[0].surf1.segs_np))
    assert all(np.isin(d.local(p).nodes, nd).any() for p in range(2))


def test_bars_are_not_trivial(runs):
    r"""The trusses and integrated beams of the case ``bars`` yield and fail, and the partitions cut them.

    Every block with a hardening has plastic strain above 1e-3, the trusses with ``eps_t`` and the
    pipes lose elements, some but not all points of the pipes fail, and the shared sheets lie in both partitions."""
    r, m = runs[1]['bars/fused'], cd.bars()
    for i, b in enumerate(m.blocks[2:], 2):
        assert np.abs(r['e:%d:eint' % i]).max() > 0.              # the truss with a gap is open again at the end
        if b.hardening is not None:
            ep = r['e:%d:svf' % i][..., 0] if 'e:%d:svf' % i in r else r['e:%d:edis' % i]
            assert ep.max() > 1e-3, i
    assert (~r['e:2:active']).any() and (~r['e:5:active']).any()
    assert 0. < r['e:5:alive'].mean() < 1.
    d = D.Decomposition(_plates(m), D.partition_elements(_plates(m), 2), 2)
    for b in m.blocks[2:]:
        assert all(np.isin(b.conn, d.local(p).nodes).any() for p in range(2))


def test_quads_are_not_trivial(runs):
    r"""The quadratic beams of the case ``quads`` yield and fail, and the partitions cut them.

    Both plastic blocks have plastic strain above 1e-3, some pipes are removed and some of the points of the others have failed; the
    block of the released ends has elements with and without one."""
    r, m = runs[1]['quads/fused'], cd.quads()
    assert all(r['e:%d:svf' % i][..., 0].max() > 1e-3 for i in (2, 3))
    gone = ~r['e:2:active']
    assert gone.any() and not gone.all()
    assert 0. < r['e:2:alive'][~gone].mean() < 1. and np.abs(r['e:4:eint']).max() > 0.
    assert m.blocks[3].release.any() and not m.blocks[3].release.any((1, 2)).all()
    d = D.Decomposition(_plates(m), D.partition_elements(_plates(m), 2), 2)
    for b in m.blocks[2:]:
        assert all(np.isin(b.conn[:, [0, 2]], d.local(p).nodes).any() for p in range(2))


def _plates(m):
    m = copy.copy(m)
    m.blocks = m.blocks[:2]
    return m


def test_new_features_are_not_trivial(runs):
    r"""The objects of ``check_distributed.CASES3`` act in the compared runs, and the partitions cut them.

    Every sensor but the arrest one (and the inverted one at the end) switches after the first increment; pressures lose
    faces; the three pretension sections lock; the mass scaling iterates; the relaxation resets the velocities several
    times; the damped run has less energy than the undamped one; the nodes of the tetrahedra at the interface carry a
    nodal pressure."""
    ref = runs[1]
    r = ref['sensors/fused']
    on = [r['s:%d' % i][0] for i in range(10)]
    assert on == [1., 1., 1., 1., 1., 0., 0., 0., 1., 1.]
    assert all(2e-6 < r['s:%d' % i][2] < 5e-5 for i in (0, 1, 2, 3, 4, 6, 8, 9))
    assert all(np.abs(r[k]).max() > 0. for k in r if k.startswith('E:c'))
    r = ref['pretension/fused']
    assert all(3e-5 < r['w:%d:t_locked' % i] < 9.5e-5 and np.abs(r['w:%d:delta' % i]).max() > 1e-3 for i in range(3))
    for c, m in (('pressure/fused', cd.pressure()), ('pressfree/fused', cd.pressfree())):
        assert min(ref[c]['p:0'].min(), ref[c]['p:1'].min()) > 0.
        assert (~ref[c]['e:0:active' if c == 'pressure/fused' else 'e:1:active']).any()
        d = D.Decomposition(m, D.partition_elements(m, 2), 2)
        assert all(np.isin(d.local(p).nodes, m.loads[0].segs_np).any() for p in range(2))
    for c in ('ams/fused', 'amspart/fused'):
        assert ref[c]['ams'][0] > 2 * len(ref[c]['H'])                   # more than two iterations per increment
    assert len(ref['kerel/fused']['w:0:resets']) >= 3
    ke = lambda c: ref[c]['E@300'][5]
    assert ke('damped/fused') < 0.9 * ke('ties/fused')
    m = cd.tetnodal()
    assert D.Decomposition(m, D.partition_elements(m, 2), 2).iface.sum() > 20


def test_nodal_time_step_of_tied_nodes_is_not_trivial(runs):
    r"""In the case ``tiesdt`` the smallest nodal time step is that of a node that carries tied nodes,
    and the massless tied nodes have stiffness (without the transfer their time step would be zero).

    The nodal time step of every increment is in the compared history."""
    m = cd.tiesdt()
    s = CrashSolver(m)
    k = s.nodal_dt.stiffness(s, [b.stable_dt() for i, b in enumerate(m.blocks) if i in s.nodal_dt.blocks])
    ties = [t for t in m.rigid if isinstance(t, TiedType2)]
    assert len(ties) == 2
    for t in ties:
        assert float(k[t.sec].min()) > 0. and float(s.mass[t.sec].max()) == 0.
    carry = set(ties[0].seg.unique().tolist())
    limit = set()
    for _ in range(20):
        s.step()
        limit.add(s.nodal_dt.node)
    assert limit <= carry
    H = runs[1]['tiesdt/fused']['Hn']
    assert len(H) == len(runs[1]['tiesdt/fused']['H']) and np.isfinite(H).all() and H.min() > 0.


def test_ordered_sum():
    # terms of several partial lists, added in the order of their keys: the sum of the whole list, bit for bit
    from crashproof.explicit.distributed_contact import ordered_sum
    g = torch.Generator().manual_seed(1)
    n, nn = 5000, 40
    idx = torch.randint(nn, (n,), generator=g)
    x = torch.randn(n, 3, dtype=torch.float64, generator=g) * 10. ** torch.randint(-8, 8, (n, 1), generator=g)
    want = torch.zeros(nn, 3, dtype=torch.float64)
    for i, q in zip(idx.tolist(), x):
        want[i] += q
    assert torch.equal(ordered_sum(idx, x, nn), want)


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
    for nd in [m.rigid[0].slaves] + [w.nodes for w in m.walls[1:]]:
        q = {p for p in range(4) if np.isin(d.local(p).nodes, nd).any()}
        assert len(q) > 1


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

    Ties, RBEs, contacts of Type7, 11, 24 and 25, layered sections, links, sensors, damping, pressure, pretension, selective
    mass scaling and Tet4 with nodal pressure are supported; unknown
    contacts, hooks, monitors, mass scaling and follower loads, section forces, ``VTKWriter``, models without solid or shell
    blocks, models already set up and models with a preloaded or initial state are reported. A ``DistributedSolver`` without an initialised
    process group raises a ``RuntimeError``."""
    from crashproof.explicit.ams import AMS
    from crashproof.explicit.beam import Beam
    from crashproof.explicit.sections import Section
    from crashproof.explicit.sensors import EnergySensor
    from crashproof.explicit.vtk_out import VTKWriter
    m = cd.mixed()
    assert D.why_not(m) == []
    for mk in (cd.ties, cd.contact7, cd.contact11, cd.contact24, cd.contact25, cd.layers, cd.links, cd.bars,
               cd.quads, cd.tiesdt):
        assert D.why_not(mk()) == [], mk.__name__
    for mk in (cd.sensors, cd.damped, cd.dampfree, cd.kerel, cd.pressure, cd.pressfree, cd.ams, cd.amspart, cd.pretension,
               cd.tetnodal):
        assert D.why_not(mk()) == [], mk.__name__
        m1 = mk()
        CrashSolver(m1)
        assert 'already set up' in '; '.join(D.why_not(m1)), mk.__name__
    # reasons for what stays refused
    m1 = cd.mixed()
    m1.monitors = [VTKWriter.__new__(VTKWriter), Section.__new__(Section), EnergySensor([cd.mixed().blocks[0]], iemax=1.)]
    m1.contacts, m1.ams = [cd.pressure().loads[0]], AMS(1e-6)
    m1.blocks.append(cd.tetnodal().blocks[0])
    why = '; '.join(D.why_not(m1))
    for w in ('use DistributedOutput', 'forces of single elements', 'EnergySensor of blocks that are not in the model',
              'Pressure in model.contacts', 'Tet4 has none'):
        assert w in why, w
    m1 = cd.links()
    m1.ams = AMS(1e-6, blocks=[0])
    assert 'massless springs' in '; '.join(D.why_not(m1))
    m.contacts, m.rigid, m.walls, m.monitors = [object()], [object()], [object()], [object()]
    m.ams = object()
    m.loads.append(type('Pressure', (), dict(add_fext=None))())
    why = '; '.join(D.why_not(m))
    for w in ('contacts (object)', 'hooks in model.rigid (object)', 'hooks in model.walls (object)', 'monitors (object)', 'mass scaling (object)',
              'follower loads (Pressure)'):
        assert w in why
    m = cd.links()
    m.blocks = [b for b in m.blocks if isinstance(b, Beam)]
    assert 'no solid or shell blocks' in '; '.join(D.why_not(m))
    for mk in (cd.hooks, cd.ties, cd.contact7):
        m = mk()
        CrashSolver(copy.deepcopy(m))
        assert D.why_not(m) == []
        CrashSolver(m)
        assert 'rigid bodies, ties, walls or contacts that were already set up' in '; '.join(D.why_not(m))
    m = cd.mixed()
    CrashSolver(m)
    assert 'already set up' in '; '.join(D.why_not(m))
    m = cd.mixed()
    m.blocks[1].extra = np.zeros(m.blocks[1].ne)
    assert "unknown array 'extra'" in '; '.join(D.why_not(m))
    # preloaded states: the hook, and the contacts it prepares
    from crashproof.explicit.handover import PreloadState, apply_state
    m = cd.contact25()
    m.radioss = None
    apply_state(m, PreloadState(nodes=dict(id=np.arange(m.nn), u=np.zeros((m.nn, 3)))))
    why = '; '.join(D.why_not(m))
    assert 'a preloaded state (handover.apply_state)' in why and 'contacts with an imported state' in why
    assert 'StateHook' not in why
    m = cd.mixed()
    m.radioss = type('Info', (), dict(initial_state=object()))()
    assert 'an initial state of the deck' in '; '.join(D.why_not(m))
    with pytest.raises(RuntimeError, match='not initialised'):
        D.DistributedSolver(cd.mixed())
