r"""One row of the matrix through the ways to run it, against the torch blocks in the default mode in one process.

    python ways.py --row '{"shell": "shell4", ...}' --group one|dist2|dist3 --ref DIR [--ways w1,w2]

prints one line of JSON: ``{way: [status, detail, {quantity: largest relative difference}]}``. Status: ``bit`` (all arrays equal bit for
bit), ``round`` (differences below :data:`ROUND`), ``chaos`` (more, but a run with coordinates disturbed by 1e-14 differs as much),
``DIFF``, ``refused`` (a ``ValueError`` or ``NotImplementedError`` with its reason
before the first increment), ``ERROR``. The group ``one`` writes the reference states to ``--ref``, which the other groups read.

Ways (:data:`WAYS`): ``torch`` and ``compiled`` in the default mode, ``device`` (compiled, device-time mode), ``recorded`` (its increment
recorded once and repeated, the stand-in of the CUDA graphs on the CPU), ``batch-*`` (the model with another design; ``batch-device`` has
an increment per design), ``distN-*`` (N processes), ``restart-*`` (saved half way, continued by a new solver).
"""
import argparse
import json
import os
import sys
import tempfile
import time
import warnings
from unittest import mock

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [HERE, os.path.join(ROOT, 'verif', 'crash', 'distributed'), os.path.join(ROOT, 'tests')]
import check_distributed as cd  # noqa: E402
import models as M  # noqa: E402
from crashproof.explicit.agent_output import AgentOutput, node_probe  # noqa: E402
from crashproof.explicit.batch_models import BatchSolver  # noqa: E402
from crashproof.explicit.distributed import DistributedOutput  # noqa: E402
from crashproof.explicit.failure_index import StrengthAssessment  # noqa: E402
from crashproof.explicit.from_abaqus import agent_output_from_abaqus  # noqa: E402
from crashproof.explicit.restart import load_restart, rank_path, save_restart  # noqa: E402
from crashproof.explicit.sections import Section  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.results import Run  # noqa: E402

GROUPS = {
    'one': ['torch', 'compiled', 'device', 'recorded', 'batch-torch', 'batch-compiled', 'batch-device', 'restart-torch',
            'restart-compiled', 'restart-device'],
    'dist2': ['dist2-torch', 'dist2-compiled', 'dist2-device', 'dist2-restart'],
    'dist3': ['dist3-torch', 'dist3-compiled', 'dist3-device'],
}
WAYS = [w for g in GROUPS.values() for w in g]
#: largest relative difference that counts as round-off. The compiled blocks add in another order than torch, and contact, yield
#: and failure amplify that
ROUND = 1e-8
#: largest error of the energy balance of rows with selective mass scaling, relative to the largest energy
BALANCE = 0.1
#: levels without a balance: the mass added for contacts changes the momentum; a sensor switches a loaded contact off
NO_BALANCE = (('wall', 'mass-scaling-contact'), ('sensor', 'gate-contact'))
#: a difference of up to this many times that of a run with coordinates disturbed by 1e-14 is a growth of round-off (``chaos``)
SPREAD = 100.
NODAL = cd.NODAL + ('fext', 'mext')
EVERY = 20
#: ``cuda``: all ways of the group ``one`` on the GPU, ``recorded`` with CUDA graphs
DEVICE = 'cpu'


def fuse(m):
    return cd._fuse(m, True)


def blocks(s):
    return [{q: getattr(b, q).cpu().numpy() for q in cd.ELEM if isinstance(getattr(b, q, None), torch.Tensor)} for b in s.model.blocks]


def outputs(model, read=True):
    r"""What the monitors with results of their own found; ``read``: also the files of the agent output"""
    out = {}
    for i, x in enumerate(model.monitors):
        if isinstance(x, Section):
            out['o:%d:section' % i] = np.array(list(_numbers(x.history)))
        elif isinstance(x, StrengthAssessment):
            out['o:%d:strength' % i] = np.array([v for v in _numbers({k: v for k, v in x.summary().items() if k not in ('wall_s', 'ms_per_evaluation', 'evaluations')})])
    x = model.__dict__.get('agent')
    if x is not None and os.path.exists(x.dir_):
        x.close()
        q = Run(x.dir_) if read else None
        for k in q.quantities() if read else ():
            if not any(w in k.lower() for w in ('wall', 'speed', 'eta', 'energy_error')):
                v = q.history(k)
                out['o:agent:' + k] = np.asarray(v[1] if isinstance(v, tuple) else v, float)
    return out


def attach(s):
    r"""The outputs that need the solver (levels ``strength``, ``agent`` and ``sets`` of ``output``)"""
    m = getattr(s, 'global_model', s.model)
    k = m.__dict__.get('output')
    if k == 'strength':
        a = StrengthAssessment(every=10)
        a.setup(s)
        s.model.monitors.append(a)
    elif k in ('agent', 'sets'):
        kw = dict(hist_every=10, handle_signals=False)
        d = tempfile.mkdtemp(dir=os.environ.get('CP_MATRIX_DIR')) if not hasattr(s, 'dec') else os.environ['CP_MATRIX_DIR']
        if k == 'sets':
            m.agent = agent_output_from_abaqus(s, d, **kw)
        else:
            m.agent = (DistributedOutput if hasattr(s, 'dec') else AgentOutput)(s, d, probes=[node_probe('tip', [8, 17, 26], 'U', reduce='mean')],
                                                                                **kw)
        m.agent.dir_ = d
        m.agent.start()
    return s


def _numbers(q):
    if isinstance(q, np.ndarray):
        yield from q.astype(float).ravel().tolist()
    elif isinstance(q, dict):
        for k in sorted(q):
            yield from _numbers(q[k])
    elif isinstance(q, (list, tuple)):
        for v in q:
            yield from _numbers(v)
    elif isinstance(q, (int, float)) and not isinstance(q, bool):
        yield float(q)


def state(s, H=()):
    out = cd._run(s, 0, None, blocks, None)
    out.update({'n:' + q: getattr(s, q).cpu().numpy().copy() for q in NODAL})
    out['E@'] = np.array([s.E[k] for k in sorted(s.E)])
    out['H'] = np.array(H, float).reshape(-1, 2)
    out['N'], out['dt'], out['work'] = np.array([s.inc, s.t]), np.array(s.dt_prev), added_work(s)
    out.update(outputs(s.model))
    return out


def added_work(s):
    r"""Part of ``ALLWK`` that the growth of the added mass of selective mass scaling has done, not the loads"""
    a = s.model.ams
    return np.array(0. if a is None else float(a.work))


def go(s, H, n=None):
    r"""Run to the end (or ``n`` increments) and note the time and the increment"""
    note = lambda q: H.append([float(q.t), float(q.dt_prev)])
    if n is None:
        s.run(every=EVERY, callback=note)
    else:
        for _ in range(n):
            s.step()
            if s.inc % EVERY == 0:
                note(s)
    return s


def new(row, kind, **kw):
    m = M.build(row, **kw)
    return m if kind == 'torch' else fuse(m)


def recorded(row):
    if DEVICE != 'cpu':
        H = []
        return state(go(attach(CrashSolver(new(row, 'compiled'), device=DEVICE, device_time=True, cuda_graph=True)), H), H)
    from test_device_loads import _CpuGraph
    H = []
    s = attach(CrashSolver(new(row, 'compiled'), device=DEVICE, device_time=True))
    s._to_device_time()
    s._graph = g = _CpuGraph(s)
    with mock.patch.object(torch.cuda, 'synchronize'), mock.patch.object(torch.cuda, 'graph_pool_handle'):
        go(s, H)
    if not g.replays:
        raise AssertionError('no increment was repeated')
    return state(s, H)


def batch(row, kind):
    r"""The design in a batch with a second one, which has other velocities and another end time; and both alone

    Returns a pair of states and the :class:`Spread` for each design. What round-off does to one design says nothing about the other: a node of the second
    one can lie on the ridge between two segments, where round-off selects the segment, and none of the first."""
    dev = kind == 'device'
    other = dict(scale=1.1, end=0.8 * M.T if dev else M.T)
    b = BatchSolver([new(row, kind), new(row, kind, **other)], device=DEVICE, device_time=dev)
    for v in b.views:
        attach(v)
    dts = []
    while not all(v.ended for v in b.views):
        n = b.inc
        b.step()
        dts.append(b.dt_prev if not dev else 0.)
        if b.inc == n or b.inc > 5000:
            break
    out = []
    for v, kw in zip(b.views, ({}, other)):
        if v.error is not None:
            raise v.error
        o = attach(CrashSolver(new(row, kind, **kw), device=DEVICE, device_time=dev))
        if dev:
            o.run()
        else:
            for dt in dts[:v.inc]:
                o.step(dt)
        out.append(((state(o), state(v)), Spread(row, dts=None if dev else dts[:v.inc], **kw)))
    return out


def restart(row, kind, n):
    H, dev = [], kind == 'device'
    s = attach(CrashSolver(new(row, kind), device=DEVICE, device_time=dev))
    go(s, H, n)
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, 'r.rst')
        save_restart(s, p)
        s = attach(CrashSolver(new(row, kind), device=DEVICE, device_time=dev))
        load_restart(s, p)
    return state(go(s, H), H)


def balance(E):
    r"""Kinetic, internal and contact energy less the external work: constant in an exact integration"""
    return E['ALLKE'] + E['ALLIE'] + E['ALLCT'] - E['ALLWK']


def judge(pairs, spread=None):
    r"""Compare pairs of states; ``spread``: pairs of the reference and the same run with coordinates changed by 1e-14 or a little
    more (:func:`disturbed`), for runs that round in another way"""
    r = _judge(pairs)
    if r[0] != 'DIFF' or spread is None:
        return r
    for q in spread:
        s = _judge([q])
        x = max(s[2].values(), default=0.)                         # growth of round-off, or a jump: then of the same size
        if s[0] == 'DIFF' and not s[2] or r[2] and max(r[2].values()) <= (SPREAD if x < 1e-6 else 3.) * x:
            return ['chaos', r[1] + '; disturbed run: %s %s' % (s[1], s[2]), r[2]]
    return r


def judge_designs(designs):
    r"""Compare the designs of a batch (:func:`batch`), each with its own spread: the worst status, with the largest differences of all"""
    rs = [judge([p], spread) for p, spread in designs]
    r = max(rs, key=lambda q: ('bit', 'round', 'chaos', 'DIFF').index(q[0]))
    top = {}
    for q in rs:
        for k, v in q[2].items():
            top[k] = max(v, top.get(k, 0.))
    return [r[0], '; '.join('design %d: %s %s' % (i, q[0], q[1]) for i, q in enumerate(rs)), dict(sorted(top.items(), key=lambda q: -q[1])[:4])]


def disturbed(row, ref, size, seed, dts=None, **kw):
    r"""The reference with coordinates changed by ``size`` (relative); ``dts``: with these increments; ``kw``: of another design"""
    H, m = [], M.build(row, **kw)
    m.X0 = m.X0 * (1. + size * np.random.default_rng(seed).uniform(-1, 1, m.X0.shape))
    return ref, alone(m, H, dts)


def alone(m, H, dts=None):
    r"""State of the model ``m`` in the default mode at the end, with its own increments or ``dts`` (then without the notes ``H``)"""
    s = attach(CrashSolver(m, device=DEVICE, device_time=False))
    if dts is None:
        return state(go(s, H), H)
    for dt in dts:
        s.step(dt)
    return state(s)


class Spread:
    r"""Disturbed runs, one after the other and only when a difference asks for them (a switch that round-off decides may
    need more than one); without ``ref`` also the reference, of the design ``kw`` with the increments ``dts``"""

    def __init__(self, row, ref=None, first=None, dts=None, **kw):
        self.row, self.ref, self.kw = row, ref, dict(kw, dts=dts)
        self.runs = [] if first is None else [(ref, first)]

    def __iter__(self):
        if self.ref is None:
            kw = dict(self.kw)
            dts = kw.pop('dts')
            self.ref = alone(M.build(self.row, **kw), [], dts)
        for i, (size, seed) in enumerate(((1e-14, 3), (1e-13, 3), (1e-13, 4), (1e-12, 5))):
            if i == len(self.runs):
                self.runs.append(disturbed(self.row, self.ref, size, seed, **self.kw))
            yield self.runs[i]


def _judge(pairs):
    pairs = [tuple({k: v for k, v in q.items() if k not in ('dt', 'work')} for q in p) for p in pairs]
    n = nb = 0
    rel = {}
    for a, b in pairs:
        if a['H'].shape != b['H'].shape or a['N'][0] != b['N'][0]:
            k = min(len(a['H']), len(b['H']))
            d = np.nonzero((a['H'][:k] != b['H'][:k]).any(1))[0]
            return ['DIFF', 'increments %s, %s, first different after %s' % (a['N'], b['N'], (d[0] + 1) * EVERY if len(d) else 'the last'), {}]
        miss = set(a) ^ set(b)
        if miss:
            return ['DIFF', 'only in one: %s' % sorted(miss)[:6], {}]
        i, j, r = cd.compare(a, b)
        n, nb = n + i, nb + j
        for k, v in r.items():
            rel[k] = max(v, rel.get(k, 0.))
    low = lambda k: all(np.abs(np.nan_to_num(q[i])).max(initial=0.) < 1e-9 for p in pairs for q in p for i in q if i.split('@')[0] == k)
    rel = {k: v for k, v in rel.items() if not (v > ROUND and k[0] not in 'EHN' and low(k))}        # round-off in deleted or unloaded blocks
    rel = {k: v for k, v in rel.items() if not k.startswith('o:agent') or v > 1e-6}       # the histories are written with 7 digits
    w = max(rel.values(), default=0.)
    top = dict(sorted(((k, float('%.2g' % v)) for k, v in rel.items() if v > 0.), key=lambda q: -q[1])[:4])
    e = max([v for k, v in rel.items() if k.startswith('E')] + [0.])
    if not np.isfinite(w):
        return ['DIFF', 'not finite', top]
    return ['bit' if nb == 0 and e < 1e-12 else 'round' if w < ROUND else 'DIFF', '%d of %d arrays differ' % (nb, n), top]


def fails(e, started=False):
    r"""``refused``: a ``ValueError`` or ``NotImplementedError`` before the first increment is complete; every other failure is an error"""
    at, tb = '', e.__traceback__
    while tb is not None:
        f = tb.tb_frame
        s = f.f_locals.get('self')
        started = started or f.f_code.co_name == '_judge' or isinstance(s, (CrashSolver, BatchSolver)) and getattr(s, 'inc', 0) > 0
        at, tb = '%s:%d' % (os.path.basename(f.f_code.co_filename), tb.tb_lineno), tb.tb_next
    kind = 'refused' if isinstance(e, (ValueError, NotImplementedError)) and not started else 'ERROR'
    return [kind, ('' if kind == 'refused' else '%s at %s: ' % (type(e).__name__, at)) + str(e)[:400], {}]


def group_one(row, ref, ways):
    out, refs = {}, {}
    os.environ['CP_MATRIX_DIR'] = ref                          # folders of the level agent

    def base(kind):
        if kind not in refs:
            H = []
            s = attach(CrashSolver(new(row, kind), device=DEVICE, device_time=False))
            s.step()
            e1 = [balance(s.E)]
            refs[kind] = state(go(s, H), H)
            refs[kind + ':e1'] = e1[0]
        return refs[kind]
    def forms(w, pairs):
        if row.get('free'):
            c = [closed_form(row, p[1], k) for p, k in zip(pairs, (1., 1.1))]
            out[w][2].update({k: max(q[k] for q in c) for k in c[0]})
    # results of the reference are needed by the other groups, whatever the ways
    try:
        r = base('torch')
        np.savez(os.path.join(ref, 'torch.npz'), **r)
        E = dict(zip(sorted(M_E), r['E@']))
        bal = (balance(E) - refs['torch:e1']) / max(abs(E['ALLKE']) + abs(E['ALLIE']), abs(E['ALLWK']), 1e-300)
        out['torch'] = ['ok' if all(np.isfinite(r[k]).all() for k in ('n:u', 'n:v', 'E@')) else 'ERROR',
                        'increments %d, energy balance %.1e' % (r['N'][0], bal), {'balance': bal}]
        if row.get('dt') == 'ams' and out['torch'][0] == 'ok' and abs(bal) > BALANCE and not \
                any(row.get(f) == v for f, v in NO_BALANCE):
            out['torch'][0] = 'DIFF'
        forms('torch', [(r, r)])
    except Exception as e:  # noqa: BLE001  (every failure is a result of the matrix)
        out['torch'] = fails(e)
        return out
    try:
        r = base('compiled')
        np.savez(os.path.join(ref, 'compiled.npz'), **r)
        spread = Spread(row, refs['torch'], disturbed(row, refs['torch'], 1e-14, 3)[1])
        np.savez(os.path.join(ref, 'spread.npz'), **spread.runs[0][1])
        out['compiled'] = judge([(refs['torch'], r)], spread)
        forms('compiled', [(r, r)])
    except Exception as e:  # noqa: BLE001
        out['compiled'] = fails(e)
        return out
    for w in ways:
        if w in ('torch', 'compiled'):
            continue
        a, _, kind = w.partition('-')
        t = time.time()
        try:
            if w in ('recorded', 'device'):
                H = []
                pairs = [(refs['compiled'], recorded(row) if w == 'recorded'
                          else state(go(attach(CrashSolver(new(row, 'compiled'), device=DEVICE, device_time=True)), H), H))]
            elif a == 'batch':
                designs = batch(row, kind)
                pairs = [p for p, _ in designs]
            else:
                x = restart(row, kind, min(int(refs['compiled']['N'][0]) // 2 + 3, int(refs['compiled']['N'][0]) - 1))
                whole = lambda q: {k: v for k, v in q.items() if not k.startswith('o:')}    # outputs start again
                pairs = [(whole(refs['torch' if kind == 'torch' else 'compiled']), whole(x))]
            out[w] = judge_designs(designs) if a == 'batch' else judge(pairs, spread)
            forms(w, pairs)
        except Exception as e:  # noqa: BLE001
            out[w] = fails(e)
        out[w].append(round(time.time() - t, 1))
    return out


M_E = ('ALLWK', 'ALLIE', 'ALLHG', 'ALLKE', 'ALLCT', 'ALLDMD', 'ALLPD', 'ALLCD')


def dist_job(rank, row, ways, out):
    from crashproof.explicit.distributed import DistributedSolver
    torch.set_default_dtype(torch.float64)
    warnings.simplefilter('ignore')
    for w in ways:
        kind = w.split('-')[1]
        path = os.path.join(out, w)
        os.environ['CP_MATRIX_DIR'] = path + '-agent'
        mk = lambda: DistributedSolver(M.build(row), fuse=False if kind == 'torch' else 'all', device_time=kind in ('device', 'restart'))
        try:
            H = []
            s = attach(mk())
            if kind == 'restart':
                go(s, H, 23)
                save_restart(s, rank_path(path + '.rst'))
                os.environ['CP_MATRIX_DIR'] = path + '-agent2'
                s = attach(mk())
                load_restart(s, rank_path(path + '.rst'))
            go(s, H)
            x = cd._run(s, 0, None, lambda q: q.gather_elements(cd.ELEM), None)
            x.update({'n:' + k: v for k, v in (s.gather_nodal(NODAL) or {}).items()})
            E = s.energies()
            x.update(outputs(s.global_model, read=rank == 0))        # process 0 writes the files: another one could read half of them
            x['E@'], x['H'], x['N'] = np.array([E[k] for k in sorted(E)]), np.array(H, float).reshape(-1, 2), np.array([s.inc, s.t])
            x['dt'], x['work'] = np.array(s.dt_prev), added_work(s)
            if rank == 0:
                np.savez(path + '.npz', **x)
        except Exception as e:  # noqa: BLE001
            with open(path + '.%d.json' % rank, 'w') as f:
                json.dump(fails(e), f)


def closed_form(row, x, scale=1.):
    r"""Largest errors of a free row against the closed forms of central differences

    Internal, contact and constraint forces have no resultant, so with the constant force `F` the half-step momentum is
    `P_0 + F t_{n-1/2}`, the first moment of the masses moves by `P_0 t + F t^2 / 2`, and the external work is `F \cdot u` of the loaded
    nodes, each to round-off. Relative to the sum of the magnitudes of the terms. ``K``: the same for the kinetic energy from
    the masses and the half-step velocities is not exact and not used. An RBE2 has all its mass at the independent node (Notes of
    :class:`~crashproof.explicit.rbe.RBE2`): this momentum is conserved, not that of the masses at the dependent nodes, which differs by
    `\sum_s m_s \omega \times r_s` when the independent node is not the centre of mass (1e-3 here). With selective mass scaling the residual
    of the solve is a resultant, so the free row solves to round-off (``models._dt``), and the work that the growth of the
    added mass does is taken from ``ALLWK``."""
    m = M.build(row, scale=scale)
    body, m.monitors, m.walls, m.contacts = m.rigid, [], [], []
    if row.get('kin') != 'rbe3':                               # this and the ties conserve the momentum of the masses that they moved to the main nodes
        m.rigid = [r for r in m.rigid if isinstance(r, M.TiedType2)]
    s = CrashSolver(m)
    mass = s.mass.numpy()
    t, dt = x['N'][1], x['dt']
    F = np.zeros(3)
    for ld in m.loads:                                         # all constant
        F[ld.dof] += float(np.broadcast_to(ld.value, np.shape(ld.nodes)).sum())
    if row.get('load') == 'gravity':                           # the weight against the masses, without those of the elements left out
        g = m.loads[-1]
        half = torch.zeros(s.model.blocks[1].ne, dtype=s.dtype)
        half[s.model.blocks[1].ne // 2:] = 1.
        out = float(s.model.blocks[1].masses(half)[0].sum())
        F[g.dof] += M.GRAVITY * (mass.sum() - out) - float(np.sum(g.value))
    q = mass[:, None]
    P0, P, S = (q * m.v0).sum(0), (q * x['n:v']).sum(0), (q * x['n:u']).sum(0)
    size = np.abs(q * m.v0).sum() + np.abs(F).sum() * t
    for r in body:
        if isinstance(r, (M.RigidBody, M.RBE2)):
            card, main, n = (M.CARD, r.master, r.slaves) if isinstance(r, M.RigidBody) else (0., r.ind, r.dep)
            n = np.append(n, main)
            total = card + mass[n].sum()                       # of the body, whose main node is its centre of mass, or of the RBE2
            P0 = P0 + card * m.v0[main]                        # the mass of the card, at the main node
            P, S = (a + total * b[main] - (q[n] * b[n]).sum(0) for a, b in ((P, x['n:v']), (S, x['n:u'])))
    W = sum(float((np.asarray(ld.value) * x['n:u'][ld.nodes, ld.dof]).sum()) for ld in m.loads)
    E = dict(zip(sorted(M_E), x['E@']))
    work = E['ALLWK'] - float(x['work'])
    return {'P': float(np.abs(P - P0 - F * (t - 0.5 * dt)).max() / size), 'X': float(np.abs(S - P0 * t - F * t * t / 2).max() / (size * t)),
            'W': float(abs(work - W) / max(abs(W), E['ALLIE']))}


def group_sens(row):
    r"""Largest relative change of the displacements, or of the energies, when a level is left out (torch, one process)"""
    def run(q):
        s = CrashSolver(M.build(q))
        s.run()
        n = len(M.build({k: v for k, v in row.items() if k in ('shell', 'mat')}).X0)      # the nodes that every variant has
        return s.u[:n].numpy(), np.array([s.E[k] for k in sorted(s.E)])
    u, E = run(row)
    out = {}
    for k, v in row.items():
        if v is None or k in ('shell', 'output'):                  # an output changes nothing
            continue
        q = {i: j for i, j in row.items() if i != k and not (k in ('solid', 'smat') and i in ('solid', 'smat', 'hook'))
             and not (k == 'contact' and i in ('sensor', 'wall')) and not (k == 'line' and i == 'hook') and not (k == 'mat' and i == 'delete')}
        if k == 'mat':
            q['mat'] = 'elastic'
        if k == 'smat':
            q.update(solid=row['solid'], smat='elastic', hook=row.get('hook'))
        try:
            u1, E1 = run(q)
            out[k] = [v, float(np.abs(u1 - u).max() / np.abs(u).max()), float(np.abs(E1 - E).max() / np.abs(E).max())]
        except Exception as e:  # noqa: BLE001
            out[k] = [v, repr(e)[:200], 0.]
    return out


def group_dist(row, ref, ways, nprocs):
    from crashproof.explicit.distributed import spawn
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        err = ''
        try:
            spawn(dist_job, nprocs, (row, ways, tmp), threads=1, timeout=150.)
        except Exception as e:  # noqa: BLE001
            err = '%s: %s' % (type(e).__name__, str(e)[-300:])
        for w in ways:
            p = os.path.join(tmp, w)
            bad = [json.load(open(p + '.%d.json' % r)) for r in range(nprocs) if os.path.exists(p + '.%d.json' % r)]
            if bad:
                out[w] = bad[0] if len(bad) == nprocs else ['ERROR', '%d of %d processes: %s' % (len(bad), nprocs, bad[0][1]), {}]
            elif os.path.exists(p + '.npz'):
                q = os.path.join(ref, 'torch.npz' if w.endswith('torch') else 'compiled.npz')
                try:
                    load = lambda n: dict(np.load(os.path.join(ref, n + '.npz')))
                    whole = lambda x: {k: v for k, v in x.items() if not (w.endswith('restart') and k.startswith('o:'))}    # outputs start again
                    out[w] = judge([(whole(dict(np.load(q))), whole(dict(np.load(p + '.npz'))))], Spread(row, load('torch'), load('spread')))
                    if row.get('free'):
                        out[w][2].update(closed_form(row, dict(np.load(p + '.npz'))))
                except Exception as e:  # noqa: BLE001
                    out[w] = fails(e, True)
            else:
                out[w] = ['ERROR', 'no result: ' + err, {}]
    return out


def rows_here(path, start, device, step=1, ways=None):
    r"""All rows (every ``step``-th) in this process on ``device``; the exit code is 1 when something differs"""
    global DEVICE
    from crashproof.explicit.determinism import set_deterministic
    DEVICE = device
    set_deterministic(True)
    if path == 'free':
        import matrix
        rows = matrix.free_rows()
    else:
        with open(path) as f:
            rows = json.load(f)
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, row in list(enumerate(rows))[start::step]:
            t = time.time()
            print('row %d of %d %s' % (i, len(rows), json.dumps(row)), flush=True)
            for w, x in group_one(row, tmp, ways or GROUPS['one']).items():
                e = {k: x[2][k] for k in ('P', 'X', 'W') if k in x[2]}
                wrong = x[0] in ('DIFF', 'ERROR') or max(e.values(), default=0.) > 1e-10
                bad += wrong
                print('   %-17s %-7s %s %s%s' % (w, x[0], x[1][:300], x[2], '  <-- LOOK' if wrong else ''), flush=True)
            print('   %.0f s' % (time.time() - t), flush=True)
    print('%s: %d rows, %d results to look at' % (path, len(rows) - start, bad), flush=True)
    sys.exit(bad > 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--row')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--rows', help='JSON file with rows, or free: all of them in this process, one line per way (for the GPU)')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--step', type=int, default=1, help='with --rows: only every STEP-th row')
    ap.add_argument('--group', default='one', choices=list(GROUPS) + ['sens'])
    ap.add_argument('--ref')
    ap.add_argument('--ways')
    a = ap.parse_args()
    warnings.simplefilter('ignore')
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    if a.rows:
        return rows_here(a.rows, a.start, a.device, a.step, a.ways and a.ways.split(','))
    row = json.loads(a.row)
    ways = a.ways.split(',') if a.ways else GROUPS.get(a.group)
    os.makedirs(a.ref, exist_ok=True)
    r = group_sens(row) if a.group == 'sens' else group_one(row, a.ref, ways) if a.group == 'one' else group_dist(row, a.ref, ways, int(a.group[4:]))
    print('RESULT ' + json.dumps(r))


if __name__ == '__main__':
    main()
