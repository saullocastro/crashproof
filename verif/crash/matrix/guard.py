r"""Faults of the recorded increment, looked for in the features of the matrix (no GPU needed).

    python guard.py [--rows rows.json] [--start I] [--step N] [--out FILE]      all rows that the device-time mode accepts
    python guard.py --row '{"shell": "shell4", ...}'                            one row
    python guard.py --table FILE...                                             the faults of the files, with the number of rows

A row runs in the way ``recorded`` of ``ways.py``: an increment recorded once and repeated, the stand-in on the CPU for CUDA graphs. At
some increments (every :data:`EVERY`, and after the first :data:`SEARCHES` searches of the contacts) each phase is also recorded again before it is repeated, on the same
state, which is then put back. The two must be the same. The tensor of a fault has the name of the attribute that holds it. Kinds of faults:

``read``    the host reads a tensor in a recorded phase (:class:`~crashproof.explicit.step_guard.HostReads`)
``copy``    a number or an array of the host becomes a tensor in a recorded phase: a copy that a CUDA graph refuses
``number``  an operation has another number in the new recording: the graph repeats the old one
``tensor``  an operation has another tensor of the state: the graph reads or writes the old one
``order``   the new recording has other operations: a branch of the host
``moved``   a tensor that is no slot of the step graph was replaced between two increments, and the graphs were not made again
``host``    a phase changes a number of an object, which a repetition does not
``value``   a tensor of the state has other values after the repetition than after the same phase run by Python, with everything that was
            kept from earlier increments for unchanged tensors computed again
``result``  the run ends in another state than in the device-time mode without recording (``ways.judge``)
``single``  a tensor of the state is in single precision (the default type of torch stays single here, as in the programs of users)

What only CUDA does (the branches ``if x.is_cuda``, the kernels in the ``.cu`` files) is not seen.
"""
import argparse
import contextlib
import json
import os
import sys
import time
import traceback
import warnings
from collections import defaultdict
from unittest import mock

import torch
from torch.autograd import _unsafe_preserve_version_counter
from torch.autograd.graph import increment_version
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ways  # noqa: E402  (puts tests/ on the path)
import test_device_loads as tdl  # noqa: E402
from crashproof.explicit import step_graph  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.step_guard import HostReads, tensors, where  # noqa: E402

EVERY = 20
#: number of searches after which the phases are looked at
SEARCHES = 5
#: ``inc``: counters that the step graph advances itself after a repetition (``CrashSolver._count_contacts``). ``_u_ver``: number of changes of
#: the displacements that Python has seen; a repetition on CUDA changes neither this number nor that of the displacements
COUNTED = ('inc', '_u_ver')


class Recorder(TorchDispatchMode):
    r"""As the recorder of the tests, with the line of each operation; the reads are noted by ``reads``, which then goes on"""

    def __init__(self, reads):
        super().__init__()
        self.ops, self.at, self.reads = [], [], reads

    native = property(lambda self: self.reads.off, lambda self, x: setattr(self.reads, 'off', x))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if not self.native:
            self.add((func, args, kwargs or {}, out))
        return out

    def add(self, op):
        self.ops.append(op)
        at = where()
        if at.startswith('determinism.py'):
            at += ' < ' + where(skip=('determinism.py',))
        self.at.append(at)


class Copies(TorchFunctionMode):
    r"""Notes the tensors that are made from numbers of the host"""

    def __init__(self, note):
        super().__init__()
        self.note = note

    def __torch_function__(self, func, types, args=(), kwargs=None):
        name = getattr(func, '__name__', '')
        if name in ('tensor', 'as_tensor', 'from_numpy', 'asarray') and not isinstance(args[0] if args else kwargs.get('data'), torch.Tensor):
            self.note('copy', 'torch.%s at %s' % (name, where()))
        elif name == '__setitem__' and isinstance(args[2], (int, float)):
            self.note('copy', 'x[...] = number at %s' % where())
        return func(*args, **(kwargs or {}))


class Native(tdl._Native):
    def __getattr__(self, name):
        fn, rec = getattr(self.obj, name), self.rec
        if not callable(fn):
            return fn

        def call(*args):
            rec.native = True
            try:
                out = fn(*args)
            finally:
                rec.native = False
            rec.add((fn, args, {}, None))
            return out
        call.native = name
        return call


def flat(x):
    r"""Tensors and numbers of nested arguments, in order"""
    if isinstance(x, (list, tuple)):
        for v in x:
            yield from flat(v)
    elif isinstance(x, dict):
        for k in sorted(x):
            yield from flat(x[k])
    else:
        yield x


def signature(rec):
    r"""Of each operation: its name, its line, its arguments (number, place of the operation that made it, or address and shape)"""
    made, sig = {}, []
    for n, (func, args, kw, out) in enumerate(rec.ops):
        q = []
        for x in flat([list(args), kw]):
            if isinstance(x, torch.Tensor):
                q.append(made.get(id(x)) or ('state', x.data_ptr(), tuple(x.shape), str(x.dtype)))
            else:
                q.append(('number', repr(x)))
        for j, x in enumerate(flat([out])):
            if isinstance(x, torch.Tensor) and not any(x is a for a in flat([list(args), kw])):
                made[id(x)] = ('made', n, j)
        name = func._schema.name if hasattr(func, '_schema') else 'kernel ' + getattr(func, '__name__', str(func))
        sig.append((name, rec.at[n], q))
    return sig


class Snapshot:
    r"""Everything that is reached from the solver: the containers as they are, and the values of the tensors"""

    def __init__(self, s):
        self.other = {}
        self.t = tensors(s, self.other)
        boxes = {id(x[1]): x[1] for x in list(self.t.values()) + list(self.other.values())}
        self.boxes = [(o, dict(o) if isinstance(o, dict) else list(o) if isinstance(o, list) else None if isinstance(o, tuple) else dict(vars(o)))
                      for o in boxes.values()]
        self.values = [(t, t.clone()) for t in {id(x[3]): x[3] for x in self.t.values()}.values()]

    def restore(self, attributes=True):
        for o, x in self.boxes if attributes else ():
            if x is None:
                continue
            if isinstance(o, list):
                o[:] = x
            else:
                d = o if isinstance(o, dict) else vars(o)
                d.clear()
                d.update(x)
        with versions(t for t, _ in self.values):
            for t, v in self.values:
                t.copy_(v)


@contextlib.contextmanager
def versions(ts):
    r"""Keep the version counters, as a repetition on CUDA does, which Python does not see"""
    with contextlib.ExitStack() as stack:
        for t in list(ts):
            stack.enter_context(_unsafe_preserve_version_counter(t))
        yield


class Watched:
    def __init__(self, owner, phase, graph, rec):
        self.owner, self.phase, self.graph, self.sig = owner, phase, graph, signature(rec)
        self.rec = rec                                         # keeps its tensors: an address is not used again

    def replay(self):
        o, due = self.owner, self.owner.due(self.phase)
        fresh = o.look(self) if due else None
        with versions([x[3] for x in tensors(o.s).values()] if self.phase != 'a2' else []):
            self.graph.replay()
        if due:
            o.compare(self, fresh)


class GuardGraph(tdl._CpuGraph):
    r"""The stand-in of the tests that also looks for faults (module docstring); ``faults``: ``{(kind, phase, text)}``"""

    def __init__(self, solver):
        super().__init__(solver)
        self.faults, self.looks, self._seen, self._held, self.searches = set(), 0, {}, None, defaultdict(int)

    def note(self, kind, text, phase=None):
        self.faults.add((kind, phase or self.phase, text))

    def _execute(self, phase, pool):
        r"""Record a phase, with the copy of the rebound slots; the state stays as the phase leaves it"""
        self.phase = phase
        reads = HostReads(phase, strict=False, everywhere=True)
        rec = Recorder(reads)
        with mock.patch.object(tdl, '_Native', Native), self._natives(rec), mock.patch.object(torch.cuda, 'CUDAGraph'), \
                mock.patch.object(torch.cuda, 'graph', lambda g, pool: rec), Copies(self.note), reads:
            step_graph.StepGraph._capture(self, phase, pool)
        for what, at in reads.found:
            self.note('read', '%s at %s' % (what, at))
        for at in sorted({at for at in rec.at if ' < ' in at}):
            self.note('read', 'bincount of the reproducible index_add on CUDA (set_deterministic) at %s' % at)
        for p in singles(self.s):
            self.note('single', p)
        return rec

    def _capture(self, phase, pool):
        x = Snapshot(self.s)
        rec = self._execute(phase, pool)
        x.restore(attributes=False)                            # as on CUDA: Python has run once, the device has not
        self._held = None
        g = tdl._Graph(rec.ops)
        if phase == 'a2':
            g = tdl._Graph([])
            g.replay = lambda: self.eager(self.s._dev_a2)
        return Watched(self, phase, g, rec)

    def due(self, phase):
        gen = [getattr(c, 'inc_build', 0) for c in self.s.model.contacts] + [self.captures]
        new = self._seen.get(phase) != gen
        self._seen[phase] = gen
        if self.graphs is None:
            return False
        self.searches[phase] += new
        return new and self.searches[phase] <= SEARCHES or self.s.inc % EVERY == 3

    def look(self, w):
        r"""Record the phase again on the state as it is and compare the operations; run it with nothing kept, for the values; each time
        put the state back"""
        s, self.looks = self.s, self.looks + 1
        x, slots = Snapshot(s), set(step_graph._slots(s))
        loose = {k: v for k, v in x.t.items() if k not in slots and k[1] not in getattr(v[1], 'graph_hidden', ())}
        if self._held is not None:
            for k, v in loose.items():
                if k in self._held and self._held[k][3] is not v[3] and self._held[k][3].data_ptr() in self.reads():
                    self.note('moved', v[0])
        self._held = loose
        ts = [t for t, _ in x.values]
        with versions(ts):
            rec = self._execute(w.phase, self.pool)
        other = {}
        tensors(s, other)
        for k, v in other.items():
            o = x.other.get(k)
            if o is not None and (o[3] != v[3] and o[3] == o[3]) and k[1] not in COUNTED:
                self.note('host', v[0])
        self.differ(w, signature(rec), {v[3].data_ptr(): v[0] for v in x.t.values()})
        x.restore()
        with versions(ts):
            for t in ts:
                increment_version(t)
            self._execute(w.phase, self.pool)
        fresh = {k: (v[0], v[3].clone()) for k, v in tensors(s).items()}
        x.restore()
        return fresh

    def reads(self):
        r"""Addresses of the tensors that the graphs take from the state"""
        return {q[1] for g in self.graphs.values() for op in g.sig for q in op[2] if q[0] == 'state'}

    def differ(self, w, new, names):
        old = w.sig
        for a, b in zip(old, new):
            if a[:2] != b[:2]:
                return self.note('order', '%s at %s, recorded: %s at %s' % (b[0], b[1], a[0], a[1]))
            for p, q in zip(a[2], b[2]):
                if p != q:
                    if p[0] == q[0] == 'number':
                        self.note('number', '%s at %s' % b[:2])
                    else:
                        self.note('tensor', '%s at %s: %s' % (b[:2] + (names.get(q[1], ''),)))
        if len(old) != len(new):
            self.note('order', '%d operations, recorded: %d' % (len(new), len(old)))

    def compare(self, w, fresh):
        for k, v in tensors(self.s).items():
            if k in fresh and not _same(v[3], fresh[k][1]):
                self.note('value', v[0], w.phase)


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and bool(((a == b) | (a != a) & (b != b)).all())


def singles(s):
    return {x[0] for x in tensors(s).values() if x[3].is_floating_point() and x[3].dtype != torch.float64}


def result(row, x):
    r"""The end of a guarded run against the device-time mode without recording"""
    H = []
    s = ways.attach(CrashSolver(ways.new(row, 'compiled'), device_time=True))
    y = ways.state(ways.go(s, H), H)
    r = ways.judge([(y, x)])
    if r[0] == 'DIFF':
        H = []
        t = ways.state(ways.go(ways.attach(CrashSolver(ways.new(row, 'torch'), device_time=False)), H), H)
        r = ways.judge([(y, x)], ways.Spread(row, t, ways.disturbed(row, t, 1e-14, 3)[1]))
    return r


def check(row):
    r"""``(status, text, faults)`` of a row: ``refused`` by the device-time mode, ``ERROR``, or ``ran``"""
    try:
        s = ways.attach(CrashSolver(ways.new(row, 'compiled'), device_time=True))
    except (ValueError, NotImplementedError) as e:
        return 'refused', str(e)[:200], []
    g = None
    try:
        for b in s.model.blocks:
            if getattr(b, 'isa', None) in ('avx2', 'avx512', 'base'):
                b.isa = 'scalar'                               # as CUDA: the vector loops of the solids also keep the time steps
        s._to_device_time()
        s._graph = g = GuardGraph(s)
        with mock.patch.object(torch.cuda, 'synchronize'), mock.patch.object(torch.cuda, 'graph_pool_handle'):
            H = []
            ways.go(s, H)
        for p in singles(s):
            g.note('single', p, '-')
        status, text = 'ran', '%d increments, %d repeated, %d looks' % (s.inc, g.replays, g.looks)
        if not g.looks:
            status = 'ERROR'
        r = result(row, ways.state(s, H))
        if r[0] == 'DIFF':
            g.note('result', '%s %s' % (r[1], r[2]), '-')
    except Exception as e:  # noqa: BLE001  (a failure is a result)
        tb = traceback.extract_tb(e.__traceback__)[-1]
        status, text = 'ERROR', '%s at %s:%d: %s' % (type(e).__name__, os.path.basename(tb.filename), tb.lineno, str(e)[:300])
    return status, text, sorted(g.faults) if g else []


def table(files):
    r"""The different faults of all rows, with the number of rows and the first one"""
    rows = {}
    for p in files:
        with open(p) as f:
            for x in map(json.loads, f):
                rows[x['i']] = x
    n, by = defaultdict(int), defaultdict(list)
    for i in sorted(rows):
        x = rows[i]
        n[x['status']] += 1
        if x['status'] == 'ERROR':
            by['ERROR ' + x['text']].append(i)
        for f in x['faults']:
            by[' '.join(f)].append(i)
    print(', '.join('%s: %d rows' % k for k in sorted(n.items())))
    for k in sorted(by, key=lambda k: (k.split()[:2], -len(by[k]))):
        print('%4d rows, first %3d   %s' % (len(by[k]), by[k][0], k))
    return bool(by)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', default=os.path.join(HERE, 'rows.json'))
    ap.add_argument('--row')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--out')
    ap.add_argument('--table', nargs='+')
    a = ap.parse_args()
    if a.table:
        sys.exit(table(a.table))
    warnings.simplefilter('ignore')
    torch.set_num_threads(1)
    if a.row:
        rows = [json.loads(a.row)]
    else:
        with open(a.rows) as f:
            rows = json.load(f)
    bad = 0
    for i, row in list(enumerate(rows))[a.start::a.step]:
        t = time.time()
        status, text, faults = check(row)
        bad += status == 'ERROR' or bool(faults)
        x = dict(i=i, status=status, text=text, faults=faults, s=round(time.time() - t, 1))
        if a.out:
            with open(a.out, 'a') as f:
                f.write(json.dumps(x) + '\n')
        else:
            print(i, status, text, x['s'], *('\n   ' + ' '.join(f) for f in faults), flush=True)
    sys.exit(bad > 0)


if __name__ == '__main__':
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        os.environ['CP_MATRIX_DIR'] = tmp
        main()
