r"""Which features run in which ways, and whether the results agree.

    python matrix.py singles  --out DIR [--jobs 30]    every level alone, all ways          -> DIR/singles.jsonl
    python matrix.py cover    --out DIR                rows that cover all pairs            -> DIR/rows.json
    python matrix.py run      --out DIR [--rows FILE] [--sens] [--part i/n]                 -> DIR/results.jsonl
    python matrix.py pick     --out DIR                few fast rows with every level       -> DIR/rows_test.json (tests/test_matrix.py)
    python matrix.py cover|pick --out DIR --rows FILE  keep the rows of FILE and add those that a new level needs, at the end
    python matrix.py shrink   --out DIR                smallest rows of every difference    -> DIR/shrunk.jsonl
    python matrix.py report   --out DIR                what differs, what is not covered

``cover`` makes a pairwise covering design: every pair of levels of two factors occurs together in every way that runs both of them
alone. The rows are found greedily with a fixed seed. ``run`` starts one process per row and group of ways, so that a crash or a
hang concerns one row only.
"""
import argparse
import collections
import itertools
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch  # noqa: E402
import models as M  # noqa: E402

GOOD = ('ok', 'bit', 'round', 'chaos')
WAYS = ('torch', 'compiled', 'device', 'recorded', 'batch-torch', 'batch-compiled', 'batch-device', 'restart-torch', 'restart-compiled',
        'restart-device', 'dist2-torch', 'dist2-compiled', 'dist2-device', 'dist2-restart', 'dist3-torch', 'dist3-compiled', 'dist3-device')
#: the check of the code (:data:`inventory.WAYS`) that decides about a way
CHECK = {'device': 'device', 'recorded': 'device', 'restart-device': 'device', 'batch-torch': 'batch', 'batch-compiled': 'batch',
         'batch-device': 'batch-device', 'dist2-torch': 'dist', 'dist2-compiled': 'dist', 'dist3-torch': 'dist', 'dist3-compiled': 'dist',
         'dist2-device': 'dist-device', 'dist2-restart': 'dist-device', 'dist3-device': 'dist-device'}
BASE = {'shell': 'shell4', 'mat': 'j2'}


def single(f, v):
    r"""The smallest row with level ``v`` of factor ``f``"""
    r = dict(BASE)
    r[f] = v
    if f == 'solid':
        r['smat'] = 'foam' if v == 'hex-axes' else 'j2'
    if f == 'smat':
        r['solid'] = 'hex'
    if v == 'pretension-solid':
        r.update(solid='hex', smat='j2')
    if v == 'pretension-line':
        r['line'] = 'beam'
    if v in ('gate-contact', 'mass-scaling-contact'):
        r['contact'] = 'type7'
    if v == 'dt-damaged':
        r['mat'] = 'hashin'
    return r


def levels():
    return [(f, v) for f, vs in M.FACTORS.items() for v in vs if v is not None]


def key(r):
    return json.dumps({f: r[f] for f in M.FACTORS if r.get(f)})


def pick(rows, wall, end=0.3, keep=()):
    r"""Few of ``rows`` that hold every level at least once, shortened to ``end`` of the time (the rows of tests/test_matrix.py)

    Greedy: the most new levels per second of run time (``wall``: seconds of each row, :func:`key`); rows without a time are left out.
    ``keep``: rows chosen before; only those for the levels that they do not hold are added, at the end."""
    rows = [r for r in rows if key(r) in wall]
    todo, out = set(levels()) - {q for r in keep for q in r.items()}, []
    while todo:
        best = max(rows, key=lambda r: len(todo & set(r.items())) / (20. + wall[key(r)]))
        if not todo & set(best.items()):
            break
        out.append(dict(best, end=end))
        todo -= set(best.items())
    return list(keep) + out if keep else out + [dict(r, end=end) for r in free_rows()[-3:]]


def free_rows():
    r"""Rows without supports for the closed forms: every level of the factors that act between the parts, then all of them together

    Not ``kjoint`` and ``rigid-moved`` (they have supports), nor ``tied-rupture``: at the release the secondary nodes get back their mass,
    which moves with the tie and not with the mean of the main nodes, so the momentum jumps (2e-5 here)."""
    out = [dict(BASE, free=1)]
    for f in ('shell', 'solid', 'line', 'joint', 'kin', 'contact', 'dt', 'delete'):
        out += [dict(single(f, v), free=1) for v in M.FACTORS[f] if v and v not in ('kjoint', 'rigid-moved', 'tied-rupture')]
    out.append(dict(single('load', 'gravity'), free=1))
    j = ('fasteners', 'tie-rupture', 'cohesive-contact')
    c, s = ('type7', 'type11', 'type24', 'type25'), ('qeph', 'shell3', 'shell4', 'shell4-ithick')
    for i, l in enumerate(('truss', 'beam', 'fibre', 'spring4', 'spring13', 'beam-plastic')):
        out.append(dict(shell=s[i % 4], mat='j2', solid=('hex', 'tet4', 'penta6')[i % 3], smat='j2', line=l, joint=j[i % 3], kin='tied',
                        contact=c[i % 4], dt=(None, 'nodal', 'mass-scaling')[i % 3], delete=(None, 'eps_max')[i % 2], free=1))
    return out


def call(row, group, ref, ways=None, limit=1800):
    cmd = [sys.executable, os.path.join(HERE, 'ways.py'), '--row', json.dumps(row), '--group', group, '--ref', ref]
    p = subprocess.Popen(cmd + (['--ways', ','.join(ways)] if ways else []), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         env=dict(os.environ, OMP_NUM_THREADS='1'))
    try:
        o, e = p.communicate(timeout=limit)
    except subprocess.TimeoutExpired:
        p.kill()
        p.communicate()
        return {group: ['ERROR', 'no end after %d s' % limit, {}]}
    x = [q for q in o.splitlines() if q.startswith('RESULT ')]
    return json.loads(x[-1][7:]) if x else {group: ['ERROR', 'exit code %s: %s' % (p.returncode, e[-400:]), {}]}


def run(rows, out, jobs, sens=False, groups=('one', 'dist2', 'dist3')):
    r"""Run the rows and append one line per row and group to ``out``"""
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp, open(out, 'a') as f:
        for g, n in ((g, max(1, jobs // max(1, int(g[4:] or 1) if g.startswith('dist') else 1))) for g in groups + (('sens',) if sens else ())):
            def job(i):
                t = time.time()
                x = call(rows[i], g, os.path.join(tmp, str(i)))
                f.write(json.dumps(dict(row=rows[i], group=g, wall=round(time.time() - t, 1), result=x)) + '\n')
                f.flush()
            with ThreadPoolExecutor(n) as ex:
                list(ex.map(job, range(len(rows))))
            print('%s: %d rows, %.0f s' % (g, len(rows), time.time() - t0), flush=True)


def read(path):
    return [json.loads(q) for q in open(path)] if os.path.exists(path) else []


def support():
    r"""``{(factor, level): set of ways that run it alone}``, from the checks of the code (:func:`inventory.reasons`)"""
    import inventory
    out = {}
    for f, v in levels():
        no = inventory.reasons(single(f, v))
        out[f, v] = {w for w in WAYS if not no.get(CHECK.get(w, ''), '')}
    return out


def cover(sup, refused=(), seed=1, keep=()):
    r"""Rows that hold every feasible pair of levels in every way that supports both (``refused``: pairs known to be refused);
    ``keep``: rows that exist, first in the result, so that only the pairs that they do not hold need others"""
    rng = random.Random(seed)
    F = [f for f in M.FACTORS]
    bad = {frozenset(map(tuple, p[:2])) for p in refused}
    todo = {}
    for a, b in itertools.combinations(levels(), 2):
        if a[0] == b[0] or frozenset((a, b)) in bad:
            continue
        r = {**single(*a), **single(*b), a[0]: a[1], b[0]: b[1]}
        w = sup[a] & sup[b]
        if w and not M.needs(r):
            todo[frozenset((a, b))] = set(w)
    rows = []

    def add(r, ways):
        rows.append(r)
        for c in itertools.combinations([(f, v) for f, v in r.items() if f in M.FACTORS and v], 2):
            c = frozenset(c)
            if c in todo:
                todo[c] -= ways
                if not todo[c]:
                    del todo[c]
    for r in keep:
        add(r, set.intersection(*[sup[f, v] for f, v in r.items() if f in M.FACTORS and v]))
    while todo:
        best = None
        for _ in range(12):
            p = max(rng.sample(sorted(todo, key=sorted), min(20, len(todo))), key=lambda q: len(todo[q]))
            a, b = sorted(p)
            r = {**single(*a), **single(*b), a[0]: a[1], b[0]: b[1]}
            fixed = set(r)
            ways = set.intersection(*[sup[f, v] for f, v in r.items()])
            if not ways & todo[p]:                             # a level that single() added is not supported
                r = {k: v for k, v in r.items()}
            for f in rng.sample(F, len(F)):
                if f in fixed:
                    continue
                opts = []
                for v in M.FACTORS[f]:
                    if v is None:
                        opts.append((0., rng.random(), None, ways))
                        continue
                    q = {**r, f: v}
                    if f in ('solid', 'smat') and not (r.get('solid') or r.get('smat')):
                        q['smat' if f == 'solid' else 'solid'] = 'foam' if v == 'hex-axes' else 'j2' if f == 'solid' else 'hex'
                    if M.needs(q) or any(frozenset(((f, v), (k, x))) in bad for k, x in r.items()):
                        continue
                    w = ways & sup[f, v]
                    if not w & todo[p]:
                        continue
                    old = sum(len(todo.get(frozenset(c), set()) & ways) - len(todo.get(frozenset(c), set()) & w)
                              for c in itertools.combinations([(k, x) for k, x in r.items()], 2))
                    gain = sum(len(todo.get(frozenset(((f, v), (k, x))), set()) & w) for k, x in r.items())
                    opts.append((gain - old, rng.random(), v, w))
                g, _, v, w = max(opts, key=lambda o: o[:2])
                if v is not None:
                    r[f], ways = v, w
                    if f == 'solid' and not r.get('smat'):
                        r['smat'] = 'foam' if v == 'hex-axes' else 'j2'
                    if f == 'smat' and not r.get('solid'):
                        r['solid'] = 'hex'
            got = sum(len(todo.get(frozenset(c), set()) & ways) for c in itertools.combinations(list(r.items()), 2))
            if not M.needs(r) and (best is None or got > best[0]):
                best = (got, r, ways)
        if best is None or best[0] == 0:                       # no row holds the pair with a supported way
            todo.pop(p)
            continue
        add({f: best[1][f] for f in F if best[1].get(f)}, best[2])
    return rows


def close(results, sup):
    r"""``(refused pairs with their reason, rows for the others)`` of the pairs that ``results`` does not hold in every way that runs both

    A row is refused as a whole, so the pairs of a refused row are missing. Each missing pair is built alone and its solver is made."""
    from crashproof.explicit.solver import CrashSolver
    done = collections.defaultdict(set)
    for q in results:
        good = {w for w, x in q['result'].items() if x[0] in GOOD}
        for c in itertools.combinations([(f, v) for f, v in q['row'].items() if f in M.FACTORS], 2):
            done[frozenset(c)] |= good
    refused, rows = [], []
    for a, b in itertools.combinations(levels(), 2):
        r = {**single(*a), **single(*b), a[0]: a[1], b[0]: b[1]}
        if a[0] == b[0] or M.needs(r) or not (sup[a] & sup[b]) - done[frozenset((a, b))]:
            continue
        try:
            CrashSolver(M.build(r))
            rows.append(r)
        except (ValueError, NotImplementedError) as e:
            refused.append([a, b, str(e)])
    return refused, rows


def _refused(p):
    r"""``[a, b, reason]`` if the solver of the pair of levels ``p`` is refused, else ``None``"""
    from crashproof.explicit.solver import CrashSolver
    warnings.simplefilter('ignore')
    torch.set_default_dtype(torch.float64)
    a, b = p
    try:
        CrashSolver(M.build({**single(*a), **single(*b), a[0]: a[1], b[0]: b[1]}))
    except (ValueError, NotImplementedError) as e:
        return [a, b, str(e)]


def refused_pairs(jobs):
    r"""Pairs of levels that no way runs, with the reason: their solver is made, without an increment"""
    from multiprocessing import get_context
    ps = [(a, b) for a, b in itertools.combinations(levels(), 2)
          if a[0] != b[0] and not M.needs({**single(*a), **single(*b), a[0]: a[1], b[0]: b[1]})]
    torch.set_num_threads(1)
    with get_context('spawn').Pool(jobs) as pool:
        return [x for x in pool.imap(_refused, ps, 8) if x]


def shrink(row, way, limit=40):
    r"""Leave out levels of ``row`` as long as ``way`` still differs in the same manner"""
    group = way.split('-')[0] if way.startswith('dist') else 'one'
    n = [0]

    def result(r):
        n[0] += 1
        with tempfile.TemporaryDirectory() as tmp:
            x = call(r, 'one', tmp, [way] if group == 'one' else ['torch'])
            if group != 'one' and x.get('compiled', [''])[0] != 'refused':
                x = {**x, **call(r, group, tmp, [way])}
            return x.get(way, x.get(group, ['?', '', {}]))
    first = result(row)
    if first[0] in GOOD + ('refused',):
        return row, first, n[0]
    kind = lambda x: (x[0], x[1].split(':')[0] if x[0] == 'ERROR' else '')
    again = True
    while again and n[0] < limit:
        again = False
        for f in [f for f in reversed(M.FACTORS) if row.get(f) and f != 'shell']:
            q = {k: v for k, v in row.items() if k != f and not (f in ('solid', 'smat') and k in ('solid', 'smat'))}
            q.setdefault('mat', 'j2')
            if q == row or M.needs(q):
                continue
            x = result(q)
            if kind(x) == kind(first):
                row, first, again = q, x, True
    return row, first, n[0]


def summary(results):
    c = collections.Counter()
    bad = []
    for q in results:
        for w, x in q['result'].items():
            if q['group'] == 'sens':
                continue
            c[w, x[0]] += 1
            if x[0] in ('DIFF', 'ERROR'):
                bad.append((w, x, q['row']))
    return c, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('do', choices=('singles', 'free', 'pairs', 'cover', 'close', 'run', 'pick', 'shrink', 'report'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--rows')
    ap.add_argument('--jobs', type=int, default=30)
    ap.add_argument('--sens', action='store_true')
    ap.add_argument('--part', default='0/1')
    a = ap.parse_args()
    f = lambda n: os.path.join(a.out, n)
    i, n = map(int, a.part.split('/'))
    if a.do == 'singles':
        rows = [json.loads(k) for k in dict.fromkeys(key(single(*q)) for q in levels())]
        run(rows[i::n], f('singles.jsonl'), a.jobs, a.sens)
    elif a.do == 'free':
        run(free_rows()[i::n], f('free.jsonl'), a.jobs)
        worst = collections.defaultdict(list)
        for q in read(f('free.jsonl')):
            for w, x in q['result'].items():
                for k in ('P', 'X', 'W'):
                    if x[2].get(k) is not None:
                        worst[w, k].append((x[2][k], key(q['row'])))
        for w, k in worst:
            print('%-18s %s %.1e of %d rows: %s' % (w, k, *max(worst[w, k])[:1], len(worst[w, k]), max(worst[w, k])[1]))
    elif a.do == 'pairs':
        x = refused_pairs(a.jobs)
        with open(f('refused_pairs.json'), 'w') as o:
            o.write('[\n' + ',\n'.join(json.dumps(r) for r in x) + '\n]\n')
        print('%d pairs refused' % len(x))
    elif a.do == 'cover':
        ref = json.load(open(f('refused_pairs.json'))) if os.path.exists(f('refused_pairs.json')) else ()
        rows = cover(support(), ref, keep=json.load(open(a.rows)) if a.rows else ())
        with open(f('rows.json'), 'w') as o:
            o.write('[\n' + ',\n'.join(json.dumps(r) for r in rows) + '\n]\n')
        print('%d rows' % len(rows))
    elif a.do == 'pick':
        wall = {}
        for q in read(f('results.jsonl')):
            if q['group'] in ('one', 'dist2') and q['row'].get('end') is None:
                wall.setdefault(key(q['row']), {})[q['group']] = q['wall'] if q['wall'] < 400. else float('inf')
        rows = pick(json.load(open(f('rows.json'))), {k: sum(v.values()) for k, v in wall.items() if len(v) == 2 and sum(v.values()) < 400.},
                    keep=json.load(open(a.rows)) if a.rows else ())
        with open(f('rows_test.json'), 'w') as o:
            o.write('[\n' + ',\n'.join(json.dumps(r) for r in rows) + '\n]\n')
        print('%d rows' % len(rows))
    elif a.do == 'close':
        ref, rows = close(read(f('results.jsonl')), support())
        with open(f('rows_missing.json'), 'w') as o:
            o.write('[\n' + ',\n'.join(json.dumps(r) for r in rows) + '\n]\n')
        print('%d pairs refused, %d rows for the others' % (len(ref), len(rows)))
    elif a.do == 'run':
        run(json.load(open(a.rows or f('rows.json')))[i::n], f('results.jsonl'), a.jobs, a.sens)
    elif a.do == 'shrink':
        seen, todo = set(), []
        for w, x, r in summary(read(f('results.jsonl')) or read(f('singles.jsonl')))[1]:
            todo.append((w, x, r))
        todo = [q for q in todo if q[0] not in ('one', 'dist2', 'dist3')]

        def job(q):
            r, x, k = shrink(q[2], q[0])
            with open(f('shrunk.jsonl'), 'a') as o:
                o.write(json.dumps(dict(way=q[0], row=r, result=x, runs=k)) + '\n')
        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(job, todo))
    if a.do in ('singles', 'run', 'report'):
        c, bad = summary(read(f('singles.jsonl' if a.do == 'singles' else 'results.jsonl')))
        for w in dict.fromkeys(k[0] for k in c):
            print('%-18s %s' % (w, '  '.join('%s %d' % (s, c[w, s]) for s in GOOD + ('refused', 'DIFF', 'ERROR') if c[w, s])))
        for w, x, r in bad:
            print('%s %s %s %s\n    %s' % (x[0], w, x[1][:330], x[2], key({k: v for k, v in r.items()})))


if __name__ == '__main__':
    main()
