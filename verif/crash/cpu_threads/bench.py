r"""Time of the parts of an increment of crashproof on 1 to 8 threads, and of Abaqus/Explicit on the same models

    python bench.py prepare FOLDER --cases CASE ...                         decks and restart files at START of the end time
    python bench.py abaqus FOLDER --cases CASE ... [--threads 8 1]          the same for Abaqus: a job that ends at START, one for each number of domains
    python bench.py run FOLDER OUT.jsonl [--cases ...] [--threads 1 2 4 8] [--repeat 3] [--tag before] [--codes crashproof abaqus]
    python bench.py table OUT.jsonl                                         smallest of the repeats

All runs of a case start from the same restart file and time the same increments. One run at a time; each thread is pinned to its own core of
one socket, the quietest ones just before the run, its memory bound to that socket (``--spread``: where the system puts it), and the work of others on these cores is recorded (``others``; on the second hardware thread, too).
Abaqus restarts from its own job at START as well and runs LENGTH further, double precision, one domain per processor; the clock covers the
last three quarters. ``--domains 8`` with one thread restarts the job with eight domains on one processor (the long job need not run on one).
``passive`` runs let the threads sleep at a barrier: their processor time is then their work, and its largest over its mean the imbalance.
The parts are timed around the calls of the solver from Python; ``rest`` is what remains of the increment.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
START, COUNT = .7, dict(crush30=300, crush150=80, sheet30=120, sheet150=30, parts30=300)
sys.path[:0] = [HERE, ROOT]


def other(name):
    r"""A module of ``verif/crash/cpu_abaqus`` by its path: both folders have a ``bench.py`` and a ``decks.py``"""
    import importlib.util
    spec = importlib.util.spec_from_file_location('cpu_abaqus_' + name, os.path.join(os.path.dirname(HERE), 'cpu_abaqus', name + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def solver(deck):
    import warnings
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.fused_tied import fuse_ties
    from crashproof.explicit.solver import CrashSolver
    warnings.simplefilter('ignore')
    m = model_from_abaqus(deck)
    fuse_model(m)
    fuse_ties(m)
    fuse_contacts(m)
    for c in m.contacts:                        # as run_drop.py: search when the nodes have moved
        c.rebuild_every, c.margin_user = 0, 2.
    return CrashSolver(m)


def busy_threads():
    r"""Processor time of each thread of this process, s"""
    q = {}
    for t in os.listdir('/proc/self/task'):
        with open('/proc/self/task/%s/schedstat' % t) as f:
            q[int(t)] = 1e-9 * int(f.read().split()[0])
    return q


def pin(cores):
    r"""Thread k of the OpenMP team on core k: the threads of the team are the main one and, in their order, those that have worked"""
    import torch
    a = busy_threads()
    x = torch.rand(4000000)
    for _ in range(30):
        x.mul_(1.0000001)
    b = busy_threads()
    team = sorted(b, key=lambda t: b[t] - a.get(t, 0.), reverse=True)[:len(cores)]
    for t, c in zip(sorted(team), cores):
        os.sched_setaffinity(t, {c})
    return sorted(team)


class Clock:
    r"""Wall time and processor time by thread of the calls of the solver"""

    def __init__(self, s, team, threads=False):
        self.t, self.cpu, self.team, self.threads, self.n, self.hw = {}, {}, team, threads, {}, {}
        if threads:
            import counters
            self.counters = counters.Counters(team)
        m, ck = s.model, s._compiled_loops()
        self.wrap(s, 'next_dt', 'time step')
        for k in ('start', 'move', 'accelerations', 'overwrite', 'sums') if ck is not None else ():
            self.wrap(ck, k, 'nodes ' + k)
        for objects, names, key in ((m.blocks, ['forces'], 'shells'), (m.contacts, ['forces'], 'contact'), (m.walls, ['update_velocity', 'update_acceleration', 'after_kinematics'], 'walls'),
                                    (m.rigid, ['update_velocity', 'update_acceleration', 'reactions'], 'ties')):
            for o in objects:
                for k in names:
                    if hasattr(o, k):
                        self.wrap(o, k, key)
        for c in m.contacts:                                # parts of the contact, named after its class
            for k in ('_rebuild', '_broad_fused', '_broad', '_build_gather', '_make_lists', '_increment_near', '_step_near', '_need_rebuild', '_update_deleted', '_follow_increment'):
                if hasattr(c, k):
                    self.wrap(c, k, '  %s.%s' % (type(c).__name__.replace('Fused', ''), k))

    def wrap(self, o, name, key):
        f = getattr(o, name)

        def g(*a, **k):
            c = busy_threads() if self.threads else None
            h = self.counters.read() if self.threads else None
            t = time.perf_counter()
            r = f(*a, **k)
            self.t[key] = self.t.get(key, 0.) + time.perf_counter() - t
            self.n[key] = self.n.get(key, 0) + 1
            if c is not None:
                e, z = busy_threads(), self.counters.read()
                old = self.hw.setdefault(key, {})
                for i, v in z.items():
                    old[i] = [p + y - x for p, x, y in zip(old.get(i, [0] * len(v)), h[i], v)]
                q = self.cpu.setdefault(key, [0.] * len(self.team))
                for i, j in enumerate(self.team):
                    q[i] += e[j] - c[j]
            return r
        setattr(o, name, g)


def one(folder, case, cores, passive):
    import torch
    torch.set_num_threads(len(cores))
    s = solver(os.path.join(folder, case + '.inp'))
    from crashproof.explicit.restart import load_restart
    load_restart(s, os.path.join(folder, case + '.pt'))
    team = pin(cores)
    for _ in range(12):
        s.step()
    c = Clock(s, team, passive)
    n = COUNT[case]
    x, t = s.t, time.perf_counter()
    for _ in range(n):
        s.step()
    sec = time.perf_counter() - t
    parts = {k: 1e3 * v / n for k, v in c.t.items()}
    parts['rest'] = 1e3 * sec / n - sum(v for k, v in parts.items() if k[0] != ' ')
    active = [int(sum((p.hseg >= 0).sum() if hasattr(p, 'hseg') and p.hseg is not None else 0 for p in getattr(q, 'passes', []))) for q in s.model.contacts]
    pages = {}
    with open('/proc/self/numa_maps') as f:
        for ln in f:
            for k, v in re.findall(r'(N\d)=(\d+)', ln):
                if 'anon' in ln:
                    pages[k] = pages.get(k, 0) + int(v)
    import hashlib
    from counters import summary
    hw = {k: summary({i: [0] * len(v) for i, v in q.items()}, q) for k, q in c.hw.items()}
    h = hashlib.sha256()
    for q in (s.u, s.v, s.a, s.th, s.w):
        h.update(q.contiguous().numpy().tobytes())
    return dict(ms=1e3 * sec / n, n=n, dt=(s.t - x) / n, parts=parts, cpu={k: [1e3 * i / n for i in v] for k, v in c.cpu.items()}, calls={k: v / n for k, v in c.n.items()},
                active=active, hw=hw, pages=pages, bits=h.hexdigest()[:16], energy={k: float(s.E[k]) for k in ('ALLIE', 'ALLKE', 'ALLCT', 'ALLWK')})


def prepare(folder, cases):
    import torch
    import models
    from crashproof.explicit.restart import save_restart
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 8)))
    for case in cases:
        t0 = time.time()
        s = solver(models.write(folder, case))
        print(case, 'set-up %.0f s' % (time.time() - t0), [type(q).__name__ for q in (*s.model.blocks[:2], *s.model.contacts, *s.model.rigid[:2])], len(s.model.blocks), len(s.model.rigid), flush=True)
        while s.t < START * models.END[case]:
            s.step()
            if s.inc % 500 == 0:
                print(s.inc, '%.4g' % s.t, {k: '%.4g' % s.E[k] for k in ('ALLIE', 'ALLKE', 'ALLHG', 'ALLCT', 'ALLWK')}, '%.0f s' % (time.time() - t0), flush=True)
        save_restart(s, os.path.join(folder, case + '.pt'))
        print(case, s.inc, '%.4g' % s.t, '%.0f s' % (time.time() - t0), flush=True)


def node(c):
    r"""Number of the memory node of the processor ``c``"""
    return next(q[4:] for q in os.listdir('/sys/devices/system/cpu/cpu%d' % c) if re.fullmatch(r'node\d+', q))


LENGTH = dict(crush30=.06, crush150=.06, parts30=.06, sheet30=.09, sheet150=.09)
MARK = '*OUTPUT, HISTORY'


def prepare_abaqus(folder, case, domains):
    r"""Run Abaqus to START with a restart file at its end, and write the deck that goes on from there"""
    import models
    name, T = '%s_abq%d' % (case, domains), START * models.END[case]
    text = models.CASES[case](T)
    if os.path.exists(os.path.join(folder, name + '.abq')):
        return
    with open(os.path.join(folder, name + '.inp'), 'w') as f:
        f.write(text.replace(MARK, '*RESTART, WRITE, NUMBER INTERVAL=1\n' + MARK))
    with open(os.path.join(folder, case + '_go_on.inp'), 'w') as f:
        f.write('\n'.join(['*HEADING', 'goes on', '*RESTART, READ, STEP=1', '*STEP, NAME=STEP2, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', %g' % LENGTH[case],
                           '*BULK VISCOSITY', '0.06, 1.2', '*END STEP']) + '\n')
    env = {k: v for k, v in os.environ.items() if not k.startswith(('LD_LIB', 'KMP', 'OMP', 'PYTHON'))}
    r = subprocess.run(['bash', '-c', other('bench').MODULES + 'exec abaqus job=%s cpus=%d domains=%d parallel=domain double=both interactive' % (name, domains, domains)],
                       cwd=folder, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    if 'COMPLETED' not in r.stdout:
        raise RuntimeError(r.stdout[-2000:])


def run(a):
    import models
    B = other('bench')
    for rep in range(a.repeat):
        for case in a.cases:
            for k in a.threads:
                for code in a.codes:
                    cores = B.quiet(k, .5)
                    cores = [c for _, c in cores]
                    socket = [] if a.spread else ['numactl', '--membind=' + node(cores[0])]
                    watch = B.Others(cores)
                    if code == 'abaqus':
                        q = B.abaqus(os.path.join(a.folder, case + '_go_on.inp'), k, ','.join(map(str, cores)), True, LENGTH[case], start=.25, prefix=' '.join(socket),
                                     old=os.path.abspath(os.path.join(a.folder, '%s_abq%d' % (case, a.domains or k))))
                    else:
                        env = dict(os.environ, PYTHONPATH=ROOT, OMP_NUM_THREADS=str(k), KMP_AFFINITY='none', OMP_WAIT_POLICY='passive' if a.passive else 'active')
                        if a.passive:
                            env['GOMP_SPINCOUNT'] = '0'
                        else:
                            env.pop('OMP_WAIT_POLICY')                    # as users run it
                        r = subprocess.run(socket + [sys.executable, os.path.abspath(__file__), 'one', a.folder, case, ','.join(map(str, cores)), str(int(a.passive))], env=env,
                                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
                        if r.returncode:
                            raise RuntimeError(r.stderr[-3000:])
                        q = json.loads(r.stdout.split('RESULT ')[1])
                    q = dict(case=case, code=code + ('/%d domains' % a.domains if a.domains else ''), threads=k, rep=rep, tag=a.tag, passive=a.passive, spread=a.spread, others=watch.end(), load=B.load(), **q)
                    with open(a.out, 'a') as f:
                        f.write(json.dumps(q) + '\n')
                    print('%-9s %-10s %d %8.3f ms, others %s, load %.1f %s' % (case, code, k, q['ms'], q['others'], q['load'], q.get('bits', '')), flush=True)


def table(path):
    with open(path) as f:
        Q = [json.loads(ln) for ln in f]
    best = {}
    for q in Q:
        key = q['case'], q['tag'] + (' passive' if q['passive'] else '') + (' spread' if q.get('spread') else ''), q['code']
        b = best.setdefault(key, {}).setdefault(q['threads'], {'ms': [], 'parts': {}})
        b['ms'].append(q['ms'])
        for k, v in q.get('parts', {}).items():
            b['parts'][k] = min(v, b['parts'].get(k, 1e9))
    for key, b in best.items():
        T = sorted(b)
        print('\n%s %s %s' % key)
        print('%-34s' % 'threads' + ''.join('%9d' % k for k in T) + '    gain')
        rows = [('all', {k: min(b[k]['ms']) for k in T}), ('  (largest repeat)', {k: max(b[k]['ms']) for k in T})] + [(p, {k: b[k]['parts'].get(p, 0.) for k in T}) for p in b[T[-1]]['parts']]
        for name, v in rows:
            print('%-34s' % name + ''.join('%9.3f' % v[k] for k in T) + ('%8.2f' % (v[T[0]] / v[T[-1]]) if v[T[-1]] else ''))


if __name__ == '__main__':
    if sys.argv[1:2] == ['one']:
        print('RESULT ' + json.dumps(one(sys.argv[2], sys.argv[3], [int(c) for c in sys.argv[4].split(',')], sys.argv[5] == '1')))
        sys.exit()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=['prepare', 'abaqus', 'run', 'table'])
    p.add_argument('folder', help='folder of decks and restart files; table: the file of the results')
    p.add_argument('out', nargs='?')
    p.add_argument('--cases', nargs='+', default=list(COUNT))
    p.add_argument('--threads', nargs='+', type=int, default=[1, 2, 4, 8])
    p.add_argument('--repeat', type=int, default=3)
    p.add_argument('--tag', default='')
    p.add_argument('--codes', nargs='+', default=['crashproof'])
    p.add_argument('--domains', type=int, help='domains of the job from which Abaqus restarts; default: the number of threads')
    p.add_argument('--passive', action='store_true', help='threads that sleep at a barrier, and their processor time')
    p.add_argument('--spread', action='store_true', help='do not bind the memory to the socket')
    a = p.parse_args()
    if a.what == 'prepare':
        prepare(a.folder, a.cases)
    elif a.what == 'abaqus':
        for case in a.cases:
            for k in a.threads:
                prepare_abaqus(a.folder, case, k)
    elif a.what == 'run':
        run(a)
    else:
        table(a.folder)
