r"""Time per increment of crashproof and of Abaqus/Explicit on the same cores of one node

    python bench.py OUT.jsonl [--cases ...] [--threads 1 2 4 8] [--repeat 3] [--cores auto | 17,19,...] [--codes abaqus-single abaqus-double crashproof]
                    [--root before=FOLDER after=FOLDER] [--deck f28=PATH] [--restart f28=PATH]
    python bench.py OUT.jsonl --codes crashproof --bound                (with the closer bound of the time step; or the codes crashproof-element, -standard, -global beside the others)
    python bench.py --table OUT.jsonl

Runs one process at a time, pinned with ``taskset`` to one hardware thread per core of one socket: the quietest ones just before the run, or the first
``threads`` of ``--cores``. What other processes did meanwhile on these threads and on the second threads of the same cores is recorded with the time (``others``). Each repetition goes through all codes before the next one, so that all of them see the same load of the node.
Both codes are timed over the same interval of model time, the last third of the run, after the first yield or contact. The clock of Abaqus is the
moment at which a line of increments appears in its status file (written at once, about 20 per run), which leaves out its start and its preprocessor.
``--root`` compares several source trees of crashproof. A deck given with ``--deck`` runs to ``--until``.

One line of JSON per measurement: case, code, threads, ms per increment, increments, mean increment, load of the node before and after, ``others``.
"""
import argparse
import glob
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
END = dict(s4_el=.3, s4_pl=.45, s4r_el=.3, s4r_pl=.45, hex_el=.15, hex_pl=.24, tet_pl=.15, tet10_pl=.12, contact=.36, ties=.45, small=3., hashin=.45)
MODULES = '. /etc/profile.d/modules.sh; module load abaqus/2021hf9; '


def load():
    with open('/proc/loadavg') as f:
        return float(f.read().split()[0])


def idle(seconds=1.):
    r"""Busy part of each processor"""
    def read():
        with open('/proc/stat') as f:
            q = [ln.split() for ln in f if re.match(r'cpu\d', ln)]
        return {int(c[0][3:]): (sum(map(int, c[1:9])), int(c[4]) + int(c[5])) for c in q}
    a = read()
    time.sleep(seconds)
    b = read()
    return {c: 1. - (b[c][1] - a[c][1]) / max(1, b[c][0] - a[c][0]) for c in a}


def ticks():
    r"""Busy and whole time of each processor, s"""
    hz = os.sysconf('SC_CLK_TCK')
    with open('/proc/stat') as f:
        q = [ln.split() for ln in f if re.match(r'cpu\d', ln)]
    return {int(c[0][3:]): ((sum(map(int, c[1:9])) - int(c[4]) - int(c[5])) / hz, sum(map(int, c[1:9])) / hz) for c in q}


def core(c):
    r"""The hardware threads of the core of processor ``c``"""
    with open('/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list' % c) as f:
        return [int(q) for q in re.split('[,-]', f.read().strip())]


def quiet(k, seconds=2.):
    r"""One hardware thread of each of ``k`` cores of one socket, those where both threads were least busy; the socket with the least work on them"""
    use, sockets = idle(seconds), {}
    for c in use:
        if core(c)[0] == c:
            with open('/sys/devices/system/cpu/cpu%d/topology/physical_package_id' % c) as f:
                sockets.setdefault(f.read(), []).append((round(max(use[j] for j in core(c)), 1), c))
    return min((sorted(q)[:k] for q in sockets.values() if len(q) >= k), key=lambda q: sum(x[0] for x in q))


class Others:
    r"""Work of other processes on the cores of a run: on its own hardware threads and on their second ones, processors' worth per core"""

    def __init__(self, cores):
        self.c, self.a, self.own = [int(c) for c in cores], ticks(), self.children()

    @staticmethod
    def children():
        q = resource.getrusage(resource.RUSAGE_CHILDREN)
        return q.ru_utime + q.ru_stime

    def end(self):
        b, used = ticks(), self.children() - self.own
        wall = max(b[c][1] - self.a[c][1] for c in self.c)
        same = sum(b[c][0] - self.a[c][0] for c in self.c) - used
        second = sum(b[j][0] - self.a[j][0] for c in self.c for j in core(c) if j != c)
        return [round(max(0., q) / wall / len(self.c), 3) for q in (same, second)]


def abaqus(deck, threads, cores, double, T, start=.66, prefix='', old=None):
    r"""One run; the clock covers the increments from ``start`` times ``T`` on; ``prefix``: command in front, as ``numactl``;
    ``old``: path of a finished job, without ending, from which the deck restarts"""
    work = tempfile.mkdtemp(prefix='abq_')
    shutil.copy(deck, os.path.join(work, 'job.inp'))
    for q in glob.glob(old + '.*') if old else ():
        os.symlink(q, os.path.join(work, 'old' + os.path.splitext(q)[1]))
    env = {k: v for k, v in os.environ.items() if not k.startswith(('LD_LIB', 'KMP', 'OMP', 'PYTHON'))}
    cmd = MODULES + 'exec %s taskset -c %s abaqus job=job %s cpus=%d %s interactive' % (prefix, cores, 'oldjob=old' if old else '', threads, 'double=both' if double else '')
    p = subprocess.Popen(['bash', '-c', cmd], cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    seen, text = [], ''
    while p.poll() is None:
        time.sleep(.003)
        if os.path.exists(os.path.join(work, 'job.sta')):
            with open(os.path.join(work, 'job.sta'), errors='replace') as f:
                text = f.read()
            now = time.perf_counter()
            for ln in re.findall(r'^ +\d+ +\d\.\d+E.*(?=\n)', text, re.M)[len(seen):]:
                seen.append((now, int(ln.split()[0]), float(ln.split()[1])))
    if 'COMPLETED SUCCESSFULLY' not in text:
        print(p.stdout.read().decode()[-2000:], text[-1000:])
        raise RuntimeError('Abaqus failed: ' + work)
    shutil.rmtree(work)
    a, b = next(q for q in seen if q[2] >= start * T), seen[-2]           # not the last line: it waits for the files
    return dict(ms=1e3 * (b[0] - a[0]) / (b[1] - a[1]), n=b[1] - a[1], dt=(b[2] - a[2]) / (b[1] - a[1]))


def crashproof(deck, threads, T, restart=None, margin=1., bound=''):
    r"""In a process of its own (``--one``): the interval in as many parts as there are numbers of threads, twice over"""
    import warnings
    import torch
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.fused_tied import fuse_ties
    from crashproof.explicit.solver import CrashSolver
    warnings.simplefilter('ignore')
    torch.set_num_threads(max(threads))
    m = model_from_abaqus(deck)
    if bound == 'global':
        from crashproof.explicit.global_step import set_global_step
        set_global_step(m)
    elif bound:
        from crashproof.explicit.step_bound import set_step_bound
        set_step_bound(m, bound)
    fuse_model(m)
    fuse_ties(m)
    fuse_contacts(m)
    for c in m.contacts:                        # as run_drop.py: search when the nodes have moved
        c.rebuild_every, c.margin_user = 0, margin
    s = CrashSolver(m)
    n = 10
    if restart:
        from crashproof.explicit.restart import load_restart
        end = s.model.T
        load_restart(s, restart)
        s.model.T = end
        for _ in range(5):
            s.step()
    elif T is not None:
        while s.t < .66 * T:
            s.step()
        n = max(8, int(.3 * T / s.dt_prev / 2 / len(threads)))
    out = {k: [0., 0, 0.] for k in threads}
    for half in range(2):
        for k in threads:
            torch.set_num_threads(k)
            s.step()
            t0, i0, x0 = time.perf_counter(), s.inc, s.t
            for _ in range(n):
                s.step()
            for j, v in enumerate((time.perf_counter() - t0, s.inc - i0, s.t - x0)):
                out[k][j] += v
    return [dict(threads=k, ms=1e3 * q[0] / q[1], n=q[1], dt=q[2] / q[1]) for k, q in out.items()]


def build(name):
    r"""A folder of compiled modules per source tree"""
    d = os.environ.get('FEX_BUILD_DIR')
    return {'FEX_BUILD_DIR': d + '_' + name} if d and name else {}


def pairs(items):
    return dict(q.split('=', 1) for q in items or ())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('out')
    p.add_argument('--table', action='store_true')
    p.add_argument('--others', type=float, default=.1, help='--table leaves out runs with more work of others than this, processors per core')
    p.add_argument('--one', help=argparse.SUPPRESS)
    p.add_argument('--cases', nargs='+', default=list(END))
    p.add_argument('--threads', nargs='+', type=int, default=[1, 2, 4, 8])
    p.add_argument('--repeat', type=int, default=3)
    p.add_argument('--cores', default='auto', help='processors, comma separated; default: before each run the quietest cores of one socket')
    p.add_argument('--codes', nargs='+', default=['abaqus-single', 'abaqus-double', 'crashproof'])
    p.add_argument('--root', nargs='+', help='name=source tree of crashproof')
    p.add_argument('--deck', nargs='+', help='case=path of another deck')
    p.add_argument('--restart', nargs='+', help='case=restart file: time from there (crashproof only)')
    p.add_argument('--margin', type=float, help='margin of the contact search, length (default 1)')
    p.add_argument('--bound', nargs='?', const='element', choices=('element', 'standard', 'global'), help='set_step_bound, or set_global_step for global; default: as the elements come')
    p.add_argument('--until', type=float, default=None, help='end time of the decks of --deck')
    a = p.parse_args(argv)
    if a.table:
        return table(a.out, a.others)
    decks, starts = pairs(a.deck), pairs(a.restart)
    if a.one:
        a.margin = a.margin or 1.
        print('RESULT ' + json.dumps(crashproof(decks[a.one], a.threads, a.until, starts.get(a.one), a.margin, a.bound or '')))
        return
    sys.path.insert(0, HERE)
    import decks as own
    tmp = tempfile.mkdtemp(prefix='bench_')
    roots = pairs(a.root) or {'': os.path.dirname(os.path.dirname(os.path.dirname(HERE)))}
    for rep in range(a.repeat):
        for case in a.cases:
            codes = a.codes[rep % len(a.codes):] + a.codes[:rep % len(a.codes)]     # another one first in each repetition
            T = a.until if case in decks else END[case]
            deck = decks.get(case) or own.write(tmp, case, T)
            for code in codes:
                def note(q, **k):
                    q = dict(case=case, code=k.pop('code', code), rep=rep, load=[before, load()], others=others, **q, **k)
                    with open(a.out, 'a') as f:
                        f.write(json.dumps(q) + '\n')
                    print('%-9s %-22s %d threads %8.3f ms  %5d increments of %.4g  load %.1f  others %s' % (
                        case, q['code'], q['threads'], q['ms'], q['n'], q['dt'], q['load'][1], q['others']), flush=True)
                own_code, bound = code.startswith('crashproof'), code.partition('-')[2] or a.bound
                if not own_code and case in starts:
                    continue
                for k in a.threads if not own_code else [max(a.threads)]:
                    before = load()
                    cores = [str(q[1]) for q in quiet(k)] if a.cores == 'auto' else a.cores.split(',')
                    watch = Others(cores[:k])
                    if not own_code:
                        q = abaqus(deck, k, ','.join(cores[:k]), code.endswith('double'), T)
                        others = watch.end()
                        note(q, threads=k)
                        continue
                    for name, root in roots.items():
                        cmd = ['taskset', '-c', ','.join(cores[:k]), sys.executable, os.path.abspath(__file__), a.out, '--one', case, '--deck', case + '=' + deck,
                               '--threads', *map(str, a.threads)] + (['--until', repr(T)] if T else []) + (['--margin', repr(a.margin)] if a.margin else []) + (['--bound', bound] if bound else [])
                        cmd += ['--restart', case + '=' + starts[case]] if case in starts else []
                        env = dict(os.environ, PYTHONPATH=root, **build(name), OMP_NUM_THREADS=str(k), KMP_AFFINITY='none')
                        watch = Others(cores[:k])
                        r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, cwd=root)
                        others = watch.end()
                        if r.returncode:
                            print('%-9s crashproof %s FAILED: %s' % (case, name, r.stderr.strip().splitlines()[-1]), flush=True)
                            continue
                        for q in json.loads(r.stdout.split('RESULT ')[1]):
                            note(q, code='crashproof' + (' ' + name if name else '') + (' ' + bound if bound else ''))
    shutil.rmtree(tmp)


def table(path, others=.1):
    r"""Medians and ranges of the time per increment, then the increments per unit of model time and the time for the same model time, over Abaqus single"""
    import numpy as np
    with open(path) as f:
        Q = [json.loads(ln) for ln in f]
    every, Q = len(Q), [q for q in Q if sum(q.get('others', ())) < others]
    print('%d of %d runs left out: other processes on the cores' % (every - len(Q), every))
    codes = list(dict.fromkeys(q['code'] for q in Q))
    val = {}
    for q in Q:
        val.setdefault((q['case'], q['threads'], q['code']), []).append((q['ms'], q['dt']))
    cases, threads = list(dict.fromkeys(q['case'] for q in Q)), sorted({q['threads'] for q in Q})
    print('ms per increment: median (smallest - largest, repetitions)')
    print('%-10s %-8s' % ('case', 'threads') + ''.join('%30s' % c for c in codes))
    for case in cases:
        for k in threads:
            row = '%-10s %-8d' % (case, k)
            for c in codes:
                x = [v[0] for v in val.get((case, k, c), [])]
                row += '%30s' % ('%.3g (%.3g - %.3g, %d)' % (np.median(x), min(x), max(x), len(x)) if x else '-')
            print(row)
    print('\nincrement of the time over that of Abaqus / time for the same model time over that of Abaqus single, median')
    for case in cases:
        for k in threads:
            ref = val.get((case, k, 'abaqus-single'))
            if ref:
                t0, d0 = (np.median([v[i] for v in ref]) for i in (0, 1))
                row = '%-10s %-8d' % (case, k)
                for c in codes:
                    v = val.get((case, k, c))
                    row += '%30s' % ('%.2f / %.2f' % (np.median([x[1] for x in v]) / d0, np.median([x[0] / x[1] for x in v]) * d0 / t0) if v else '-')
                print(row)
    q = [x for q in Q for x in q['load']]
    print('\nload of the node %.1f - %.1f, median %.1f' % (min(q), max(q), np.median(q)))


if __name__ == '__main__':
    main()
