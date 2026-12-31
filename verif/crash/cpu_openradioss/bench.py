r"""Time per increment and per model time of crashproof and of OpenRadioss on the same processors of one node

    python bench.py OUT.jsonl --radioss FOLDER [--cases ...] [--threads 8 1] [--repeat 3] [--codes or-dp or-sp crashproof] [--work FOLDER]
    python bench.py OUT.jsonl --radioss FOLDER --codes or-dp:8x1 or-dp:4x2 or-dp:2x4 or-dp:1x8     (ranks x threads)
    python page.py store OUT.jsonl                            (medians, spreads and checks for the page)

OpenRadioss is the released program, used as a black box: ``--radioss`` is the folder with ``OpenRadioss/exec``, ``--prefix`` the
command that starts it on a system with an older C library (a container), ``--mpirun`` the launcher for the MPI programs. A code is
``or-dp`` or ``or-sp`` (double, single precision), with ``:RxT`` for ranks and threads and ``@S`` for a time step factor other than 0.9.
``crashproof+abaqus`` runs crashproof with the elements that it takes for the Abaqus deck of the same mesh.

Both codes run the deck of ``rad_decks.py`` from 0 to ``END``; both are timed between a third and nine tenths of it. OpenRadioss prints its
elapsed time (0.01 s) with every 20th increment, crashproof is timed around its increments. crashproof keeps the motion of every
increment after that, so that energies and the displacement of one node are compared at a time at which OpenRadioss wrote them. The
internal energy is that without hourglass energy: OpenRadioss reports none for ``Ishell = 24``.
One run at a time, pinned to the quietest cores of one socket; the busy part of these cores before the run is stored.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import time


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
import rad_decks  # noqa: E402

END = dict(qeph_el=.9, qeph_pl=.9, qbat_el=.6, qbat_pl=.6, hex_el=.4, hex_pl=.4, hex1_pl=.4, tet_pl=.5, tet10_pl=.15, laminate=.5, contact7=.5, contact25=.5, ties=.6)
CAUSES = dict(qeph_lin=.9, qbat_lin=.6, qeph_radial=.9)                    # only when they are named
END.update(CAUSES)
WINDOW = (1 / 3, .9)
S4 = {'qbat_el': 's4_el', 'qbat_pl': 's4_pl'}                       # Abaqus deck of the cases that the reader of Radioss decks refuses
TWIN = dict(S4, hex_el='hex_el', hex_pl='hex_pl', qeph_el='s4r_el', qeph_pl='s4r_pl', tet_pl='tet_pl', tet10_pl='tet10_pl')      # for crashproof+abaqus


def busy(seconds=.4):
    r"""Busy part of each processor of the system"""
    def read():
        with open('/proc/stat') as f:
            q = [ln.split() for ln in f if re.match(r'cpu\d', ln)]
        return {int(c[0][3:]): (sum(map(int, c[1:9])), int(c[4]) + int(c[5])) for c in q}
    a = read()
    time.sleep(seconds)
    b = read()
    return {c: 1. - (b[c][1] - a[c][1]) / max(1, b[c][0] - a[c][0]) for c in a}


def quiet_cores(n):
    r"""The ``n`` quietest cores of one socket (first hardware thread; both count), their busy part and that of their whole socket"""
    use, sockets = busy(), {}
    for c in use:
        d = '/sys/devices/system/cpu/cpu%d/topology/' % c
        with open(d + 'physical_package_id') as f, open(d + 'thread_siblings_list') as g:
            sib = [int(x) for x in re.split('[,-]', g.read().strip())]
            if c == min(sib):
                sockets.setdefault(f.read().strip(), []).append((sum(use[x] for x in sib), c))
    best = min((sorted(q) for q in sockets.values() if len(q) >= n), key=lambda q: (round(q[n - 1][0], 1), sum(x[0] for x in q)))
    return ','.join(str(c) for _, c in best[:n]), max(x for x, _ in best[:n]), sum(x for x, _ in best)


def openradioss(a, code, case, threads, cores):
    r"""One run of the engine (the starter only once for each deck)"""
    name, _, scale = code.partition('@')
    name, _, mix = name.partition(':')
    ranks, nt = map(int, mix.split('x')) if mix else (1, threads)
    sp, scale = '_sp' if name.endswith('sp') else '', float(scale or .9)
    O = os.path.abspath(a.radioss)
    folder = os.path.join(a.work, '%s_%s_%g_%dx%d' % (case, name, scale, ranks, nt))
    libs = [O + '/OpenRadioss/extlib/hm_reader/linux64', O + '/OpenRadioss/extlib/h3d/lib/linux64', O + '/libextra']
    env = {k: v for k, v in os.environ.items() if not k.startswith(('PBS_', 'KMP_', 'OMP_', 'LD_LIB', 'PYTHON'))}
    env.update(RAD_CFG_PATH=O + '/OpenRadioss/hm_cfg_files', RAD_H3D_PATH=O + '/OpenRadioss/extlib/h3d/lib/linux64', OMP_STACKSIZE='400m', OMP_NUM_THREADS=str(nt))
    if a.mpirun:
        prefix = os.path.dirname(os.path.dirname(a.mpirun))
        libs.append(prefix + '/lib')
        env['OPAL_PREFIX'] = prefix
    if not a.free:
        env.update(OMP_PROC_BIND='close', OMP_PLACES='threads')
    env['LD_LIBRARY_PATH'] = ':'.join(libs)
    if a.prefix:
        env.update({'SINGULARITYENV_' + k: env[k] for k in ('LD_LIBRARY_PATH', 'RAD_CFG_PATH', 'RAD_H3D_PATH', 'OPAL_PREFIX') if k in env})
        del env['LD_LIBRARY_PATH']

    def run(exe, *args, mpi=()):
        r = subprocess.run(['taskset', '-c', cores, *a.prefix.split(), *mpi, O + '/OpenRadioss/exec/' + exe, *args], cwd=folder, env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, universal_newlines=True, errors='replace')
        return r.stdout
    if not os.path.exists(folder):
        rad_decks.write(folder, case, END[case], scale, frames=40)
        log = run('starter_linux64_gf' + sp, '-i', case + '_0000.rad', '-np', str(ranks), '-nt', str(nt))
        if not any(q.endswith('.rst') for q in os.listdir(folder)):
            raise RuntimeError('starter: ' + folder + log[-2000:])
    if a.prepare:
        return
    mpi = [a.mpirun, '-np', str(ranks), '--bind-to', 'none', '--oversubscribe', '--mca', 'plm', 'isolated', '--mca', 'ras', '^tm', '--mca', 'btl', 'self,vader', '--mca', 'pml', 'ob1']
    log = run('engine_linux64_gf' + ('_ompi' if ranks > 1 else '') + sp, '-i', case + '_0001.rad', '-nt', str(nt), mpi=mpi if ranks > 1 else ())
    if 'NORMAL TERMINATION' not in log:
        raise RuntimeError('engine: ' + folder + log[-2000:])
    q = [(int(n), float(t), float(e)) for n, t, e in re.findall(r'NC= *(\d+) T= *(\S+) .*\n ELAPSED TIME= *([\d.]+) s', log)]
    q = [x for x in q if WINDOW[0] * END[case] <= x[1] <= WINDOW[1] * END[case]]
    n = q[-1][0] - q[0][0]
    run('th_to_csv_linux64_gf', case + 'T01')
    with open(os.path.join(folder, case + 'T01.csv')) as f:
        rows = [r for r in csv.reader(f) if r]
    head, last = [h.strip() for h in rows[0]], [float(x) for x in rows[-1] if x.strip()]
    val = lambda k: last[head.index(k)]
    dt = (q[-1][1] - q[0][1]) / n
    with open(os.path.join(folder, case + '_0001.out')) as f:                 # parts of the run, elapsed s over all increments
        part = f.read().split('** ELAPSED TIME **')[1].split('SUMMARY **')[1].split('\n')
    part = [ln.split() for ln in part if ln.strip()]
    parts = dict(zip(part[0][1:], map(float, part[1][1:])))
    total = int(re.search(r'TOTAL NUMBER OF CYCLES *: *(\d+)', log).group(1))
    return dict(ms=1e3 * (q[-1][2] - q[0][2]) / n, n=n, dt=dt, seconds=q[-1][2] - q[0][2], total=total, parts={k: 1e3 * v / total for k, v in parts.items()},
                check=dict(t=last[0], IE=val('INTERNAL ENERGY'), KE=val('KINETIC ENERGY'), CE=val('CONTACT ENERGY'), u=last[head.index('PERCENTAGE ADDED MASS') + 5:][:3]))


def pin(threads):
    r"""Give each of the ``threads`` busiest threads of this process a core of its own (OMP_PROC_BIND puts all of them on one core here)"""
    cores = sorted(os.sched_getaffinity(0))
    used = {}
    for t in os.listdir('/proc/self/task'):
        with open('/proc/self/task/%s/stat' % t) as f:
            used[int(t)] = int(f.read().rsplit(')', 1)[1].split()[11])
    for t, c in zip(sorted(used, key=used.get, reverse=True)[:threads], cores):
        os.sched_setaffinity(t, {c})


def crashproof(deck, case, threads, scale=None, bind=True):
    r"""In a process of its own (``--one``)"""
    import warnings
    import torch
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.fused_tied import fuse_ties
    from crashproof.explicit.solver import CrashSolver
    warnings.simplefilter('ignore')
    torch.set_num_threads(threads)
    V, watch = rad_decks.velocities(case)
    if deck.endswith('.inp'):
        from crashproof.explicit.from_abaqus import model_from_abaqus
        m = model_from_abaqus(deck)
    else:
        from crashproof.explicit.from_radioss import model_from_radioss
        m = model_from_radioss(deck, strict=False)
        if m.radioss.unsupported != ['/INIVEL/NODE: keyword not supported']:
            raise RuntimeError('not reproduced: %s' % m.radioss.unsupported)
        m.v0 = V
    m.dt_factor = scale or .9                                                # .9 is the default of both, except for Abaqus decks (1)
    fuse_model(m)
    fuse_ties(m)
    fuse_contacts(m)
    for c in m.contacts:                                                     # search when the nodes have moved, as run_drop.py
        c.rebuild_every, c.margin_user = 0, 1.
    s = CrashSolver(m)
    T, parts = END[case], {}

    def timed(o, name, key):                                                 # some calls in each increment: no cost that shows
        f = getattr(o, name)

        def g(*args):
            t = time.perf_counter()
            r = f(*args)
            parts[key] = parts.get(key, 0.) + time.perf_counter() - t
            return r
        setattr(o, name, g)
    for key, objects, names in (('ELEMENT', m.blocks, ['forces']), ('CONTACT', m.contacts, ['forces']), ('KINCOND', m.rigid, ['update_velocity', 'update_acceleration'])):
        for o in objects:
            for name in names:
                timed(o, name, key)
    while s.t < WINDOW[0] * T:
        s.step()
        if bind and s.inc == 40:
            pin(threads)
    parts.clear()
    n0, x0, t0 = s.inc, s.t, time.perf_counter()
    while s.t < WINDOW[1] * T:
        s.step()
    sec, n, x = time.perf_counter() - t0, s.inc - n0, s.t
    out = dict(ms=1e3 * sec / n, n=n, dt=(x - x0) / n, seconds=sec, parts={k: 1e3 * v / n for k, v in parts.items()})
    hist = []
    while s.t < T * (1 - 1e-9):                                             # the solver ends its last increment at T
        s.step()
        hist.append([s.t, float(s.E['ALLIE']) - float(s.E['ALLHG']), float(s.E['ALLKE']), float(s.E['ALLCT']), *s.u[watch].tolist()])
    return dict(out, total=s.inc, blocks=sorted({type(b).__name__ for b in (*m.blocks, *m.contacts, *m.rigid)}), hist=hist)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('out')
    p.add_argument('--one', help=argparse.SUPPRESS)
    p.add_argument('--deck', help=argparse.SUPPRESS)
    p.add_argument('--scale', type=float, help='time step factor of crashproof (default: 0.9)')
    p.add_argument('--radioss', help='folder of the OpenRadioss release')
    p.add_argument('--prefix', default='', help='command in front of its programs')
    p.add_argument('--mpirun', default='')
    p.add_argument('--free', action='store_true', help='do not bind the OpenMP threads to their cores')
    p.add_argument('--work', default=None, help='folder of the runs, kept (default: a new temporary one)')
    p.add_argument('--prepare', action='store_true', help='write the decks and run the starter only; several of these may run side by side, before the timings')
    p.add_argument('--cases', nargs='+', default=[c for c in END if c not in CAUSES])
    p.add_argument('--threads', nargs='+', type=int, default=[8, 1])
    p.add_argument('--repeat', type=int, default=3)
    p.add_argument('--codes', nargs='+', default=['or-dp', 'or-sp', 'crashproof'])
    a = p.parse_args(argv)
    if a.one:
        print('RESULT ' + json.dumps(crashproof(a.deck, a.one, a.threads[0], a.scale, not a.free)))
        return
    a.work = os.path.abspath(a.work or tempfile.mkdtemp(prefix='or_'))
    for rep in range(a.repeat):
        for case in a.cases:
            for k in a.threads:
                for code in a.codes:
                    cores, others, socket = quiet_cores(k)
                    with open('/proc/loadavg') as f:
                        load = float(f.read().split()[0])
                    try:
                        if code.startswith('or'):
                            q = openradioss(a, code, case, k, cores)
                            if a.prepare:
                                continue
                        else:
                            folder = os.path.join(a.work, case + '_crashproof')
                            twin = TWIN[case] if case in S4 or '+abaqus' in code else None
                            deck = os.path.join(folder, twin + '.inp') if twin else os.path.join(folder, case + '_0000.rad')
                            if not os.path.exists(deck):
                                rad_decks.abq.write(folder, twin, END[case]) if twin else rad_decks.write(folder, case, END[case])
                            if a.prepare:
                                continue
                            env = dict(os.environ, PYTHONPATH=ROOT, OMP_NUM_THREADS=str(k), KMP_AFFINITY='none')
                            cmd = ['taskset', '-c', cores, sys.executable, os.path.abspath(__file__), a.out, '--one', case, '--deck', deck, '--threads', str(k)]
                            cmd += (['--scale', code.split('@')[1]] if '@' in code else []) + (['--free'] if a.free else [])
                            r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
                            if r.returncode:
                                raise RuntimeError(r.stderr[-1500:])
                            q = json.loads(r.stdout.split('RESULT ')[1])
                            q['hist'] = q['hist'][::max(1, len(q['hist']) // 400)] if len(q['hist']) > 800 else q['hist']
                    except Exception as e:
                        print('%-9s %-12s %d FAILED %s' % (case, code, k, e), flush=True)
                        continue
                    q = dict(case=case, code=code + ('+free' if a.free else ''), threads=k, rep=rep, load=load, busy=round(others, 2), socket=round(socket, 2), **q)
                    with open(a.out, 'a') as f:
                        f.write(json.dumps(q) + '\n')
                    print('%-9s %-12s %d threads %8.3f ms %5d increments of %.4g, busy %.2f load %.1f' % (case, q['code'], k, q['ms'], q['n'], q['dt'], others, load), flush=True)


if __name__ == '__main__':
    main()
