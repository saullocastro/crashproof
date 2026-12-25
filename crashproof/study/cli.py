r"""
Command line of the design studies (:mod:`crashproof.study.cli`)
================================================================

``STUDY`` is a study folder or the JSON file that defines a study (the arguments of
:class:`~crashproof.study.driver.Study`)::

    python -m crashproof.study run tube.json --processes 4       # run what has no result yet
    python -m crashproof.study script tube.json --scheduler slurm --threads 4    # write a job script
    python -m crashproof.study status tube_study
    python -m crashproof.study table tube_study --columns t,width,mean_force
    python -m crashproof.study best tube_study --by specific_energy_absorption --max --where "peak_force <= 1e5"
    python -m crashproof.study effects tube_study --response mean_force
    python -m crashproof.study surface tube_study --response mean_force --at t=2,width=60
    python -m crashproof.study pareto tube_study --min peak_force --max specific_energy_absorption

``--json`` prints one JSON object instead of text. Exit code 0; 1 when a design has failed (``run``, ``status``) or no design
fulfils the constraints (``best``); 2 for an error in the input.
"""
import argparse
import os
import sys

from crashproof.results.writer import dumps
from .driver import Study

_FIXED = ('design', 'state', 'checks_passed')


def _open(path):
    if os.path.isdir(path):
        return Study.load(path)
    return Study.from_file(path)


def _g(x):
    return '-' if x is None else '%.5g' % x if isinstance(x, float) else str(x).lower() if isinstance(x, bool) else str(x)


def _print_rows(rows, columns, units):
    head = [c + (' [%s]' % units[c] if units.get(c) else '') for c in columns]
    body = [[_g(r.get(c)) for c in columns] for r in rows]
    w = [max(len(x) for x in q) for q in zip(head, *body)]
    for q in [head] + body:
        print('  '.join(x.rjust(n) for x, n in zip(q, w)).rstrip())


def _columns(st, rows, wanted):
    if wanted:
        out = [c.strip() for c in wanted.split(',')]
        bad = [c for c in out if rows and not any(c in r for r in rows)]
        if bad:
            raise ValueError('no column %s; there are %s' % (', '.join(bad), ', '.join(rows[0])))
        return ['design'] + [c for c in out if c != 'design']
    names = [k for r in rows for k in r if k not in _FIXED + ('wall_s', 'reason', 'run')]
    return list(_FIXED) + list(dict.fromkeys(names)) + ['wall_s']


def _status_text(st, s):
    c = s['counts']
    print('study %s  state %s' % (st.folder, s['state'].upper()))
    print('designs %d: %s | mean wall %s s' % (s['n_designs'], ', '.join('%s %d' % (k, v) for k, v in c.items() if v), _g(s['mean_wall_s'])))
    for f in s['failed'][:10]:
        print('failed %d: %s' % (f['design'], f['reason'][:200]))
    if len(s['failed']) > 10:
        print('... and %d more failed designs' % (len(s['failed']) - 10))
    if s['checks_failed']:
        print('quality checks failed in designs %s (left out by best, effects, surface and pareto; --all keeps them)'
              % ', '.join(map(str, s['checks_failed'])))
    for e in s['response_errors'][:5]:
        print('response %s of design %d: %s' % (e['response'], e['design'], e['message'][:200]))
    for w in s['warnings']:
        print('warning: ' + w)


def main(argv=None):
    r"""Entry point of ``python -m crashproof.study``

    Parameters
    ----------
    argv : list of str, optional
        Arguments. Default ``None``: those of the command line.

    Returns
    -------
    int
        Exit code (see the module).
    """
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ['_worker']:
        from .execute import _worker
        _worker(argv[1], argv[2])
        return 0
    ap = argparse.ArgumentParser(prog='python -m crashproof.study', description='Run and evaluate design studies.')
    sub = ap.add_subparsers(dest='cmd', required=True)

    def cmd(name, text):
        p = sub.add_parser(name, help=text, description=text)
        p.add_argument('study', help='study folder, or JSON file with its definition')
        p.add_argument('--json', action='store_true', help='print one JSON object')
        return p
    p = cmd('run', 'Run all designs that have no result yet.')
    p.add_argument('--processes', type=int, default=1, help='processes on this node (1)')
    p.add_argument('--threads', type=int, help='threads per process (1 with several processes)')
    p.add_argument('--batch', type=int, default=1, help='designs solved together in one process (1)')
    p.add_argument('--retry-failed', action='store_true', help='run the failed designs again')
    p.add_argument('--designs', help='only these, e.g. 0,3,7')
    p = cmd('work', 'Run the part of one task of a job array.')
    p.add_argument('--task', type=int, required=True)
    p.add_argument('--tasks', type=int, required=True)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--retry-failed', action='store_true')
    p = cmd('script', 'Write the job script of an array (it is not submitted).')
    p.add_argument('--scheduler', required=True, choices=('pbs', 'pbspro', 'slurm'), help='pbs: Torque')
    p.add_argument('--tasks', type=int, help='tasks of the array (one per design or batch)')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--walltime', default='04:00:00')
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--option', action='append', default=[], help='further scheduler option, repeatable')
    p.add_argument('--setup', action='append', default=[], help='shell line before the run, repeatable')
    p.add_argument('--python', help='Python command in the job')
    cmd('status', 'State of the study.')
    p = cmd('table', 'Parameters and responses of the designs.')
    p.add_argument('--columns', help='names, separated by commas')
    p = cmd('best', 'Best designs under constraints.')
    p.add_argument('--by', required=True)
    p.add_argument('--max', action='store_true', help='largest first (default: smallest first)')
    p.add_argument('--where', action='append', default=[], help="constraint 'name <= number', repeatable")
    p.add_argument('-n', type=int, default=5)
    p.add_argument('--columns')
    e = cmd('effects', 'Main effects of the parameters on a response.')
    e.add_argument('--response', required=True)
    f = cmd('surface', 'Polynomial response surface with its cross-validated error.')
    f.add_argument('--response', required=True)
    f.add_argument('--order', default='auto', choices=('auto', 'constant', 'linear', 'interaction', 'quadratic'))
    f.add_argument('--at', action='append', default=[], help='predict at name=value,name=value')
    q = cmd('pareto', 'Designs that no other design beats in all responses.')
    q.add_argument('--min', action='append', default=[], help='response to minimise, repeatable')
    q.add_argument('--max', action='append', default=[], help='response to maximise, repeatable')
    q.add_argument('--columns')
    for x in (p, e, f, q):
        x.add_argument('--all', action='store_true', help='keep designs whose run failed a quality check')
    a = ap.parse_args(argv)
    try:
        return _run(a)
    except (KeyError, ValueError, OSError, AttributeError, TypeError) as err:
        text = str(err.args[0]) if isinstance(err, KeyError) and err.args else str(err)
        print(dumps(dict(error=text)) if a.json else 'error: ' + text, file=sys.stdout if a.json else sys.stderr)
        return 2


def _run(a):
    st = _open(a.study)
    if a.cmd in ('run', 'work'):
        if a.cmd == 'run':
            def progress(r):
                if not a.json:
                    print('design %d %s%s' % (r['design'], r['state'], ': ' + r['reason'][:200] if r['state'] == 'failed' else ''), flush=True)
            s = st.run(a.processes, a.threads, a.batch, a.retry_failed, [int(x) for x in a.designs.split(',')] if a.designs else None, progress)
        else:
            from .execute import work
            s = work(st, a.task, a.tasks, a.batch, a.retry_failed)
        a.cmd = 'status'
    elif a.cmd == 'status':
        s = st.status()
    if a.cmd == 'status':
        print(dumps(dict(s, folder=st.folder))) if a.json else _status_text(st, s)
        return 1 if s['counts']['failed'] else 0
    if a.cmd == 'script':
        from .execute import write_job
        path = write_job(st, a.scheduler, a.tasks, a.threads, a.walltime, a.batch, a.option, a.setup, a.python)
        cmd = '%s %s' % ('sbatch' if a.scheduler == 'slurm' else 'qsub', path)
        print(dumps(dict(script=path, submit=cmd)) if a.json else 'written, not submitted: %s\nsubmit with: %s' % (path, cmd))
        return 0
    if a.cmd in ('table', 'best', 'pareto'):
        note = ''
        if a.cmd == 'table':
            rows = st.table()
        elif a.cmd == 'best':
            rows = st.best(a.by, a.max, a.where, a.n, not a.all)
        else:
            rows = st.pareto(dict([(k, 'min') for k in a.min] + [(k, 'max') for k in a.max]), not a.all)
        s = st.status()
        if a.cmd != 'table' and s['checks_failed'] and not a.all:
            note = 'left out, quality checks failed: designs %s (--all keeps them)' % ', '.join(map(str, s['checks_failed']))
        cols = _columns(st, rows, a.columns)
        units = (_units(st))
        if a.json:
            out = dict(rows=[{c: r.get(c) for c in cols} for r in rows] if a.columns else rows, units=units, state=s['state'])
            print(dumps(dict(out, note=note) if note else out))
        else:
            if rows:
                _print_rows(rows, cols, units)
            else:
                print('no designs' + (' that fulfil the constraints' if a.cmd == 'best' else ''))
            if note:
                print(note)
        return 1 if a.cmd == 'best' and not rows else 0
    if a.cmd == 'effects':
        r = st.effects(a.response, not a.all)
        if a.json:
            print(dumps(r))
            return 0
        print('%s: mean %.5g over %d designs, linear fit r2 %.3f' % (a.response, r['mean'], r['n'], r['r2']))
        for e in r['effects']:
            print('  %-16s %+.5g (%s of the mean) from %.5g to %.5g%s' % (
                e['name'], e['effect'], '-' if e['relative'] is None else '%+.1f %%' % (100 * e['relative']), e['low'], e['high'],
                '; means ' + ', '.join('%.5g: %.5g' % (q['value'], q['mean']) for q in e['levels']) if e.get('levels') else ''))
        return 0
    f = st.surface(a.response, a.order, not a.all)
    pred = []
    for x in a.at:
        q = {k.strip(): float(v) for k, v in (y.split('=') for y in x.split(','))}
        if set(q) != set(f.names):
            raise ValueError('--at needs values of %s' % ', '.join(f.names))
        pred.append(dict(at=q, value=float(f.predict(q)[0]), inside=bool(f.inside([[q[k] for k in f.names]])[0])))
    d = dict(f.as_dict(), response=a.response, **({'predictions': pred} if pred else {}))
    if a.json:
        print(dumps(d))
        return 0
    print('%s: %s polynomial, %d coefficients, %d designs' % (a.response, d['order'], d['p'], d['n']))
    print('error at a design left out: rmse %.4g%s, r2 %.3f (fit: rmse %.4g, r2 %.3f)' % (
        d['rmse_cv'], '' if d['rmse_cv_relative'] is None else ' (%.1f %% of the mean)' % (100 * d['rmse_cv_relative']), d['r2_cv'], d['rmse'], d['r2']))
    print('terms, parameters scaled to -1 ... 1: ' + ', '.join('%s %.4g' % x for x in d['terms'].items()))
    for q in pred:
        print('at %s: %.5g%s' % (', '.join('%s = %g' % x for x in q['at'].items()), q['value'], '' if q['inside'] else ' (outside of the designs)'))
    return 0


def _units(st):
    from .driver import _read
    return (_read(st.p('results.json')) or {}).get('units') or {}
