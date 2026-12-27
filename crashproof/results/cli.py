r"""
Compact summary of a run folder (:mod:`crashproof.results.cli`)
===============================================================

``python -m crashproof.results RUN_DIR`` prints at most about 40 lines: state, code version,
input and model, solver, progress, energies and quality figures, the key results, the checks,
the last events and the files. ``--json`` prints the same content as one JSON object
(:func:`compact`). Several folders, or a parent folder with ``--find``, give one block each.
"""
import argparse
import json
import os
import sys

from crashproof.results.writer import json_safe


def _g(x, fmt='%.4g'):
    if x is None:
        return '-'
    if isinstance(x, bool):
        return str(x).lower()
    if isinstance(x, float):
        return fmt % x
    return str(x)


def _size(n):
    if n is None:
        return '-'
    for u in ('B', 'kB', 'MB', 'GB'):
        if n < 1000 or u == 'GB':
            return ('%d %s' % (n, u)) if u == 'B' else ('%.1f %s' % (n, u))
        n /= 1000.


def _pct(x):
    return None if x is None else 100. * x


def compact(run, n_events=3, all_metrics=False):
    r"""Compact dictionary of a :class:`crashproof.results.Run` (see the module docstring)

    Parameters
    ----------
    run : crashproof.results.Run
        The run.
    n_events : int
        Number of last warning and error events included. Default 3.
    all_metrics : bool
        Include the metrics of every history (needs h5py). Default False.

    Returns
    -------
    dict
        The dictionary, JSON-ready.
    """
    man, st, sm, err = run.manifest, run.status, run.summary, run.error
    model, solver, units = man.get('model', {}), man.get('solver', {}), man.get('units', {})
    code, env = man.get('code', {}), man.get('environment', {})
    u = units.get('units', {})
    sysu = units.get('system', {})
    out = dict(run=run.path, state=run.state, stop_reason=(sm or st or {}).get('stop_reason'))
    if st.get('stale'):
        out['note'] = 'status not updated for %.0f s (expected every %s s): the process probably died' % (
            st.get('age_s') or 0, st.get('update_every_s'))
    out['code'] = dict(commit=(code.get('git_commit') or '')[:10] or None, dirty=code.get('git_dirty'),
                       version=code.get('version'))
    out['where'] = dict(host=st.get('host') or env.get('host'), pid=st.get('pid'), job_id=st.get('job_id'))
    out['inputs'] = [dict(file=os.path.basename(i['path']), sha256=(i.get('sha256') or '')[:12])
                     for i in man.get('inputs', [])]
    out['units'] = dict(mass=sysu.get('mass'), length=sysu.get('length'), time=sysu.get('time'),
                        force=u.get('force'), energy=u.get('energy'), stress=u.get('stress'))
    out['model'] = {k: model[k] for k in ('name', 'n_nodes', 'n_elements', 'element_counts', 'n_parts',
                                         'n_materials', 'n_rigid_bodies', 'contacts', 'n_coupons') if k in model}
    out['solver'] = {k: solver[k] for k in ('class', 'device', 'device_name', 'precision', 'dt_initial',
                                           'dt_factor', 'mass_scaling', 'device_time', 'fused') if k in solver}
    src = sm if sm else {}
    out['progress'] = dict(time=st.get('time'), t_end=st.get('t_end'), pct=_pct(st.get('progress')),
                           increment=st.get('increment'), dt=st.get('dt'), wall_s=st.get('wall_s'),
                           ms_per_increment=src.get('ms_per_increment') or st.get('ms_per_increment'),
                           eta_s=st.get('eta_s'))
    if sm:
        en = sm.get('energy') or {}
        out['energies'] = {g: e.get('energies_final') for g, e in en.items()} if len(en) > 1 else \
            (next(iter(en.values())).get('energies_final') if en else st.get('energies'))
        eb, ra = sm.get('energy_balance') or {}, sm.get('ratios') or {}
        out['quality'] = dict(energy_error_final=eb.get('error_final'), energy_error_max=eb.get('error_max_abs'),
                              hg_ie_max=ra.get('hourglass_internal_max'), ke_ie_final=ra.get('kinetic_internal_final'),
                              added_mass_pct=(sm.get('mass') or {}).get('added_pct'),
                              eroded=(sm.get('eroded') or {}).get('elements'),
                              eroded_of=(sm.get('eroded') or {}).get('total'))
        mets = sm.get('metrics') or {}
        if all_metrics:
            try:
                q = run.quantities()
                for k in q:
                    if k not in mets and k != 'time':
                        m = run.metrics(k)
                        mets[k] = dict(units=q[k]['units'], **m) if isinstance(m, dict) else dict(units=q[k]['units'], values=m)
            except ImportError:
                pass
        out['key_results'] = {k: ({kk: m.get(kk) for kk in ('units', 'peak', 't_peak', 'final')} if 'values' not in m
                                  else dict(units=m['units'], peak=[v['peak'] for v in m['values']],
                                            final=[v['final'] for v in m['values']]))
                              for k, m in mets.items()}
        if sm.get('strength'):
            x = sm['strength']
            out['strength'] = dict({k: x.get(k) for k in ('min_rf', 'min_ms', 'required_rf', 'passed', 'n_eroded', 'n_nonfinite')},
                                   parts=x['parts'][:5], n_parts=len(x['parts']), n_not_assessed=len(x['not_assessed']),
                                   notes=x['notes'][:3])
        if sm.get('quasi_static'):
            x = sm['quasi_static']
            out['quasi_static'] = dict({k: x.get(k) for k in ('verdict', 'failed', 'not_evaluated', 'recommendation', 'slower_factor',
                                                              'faster_factor', 'loading_time', 'period')},
                                       criteria={c['name']: c['value'] for c in x['criteria']}, notes=x['notes'][:3])
        ch = sm.get('checks') or []
        out['checks'] = dict(passed=sm.get('checks_passed'),
                             failed=[c['name'] for c in ch if c['passed'] is False],
                             items=[dict(name=c['name'], value=c['value'], op=c['comparison'], threshold=c['threshold'],
                                         result={True: 'PASS', False: 'FAIL', None: 'info'}[c['passed']],
                                         severity=c['severity']) for c in ch])
    else:
        out['energies'] = st.get('energies')
        out['quality'] = dict(energy_error=st.get('energy_error'), eroded=st.get('eroded_elements'))
    if err:
        tb = [ln for ln in (err.get('traceback') or '').strip().splitlines() if ln.strip().startswith('File ')]
        out['error'] = dict(type=err.get('type'), message=(err.get('message') or '')[:300],
                            where=tb[-1].strip() if tb else None)
    ev = st.get('events') or (sm or {}).get('events') or {}
    out['events'] = dict(counts=ev, last=[dict(type=e['type'], level=e['level'], time=e.get('time'),
                                               message=e['message'][:160])
                                          for e in [e for e in run.events(level=('warning', 'error'))
                                                    if e['type'] != 'run_end'][-n_events:] if n_events > 0])
    out['files'] = run.files()
    return json_safe(out)


def text(c):
    r"""Text of a :func:`compact` dictionary (about 15 to 40 lines)

    Parameters
    ----------
    c : dict
        Output of :func:`compact`.

    Returns
    -------
    str
        The text.
    """
    L = []
    head = 'run %s  state %s' % (c['run'], c['state'].upper())
    if c.get('stop_reason'):
        head += ' (%s)' % c['stop_reason']
    L.append(head)
    if c.get('note'):
        L.append('  !! ' + c['note'])
    cd, w = c['code'], c['where']
    L.append('code crashproof %sgit %s%s | host %s pid %s%s' % (
        (cd['version'] + ' ') if cd.get('version') else '', cd.get('commit') or '?', ' (dirty)' if cd.get('dirty') else '', w.get('host'),
        w.get('pid'), (' job ' + w['job_id']) if w.get('job_id') else ''))
    u = c['units']
    us = '%s %s %s (force %s, energy %s, stress %s)' % (u['mass'], u['length'], u['time'], u['force'], u['energy'],
                                                         u['stress']) if u.get('length') else 'not declared'
    ins = ', '.join('%s (sha256 %s)' % (i['file'], i['sha256']) for i in c['inputs']) or '-'
    L.append('input %s | units %s' % (ins, us))
    m = c['model']
    ec = ', '.join('%s %d' % (k, v) for k, v in (m.get('element_counts') or {}).items())
    ln = 'model %snodes %s, elements %s (%s)' % ((m['name'] + ': ') if m.get('name') else '', _g(m.get('n_nodes')),
                                                _g(m.get('n_elements')), ec)
    extra = []
    for k, lab in (('n_parts', 'parts'), ('n_materials', 'materials'), ('n_rigid_bodies', 'rigid bodies'),
                   ('n_coupons', 'coupons')):
        if m.get(k):
            extra.append('%s %d' % (lab, m[k]))
    if m.get('contacts'):
        extra.append('contacts %s' % ', '.join(m['contacts']))
    if extra:
        ln += ' | ' + ', '.join(extra)
    L.append(ln)
    s = c['solver']
    ms = s.get('mass_scaling') or {}
    L.append('solver %s %s%s %s | dt0 %s (factor %s) | mass scaling %s%s' % (
        s.get('class', '?'), s.get('device', '?'), (' (%s)' % s['device_name']) if s.get('device_name') else '',
        s.get('precision', ''), _g(s.get('dt_initial')), _g(s.get('dt_factor')),
        ms.get('kind', 'none') if isinstance(ms, dict) else ms,
        (' ' + _g(ms.get('dt_target'))) if isinstance(ms, dict) and ms.get('dt_target') else ''))
    p = c['progress']
    L.append('progress t %s / %s (%s %%) | inc %s | dt %s | wall %s s | %s ms/inc | eta %s s' % (
        _g(p['time']), _g(p['t_end']), _g(p['pct'], '%.1f'), _g(p['increment']), _g(p['dt']),
        _g(p['wall_s'], '%.1f'), _g(p['ms_per_increment'], '%.3g'), _g(p['eta_s'], '%.0f')))
    en = c.get('energies') or {}
    if en and all(isinstance(v, dict) for v in en.values()):
        for g, e in list(en.items())[:4]:
            L.append('energies %s: %s' % (g, ' '.join('%s %s' % (k, _g(v)) for k, v in (e or {}).items())))
    elif en:
        L.append('energies [%s] %s' % (u.get('energy') or '', ' '.join('%s %s' % (k, _g(v)) for k, v in en.items())))
    q = c.get('quality') or {}
    if 'energy_error_max' in q:
        L.append('quality energy error final %s %%, max %s %% | HG/IE max %s %% | KE/IE final %s %% | added mass %s %% '
                 '| eroded %s / %s' % (_g(_pct(q['energy_error_final']), '%.3g'), _g(_pct(q['energy_error_max']), '%.3g'),
                                       _g(_pct(q['hg_ie_max']), '%.3g'), _g(_pct(q['ke_ie_final']), '%.3g'),
                                       _g(q['added_mass_pct'], '%.3g'), _g(q['eroded']), _g(q['eroded_of'])))
    elif q:
        L.append('quality energy error %s %% | eroded %s' % (_g(_pct(q.get('energy_error')), '%.3g'), _g(q.get('eroded'))))
    kr = c.get('key_results') or {}
    if kr:
        L.append('key results (peak @ t_peak | final):')
        items = list(kr.items())
        for k, v in items[:14]:
            if isinstance(v.get('peak'), list):
                L.append('  %-22s [%s] peak %s | final %s' % (k, v['units'], ' '.join(_g(x) for x in v['peak']),
                                                             ' '.join(_g(x) for x in v['final'])))
            else:
                L.append('  %-22s [%s] %s @ %s | %s' % (k, v['units'], _g(v['peak']), _g(v['t_peak']), _g(v['final'])))
        if len(items) > 14:
            L.append('  ... %d more in summary.json' % (len(items) - 14))
    st = c.get('strength')
    if st:
        L.append('strength min RF %s (MS %s), required %s%s%s' % (
            '> 1000' if st['min_rf'] is None else _g(st['min_rf']), _g(st['min_ms']), _g(st['required_rf']),
            {True: ' PASS', False: ' FAIL', None: ''}[st['passed']],
            ' | %d checks missing (not_assessed)' % st['n_not_assessed'] if st['n_not_assessed'] else ''))
        for p in st['parts']:
            name = 'block %d' % p['block'] if p['part'] is None else 'part %s' % p['part']
            if p['min_rf'] is None:
                L.append('  %-10s RF > 1000' % name)
                continue
            L.append('  %-10s RF %s  element %s%s%s  %s %s  t %s  | %d of %d below %s' % (
                name, _g(p['min_rf']), p['element'], '' if p['element_id'] is None else ' (id %s)' % p['element_id'],
                ('' if p['ply'] is None else ' ply %d' % p['ply']) + (
                    '' if p.get('interface') is None else ' (interface %d|%d)' % (p['interface'], p['interface'] + 1)), p['criterion'], p['mode'], _g(p['time']), p['n_below'],
                p['n_elements'], _g(st['required_rf'] or 1.)))
        if st['n_parts'] > len(st['parts']):
            L.append('  ... %d more in summary.json' % (st['n_parts'] - len(st['parts'])))
        L += ['  note: ' + t[:200] for t in st['notes']]
    qs = c.get('quasi_static')
    if qs:
        L.append('quasi-static assessment: %s%s | %s' % (
            qs['verdict'].upper(), (' (%s)' % ', '.join(qs['failed'])) if qs['failed'] else '',
            ', '.join('%s %s' % (k, _g(v, '%.3g')) for k, v in qs['criteria'].items())))
        L.append('  recommendation: ' + qs['recommendation'])
        L += ['  note: ' + t[:200] for t in qs['notes']]
    ch = c.get('checks')
    if ch:
        res = []
        for it in ch['items']:
            if it['result'] == 'info':
                res.append('%s %s (info)' % (it['name'], _g(it['value'], '%.3g')))
            elif it['threshold'] is True:
                res.append('%s %s' % (it['name'], it['result']))
            else:
                res.append('%s %s %s %s %s' % (it['name'], _g(it['value'], '%.3g'), it['op'], _g(it['threshold']),
                                               it['result']))
        L.append('checks %s: %s' % ('PASSED' if ch['passed'] else 'FAILED (%s)' % ', '.join(ch['failed']),
                                    '; '.join(res[:4])))
        if len(res) > 4:
            L.append('       ' + '; '.join(res[4:]))
    if c.get('error'):
        e = c['error']
        L.append('error %s: %s' % (e['type'], e['message']))
        if e.get('where'):
            L.append('  at ' + e['where'])
    ev = c['events']
    cn = ev.get('counts') or {}
    L.append('events %s warnings, %s errors, %s total' % (cn.get('warning', 0), cn.get('error', 0), cn.get('total', 0)))
    for e in ev.get('last', []):
        L.append('  [%s] %s t=%s: %s' % (e['level'], e['type'], _g(e['time']), e['message']))
    L.append('files ' + ', '.join('%s %s' % (k, _size(v)) for k, v in (c.get('files') or {}).items()))
    return '\n'.join(L)


def main(argv=None):
    r"""Command line of ``python -m crashproof.results``

    Parameters
    ----------
    argv : list of str, optional
        Arguments. Default ``None``: those of the process.
    """
    ap = argparse.ArgumentParser(prog='python -m crashproof.results',
                                 description='Compact summary of crashproof run folders (for AI agents)')
    ap.add_argument('runs', nargs='+', help='run folder(s); with --find, parent folders')
    ap.add_argument('--json', action='store_true', help='one JSON object per run (a list for several)')
    ap.add_argument('--events', type=int, default=3, help='last warning/error events shown (3)')
    ap.add_argument('--all-metrics', action='store_true', help='metrics of every history (needs h5py)')
    ap.add_argument('--find', action='store_true', help='summarise every run folder below the given folders')
    ap.add_argument('--validate', action='store_true', help='check the folder against the schema')
    a = ap.parse_args(argv)
    from crashproof.results import Run, list_runs, validate
    dirs = []
    for r in a.runs:
        dirs += list_runs(r) if a.find else [r]
    outs = []
    rc = 0
    for d in dirs:
        try:
            run = Run(d)
            c = compact(run, n_events=a.events, all_metrics=a.all_metrics)
            if a.validate:
                c['schema_problems'] = validate(d)
                rc |= bool(c['schema_problems'])
        except FileNotFoundError as e:
            c = dict(run=d, state='missing', error=str(e))
            rc = 1
        outs.append(c)
    if a.json:
        print(json.dumps(outs[0] if len(outs) == 1 else outs, indent=1, allow_nan=False))
    else:
        for c in outs:
            if c['state'] == 'missing':
                print('run %s: not found' % c['run'])
                continue
            print(text(c))
            if a.validate:
                print('schema: ' + ('valid' if not c['schema_problems'] else '; '.join(c['schema_problems'][:5])))
    return rc


if __name__ == '__main__':
    sys.exit(main())
