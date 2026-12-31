r"""The fuselage drop test 5FR_JOB1 in crashproof beside Abaqus/Explicit: numbers, tables of the page and figures

Usage::

    python drop_5fr.py derive --abaqus double=A.json single=B.json [NAME=C.json ...] --run gpu=curves.json[,status.txt] [NAME=...] [--twin NAME]
    python drop_5fr.py page            # writes the tables of drop_5fr.json into doc/source/fuselage_drop.rst
    python drop_5fr.py figures DIR     # the figures, from drop_5fr.json

``derive`` writes ``drop_5fr.json``, the only file that the page and the figures need. The first run of ``--abaqus`` is the reference (our deck, double
precision), the second the same deck in single precision; the others widen the range of the runs of Abaqus. ``--run`` takes any number of runs of
crashproof, each with a name of its own; the first is the one of the table, and all have a column. All files have the form of ``curves.json`` of
``run_drop.py``; ``status.txt`` of it gives the time of the run.

Notes
-----
Units: s, mm, kg; written are J, kN, m/s, g. All runs get the same rules, on outputs every 1 ms (contact force 0.5 ms); times without a value in a file are left out.

- means over the nodes of a part, times its mass (that of the shells of our deck, for all runs), give the motion of the centre of mass;
- crush: way of the heavy plates that stand for the occupants, less the 35 mm to the first contact;
- acceleration: derivative of the mean velocity; ground force: the contact force on the ground, and from the balance of momentum. Both have the filter
  CFC 60 of SAE J211 (Butterworth, two poles, forwards and backwards, -3 dB at 100 Hz). The times 48 and 58 ms were chosen after a look at the curves;
- ``created``: change of the sum of all energies, with the terms that each code has;
- ``rest``: ``ALLIE`` less ``ALLPD``. Abaqus splits it in elastic and artificial energy, crashproof has all of it in one;
- ``flight``: changes of the energies from 150 to 300 ms, when the section has left the ground;
- energies of parts: kinetic energies are means over the last 50 ms, as the values of single times swing.

Verdict of a difference ``d`` between a run and the reference. ``scatter``: ``|d|`` is at most the scatter, the larger of two differences by round-off alone: Abaqus
in double and single precision, and the first run of crashproof and its ``--twin`` (the same model on another processor) up to the time that both reached. The
second counts for peaks and plastic work only: kinetic energies of an earlier time say nothing about the end. ``above``: larger,
and the value lies outside the range of all runs of Abaqus. ``open``: larger, but inside that range. This is a rule to sort, not a test of
significance: were all runs draws of one distribution, a value would lie outside the range of six others in 2 of 7 cases.
"""
import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.join(HERE, 'drop_5fr.json')
SMALL = os.path.join(HERE, 'small_crush.json')
PAGE = os.path.join(HERE, *3 * ['..'], 'doc', 'source', 'fuselage_drop.rst')
G, GAP, END = 9810., 35., 0.3
MASS = dict(skin=91.6064, stiffeners=54.4765, clips=5.23886, frames=26.52, floor_beams=12.3939, struts=3.55263, long_beams=15.4358, dummies=996.285)
NAMES = dict(clips=('shear_clips',), struts=('floor_struts',), long_beams=('floor_long_beams',), dummies=('dummy_masses',))
#: key: (label, unit, digits after the point)
ROWS = {
    'crush': ('largest crush', 'mm', 1), 'crush_time': ('time of it', 'ms', 0), 'crush_left': ('largest crush, left half', 'mm', 1),
    'crush_right': ('largest crush, right half', 'mm', 1), 'fall': ('largest fall of the centre of mass', 'mm', 1),
    'acc': ('peak acceleration of the heavy plates', 'g', 2), 'acc_left': ('the same, left half', 'g', 2), 'acc_right': ('the same, right half', 'g', 2),
    'force': ('peak ground force, contact', 'kN', 1), 'force_balance': ('peak ground force, balance of momentum', 'kN', 1),
    'force_48': ('ground force at 48 ms, contact', 'kN', 1), 'force_58': ('ground force at 58 ms, contact', 'kN', 1),
    'rebound': ('largest upward velocity of the centre of mass', 'm/s', 3), 'rise': ('rise of the centre of mass from its lowest point to the end', 'mm', 1),
    'internal': ('largest internal energy', 'J', 0), 'plastic': ('plastic work at the end', 'J', 0), 'rest': ('internal energy less plastic work at the end', 'J', 0),
    'kinetic': ('kinetic energy at the end', 'J', 0), 'kinetic_mean': ('kinetic energy, mean of the last 50 ms', 'J', 0),
    'kinetic_mass': ('kinetic energy of the centre of mass at the end', 'J', 1), 'created': ('energy created', 'J', 0)}
#: budget of the flight back: key: (label, energies of Abaqus and sign, the same of crashproof)
FLIGHT = {
    'gravity': ('work of gravity', {'ALLWK': 1}, {'ALLWK': 1}), 'kinetic': ('kinetic energy', {'ALLKE': 1}, {'ALLKE': 1}),
    'internal': ('internal energy', {'ALLIE': 1}, {'ALLIE': 1}), 'viscous': ('viscous dissipation, less the work of the penalties of contact and ties',
                                                                             {'ALLVD': 1, 'ALLPW': -1, 'ALLCW': -1}, {'ALLVD': 1, 'ALLPW': -1})}
START = 0.15
PARTS = ('skin', 'stiffeners', 'clips', 'frames', 'floor_beams', 'struts', 'long_beams')
WORDS = {'scatter': 'within the scatter', 'above': '**above**', 'open': 'open'}


def pick(q, part):
    r"""Entry of a part in a dictionary by sets, whatever the names of the sets in the deck"""
    for n, v in (q or {}).items():
        if re.sub('-1$', '', n.lower().split('.')[-1]) in (part,) + NAMES.get(part, ()):
            return v
    return None


def curve(t, x, at):
    r"""``x`` at the times ``at``; samples without a value are left out"""
    ok = [i for i, v in enumerate(x) if v is not None and t[i] is not None]
    return np.interp(at, np.array([t[i] for i in ok], float), np.array([x[i] for i in ok], float))


def cfc60(x, step):
    r"""Filter CFC 60 for samples every ``step`` seconds"""
    from scipy.signal import butter, filtfilt
    b, a = butter(2, 1.65 * 60 * 2 * step / (np.sqrt(2) - 1) ** 0.25)
    return filtfilt(b, a, x, padlen=12)


def numbers(d, end=END):
    r"""The derived numbers of a run until ``end`` (s) and its curves

    Parameters
    ----------
    d : dict
        Content of ``curves.json``.
    end : float
        Last time that counts.

    Returns
    -------
    values : dict
        The keys of ``ROWS``; ``plastic_PART`` and ``kinetic_PART``. What the file does not have is missing.
    curves : dict
        ``time`` (ms) and the curves of the figures.
    """
    t = np.arange(0, end + 1e-9, 1e-3)
    g = lambda p, side, k: curve(d['time'], pick(d['motion'], p)[side][k], t)
    total = sum(MASS.values())
    U, V = (sum(m * g(p, 'all', k) for p, m in MASS.items()) / total for k in 'UV')
    q, c = {}, {'time': 1e3 * t}
    for side, end_ in (('all', ''), ('left', '_left'), ('right', '_right')):
        u = -g('dummies', side, 'U') - GAP
        a = cfc60(np.gradient(g('dummies', side, 'V'), t), 1e-3) / G
        q['crush' + end_], q['acc' + end_] = u.max(), a.max()
        if not end_:
            q['crush_time'] = 1e3 * t[u.argmax()]
            c['crush'], c['acc'] = np.maximum(u, 0.), a
    q['fall'], q['rebound'], q['rise'] = -U.min(), V.max() / 1e3, U[-1] - U.min()
    q['kinetic_mass'] = 0.5e-6 * total * V[-1] ** 2
    f = cfc60(total * (np.gradient(V, t) + G), 1e-3) / 1e6
    q['force_balance'], c['force_balance'] = f.max(), f
    if 'contact' in d.get('force', {}):
        h = np.arange(0, end + 1e-9, 5e-4)
        f = cfc60(curve(d['force']['contact']['time'], d['force']['contact']['value'], h), 5e-4) / 1e6
        q['force'], c['force'] = f.max(), f[::2]
        q['force_48'], q['force_58'] = f[96], f[116]
    e = {k: (np.array(v['time'], float), np.array(v['value'], float) / 1e6) for k, v in d['energies'].items()}
    at = lambda k, x=end: float(np.interp(x, *e[k]))
    if end >= END:
        for k, (_, abaqus, here) in FLIGHT.items():
            q['flight_' + k] = sum(w * (at(n) - at(n, START)) for n, w in (abaqus if 'ALLCW' in e else here).items() if n in e)
    late = np.arange(max(end - 0.05, 0.), end + 1e-9, 5e-3)
    q['internal'] = e['ALLIE'][1][e['ALLIE'][0] <= end + 1e-6].max()
    q['plastic'], q['rest'], q['kinetic'] = at('ALLPD'), at('ALLIE') - at('ALLPD'), at('ALLKE')
    q['kinetic_mean'], q['created'] = float(np.mean(np.interp(late, *e['ALLKE']))), at('ETOTAL') - at('ETOTAL', 0.)
    for k, n in (('kinetic', 'ALLKE'), ('plastic', 'ALLPD'), ('internal', 'ALLIE')):
        c[k] = np.interp(t, *e[n])
    for p in MASS:
        s = pick(d.get('set_energies'), p)
        for k, n in (('plastic', 'ALLPD'), ('kinetic', 'ALLKE')):
            if s and n in s and not (k == 'plastic' and p == 'dummies'):
                y = np.interp(late, s[n]['time'], np.array(s[n]['value'], float) / 1e6)
                q['%s_%s' % (k, p)] = float(y[-1] if k == 'plastic' else y.mean())
    c['kinetic_clips'] = np.interp(t, *[np.array(x, float) for x in (s['time'], s['value'])]) / 1e6 if (s := (pick(d.get('set_energies'), 'clips') or {}).get('ALLKE')) else None
    return q, {k: v for k, v in c.items() if v is not None}


def twins(q, key):
    r"""Difference of the first run and its twin at their common end, where it counts (module Notes), else ``None``"""
    if not q.get('twin') or not (key.startswith(('crush', 'acc', 'force', 'plastic')) or key in ('fall', 'internal')) or key == 'crush_time':
        return None
    a, b = (q['common'][n].get(key) for n in (q['runs'][0], q['twin']))
    return None if None in (a, b) else b - a


def verdict(value, double, single, others, twin=None):
    r"""``scatter``, ``above`` or ``open`` (module Notes); ``None`` where a value is missing"""
    if None in (value, double, single):
        return None
    if abs(value - double) <= max(abs(single - double), abs(twin or 0.)):
        return 'scatter'
    r = [double, single] + [x for x in others if x is not None]
    return 'open' if min(r) <= value <= max(r) else 'above'


def cost(path):
    r"""Increments, seconds and version of the search from ``status.txt`` of ``run_drop.py``; only for a run from time 0 to its end"""
    with open(path) as f:
        s = f.read()
    m = re.findall(r'^end: increment (\d+), time (\S+), (\d+) s', s, re.M)
    return dict(increments=int(m[-1][0]), seconds=int(m[-1][2])) if m and 'continues from' not in s else {}


def derive(abaqus, runs, twin=None):
    r"""Content of ``drop_5fr.json`` from lists of ``(name, path[, status])``"""
    out = dict(end_ms=1e3 * END, abaqus=[n for n, *_ in abaqus], runs=[n for n, *_ in runs], twin=twin, values={}, common={}, cost={}, curves={}, last_ms={})
    data = {}
    for n, *p in abaqus + runs:
        with open(p[0]) as f:
            data[n] = json.load(f)
        out['last_ms'][n] = round(1e3 * data[n]['time'][-1], 1)
        if len(p) > 1:
            out['cost'][n] = cost(p[1])
    short = min(out['last_ms'][n] for n in out['runs']) / 1e3
    out['common_ms'] = round(1e3 * short, 1)
    for n, d in data.items():
        if out['last_ms'][n] >= 1e3 * END - 1e-6:
            q, c = numbers(d)
            out['values'][n] = q
        else:
            c = numbers(d, out['last_ms'][n] / 1e3)[1]
        if n in out['abaqus'][:2] + out['runs']:
            out['curves'][n] = c
        if short < END:
            out['common'][n] = numbers(d, short)[0]
    five = lambda x: {k: five(v) for k, v in x.items()} if isinstance(x, dict) else [five(v) for v in x] if isinstance(x, (list, np.ndarray)) \
        else float('%.5g' % x) if isinstance(x, (float, np.floating)) else x
    return five(out)


def rst(head, rows, widths):
    r"""Lines of a list table"""
    L = ['.. list-table::', '    :header-rows: 1', '    :widths: ' + ' '.join(map(str, widths)), '']
    for r in [head] + rows:
        L += [('    * - ' if i == 0 else '      - ') + x for i, x in enumerate(r)]
    return L + ['']


def tables(q):
    r"""``{name: lines}`` of the tables of the page"""
    ref, twin, *others = q['abaqus']
    whole = [r for r in q['runs'] if r in q['values']]
    v = q['values']
    show = lambda x, n: '-' if x is None else ('%.*f' % (n, x)).replace('-0', '0' if abs(x) < 0.5 * 10 ** -n else '-0')
    get = lambda n, k, src=v: src[n].get(k)

    def row(label, unit, n, k):
        d = twins(q, k)
        a, b, six = get(ref, k), get(twin, k), [get(x, k) for x in q['abaqus'] if get(x, k) is not None]
        r = ['%s, %s' % (label, unit)]
        for x in whole:
            r += [show(get(x, k), n), '%+.*f' % (n, get(x, k) - a), WORDS[verdict(get(x, k), a, b, [get(y, k) for y in others], d)]]
        return r[:2] + [show(a, n)] + r[2:4] + ['%+.*f' % (n, b - a), '-' if d is None else '%+.*f' % (n, d), '%s to %s' % (show(min(six), n), show(max(six), n))] + r[4:]
    head = ['', 'crashproof (%s)' % whole[0], 'Abaqus, double', 'difference', 'verdict', 'round-off: Abaqus, single less double', 'round-off: crashproof, %s less %s' % (q['twin'], whole[0]), 'range of Abaqus']
    for x in whole[1:]:
        head += ['crashproof (%s)' % x, 'difference', 'verdict']
    wide = [28, 11, 11, 11, 13, 11, 11, 16] + [11, 11, 13] * (len(whole) - 1)
    out = {'whole': rst(head, [row(*ROWS[k], k) for k in ROWS], wide)}
    out['parts'] = rst(head, [row(w + p.replace('_', ' '), 'J', n, '%s_%s' % (k, p)) for k, w, n in (('plastic', 'plastic work, ', 0), ('kinetic', 'kinetic energy, ', 1))
                              for p in PARTS], wide)
    names = whole + q['abaqus']
    out['flight'] = rst([''] + ['crashproof (%s)' % r for r in whole] + ['Abaqus, %s' % n.replace('_', ', ') for n in q['abaqus']],
                        [[FLIGHT[k][0] + ', J'] + ['%+.0f' % v[n]['flight_' + k] for n in names] for k in FLIGHT], [30] + [10] * len(names))
    if q['common']:
        c = q['common']
        names = q['runs'] + [ref, twin]
        keys = ['crush', 'fall', 'acc', 'force', 'internal', 'plastic', 'kinetic_mean', 'created'] + ['plastic_' + p for p in PARTS] + ['kinetic_' + p for p in PARTS]
        label = lambda k: '%s, %s' % ROWS[k][:2] if k in ROWS else k.replace('plastic_', 'plastic work, ').replace('kinetic_', 'kinetic energy, ').replace('_', ' ') + ', J'
        digits = lambda k: ROWS[k][2] if k in ROWS else 1 if k.startswith('kinetic') else 0
        out['common'] = rst([''] + ['crashproof (%s)' % r for r in q['runs']] + ['Abaqus, double', 'Abaqus, single'],
                            [[label(k)] + [show(c[n].get(k), digits(k)) for n in names] for k in keys], [40] + [15] * len(names))
    return out


def small():
    r"""Tables of the small model: ``small_ring``, ``small_flight``, ``small_crush`` and ``small_ties`` from ``small_crush.json``"""
    with open(SMALL) as f:
        q = json.load(f)
    order = lambda d: sorted(d, key=lambda n: (not n.startswith('as the reader'), n.startswith('Abaqus'), n))
    code = lambda n: n if n.startswith('as the reader') else re.sub('^(Abaqus )?([^,]*)', lambda m: ('Abaqus, ' if m.group(1) else '') + '``%s``' % m.group(2), n)
    out = {}
    for k, n in (('ring', 2), ('flight', 3)):
        t = [x[0] for x in next(iter(q[k].values()))]
        out['small_' + k] = rst(['time, ms'] + ['%g' % x for x in t], [[code(o)] + ['%.*f' % (n, x[1]) for x in q[k][o]] for o in order(q[k])], [24] + [8] * len(t))
    span = lambda L, k, n: ' to '.join(dict.fromkeys('%.*f' % (n, f(x[k] for x in L)) for f in (min, max)))
    out['small_crush'] = rst(['', 'seeds', 'plastic work, columns, J', 'plastic work, clips, J', 'time of the stop, ms', 'rebound, m/s', 'energy to the contact, J'],
                       [[code(o), str(len(L))] + [span(L, k, n) for k, n in (('plastic_columns', 0), ('plastic_clips', 0), ('stop', 1), ('rebound', 2), ('contact', 0))]
                        for o in order(q['crush']) for L in [q['crush'][o]]], [24, 8, 18, 18, 16, 16, 16])
    say = {'': 'as in the deck', 'ties=node': 'ties node to surface', 'skin=held': 'lower sheet held', 'skin=held contact=none': 'lower sheet held, no contact'}
    who = {'former': 'crashproof, former ties', 'crashproof': 'crashproof', 'Abaqus': 'Abaqus'}
    out['small_ties'] = rst(['', '', 'seeds', 'plastic work, clips, J', 'plastic work, columns, J', 'plastic work, all, J', 'rebound, m/s'],
                       [[say[o], who[c], str(len(L))] + [span(L, k, n) for k, n in (('plastic_clips', 0), ('plastic_columns', 0), ('plastic', 0), ('rebound', 2))]
                        for o in ('skin=held contact=none', 'skin=held', '', 'ties=node') for c in who if c in q['ties'][o] for L in [q['ties'][o][c]]], [24, 22, 8, 18, 18, 18, 14])
    return out


def page(text, q):
    r"""The page with the tables of ``q`` and of the small model between its marks ``.. table NAME`` and ``.. end NAME``"""
    for n, L in {**tables(q), **small()}.items():
        text, k = re.subn(r'(\.\. table %s\n\n).*?(?=\.\. end %s\n)' % (n, n), lambda m: m.group(1) + '\n'.join(L) + '\n', text, flags=re.S)
        if k != 1:
            raise SystemExit('the page has %d places for the table %s' % (k, n))
    return text


def figures(q, folder):
    r"""``fuselage_drop_curves.png`` (motion, force and energies) and ``fuselage_drop_parts.png`` (differences of the parts against the scatter)"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#666666', 'text.color': '#191919',
                         'axes.labelcolor': '#666666', 'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6})
    ref, twin = q['abaqus'][:2]
    whole = [r for r in q['runs'] if r in q['values']]
    look = {ref: dict(color='#191919', lw=2), twin: dict(color='#9c9c9c', lw=1.5)}
    look.update({r: dict(color=c, lw=1.8) for r, c in zip(whole, ('#257de0', '#f47230', '#00b894'))})
    label = {ref: 'Abaqus, double precision', twin: 'Abaqus, single precision', **{r: 'crashproof (%s)' % r for r in whole}}
    fig, ax = plt.subplots(3, 2, figsize=(9.5, 8.4), sharex=True, constrained_layout=True)
    for a, (k, title) in zip(ax.flat, (('crush', 'Crush, mm'), ('acc', 'Acceleration of the heavy plates, CFC 60, g'), ('force', 'Ground force, CFC 60, kN'),
                                       ('plastic', 'Plastic work, kJ'), ('kinetic', 'Kinetic energy, J, logarithmic'), ('kinetic_clips', 'Kinetic energy of the clips, J, logarithmic'))):
        for n in [twin, ref] + whole:
            c = q['curves'][n]
            if k in c:
                a.plot(c['time'], np.array(c[k]) / (1e3 if k == 'plastic' else 1.), label=label[n], **look[n])
        a.set_title(title, loc='left', fontsize=9.5, color='#191919')
        if 'logar' in title:
            a.set_yscale('log')
        a.set_xlim(0, q['end_ms'])
    for a in ax[-1]:
        a.set_xlabel('time, ms')
    h, names = ax[0, 0].get_legend_handles_labels()
    fig.legend(h[::-1], names[::-1], loc='outside upper left', ncols=len(h), frameon=False)
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, 'fuselage_drop_curves.png'), dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6), constrained_layout=True)
    for a, k, title in zip(ax, ('plastic', 'kinetic'), ('Plastic work at 300 ms against Abaqus in double precision, %', 'Kinetic energy, mean of 250 to 300 ms, J')):
        for i, p in enumerate(PARTS):
            base = q['values'][ref]['%s_%s' % (k, p)]
            f = (lambda x: 100 * (x / base - 1)) if k == 'plastic' else (lambda x: x)
            six = [f(y) for n in q['abaqus'] if (y := q['values'][n].get('%s_%s' % (k, p))) is not None]
            a.plot([min(six), max(six)], [i, i], color='#c9c9c9', lw=7, solid_capstyle='round', label='range of the runs of Abaqus' if i == 0 else None)
            a.plot(f(base), i, 'o', color='#191919', ms=6, label=label[ref] if i == 0 else None)
            for r in whole:
                a.plot(f(q['values'][r]['%s_%s' % (k, p)]), i, 'D', color=look[r]['color'], ms=7, mec='white', mew=1, label=label[r] if i == 0 else None)
        a.set_yticks(range(len(PARTS)), [p.replace('_', ' ') for p in PARTS])
        a.invert_yaxis()
        a.grid(axis='y', visible=False)
        a.set_title(title, loc='left', fontsize=9.5, color='#191919')
    h, names = ax[0].get_legend_handles_labels()
    fig.legend(h, names, loc='outside lower left', ncols=len(h), frameon=False)
    fig.savefig(os.path.join(folder, 'fuselage_drop_parts.png'), dpi=130)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=['derive', 'page', 'figures'])
    p.add_argument('folder', nargs='?', default=os.path.join(os.path.dirname(PAGE), 'figures'))
    p.add_argument('--abaqus', nargs='+', metavar='NAME=FILE', default=[])
    p.add_argument('--run', nargs='+', metavar='NAME=FILE[,STATUS]', default=[])
    p.add_argument('--twin', help='name of the run that is the first one again on another processor')
    p.add_argument('--store', default=STORE)
    a = p.parse_args(argv)
    if a.what == 'derive':
        split = lambda L: [(x.split('=', 1)[0], *x.split('=', 1)[1].split(',')) for x in L]
        if len(a.abaqus) < 2 or not a.run:
            p.error('derive needs two runs of Abaqus or more and one of crashproof')
        q = derive(split(a.abaqus), split(a.run), a.twin)
        with open(a.store, 'w') as f:
            json.dump(q, f, separators=(',', ':'), sort_keys=True)
        return 0
    with open(a.store) as f:
        q = json.load(f)
    if a.what == 'figures':
        figures(q, a.folder)
        return 0
    with open(PAGE, encoding='utf-8') as f:
        text = page(f.read(), q)
    with open(PAGE, 'w', encoding='utf-8') as f:
        f.write(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
