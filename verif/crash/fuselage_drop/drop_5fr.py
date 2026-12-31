r"""The fuselage drop test 5FR_JOB1 in crashproof beside Abaqus/Explicit: numbers, tables of the page and figures

Usage::

    python drop_5fr.py derive --abaqus double=A.json single=B.json [NAME=C.json ...] --run gpu=curves.json[,status.txt] cpu=curves.json[,status.txt] --twin cpu
                              [--other NAME=D.json ...] [--keep NAME ...] [--seconds double=S single=S]
    python drop_5fr.py page            # writes the tables of drop_5fr.json into doc/source/fuselage_drop.rst
    python drop_5fr.py figures DIR     # the figures, from drop_5fr.json

``derive`` writes ``drop_5fr.json``, the only file that the page and the figures need. The first two runs of ``--abaqus`` are our deck in double and in single
precision, the others the deck of the data set. The first of ``--run`` and its ``--twin`` are the same model in crashproof on two processors; more runs get a
column each. ``--other`` runs (another model or another version) and those of ``--keep``, whose numbers are taken from the former ``drop_5fr.json``, are in no
table; sentences of the page quote them. ``--seconds`` are the times of runs of Abaqus. All files have the form of ``curves.json`` of ``run_drop.py``;
``status.txt`` of it gives the time of the run.

Notes
-----
Units: s, mm, kg; written are J, kN, m/s, g. All runs get the same rules, on outputs every 1 ms (contact force 0.5 ms); times without a value in a file are left out.

- means over the nodes of a part, times its mass (that of the shells of our deck, for all runs), give the motion of the centre of mass;
- crush: way of the heavy plates that stand for the occupants, less the 35 mm to the first contact;
- acceleration: derivative of the mean velocity; ground force: the contact force on the ground, and from the balance of momentum. Both have the filter
  CFC 60 of SAE J211 (Butterworth, two poles, forwards and backwards, -3 dB at 100 Hz);
- first plateau and minimum of the ground force (``first_drop``): from the time when the filtered force first exceeds half of its peak to the time of the peak, the two
  values between which it falls most. Each run has its own times. The rule names no time, but it was written when the curves were known;
- ``summary['force_apart']``: largest difference, at any time, between the mean curves of the two pairs (with its time, its percentage of the mean of Abaqus then, and the
  difference within each pair at that time), and the largest difference within a pair at any time;
- ``created``: change of the sum of all energies, with the terms that each code has;
- ``rest``: ``ALLIE`` less ``ALLPD``. Abaqus splits it in elastic and artificial energy, crashproof has all of it in one;
- ``viscous``: ``ALLVD`` less the work of the penalties of contact and ties, ``ALLPW`` and ``ALLCW``: the codes book the damping of the contact in different
  terms, the sum is comparable. Then ``start + gravity + created = plastic + rest + viscous + kinetic``;
- energies of parts: kinetic energies are means over the last 50 ms, as the values of single times swing; ``kinetic_mass`` is that of the centre of mass at the
  end, ``kinetic_mass_mean`` its mean over the last 50 ms.

``summary`` compares the mean of the pair of crashproof with the mean of the pair of Abaqus. The scatter is the larger of the two differences within a pair: equal
models, other rounding. ``ratio`` is the difference over the scatter. This sorts, it is no test of significance: were all four values draws of one normal
distribution, the ratio would be above 1 in 22 % of the cases (``chance``, by simulation).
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
STRUT = os.path.join(HERE, 'strut.json')
PAGE = os.path.join(HERE, *3 * ['..'], 'doc', 'source', 'fuselage_drop.rst')
G, GAP, END = 9810., 35., 0.3
MASS = dict(skin=91.6064, stiffeners=54.4765, clips=5.23886, frames=26.52, floor_beams=12.3939, struts=3.55263, long_beams=15.4358, dummies=996.285)
NAMES = dict(clips=('shear_clips',), struts=('floor_struts',), long_beams=('floor_long_beams',), dummies=('dummy_masses',))
#: key: (label, unit, digits after the point)
ROWS = {
    'crush': ('largest crush', 'mm', 1), 'crush_left': ('largest crush, left half', 'mm', 1),
    'crush_right': ('largest crush, right half', 'mm', 1),
    'acc': ('peak acceleration of the heavy plates', 'g', 2),
    'force': ('peak ground force', 'kN', 1), 'force_balance': ('the same from the balance of momentum', 'kN', 1),
    'force_first': ('ground force, top of the first plateau', 'kN', 1), 'force_low': ('ground force, minimum between plateau and peak', 'kN', 1),
    'rebound': ('largest velocity upwards, centre of mass', 'm/s', 2), 'rise': ('rise after the lowest point, centre of mass', 'mm', 0),
    'plastic': ('plastic work at the end', 'J', 0), 'kinetic_mean': ('kinetic energy, mean of the last 50 ms', 'J', 0),
    'created': ('energy created', 'J', 0)}
#: where the energy comes from and where it is at the end
BUDGET = {'start': 'in: kinetic energy at the start', 'gravity': 'in: work of gravity', 'created': 'in: energy created', 'plastic': 'out: plastic work', 'rest': 'out: elastic and artificial energy',
          'viscous': 'out: viscous forces, contact and ties', 'kinetic': 'out: kinetic energy at the end'}
START = 0.15
PARTS = ('skin', 'stiffeners', 'clips', 'frames', 'floor_beams', 'struts', 'long_beams')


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


def first_drop(f):
    r"""Indices ``i < j`` of the first plateau and of the minimum after it: the largest fall ``f[i] - f[j]`` between the first value above half of the peak and the peak"""
    top = int(np.argmax(f))
    a = int(np.argmax(f > 0.5 * f[top]))
    x = f[a:top + 1]
    j = int(np.argmax(np.maximum.accumulate(x) - x))
    return a + int(np.argmax(x[:j + 1])), a + j


def force_apart(c, here, there):
    r"""Largest difference between the mean filtered ground forces of two pairs of runs, and within the pairs (module Notes)"""
    t, f = c[here[0]]['time'], {n: np.asarray(c[n]['force']) for n in (*here, *there)}
    mean, inside = [(f[a] + f[b]) / 2 for a, b in (here, there)], [abs(f[a] - f[b]) for a, b in (here, there)]
    i = int(np.argmax(abs(mean[0] - mean[1])))
    out = dict(difference=mean[0][i] - mean[1][i], ms=float(t[i]), percent=100 * (mean[0][i] / mean[1][i] - 1))
    for n, x in zip(('crashproof', 'abaqus'), inside):
        out.update({n + '_then': x[i], n: x.max(), n + '_ms': float(t[x.argmax()])})
    return out


def numbers(d):
    r"""The derived numbers of a run and its curves

    Parameters
    ----------
    d : dict
        Content of ``curves.json``.

    Returns
    -------
    values : dict
        The keys of ``ROWS`` and ``BUDGET``, some more that sentences of the page quote; ``plastic_PART`` and ``kinetic_PART``. What the file does not have is missing.
    curves : dict
        ``time`` (ms) and the curves of the figures.
    """
    end = END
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
    q['kinetic_mass_mean'] = 0.5e-6 * total * float(np.mean(V[t >= end - 0.05 - 1e-9][::5] ** 2))
    f = cfc60(total * (np.gradient(V, t) + G), 1e-3) / 1e6
    q['force_balance'], c['force_balance'] = f.max(), f
    if 'contact' in d.get('force', {}):
        h = np.arange(0, end + 1e-9, 5e-4)
        f = cfc60(curve(d['force']['contact']['time'], d['force']['contact']['value'], h), 5e-4) / 1e6
        q['force'], c['force'] = f.max(), f[::2]
        i, j = first_drop(f)
        q['force_first'], q['force_first_ms'], q['force_low'], q['force_low_ms'] = f[i], 1e3 * h[i], f[j], 1e3 * h[j]
    e = {k: (np.array(v['time'], float), np.array(v['value'], float) / 1e6) for k, v in d['energies'].items()}
    at = lambda k, x=end: float(np.interp(x, *e[k]))
    viscous = lambda x: sum(w * at(n, x) for n, w in (('ALLVD', 1), ('ALLPW', -1), ('ALLCW', -1)) if n in e)
    q['start'], q['gravity'], q['viscous'], q['viscous_flight'] = at('ALLKE', 0.), at('ALLWK'), viscous(end), viscous(end) - viscous(START)
    q['plastic_100'], q['plastic_flight'] = at('ALLPD', 0.1), at('ALLPD') - at('ALLPD', START)
    late = np.arange(end - 0.05, end + 1e-9, 5e-3)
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
                if (k, p) == ('plastic', 'struts'):
                    q['plastic_struts_60'] = float(np.interp(0.06, s[n]['time'], np.array(s[n]['value'], float) / 1e6))
    return q, c


def compare(here, there):
    r"""Difference of the means of two pairs of equal runs (here less there), in percent of ``there``, the scatter and their ratio (module Notes)"""
    d, scatter = float(np.mean(here) - np.mean(there)), max(abs(here[1] - here[0]), abs(there[1] - there[0]))
    return dict(difference=d, percent=100 * d / abs(np.mean(there)), scatter=scatter, ratio=abs(d) / scatter if scatter else None)


def chance(n=1000000):
    r"""Percentage of the cases in which ``ratio`` is above 1 although all four values are from one normal distribution"""
    x = np.random.default_rng(0).normal(size=(4, n))
    return 100 * float(np.mean(abs(x[0] + x[1] - x[2] - x[3]) / 2 > np.maximum(abs(x[0] - x[1]), abs(x[2] - x[3]))))


def cost(path):
    r"""Increments and seconds from ``status.txt`` of ``run_drop.py``; only for a run from time 0 to its end"""
    with open(path) as f:
        s = f.read()
    m = re.findall(r'^end: increment (\d+), time (\S+), (\d+) s', s, re.M)
    return dict(increments=int(m[-1][0]), seconds=int(m[-1][2])) if m and 'continues from' not in s else {}


def derive(abaqus, runs, twin, other=(), kept=None, seconds=None):
    r"""Content of ``drop_5fr.json`` from lists of ``(name, path[, status])``; ``kept`` ``{name: values}`` and ``seconds`` ``{name: s}`` are taken as they are"""
    out = dict(end_ms=1e3 * END, abaqus=[n for n, *_ in abaqus], runs=[n for n, *_ in runs], twin=twin, values=dict(kept or {}), curves={}, summary={},
               cost={n: dict(seconds=int(s)) for n, s in (seconds or {}).items()})
    for n, *p in [*abaqus, *runs, *other]:
        with open(p[0]) as f:
            d = json.load(f)
        if d['time'][-1] < END - 1e-6:
            raise SystemExit('%s ends at %g s, not at %g s' % (n, d['time'][-1], END))
        out['values'][n], c = numbers(d)
        if n in out['abaqus'][:2] + out['runs']:
            out['curves'][n] = c
        elif n in [x for x, *_ in other]:
            out['curves'][n] = {k: c[k] for k in ('time', 'kinetic')}
        if len(p) > 1:
            out['cost'][n] = cost(p[1])
    v, pairs = out['values'], dict(crashproof=(out['runs'][0], twin), abaqus=out['abaqus'][:2])
    both = {k: [[v[n][k] for n in p] for p in pairs.values()] for k in v[twin] if all(k in v[n] for p in pairs.values() for n in p)}
    for k, (a, b) in both.items():
        for m, x in {**compare(a, b), 'crashproof': np.mean(a), 'abaqus': np.mean(b)}.items():
            out['summary'].setdefault(m, {})[k] = x
    # largest difference of the internal energies within a pair, at any time
    for m, (a, b) in pairs.items():
        x = abs(out['curves'][a]['internal'] - out['curves'][b]['internal'])
        out['summary'].setdefault('apart', {}).update({m: x.max(), m + '_ms': float(out['curves'][a]['time'][x.argmax()])})
    out['summary']['force_apart'] = force_apart(out['curves'], *pairs.values())
    more = [v[n]['crush'] for n in out['abaqus'][2:] if n in v]
    if more:
        out['summary']['data_set'] = dict(crush=np.mean(more) - out['summary']['abaqus']['crush'])
    out['summary']['rule'] = dict(chance=chance())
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
    v, s, runs = q['values'], q['summary'], q['runs'] + q['abaqus'][:2]
    name = dict(zip(q['abaqus'], ('Abaqus, double', 'Abaqus, single')))
    show = lambda x, n: 'none' if x is None else ('%.*f' % (n, x)).replace('-0', '0' if abs(x) < 0.5 * 10 ** -n else '-0')
    heads = lambda L: [name.get(n, 'crashproof, %s' % n.upper()) for n in L]

    def row(label, unit, n, k):
        r = s['ratio'][k]
        data = [v[x][k] for x in q['abaqus'][2:] if k in v[x]]
        both = lambda p: ' / '.join(show(v[x][k], n) for x in p)
        return ['%s, %s' % (label, unit), both(pairs[0]), both(pairs[1])] + [show(v[x].get(k), n) for x in more] + ['%+.*f (%+.1f\u00a0%%)' % (n, s['difference'][k], s['percent'][k]), ('**%.1f**' if r > 1 else '%.1f') % r,
                                                                                   ' to '.join(dict.fromkeys(show(f(data), n) for f in (min, max))) if data else 'not in the file']
    pairs, more = ((q['runs'][0], q['twin']), q['abaqus'][:2]), [x for x in q['runs'][1:] if x != q['twin']]
    head = ['', 'crashproof, %s / %s' % tuple(x.upper() for x in pairs[0]), 'Abaqus, double / single'] + heads(more) + ['difference of the means', 'difference / scatter', 'Abaqus, deck of the data set']
    wide = [28, 17, 17] + [10] * len(more) + [16, 10, 12]
    out = {'whole': rst(head, [row(*ROWS[k], k) for k in ROWS], wide), 'parts': rst(head, [row(p.replace('_', ' '), 'J', 0, 'plastic_' + p) for p in PARTS], wide)}
    out['budget'] = rst([''] + heads(runs) + ['difference of the means'], [[w + ', J'] + [show(v[x][k], 0) for x in runs] + [('%+.0f' % s['difference'][k]).replace('-0', '0')] for k, w in BUDGET.items()],
                        [34] + [12] * len(runs) + [14])
    where = dict(gpu='one slice (1g.10gb) of an A100 GPU', cpu='8 threads', double='8 threads', single='8 threads')
    known = [n for n in runs if q['cost'].get(n)]
    out['cost'] = rst(['', 'processor', 'time, s'], [['%s%s' % (heads([n])[0], ', double precision' if n in q['runs'] else ' precision'), where.get(n, '-'), str(q['cost'][n]['seconds'])] for n in known], [40, 40, 20])
    return out


def small():
    r"""Table ``small_ties`` of the small model and the numbers of the sentences about it, from ``small_crush.json``"""
    with open(SMALL) as f:
        q = json.load(f)['ties']
    span = lambda L, k, n: ' to '.join(dict.fromkeys('%.*f' % (n, f(x[k] for x in L)) for f in (min, max)))
    say = {'': 'ties as in the deck', 'skin=held': 'the same, lower sheet held', 'ties=node': 'ties node to surface'}
    table = rst(['', '', 'runs', 'plastic work, clips, J', 'plastic work, columns, J', 'plastic work, all, J', 'rebound, m/s'],
                [[w, c, str(len(q[o][c]))] + [span(q[o][c], k, n) for k, n in (('plastic_clips', 0), ('plastic_columns', 0), ('plastic', 0), ('rebound', 2))]
                 for o, w in say.items() for c in ('crashproof', 'Abaqus')], [26, 14, 8, 16, 18, 18, 14])
    mean = lambda o, c, k: np.mean([x[k] for x in q[o][c]])
    percent = {n: {k: float(100 * (mean(o, 'crashproof', k) / mean(o, 'Abaqus', k) - 1)) for k in ('plastic_clips', 'plastic_columns', 'plastic')} for o, n in (('', 'deck'), ('skin=held', 'held'), ('ties=node', 'node'))}
    return {'small_ties': table}, percent


def struts():
    r"""Table ``struts`` of the frame bay and the numbers of the sentences about it, from ``strut.json`` (``strut.py``)"""
    with open(STRUT) as f:
        q = json.load(f)
    r = q['runs']
    say = dict(deck='as the deck', deck_moved='nodes moved by 1e-6 mm', imperfect_1='nodes moved by 0.01 mm, 1', imperfect_2='the same, 2', imperfect_3='the same, 3', node='ties node to surface',
               single='no node tied twice', single_imperfect='the same, nodes moved by 0.01 mm')
    show = lambda c, k, n: ['-' if p not in r[c] else '%.*f' % (n, r[c][p][k]) if k in r[c][p] else 'after 57' for p in ('abaqus', 'crashproof', 'added_mass')]
    head = ['', 'strut starts to fold, ms: Abaqus', 'crashproof', 'with added mass', 'plastic work at 26 ms, J: Abaqus', 'crashproof', 'with added mass']
    table = rst(head, [[w] + show(c, 'start', 1) + show(c, 'plastic_26', 0) for c, w in say.items()], [28, 12, 12, 12, 12, 12, 12])
    percent = lambda c, p, k: 100 * (r[c][p][k] / r[c]['abaqus'][k] - 1)
    starts = [r[c]['crashproof']['start'] for c in say if c != 'node']
    alone = [v['crashproof']['start'] - v['abaqus']['start'] for c, v in r.items() if c.startswith('strut') and 'start' in v['abaqus']]
    m, w = q['mass'], q['whole']
    every = [r[c]['abaqus']['start'] for c in say if c != 'node']
    n = dict(clips=dict(deck=-percent('deck', 'crashproof', 'clips_10'), single=abs(percent('single', 'added_mass', 'clips_10'))),
             bay=dict(deck=-percent('deck', 'crashproof', 'plastic_26'), node=abs(percent('node', 'crashproof', 'plastic_26')), tie_3=abs(percent('bay_tie_3', 'crashproof', 'plastic_26')),
                      later=r['deck']['crashproof']['start'] - r['deck']['abaqus']['start'], node_later=r['node']['crashproof']['start'] - r['node']['abaqus']['start'],
                      least=min(starts), most=max(starts), abaqus_least=min(every), abaqus_most=max(every)),
             drop=dict(first=w['early'][0], later=w['early'][1]),
             alone=dict(cases=len(alone), apart=max(map(abs, alone)), slow_abaqus=q['peak']['slow'][0], slow_here=q['peak']['slow'][1]),
             mass=dict(tie_3=m['TIE3'][0], tie_3_here=m['TIE3'][1], twice=m['TIE4_TIE5'][0], twice_here=m['TIE4_TIE5'][1], added=w['added'], clips=w['clips'], added_clips=w['added_clips'], energy=w['energy'],
                       joints=10 * (m['all'][0] - m['all'][1]), sum=w['energy'] + 10 * (m['all'][0] - m['all'][1]), inertia=q['constraint'] / (0.5 * 9.14 ** 2), constraint=10 * q['constraint'],
                       constraint_double=w['constraint'][0], constraint_single=w['constraint'][1]))
    return dict(struts=table), n


def page(text, q):
    r"""The page with the tables of ``q`` and of the small model between its marks ``.. table NAME`` and ``.. end NAME``"""
    for n, L in {**tables(q), **small()[0], **struts()[0]}.items():
        text, k = re.subn(r'(\.\. table %s\n\n).*?(?=\.\. end %s\n)' % (n, n), lambda m: m.group(1) + '\n'.join(L) + '\n', text, flags=re.S)
        if k != 1:
            raise SystemExit('the page has %d places for the table %s' % (k, n))
    return text


def figures(q, folder):
    r"""``fuselage_drop_motion.png`` (crush, acceleration and ground force), ``fuselage_drop_plastic.png`` (the plastic work that is missing, in time and by parts) and
    ``fuselage_drop_vibration.png`` (kinetic energy, with a run of Abaqus without bulk viscosity)"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ink, soft = '#191919', '#555555'
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': soft, 'text.color': ink, 'axes.labelcolor': soft,
                         'xtick.color': soft, 'ytick.color': soft, 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6})
    double, single = q['abaqus'][:2]
    pair = [q['runs'][0], q['twin']]
    runs = [single, double] + pair
    look = {double: dict(color=ink, lw=2), single: dict(color='#9c9c9c', lw=2), pair[0]: dict(color='#257de0', lw=1.8), pair[1]: dict(color='#f47230', lw=1.8)}
    label = {double: 'Abaqus, double', single: 'Abaqus, single', **{r: 'crashproof, %s' % r.upper() for r in pair}}
    c = q['curves']
    os.makedirs(folder, exist_ok=True)

    def save(fig, ax, name, columns=4):
        h, n = ax.get_legend_handles_labels()
        fig.legend(h, n, loc='outside upper left', ncols=columns, frameon=False)
        fig.savefig(os.path.join(folder, 'fuselage_drop_%s.png' % name), dpi=130)
        plt.close(fig)
    title = lambda a, x: a.set_title(x, loc='left', fontsize=10.5, color=ink)

    fig, ax = plt.subplots(3, 1, figsize=(8, 8.2), sharex=True, constrained_layout=True)
    for a, (k, x) in zip(ax, (('crush', 'Crush, mm'), ('acc', 'Acceleration of the heavy plates, g'), ('force', 'Ground force, kN'))):
        for n in runs:
            a.plot(c[n]['time'], c[n][k], label=label[n], **look[n])
        title(a, x)
    for n in runs:                                                                 # first plateau and minimum of each run
        for k in ('first', 'low'):
            ax[2].plot(q['values'][n]['force_%s_ms' % k], q['values'][n]['force_' + k], 'o', color=look[n]['color'], ms=7, mec='white', mew=1, zorder=5)
    x, top = q['summary']['force_apart']['ms'], 1.12 * ax[2].get_ylim()[1]
    ax[2].axvline(x, color=soft, lw=1, ls=(0, (6, 4)), zorder=0)
    ax[2].text(x - 1, top, 'largest difference, %.0f ms' % x, ha='right', va='top', color=soft, fontsize=9)
    ax[2].set(xlim=(0, 200), ylim=(None, top), xlabel='time, ms')
    save(fig, ax[0], 'motion')

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    base = np.array(c[double]['plastic'])
    ax[0].axhline(0, color=ink, lw=2, label=label[double])
    for n in [single] + pair:
        ax[0].plot(c[n]['time'], np.array(c[n]['plastic']) - base, label=label[n], **look[n])
    title(ax[0], 'Plastic work less that of Abaqus in double precision, J')
    ax[0].set(xlim=(0, q['end_ms']), xlabel='time, ms')
    at = lambda n, p: q['values'][n]['plastic_' + p] - q['values'][double]['plastic_' + p]
    for i, p in enumerate(PARTS):
        for n, m in ((double, 'o'), (single, 'o'), (pair[0], 'D'), (pair[1], 'D')):
            ax[1].plot(at(n, p), i, m, color=look[n]['color'], ms=8, mec='white', mew=1)
    ax[1].set_yticks(range(len(PARTS)), [p.replace('_', ' ') for p in PARTS])
    ax[1].invert_yaxis()
    ax[1].grid(axis='y', visible=False)
    title(ax[1], 'The same at 300 ms, by parts, J')
    save(fig, ax[0], 'plastic')

    fig, a = plt.subplots(figsize=(8, 4), constrained_layout=True)
    a.plot(c['no_viscosity']['time'], c['no_viscosity']['kinetic'], color='#8a4fbf', lw=1.8, label='Abaqus without bulk viscosity')
    for n in runs:
        a.plot(c[n]['time'], c[n]['kinetic'], label=label[n], **look[n])
    ticks = (300, 500, 1000, 2000)
    a.set(yscale='log', xlim=(100, q['end_ms']), ylim=(250, 3000), xlabel='time, ms')
    a.set_yticks(ticks, ['%d' % x for x in ticks])
    a.minorticks_off()
    title(a, 'Kinetic energy of the whole model, J (logarithmic)')
    save(fig, a, 'vibration', 3)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=['derive', 'page', 'figures'])
    p.add_argument('folder', nargs='?', default=os.path.join(os.path.dirname(PAGE), 'figures'))
    p.add_argument('--abaqus', nargs='+', metavar='NAME=FILE', default=[])
    p.add_argument('--run', nargs='+', metavar='NAME=FILE[,STATUS]', default=[])
    p.add_argument('--twin', help='name of the run that is the first one again on another processor')
    p.add_argument('--other', nargs='+', metavar='NAME=FILE', default=[], help='runs that only sentences and the last figure use')
    p.add_argument('--keep', nargs='+', metavar='NAME', default=[], help='runs whose numbers stay as they are in the store')
    p.add_argument('--seconds', nargs='+', metavar='NAME=S', default=[], help='times of runs of Abaqus')
    p.add_argument('--store', default=STORE)
    a = p.parse_args(argv)
    q = {}
    if os.path.exists(a.store):
        with open(a.store) as f:
            q = json.load(f)
    if a.what == 'derive':
        split = lambda L: [(x.split('=', 1)[0], *x.split('=', 1)[1].split(',')) for x in L]
        if len(a.abaqus) < 2 or a.twin not in [n for n, *_ in split(a.run)[1:]]:
            p.error('derive needs two runs of Abaqus or more, and two of crashproof, the second named by --twin')
        kept = {n: {k: x for k, x in q['values'][n].items() if k not in ('force_48', 'force_58')} for n in a.keep}       # numbers of a former rule
        q = derive(split(a.abaqus), split(a.run), a.twin, split(a.other), kept, dict(split(a.seconds)))
        with open(a.store, 'w') as f:
            json.dump(q, f, separators=(',', ':'), sort_keys=True)
    elif a.what == 'figures':
        figures(q, a.folder)
    else:
        with open(PAGE, encoding='utf-8') as f:
            text = page(f.read(), q)
        with open(PAGE, 'w', encoding='utf-8') as f:
            f.write(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
