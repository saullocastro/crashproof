r"""Condense the measurements of ``bench.py`` and write the tables of ``doc/source/performance_openradioss.rst``

    python page.py store OUT.jsonl [MORE.jsonl ...]       (medians, spreads and checks into openradioss.json)
    python page.py update OUT.jsonl                       (new times of crashproof only, for the cases in the file, beside the stored ones of OpenRadioss)
    python page.py page                                   (tables of the page from openradioss.json)

The tables stand between the comments ``.. table NAME`` and ``.. end NAME``. A test compares the page with the JSON file.
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
STORE = os.path.join(HERE, 'openradioss.json')
PAGE = os.path.join(ROOT, 'doc', 'source', 'performance_openradioss.rst')
NAMES = dict(qeph_el='40,000 shells, elastic', qeph_pl='40,000 shells, plastic', qbat_el='40,000 shells, fully integrated, elastic',
             qbat_pl='40,000 shells, fully integrated, plastic', hex_el='46,656 hexahedra, elastic', hex_pl='46,656 hexahedra, plastic',
             hex1_pl='46,656 hexahedra, plastic, viscous hourglass', tet_pl='48,000 tetrahedra, plastic', tet10_pl='6,000 tetrahedra of 10 nodes, plastic',
             laminate='10,000 shells, 8 plies', contact7='40,000 shells, contact TYPE7', contact25='40,000 shells, contact TYPE25', ties='two tied sheets, 40,000 shells')
ELEMENTS = dict(hex_el=46656, hex_pl=46656, hex1_pl=46656, tet_pl=48000, tet10_pl=6000, laminate=10000)


def at(hist, t):
    r"""Energies and displacement of crashproof at a time at which OpenRadioss wrote them"""
    h = np.array(hist)
    v = [float(np.interp(t, h[:, 0], h[:, k])) for k in range(1, h.shape[1])]
    return dict(IE=v[0], KE=v[1], CE=v[2], u=v[3:])


def condense(paths):
    r"""``{case: {threads: {code: {ms, low, high, spread, n, dt, runs}}}, checks: {case: ...}}``"""
    Q = []
    for path in paths:
        with open(path) as f:
            Q += [json.loads(ln) for ln in f]
    out, checks = {}, {}
    for q in Q:
        out.setdefault(q['case'], {}).setdefault(str(q['threads']), {}).setdefault(q['code'], []).append(q)
        checks.setdefault(q['case'], {})[q['code'], q['threads']] = q
    speed = {}
    for case, a in out.items():
        for k, b in a.items():
            for code, r in b.items():
                ms = [q['ms'] for q in r]
                m = float(np.median(ms))
                speed.setdefault(case, {}).setdefault(k, {})[code] = dict(ms=m, low=min(ms), high=max(ms), spread=(max(ms) - min(ms)) / m, runs=len(ms), n=r[0]['n'],
                                                                         dt=float(np.median([q['dt'] for q in r])), parts={i: float(np.median([q['parts'].get(i, 0.) for q in r])) for i in r[0].get('parts', ())})
    same = {}
    for case, c in checks.items():
        ours = next((q for (code, _), q in c.items() if code.startswith('crashproof')), None)
        for (code, k), q in c.items():
            if code in ('or-dp', 'or-sp') and ours is not None and code not in same.get(case, {}):
                o, x = q['check'], at(ours['hist'], q['check']['t'])
                same.setdefault(case, {})[code] = dict(t=o['t'], openradioss={i: o[i] for i in ('IE', 'KE', 'CE', 'u')}, crashproof=x,
                                                       IE=x['IE'] / o['IE'] - 1, KE=x['KE'] / o['KE'] - 1,
                                                       u=float(np.linalg.norm(np.subtract(x['u'], o['u'])) / np.linalg.norm(o['u'])))
    load = [q['load'] for q in Q]
    hist = {case: q['hist'] for case, c in checks.items() for (code, _), q in c.items() if code == 'crashproof'}
    return dict(speed=speed, same=same, hist=hist, load=dict(low=min(load), high=max(load), median=float(np.median(load))))


def update(d, new):
    r"""The stored values ``d`` with the crashproof times of ``new`` (:func:`condense`), and the comparison of the results with the stored ones of OpenRadioss"""
    for case, a in new['speed'].items():
        for k, b in a.items():
            d['speed'][case][k]['crashproof'] = b['crashproof']
    for case, h in new['hist'].items():
        for q in d['same'].get(case, {}).values():
            o, x = q['openradioss'], at(h, q['t'])
            q.update(crashproof=x, IE=x['IE'] / o['IE'] - 1, KE=x['KE'] / o['KE'] - 1, u=float(np.linalg.norm(np.subtract(x['u'], o['u'])) / np.linalg.norm(o['u'])))
    d['load_update'] = new['load']
    return d


def rst(title, head, rows):
    L = ['.. list-table:: ' + title, '    :header-rows: 1', '']
    for r in [head] + rows:
        L += ['    %s %s' % ('* -' if i == 0 else '  -', c) for i, c in enumerate(r)]
    return '\n'.join(L)


def shown(q):
    return '%.3g (%.3g-%.3g)%s' % (q['ms'], q['low'], q['high'], ' [#s]_' if q['spread'] > .1 else '')


def tables(d):
    r"""The text of each table of the page"""
    out = {}
    for k in ('8', '1'):
        rows = []
        for case in NAMES:
            q = d['speed'].get(case, {}).get(k)
            if not q or not {'or-dp', 'or-sp', 'crashproof'} <= set(q):
                continue
            per = lambda c: q[c]['ms'] / q[c]['dt']
            rows.append([NAMES[case], *[shown(q[c]) for c in ('or-sp', 'or-dp', 'crashproof')], '%.0f / %.0f' % tuple(1e6 * q[c]['ms'] / ELEMENTS.get(case, 40000) for c in ('or-dp', 'crashproof')),
                         '%.2f' % (q['crashproof']['dt'] / q['or-dp']['dt']), '%.2f / %.2f' % (per('crashproof') / per('or-sp'), per('crashproof') / per('or-dp'))])
        out['speed' + k] = rst('Milliseconds per increment on %s, median (smallest-largest)' % ('8 processors' if k == '8' else 'one processor'),
                               ['Case', 'OpenRadioss single', 'OpenRadioss double', 'crashproof (double)', 'Nanoseconds per element and increment, OpenRadioss double / crashproof',
                                'Increment, crashproof over OpenRadioss', 'Time for the same model time, crashproof over OpenRadioss single / double'], rows)
    rows = []
    pc = lambda x: '%.2g %%' % (100 * x)
    for case in NAMES:
        q = d['same'].get(case, {}).get('or-dp')
        if q:
            o, x = q['openradioss'], q['crashproof']
            rows.append([NAMES[case], '%.4g / %.4g' % (o['IE'], x['IE']), '%.4g / %.4g' % (o['KE'], x['KE']),
                         '%.4g / %.4g' % (np.linalg.norm(o['u']), np.linalg.norm(x['u'])), pc(q['IE']), pc(q['KE']), pc(q['u'])])
    out['same'] = rst('OpenRadioss double / crashproof near the end of the run, and the differences', ['Case', 'Internal energy, J', 'Kinetic energy, J', 'Displacement of one node, mm',
                                                                                             'Internal', 'Kinetic', 'Displacement'], rows)
    return out


def page(text, d):
    r"""``text`` with the tables of ``d``"""
    for name, t in tables(d).items():
        text = re.sub(r'(?<=\.\. table %s\n\n).*?(?=\n\n\.\. end %s\n)' % (name, name), lambda m: t, text, flags=re.S)
    return text


if __name__ == '__main__':
    if sys.argv[1] == 'store':
        d = condense(sys.argv[2:])
        d.pop('hist')
        with open(STORE, 'w') as f:
            json.dump(d, f, indent=1)
            f.write('\n')
    elif sys.argv[1] == 'update':
        with open(STORE) as f:
            d = update(json.load(f), condense(sys.argv[2:]))
        with open(STORE, 'w') as f:
            json.dump(d, f, indent=1)
            f.write('\n')
    else:
        with open(STORE) as f, open(PAGE, encoding='utf-8') as g:
            new = page(g.read(), json.load(f))
        with open(PAGE, 'w', encoding='utf-8') as f:
            f.write(new)
