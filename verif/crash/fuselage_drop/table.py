r"""Curves of runs of run_drop.py beside those of Abaqus, at chosen times: ``python table.py ABAQUS.json RUN/curves.json [...] [--times T ...]``

All files have the form of the post-processor of the Abaqus runs (see run_drop.py). Energies in J, velocity of the dummies in m/s, impulse
of the ground in N s; units of the decks: mm, kg, s.
"""
import argparse
import json

import numpy as np


def series(d, k):
    q = d['energies'].get(k)
    if q:
        return np.array(q['time'], float), np.array(q['value'], float) / 1e6
    if k == 'gained':
        t, v = series(d, 'ETOTAL')
        return t, v - v[0]
    if k == 'v dummies':
        m = next(v for n, v in d['motion'].items() if n.upper().startswith('DUMM'))['all']
        return np.array(d['time'], float), np.array(m['V'], float) / 1e3
    if k == 'impulse':
        t, f = (np.array(d['force']['contact'][x], float) for x in ('time', 'value'))
        i = np.append(0., np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(t))) / 1e3
        return t, i
    if k.startswith('peeq '):
        v = next(v for n, v in d['peeq'].items() if n.upper().startswith(k[5:].upper()))
        q = [(a, b) for a, b in zip(d['time'], v) if b is not None]
        return np.array(q, float).T
    raise KeyError(k)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('files', nargs='+')
    p.add_argument('--times', nargs='+', type=float)
    a = p.parse_args(argv)
    runs = []
    for f in a.files:
        with open(f) as g:
            runs.append(json.load(g))
    end = min(max(d['time']) for d in runs)
    times = a.times or [t for t in (.002, .004, .005, .006, .008, .01, .012, .015, .02, .03, .05, .1, .2, .3) if t <= end + 1e-9]
    print('%-12s' % 'time, ms' + ''.join('%11g' % (1e3 * t) for t in times))
    for k in ('ALLKE', 'ALLIE', 'ALLPD', 'ALLAE', 'ALLWK', 'ALLPW', 'gained', 'v dummies', 'impulse', 'peeq skin', 'peeq frames'):
        for f, d in zip(a.files, runs):
            try:
                t, v = series(d, k)
            except (KeyError, StopIteration):
                continue
            print('%-12s' % k + ''.join('%11.4g' % np.interp(x, t, v) for x in times) + '   ' + f.replace('\\', '/').split('/')[-2 if f.endswith('curves.json') else -1])


if __name__ == '__main__':
    main()
