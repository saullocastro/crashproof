r"""Two histories of the drop test side by side: ``python compare.py OURS.json ABAQUS.json [--times 1e-3 2e-3 ...] [--sta JOB.sta]``

Each file is the ``curves.json`` of ``run_drop.py`` or the output of ``read_odb.py``. Tables: energies of the model and of the element sets, contact
force (value, and impulse since the start), velocity of the seats, their bases and the other node sets in groups (mean over the group, and the largest difference of a
single node), and over the common time the rms difference of the velocities in percent of the largest change of velocity. With ``--sta`` the kinetic and
the total energy of a status file of Abaqus stand in for the second file.
"""
import argparse
import json

import numpy as np

GROUPS = {'seats': lambda n: n[0] in 'ABCDEFGHIJ' and len(n) == 2, 'bases': lambda n: n.endswith('_BASE'), 'TOP': lambda n: n.startswith('TOP'),
          'FLOOR': lambda n: n.startswith('FLOOR_'), 'KEEL': lambda n: n.startswith('KEEL')}


def at(q, t):
    return np.interp(t, q['time'], q['value'])


def impulse(q, t):
    x, y = np.array(q['time']), np.array(q['value'])
    return np.interp(t, x, np.r_[0., np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))])


def sta(path):
    """Time, kinetic and total energy of the increments in a status file"""
    rows = []
    with open(path) as f:
        for r in f:
            q = r.split()
            if len(q) == 8 and q[0].isdigit():
                try:
                    rows.append((float(q[1]), float(q[6]), float(q[7])))
                except ValueError:
                    pass
    return np.array(rows)


def row(name, t, a, b, scale=1.):
    print('%-22s' % name + ''.join('  %10.4g %10.4g' % (x / scale, y / scale) for x, y in zip(a, b)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('ours')
    p.add_argument('abaqus', nargs='?')
    p.add_argument('--sta')
    p.add_argument('--times', type=float, nargs='+')
    a = p.parse_args()
    with open(a.ours) as f:
        A = json.load(f)
    if a.sta:
        q = A['energies']
        print('%10s %12s %12s %8s   %12s %12s' % ('time', 'ALLKE', 'Abaqus', '%', 'ETOTAL', 'Abaqus'))
        for t, k, e in sta(a.sta):
            if t <= q['ALLKE']['time'][-1] * (1 + 1e-6):
                x = at(q['ALLKE'], t)
                print('%10.4g %12.5g %12.5g %8.3f   %12.5g %12.5g' % (t, x, k, 100 * (x / k - 1), at(q['ETOTAL'], t), e))
    if not a.abaqus:
        return
    with open(a.abaqus) as f:
        B = json.load(f)
    end = min(A['energies']['ALLKE']['time'][-1], B['energies']['ALLKE']['time'][-1])
    T = np.array(a.times or np.linspace(0, end, 6)[1:])
    T = T[T <= end * (1 + 1e-6)]
    print('%-22s' % 'time' + ''.join('  %21.4g' % t for t in T))
    print('%-22s' % '' + '        ours     Abaqus' * len(T))
    for k in ('ALLKE', 'ALLIE', 'ALLPD', 'ALLSE', 'ALLAE', 'ALLVD', 'ALLWK', 'ETOTAL'):
        row(k, T, at(A['energies'][k], T), at(B['energies'][k], T))
    sums = lambda Q, t: at(Q['energies']['ALLFD'], t) - at(Q['energies']['ALLPW'], t) - at(Q['energies']['ALLCW'], t)
    contact = lambda Q, t: at(Q['energies']['ALLCT'], t) if 'ALLCT' in Q['energies'] else sums(Q, t)
    row('ALLCT: FD - PW - CW', T, contact(A, T), contact(B, T))
    for n in sorted(set(A['set_energies']) & set(B['set_energies'])):
        for k in ('ALLIE', 'ALLPD', 'ALLKE'):
            row('%s %s' % (n[:15], k), T, at(A['set_energies'][n][k], T), at(B['set_energies'][n][k], T))
    for n in sorted(set(A['contact']) & set(B['contact'])):
        x, y = A['contact'][n]['CFT3'], B['contact'][n]['CFT3']
        row('CFT3 ' + n, T, at(x, T), at(y, T))
        row('impulse', T, impulse(x, T), impulse(y, T))
    for g, inside in GROUPS.items():
        names = [n for n in sorted(A['nodes']) if inside(n) and n in B['nodes']]
        if not names:
            continue
        va, vb = (np.array([at(D['nodes'][n]['V3'], T) for n in names]) for D in (A, B))
        row('V3 %s (%d)' % (g, len(names)), T, va.mean(0), vb.mean(0))
        print('%-22s' % '   largest difference' + ''.join('  %21.4g' % x for x in np.abs(va - vb).max(0)))
        t = np.array([x for x in A['nodes'][names[0]]['V3']['time'] if x <= end])
        va, vb = (np.array([at(D['nodes'][n]['V3'], t) for n in names]) for D in (A, B))
        print('%-22s  rms difference %.3g, %.2f %% of the largest change %.4g' % (
            '', np.sqrt(((va - vb) ** 2).mean()), 100 * np.sqrt(((va - vb) ** 2).mean()) / np.abs(vb - vb[:, :1]).max(), np.abs(vb - vb[:, :1]).max()))


if __name__ == '__main__':
    main()
