r"""QA test AMS/boxbeam (OpenRadioss miniqa): crash box with ``/AMS`` and ``/DT/AMS``.

897 Belytschko-Tsay shells (Ishell 1, N 5, /MAT/PLAS_JOHNS Iplas 0), TYPE7 self-contact and
impactor contact, /IMPVEL impactor, symmetry and clamped boundary conditions, ``/DT/AMS 0.67
1.5e-3`` on all parts; T = 8.01 ms (units of the deck). The QA decks are read from
``~/repos/ext/openradioss_qa/runs/AMS_boxbeam`` and written to ``runs/boxbeam/<variant>/``:

- ``ams``: as the QA deck (``/AMS``, ``/DT/AMS``), ``/TH`` as in the deck;
- ``noams``: ``/AMS`` and ``/DT/AMS`` removed.

The model of :mod:`fextorch.explicit.from_radioss` is built from the ``noams`` starter (the builder
rejects ``/AMS``) with ``/GRNOD/GRSHEL`` replaced by the equivalent ``/GRNOD/NODE`` list, and
:class:`fextorch.explicit.ams.AMS` (``tsca`` 0.67, ``dtmin`` 1.5e-3, all blocks) is attached for
the ``ams`` variant. Usage: ``pyfex boxbeam.py prepare|or|ours VARIANT [T]``; ``compare``
prints global-energy differences against the OpenRadioss T01 histories (``max |ours - OR| /
max |OR|`` over the run).

Results (OpenRadioss latest-20260615, T = 8.0 ms): without AMS internal energy 9.5e-2, external
work 6.9e-2, kinetic energy 0.16 (end internal energy 2.99e5 / 2.76e5; the base model of this
contact-heavy deck, not the mass scaling, sets this level; QA tolerance on the internal energy
21 %); with AMS internal energy 5.0e-2, external work 2.2e-2, kinetic energy 0.15 (end 3.58e5 /
3.50e5); contact energy off in both (known contact-energy convention item). AMS raises the internal
energy by ~27 % in both codes. Ours: 5340 increments with AMS (dt = 1.5e-3, 9 CG iterations per
increment on average, at most 12), 117 s on one core, against ~60,000 increments and 1412 s
without (whose step is limited by the contact time step).
"""
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'shell4'))
QA = os.path.expanduser('~/repos/ext/openradioss_qa/runs/AMS_boxbeam')
ORW = os.path.expanduser('~/opt/OpenRadioss_20260615/wrap')
TSCA, TMIN = 0.67, 1.5e-3


def _cut_block(s, key):
    i = s.index(key)
    j = s.index('\n/', i + 1) + 1
    return s[:i] + s[j:], s[i:j]


def prepare():
    from fextorch.radioss import read_starter
    st = open(os.path.join(QA, 'BOXBEAM_0000.rad')).read()
    en = open(os.path.join(QA, 'BOXBEAM_0001.rad')).read()
    for var in ('ams', 'noams'):
        p = os.path.join(HERE, 'runs', 'boxbeam', var)
        os.makedirs(p, exist_ok=True)
        s, e = st, en
        if var == 'noams':
            s, _ = _cut_block(s, '/AMS\n')
            e = e.replace('/DT/AMS\n0.67 1.5E-03\n', '')
        open(os.path.join(p, 'BOXBEAM_0000.rad'), 'w').write(s)
        open(os.path.join(p, 'BOXBEAM_0001.rad'), 'w').write(e)
        shutil.copy(os.path.join(QA, 'qadiags.inc'), p)        # included by the starter
    # builder input: noams starter with /GRNOD/GRSHEL as a node list
    p = os.path.join(HERE, 'runs', 'boxbeam', 'noams')
    d = read_starter(os.path.join(p, 'BOXBEAM_0000.rad'))
    s = open(os.path.join(p, 'BOXBEAM_0000.rad')).read()
    s, blk = _cut_block(s, '/GRNOD/GRSHEL/5')
    gs = int(blk.split('\n')[2].split()[0])
    sid = set(d.groups['GRSHEL'][gs]['ids'])
    rows = [k for k, i in enumerate(d.shell['id']) if int(i) in sid]
    nodes = sorted(set(int(d.node_id[n]) for n in d.shell['nodes'][rows].flatten()))
    g = '/GRNOD/NODE/5\nauto_surf_1_nodes\n' + ''.join(
        ''.join('%10d' % n for n in nodes[k:k + 10]) + '\n' for k in range(0, len(nodes), 10))
    s = s.replace('/END\n', g + '/END\n') if '/END\n' in s else s + g
    q = os.path.join(HERE, 'runs', 'boxbeam', 'builder')
    os.makedirs(q, exist_ok=True)
    open(os.path.join(q, 'BOXBEAM_0000.rad'), 'w').write(s)
    open(os.path.join(q, 'BOXBEAM_0001.rad'), 'w').write(
        open(os.path.join(p, 'BOXBEAM_0001.rad')).read())


def run_or(var):
    p = os.path.join(HERE, 'runs', 'boxbeam', var)
    kw = dict(cwd=p, capture_output=True, text=True)
    t0 = time.time()
    subprocess.run([ORW + '/starter_linux64_gf', '-i', 'BOXBEAM_0000.rad', '-np', '1'], **kw)
    subprocess.run([ORW + '/engine_linux64_gf', '-i', 'BOXBEAM_0001.rad', '-nt', '1'], **kw)
    subprocess.run([ORW + '/th_to_csv_linux64_gf', 'BOXBEAMT01'], **kw)
    print(var, 'OpenRadioss wall %.1f s' % (time.time() - t0))


def run_ours(var, T=None, every=50):
    import torch
    from fextorch.explicit.from_radioss import model_from_radioss
    from fextorch.explicit.solver import CrashSolver
    from fextorch.explicit.ams import AMS
    q = os.path.join(HERE, 'runs', 'boxbeam', 'builder', 'BOXBEAM_0000.rad')
    m = model_from_radioss(q, strict=False)
    if T is not None:
        m.T = float(T)
    if var == 'ams':
        m.ams = AMS(dtmin=TMIN, tsca=TSCA, contact_dt=False)   # OpenRadioss: no interface step
    s = CrashSolver(m)
    H = dict(time=[], IE=[], HG=[], KE=[], KEa=[], WK=[], CT=[], it=[], dt=[], fc=[])
    t0 = time.time()
    nxt = 0.

    def rec():
        H['time'].append(s.t)
        for k, kk in (('IE', 'ALLIE'), ('HG', 'ALLHG'), ('KE', 'ALLKE'), ('WK', 'ALLWK'),
                      ('CT', 'ALLCT')):
            H[k].append(s.E[kk])
        H['KEa'].append(m.ams.kinetic_energy_added(s.v + 0.5 * s.dt_prev * s.a) if m.ams else 0.)
        H['it'].append(m.ams.iters if m.ams else 0)
        H['dt'].append(s.dt_prev)
        H['fc'].append([c.fn_sum.norm().item() if hasattr(c, 'fn_sum') else 0. for c in m.contacts])

    rec()
    while s.t < m.T * (1 - 1e-12):
        s.step()
        if s.t >= nxt - 1e-12:
            rec()
            nxt += 0.01
        if s.inc % 500 == 0:
            print('inc %d t %.4f dt %.3e IE %.4g KE %.4g WK %.4g CG %s  %.1f s' % (
                s.inc, s.t, s.dt_prev, s.E['ALLIE'], s.E['ALLKE'], s.E['ALLWK'],
                m.ams.iters if m.ams else '-', time.time() - t0), flush=True)
    out = {k: np.array(v) for k, v in H.items()}
    out['wall'] = time.time() - t0
    out['inc'] = s.inc
    np.savez(os.path.join(HERE, 'runs', 'boxbeam', 'ours_%s.npz' % var), **out)
    print(var, 'ours: %d increments, %.1f s' % (s.inc, out['wall']))


def compare():
    from radrun import read_csv
    for var in ('noams', 'ams'):
        fo = os.path.join(HERE, 'runs', 'boxbeam', 'ours_%s.npz' % var)
        fr = os.path.join(HERE, 'runs', 'boxbeam', var, 'BOXBEAMT01.csv')
        if not (os.path.exists(fo) and os.path.exists(fr)):
            continue
        o, d = np.load(fo), read_csv(fr)
        tr = d['time']
        tr = tr[tr <= o['time'][-1] + 1e-9]
        ip = lambda y: np.interp(tr, o['time'], y)
        n = len(tr)
        rel = lambda a, b: float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))
        r = dict(IE=rel(ip(o['IE'] - o['HG']), d['INTERNAL ENERGY'][:n]),
                 KE=rel(ip(o['KE'] + o['KEa']), d['KINETIC ENERGY'][:n] + d['ROTATION ENERGY'][:n]),
                 WK=rel(ip(o['WK']), d['EXTERNAL WORK'][:n]),
                 CT=rel(ip(o['CT']), d['CONTACT ENERGY'][:n]))
        print(var, 'T=%.3f' % tr[-1], ' '.join('%s=%.2e' % kv for kv in r.items()),
              'end IE ours/OR %.5g/%.5g' % (ip(o['IE'] - o['HG'])[-1], d['INTERNAL ENERGY'][n - 1]),
              'CG mean %.1f max %d' % (o['it'][1:].mean(), o['it'].max()), 'wall %.0f s' % o['wall'])


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'prepare':
        prepare()
    elif cmd == 'or':
        run_or(sys.argv[2])
    elif cmd == 'ours':
        run_ours(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    elif cmd == 'compare':
        compare()
