r"""QA test AMS/boxbeam (OpenRadioss miniqa): crash box with ``/AMS`` and ``/DT/AMS``.

897 Belytschko-Tsay shells (Ishell 1, N 5, /MAT/PLAS_JOHNS Iplas 0), TYPE7 self-contact and
impactor contact, /IMPVEL impactor, symmetry and clamped boundary conditions, ``/DT/AMS 0.67
1.5e-3`` on all parts; T = 8.01 ms (units of the deck). The QA decks are read from
``~/repos/ext/openradioss_qa/runs/AMS_boxbeam`` and written to ``runs/boxbeam/<variant>/``:

- ``ams``: as the QA deck (``/AMS``, ``/DT/AMS``), ``/TH`` as in the deck;
- ``noams``: ``/AMS`` and ``/DT/AMS`` removed.

Our model is built by :func:`crashproof.explicit.from_radioss.model_from_radioss` from the starter and engine
decks of each variant as they are (``strict=False``: ``/MEMORY`` is reported, the ``/RANDOM``
coordinate noise of the deck is not applied); for ``ams`` the builder maps ``/AMS`` (part group 0: all
parts) and ``/DT/AMS`` (``Tsca`` 0.67, ``Tmin`` 1.5e-3) to :class:`crashproof.explicit.ams.AMS`
without the contact time step, and the ``/GRNOD/GRSHEL`` secondary nodes of the self-contact
directly. ``ALLKE`` includes the kinetic energy of the added mass. Usage:
``pyfex boxbeam.py prepare|or|ours VARIANT [T]``; ``compare`` prints global-energy differences
against the OpenRadioss T01 histories (``max |ours - OR| / max |OR|`` over the run).

Results (OpenRadioss latest-20260615, T = 8.0 ms; ``max |ours - OR| / max |OR|``): since the
TYPE7 blended four-triangle projection (as OpenRadioss) the run without AMS agrees to 5e-4 in
internal energy and external work and 1.4e-2 in kinetic energy (runs boxbeam_bisect/v1_blend of
the project). Before it: without AMS
internal energy 0.117, external work 0.112, kinetic energy 0.16 (end internal energy 3.07e5 /
2.76e5; 41,000 increments, 1003 s on one core, the step limited by the contact time step); with
AMS internal energy 0.077, external work 0.054, kinetic energy 0.19 (end 3.68e5 / 3.50e5; 5340
increments at dt = 1.5e-3, 9.3 CG iterations per increment on average, at most 13, 209 s).
Contact energy off in both (known contact-energy convention item). The level is that of the base
model of this contact-dominated deck (QA tolerance on the internal energy 21 %), not of the mass
scaling: AMS raises the end internal energy by 20-27 % in both codes. The builder's OpenRadioss
conventions (``radioss_conventions``) change these numbers by < 1e-3. An earlier version built
the self-contact secondary nodes from a hand-made ``/GRNOD/NODE`` list that took node
identifiers for indices (2 of 945 nodes wrong); it gave 0.095 / 0.050 for the internal energy,
which shows the sensitivity of the crushing to the contact definition.
"""
import os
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
        # the starter deck includes this file; the one of the QA suite holds only a license header
        open(os.path.join(p, 'qadiags.inc'), 'w').write('# crashproof: empty include file.\n'
            '# The deck that includes this file needs it to exist; it holds no input data.\n')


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
    from crashproof.explicit.from_radioss import model_from_radioss
    from crashproof.explicit.solver import CrashSolver
    q = os.path.join(HERE, 'runs', 'boxbeam', var, 'BOXBEAM_0000.rad')
    m = model_from_radioss(q, strict=False)
    if T is not None:
        m.T = float(T)
    if var == 'ams':
        a = m.ams
        assert a is not None and (a.tsca, a.dtmin) == (TSCA, TMIN)
        a.contact_dt = False                               # as OpenRadioss, for the comparison
    else:
        assert m.ams is None
    print('builder notes:', m.radioss.notes, 'unsupported:', m.radioss.unsupported, flush=True)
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
                 KE=rel(ip(o['KE']), d['KINETIC ENERGY'][:n] + d['ROTATION ENERGY'][:n]),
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
