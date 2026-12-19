r"""Table of composite-tube run folders (``tube_plydamage.py --mode output``).

Per run: increments, ms per increment, smallest increment, deleted shells, absorbed energy
(initial minus final kinetic energy, J), mean impactor force over the run (kN), energy-balance
error, largest hourglass / internal energy ratio, contact residual (ALLCT minus stored elastic,
damping and friction energy, mJ, at the end and its most negative value when the run has the
contact histories), and whether the run reached its end time. ``--same A B`` also checks
that two runs have bitwise equal histories. ``--group`` prints mean, min and max of runs whose
tag starts with the given prefix.

    python verif/crash/contact_energy/tube_table.py RUNDIR/tube_* --same RUNDIR/tube_det1 RUNDIR/tube_det2
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))

from crashproof.results import Run  # noqa: E402


def row(path):
    r = Run(path)
    s = r.summary or {}
    st = r.status or {}
    H = r.histories()
    t = H.get('time')
    ke = H.get('ALLKE')
    out = dict(run=os.path.basename(path), state=s.get('state', st.get('state', '?')),
               t=float(t[-1]) if t is not None and len(t) else np.nan,
               incr=s.get('increments', st.get('increment', np.nan)),
               ms=s.get('ms_per_increment', np.nan), dtmin=(s.get('dt') or {}).get('min', np.nan))
    out['deleted'] = float(H['deleted_shells'][-1]) if 'deleted_shells' in H else np.nan
    out['Eabs_J'] = float(ke.max() - ke[-1]) / 1e3 if ke is not None and len(ke) else np.nan
    if 'impactor_f3' in H and len(t) > 1:
        out['Fmean_kN'] = float(getattr(np, 'trapezoid', getattr(np, 'trapz', None))(H['impactor_f3'], t) / (t[-1] - t[0])) / 1e3
    en = (s.get('energy') or {}).get('model', {})
    out['err'] = (en.get('energy_balance') or {}).get('error_max_abs', np.nan)
    out['hg_ie'] = (en.get('ratios') or {}).get('hourglass_internal_max', np.nan)
    if 'contact_resid' in H:
        out['resid_mJ'] = float(H['contact_resid'][-1])
        out['resid_min'] = float(H['contact_resid'].min())
        out['ALLCT'] = float(H['ALLCT'][-1])
    return out, H


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--same', nargs=2, action='append', default=[])
    ap.add_argument('--group', action='append', default=[])
    a = ap.parse_args(argv)
    keys = ('state', 't', 'incr', 'ms', 'dtmin', 'deleted', 'Eabs_J', 'Fmean_kN', 'err', 'hg_ie', 'resid_mJ',
            'resid_min')
    rows = {}
    print('%-22s ' % 'run' + ' '.join('%10s' % k for k in keys))
    for p in a.runs:
        try:
            o, _ = row(p)
        except Exception as e:                   # noqa: BLE001
            print('%-22s %s' % (os.path.basename(p), e))
            continue
        rows[o['run']] = o
        print('%-22s ' % o['run'] + ' '.join(('%10s' % o.get(k)) if isinstance(o.get(k), str)
                                             else '%10.4g' % o.get(k, np.nan) for k in keys))
    for g in a.group:
        sel = [o for k, o in rows.items() if k.startswith(g)]
        if not sel:
            continue
        for k in ('Eabs_J', 'deleted', 'Fmean_kN', 'incr', 'hg_ie'):
            v = np.array([o.get(k, np.nan) for o in sel], float)
            print('group %s (%d runs) %-8s mean %.4g min %.4g max %.4g' % (g, len(sel), k, v.mean(), v.min(), v.max()))
    for A, B in a.same:
        _, HA = row(A)
        _, HB = row(B)
        diff = [k for k in HA if 'wall' not in k and 'clock' not in k and (k not in HB or HA[k].shape != HB[k].shape or not np.array_equal(HA[k], HB[k]))]
        print('%s vs %s: %s' % (os.path.basename(A), os.path.basename(B),
                                'bitwise equal histories (%d)' % len(HA) if not diff else 'differ in %s' % diff))


if __name__ == '__main__':
    main()
