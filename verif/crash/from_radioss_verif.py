r"""The decks of the crash verifications run through :func:`crashproof.explicit.from_radioss.model_from_radioss`
and ``run_rad.py``, compared with their OpenRadioss time histories (latest-20260615).

Cases (deck and OpenRadioss ``T01.csv`` produced beforehand; this script does not run OpenRadioss):

- ``shell4/<case>``: the single-element and plate decks of ``verif/crash/shell4/runs`` under
  version control (Ishell 1, 4);
- ``rwall``: ``verif/crash/rwall/deck`` (OpenRadioss run in ``RUNS/rwall``);
- ``contact/<case>``: the decks of ``verif/crash/contact`` (runs in ``RUNS/contact``);
- ``rigid/<case>``: the free-flight decks of ``verif/crash/rigid`` (written by its
  ``write_free_deck`` and run in ``RUNS/from_radioss/<case>``);
- ``materials/<case>``: decks of ``verif/crash/materials`` (``RUNS/from_radioss/mat_<case>``),
  and the rate cases in kg, mm, ms (``*_ms``);
- ``extras/<case>``: the TYPE11 and TYPE24 decks of ``verif/crash/extras/contact``
  (``RUNS/extras/contact``);
- ``qa/box1_42``, ``qa/rota``, ``qa/int7_friction``: OpenRadioss QA decks
  ``CRASH/crashsection/box1_42``, ``KIN_CONSTRAINTS/RBODY/ROTA`` and ``INTERF/INT_7/friction``
  (unchanged; reruns in ``~/repos/ext/openradioss_qa/runs`` and ``RUNS/contact/int7_friction_orig2``);
  ``qa/boxbeam_sub``: ``SUBMODEL/update_v_100/PLOAD`` (``RUNS/extras/boxbeam_sub``, ``/RANDOM``
  removed, ``/TFILE`` 0.01).

Measure: ``max |ours - OR| / max |OR|`` over the OpenRadioss rows, per column, ours
interpolated in time; per group of columns the largest value over the columns whose
``max |OR|`` is at least 1e-2 of the largest of the group (smaller columns are noise); groups
whose largest ``|OR|`` is below 1e-12 are left out.

Usage::

    ~/bin/pyfex verif/crash/from_radioss_verif.py [case-prefix ...]

Writes ``RUNS/from_radioss/summary.csv`` (RUNS = ~/2026_paper_Humberto_graph_NN/runs/fextorch_verif).
"""
import csv
import glob
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_rad  # noqa: E402

RUNS = os.path.expanduser('~/2026_paper_Humberto_graph_NN/runs/fextorch_verif')
QA = os.path.expanduser('~/repos/ext/openradioss_qa/runs')


def _tracked():
    r"""Files of ``verif/crash/shell4/runs`` under version control (None if git is not available)"""
    import subprocess
    try:
        r = subprocess.run(['git', 'ls-files', 'shell4/runs'], cwd=HERE, capture_output=True,
                           text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return {os.path.join(HERE, f) for f in r.stdout.split()}


def cases():
    out = []
    tracked = _tracked()
    for d in sorted(glob.glob(os.path.join(HERE, 'shell4', 'runs', '*/'))):
        n = os.path.basename(d.rstrip('/'))
        if n.startswith(('q_', 'qal_', 'dbg')):  # QEPH decks: being written; debug runs
            continue
        st = glob.glob(d + '*_0000.rad')
        cs = glob.glob(d + '*T01.csv')
        if st and cs and (tracked is None or cs[0] in tracked):
            out.append(('shell4/' + n, st[0], cs[0]))
    out.append(('rwall', os.path.join(HERE, 'rwall', 'deck', 'RWNODES_0000.rad'),
                os.path.join(RUNS, 'rwall', 'RWNODEST01.csv')))
    for c in ('int7_friction', 'int25_slide', 'int25_edge'):
        n = c.upper().replace('_', '')
        out.append(('contact/' + c, os.path.join(RUNS, 'contact', c, n + '_0000.rad'),
                    os.path.join(RUNS, 'contact', c, n + 'T01.csv')))
    for c in ('free_flight', 'intermediate_axis'):
        out.append(('rigid/' + c, os.path.join(RUNS, 'from_radioss', c, c + '_0000.rad'),
                    os.path.join(RUNS, 'from_radioss', c, c + 'T01.csv')))
    for c in ('sh_uniax_ip1', 'sh_uniax_ip0', 'sh_rate_vp2_ip1', 'br_pshear'):
        n = c.upper().replace('_', '')[:16]
        out.append(('materials/' + c, os.path.join(RUNS, 'from_radioss', 'mat_' + c, n + '_0000.rad'),
                    os.path.join(RUNS, 'from_radioss', 'mat_' + c, n + 'T01.csv')))
    # the same Johnson-Cook rate law in kg, mm, ms (10 kHz default filter in deck units)
    for c, n in (('sh_rate_vp1_ms', 'SHRATEVP1MS'), ('sh_rate_vp2_ms', 'SHRATEVP2MS'),
                 ('sh_ratestep_vp1_ms', 'SHRATESTEP1'), ('sh_ratestep_vp2_ms', 'SHRATESTEP2')):
        out.append(('materials/' + c, os.path.join(RUNS, 'from_radioss', 'mat_' + c, n + '_0000.rad'),
                    os.path.join(RUNS, 'from_radioss', 'mat_' + c, n + 'T01.csv')))
    # extra keywords: /INTER/TYPE11 (/LINE/EDGE), TYPE24 (grnd_IDs), QA BOXBEAM_SUB (/PLOAD,
    # /GRNOD/SURF, TYPE11, /RANDOM removed, /TFILE 0.01)
    for c in ('int11_edge', 'int24_block'):
        n = c.upper().replace('_', '')
        out.append(('extras/' + c, os.path.join(RUNS, 'extras', 'contact', c, n + '_0000.rad'),
                    os.path.join(RUNS, 'extras', 'contact', c, n + 'T01.csv')))
    out.append(('qa/boxbeam_sub', os.path.join(RUNS, 'extras', 'boxbeam_sub', 'BOXBEAM_SUB_0000.rad'),
                os.path.join(RUNS, 'extras', 'boxbeam_sub', 'BOXBEAM_SUBT01.csv')))
    out.append(('qa/box1_42', os.path.join(QA, 'CRASH_crashsection_box1_42', 'BOX1BL_0000.rad'),
                os.path.join(QA, 'CRASH_crashsection_box1_42', 'BOX1BLT01.csv')))
    out.append(('qa/rota', os.path.join(QA, 'KIN_CONSTRAINTS_RBODY_ROTA', 'BLOCK_0000.rad'),
                os.path.join(QA, 'KIN_CONSTRAINTS_RBODY_ROTA', 'BLOCKT01.csv')))
    out.append(('qa/int7_friction', os.path.join(RUNS, 'contact', 'int7_friction_orig2', 'FRICT41_0000.rad'),
                os.path.join(RUNS, 'contact', 'int7_friction_orig2', 'FRICT41T01.csv')))
    return out


GLOB = {'IE': 1, 'KE': 2, 'ROT': 8, 'WK': 9, 'CONT': 11, 'HG': 12}


def summarise(kinds, res):
    r"""Largest relative differences per group of columns (``kinds``: (type, variable) per column)"""
    by = {j: (d, sc) for j, _, d, sc in res}
    out = {k: by[j][0] for k, j in GLOB.items() if j in by and by[j][1] > 0}
    groups = {}
    for j, h, d, sc in res:
        typ, var = kinds[j]
        if typ in ('GLOBAL', 'TIME', ''):
            continue
        if typ == 'NODE':
            key = 'NODE.' + {'D': 'D', 'V': 'V', 'A': 'A', 'X': 'X', 'Y': 'X', 'Z': 'X'}.get(
                var[0] if var not in ('VRX', 'VRY', 'VRZ', 'ARX', 'ARY', 'ARZ') else var[:2], var)
        elif typ == 'PART':
            key = 'PART.' + var
        elif typ in ('RBODY', 'RWALL', 'INTER'):
            key = typ + '.' + var[:2 if typ != 'RBODY' else 1]
        else:
            continue
        groups.setdefault(key, []).append((d, sc))
    for k, v in sorted(groups.items()):
        smax = max(s for _, s in v)
        if smax <= 1e-12:                         # columns of zeros or round-off only
            continue
        out[k] = max(d for d, s in v if s >= 1e-2 * smax)
    return out


def main(prefixes):
    rows = []
    for name, st, cs in cases():
        if prefixes and not any(name.startswith(p) for p in prefixes):
            continue
        if not (os.path.exists(st) and os.path.exists(cs)):
            print('%-28s missing deck or OpenRadioss CSV' % name)
            continue
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model = run_rad.model_from_radioss(st, strict=False)
            hdr, data, s = run_rad.run(st, verbose=False, model=model)
            res = run_rad.compare(run_rad.read_csv(cs), (hdr, np.array(data)), quiet=True)
        sm = summarise(s.th_writer.kinds, res)
        line = '%-28s inc %6d %5.1fs  ' % (name, s.inc, time.time() - t0) + \
            ' '.join('%s %.1e' % (k, v) for k, v in sm.items())
        print(line, flush=True)
        rows.append(dict(case=name, increments=s.inc, **{k: '%.2e' % v for k, v in sm.items()},
                         notes='; '.join(model.radioss.notes + model.radioss.unsupported)))
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    out = os.path.join(RUNS, 'from_radioss', 'summary.csv')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, keys, restval='')
        w.writeheader()
        w.writerows(rows)
    print('written', out)


if __name__ == '__main__':
    main(sys.argv[1:])
