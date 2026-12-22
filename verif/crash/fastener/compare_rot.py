"""Rotational connector damage: the law read from the Abaqus decks of ``make_rot_decks.py``
against the single-connector Abaqus/Explicit runs.

    pyfex compare_rot.py <abq_rot run dir> [out.csv]

For each case the ``*CONNECTOR BEHAVIOR`` of the deck goes through the reader
(``from_abaqus._connector_law``); the Abaqus relative motions (CU1-3, CUR1-3) drive
:func:`crashproof.explicit.fastener.connector_update`; compared: the forces and moments (CTF,
CTM), the damage of the affected components and ALLDMD. Writes the reduced reference histories
to out.csv (``tests/data/fastener_rot_abaqus.csv``).
"""
import csv
import os
import sys
import warnings

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
from crashproof.abaqus import AbaqusInput  # noqa: E402
from crashproof.explicit import from_abaqus as fa  # noqa: E402
from crashproof.explicit.fastener import connector_state, connector_update  # noqa: E402

CASES = ['rlin', 'rlin_all', 'ren', 'rexp', 'tor', 'rpot', 'tcoup', 'tcoup_all']
KEYS = ['CU1', 'CU2', 'CU3', 'CUR1', 'CUR2', 'CUR3', 'CTF1', 'CTF2', 'CTF3', 'CTM1', 'CTM2', 'CTM3',
        'ALLDMD']


def law_of_deck(path):
    r"""FastenerLaw of the connector section of a deck, through the reader"""
    inp = AbaqusInput(path)
    rep = fa._Rep(fa.AbaqusInfo())
    sec = [s for s in inp.sections if s['kw'].name == 'CONNECTOR SECTION'][0]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        law = fa._connector_law(inp, sec['kw'], rep, None)
    errs = [(k.name, a) for k in inp.keywords for a in k.actions if a[0] == 'error'] \
        if hasattr(inp, 'keywords') else []
    return law, errs


def load(d, c):
    r = list(csv.reader(open(os.path.join(d, c, c + '_hist.csv'))))
    h, a = r[0], np.array(r[1:], float)
    col = lambda k: a[:, [i for i, x in enumerate(h) if x.endswith('|' + k)][0]]
    return a[:, 0], np.stack([col(k) for k in KEYS], 1)


def drive(law, H, sub=50):
    r"""Forces, moments (n, 6) and ALLDMD (n,) of the law along the motions ``H[:, :6]``,
    linearly interpolated with ``sub`` steps per history interval (the history interval of the
    runs is ~3e-3 rad near initiation: without it the initiation overshoots by ~1 %)"""
    st = connector_state(1)
    out, E = [], []
    Q = torch.as_tensor(H[:, :6], dtype=torch.float64)
    for i in range(len(Q)):
        steps = [Q[0]] if i == 0 else [Q[i - 1] + (Q[i] - Q[i - 1]) * (k + 1) / sub for k in range(sub)]
        for row in steps:
            f, m = connector_update(st, law, row[None, :3], row[None, 3:], 0.)
        out.append(torch.cat([f[0], m[0]]).numpy())
        E.append(float(st.edis[0]))
    return np.array(out), np.array(E)


def compare(d, c):
    law, errs = law_of_deck(os.path.join(d, c, c + '.inp'))
    t, H = load(d, c)
    FM, E = drive(law, H)
    ref = H[:, 6:12]
    scale = max(np.abs(ref).max(), 1e-300)
    err = np.abs(FM - ref).max() / scale
    return dict(case=c, affected=law.affected, motion=law.motion, removes=law.removes,
                peak_abq=np.abs(ref).max(), peak_cp=np.abs(FM).max(), err=err,
                E_abq=H[-1, 12], E_cp=E[-1], end_abq=ref[-1], end_cp=FM[-1], errs=errs), (t, H)


if __name__ == '__main__':
    d = sys.argv[1]
    rows = []
    for c in CASES:
        r, (t, H) = compare(d, c)
        print('%-9s affected %-18s motion %-9s removes %d  peak |F,M| abq %8.2f cp %8.2f  max |diff|/peak '
              '%.2e  ALLDMD abq %7.3f cp %7.3f (%+.2f%%)  end F,M abq %s cp %s' % (
                  c, r['affected'], r['motion'], r['removes'], r['peak_abq'], r['peak_cp'], r['err'],
                  r['E_abq'], r['E_cp'], 100 * (r['E_cp'] / r['E_abq'] - 1),
                  np.round(r['end_abq'], 2).tolist(), np.round(r['end_cp'], 2).tolist()))
        rows += [[c, t[i]] + H[i].tolist() for i in range(0, len(t), 4)]
    if len(sys.argv) > 2:
        with open(sys.argv[2], 'w') as f:
            f.write('case,time,' + ','.join(KEYS) + '\n')
            for r in rows:
                f.write(r[0] + ',' + ','.join('%.8g' % x for x in r[1:]) + '\n')
