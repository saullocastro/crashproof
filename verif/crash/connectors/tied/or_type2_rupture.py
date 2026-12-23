r"""TYPE2 with rupture (``Spotflag`` 21): crashproof :class:`TiedType2Rupture` against OpenRadioss.

The lap joint of ``or_tied_compare.py`` (``runs/lap/LAP_0000.rad``: two elastic shell plates,
1 mm offset, 8 secondary nodes over 60 mm2, pull of plate 2 along x at 1 mm/ms) with
``Spotflag`` 21 and the rupture card of the Reference Guide; constant stress limits
(``/FUNCT/7`` normal, ``/FUNCT/8`` tangential), run to 1 ms:

- ``r21``: limits 0.1 GPa, ``Rupt`` 2, ``Max_T_Dist`` 0.3 mm;
- ``r21q``: limits 0.1 GPa, ``Rupt`` 1, ``Max_N_Dist`` = ``Max_T_Dist`` = 0.3 mm;
- ``r21s``: limits 0.02 GPa, ``Rupt`` 2, ``Max_T_Dist`` 0.3 mm.

Card layout (confirmed on the OpenRadioss starter listing, ``RUPTURE PARAMETERS``): line 1
``Rupt Ifiltr fct_IDsr fct_IDsn fct_IDst Isym`` (10 characters each) and ``Max_N_Dist
Max_T_Dist`` (20 each, columns 61-100); line 2 ``Fscalestress Fscalestr_rate Fscaledist Alpha
Area`` (20 each).

Usage::

    python3 or_type2_rupture.py decks <dir>            # write <dir>/<case>/<CASE>_000[01].rad
    ~/bin/pyfex or_type2_rupture.py compare <dir> [case ...]

``compare`` reads the OpenRadioss CSV (``th_to_csv``) of each case, runs the deck through
``model_from_radioss`` and prints: the plateau of the clamp force (the
force from the time derivative of the ``REACX`` impulses; plateau mean over 0.15-0.3 ms), the relative slip of the first
secondary node at the plateau, the time and slip of the rupture (impulse of the interface
constant), and the energy balance of the crashproof run (``max |ALLWK - ALLIE - ALLKE| /
max ALLWK``, run with ``hg_energy='trapezoid'``: the reader's default ``'radioss'`` integrates
the elastic membrane hourglass work with the end-of-increment force, as OpenRadioss reports it,
which over-books the hourglass energy once the rupture sets the plates ringing, 2-5 % of
ALLWK at 1 ms; the forces and the motion are the same with both, and the tie books exactly
the work of its forces, ``tests/test_tied_rupture2.py::test_lap_joint_energy_balance``). The plateau is the documented law
(`\sigma_{max}` times the secondary area); the stiffness of OpenRadioss' tie is not documented,
so the slip before the plateau is not compared.
"""
import csv
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, ROOT)

BASE = os.path.join(HERE, 'runs', 'lap')
CASES = {'r21': (2, 0.1, 1e20, 0.3), 'r21q': (1, 0.1, 0.3, 0.3), 'r21s': (2, 0.02, 1e20, 0.3)}
OLD = """/INTER/TYPE2/1
tie
         3         4         0         0         0         0         0                             0
"""


def f20(x):
    return '%20s' % repr(float(x))


def decks(out):
    src = open(os.path.join(BASE, 'LAP_0000.rad')).read()
    eng = open(os.path.join(BASE, 'LAP_0001.rad')).read()
    for name, (rupt, smax, maxn, maxt) in CASES.items():
        card = ("/INTER/TYPE2/1\ntie\n         3         4         0        21         0         0         0"
                "                             0\n"
                + "%10d%10d%10d%10d%10d%10d" % (rupt, 0, 0, 7, 8, 0) + f20(maxn) + f20(maxt) + "\n"
                + f20(1.) + f20(1.) + f20(1.) + f20(1.) + f20(0.) + "\n")
        fun = ("/FUNCT/7\nsn\n%20s%20s\n%20s%20s\n" % ('0', repr(smax), '1e3', repr(smax))
               + "/FUNCT/8\nst\n%20s%20s\n%20s%20s\n" % ('0', repr(smax), '1e3', repr(smax)))
        d = os.path.join(out, name)
        os.makedirs(d, exist_ok=True)
        U = name.upper()
        open(os.path.join(d, U + '_0000.rad'), 'w').write(src.replace(OLD, fun + card).replace('LAP', U))
        open(os.path.join(d, U + '_0001.rad'), 'w').write(
            eng.replace('LAP', U).replace('                 0.2\n', '                 1.0\n'))


def read_or(d, name):
    r = list(csv.reader(open(os.path.join(d, name, name.upper() + 'T01.csv'))))
    h = [x.strip() for x in r[0]]
    a = np.array([[float(x) for x in row] for row in r[1:]])

    def node(n, k):
        idx = [i for i, x in enumerate(h) if x.startswith('nodes') and x.split()[1] == str(n)]
        return a[:, idx[k]]
    t = a[:, 0]
    F = np.gradient(sum(node(n, 6) for n in (1, 6, 11)), t)
    slip = node(16, 0) - node(4, 0)
    tie = [i for i, x in enumerate(h) if x.startswith('tie')]
    imp = np.abs(a[:, tie]).sum(1)
    return t, F, slip, imp


def summary(t, F, slip, imp_or_failed, or_mode=True):
    pl = (t >= 0.15) & (t <= 0.3)
    if or_mode:
        last = np.flatnonzero(np.abs(np.diff(imp_or_failed)) > 1e-12 * np.abs(imp_or_failed).max())
        tr = t[last[-1] + 1] if len(last) else np.nan
    else:
        tr = t[np.argmax(imp_or_failed > 0)] if (imp_or_failed > 0).any() else np.nan
    sr = np.interp(tr, t, slip) if np.isfinite(tr) else np.nan
    return dict(F=np.mean(-F[pl]), slip_pl=np.mean(slip[pl]), t_rupt=tr, slip_rupt=sr)


def run_cp(d, name):
    import torch
    torch.set_default_dtype(torch.float64)
    from crashproof.explicit.from_radioss import model_from_radioss
    from crashproof.explicit.solver import CrashSolver
    U = name.upper()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_radioss(os.path.join(d, name, U + '_0000.rad'), os.path.join(d, name, U + '_0001.rad'),
                               strict=False, hg_energy='trapezoid')
    tie = m.radioss.ties[1]
    s = CrashSolver(m)
    T, Fx, SL, NF, E = [], [], [], [], []
    clamp = [0, 5, 10]
    while s.t < m.T * (1 - 1e-12):
        s.step()
        T.append(s.t)
        Fx.append(float(s.rf[clamp, 0].sum()))
        SL.append(float(s.u[15, 0] - s.u[3, 0]))
        NF.append(int((~tie.active).sum()))
        E.append([float(s.E[k]) for k in ('ALLWK', 'ALLIE', 'ALLKE')])
    T, Fx, SL, NF, E = map(np.array, (T, Fx, SL, NF, E))
    tf = tie.t_fail.numpy()
    return T, Fx, SL, NF, E, tie, tf


def compare(d, names):
    rows = []
    for name in names:
        t, F, slip, imp = read_or(d, name)
        so = summary(t, F, slip, imp, True)
        T, Fx, SL, NF, E, tie, tf = run_cp(d, name)
        sc = summary(T, Fx, SL, NF, False)
        A = float(tie.A.sum())
        smax = CASES[name][1]
        bal = np.abs(E[:, 0] - E[:, 1] - E[:, 2]).max() / max(np.abs(E[:, 0]).max(), 1e-300)
        print('%-5s sigma_max*A %.3f kN | plateau force OR %.3f cp %.3f (%+.1f%%) | slip at plateau OR %.4f '
              'cp %.4f | rupture t OR %.3f cp %.3f ms, slip OR %.3f cp %.3f mm | ties failed %d/%d, '
              'first %.3f last %.3f | balance %.1e'
              % (name, smax * A, so['F'], sc['F'], 100 * (sc['F'] / so['F'] - 1), so['slip_pl'], sc['slip_pl'],
                 so['t_rupt'], np.nanmax(tf) if np.isfinite(tf).any() else np.nan, so['slip_rupt'],
                 np.interp(np.nanmax(tf), T, SL) if np.isfinite(tf).any() else np.nan,
                 int(np.isfinite(tf).sum()), len(tf), np.nanmin(tf), np.nanmax(tf), bal), flush=True)
        rows.append((name, so, sc))
    return rows


if __name__ == '__main__':
    if sys.argv[1] == 'decks':
        decks(sys.argv[2])
    else:
        compare(sys.argv[2], sys.argv[3:] or list(CASES))
