r"""Composite tube with PlyDamage plies run to its end time with the remedies of the time-step
collapse, against Abaqus/Explicit (S4R, built-in Hashin, defaults; ``abaqus_tube.py``).

Panels: bottom reaction against the impactor displacement (moving average over ``--win`` ms),
the energy taken from the impactor (initial minus current kinetic energy; the Abaqus ALLIE and
ALLDMD are not usable after 0.85 ms, see the report) and the deleted tube shells over time.
Prints the absorbed energy, the mean and peak force and the deleted shells at the end.

    python verif/crash/plydt/plot_fd.py tube_hist.csv tube_status.csv out.png tag=run_folder [...]
"""
import csv
import gzip
import sys

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLS = ['#257de0', '#f47230', '#00b894']   # default palette slots 1-3; Abaqus in ink
INK, INK2 = '#191919', '#666666'


def smooth(t, y, win):
    dt = np.median(np.diff(t))
    k = max(1, int(round(win / dt)))
    return np.convolve(y, np.ones(k) / k, mode='same')


def main(argv):
    hist, status, out = argv[:3]
    runs = [a.split('=', 1) for a in argv[3:]]
    win = 0.02
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.6), constrained_layout=True)
    rows = []
    for i, (tag, folder) in enumerate(runs):
        f = h5py.File(folder + '/history.h5', 'r')
        t, u = f['time'][:], -f['impactor_u3'][:]
        rf, ke, nd = f['bottom_rf3'][:], f['ALLKE'][:], f['deleted_shells'][:]
        axs[0].plot(u, smooth(t, rf, win) / 1e3, color=COLS[i], lw=1.6, label='crashproof, ' + tag)
        axs[1].plot(u, (ke[0] - ke) / 1e3, color=COLS[i], lw=1.6)
        axs[2].plot(t, nd, color=COLS[i], lw=1.6)
        rows.append((tag, u[-1], (ke[0] - ke[-1]) / 1e3, rf.max() / 1e3, (ke[0] - ke[-1]) / u[-1] / 1e3, nd[-1]))
    R = list(csv.DictReader(gzip.open(hist, 'rt') if hist.endswith('.gz') else open(hist)))
    t = np.array([float(r['t']) for r in R])
    u = -np.array([float(r['U3@30627']) for r in R])
    rf = np.array([float(r['RF3_bottom_sum']) for r in R])
    ke = np.array([float(r['ALLKE']) for r in R])
    S = np.array([[float(r['t']), float(r['deleted'])] for r in csv.DictReader(open(status))])
    axs[0].plot(u, smooth(t, rf, win) / 1e3, color=INK, lw=1.6, ls='--', label='Abaqus/Explicit S4R Hashin')
    axs[1].plot(u, (ke[0] - ke) / 1e3, color=INK, lw=1.6, ls='--')
    axs[2].plot(S[:, 0], S[:, 1], color=INK, lw=1.6, ls='--', marker='o', ms=4)
    rows.append(('Abaqus', u[-1], (ke[0] - ke[-1]) / 1e3, rf.max() / 1e3, (ke[0] - ke[-1]) / u[-1] / 1e3, S[-1, 1]))
    axs[0].set(xlabel='impactor displacement (mm)', ylabel='bottom reaction (kN), %g ms average' % win)
    axs[1].set(xlabel='impactor displacement (mm)', ylabel='energy taken from the impactor (J)')
    axs[2].set(xlabel='time (ms)', ylabel='deleted tube shells')
    axs[0].legend(frameon=False, fontsize=8, loc='upper right')
    for a, ttl in zip(axs, ('Force', 'Absorbed energy', 'Deleted shells')):
        a.set_title(ttl, loc='left', color=INK)
        a.grid(True, color='#e6e6e6', lw=0.6)
        for sp in ('top', 'right'):
            a.spines[sp].set_visible(False)
        a.tick_params(colors=INK2)
    fig.savefig(out, dpi=150)
    print('%-8s %8s %10s %9s %10s %8s' % ('run', 'u (mm)', 'E abs (J)', 'Fmax (kN)', 'Fmean (kN)', 'deleted'))
    for r in rows:
        print('%-8s %8.2f %10.1f %9.1f %10.2f %8d' % r)
    print('wrote', out)


if __name__ == '__main__':
    main(sys.argv[1:])
