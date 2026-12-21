r"""Figure of the hourglass study: ALLHG/ALLIE in time for the variants (h = 2.667 mm, and the
1.6 mm demo with 1-point outer plies) and the split of ALLHG at the end (base vs 3,2,3 points).

``python plot_hg.py RUNDIR OUT.png`` with RUNDIR holding the ``hg_probe.py`` outputs (``*.npy``).
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']
INK, INK2 = '#191919', '#666666'


def main(rd, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
    runs = [('h27_base', 'npt 1,2,1 (as demo)'), ('h27_hr001', 'hr 0.001'),
            ('h27_npt323', 'npt 3,2,3'), ('h27_gauss222', 'npt 2,2,2 Gauss')]
    for (tag, lab), col in zip(runs, C):
        f = os.path.join(rd, tag + '.npy')
        if not os.path.exists(f):
            continue
        o = np.load(f)
        k = o[:, 6] > 500.
        a.plot(o[k, 0] * 1e3, 100 * o[k, 10] / o[k, 6], color=col, lw=2, label=lab + ', h 2.667')
    p10 = os.path.join(HERE, '..', 'ply_blowup', 'results', 'p10_default.csv')
    if os.path.exists(p10):
        o = np.loadtxt(p10, delimiter=',')
        k = (o[:, 4] > 500.) & (o[:, 0] < 2.7e-3)
        a.plot(o[k, 0] * 1e3, 100 * o[k, 8] / o[k, 4], color=C[4], lw=2, ls='--',
               label='npt 1,2,1, h 1.6 (p10 run)')
    a.axhspan(0, 5, color='#eeeeee', zorder=0)
    a.set_xlabel('time (ms)', color=INK)
    a.set_ylabel('ALLHG / ALLIE (%)', color=INK)
    a.legend(frameon=False, fontsize=8)
    a.set_title('(a) hourglass share of the internal energy', fontsize=10, color=INK, loc='left')
    # (b) split at the end
    parts = ['rotational viscous', 'membrane', 'out-of-plane']
    rows = []
    for tag, lab in (('h27_base', 'npt 1,2,1'), ('h27_npt323', 'npt 3,2,3')):
        f = os.path.join(rd, tag + '.npy')
        if not os.path.exists(f):
            continue
        r = np.load(f)[-1]
        for k, ply in enumerate(('bottom 0', 'middle 90', 'top 0')):
            c = r[11 + 13 * k:24 + 13 * k]
            rows.append(('%s, %s' % (lab, ply), [c[9], c[5] + c[6], c[7] + c[8]]))
    y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    for j, (p, col) in enumerate(zip(parts, C)):
        v = np.array([r[1][j] for r in rows])
        b.barh(y, v, left=left, color=col, height=0.6, edgecolor='white', linewidth=1, label=p)
        left += v
    for yi, tot in zip(y, left):
        b.text(tot + 5, yi, '%.0f' % tot, va='center', fontsize=8, color=INK)
    b.set_yticks(y)
    b.set_yticklabels([r[0] for r in rows], fontsize=8)
    b.set_xlabel('ALLHG at 2.6 ms (mJ), h 2.667', color=INK)
    b.legend(frameon=False, fontsize=8, loc='lower right')
    b.set_title('(b) split per ply and mode', fontsize=10, color=INK, loc='left')
    for ax in (a, b):
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
