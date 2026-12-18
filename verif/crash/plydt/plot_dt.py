r"""Figure of the time-step collapse of the composite tube with PlyDamage plies.

Left: the time increment over time of crashproof (default, the Abaqus/Explicit shell deletion
rule ``p_thick_fail = -0.875``, ``dmax = 0.99``; from the ``hist`` of the ``diag_dt.py`` npz
files) and of Abaqus/Explicit (``sta_dt.txt``: time, stable increment of the .sta file).
Right: the element time step over its initial value of the circumferential row of shells that
controls the collapse (block 0, elements 243 + 244 k), default run.

    python verif/crash/plydt/plot_dt.py diag_base.npz diag_abq7.npz diag_dmax99.npz sta_dt.txt out.png
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'   # default palette slots 1-4
INK, INK2 = '#191919', '#666666'


def main(base, abq7, dmax, sta, out):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 5.2), constrained_layout=True)
    series = []
    for f, lab, col in ((base, 'crashproof, default (dmax 1)', BLUE),
                        (abq7, 'crashproof, Abaqus deletion rule (7 of 8 plies); equal to the default to 0.34 ms', ORANGE),
                        (dmax, 'crashproof, dmax = 0.99', AQUA)):
        H = np.load(f)['hist']
        series.append((H[:, 1], H[:, 2], lab, col))
    A = np.loadtxt(sta, usecols=(0, 1))
    series.append((A[:, 0], A[:, 1], 'Abaqus/Explicit S4R, defaults (.sta, ~0.1 ms apart)', YELLOW))
    for i, (t, dt, lab, col) in enumerate(series):
        ax.plot(t, dt, color=col, lw=2, label=lab, marker='o' if i == 3 else None, ms=5,
                zorder=3 if i == 0 else 2, ls='--' if i == 1 else '-')
    ax.set_yscale('log')
    ax.set_xlim(0.2, 0.6)
    ax.set_xlabel('time (ms)', color=INK)
    ax.set_ylabel('time increment (ms)', color=INK)
    ax.set_title('Time increment of the tube', color=INK, loc='left')
    ax.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=1)
    z = np.load(base)
    ts = z['snap_t']
    els = [243 + 244 * k for k in range(10)]
    dte0 = z['lc0'][els] / z['c'][0]
    R = np.array([z['dte_%d' % j][els] / dte0 for j in range(len(ts))])
    for k in range(len(els)):
        bx.plot(ts, R[:, k], color=BLUE, lw=1.2, alpha=0.6)
    bx.set_yscale('log')
    bx.set_xlabel('time (ms)', color=INK)
    bx.set_ylabel('element time step / initial', color=INK)
    bx.set_title('Controlling row of shells (10 elements), default', color=INK, loc='left')
    bx.annotate('6 of 8 plies failed (fc),\n90° plies d_mc = 1, fibres intact:\nzero in-plane stiffness eigenvalue,\n'
                'L_c / L_c0 = 0.01, area 0.8 %', xy=(0.29, 0.011), xytext=(0.215, 0.05), fontsize=8, color=INK2,
                arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8))
    for a in (ax, bx):
        a.grid(True, which='major', color='#e6e6e6', lw=0.6)
        for sp in ('top', 'right'):
            a.spines[sp].set_visible(False)
        a.tick_params(colors=INK2)
    fig.savefig(out, dpi=150)
    print('wrote', out)


if __name__ == '__main__':
    main(*sys.argv[1:6])
