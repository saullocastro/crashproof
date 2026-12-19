"""Damage maps of the two interfaces of the impact demonstrator for several offsets
(``results/impact_h<h>_cpu_<offset>_maps.npz`` of ``impact_demo.py``): damage D of bonded pairs,
released pairs in black; prints the released and damaged areas and the area with D > 0.5.

    ~/bin/pyfex verif/crash/cohesive_contact/plot_impact_maps.py <offset> [<offset> ...]
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def main(offsets, h=1.6):
    fig, ax = plt.subplots(2, len(offsets), figsize=(3.2 * len(offsets), 6.2), squeeze=False)
    for j, off in enumerate(offsets):
        z = np.load(os.path.join(HERE, 'results', 'impact_h%g_cpu_%s_maps.npz' % (h, off)))
        for k in range(2):
            X, D, act = z['X%d' % k], z['D%d' % k], z['act%d' % k]
            a = ax[k, j]
            sc = a.scatter(X[act, 0], X[act, 1], c=D[act], s=4, cmap='Blues', vmin=0, vmax=1,
                           marker='s', linewidths=0)
            a.scatter(X[~act, 0], X[~act, 1], c='#191919', s=4, marker='s', linewidths=0)
            a.set_aspect('equal')
            a.set_xticks([])
            a.set_yticks([])
            a.set_title("'%s', interface %s" % (off, ('0/90', '90/0')[k]), fontsize=9)
            A = h * h
            print(off, k, 'released %.0f mm2, D>0 %.0f, D>0.5 %.0f, D>0.01 %.0f' % (
                A * (~act).sum(), A * (act & (D > 0)).sum(), A * (act & (D > 0.5)).sum(),
                A * (act & (D > 0.01)).sum()))
    fig.colorbar(sc, ax=ax, shrink=0.6, label='damage D (released: black)')
    out = os.path.join(HERE, 'results', 'impact_maps_%s.png' % '_'.join(offsets))
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == '__main__':
    main(sys.argv[1:] or ['rotations', 'filtered'])
