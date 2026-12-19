"""Figure of shear_diag.py: tangential separations of offset='normals' in the impact demonstrator
against those of Mindlin arms (shadow 'filtered'; 'averaged' in the recorded results) and the shells' own (t/2)*gamma terms.

    ~/bin/pyfex verif/crash/cohesive_contact/plot_shear_diag.py [npz]
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
C = ['#257de0', '#f47230', '#00b894']
DS0 = 40. / 1e5                       # shear onset separation TS / ES of the demonstrator


def main(fn):
    z = np.load(fn)
    h = z['hist']
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    t = h[:, 0] * 1e3
    a = ax[0]
    a.semilogy(t, h[:, 2], color=C[0], lw=2, label="'normals' (model)")
    a.semilogy(t, h[:, 3], color=C[1], lw=2, label='Mindlin arms (shadow)')
    a.semilogy(t, h[:, 5], color=C[2], lw=2, ls='--', label=r'shells $(t/2)\gamma$ terms')
    a.axhline(DS0, color='#666666', lw=1, ls=':')
    a.text(t[0] + 0.01, DS0 * 1.15, 'shear onset', color='#666666', fontsize=8)
    a.set_xlabel('time, ms')
    a.set_ylabel(r'max $|\delta_t|$, interface 0/90, mm')
    a.set_ylim(1e-5, 1)
    a.legend(fontsize=8, frameon=False)
    a = ax[1]
    k = 't0.0003_0'
    X = z[k + '__X']
    e = 40. - np.maximum(np.abs(X[:, 0]), np.abs(X[:, 1]))
    nt = lambda v: np.linalg.norm(v[:, :2], axis=1) + 1e-9
    a.semilogy(e, nt(z[k + '__d_model']), 'o', ms=3, color=C[0], label="'normals' (model)")
    a.semilogy(e, nt(z[k + '__d_avg']), 'o', ms=3, color=C[1], label='Mindlin arms (shadow)')
    a.axhline(DS0, color='#666666', lw=1, ls=':')
    a.set_xlabel('distance from the clamped edge, mm')
    a.set_ylabel(r'$|\delta_t|$ at 0.3 ms, mm')
    a.set_ylim(1e-7, 1e-1)
    a.legend(fontsize=8, frameon=False)
    for a in ax:
        a.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    out = os.path.splitext(fn)[0] + '.png'
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else
         os.path.join(HERE, 'results', 'shear_diag_normals_h1.6.npz'))
