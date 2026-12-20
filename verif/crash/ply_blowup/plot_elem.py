r"""Plot the history of the first blowing-up element (watch file of probe.py).

``python plot_elem.py watch.jsonl block elem out.png [csv]``
"""
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

fn, b, e, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
W = [json.loads(l) for l in open(fn)]
W = [w for w in W if w['b'] == b and w['e'] == e]
t = np.array([w['t'] for w in W]) * 1e3
A = np.array([w['A'] for w in W])
edr = np.array([w['edrill'] for w in W])
eint = np.array([w['eint'] for w in W])
ehg = np.array([w['ehg'] for w in W])
dte = np.array([w['dte'] for w in W])
emem = eint - ehg - edr
if len(sys.argv) > 5:
    np.savetxt(sys.argv[5], np.c_[t, A, dte, eint, ehg, edr, emem], delimiter=',',
               header='t_ms,A_mm2,dt_elem_s,eint_mJ,ehg_mJ,edrill_mJ,emembrane_mJ')
C1, C2, C3, TX = '#257de0', '#f47230', '#00b894', '#666666'
fig, ax = plt.subplots(3, 1, figsize=(6.5, 7), sharex=True)
for a in ax:
    a.grid(color='#e5e5e5', lw=0.6)
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)
ax[0].plot(t, A, color=C1, lw=2)
ax[0].set_ylabel('area (mm$^2$)')
ax[0].set_title('top ply, element %d: matrix failed (d$_{mc}$ = 1), crushed across the fibres' % e,
                fontsize=9, loc='left')
ax[1].plot(t, dte * 1e9, color=C1, lw=2)
ax[1].set_ylabel('element dt (ns)')
for y, c, lab in ((edr, C2, 'drilling'), (emem, C1, 'membrane + bending'), (ehg, C3, 'hourglass')):
    ax[2].plot(t, y, color=c, lw=2)
    ax[2].annotate(lab, (t[-1], y[-1]), xytext=(4, 0), textcoords='offset points', color=TX,
                   fontsize=8, va='center')
ax[2].set_ylabel('element energy (mJ)')
ax[2].set_xlabel('time (ms)')
ax[2].set_xlim(t[0], t[-1] + 0.25 * (t[-1] - t[0]))
fig.tight_layout()
fig.savefig(out, dpi=130)
print('saved', out)
