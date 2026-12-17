r"""Compare the DCB and ENF strips of crashproof (``strips.py``, CohesiveContact) with Abaqus/Explicit
(``abaqus_decks.py``; history CSV from ``extract_coh.py``).

    python3 compare_abaqus.py <abaqus run dir> [dx]

Writes ``results/abaqus_compare.json`` and, with matplotlib, ``results/abaqus_compare.png``.
Metrics: peak force and opening at the peak, mean relative difference of the force on a common
opening grid (before and after the peak), final ALLDMD, and the Abaqus energy split (where the
elastic energy of the cohesive surfaces is booked).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def abaqus(run, case):
    d = np.genfromtxt(os.path.join(run, case, case + '_hist.csv'), delimiter=',', names=True)
    n = d.dtype.names
    col = lambda node, var: [c for c in n if c.endswith('.%d%s' % (node, var)) or
                             c.endswith('11%d%s' % (node, var))][0]
    nx = 100
    nid = lambda arm, j, i: 1 + arm * 2 * (nx + 1) + j * (nx + 1) + i
    if case == 'dcb':
        up = [nid(1, j, 0) for j in (0, 1)]
        lo = [nid(0, j, 0) for j in (0, 1)]
        P = sum(d[col(k, 'RF3')] for k in up)
        D = np.mean([d[col(k, 'U3')] for k in up], 0) - np.mean([d[col(k, 'U3')] for k in lo], 0)
    else:
        ld = [nid(1, j, nx // 2) for j in (0, 1)]
        P = -sum(d[col(k, 'RF3')] for k in ld)
        D = -np.mean([d[col(k, 'U3')] for k in ld], 0)
    E = {k: d[[c for c in n if c.endswith(k)][0]] for k in
         ('ALLIE', 'ALLSE', 'ALLDMD', 'ALLKE', 'ALLWK', 'ALLCD', 'ALLFD', 'ALLVD', 'ALLAE')}
    return D, P, E


def crashproof(case, dx):
    o = np.loadtxt(os.path.join(HERE, 'results', '%s_cc_dx%g.csv' % (case, dx)), delimiter=',')
    return o[:, 1], o[:, 2], o


def compare(run, dx=1.0):
    out = {}
    curves = {}
    for case in ('dcb', 'enf'):
        Da, Pa, E = abaqus(run, case)
        Dc, Pc, o = crashproof(case, dx)
        ka, kc = int(np.argmax(Pa)), int(np.argmax(Pc))
        grid = np.linspace(0.05 * Dc[-1], 0.97 * min(Da[-1], Dc[-1]), 200)
        ia = np.interp(grid, Da[:ka + 1], Pa[:ka + 1])
        ic = np.interp(grid, Dc[:kc + 1], Pc[:kc + 1])
        pre = grid < 0.9 * min(Da[ka], Dc[kc])
        post = grid > 1.1 * max(Da[ka], Dc[kc])
        ia2 = np.interp(grid, Da[ka:], Pa[ka:])
        ic2 = np.interp(grid, Dc[kc:], Pc[kc:])
        r = dict(Pmax_abq=float(Pa[ka]), Pmax_cp=float(Pc[kc]), Pmax_rel=float(Pc[kc] / Pa[ka] - 1),
                 D_at_Pmax_abq=float(Da[ka]), D_at_Pmax_cp=float(Dc[kc]),
                 pre_peak_rel_mean=float(np.mean(ic[pre] / ia[pre] - 1)) if pre.any() else None,
                 post_peak_rel_mean=float(np.mean(ic2[post] / ia2[post] - 1)) if post.any() else None,
                 ALLDMD_abq=float(E['ALLDMD'][-1]), ALLDMD_cp=float(o[-1, 6]),
                 abq_final={k: float(v[-1]) for k, v in E.items()},
                 abq_at_peak={k: float(v[ka]) for k, v in E.items()})
        out[case] = r
        curves[case] = (Da, Pa, Dc, Pc)
    fn = os.path.join(HERE, 'results', 'abaqus_compare.json')
    with open(fn, 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
        for a, case in zip(ax, ('dcb', 'enf')):
            Da, Pa, Dc, Pc = curves[case]
            a.plot(Da, Pa, label='Abaqus/Explicit S4R, cohesive surfaces')
            a.plot(Dc, Pc, '--', label='crashproof CohesiveContact')
            a.set_xlabel('opening / deflection, mm')
            a.set_ylabel('force, kN')
            a.set_title(case.upper())
        ax[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(HERE, 'results', 'abaqus_compare.png'), dpi=120)
    except ImportError:
        pass
    return out


if __name__ == '__main__':
    compare(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1.0)
