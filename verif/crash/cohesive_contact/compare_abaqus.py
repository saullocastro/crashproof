r"""Compare the DCB and ENF strips of crashproof (``strips.py``, CohesiveContact) with Abaqus/Explicit
(``abaqus_decks.py``; history CSV from ``extract_coh.py``).

    ~/bin/pyfex compare_abaqus.py <abaqus run dir> [dx]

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
#: specimen of the Abaqus comparison: arms h = 1.5 on 3.125 mm elements, strengths 5/8 MPa
DX, TAG, ABQ = 3.125, '_h1.5_T0.005', '_h15'


def abaqus(run, case, name=None, dx=3.125):
    name = name or case
    d = np.genfromtxt(os.path.join(run, name, name + '_hist.csv'), delimiter=',', names=True)
    n = d.dtype.names
    col = lambda node, var: [c for c in n if c.endswith('.%d%s' % (node, var)) or
                             c.endswith('11%d%s' % (node, var))][0]
    nx = int(round(100. / dx))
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


def crashproof(case, dx, kind='cc', tag=TAG):
    o = np.loadtxt(os.path.join(HERE, 'results', '%s_%s_dx%g%s.csv' % (case, kind, dx, tag)), delimiter=',')
    return o[:, 1], o[:, 2], o


def smooth(D, P, w=0.25, n=3000):
    """Force on a uniform grid of the opening, moving average over a window ``w`` (mm): removes
    the stress-wave oscillations and single-increment spikes of explicit runs"""
    g = np.linspace(D[0], D[-1], n)
    p = np.interp(g, D, P)
    k = max(1, int(round(w / (g[1] - g[0]))))
    pf = np.convolve(p, np.ones(k) / k, mode='same')
    h = k // 2
    return g[h:n - h], pf[h:n - h]


def compare(run, dx=DX, kind='cc'):
    out = {}
    curves = {}
    for case in ('dcb', 'enf'):
        Da, Pa, E = abaqus(run, case, case + ABQ, dx)
        Ea = Da.copy()
        Dc, Pc, o = crashproof(case, dx, kind)
        try:
            D8, P8, o8 = crashproof(case, dx, 'coh8')
        except OSError:
            D8 = None
        raw = dict(Pmax_raw_abq=float(Pa.max()), Pmax_raw_cp=float(Pc.max()))
        if D8 is not None:
            raw['Pmax_raw_coh8'] = float(P8.max())
            D8, P8 = smooth(D8, P8)
        Da, Pa = smooth(Da, Pa)
        Dc, Pc = smooth(Dc, Pc)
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
                 **raw, abq_final={k: float(v[-1]) for k, v in E.items()},
                 abq_at_peak={k: float(np.interp(Da[ka], Ea, v)) for k, v in E.items()})
        if D8 is not None:
            k8 = int(np.argmax(P8))
            r.update(Pmax_coh8=float(P8[k8]), ALLDMD_coh8=float(o8[-1, 6]))
        out[case] = r
        curves[case] = (Da, Pa, Dc, Pc, D8, P8 if D8 is not None else None)
    sfx = '' if kind == 'cc' else '_' + kind
    fn = os.path.join(HERE, 'results', 'abaqus_compare%s.json' % sfx)
    with open(fn, 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
        for a, case in zip(ax, ('dcb', 'enf')):
            Da, Pa, Dc, Pc, D8, P8 = curves[case]
            a.plot(Da, Pa, label='Abaqus/Explicit S4R, cohesive surfaces (0.25 mm moving average)')
            a.plot(Dc, Pc, '--', label='crashproof CohesiveContact (%s)' % kind)
            if D8 is not None:
                a.plot(D8, P8, ':', label='crashproof Cohesive8')
            a.set_xlabel('opening / deflection, mm')
            a.set_ylabel('force, kN')
            a.set_title(case.upper())
        ax[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(HERE, 'results', 'abaqus_compare%s.png' % sfx), dpi=120)
    except ImportError:
        pass
    return out


if __name__ == '__main__':
    compare(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else DX,
            sys.argv[3] if len(sys.argv) > 3 else 'cc')
