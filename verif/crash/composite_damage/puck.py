r"""Puck criterion (:class:`~crashproof.explicit.ply_damage.PuckCriterion`): initiation
envelopes, fracture angle, and progressive damage after Puck initiation in shell elements.

``envelopes``: the `\sigma_2`-`\tau_{21}` envelope of E-glass/LY556 and the
`\sigma_1`-`\sigma_2` envelope of E-glass/MY750 (WWFE-I lamina strengths, Soden, Hinton and
Kaddour 1998; Puck's recommended inclinations for glass, `p_{\perp\parallel}^{(+)} = 0.30`,
`p_{\perp\parallel}^{(-)} = 0.25`, coupled `p_{\perp\perp}^{(-)}`). As the exposure is
homogeneous of degree one, the envelope point in the direction `\boldsymbol{n}` is
`\boldsymbol{n}/f(\boldsymbol{n})`: exact, no iteration. Closed form against the action-plane
search (radius and fracture angle), mode C fracture angle against the closed-form
`\cos\theta_{fp}`, and the characteristic points (`\tau_{21c}` at `-R_{\perp\perp}^A`, the
largest `\tau_{21}`, `\theta_{fp}` in pure transverse compression). Output: runs/puck_*.csv,
runs/puck_envelopes.png, runs/puck.json.

``shells``: one Shell4 element (0.5 mm, one 0.2 mm ply at 0 degrees) with
:class:`~crashproof.explicit.ply_damage.PlyDamage` and the Puck criterion, loaded to full
damage in fibre tension and compression, matrix tension and compression and in-plane shear:
dissipated energy (ALLDMD) against `G_I` times the crack area.

Usage: ``pyfex verif/crash/composite_damage/puck.py [envelopes] [shells]``.
"""
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, 'runs')

from crashproof.explicit.ply_damage import PuckCriterion  # noqa: E402

torch.set_default_dtype(torch.float64)

#: WWFE-I lamina strengths, MPa (Soden, Hinton and Kaddour 1998, Compos Sci Technol 58:1011)
LY556 = dict(XT=1140., XC=570., YT=35., YC=114., SL=72.)
MY750 = dict(XT=1280., XC=800., YT=40., YC=145., SL=73.)


def crit(m, **kw):
    return PuckCriterion(m['XT'], m['XC'], m['YT'], m['YC'], m['SL'], fibre='glass', **kw)


def envelopes():
    res = {}
    c, cs = crit(LY556), crit(LY556, method='search')
    phi = np.linspace(0., 2 * math.pi, 3601)[:-1]
    n = torch.as_tensor(np.stack((0 * phi, np.cos(phi), np.sin(phi)), 1))
    f, x = c.exposure(n)
    fs, xs = cs.exposure(n)
    fm, fsm = f.max(1)[0], fs.max(1)[0]
    P = n / fm[:, None]
    Ps = n / fsm[:, None]
    res['LY556'] = dict(
        RppA=c.RppA, p_pp_c=c.p_pp_c, tau21c=c.tau21c,
        radius_closed_vs_search_max_rel=float(((P - Ps).norm(dim=1) / P.norm(dim=1)).max()),
        theta_closed_vs_search_max_deg=float(np.degrees((x[:, 0].abs() - xs[:, 0].abs()).abs().max())),
        modes_equal=bool(torch.equal(x[:, 1], xs[:, 1])),
        tau_max=float(P[:, 2].max()), sigma2_at_tau_max=float(P[int(P[:, 2].argmax()), 1]),
        tau_at_sigma2_0=float(P[int(np.argmin(np.abs(phi - math.pi / 2))), 2]),
        theta_pure_compression_deg=float(np.degrees(x[int(np.argmin(np.abs(phi - math.pi))), 0])),
        theta_pure_compression_closed_deg=math.degrees(math.acos(math.sqrt(1. / (2 * (1 + c.p_pp_c))))))
    on = x[:, 1] == 3
    s2, t = P[on, 1], P[on, 2]
    cth = torch.sqrt(((c.RppA * t / (c.SL * s2)) ** 2 + 1.) / (2 * (1 + c.p_pp_c)))
    res['LY556']['mode_C_cos_theta_max_err'] = float((torch.cos(x[on, 0]) - cth).abs().max())
    res['LY556']['mode_C_theta_range_deg'] = [float(np.degrees(x[on, 0].min())),
                                              float(np.degrees(x[on, 0].max()))]
    np.savetxt(os.path.join(OUT, 'puck_LY556_s2_t21.csv'),
               np.column_stack((P[:, 1], P[:, 2], np.degrees(x[:, 0]), x[:, 1], Ps[:, 1], Ps[:, 2])),
               delimiter=',', header='sigma2,tau21,theta_fp_deg,mode,sigma2_search,tau21_search')
    # sigma1 - sigma2, E-glass/MY750 (no weakening factor eta_w1)
    c2, cs2 = crit(MY750), crit(MY750, method='search')
    n2 = torch.as_tensor(np.stack((np.cos(phi), np.sin(phi), 0 * phi), 1))
    f2, x2 = c2.exposure(n2)
    f2s, _ = cs2.exposure(n2)
    Q = n2 / f2.max(1)[0][:, None]
    Qs = n2 / f2s.max(1)[0][:, None]
    res['MY750'] = dict(RppA=c2.RppA, tau21c=c2.tau21c,
                        radius_closed_vs_search_max_rel=float(((Q - Qs).norm(dim=1) / Q.norm(dim=1)).max()))
    np.savetxt(os.path.join(OUT, 'puck_MY750_s1_s2.csv'), np.column_stack((Q[:, 0], Q[:, 1])),
               delimiter=',', header='sigma1,sigma2')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from crashproof.explicit.ply_damage import HashinCriterion
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
        h = HashinCriterion(LY556['XT'], LY556['XC'], LY556['YT'], LY556['YC'], LY556['SL'])
        fh = h.exposure(n)[0].max(1)[0]
        H = n / fh[:, None]
        ax[0].plot(P[:, 1], P[:, 2], 'k-', label='Puck (closed form)')
        ax[0].plot(Ps[::40, 1], Ps[::40, 2], 'C1o', ms=3, label='Puck (action-plane search)')
        ax[0].plot(H[:, 1], H[:, 2], 'C0--', label='Hashin (S_T = Y_C/2)')
        ax[0].set_xlabel('sigma_2, MPa')
        ax[0].set_ylabel('tau_21, MPa')
        ax[0].set_title('E-glass/LY556')
        ax[0].legend(fontsize=8)
        ax[1].plot(Q[:, 0], Q[:, 1], 'k-')
        ax[1].set_xlabel('sigma_1, MPa')
        ax[1].set_ylabel('sigma_2, MPa')
        ax[1].set_title('E-glass/MY750 (no eta_w1)')
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, 'puck_envelopes.png'), dpi=110)
    except ImportError:
        pass
    return res


def shells():
    import hashin_abaqus as ha
    from crashproof.explicit.composite import LayeredSection, Ply
    from crashproof.explicit.model import Amplitude, CrashModel, Prescribed
    from crashproof.explicit.ply_damage import PlyDamage, SV
    from crashproof.explicit.shell4 import Shell4
    from crashproof.explicit.solver import CrashSolver
    M = ha.MAT
    res = {}
    for case in ('ft', 'fc', 'mt', 'mc', 'sh'):
        cr = PuckCriterion(M['XT'], M['XC'], M['YT'], M['YC'], M['SL'], fibre='carbon')
        mat = PlyDamage(M['E1'], M['E2'], M['nu12'], M['G12'], M['rho'], cr, M['Gc'],
                        G13=M['G13'], G23=M['G23'])
        sec = LayeredSection([Ply(ha.TPLY, 0., mat, npt=1)])
        D = ha.model_def(case)
        b = Shell4(D['conn'], ha.TPLY, sec)
        e0, ef = ha.strain_limits(case, ha.H)
        sg = -1. if case in ('fc', 'mc') else 1.
        t, a = ha.smooth_path([0., 1.3 * ef], 2e-4, n=600)
        amp = Amplitude('table', t=t, f=sg * a)
        pres = [Prescribed(nn, d) for nn, d in D['fixed']]
        for nodes, k, sc in D['moved']:
            sc = np.broadcast_to(np.asarray(sc, float), (len(nodes),))[:, None]
            pres.append(Prescribed(nodes, (k,), 'displacement', sc, amp))
        s = CrashSolver(CrashModel(X0=D['X'], rot=np.ones(4, bool), blocks=[b], T=2e-4, prescribed=pres))
        while s.t < 2e-4 * (1 - 1e-12) and bool(b.active.all()):
            s.step()
        k = {'ft': 0, 'fc': 1, 'mt': 2, 'mc': 3, 'sh': 2}[case]
        G = M['Gc'][k] * ha.H * ha.TPLY
        sv = b.sv[0, 0]
        res[case] = dict(ALLDMD=s.E['ALLDMD'], G_times_area=G, ratio=s.E['ALLDMD'] / G,
                         d=sv[SV['d']].tolist(), deleted=not bool(b.active[0]),
                         iff_mode=float(sv[SV['iff_mode']]),
                         theta_fp_deg=math.degrees(float(sv[SV['theta']])),
                         ALLKE_end=s.E['ALLKE'], ALLWK=s.E['ALLWK'], ALLIE=s.E['ALLIE'])
        print(case, json.dumps(res[case]), flush=True)
    return res


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    todo = sys.argv[1:] or ['envelopes', 'shells']
    fn = os.path.join(OUT, 'puck.json')
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    for w in todo:
        res[w] = {'envelopes': envelopes, 'shells': shells}[w]()
        print(w, json.dumps(res[w], indent=1), flush=True)
    with open(fn, 'w') as f:
        json.dump(res, f, indent=1)
