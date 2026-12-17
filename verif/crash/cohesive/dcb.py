r"""Double cantilever beam (mode I) with shell arms and a cohesive interface.

Two strips of 4-node shells (:class:`crashproof.explicit.shell4.Shell4`, elastic, nu = 0, one
element across the width) at z = +h/2 and z = -h/2, joined over ``x >= a0`` by zero-width
cohesive elements (:class:`crashproof.explicit.cohesive.Cohesive8`) whose bottom and top nodes are
the nodes of the two arms (geometric thickness h). The arm tips at x = 0 are pulled apart
(opening ``Delta``, smooth step over ``T``); the end x = L is clamped; uy, rx, rz are held
everywhere (plane beam). The load-opening curve is compared with simple beam theory and linear
elastic fracture mechanics:

    before growth   Delta = 2 P a0^3 / (3 E I)
    during growth   G = P^2 a^2 / (b E I) = GIC  =>  Delta = (2/3) (b GIC)^{3/2} (E I)^{1/2} / P^2

with I = b h^3 / 12 the second moment of one arm. Before growth the cohesive layer acts as an
elastic foundation of stiffness k = 2 EN b per arm, which adds the compliance of a crack longer
by about 1/lambda, lambda = (k / (4 E I))^{1/4}: the stiffness ratio (a0 / (a0 + 1/lambda))^3
is printed as ``foundation_estimate``. Units kg, mm, ms (kN, GPa, J).

    ~/bin/pyfex verif/crash/cohesive/dcb.py [dx] [T]
"""
import glob
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from crashproof.explicit.model import CrashModel, Prescribed, Amplitude  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ElasticPlaneStress  # noqa: E402
from crashproof.explicit.cohesive import Cohesive8, BilinearTractionSeparation  # noqa: E402

E, RHO, h, b, L, a0 = 70., 2.7e-6, 3., 5., 100., 30.
EN, TN, GIC = 100., 0.03, 0.5e-3


def build(dx=1.0, T=10., dmax=5.):
    nx = int(round(L / dx))
    xs = np.linspace(0., L, nx + 1)
    X = []
    for z in (-h / 2, h / 2):                       # arm 0 lower, arm 1 upper
        for y in (0., b):
            for x in xs:
                X.append((x, y, z))
    X = np.array(X)
    nid = lambda arm, j, i: arm * 2 * (nx + 1) + j * (nx + 1) + i
    shells = [[nid(arm, 0, i), nid(arm, 0, i + 1), nid(arm, 1, i + 1), nid(arm, 1, i)]
              for arm in (0, 1) for i in range(nx)]
    coh = [[nid(0, 0, i), nid(0, 0, i + 1), nid(0, 1, i + 1), nid(0, 1, i),
            nid(1, 0, i), nid(1, 0, i + 1), nid(1, 1, i + 1), nid(1, 1, i)]
           for i in range(nx) if xs[i] >= a0 - 1e-9]
    mat = BilinearTractionSeparation(EN=EN, TN=TN, TS=TN, GIC=GIC, GIIC=GIC)
    sh = Shell4(shells, h, ElasticPlaneStress(E, 0., RHO), N=3)
    co = Cohesive8(coh, mat, rho=0.)
    allN = np.arange(len(X))
    tipU = [nid(1, j, 0) for j in (0, 1)]
    tipL = [nid(0, j, 0) for j in (0, 1)]
    endN = [nid(a, j, nx) for a in (0, 1) for j in (0, 1)]
    amp = Amplitude('smooth', T=T)
    pres = [Prescribed(allN, (1, 3, 5)),
            Prescribed(np.array(endN), (0, 1, 2, 3, 4, 5)),
            Prescribed(np.array(tipU), (2,), 'displacement', dmax / 2, amp),
            Prescribed(np.array(tipL), (2,), 'displacement', -dmax / 2, amp)]
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[sh, co], prescribed=pres, T=T)
    return m, tipU, tipL


def P_lefm(D):
    r"""Load of the propagation branch at the opening ``D`` (LEFM, simple beam theory)"""
    EI = E * b * h ** 3 / 12
    return np.sqrt(2. / 3. * (b * GIC) ** 1.5 * EI ** 0.5 / D)


def metrics(o, dx, T):
    r"""Comparison of a load-opening history ``o`` (columns of the CSV) with LEFM"""
    D, P = o[:, 1], o[:, 2]
    EI = E * b * h ** 3 / 12
    k = int(np.argmax(P))
    Pc = np.sqrt(b * EI * GIC) / a0
    Dc = 2 * Pc * a0 ** 3 / (3 * EI)
    j = int(np.argmax(D > 0.2))
    lam = (2 * EN * b / (4 * EI)) ** 0.25             # beam on the elastic cohesive foundation
    prop = (D > 1.5 * Dc) & (D < 0.98 * D[-1])          # growth, before the end of the ramp
    rel = P[prop] / P_lefm(D[prop]) - 1
    return dict(dx=dx, T=T, Pmax=float(P[k]), D_at_Pmax=float(D[k]), Pc_lefm=float(Pc),
                Dc_lefm=float(Dc), Pmax_over_Plefm_at_D=float(P[k] / P_lefm(D[k])),
                secant_at_D02_over_beam=float((P[j] / D[j]) / (Pc / Dc)),
                foundation_estimate=float((a0 / (a0 + 1 / lam)) ** 3),
                prop_load_rel_err_mean=float(rel.mean()), prop_load_rel_err_rms=float(np.sqrt((rel ** 2).mean())),
                prop_load_rel_err_max=float(np.abs(rel).max()),
                dissipated=float(o[-1, 7]), GIC_times_deleted_area=float(o[-1, 8] * dx * b * GIC),
                energy_balance=float((o[-1, 3] - o[-1, 4] - o[-1, 5]) / o[-1, 3]), ndel=int(o[-1, 8]))


def run(dx=1.0, T=10., every=50):
    m, tipU, tipL = build(dx, T)
    S = CrashSolver(m)
    co = m.blocks[1]
    out = []
    t0 = time.time()

    def cb(s):
        P = float(s.rf[tipU, 2].sum())
        D = float(s.u[tipU, 2].mean() - s.u[tipL, 2].mean())
        ncr = int((~co.active).sum())
        out.append((s.t, D, P, s.E['ALLWK'], s.E['ALLIE'], s.E['ALLKE'], float(co.eint.sum()),
                    float(co.edis.sum()), ncr))
    S.run(every=every, callback=cb)
    wall = time.time() - t0
    o = np.array(out)
    fn = os.path.join(HERE, 'dcb_dx%g_T%g.csv' % (dx, T))
    np.savetxt(fn, o, delimiter=',', header='t,Delta,P,ALLWK,ALLIE,ALLKE,EIcoh,EDcoh,ndel')
    res = metrics(o, dx, T)
    res.update(inc=S.inc, wall_s=wall)
    print(json.dumps(res, indent=1))
    with open(os.path.join(HERE, 'dcb_dx%g_T%g.json' % (dx, T)), 'w') as f:
        json.dump(res, f, indent=1)
    return o, res


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'metrics':      # recompute from the saved CSVs
        for fn in sorted(glob.glob(os.path.join(HERE, 'dcb_dx*_T*.csv'))):
            dx, T = (float(x) for x in os.path.basename(fn)[6:-4].split('_T'))
            o = np.loadtxt(fn, delimiter=',')
            print(os.path.basename(fn), json.dumps(metrics(o, dx, T)))
        sys.exit()
    dx = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    T = float(sys.argv[2]) if len(sys.argv) > 2 else 10.
    run(dx, T)
