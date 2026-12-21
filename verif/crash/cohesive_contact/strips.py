r"""Two-layer shell strips with a cohesive interface: CohesiveContact against Cohesive8 and LEFM.

Two strips of 4-node shells (:class:`crashproof.explicit.shell4.Shell4`, elastic, nu = 0, one
element across the width b) with mid-surfaces at z = -h/2 (lower arm) and z = +h/2 (upper arm),
length 100 mm, bonded over x >= a0 by either

- ``cc``: :class:`crashproof.explicit.cohesive_contact.CohesiveContact` (secondary = upper arm,
  main = lower arm, node to surface), or
- ``coh8``: a layer of zero-width :class:`crashproof.explicit.cohesive.Cohesive8` elements on the
  same nodes (geometric thickness h),

with the same :class:`~crashproof.explicit.cohesive.BilinearTractionSeparation`. uy, rx, rz are
held everywhere (plane beam). Three specimens:

- ``dcb`` (mode I; double cantilever beam, a0 = 30): the arm tips at x = 0 pulled apart
  (opening Delta), x = 100 clamped;
- ``enf`` (mode II; end-notched flexure, span 2L = 100, a0 = 35 = 0.7 L): lower arm on
  supports at x = 0 and x = 100, the upper arm pushed down at x = 50 (displacement Delta);
- ``slb`` (mixed mode, G_II/G = 3/7; single-leg bending, a0 = 35): as ENF but the support at
  x = 0 holds the upper arm, the lower arm is free there.

ENF and SLB have a frictionless Type7 contact between the arms (secondary upper nodes, main lower
segments, gap h): for ``cc`` over the whole length, coupled to the interface (``contacts=``,
no contact on bonded pairs), for ``coh8`` over the precrack only. Displacement-controlled with
a smooth step over T.

References for the load-displacement curves are Timoshenko-beam LEFM (k = 5/6) as derived in
``lefm`` below: DCB compliance C = 8 a^3/(E b h^3) + 2 a/(k G b h) (Williams 1989 corrected
beam theory adds the crack-length correction chi h, printed as well); ENF C = (3 a^3 + 2 L^3)/
(8 E b h^3) + L/(4 k G b h) (Carlsson, Gillespie and Pipes 1986); SLB C = (7 a^3 + 2 L^3)/
(8 E b h^3) + (a + 2 L)/(8 k G b h); G = P^2/(2 b) dC/da = G_c. Units kg, mm, ms (kN, GPa, J).

    ~/bin/pyfex verif/crash/cohesive_contact/strips.py <case> <kind> [dx] [T] [h TN TS]

``kind`` ``cc`` uses the default offset of CohesiveContact, ``cc_<offset>`` (e.g. ``cc_filtered``)
a given one. Result files ``*_cc_averaged*`` are historical (offset removed in 2026-12).
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from crashproof.explicit.model import CrashModel, Prescribed, Amplitude  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ElasticPlaneStress  # noqa: E402
from crashproof.explicit.cohesive import Cohesive8, BilinearTractionSeparation  # noqa: E402
from crashproof.explicit.cohesive_contact import CohesiveContact  # noqa: E402
from crashproof.explicit.contact import Surface, Type7  # noqa: E402

E, NU, RHO, h, b, LT = 70., 0., 2.7e-6, 3., 5., 100.
G = E / (2 * (1 + NU))
KS = 5. / 6.
LAW = dict(EN=100., ES=100., TN=0.03, TS=0.04, GIC=0.5e-3, GIIC=1.0e-3, mixed='bk', eta=2.)
A0 = dict(dcb=30., enf=35., slb=35.)
DMAX = dict(dcb=6., enf=2.5, slb=2.)


def law():
    return BilinearTractionSeparation(**LAW)


def build(case, kind, dx=1.0, T=10.):
    nx = int(round(LT / dx))
    xs = np.linspace(0., LT, nx + 1)
    a0 = A0[case]
    X = np.array([(x, y, z) for z in (-h / 2, h / 2) for y in (0., b) for x in xs])
    nid = lambda arm, j, i: arm * 2 * (nx + 1) + j * (nx + 1) + i
    sh = [[nid(arm, 0, i), nid(arm, 0, i + 1), nid(arm, 1, i + 1), nid(arm, 1, i)]
          for arm in (0, 1) for i in range(nx)]
    sh = np.array(sh)
    low, up = sh[:nx], sh[nx:]
    bonded = np.array([xs[i] >= a0 - 1e-9 for i in range(nx)])
    blocks = [Shell4(sh, h, ElasticPlaneStress(E, NU, RHO), N=3)]
    contacts = []
    need_ct = case in ('enf', 'slb')
    if kind.startswith('cc'):
        ct = None
        if need_ct:
            ct = Type7(np.unique(up), Surface(low, thick=h, kseg=E * h), igap=1000, gap_min=h,
                       vis_s=0.)
            contacts.append(ct)
        kw = dict(offset=kind.split('_', 1)[1]) if '_' in kind else {}   # e.g. cc_filtered
        itf = CohesiveContact(up[bonded], low[bonded], law(), t_main=h, t_sec=h,
                              contacts=[ct] if ct is not None else [],
                              layer_contact='auto' if ct is not None else False, **kw)
    else:
        itf = Cohesive8(np.hstack([low[bonded], up[bonded]]), law(), rho=0.)
        if need_ct:
            pre = np.unique(up[~bonded])
            contacts.append(Type7(pre, Surface(low[~bonded], thick=h, kseg=E * h), igap=1000,
                                  gap_min=h, vis_s=0.))
    blocks.append(itf)
    allN = np.arange(len(X))
    amp = Amplitude('smooth', T=T)
    D = DMAX[case]
    pres = [Prescribed(allN, (1, 3, 5))]
    if case == 'dcb':
        tipU = [nid(1, j, 0) for j in (0, 1)]
        tipL = [nid(0, j, 0) for j in (0, 1)]
        endN = [nid(a, j, nx) for a in (0, 1) for j in (0, 1)]
        pres += [Prescribed(np.array(endN), (0, 1, 2, 3, 4, 5)),
                 Prescribed(np.array(tipU), (2,), 'displacement', D / 2, amp),
                 Prescribed(np.array(tipL), (2,), 'displacement', -D / 2, amp)]
        meas = (tipU, tipL)
    else:
        im = nx // 2
        load = [nid(1, j, im) for j in (0, 1)]
        right = [nid(0, j, nx) for j in (0, 1)]
        left = [nid(1 if case == 'slb' else 0, j, 0) for j in (0, 1)]
        pres += [Prescribed(np.array(right), (0, 2)), Prescribed(np.array(left), (2,)),
                 Prescribed(np.array(load), (2,), 'displacement', -D, amp)]
        meas = (load, None)
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=blocks, contacts=contacts,
                   prescribed=pres, T=T)
    return m, meas, itf


# ---------------------------------------------------------------------------------------------
def lefm(case, a):
    r"""Compliance C(a) and dC/da of the Timoshenko-beam specimen (see the module docstring)"""
    Ebh3 = E * b * h ** 3
    kGbh = KS * G * b * h
    L = LT / 2
    if case == 'dcb':
        return 8 * a ** 3 / Ebh3 + 2 * a / kGbh, 24 * a ** 2 / Ebh3 + 2 / kGbh
    if case == 'enf':
        return (3 * a ** 3 + 2 * L ** 3) / (8 * Ebh3) + L / (4 * kGbh), 9 * a ** 2 / (8 * Ebh3)
    return (7 * a ** 3 + 2 * L ** 3) / (8 * Ebh3) + (a + 2 * L) / (8 * kGbh), \
        21 * a ** 2 / (8 * Ebh3) + 1 / (8 * kGbh)


def Gc_case(case):
    m = law()
    if case == 'dcb':
        return m.GIC
    if case == 'enf':
        return m.GIIC
    import torch
    return float(m.fracture_energy(torch.tensor(3. / 7., dtype=torch.float64)))


def lefm_curve(case, a_shift=0.):
    r"""Elastic line and propagation branch (Delta, P) of LEFM; ``a_shift`` adds a crack-length
    correction (chi h of Williams' corrected beam theory)"""
    a0 = A0[case] + a_shift
    Gc = Gc_case(case)
    C0, dC0 = lefm(case, a0)
    Pc = np.sqrt(2 * b * Gc / dC0)
    amax = (LT - 5.) if case == 'dcb' else LT / 2
    a = np.linspace(a0, amax, 400)
    C, dC = lefm(case, a)
    P = np.sqrt(2 * b * Gc / dC)
    return dict(C0=C0, Pc=Pc, Dc=C0 * Pc, D=C * P, P=P, a=a)


def chi_williams():
    r"""Crack-length correction factor of Williams (1989) for an orthotropic (here isotropic) arm"""
    Gam = 1.18 * np.sqrt(E * E) / G
    return np.sqrt(E / (11 * G) * (3 - 2 * (Gam / (1 + Gam)) ** 2))


def metrics(case, o, dx):
    D, P = o[:, 1], o[:, 2]
    k = int(np.argmax(P))
    ref = lefm_curve(case)
    cbt = lefm_curve(case, chi_williams() * h) if case == 'dcb' else None
    # propagation branch: after the peak, before the end of the ramp, within the LEFM range
    prop = (np.arange(len(D)) > k) & (D < 0.97 * D[-1]) & (D < ref['D'][-1]) & (D > 1.2 * D[k])
    Pl = np.interp(D[prop], ref['D'], ref['P'])
    rel = P[prop] / Pl - 1 if prop.any() else np.array([np.nan])
    j = int(np.argmax(D > 0.3 * ref['Dc']))
    res = dict(case=case, dx=dx, Pmax=float(P[k]), D_at_Pmax=float(D[k]), Pc_lefm=float(ref['Pc']),
               Dc_lefm=float(ref['Dc']), Pmax_over_Pc=float(P[k] / ref['Pc']),
               secant_over_lefm=float((P[j] / D[j]) / (1 / ref['C0'])),
               prop_rel_err_mean=float(rel.mean()), prop_rel_err_rms=float(np.sqrt((rel ** 2).mean())),
               n_prop=int(prop.sum()), Gc=Gc_case(case),
               ALLDMD=float(o[-1, 6]), area_released=float(o[-1, 7]),
               edis_released=float(o[-1, 8]),
               G_per_area=float(o[-1, 8] / o[-1, 7]) if o[-1, 7] > 0 else float('nan'),
               energy_balance=float((o[-1, 3] - o[-1, 4] - o[-1, 5] - o[-1, 9]) / o[-1, 3]),
               ke_max_over_wk=float(np.max(o[:, 5] / np.maximum(o[:, 3], 1e-30)) if len(o) else 0.))
    if cbt is not None:
        res['Pc_cbt'] = float(cbt['Pc'])
        res['Dc_cbt'] = float(cbt['Dc'])
        Pl2 = np.interp(D[prop], cbt['D'], cbt['P'])
        res['prop_rel_err_mean_cbt'] = float((P[prop] / Pl2 - 1).mean()) if prop.any() else float('nan')
    return res


def run(case, kind, dx=1.0, T=10., every=50, outdir=None):
    m, (pU, pL), itf = build(case, kind, dx, T)
    S = CrashSolver(m)
    out = []
    t0 = time.time()
    if kind.startswith('cc'):
        rel = lambda: ~itf.active
        Ael = lambda r: float((itf.area * r).sum())
    else:
        rel = lambda: ~itf.active
        Ael = lambda r: float((itf.A0 * r).sum())

    def cb(s):
        if case == 'dcb':
            P = float(s.rf[pU, 2].sum())
            D = float(s.u[pU, 2].mean() - s.u[pL, 2].mean())
        else:
            P = -float(s.rf[pU, 2].sum())
            D = -float(s.u[pU, 2].mean())
        r = rel()
        ect = sum(c.energy for c in m.contacts)
        out.append((s.t, D, P, s.E['ALLWK'], s.E['ALLIE'], s.E['ALLKE'], s.E['ALLDMD'], Ael(r),
                    float((itf.edis * r).sum()), ect))
    S.run(every=every, callback=cb)
    wall = time.time() - t0
    o = np.array(out)
    outdir = outdir or os.path.join(HERE, 'results')
    os.makedirs(outdir, exist_ok=True)
    tag = '%s_%s_dx%g' % (case, kind, dx) + ('' if h == 3. else '_h%g_T%g' % (h, LAW['TN']))
    np.savetxt(os.path.join(outdir, tag + '.csv'), o, delimiter=',',
               header='t,Delta,P,ALLWK,ALLIE,ALLKE,ALLDMD,area_released,edis_released,ALLCT')
    res = metrics(case, o, dx)
    res.update(kind=kind, T=T, inc=S.inc, wall_s=wall)
    with open(os.path.join(outdir, tag + '.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res))
    return o, res


def set_variant(hv, TN=None, TS=None):
    r"""Arm thickness and strengths of the following runs. The Abaqus comparison uses arms of
    h = 1.5 on 3.125 mm elements (Abaqus/Explicit general contact scales down the contact
    thickness of shells that are thick relative to their facets, which would leave thick
    layers on fine meshes unbonded) with lower strengths (5 and 8 MPa), so that the cohesive
    zone spans two to three elements; see ``abaqus_decks.py``."""
    global h
    h = float(hv)
    if h != 3.:
        DMAX.update(dcb=15., enf=6., slb=5.)           # more compliant arms
    if TN is not None:
        LAW['TN'] = float(TN)
    if TS is not None:
        LAW['TS'] = float(TS)


if __name__ == '__main__':
    case, kind = sys.argv[1], sys.argv[2]
    dx = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    T = float(sys.argv[4]) if len(sys.argv) > 4 else 10.
    if len(sys.argv) > 5:
        set_variant(*sys.argv[5:8])
    run(case, kind, dx, T)
