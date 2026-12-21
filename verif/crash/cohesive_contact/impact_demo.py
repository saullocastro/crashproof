r"""Demonstrator: low-velocity impact on a [0/90]s plate of stacked shells with ply damage and
cohesive contact between the layers.

Square plate 80 x 80 mm, [0/90/90/0] with 1 mm plies, modelled as three shell layers (ply
groups 0 | 90 90 | 0, thicknesses 1, 2, 1 mm, :class:`crashproof.explicit.shell4.Shell4` with a
one-ply :class:`~crashproof.explicit.composite.LayeredSection` of
:class:`~crashproof.explicit.ply_damage.PlyDamage` (Hashin), mid-surfaces 1.5 mm apart) and two
:class:`~crashproof.explicit.cohesive_contact.CohesiveContact` interfaces at the 0/90 and 90/0
interfaces (bilinear BK law). The edges of all layers are clamped. A rigid spherical impactor
(diameter 16 mm, mass 2 kg, ``RigidWallSphere`` with a wall node) hits the top layer at the
centre with 3 m/s (9 J). Units N, mm, s, tonne.

Reports: delaminated (released) and damaged areas of each interface, dissipated energies (ply
damage and interface damage, the ALLDMD split), energy balance, impactor force and
displacement. ``python impact_demo.py [h] [T] [device] [offset] [suffix] [contact] [dtdam] [npt=a,b,c]
[rule=midpoint] [sections=onepoint]`` (``npt`` the points of the plies of the three layers and ``rule``
their rule, default two Gauss points per ply, ``2,2,2`` and ``gauss``; ``sections=onepoint`` gives back
the sections before 2026-12-21, ``npt=1,2,1 rule=midpoint``; results tagged with
the offset if given, ``default`` for the default, and the suffix; ``dtdam`` after ``contact``
switches on the time step of the plies on their damaged moduli; ``contact`` 1 adds a
frictionless Type7 contact between adjacent layers, coupled to the interfaces so that it acts
on released pairs only: without it released layers can pass through each other and, once the
top layer gives way, the impactor, which touches the top layer only, is no longer stopped).
The contact built here is the one that ``CohesiveContact(layer_contact='auto')``, the default
since 2026-12, builds by itself; ``contact`` 0 switches it off (``layer_contact=False``).
The balance must include the contact energy ALLCT (column ``ALLCT``). Default sections (since
2026-12-21): two Gauss points per ply, the stacked-shell crash recipe (ALLHG/ALLIE 2.1 % at h 1.6).
The former sections (:data:`ONEPOINT`, 1-point outer plies, used by the results before that date and
by the probes of ``verif/crash/ply_blowup``, ``layer_contact`` and ``shear_diag.py``) have no bending
stiffness in the outer plies and put 21-34 % of ALLIE into hourglass energy
(``verif/crash/hourglass``). Before the release
offset of the coupled Type7 (2026-12) the contact created energy at each release inside its
gap (h = 1.6 mm: 495 mJ by 1.6 ms, the +4 to +5 % balance reported without ALLCT; diagnosis
in ``verif/crash/layer_contact``).
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from crashproof.explicit.cohesive import BilinearTractionSeparation  # noqa: E402
from crashproof.explicit.cohesive_contact import CohesiveContact  # noqa: E402
from crashproof.explicit.composite import LayeredSection, Ply  # noqa: E402
from crashproof.explicit.contact import Surface, Type7  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.ply_damage import HashinCriterion, PlyDamage  # noqa: E402
from crashproof.explicit.rwall_shapes import RigidWallSphere  # noqa: E402
from crashproof.explicit.shell4 import Shell4  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

#: sections of the three layers (points per ply, rule): default, two Gauss points per ply
GAUSS2 = dict(npt=(2, 2, 2), rule='gauss')
#: former sections (before 2026-12-21): 1-point outer plies, two midpoint points in the middle layer
ONEPOINT = dict(npt=(1, 2, 1), rule='midpoint')
MAT = dict(E1=135000., E2=9000., nu12=0.3, G12=5000., G13=5000., G23=3500., rho=1.6e-9,
           XT=2200., XC=1200., YT=60., YC=150., SL=80., ST=75., Gc=(12., 10., 0.6, 1.2))
#: interface: K = 1e5 N/mm^3 (about 50 E3 / t of the sublaminate), strengths 20/40 MPa
COH = dict(EN=1e5, ES=1e5, TN=20., TS=40., GIC=0.3, GIIC=1.0, mixed='bk', eta=2.)
LW, TPLY, DIA, MASS, V0 = 80., 1., 16., 2e-3, 3000.


def ply_material():
    m = MAT
    cr = HashinCriterion(m['XT'], m['XC'], m['YT'], m['YC'], m['SL'], m['ST'])
    return PlyDamage(m['E1'], m['E2'], m['nu12'], m['G12'], m['rho'], cr, m['Gc'], eta=1e-6,
                     G13=m['G13'], G23=m['G23'])


def build(hx=1.6, T=3e-3, offset=None, contact=False, dt_damaged=False, npt=(2, 2, 2),
          shell=None, shell_kw=None, rule='gauss'):
    r"""Model of the demonstrator; ``npt`` points per ply of the three layers, ``shell`` the shell
    class (default :class:`Shell4`), ``shell_kw`` its extra options (hourglass coefficients) and
    ``rule`` the rule of the points of the plies (:class:`LayeredSection`); default
    :data:`GAUSS2`, ``**ONEPOINT`` for the former sections"""
    n = int(round(LW / hx))
    xs = np.linspace(-LW / 2, LW / 2, n + 1)
    P = np.array([[x, y, 0.] for y in xs for x in xs])
    conn = np.array([[j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1,
                      (j + 1) * (n + 1) + i] for j in range(n) for i in range(n)])
    npl = len(P)
    t = [TPLY, 2 * TPLY, TPLY]
    ang = [0., 90., 0.]
    z = [0., 0.5 * (t[0] + t[1]), 0.5 * (t[0] + t[1]) + 0.5 * (t[1] + t[2])]
    X = np.vstack([P + [0, 0, zi] for zi in z])
    mat = ply_material()
    blocks, layers = [], []
    for k in range(3):
        sec = LayeredSection([Ply(t[k], ang[k], mat, npt=npt[k])], ref=(1., 0., 0.), rule=rule)
        c = conn + k * npl
        layers.append(c)
        blocks.append((shell or Shell4)(c, t[k], sec, N=sec.N, **dict(dict(drilling=1.), **(shell_kw or {}))))
    law = BilinearTractionSeparation(**COH)
    kw = {} if offset is None else dict(offset=offset)
    # optional frictionless Type7 contact between adjacent layers (gap (t_k + t_k+1)/2),
    # coupled to the interface: it acts on released pairs only
    cts = [Type7(np.unique(layers[k + 1]), Surface(layers[k], thick=t[k], kseg=MAT['E2'] * t[k]),
                 igap=1000, gap_min=0.5 * (t[k] + t[k + 1]), vis_s=0.) for k in range(2)] \
        if contact else [None, None]
    itfs = [CohesiveContact(layers[k + 1], layers[k], law, t_main=t[k], t_sec=t[k + 1],
                            name='interface %d' % k, contacts=[cts[k]] if contact else [],
                            layer_contact='auto' if contact else False, **kw)
            for k in range(2)]
    blocks += itfs
    # wall node: impactor centre, just above the top layer
    ztop = z[2] + 0.5 * t[2]
    X = np.vstack([X, [[0., 0., ztop + DIA / 2 + 0.05]]])
    wn = len(X) - 1
    rot = np.ones(len(X), bool)
    rot[wn] = False
    top = np.arange(2 * npl, 3 * npl)
    wall = RigidWallSphere(DIA, M=X[wn], nodes=top, node=wn, mass=MASS, v0=(0., 0., -V0),
                           name='impactor')
    edge = np.where((np.abs(P[:, 0]) > LW / 2 - 1e-9) | (np.abs(P[:, 1]) > LW / 2 - 1e-9))[0]
    clamp = np.concatenate([edge + k * npl for k in range(3)])
    pres = [Prescribed(clamp, (0, 1, 2, 3, 4, 5)), Prescribed(np.array([wn]), (0, 1))]
    m = CrashModel(X0=X, rot=rot, blocks=blocks, walls=[wall], prescribed=pres, T=T,
                   contacts=[c for c in cts if c is not None])
    if dt_damaged:        # time step of the plies on their damaged moduli (off by default)
        from crashproof.explicit.shell4 import set_dt_damaged
        set_dt_damaged(m, blocks=[0, 1, 2])
    return m, itfs, wall, wn, npl


def run(hx=1.6, T=3e-3, device='cpu', every=100, offset=None, extra='', contact=False, dt_damaged=False,
        npt=(2, 2, 2), rule='gauss'):
    torch.set_default_dtype(torch.float64)
    m, itfs, wall, wn, npl = build(hx, T, offset, contact, dt_damaged, npt=npt, rule=rule)
    sfx = ('' if offset is None else '_' + offset) + extra
    t0 = time.time()
    s = CrashSolver(m, device=device)
    rec = []
    fpk = [0.]

    def cb(s):
        E = s.E
        fpk[0] = max(fpk[0], float(wall.fn.norm()))      # impactor force (sampled at the records)
        ply_dis = sum(float(b.edis.sum()) for b in m.blocks[:3] if hasattr(b, 'edis'))
        h = [it.history() for it in itfs]
        rec.append([s.t, float(s.u[wn, 2]), float(s.v[wn, 2]), E['ALLWK'], E['ALLIE'], E['ALLKE'],
                    E['ALLDMD'], ply_dis, h[0]['edis'], h[1]['edis'], h[0]['area_released'],
                    h[1]['area_released'], h[0]['area_damaged'], h[1]['area_damaged'],
                    float(wall.energy) if hasattr(wall, 'energy') else 0., E['ALLCT']]
                   + [c.energy - c.eelastic for c in m.contacts] + [E['ALLHG']])
        # end of the impact: impactor moving up and its velocity unchanged over 0.2 ms
        # (no contact force any more)
        k = [i for i in range(len(rec)) if rec[i][0] >= s.t - 2e-4]
        if rec[-1][2] > 0 and k and rec[k[0]][2] > 0 and k[0] < len(rec) - 1 and \
                abs(rec[-1][2] - rec[k[0]][2]) < 1e-3 * abs(rec[-1][2]):
            s.stop = True
        if len(rec) % 50 == 0:                         # partial history (long runs)
            np.savetxt(os.path.join(HERE, 'results', 'impact_h%g_%s%s_partial.csv' % (hx, device, sfx)),
                       np.array(rec), delimiter=',')
    s.run(every=every, callback=cb)
    wall_s = time.time() - t0
    o = np.array(rec)
    tag = 'impact_h%g_%s%s' % (hx, device, sfx)
    out = os.path.join(HERE, 'results')
    os.makedirs(out, exist_ok=True)
    np.savetxt(os.path.join(out, tag + '.csv'), o, delimiter=',',
               header='t,u_imp,v_imp,ALLWK,ALLIE,ALLKE,ALLDMD,ply_edis,itf0_edis,itf1_edis,'
                      'itf0_A_rel,itf1_A_rel,itf0_A_dmg,itf1_A_dmg,wall_energy,ALLCT'
                      + ''.join(',ct%d_residual' % k for k in range(len(m.contacts))) + ',ALLHG')
    ke_imp0 = 0.5 * MASS * V0 ** 2
    v_end = float(s.v[wn, 2])
    ke_imp = 0.5 * MASS * v_end ** 2
    ndel = [int((~b.active).sum()) if hasattr(b, 'active') else 0 for b in m.blocks[:3]]
    res = dict(h=hx, T=T, device=device, inc=s.inc, wall_s=wall_s, impact_energy=ke_imp0,
               impactor_v_end=v_end, impactor_ke_end=ke_imp, u_imp_min=float(o[:, 1].min()),
               ALLWK=float(o[-1, 3]), ALLIE=float(o[-1, 4]), ALLKE=float(o[-1, 5]),
               ALLDMD=float(o[-1, 6]), ALLDMD_ply=float(o[-1, 7]), ALLCT=float(o[-1, 15]),
               energy_balance=float((ke_imp0 + o[-1, 3] - o[-1, 4] - o[-1, 5] - o[-1, 15]) / ke_imp0),
               contact_residual=[float(v) for v in o[-1, 16:-1]], ALLHG=float(o[-1, -1]),
               npt=list(npt), rule=rule, F_peak=fpk[0],
               v_imp_min=float(o[:, 2].min()), v_imp_max=float(o[:, 2].max()),
               ALLDMD_itf=[float(o[-1, 8]), float(o[-1, 9])],
               area_released=[float(o[-1, 10]), float(o[-1, 11])],
               area_damaged=[float(o[-1, 12]), float(o[-1, 13])],
               eroded_shells=ndel, history=[it.history() for it in itfs],
               dt_end=float(s.dt))
    print(json.dumps(res, indent=1))
    with open(os.path.join(out, tag + '.json'), 'w') as f:
        json.dump(res, f, indent=1)
    # released / damaged maps of the interfaces (for figures)
    np.savez_compressed(os.path.join(out, tag + '_maps.npz'),
                        **{'X%d' % k: (m.X0[it.sec.cpu().numpy()]) for k, it in enumerate(itfs)},
                        **{'D%d' % k: it.D.cpu().numpy() for k, it in enumerate(itfs)},
                        **{'act%d' % k: it.active.cpu().numpy() for k, it in enumerate(itfs)})
    return res


if __name__ == '__main__':
    # options key=value anywhere after the script name: npt=3,2,3 (points per ply of the three
    # layers, default 2,2,2), rule=midpoint (default gauss), sections=onepoint (former 1,2,1 midpoint)
    kv = dict(x.split('=', 1) for x in sys.argv[1:] if '=' in x)
    sec = dict(ONEPOINT if kv.get('sections') == 'onepoint' else GAUSS2)
    if 'npt' in kv:
        sec['npt'] = tuple(int(x) for x in kv['npt'].split(','))
    sec['rule'] = kv.get('rule', sec['rule'])
    sys.argv = [x for x in sys.argv if '=' not in x]
    hx = float(sys.argv[1]) if len(sys.argv) > 1 else 1.6
    T = float(sys.argv[2]) if len(sys.argv) > 2 else 3e-3
    dev = sys.argv[3] if len(sys.argv) > 3 else 'cpu'
    off = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != 'default' else None
    run(hx, T, dev, offset=off, extra=sys.argv[5] if len(sys.argv) > 5 else '',
        contact=len(sys.argv) > 6 and sys.argv[6] == '1',
        dt_damaged=len(sys.argv) > 7 and sys.argv[7] == 'dtdam',
        **sec)
