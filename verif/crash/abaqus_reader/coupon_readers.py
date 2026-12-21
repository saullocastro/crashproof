r"""The coupon decks read by :class:`crashproof.deck.AbaqusDeck` and by the new reader
(:class:`crashproof.abaqus.AbaqusInput` through :func:`crashproof.abaqus.coupon_deck`) give the
same coupon model: counts, arrays, and a short run of the coupon solver.

    ~/bin/pyfex verif/crash/abaqus_reader/coupon_readers.py [n_inc] [deck ...]

Default decks: ``tests/data/se_ccf_shear.inp``, ``tests/data/se_ny_shear.inp`` and two full
coupon decks of the study (``runs/fe/smokex_UNC_F``, ``runs/fe/smoke_OHC_F_eta1em4``).
Writes ``runs/coupon_readers.json``.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
FE = os.path.expanduser('~/2026_paper_Humberto_graph_NN/runs/fe')
DECKS = [os.path.join(ROOT, 'tests/data/se_ccf_shear.inp'),
         os.path.join(ROOT, 'tests/data/se_ny_shear.inp'),
         os.path.join(FE, 'smokex_UNC_F/smokex_UNC_F.inp'),
         os.path.join(FE, 'f_OHC_S_XC420_G12p5/f_OHC_S_XC420_G12p5.inp'),
         os.path.join(FE, 'blind_NC_M_XC425_G40/blind_NC_M_XC425_G40.inp')]


def same_model(path, n_inc=50):
    import torch
    from crashproof.build import model_from_deck
    from crashproof.materials.ccf3d_mat import CCF3D
    from crashproof.solver import Solver
    out = {}
    ms = {}
    for r in ('deck', 'input'):
        t0 = time.time()
        ms[r] = model_from_deck(path, user_factory=CCF3D, reader=r)
        out['read_s_' + r] = time.time() - t0
    a, b = ms['deck'], ms['input']
    out['nodes'] = [len(a.nodes), len(b.nodes)]
    out['elements'] = [len(a.conn), len(b.conn)]
    out['materials'] = [len(a.materials), len(b.materials)]
    out['material_names'] = [m.name for m in b.materials]
    eq = {}
    for k in ('nodes', 'conn', 'emat', 'orient', 'presc', 'presc_val', 'node_map'):
        eq[k] = bool(np.array_equal(getattr(a, k), getattr(b, k)))
    eq['groups'] = sorted(a.groups) == sorted(b.groups) and all(
        np.array_equal(a.groups[g], b.groups[g]) for g in a.groups)
    for k in ('T', 'T_amp', 'bulk', 'mass_scaling_dt'):
        eq[k] = getattr(a, k) == getattr(b, k)
    eq['material_props'] = all(vars(ma).keys() == vars(mb).keys() for ma, mb in
                               zip(a.materials, b.materials))
    out['equal'] = eq
    # short run, both
    hist = {}
    for r, m in ms.items():
        s = Solver(m)
        for _ in range(n_inc):
            s.step()
        hist[r] = (s.u.clone(), s.rf.clone(), s.t)
    out['n_inc'] = n_inc
    out['run_max_abs_diff_u'] = float((hist['deck'][0] - hist['input'][0]).abs().max())
    out['run_max_abs_diff_rf'] = float((hist['deck'][1] - hist['input'][1]).abs().max())
    out['run_t'] = [float(hist['deck'][2]), float(hist['input'][2])]
    return out


if __name__ == '__main__':
    import torch
    torch.set_default_dtype(torch.float64)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    decks = sys.argv[2:] or DECKS
    res = {}
    for p in decks:
        if not os.path.exists(p):
            print('missing', p)
            continue
        r = same_model(p, n)
        res[os.path.basename(p)] = r
        print(os.path.basename(p), json.dumps(r), flush=True)
    os.makedirs(os.path.join(HERE, 'runs'), exist_ok=True)
    with open(os.path.join(HERE, 'runs', 'coupon_readers.json'), 'w') as f:
        json.dump(res, f, indent=1)
