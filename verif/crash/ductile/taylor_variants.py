r"""Sensitivity of the square Taylor bar (deck ``taylor``) to the hourglass control and to the
thermal coupling: element 1 (impact-face centre) plastic strain and temperature, top and
corner displacements, ALLPD at the end.

    ~/bin/pyfex verif/crash/ductile/taylor_variants.py [deck]
"""
import os
import sys
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
torch.set_default_dtype(torch.float64)
from crashproof.explicit.from_abaqus import model_from_abaqus  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

DECK = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    '~/work/runs_cp_ductile/abaqus/taylor/taylor.inp')


def run(label, hourglass=None, heat=True, dtf=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_abaqus(DECK)
    b = m.blocks[0]
    if hourglass:
        b.hourglass = hourglass
    if not heat:
        b.material._heat = 0.
    if dtf:
        m.dt_factor = dtf
    s = CrashSolver(m)
    while s.t < m.T * (1 - 1e-12):
        s.step()
    X = (s.X0 + s.u).numpy()
    inp = m.abaqus.input
    top = X[:, 2].max()
    base = X[:, 2] < 1e-6
    ti = getattr(b.material, 'temperature_index', None)
    T1 = float(b.sv[0, ti]) if ti is not None else float('nan')
    print('%-22s PEEQ_e1 %.3f TEMP_e1 %.1f Tmax %.1f top_U3 %.3f corner_x %.3f ALLPD %.0f ALLHG %s'
          % (label, float(b.sv[0, 0]), T1, float(b.sv[:, ti].max()) if ti is not None else np.nan,
             top - 25., X[:, 0][base].max() - 2.5, s.E['ALLPD'], float(b.ehg.sum())), flush=True)


run('physical (reader)')
run('physical, no heating', heat=False)
run('stiffness', hourglass='stiffness')
run('viscous', hourglass='viscous')
run('physical, dt x0.5', dtf=0.45)
