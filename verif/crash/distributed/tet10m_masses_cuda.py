r"""Tet10M nodal masses on CUDA with ``set_deterministic(True)``: several set-ups of one model in one process.

Prints for each repeat the number of values of the nodal masses, mass fractions and volumes that differ from the
first set-up; all empty. Until 2026-12-24 ``Tet10M._mass_fractions`` added the sub-tetrahedra with
``Tensor.index_add_`` (atomic additions on CUDA): 235 to 373 values of ``mfrac`` and 22 to 41 masses differed.

    python verif/crash/distributed/tet10m_masses_cuda.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_distributed as cd  # noqa: E402
from crashproof.explicit.determinism import set_deterministic  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

if __name__ == '__main__':
    torch.set_default_dtype(torch.float64)
    set_deterministic(True)
    ref = None
    for i in range(6):
        m = cd.solids(('tet10',))
        s = CrashSolver(m, device='cuda')
        x = dict(mass=s.mass.clone(), mfrac=m.blocks[0].mfrac.clone(), V0=m.blocks[0].V0.clone())
        if ref is None:
            ref = x
        else:
            print('set-up %d against 0: %s' % (i, {k: int((x[k] != ref[k]).sum()) for k in x if (x[k] != ref[k]).any()}))
