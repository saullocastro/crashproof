r"""Tet10M nodal masses are not reproducible on CUDA with ``set_deterministic(True)`` (found 2026-12-24).

``Tet10M._mass_fractions`` adds the sub-tetrahedra with ``Tensor.index_add_`` (atomic additions on CUDA) and not with
:func:`crashproof.explicit.determinism.index_add`, so two solvers set up on the same model in one process
differ in the last bits of ``mfrac`` and of the nodal masses. Prints the number of values that differ from the first
set-up for each repeat; all empty once corrected.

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
