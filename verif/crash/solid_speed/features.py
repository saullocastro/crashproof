r"""Time per element and increment of the solid blocks on a CPU, for each element, setting and material

    python features.py [OUT.jsonl] [--threads 1 8] [--sizes 10 36 67] [--cases PATTERN ...] [--steps 24]

A block of ``n x n x n`` cells (split into 6 tetrahedra or 2 wedges for these elements, with half the cells per side for the ten-node one)
is stretched by its two ends at a constant rate, so that J2 points flow from the first increments on. For each case the table gives the loops that
the block runs (``isa``), nanoseconds of wall time per element and increment for the forces with the gather at the nodes (``block``) and for the whole
increment (``step``), the median over ``--steps`` increments after the start. Pin the process to free cores with ``taskset``.
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch

from crashproof.explicit.c3d10m import C3D10M, add_internal_nodes
from crashproof.explicit.ductile import DamageEvolution, DuctileDamage, DuctileInitiation
from crashproof.explicit.failure import FailureMaterial, JohnsonCookFailure
from crashproof.explicit.foam import CurveTable, Hex8RAxes, Honeycomb, TabulatedFoam
from crashproof.explicit.fused_shell import fuse_model
from crashproof.explicit.hex8r import ElasticSolid, Hex8R
from crashproof.explicit.hyperelastic import Viscoelastic, neo_hooke
from crashproof.explicit.model import CrashModel, Prescribed
from crashproof.explicit.plane_stress import JohnsonCookHardening
from crashproof.explicit.solid_materials import J2JohnsonCookSolid
from crashproof.explicit.solver import CrashSolver
from crashproof.explicit.tabulated import TabulatedHardening, TabulatedJ2Solid
from crashproof.explicit.tetpenta import Penta6, Tet4, Tet10M, box_mesh
from crashproof.explicit.tshell import TShell8

E, NU, RHO = 73., .33, 2.78e-6                              # mm, kg, ms: GPa, kN
CURVE = ([0., .02, .05, .1, .2, .5, 1.], [.42, .46, .50, .55, .63, .80, 1.])
ELASTIC = lambda ng=1: ElasticSolid(E, NU, RHO)
JC = lambda ng=1: J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(.42, .683, .73))
JCR = lambda ng=1: J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(.42, .683, .73, c=.02, eps_dot0=1e-3))
TAB = lambda ng=1: TabulatedJ2Solid(E, NU, RHO, TabulatedHardening([CURVE]))
TABR = lambda ng=1: TabulatedJ2Solid(E, NU, RHO, TabulatedHardening([CURVE, (CURVE[0], [1.2 * y for y in CURVE[1]])], rates=[1e-3, 10.]))
FAIL = lambda ng=1: FailureMaterial(JC(), [JohnsonCookFailure(5., .3, -1.5)], npts=ng)
DUCT = lambda ng=1: FailureMaterial(JC(), [DuctileDamage([(DuctileInitiation([(5., 0.)]), DamageEvolution('energy', 1.))])], npts=ng)
FOAM = lambda ng=1: TabulatedFoam(1e-7, 1., 0., CurveTable([0., .1, .5, .9], [0., .1, .3, 2.]), iflag=0, unload=CurveTable([0., .1, .5, .9], [0., .05, .2, 2.]))
HONEY = lambda ng=1: Honeycomb(1e-7, (1.,) * 3, (.5,) * 3, [CurveTable([-1., 0., .5, 1.], [.1, .1, .2, 1.])] * 6)
HYPER = lambda ng=1: neo_hooke(.5, .2, 1.1e-6)
VISCO = lambda ng=1: Viscoelastic(neo_hooke(.5, .2, 1.1e-6), [.3], [0.], [.1])
ABQ = dict(stress_update='jaumann', bulk_viscosity=(.06, 1.2), bv_form='abaqus', hourglass='abaqus')
ENH, PHYS = dict(ABQ, hourglass='enhanced'), dict(ABQ, hourglass='physical')          # physical: the control of the decks until January 2027

CASES = {
    'C3D8R elastic': (Hex8R, ELASTIC, ABQ), 'C3D8R JC': (Hex8R, JC, ABQ), 'C3D8R JC rate': (Hex8R, JCR, ABQ), 'C3D8R tabulated': (Hex8R, TAB, ABQ),
    'C3D8R tabulated rates': (Hex8R, TABR, ABQ), 'C3D8R JC failure': (Hex8R, FAIL, ABQ), 'C3D8R ductile damage': (Hex8R, DUCT, ABQ),
    'C3D8R ENHANCED elastic': (Hex8R, ELASTIC, ENH), 'C3D8R ENHANCED JC': (Hex8R, JC, ENH), 'C3D8R ENHANCED tabulated': (Hex8R, TAB, ENH),
    'C3D8R physical elastic': (Hex8R, ELASTIC, PHYS), 'C3D8R physical JC': (Hex8R, JC, PHYS), 'C3D8R physical tabulated': (Hex8R, TAB, PHYS),
    'C3D8R neo-Hooke': (Hex8R, HYPER, ABQ), 'C3D8R viscoelastic': (Hex8R, VISCO, ABQ),
    'Isolid24 elastic': (24, ELASTIC, {}), 'Isolid24 JC': (24, JC, {}), 'Isolid24 tabulated': (24, TAB, {}), 'Isolid24 JC failure': (24, FAIL, {}),
    'Isolid24 foam': (24, FOAM, {}), 'Isolid1 honeycomb': (1, HONEY, dict(iframe=2)), 'Isolid1 elastic': (1, ELASTIC, {}), 'Isolid1 JC': (1, JC, {}),
    'C3D4 elastic': (Tet4, ELASTIC, {}), 'C3D4 JC': (Tet4, JC, {}), 'C3D4 tabulated': (Tet4, TAB, {}), 'C3D4 JC failure': (Tet4, FAIL, {}),
    'C3D4 nodal JC': (Tet4, JC, dict(pressure='nodal')), 'C3D4 foam': (Tet4, FOAM, {}),
    'C3D10M elastic': (C3D10M, ELASTIC, {}), 'C3D10M JC': (C3D10M, JC, {}), 'C3D10M tabulated': (C3D10M, TAB, {}), 'C3D10M JC failure': (C3D10M, FAIL, {}),
    'Tet10M elastic': (Tet10M, ELASTIC, {}), 'Tet10M JC': (Tet10M, JC, {}), 'Tet10M tabulated': (Tet10M, TAB, {}), 'Tet10M JC failure': (Tet10M, FAIL, {}),
    'Penta6 elastic': (Penta6, ELASTIC, {}), 'Penta6 JC': (Penta6, JC, {}), 'Penta6 tabulated': (Penta6, TAB, {}),
    'TShell8 elastic': (TShell8, ELASTIC, dict(N=3)), 'TShell8 JC': (TShell8, JC, dict(N=3)), 'TShell8 tabulated': (TShell8, TAB, dict(N=3)),
}


def bricks(n, h=5.):
    g = np.stack(np.meshgrid(*[np.arange(n + 1)] * 3, indexing='ij'), 3).reshape(-1, 3)
    k = lambda i, j, l: (i * (n + 1) + j) * (n + 1) + l
    i, j, l = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing='ij'), 3).reshape(-1, 3).T
    return g * h, np.stack([k(i, j, l), k(i + 1, j, l), k(i + 1, j + 1, l), k(i, j + 1, l), k(i, j, l + 1), k(i + 1, j, l + 1),
                            k(i + 1, j + 1, l + 1), k(i, j + 1, l + 1)], 1)


def model(case, n, rate=3.):
    r"""The stretched block of ``case`` with ``n`` cells per side, compiled"""
    cls, mat, opt = CASES[case]
    if cls in (Tet4, Tet10M, C3D10M, Penta6):
        n = {Tet4: n / 1.82, Tet10M: n / 3.3, C3D10M: n / 3.3, Penta6: n / 1.26}[cls]                 # about as many elements as bricks (fewer for ten nodes)
        n = max(2, round(n))
        X, conn = box_mesh(n, n, n, (5. * n,) * 3, kind={Tet4: 'tet4', Tet10M: 'tet10', C3D10M: 'tet10', Penta6: 'penta6'}[cls])
    else:
        X, conn = bricks(n)
    m = mat(getattr(cls, 'ng', opt.get('N', 1)))
    if isinstance(cls, int):
        b = (Hex8RAxes if type(m) is Honeycomb else Hex8R).radioss(conn, m, isolid=cls, **opt)
    else:
        b = cls(conn, m, **opt)
        if cls is C3D10M:
            X, _ = add_internal_nodes([b], X)
    V = (X - X.mean(0)) * np.array([rate, -.5 * rate, -.5 * rate])
    ends = [np.flatnonzero(np.abs(X[:, 0] - x) < 1e-6) for x in (X[:, 0].min(), X[:, 0].max())]
    M = CrashModel(X0=X, blocks=[b], v0=V, T=1e9, prescribed=[Prescribed(i, (0,), 'velocity', float(V[i[0], 0])) for i in ends])
    fuse_model(M)
    return M


def measure(case, n, threads, steps):
    torch.set_num_threads(max(threads))
    s = CrashSolver(model(case, n))
    b, part = s.model.blocks[0], []
    raw = b.forces

    def forces(*a):
        t = time.perf_counter()
        raw(*a)
        part.append(time.perf_counter() - t)
    b.forces = forces
    for _ in range(12):
        s.step()
    ep = float(b.sv[..., 0].max()) if type(b.material) is J2JohnsonCookSolid else None
    out = []
    for k in threads:
        torch.set_num_threads(k)
        s.step()
        del part[:]
        whole = []
        for _ in range(steps):
            t = time.perf_counter()
            s.step()
            whole.append(time.perf_counter() - t)
        f = 1e9 / b.ne
        out.append(dict(case=case, ne=b.ne, threads=k, isa=getattr(b, 'isa', 'scalar'), block=f * float(np.median(part)), step=f * float(np.median(whole)), ep=ep,
                        alive=float(b.active.double().mean())))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('out', nargs='?')
    p.add_argument('--threads', nargs='+', type=int, default=[1, 8])
    p.add_argument('--sizes', nargs='+', type=int, default=[10, 36, 67])
    p.add_argument('--cases', nargs='+', default=['.'])
    p.add_argument('--steps', type=int, default=24)
    a = p.parse_args(argv)
    for case in CASES:
        if not any(re.search(q, case) for q in a.cases):
            continue
        for n in a.sizes:
            for q in measure(case, n, a.threads, a.steps):
                q['load'] = os.getloadavg()[0]
                print('%-22s %7d elements %d threads %-7s block %8.1f  step %8.1f ns   ep %s alive %.2f load %.1f' % (
                    case, q['ne'], q['threads'], q['isa'], q['block'], q['step'], q['ep'] and '%.3g' % q['ep'], q['alive'], q['load']), flush=True)
                if a.out:
                    with open(a.out, 'a') as f:
                        f.write(json.dumps(q) + '\n')


if __name__ == '__main__':
    sys.exit(main())
