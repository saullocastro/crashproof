r"""Reader bug (found by cp_spotweld, not fixed here): rotational boundary conditions on the
reference node of a ``*COUPLING`` are dropped by :func:`model_from_abaqus`

The reference node of a kinematic coupling has no element, so ``_boundary`` sees no rotational
dofs and drops ``REF, 4, 6``; the RBE2 gives the node rotations at setup, which are then free.
A grip modelled this way can roll (verif/crash/fastener cross tension). Strict xfail until fixed.
"""
import warnings
import numpy as np
import pytest
from crashproof.explicit.from_abaqus import model_from_abaqus

DECK = """*HEADING
coupling ref rotations
*NODE
1, 0., 0., 0.
2, 10., 0., 0.
3, 10., 10., 0.
4, 0., 10., 0.
9, 5., 5., 0.
*ELEMENT, TYPE=S4R, ELSET=SH
1, 1, 2, 3, 4
*SHELL SECTION, ELSET=SH, MATERIAL=STEEL
1., 5
*MATERIAL, NAME=STEEL
*DENSITY
7.85e-9
*ELASTIC
210000., 0.3
*NSET, NSET=GRIP
3, 4
*NSET, NSET=REF
9
*NSET, NSET=CLAMP
1, 2
*SURFACE, NAME=LOADS, TYPE=NODE
GRIP, 1.
*COUPLING, CONSTRAINT NAME=LOAD, REF NODE=9, SURFACE=LOADS
*KINEMATIC
*BOUNDARY
CLAMP, 1, 6
REF, 4, 6
*STEP
*DYNAMIC, EXPLICIT
, 1e-4
*BOUNDARY, TYPE=VELOCITY
REF, 3, 3, 100.
*END STEP
"""


@pytest.mark.xfail(strict=True, reason='rotational BCs on a *COUPLING reference node are dropped')
def test_coupling_reference_rotations_held(tmp_path):
    p = tmp_path / 'c.inp'
    p.write_text(DECK)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_abaqus(str(p))
    ref = int(m.abaqus.node_sets['REF'][0])
    held = set()
    for pr in m.prescribed:
        if ref in np.asarray(pr.nodes):
            held |= {d for d in pr.dofs if d >= 3}
    assert held == {3, 4, 5}
