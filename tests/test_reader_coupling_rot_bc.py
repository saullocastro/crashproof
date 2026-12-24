r"""Reader regression (found by cp_spotweld): rotational boundary conditions on the
reference node of a ``*COUPLING`` must be kept by :func:`model_from_abaqus`

The reference node of a kinematic coupling has no element, so ``_boundary`` sees no rotational
dofs and drops ``REF, 4, 6``; the RBE2 gives the node rotations at setup, which are then free.
A grip modelled this way could roll (verif/crash/fastener cross tension). Fixed: ``_boundary``
now treats coupling reference nodes with rotations as nodes with rotational dofs.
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


def test_coupling_reference_rotations_held(tmp_path):
    r"""The boundary condition ``REF, 4, 6`` on the reference node of a ``*COUPLING`` survives the
    reader: the prescribed conditions of that node hold its three rotations."""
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
