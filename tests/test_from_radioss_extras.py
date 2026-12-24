r"""Tests of the builder mappings of :mod:`crashproof.explicit.from_radioss` added for the extra
keywords, and of the rigid-wall / rigid-body coupling and the contact friction work

- ``/RWALL/CYL``, ``SPHER``, ``PARAL`` (deck of ``verif/crash/extras/rwall``), ``/PLOAD``,
  ``/GRNOD/SURF``, ``/GRNOD/GRNOD`` with a removed group, ``//SUBMODEL`` markers;
- ``/INTER/TYPE11`` on ``/LINE/EDGE`` and ``/INTER/TYPE24`` with ``grnd_IDs`` (decks of
  ``verif/crash/extras/contact``), ``/BEAM`` blocks and ``/LINE/PART`` lines;
- a moving rigid wall acting on the master of a rigid body: the body takes the wall velocity
  in the first increment and the wall impulse is the body momentum change;
- the friction work ``wfric`` (the OpenRadioss frictional contact energy) of TYPE25;
- ``/PROP/SH_ORTH`` with ``/MAT/HILL`` and ``/PROP/TYPE6`` with ``/MAT/LAW28``, ``/MAT/LAW70``
  (decks of ``verif/crash/anisotropic`` and ``verif/crash/foam``).
"""
import os
import sys
import warnings

import numpy as np
import pytest
import torch

from crashproof.explicit.from_radioss import model_from_radioss
from crashproof.explicit.model import CrashModel
from crashproof.explicit.solver import CrashSolver
from crashproof.radioss import RadiossWarning

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash'))
from test_from_radioss import f20, i10, write_deck  # noqa: E402


def build(path, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RadiossWarning)
        return model_from_radioss(path, **kw)


def test_rwall_shapes_mapped():
    r"""``/RWALL/CYL``, ``SPHER`` and ``PARAL`` give the three wall classes, with the deck identifiers"""
    from crashproof.explicit.rwall_shapes import (RigidWallCylinder, RigidWallParallelogram,
                                                RigidWallSphere)
    st = os.path.join(ROOT, 'verif', 'crash', 'extras', 'rwall', 'deck', 'RWSHAPES_0000.rad')
    m = build(st)
    kinds = {type(w) for w in m.radioss.walls.values()}
    assert kinds == {RigidWallCylinder, RigidWallSphere, RigidWallParallelogram}
    assert all(w.rwall_id == k for k, w in m.radioss.walls.items())


def test_pload_grnod_surf_submodel(tmp_path):
    r"""``/GRNOD/SURF``, ``/GRNOD/GRNOD`` with a removed group and ``/PLOAD`` inside ``//SUBMODEL``

    The node groups equal the lists read off the deck, the pressure acts on the two segments of the
    plate, and no keyword is reported as unsupported."""
    from crashproof.explicit.admas import grnod_indices
    from crashproof.explicit.pressure import Pressure
    extra = ['/SURF/PART/50', 'plate', i10(1),
             '/GRNOD/SURF/60', 'plate nodes', i10(50),
             '/GRNOD/GRNOD/61', 'plate nodes but clamped', i10(60) + i10(-1),
             '//SUBMODEL/1', '', '',
             '/FUNCT/7', 'p', f20(0.) + f20(0.), f20(1.) + f20(1e-3),
             '/PLOAD/3', 'pressure', i10(50) + i10(7) + i10(0) * 4 + f20(0.) + f20(2.),
             '//ENDSUB']
    m = build(write_deck(str(tmp_path), extra_starter=extra))
    deck = m.radioss.deck
    assert list(grnod_indices(deck, 60)) == [0, 1, 2, 3, 4, 5]          # nodes of the plate
    assert list(grnod_indices(deck, 61)) == [1, 2, 4, 5]                # minus group 1 (1, 4)
    p = [ld for ld in m.loads if isinstance(ld, Pressure)]
    assert len(p) == 1 and p[0].pload_id == 3 and len(p[0].segs_np) == 2
    assert not m.radioss.unsupported


def _contact_deck(tmp_path, case):
    import importlib
    sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'extras', 'contact'))
    oc = importlib.import_module('or_extra_contact_compare')
    name = case.upper().replace('_', '')
    path = str(tmp_path / case)
    if case == 'int11_edge':
        oc.write_plates_deck(path, name, 'int11')
    elif case == 'int24_block':
        oc.write_block_deck(path, name)
    else:
        oc.write_cross_deck(path, name)
    return os.path.join(path, name + '_0000.rad')


def test_type11_edge_lines(tmp_path):
    r"""``/INTER/TYPE11`` on ``/LINE/EDGE``: self contact of the eight free edges of two shells

    Friction and gap option equal the values of the deck. The model then runs five increments,
    without a check of their result."""
    from crashproof.explicit.contact_extra import Type11
    m = build(_contact_deck(tmp_path, 'int11_edge'))
    ct = m.radioss.interfaces[1]
    assert isinstance(ct, Type11) and m.radioss.inter_type[1] == 'TYPE11'
    assert ct.self_contact and ct.sec_lines.nl == 8                     # free edges of 2 shells
    assert ct.fric == pytest.approx(0.25) and ct.igap == 1
    s = CrashSolver(m)
    for _ in range(5):
        s.step()


def test_type24_nodes(tmp_path):
    r"""``/INTER/TYPE24`` with a node group: mode ``'nodes'``, the nodes and the friction of the deck"""
    from crashproof.explicit.contact_extra import Type24
    m = build(_contact_deck(tmp_path, 'int24_block'))
    ct = m.radioss.interfaces[1]
    assert isinstance(ct, Type24) and ct.mode == 'nodes'
    assert sorted(ct.nodes_np.tolist()) == list(range(4, 12))
    assert ct.fric == pytest.approx(0.3)


def test_truss_lines(tmp_path):
    r"""Trusses become ``Truss`` blocks, and the contact lines on them are kept

    The size of the secondary lines is the square root of the truss area."""
    from crashproof.explicit.truss import Truss
    m = build(_contact_deck(tmp_path, 'int11_cross'))
    assert [type(b) for b in m.blocks] == [Truss] * len(m.blocks) and m.blocks
    ct = m.radioss.interfaces[1]
    assert ct.sec_lines.nl == 2 and ct.main_lines.nl == 2
    assert np.allclose(ct.sec_lines.size_np, 1e-2)                     # sqrt(A)
    s = CrashSolver(m)
    s.step()


def test_beam_block_and_line_part(tmp_path):
    r"""``/BEAM`` parts give two beam blocks, and ``/LINE/PART`` the lines of a TYPE11 contact on them

    The nodes get rotational dofs and the stiffness of a main line is `E \sqrt A`. One increment is
    run without a check of its result."""
    from crashproof.explicit.beam import Beam
    from crashproof.explicit.contact_extra import Type11
    X = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (1, -1, 0.05), (1, 1, 0.05)]
    L = ['/BEGIN', 'BEAMS', '      2026         0', ' ' * 18 + 'kg' + ' ' * 19 + 'm' + ' ' * 19 + 's',
         ' ' * 18 + 'kg' + ' ' * 19 + 'm' + ' ' * 19 + 's', '/NODE']
    L += [i10(k + 1) + ''.join(f20(c) for c in x) for k, x in enumerate(X)]
    L += ['/MAT/LAW1/1', 'steel', f20(7850.), f20(2.1e11) + f20(0.3),
          '/PROP/BEAM/1', 'beam', ' ' * 10 + i10(0), f20(0.) * 2, f20(1e-4) + f20(1e-9) * 2
          + f20(2e-9), '   000 000' + i10(0),
          '/PART/1', 'a', i10(1) + i10(1) + i10(0), '/PART/2', 'b', i10(1) + i10(1) + i10(0),
          '/BEAM/1', i10(1) + i10(1) + i10(2) + i10(0), i10(2) + i10(2) + i10(3) + i10(0),
          '/BEAM/2', i10(3) + i10(4) + i10(5) + i10(0),
          '/LINE/PART/1', 'a', i10(1), '/LINE/PART/2', 'b', i10(2),
          '/INTER/TYPE11/1', 'cross', i10(2) + i10(1) + i10(0) * 3 + ' ' * 10 + i10(0) * 2,
          f20(0.) * 4 + i10(0) * 2, f20(0.) * 5, ' ' * 7 + '000' + ' ' * 20 + i10(0) + f20(0.) * 3,
          '/END']
    st = tmp_path / 'BEAMS_0000.rad'
    st.write_text('\n'.join(L) + '\n')
    (tmp_path / 'BEAMS_0001.rad').write_text('/RUN/BEAMS/1\n' + f20(1e-4) + '\n/END\n')
    m = build(str(st))
    assert [type(b) for b in m.blocks] == [Beam, Beam]
    assert m.rot[:5].all()
    ct = m.radioss.interfaces[1]
    assert isinstance(ct, Type11) and ct.sec_lines.nl == 1 and ct.main_lines.nl == 2
    assert np.allclose(ct.main_lines.k_np, 2.1e11 * 1e-2)               # E sqrt(A)
    s = CrashSolver(m)
    s.step()


class _Masses:
    r"""Lumped masses, no forces, a fixed element time step"""

    def __init__(self, m, dt):
        self.m, self.dt = np.asarray(m, float), dt

    def setup(self, solver):
        self.eint = torch.zeros(1, dtype=solver.dtype)
        self.ehg = torch.zeros(1, dtype=solver.dtype)

    def masses(self, scale):
        return torch.as_tensor(self.m), torch.zeros(len(self.m), dtype=torch.float64)

    def stable_dt(self):
        return torch.tensor([self.dt])

    def forces(self, solver, dt):
        pass


@pytest.mark.parametrize('predictor', [True, False])
def test_wall_on_rigid_master(predictor):
    r"""Moving rigid wall on the master of a rigid body: the body takes the wall velocity

    With the predictor the velocity after the first increment is that of the wall to 1e-4 (the wall
    has 1e6 kg, the body 2 kg) and the impulse on the wall is the momentum of the body to 1e-12; the
    body stays pushed over 20 increments. Without it the first correction is lost (zero velocity)."""
    from crashproof.explicit.rigid import RigidBody, RigidPredictor
    from crashproof.explicit.rwall import RigidWallPlane
    # body: master 0 (no nodal mass) at the centre of slaves 1, 2 (1 kg each); wall node 3
    X = np.array([[0., 0., 0.], [0., 1., 0.], [0., -1., 0.], [-1e-5, 0., 0.]])
    rb = RigidBody(0, [1, 2], icog=1)
    wall = RigidWallPlane(M1=(1., 0., 0.), nodes=[0], node=3, mass=1e6, v0=(2., 0., 0.))
    walls = [RigidPredictor([rb]), wall] if predictor else [wall]
    m = CrashModel(X0=X, blocks=[_Masses([0., 1., 1., 0.], 1e-4)], rigid=[rb], walls=walls,
                   T=1e-2)
    s = CrashSolver(m)
    s.step()
    if not predictor:
        # without the hook the first-increment master velocity of the body overwrites the
        # wall correction (the CRA2AV4 divergence)
        assert float(s.v[0, 0]) == 0.
        return
    # the wall imposes its velocity on the master; the whole body follows
    assert float(s.v[0, 0]) == pytest.approx(2., rel=1e-4)
    assert torch.allclose(s.v[1:3, 0], s.v[0, 0].expand(2))
    # impulse on the wall = momentum given to the body (mass 2 kg)
    assert float(wall.imp_n[0]) == pytest.approx(-2. * float(s.v[0, 0]), rel=1e-12)
    for _ in range(20):
        s.step()
    assert float(rb.V[0]) == pytest.approx(float(s.v[3, 0]), rel=1e-4)  # pushed, in contact


def test_type25_friction_work():
    r"""Friction work of TYPE25 for a node pressed on a plate and dragged

    Checks the signs (``wfric`` positive, ``efric`` not negative) and that ``radioss_energies``
    returns ``wfric`` and the elastic energy when there are no edge pairs. The value of the friction
    work is not compared with a closed form."""
    from crashproof.explicit.contact import Surface, Type25
    # a node pressed on a plate and dragged: friction work = mu F_n * sliding distance
    X = np.array([[-1., -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [0., 0., 0.004]])
    plate = Surface(np.array([[0, 1, 2, 3]]), thick=0.01, kseg=2e9)
    pt = Surface(np.array([[4, 4, 4, 4]]), thick=0.01, kseg=2e9)
    ct = Type25(pt, plate, fric=0.3)
    from crashproof.explicit.model import Load, Prescribed
    m = CrashModel(X0=X, blocks=[_Masses([1., 1., 1., 1., 1.], 1e-5)], contacts=[ct],
                   prescribed=[Prescribed(np.arange(4), (0, 1, 2))],
                   loads=[Load(np.array([4]), 2, -100.), Load(np.array([4]), 0, 100.)], T=2e-3)
    s = CrashSolver(m)
    while s.t < m.T * (1 - 1e-12):
        s.step()
    assert ct.wfric > 0 and ct.efric >= 0
    el, fr = ct.radioss_energies()
    assert fr == ct.wfric and el == ct.eelastic                          # no edge pairs


def test_sh_orth_hill(tmp_path):
    r"""``/PROP/SH_ORTH`` with ``/MAT/HILL`` against the material built directly by ``se_aniso.py``

    Same reference parameters and the material angle of 45 degrees. Three increments are run without
    a check of their result."""
    from crashproof.explicit.anisotropic import AnisotropicPlaneStress
    sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'anisotropic'))
    import se_aniso
    c = se_aniso.CASES['h32_uni45_s24']
    se_aniso.write_deck(str(tmp_path), 'H32', c)
    m = build(str(tmp_path / 'H32_0000.rad'))
    mat = m.blocks[0].material
    assert isinstance(mat, AnisotropicPlaneStress)
    ref = se_aniso.material(c)
    assert np.allclose(mat.ref, ref.ref) and mat.phi == pytest.approx(ref.phi) == 45.
    s = CrashSolver(m)
    for _ in range(3):
        s.step()


@pytest.mark.parametrize('case', ['h28_phi30', 'f70_i1'])
def test_foam_honeycomb(tmp_path, case):
    r"""``/PROP/TYPE6`` with LAW28 or LAW70 gives a ``Hex8RAxes`` block with the right material

    Three increments are run without a check of their result."""
    from crashproof.explicit.foam import Hex8RAxes, Honeycomb, TabulatedFoam
    sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'foam'))
    import se_foam
    law, k, kind, prog, T = se_foam.CASES[case]
    se_foam.write_deck(str(tmp_path), 'FOAM', law, k, kind, prog, T)
    m = build(str(tmp_path / 'FOAM_0000.rad'))
    blk = m.blocks[0]
    assert isinstance(blk, Hex8RAxes)
    assert isinstance(blk.material, Honeycomb if law == '28' else TabulatedFoam)
    s = CrashSolver(m)
    for _ in range(3):
        s.step()
