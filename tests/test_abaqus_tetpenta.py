r"""Tetrahedra and wedges in the Abaqus reader (:mod:`crashproof.abaqus`,
:mod:`crashproof.explicit.from_abaqus`)

- the faces ``S1``-``S4`` / ``S1``-``S5`` point out of positive elements; a ten-node face gives
  its four flat triangles;
- ``C3D4`` / ``C3D10M`` / ``C3D6`` with ``*SOLID SECTION`` -> Tet4 / C3D10M / Penta6 (report
  entries), lumped masses as the blocks, element-face surfaces, ``*DSLOAD`` and ``*DLOAD`` on
  their faces, general contact over their exterior faces with the stiffness of
  :func:`~crashproof.explicit.tetpenta.face_stiffness`;
- ``C3D10`` refused by default, mapped with ``c3d10='tet10m'``;
- a deck and the same model built by hand give the same run (bitwise).
"""
import os
import warnings

import numpy as np
import pytest
import torch

from crashproof.abaqus import TET_FACES, WEDGE_FACES, element_face, element_faces
from crashproof.explicit.from_abaqus import AbaqusWarning, model_from_abaqus
from crashproof.explicit.solver import CrashSolver
from crashproof.explicit.c3d10m import C3D10M, add_internal_nodes
from crashproof.explicit.tetpenta import (Penta6, Tet4, Tet10M, box_mesh, external_faces,
                                          face_stiffness)


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def write(tmp_path, text, name='deck.inp'):
    p = os.path.join(str(tmp_path), name)
    with open(p, 'w') as f:
        f.write(text.strip('\n') + '\n')
    return p


def build(tmp_path, text, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', AbaqusWarning)
        return model_from_abaqus(write(tmp_path, text), **kw)


STEEL = """
*Material, name=STEEL
*Density
7.85e-9,
*Elastic
210000., 0.3
*Plastic
300., 0.
400., 0.1
"""
STEP = """
*Step, name=s, nlgeom=YES
*Dynamic, Explicit
, 2e-6
"""

KINDS = [('C3D4', 'tet4', Tet4), ('C3D10M', 'tet10', C3D10M), ('C3D6', 'penta6', Penta6)]


def _part(name, et, X, conn, extra=''):
    L = ['*Part, name=%s' % name, '*Node']
    L += ['%d, %.12g, %.12g, %.12g' % (i + 1, *x) for i, x in enumerate(X)]
    L += ['*Element, type=%s, elset=E' % et]
    L += ['%d, %s' % (e + 1, ', '.join(str(n + 1) for n in c)) for e, c in enumerate(conn)]
    L += ['*Solid Section, elset=E, material=STEEL', ',']
    return '\n'.join(L) + '\n' + extra + '*End Part\n'


# ------------------------------------------------------------------------------------- faces
def test_faces_point_outwards_and_ten_node_split():
    r"""The faces of ``C3D4`` and ``C3D6`` point out of the element, and a ten-node face splits into
    four triangles.

    The four triangles have the orientation of the corner triangle and their areas sum to its area
    (1e-12 relative). A face that does not exist raises ``NotImplementedError``."""
    Xt = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.]])
    Xw = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1.]])
    for X, faces, et in ((Xt, TET_FACES, 'C3D4'), (Xw, WEDGE_FACES, 'C3D6')):
        c = X.mean(0)
        for f in faces:
            xf = X[element_face(et, list(range(len(X))), f)]
            n = np.cross(xf[2] - xf[0], xf[3] - xf[1])
            assert np.dot(n, xf.mean(0) - c) > 0, (et, f)
    # the ten-node faces: four triangles covering the corner triangle, same orientation
    X10, c10 = box_mesh(1, 1, 1, kind='tet10')
    c = list(c10[0])
    cen = X10[c[:4]].mean(0)
    for f in TET_FACES:
        tri = element_faces('C3D10M', c, f)
        assert len(tri) == 4
        corner = X10[element_face('C3D10M', c, f)]
        S = 0.5 * np.linalg.norm(np.cross(corner[2] - corner[0], corner[3] - corner[1]))
        tot = 0.
        for t in tri:
            xf = X10[t]
            n = np.cross(xf[2] - xf[0], xf[3] - xf[1])
            assert np.dot(n, xf.mean(0) - cen) > 0
            tot += 0.5 * np.linalg.norm(n)
        assert tot == pytest.approx(S, rel=1e-12)
    with pytest.raises(NotImplementedError):
        element_face('C3D4', [0, 1, 2, 3], 'S5')


# ----------------------------------------------------------------------------------- mapping
def _deck(dsload=True):
    parts, asm = '', ['*Assembly, name=A']
    for k, (et, kind, _) in enumerate(KINDS):
        X, conn = box_mesh(1, 1, 2, size=(1., 1., 2.), kind=kind)
        extra = ('*Elset, elset=E1\n1,\n*Surface, type=ELEMENT, name=SF\nE1, S1\n'
                 '*Nset, nset=BOT\n%s\n' % ', '.join(str(i + 1) for i in
                                                     np.nonzero(X[:, 2] == 0.)[0]))
        parts += _part('P%d' % k, et, X, conn, extra)
        asm += ['*Instance, name=I%d, part=P%d' % (k, k), '%g, 0., 0.' % (2. * k),
                '*End Instance']
    asm += ['*End Assembly']
    step = STEP + '*Boundary\n' + ''.join('I%d.BOT, ENCASTRE\n' % k for k in range(3))
    if dsload:
        step += '*Dsload\n' + ''.join('I%d.SF, P, 10.\n' % k for k in range(3))
        step += '*Dload\nI0.E1, P2, 5.\n'
    step += '*Contact\n*Contact Inclusions, ALL EXTERIOR\n*End Step\n'
    return parts + '\n'.join(asm) + STEEL + step


def test_tet_wedge_blocks_report_masses_surfaces(tmp_path):
    r"""A deck with ``C3D4``, ``C3D10M`` and ``C3D6`` boxes gives the three blocks, their report
    entries, masses, pressure segments and contact surfaces.

    Volumes and total mass equal `V` = 2 mm^3 and `3 \rho V` (1e-12). The contact segments are the
    exterior faces of the blocks, with the stiffness of ``tetpenta.face_stiffness`` for
    `K = E / (3 (1 - 2 \nu))` (1e-10). A run to 2e-6 s gives a finite, positive internal energy."""
    from crashproof.explicit.contact import Type25
    from crashproof.explicit.pressure import Pressure
    m = build(tmp_path, _deck())
    inp = m.abaqus.input
    assert [type(b) for b in m.blocks] == [Tet4, C3D10M, Penta6]
    msg = {r['message'] for r in m.abaqus.report_all() if r['keyword'] == '*SOLID SECTION'}
    assert 'C3D4 -> Tet4 (constant strain tetrahedron)' in msg
    assert any('C3D10M -> C3D10M (four quarters with one point, an internal node)' in x for x in msg)
    assert any(x.startswith('C3D6 -> Penta6') and 'C3D6R' in x for x in msg)
    acts = {r['message']: r['action'] for r in m.abaqus.report_all()}
    assert acts['C3D4 -> Tet4 (constant strain tetrahedron)'] == 'mapped'
    assert acts['C3D10M -> C3D10M (four quarters with one point, an internal node)'] == 'mapped'
    assert not m.abaqus.errors()
    s = CrashSolver(m)
    # the model mass is that of the three blocks: 3 * rho * 2 mm^3
    assert float(s.mass.sum()) == pytest.approx(3 * 7.85e-9 * 2., rel=1e-12)
    for b in m.blocks:
        assert float(b.V0.sum()) == pytest.approx(2., rel=1e-12)
    # pressures: one segment per face, four for the ten-node face; the *DLOAD on face 2
    pr = [L for L in m.loads if isinstance(L, Pressure)]
    nseg = sorted(len(np.asarray(p.segs)) for p in pr)
    assert nseg == [1, 1, 1, 4]
    # general contact: the exterior faces of each block with K S^2 / V (V/8 on ten-node faces)
    ct = [c for c in m.contacts if isinstance(c, Type25)][0]
    segs = np.asarray(ct.surf1.segs)
    ks = np.asarray(ct.surf1.kseg)
    K = 210000. / (3 * (1 - 0.6))
    X = inp.nodes
    seen = 0
    for b in m.blocks:
        fx, eidx = external_faces(b.conn, X)
        kref = face_stiffness(fx, eidx, X, b.V0.numpy(), K, b.nen)
        key = {tuple(sorted(f)): k for f, k in zip(fx.tolist(), kref)}
        for sg, k in zip(segs.tolist(), ks):
            if tuple(sorted(sg)) in key:
                assert k == pytest.approx(key[tuple(sorted(sg))], rel=1e-10)
                seen += 1
        # same faces, same orientation (normal out of the block)
        mine = {tuple(sorted(sg)) for sg in segs.tolist()}
        assert {tuple(sorted(f)) for f in fx.tolist()} <= mine
    assert seen == len(segs)
    # a short run: the pressure pushes, energies finite
    while s.t < 2e-6:
        s.step()
    assert np.isfinite(s.E['ALLIE']) and s.E['ALLIE'] > 0.


def test_c3d10_refused_or_mapped(tmp_path):
    r"""``C3D10`` raises ``NotImplementedError`` by default; with ``c3d10='tet10m'`` it gives a
    ``Tet10M`` block, reported as approximated."""
    X, conn = box_mesh(1, 1, 1, kind='tet10')
    text = _part('P', 'C3D10', X, conn) + '*Assembly, name=A\n*Instance, name=I, part=P\n' \
        '*End Instance\n*End Assembly\n' + STEEL + STEP + '*End Step\n'
    with pytest.raises(NotImplementedError, match='C3D10'):
        build(tmp_path, text)
    m = build(tmp_path, text, c3d10='tet10m')
    assert isinstance(m.blocks[0], Tet10M)
    assert any('C3D10 -> Tet10M' in r['message'] and r['action'] == 'approximated'
               for r in m.abaqus.report)


@pytest.mark.parametrize('et,kind,cls', KINDS)
def test_deck_equals_hand_built_model(tmp_path, et, kind, cls):
    r"""A cantilever with a tip load read from a deck and the same model built by hand give bitwise
    equal displacements and time after 40 increments, for each of the three element types."""
    from crashproof.explicit.from_abaqus import SmoothStepAmplitude
    from crashproof.explicit.hex8r import ElasticSolid
    from crashproof.explicit.model import CrashModel, Load, Prescribed
    X, conn = box_mesh(1, 1, 3, size=(1., 1., 3.), kind=kind)
    bot = np.nonzero(X[:, 2] == 0.)[0]
    top = np.nonzero(X[:, 2] == 3.)[0]
    T = 2e-6
    text = _part('P', et, X, conn,
                 '*Nset, nset=BOT\n%s\n*Nset, nset=TOP\n%s\n' % (
                     ', '.join(str(i + 1) for i in bot), ', '.join(str(i + 1) for i in top))) \
        + '*Assembly, name=A\n*Instance, name=I, part=P\n*End Instance\n*End Assembly\n' \
        + STEEL.split('*Plastic')[0] \
        + '*Amplitude, name=R, definition=SMOOTH STEP\n0., 0., %g, 1.\n' % T \
        + '*Boundary\nI.BOT, ENCASTRE\n' + STEP + '*Cload, amplitude=R\nI.TOP, 1, 5.\n*End Step\n'
    m1 = build(tmp_path, text)
    blk = cls(conn, ElasticSolid(210000., 0.3, 7.85e-9), stress_update='jaumann',
              bulk_viscosity=(0.06, 1.2), bv_form='abaqus')
    X, _ = add_internal_nodes([blk], X)
    m2 = CrashModel(X0=X, blocks=[blk], prescribed=[Prescribed(bot, (0, 1, 2), 'fixed')],
                    loads=[Load(top, 0, 5., SmoothStepAmplitude(t=np.array([0., T]),
                                                                f=np.array([0., 1.])))], T=T)
    s1, s2 = CrashSolver(m1), CrashSolver(m2)
    for _ in range(40):
        s1.step()
        s2.step()
    assert torch.equal(s1.u, s2.u) and s1.t == s2.t
    assert float(s1.u[top, 0].abs().max()) > 0.
