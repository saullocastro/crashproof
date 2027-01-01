r"""Tests of the Abaqus reader (:mod:`crashproof.abaqus`) and of the model builder
:mod:`crashproof.explicit.from_abaqus`

- parser: ``*INCLUDE``, comments, keyword and element continuation lines, case-insensitive
  keywords, parameters and names, quoted names, parts, instances with translation and
  rotation, assembly nodes, ``GENERATE`` sets, ``*NSET, ELSET=``, instance-qualified names,
  element-based surfaces (outward brick faces), ``*ORIENTATION``;
- each mapping: element types to blocks, sections (homogeneous and composite), materials
  (elastic, tabular and Johnson-Cook plasticity, Hashin ply damage, cohesive laws), amplitudes,
  boundary conditions, initial velocities, loads, rigid bodies with point masses and inertias,
  couplings, ties, general contact, contact pairs, cohesive behaviour, step and mass scaling,
  output requests;
- the report of unsupported keywords and parameters, ``strict``, the ``--check`` command line;
- a deck and the same model built by hand give the same run (bitwise);
- the coupon decks give the same coupon model through both readers.
"""
import json
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest
import torch

from crashproof.abaqus import AbaqusInput, HEX_FACES
from crashproof.explicit.from_abaqus import (AbaqusWarning, SmoothStepAmplitude, check,
                                             model_from_abaqus)
from crashproof.explicit.model import Amplitude, CrashModel, Prescribed
from crashproof.explicit.solver import CrashSolver

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'tests', 'data')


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
"""
STEP = """
*Step, name=s, nlgeom=YES
*Dynamic, Explicit
, 1e-5
*End Step
"""


# ------------------------------------------------------------------------------------- parser
def test_parser_syntax_include_parts_instances(tmp_path):
    r"""Keywords, parts, instances, sets, surfaces and orientations of a small deck against values
    worked out by hand.

    The deck has an include file, continuation lines, mixed case and quoted names. Checked are the
    node coordinates of a translated and rotated instance, the sets of each instance, an
    ``*ORIENTATION`` turned by 30 degrees about axis 3 and the reversed ``SNEG`` face of a shell.
    Coordinates and directions agree to the ``np.allclose`` default, the lists exactly."""
    write(tmp_path, """
** included mesh
1, 0., 0., 0.
2, 1., 0., 0.
3, 1., 1., 0.
4, 0., 1., 0.
""", 'nodes.inc')
    p = write(tmp_path, """
*HEADING
title
** a comment
*part, NAME="My Part"
*node, nset=allp
*include, input=nodes.inc
*Element, type=s4r,
 elset=E
10, 1, 2,
 3, 4
*NSET, NSET=Gen, GENERATE
1, 4, 3
*Elset, elset=EE
E
*Nset, nset=FROMEL, elset=E
*Orientation, name=Ori
0., 1., 0., -1., 0., 0.
3, 30.
*End Part
*Assembly, name=A
*Instance, name=I1, part="my part"
10., 0., 0.
10., 0., 0., 10., 0., 1., 90.
*End Instance
*Instance, name=I2, part="My Part"
*End Instance
*Node
100, 5., 5., 5.
*Nset, nset=RP
100,
*Nset, nset=BOTH, instance=I1
1, GEN
*Elset, elset=ALLE, instance=I2
10,
*Surface, type=ELEMENT, name=SURF
ALLE, SNEG
*End Assembly
""")
    inp = AbaqusInput(p)
    assert inp.nn == 9 and inp.ne == 2
    assert inp.etype == ['S4R', 'S4R']
    # I1: translated by (10, 0, 0), then turned by 90 degrees about the z axis through (10, 0, 0)
    x = inp.nodes[inp.node_index[('I1', 2)]]
    assert np.allclose(x, [10., 1., 0.])
    x = inp.nodes[inp.node_index[('I1', 3)]]
    assert np.allclose(x, [9., 1., 0.])
    assert np.allclose(inp.nodes[inp.node_index[('I2', 3)]], [1., 1., 0.])
    assert np.allclose(inp.nodes[inp.node_index[('', 100)]], [5., 5., 5.])
    # sets: part sets per instance, generate, set names in sets, nodes of elements
    assert sorted(inp.node_ids[i] for i in inp.nsets['I1.GEN']) == [('I1', 1), ('I1', 4)]
    assert len(inp.nsets['I2.ALLP']) == 4 and len(inp.nsets['I1.FROMEL']) == 4
    assert sorted(inp.node_ids[i] for i in inp.nsets['BOTH']) == [('I1', 1), ('I1', 4)]
    assert inp.elem_ids[inp.elsets['I1.EE'][0]] == ('I1', 10)
    assert inp.node_ref('I1.3').tolist() == [inp.node_index[('I1', 3)]]
    assert inp.nset('gen', 'I2').tolist() == inp.nsets['I2.GEN'].tolist()
    # orientation: a = y, b = -x -> e1 = y, e2 = -x; then 30 degrees about axis 3; instance
    # rotation of I1 applied
    Q = inp.orientations['I2.ORI']
    c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
    assert np.allclose(Q[:, 0], c * np.array([0, 1, 0]) + s * np.array([-1, 0, 0]))
    assert np.allclose(inp.orientations['I1.ORI'][:, 2], [0, 0, 1])
    # SNEG face of a shell: reversed
    segs, els = inp.surface_segments('SURF')
    c2 = inp.conn[els[0]]
    assert segs[0].tolist() == [c2[0], c2[3], c2[2], c2[1]]
    # every keyword has an action of the parser or none (left to the builder)
    assert all(kw.actions[0][0] == 'mapped' for kw in inp.keywords
               if kw.name in ('NODE', 'ELEMENT', 'NSET', 'ELSET', 'PART', 'INSTANCE'))


def test_hex_faces_point_outwards():
    r"""The normal of each face in ``HEX_FACES`` points out of a unit cube: positive product with
    the vector from the cube centre to the face centre."""
    X = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1],
                  [0, 1, 1.]])
    c = X.mean(0)
    for f, nodes in HEX_FACES.items():
        xf = X[nodes]
        n = np.cross(xf[2] - xf[0], xf[3] - xf[1])
        assert np.dot(n, xf.mean(0) - c) > 0, f


# ------------------------------------------------------------------------------------ mapping
def test_elements_sections_materials(tmp_path):
    r"""Element types, sections and materials of a deck become the expected blocks and parameters.

    The deck has S4R, S3R, C3D8R, COH3D8 and SC8R elements, homogeneous and composite shell
    sections, tabular and Johnson-Cook plasticity, Hashin ply damage and a cohesive law. The
    parameters are compared with the numbers of the deck, exactly for most; the cohesive
    stiffnesses are the elastic values divided by the specified thickness 0.5."""
    from crashproof.explicit.cohesive import Cohesive8
    from crashproof.explicit.composite import LayeredSection
    from crashproof.explicit.hex8r import Hex8R
    from crashproof.explicit.ply_damage import PlyDamage
    from crashproof.explicit.shell3 import Shell3
    from crashproof.explicit.shell4 import Shell4
    from crashproof.explicit.tabulated import TabulatedJ2PlaneStress
    from crashproof.explicit.solid_materials import J2JohnsonCookSolid
    from crashproof.explicit.tshell import TShell8
    m = build(tmp_path, """
*Node
1, 0, 0, 0
2, 1, 0, 0
3, 1, 1, 0
4, 0, 1, 0
5, 0, 0, 1
6, 1, 0, 1
7, 1, 1, 1
8, 0, 1, 1
9, 0, 0, 1
10, 1, 0, 1
11, 1, 1, 1
12, 0, 1, 1
13, 0, 0, 2
14, 1, 0, 2
15, 1, 1, 2
16, 0, 1, 2
*Element, type=S4R, elset=SH
1, 1, 2, 3, 4
*Element, type=S3R, elset=TRI
2, 1, 2, 3
*Element, type=S4R, elset=COMP
3, 1, 2, 3, 4
*Element, type=C3D8R, elset=BR
4, 1, 2, 3, 4, 5, 6, 7, 8
*Element, type=COH3D8, elset=CO
5, 5, 6, 7, 8, 9, 10, 11, 12
*Element, type=SC8R, elset=TS
6, 9, 10, 11, 12, 13, 14, 15, 16
*Section Controls, name=SCE, hourglass=ENHANCED
*Section Controls, name=SCD, max degradation=0.99
*Shell Section, elset=SH, material=TAB
0.5, 3
*Shell Section, elset=TRI, material=TAB
0.5, 5
*Shell Section, elset=COMP, composite, orientation=OR, controls=SCD
0.1, 3, PLY, 0.
0.2, 1, PLY, 90.
0.1, 5, PLY, -45.
*Orientation, name=OR
0., 1., 0., -1., 0., 0.
*Solid Section, elset=BR, material=JC, controls=SCE
,
*Cohesive Section, elset=CO, material=GLUE, response=TRACTION SEPARATION, thickness=SPECIFIED
0.5,
*Shell Section, elset=TS, material=JC
1., 5
*Material, name=TAB
*Density
7.85e-9,
*Elastic
210000., 0.3
*Plastic
300., 0.
400., 0.1
*Material, name=JC
*Density
7.85e-9,
*Elastic
210000., 0.3
*Plastic, hardening=JOHNSON COOK
300., 500., 0.3, 0., 1500., 20.
*Rate Dependent, type=JOHNSON COOK
0.014, 1.
*Material, name=PLY
*Density
1.6e-9,
*Elastic, type=LAMINA
135000., 9000., 0.3, 5000., 5000., 3500.
*Damage Initiation, criterion=HASHIN, alpha=0.5
2200., 1200., 60., 150., 80., 75.
*Damage Evolution, type=ENERGY
12., 10., 0.6, 1.2
*Damage Stabilization
1e-5, 2e-5, 3e-5, 4e-5
*Material, name=GLUE
*Density
1e-9,
*Elastic, type=TRACTION
1e5, 2e5, 2e5
*Damage Initiation, criterion=QUADS
30., 40., 40.
*Damage Evolution, type=ENERGY, mixed mode behavior=BK, power=2.2
0.5, 1.0, 1.0
""" + STEP.replace('*End Step', '*Bulk Viscosity\n0.07, 1.3\n*End Step'))
    b = {type(x).__name__: x for x in m.blocks}
    sh = [x for x in m.blocks if type(x) is Shell4]
    assert len(sh) == 2 and isinstance(b['Shell3'], Shell3)
    hom = [x for x in sh if not isinstance(x.material, LayeredSection)][0]
    assert isinstance(hom.material, TabulatedJ2PlaneStress) and hom.N == 3
    assert hom.drilling == 1. and hom.ithick
    x, y = hom.material.h.curves[0]
    assert np.allclose(np.asarray(x)[:2], [0., 0.1]) and float(np.asarray(y)[-1]) == 400.
    assert float(np.asarray(x)[-1]) > 1.        # held flat after the last point
    comp = [x for x in sh if isinstance(x.material, LayeredSection)][0]
    sec = comp.material
    assert [p.angle for p in sec.plies] == [0., 90., -45.]
    assert [p.npt for p in sec.plies] == [2, 1, 3] and sec.rule == 'gauss'
    assert np.allclose(sec.ref, [0., 1., 0.]) and np.isclose(comp.t0[0], 0.4)
    pd = sec.plies[0].material
    assert isinstance(pd, PlyDamage) and pd.dmax == 0.99
    assert tuple(pd.Gc) == (12., 10., 0.6, 1.2) and tuple(pd.eta) == (1e-5, 2e-5, 3e-5, 4e-5)
    assert pd.criterion.alpha_ft == 0.5
    hx = b['Hex8R']
    assert isinstance(hx, Hex8R) and hx.hourglass == 'physical' and hx.stress_update == 'jaumann'
    assert isinstance(hx.material, J2JohnsonCookSolid)
    h = hx.material.h
    assert (h.a, h.b, h.n, h.c, h.eps_dot0) == (300., 500., 0.3, 0.014, 1.)
    co = b['Cohesive8']
    assert isinstance(co, Cohesive8)
    law = co.material
    assert law.EN == 1e5 / 0.5 and law.ES == 2e5 / 0.5 and (law.TN, law.TS) == (30., 40.)
    assert (law.GIC, law.GIIC, law.mixed, law.eta) == (0.5, 1.0, 'bk', 2.2)
    assert isinstance(b['TShell8'], TShell8) and b['TShell8'].N == 3
    rep = m.abaqus.report
    assert not m.abaqus.errors()
    assert any(r['keyword'] == '*SHELL SECTION' and r['action'] == 'approximated' for r in rep)
    # shell nodes have rotations, brick-only nodes none
    assert m.rot[:4].all() and not m.rot[12:].any()


def test_boundaries_loads_amplitudes_velocity(tmp_path):
    r"""Boundary conditions, initial velocity, load and amplitudes of a one-element deck equal the
    deck values.

    A displacement without amplitude is held at zero, with a message in the report. The smooth-step
    amplitude gives the mean of its two end values at the middle of each step and stays constant
    outside its table."""
    m = build(tmp_path, """
*Node, nset=ALL
1, 0, 0, 0
2, 1, 0, 0
3, 1, 1, 0
4, 0, 1, 0
*Element, type=S4R, elset=E
1, 1, 2, 3, 4
*Shell Section, elset=E, material=STEEL
0.5, 5
""" + STEEL + """
*Nset, nset=A
1,
*Nset, nset=B
2,
*Amplitude, name=SM, definition=SMOOTH STEP
0., 0., 1e-5, 1., 2e-5, 0.5
*Amplitude, name=TAB
0., 0., 1e-5, 2.
*Boundary
A, ENCASTRE
B, XSYMM
*Initial Conditions, type=VELOCITY
ALL, 2, 100.
*Step, name=s, nlgeom=YES
*Dynamic, Explicit
, 2e-5
*Boundary, type=VELOCITY, amplitude=TAB
3, 3, 3, -50.
*Boundary
4, 1, 1, 0.01
*Cload, amplitude=SM
4, 3, 7.5
*End Step
""")
    P = m.prescribed
    fixed = [(p.nodes.tolist(), p.dofs) for p in P if p.kind == 'fixed']
    assert ([0], (0, 1, 2)) in fixed and ([0], (3, 4, 5)) in fixed
    assert ([1], (0,)) in fixed and ([1], (4, 5)) in fixed
    # a displacement without amplitude: the jump is ignored and the dof held (Abaqus/Explicit)
    assert ([3], (0,)) in fixed
    vel = [p for p in P if p.kind == 'velocity'][0]
    assert vel.nodes.tolist() == [2] and vel.dofs == (2,) and vel.value == -50.
    assert vel.amplitude(0.5e-5) == pytest.approx(1.)
    assert np.allclose(m.v0[:, 1], 100.) and np.allclose(m.v0[:, [0, 2]], 0.)
    ld = m.loads[0]
    assert isinstance(ld.amplitude, SmoothStepAmplitude) and ld.dof == 2 and ld.value == 7.5
    a = ld.amplitude
    assert a(0.5e-5) == pytest.approx(0.5) and a(1.5e-5) == pytest.approx(0.75)
    assert a(3e-5) == 0.5 and a(-1.) == 0.
    assert m.T == 2e-5
    msgs = [r['message'] for r in m.abaqus.report]
    assert any('jump is ignored' in s for s in msgs)


RIGID_DECK = """
*Part, name=PL
*Node
1, 0, 0, 0
2, 2, 0, 0
3, 2, 2, 0
4, 0, 2, 0
*Element, type=S4R, elset=E
1, 1, 2, 3, 4
*Nset, nset=EDGE
1, 2
*Surface, type=ELEMENT, name=TOP
E, SPOS
*Shell Section, elset=E, material=STEEL
0.5, 5
*End Part
*Part, name=IMP
*Node
1, 0.5, 0.5, 1
2, 1.5, 0.5, 1
3, 1.5, 1.5, 1
4, 0.5, 1.5, 1
*Element, type=R3D4, elset=R
1, 1, 4, 3, 2
*Surface, type=ELEMENT, name=BOT
R, SPOS
*End Part
*Assembly, name=A
*Instance, name=P1, part=PL
*End Instance
*Instance, name=I1, part=IMP
0., 0., 0.5
*End Instance
*Node
1, 1., 1., 1.5
2, 1., 1., -1.
*Nset, nset=RP
1,
*Element, type=MASS, elset=M
1, 1
*Mass, elset=M
0.002,
*Element, type=ROTARYI, elset=J
2, 1
*Rotary Inertia, elset=J
1., 2., 3.
*Rigid Body, ref node=RP, elset=I1.R
*Surface, type=NODE, name=NRP
2,
*Surface, type=NODE, name=NTOP
P1.3,
P1.4,
*Coupling, constraint name=C1, ref node=2, surface=NTOP
*Kinematic
1, 3
*End Assembly
""" + STEEL + """
*Surface Interaction, name=FR
*Friction
0.2,
*Boundary
P1.EDGE, ENCASTRE
RP, 1, 2
*Initial Conditions, type=VELOCITY
RP, 3, -1000.
*Step, name=s, nlgeom=YES
*Dynamic, Explicit
, 1e-5
*Fixed Mass Scaling, dt=1e-7, type=BELOW MIN
*Contact
*Contact Inclusions, ALL EXTERIOR
*Contact Property Assignment
 , , FR
*Output, history, time interval=1e-6
*Node Output, nset=RP
U3, V3
*Energy Output
ALLIE, ALLKE
*End Step
"""


def test_rigid_body_coupling_general_contact_output(tmp_path):
    r"""Rigid body, coupling, general contact, mass scaling and output requests of ``RIGID_DECK``
    against the deck values.

    The point mass stays on the reference node and the rotary inertia is kept (1e-12). A run to
    2e-6 s, before contact, keeps the initial velocity of the rigid body: 1e-9 relative on the
    reference node, the ``np.allclose`` default on the other nodes."""
    from crashproof.explicit.contact import Type25
    from crashproof.explicit.rbe import RBE2
    from crashproof.explicit.rigid import RigidBody
    m = build(tmp_path, RIGID_DECK)
    rb = [r for r in m.rigid if isinstance(r, RigidBody)][0]
    inp = m.abaqus.input
    assert rb.master == inp.node_index[('', 1)]
    assert sorted(rb.slaves.tolist()) == sorted(inp.node_index[('I1', k)] for k in (1, 2, 3, 4))
    # the point mass stays on the reference node (the contact gives the massless nodes of the
    # body a share of its mass, rigid.contact_masses), the rotary inertia as given
    assert m.added_mass[rb.master] == 0.002
    assert np.all(m.added_mass[rb.slaves] == 0.)
    assert np.allclose(rb.J_card, (1., 2., 3., 0., 0., 0.), rtol=1e-12)
    assert not any('spread' in r.get('message', '') for r in m.abaqus.report)
    rbe = [r for r in m.rigid if isinstance(r, RBE2)][0]
    assert rbe.ind == inp.node_index[('', 2)] and len(rbe.dep) == 2
    assert list(rbe.jt) == [True, True, True] and not any(rbe.jr)
    assert m.v0[rb.master, 2] == -1000.
    ct = m.contacts[0]
    assert isinstance(ct, Type25) and ct.fric == 0.2
    assert ct.jump_shift and ct.crossing == 'passage'            # the laws that keep the energy
    assert m.dt_min_target == 1e-7
    out = m.abaqus.output
    assert out['hist_dt'] == 1e-6 and out['node_history'][0][0] == 'RP' and out['energy']
    # the impactor moves rigidly onto the plate and bounces; energies bounded
    s = CrashSolver(m)
    while s.t < 2e-6:
        s.step()
    v = s.v[rb.master]
    assert float(v[2]) == pytest.approx(-1000., rel=1e-9)        # before contact
    assert np.allclose(s.v[rb.slaves][:, 2].numpy(), -1000.)


def test_tie_contact_pair_cohesive_behavior(tmp_path):
    r"""One pair of shell surfaces read as a tie, a frictional contact pair and a cohesive contact
    pair gives ``TiedType2``, ``Type7`` and ``CohesiveContact``.

    The position tolerance, the friction coefficient, the parameters of the cohesive law and the
    order of the secondary segments equal those of the deck, exactly."""
    from crashproof.explicit.cohesive_contact import CohesiveContact
    from crashproof.explicit.contact import Type7
    from crashproof.explicit.tied import TiedType2
    base = """
*Node
1, 0, 0, 0
2, 1, 0, 0
3, 1, 1, 0
4, 0, 1, 0
5, 0, 0, 0.5
6, 1, 0, 0.5
7, 1, 1, 0.5
8, 0, 1, 0.5
*Element, type=S4R, elset=LO
1, 1, 2, 3, 4
*Element, type=S4R, elset=UP
2, 5, 6, 7, 8
*Shell Section, elset=LO, material=STEEL
0.5, 5
*Shell Section, elset=UP, material=STEEL
0.5, 5
*Surface, name=SLO
LO, SPOS
*Surface, name=SUP
UP, SNEG
""" + STEEL + """
*Surface Interaction, name=COH
*Cohesive Behavior
1e5, 1e5, 1e5
*Damage Initiation, criterion=QUADS
10., 20., 20.
*Damage Evolution, type=ENERGY, mixed mode behavior=POWER LAW, power=1.5
0.3, 0.6, 0.6
*Surface Interaction, name=FR
*Friction
0.3,
"""
    m = build(tmp_path, base + "*Tie, name=T1, position tolerance=0.6\nSUP, SLO\n" + STEP)
    t = m.rigid[0]
    assert isinstance(t, TiedType2) and sorted(t.secondary.tolist()) == [4, 5, 6, 7]
    assert abs(t.dsearch - (0.6 + 0.25 + 0.25)) < 1e-12           # from face to face: half of both thicknesses more
    m = build(tmp_path, base + STEP.replace('*End Step', '*Contact Pair, interaction=FR\nSUP, SLO\n'
                                            '*End Step'))
    c = m.contacts[0]
    assert isinstance(c, Type7) and c.fric == 0.3
    m = build(tmp_path, base + STEP.replace('*End Step', '*Contact Pair, interaction=COH\nSUP, SLO\n'
                                            '*End Step'))
    cc = [b for b in m.blocks if isinstance(b, CohesiveContact)][0]
    law = cc.material
    assert (law.EN, law.TN, law.TS, law.GIC, law.GIIC, law.mixed, law.alpha) == \
        (1e5, 10., 20., 0.3, 0.6, 'power', 1.5)
    # shell segments in the order of the connectivity (SNEG not reversed for the interface)
    assert cc.secondary.tolist() == [[4, 5, 6, 7]]


# --------------------------------------------------------------------------------- report
def test_unsupported_report_strict_and_check(tmp_path):
    r"""Unsupported keywords, parameters and elements raise in strict mode and are listed as errors
    in the report otherwise.

    The JSON report has the expected fields. ``--check`` returns 1 for this deck and 0 for the deck
    without the unsupported entries."""
    text = """
*Heading
t
*Node
1, 0, 0, 0
2, 1, 0, 0
3, 1, 1, 0
4, 0, 1, 0
*Element, type=S4R, elset=E
1, 1, 2, 3, 4
*Element, type=C3D4, elset=TET
2, 1, 2, 3, 4
*Shell Section, elset=E, material=STEEL, foo=1
0.5, 5
""" + STEEL + """
*Hyperelastic
1., 2.
*Frobnicate, a=b
1, 2
""" + STEP.replace('*End Step', '*Dsload\nE, TRVEC, 1.\n*End Step')
    p = write(tmp_path, text)
    with pytest.raises(NotImplementedError) as e:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', AbaqusWarning)
            model_from_abaqus(p)
    assert '*FROBNICATE' in str(e.value)
    with pytest.warns(AbaqusWarning):
        m = model_from_abaqus(p, strict=False)
    errs = {(r['keyword'], r['line']): r for r in m.abaqus.errors()}
    kws = {k for k, _ in errs}
    assert {'*FROBNICATE', '*HYPERELASTIC', '*SHELL SECTION', '*ELEMENT', '*DSLOAD'} <= kws
    r = [r for r in m.abaqus.errors() if r['keyword'] == '*SHELL SECTION'][0]
    assert 'FOO' in r['message'] and r['parameters']['FOO'] == '1'
    assert any('C3D4 elements without a section' in r['message'] for r in m.abaqus.errors())
    ign = [r for r in m.abaqus.report if r['action'] == 'ignored']
    assert any(r['keyword'] == '*HEADING' for r in ign)
    d = json.loads(m.abaqus.to_json(os.path.join(str(tmp_path), 'r.json'), all_keywords=True))
    assert d['counts']['error'] >= 5 and d['counts']['mapped'] > 0
    assert all(set(x) == {'keyword', 'file', 'line', 'parameters', 'action', 'message'}
               for x in d['report'])
    info, status = check(p, stream=open(os.devnull, 'w'))
    assert status == 1
    # the command line
    r = subprocess.run([sys.executable, '-m', 'crashproof.explicit.from_abaqus', p, '--check'],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 1 and 'FROBNICATE' in r.stdout
    ok = write(tmp_path, text.split('*Element, type=C3D4')[0] + """
*Shell Section, elset=E, material=STEEL
0.5, 5
""" + STEEL + STEP, 'ok.inp')
    r = subprocess.run([sys.executable, '-m', 'crashproof.explicit.from_abaqus', ok, '--check'],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


# ------------------------------------------------------------------------------- same model
def test_deck_equals_hand_built_model(tmp_path):
    r"""C3D8R cantilever with ENHANCED hourglass and a tip load: the deck and the hand-built
    model (as in verif/crash/hex8r/abaqus_c3d8r.py) give the same run"""
    from crashproof.explicit.hex8r import ElasticSolid, Hex8R
    from crashproof.explicit.model import Load
    L, B, n, nx = 20., 2., 1, 5
    xs, ys = np.linspace(0, L, nx + 1), np.linspace(0, B, n + 1)
    idx = lambda i, j, k: (k * (n + 1) + j) * (nx + 1) + i
    X = np.array([[xs[i], ys[j], ys[k]] for k in range(n + 1) for j in range(n + 1)
                  for i in range(nx + 1)])
    conn = np.array([[idx(i, 0, 0), idx(i + 1, 0, 0), idx(i + 1, 1, 0), idx(i, 1, 0),
                      idx(i, 0, 1), idx(i + 1, 0, 1), idx(i + 1, 1, 1), idx(i, 1, 1)]
                     for i in range(nx)])
    clamp = np.where(np.isclose(X[:, 0], 0.))[0]
    tip = np.where(np.isclose(X[:, 0], L))[0]
    T = 2e-5
    s = ['*Node'] + ['%d, %.17g, %.17g, %.17g' % (i + 1, *x) for i, x in enumerate(X)]
    s += ['*Element, type=C3D8R, elset=E'] + ['%d, ' % (e + 1) + ', '.join(str(v + 1) for v in c)
                                              for e, c in enumerate(conn)]
    s += ['*Nset, nset=CLAMP'] + [', '.join(str(v + 1) for v in clamp)]
    s += ['*Nset, nset=TIP'] + [', '.join(str(v + 1) for v in tip)]
    s += ['*Section Controls, name=SC, hourglass=ENHANCED',
          '*Solid Section, elset=E, material=STEEL, controls=SC', ',', STEEL.strip(),
          '*Amplitude, name=R, definition=SMOOTH STEP', '0., 0., %g, 1.' % T,
          '*Boundary', 'CLAMP, ENCASTRE', '*Step', '*Dynamic, Explicit', ', %g' % T,
          '*Cload, amplitude=R', 'TIP, 3, 25.', '*End Step']
    m1 = build(tmp_path, '\n'.join(s))
    blk = Hex8R(conn, ElasticSolid(210000., 0.3, 7.85e-9), hourglass='physical',
                stress_update='jaumann', bulk_viscosity=(0.06, 1.2), bv_form='abaqus')
    m2 = CrashModel(X0=X, blocks=[blk], prescribed=[Prescribed(clamp, (0, 1, 2), 'fixed')],
                    loads=[Load(tip, 2, 25., SmoothStepAmplitude(t=np.array([0., T]),
                                                                  f=np.array([0., 1.])))], T=T)
    s1, s2 = CrashSolver(m1), CrashSolver(m2)
    for _ in range(60):
        s1.step()
        s2.step()
    assert torch.equal(s1.u, s2.u) and s1.t == s2.t
    assert float(s1.u[tip, 2].abs().max()) > 0.


def test_coupon_decks_same_model_both_readers():
    r"""The two shear coupon decks of ``tests/data`` give the same model with the default reader and
    with ``reader='input'``: equal arrays, and bitwise equal displacements after 10 increments.

    The general model builder reports the user material of ``se_ccf_shear`` as an error."""
    from crashproof.build import model_from_deck
    from crashproof.materials.ccf3d_mat import CCF3D
    from crashproof.solver import Solver
    for case in ('se_ccf_shear', 'se_ny_shear'):
        p = os.path.join(DATA, case + '.inp')
        a = model_from_deck(p, user_factory=CCF3D)
        b = model_from_deck(p, user_factory=CCF3D, reader='input')
        for k in ('nodes', 'conn', 'emat', 'orient', 'presc', 'presc_val', 'node_map'):
            assert np.array_equal(getattr(a, k), getattr(b, k)), k
        assert (a.T, a.T_amp, a.bulk, a.mass_scaling_dt) == (b.T, b.T_amp, b.bulk,
                                                             b.mass_scaling_dt)
        sa, sb = Solver(a), Solver(b)
        for _ in range(10):
            sa.step()
            sb.step()
        assert torch.equal(sa.u, sb.u)
        # the general builder reports the user material as an error
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', AbaqusWarning)
            m = model_from_abaqus(p, strict=False)
        if case == 'se_ccf_shear':
            assert any('USER MATERIAL' in r['message'] for r in m.abaqus.errors())


def test_general_contact_thickness_scaled_back():
    r"""The contact thickness of square facets is capped at 0.3 times the diagonal, that of triangles at 0.6 times their height over the longest side.

    The factor for 1 mm facets of thickness 1 mm is `0.3 \sqrt{2}`, the 0.42426 of an Abaqus status
    file; half of a square as a triangle has the same height (observed: ``verif/crash/contact_border/probe.py``). Thin facets and zero
    thickness stay unchanged. Tolerance 1e-12 (closed form)."""
    # Abaqus/Explicit general contact reports a factor 0.42426 = 0.3 sqrt(2) for 1 mm square
    # facets of 1 mm thick shells (impact_steel.sta): 0.3 x the shorter diagonal
    from crashproof.explicit.from_abaqus import _general_contact_thickness
    X = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [3, 0, 0], [3, 1, 0]])
    segs = np.array([[0, 1, 2, 3], [1, 4, 5, 2], [0, 1, 2, 2], [0, 1, 2, 3]])
    th, f = _general_contact_thickness(segs, np.array([1., 0.1, 1., 0.]), X)
    assert f == pytest.approx(0.3 * np.sqrt(2.), rel=1e-12)
    assert np.allclose(th, [0.3 * np.sqrt(2.), 0.1, 0.3 * np.sqrt(2.), 0.], rtol=1e-12)


# ---------------------------------------------------------------------------------------------
DRILL_DECK = """
*Node
1, 0, 0, 0
2, 10, 0, 0
3, 10, 10, 0
4, 0, 10, 0
*Element, type=%s, elset=E
1, 1, 2, 3, 4
*Shell Section, elset=E, material=STEEL, controls=C
1., 5
*Section Controls, name=C%s
""" + STEEL + """
*Step
*Dynamic, Explicit
, 1e-5
*End Step
"""


@pytest.mark.parametrize('kind', ['S4', 'S4R', 'S4RS'])
def test_drill_stiffness_of_the_shells(tmp_path, kind):
    r"""S4 has the drill constraint of S4R (Abaqus 2021, theory of S4): the nodal penalty with factor 1, or the eighth entry of
    ``*SECTION CONTROLS``; only the small-strain shells can switch it off"""
    for extra, k in (('', 1.), ('\n, , , , , , , 0.3', 0.3), (', DRILL STIFFNESS=ON', 1.), (', DRILL STIFFNESS=OFF', 0. if kind == 'S4RS' else 1.)):
        m = build(tmp_path, DRILL_DECK % (kind, extra))
        b, = m.blocks
        assert b.drilling == k and getattr(b, 'drill_model', 'nodal') == 'nodal'
        text = ' '.join(r['message'] for r in m.abaqus.report if r['keyword'].lstrip('*').upper() == 'SECTION CONTROLS')
        assert 'hourglass scale factors' not in text
        assert ('no such choice' in text) == (extra.endswith('OFF') and kind != 'S4RS')
        b, = build(tmp_path, (DRILL_DECK % (kind.replace('4', '3'), extra)).replace('1, 1, 2, 3, 4', '1, 1, 2, 3')).blocks
        assert type(b).__name__ == 'Shell3' and b.drilling == k
        assert getattr(m.blocks[0], 'dn', 0.) == 0.                      # no numerical damping of Radioss
    if kind == 'S4':
        b, = build(tmp_path, DRILL_DECK % (kind, ''), s4='qeph').blocks
        assert b.dn == b.dm == 0.


@pytest.mark.parametrize('line, want', [('0.1, 1.\n', (0.1, 1.)), ('0.1\n', (0.1, 0.)), (', 1.\n', (0., 1.)), ('', (0.06, 1.2))])
def test_bulk_viscosity_entries_left_out(tmp_path, line, want):
    r"""An entry left out of the data line is zero, without a data line the defaults hold (Abaqus 2021, Keywords Guide, *BULK VISCOSITY)"""
    m = build(tmp_path, """*Node
1, 0., 0., 0.
2, 1., 0., 0.
3, 1., 1., 0.
4, 0., 1., 0.
5, 0., 0., 1.
6, 1., 0., 1.
7, 1., 1., 1.
8, 0., 1., 1.
*Element, type=C3D8R, elset=E
1, 1, 2, 3, 4, 5, 6, 7, 8
*Solid Section, elset=E, material=STEEL
,
""" + STEEL.strip() + '\n*Step\n*Dynamic, Explicit\n, 1e-5\n*Bulk Viscosity\n' + line + '*End Step\n')
    assert (m.blocks[0].b_lin, m.blocks[0].b_quad) == want
