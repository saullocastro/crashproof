"""Beams and trusses of OpenRadioss and Abaqus decks: readers, contact, outputs.

The decks come from ``verif/crash/connectors/fibre`` (``ordecks.py``, ``abqdecks.py``), whose
comparisons with both programs run there; here the mapping and a few of their results.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'verif', 'crash', 'connectors', 'fibre')]
import abqdecks  # noqa: E402
import abqdecks32  # noqa: E402
import beamfail  # noqa: E402
import ordecks as od  # noqa: E402

from crashproof.explicit.beam import Beam  # noqa: E402
from crashproof.explicit.fibre_beam import FibreBeam  # noqa: E402
from crashproof.explicit.from_abaqus import model_from_abaqus, solver_from_abaqus  # noqa: E402
from crashproof.explicit.from_radioss import model_from_radioss, solver_from_radioss  # noqa: E402
from crashproof.explicit.quadratic_beam import QuadraticBeam  # noqa: E402
from crashproof.explicit.truss import Truss  # noqa: E402

#: OpenRadioss, ms: start of the fading (never in compression) of the five elements of test_openradioss_failure_times
OR_TRI = (0.844, 0.844, math.inf, 1.210, 1.675)
#: Abaqus/Explicit 2023, reactions of the last node of element GEN of deck p32 at 2 ms, N and N mm
ABQ_GEN = (3.9920e5, 1.2563e5, -6.7703e4, 9.5617e4, 3.0587e3, -4.1208e6)
#: Abaqus/Explicit 2023, last output with stress and first output without it, s
ABQ_FAIL = {('B31', 'bending'): (1.20e-3, 1.25e-3), ('B31', 'tension'): (2.51e-4, 3.05e-4), ('B32', 'tension'): (2.50e-4, 3.05e-4)}

pytestmark = pytest.mark.filterwarnings('ignore')
sec = lambda i, n, L, **k: (lambda pid: od.p18(pid, i, n, L, **k))
p3 = lambda pid: od.p3(pid, 60., 180., 500., 480.)


def radioss(tmp, cases, mats, T=1., strict=True, extra='', ramp=0.02, release=2024):
    od.deck(str(tmp), 'D', cases, mats, T, T / 10., ramp=ramp)
    f = os.path.join(str(tmp), 'D_0000.rad')
    if release == 2026:
        beamfail.as_2026(f)
    if extra:
        s = open(f).read().replace('/END\n', extra + '/END\n')
        open(f, 'w').write(s)
    return model_from_radioss(f, strict=strict)


def test_radioss_blocks(tmp_path):
    r"""``/PROP/TYPE18``, ``TYPE2`` and ``TYPE3`` parts become FibreBeam, Truss and Beam blocks.

    The fields of the decks are compared with the attributes of the blocks: points and offsets of the
    section, y axis, hardening and rate constants (no rate effect on trusses), gap, and rotational
    degrees of freedom at the beam nodes only."""
    U = [(0., 0., 20.), (4., 1., 15.), (-3., 5., 25.)]
    z = (0.,) * 6
    m = radioss(tmp_path, [('BEAM', sec(14, 2, (20., 2., 30., 1.5)), 1, 50., z),
                           ('BEAM', lambda pid: od.p18(pid, 0, pts=U, iref=1, yz0=(2., 1.)), 2, 50., z, (0., 1., 1.)),
                           ('TRUSS', lambda pid: od.p2(pid, 60., 1.5), 2, 50., z),
                           ('BEAM', p3, 2, 50., z)],
                [od.jc(1, epsmax=0.3), od.jc(2, c=0.05, e0=0.01, icc=2, smax=0.6)])
    b1, b2, t, r = (m.radioss.parts[k] for k in (1, 2, 3, 4))
    assert isinstance(b1, FibreBeam) and b1.section.np == 16 and b1.hardening.eps_max == 0.3 and b1.df == 0.01
    assert (b1.flow, b1.scf, b1.section.ky) == ('radial', 0., 1.) and b1.fail_fraction < 1e-6
    assert np.allclose(b2.section.y, [-2., 2., -5.]) and np.allclose(b2.section.z, [-1., 0., 4.])
    assert np.allclose(b2.yaxis, [[0., 1., 1.]]) and b2.hardening.c == 0.05
    assert isinstance(t, Truss) and t.gap_[0] == 1.5 and t.hardening.c == 0.      # no rate effect on trusses
    assert isinstance(r, Beam) and (r.hc, r.eps_dot0, r.icc, r.sig_max) == (0.05, 0.01, 2, 0.6)
    assert m.rot[[0, 1, 2, 3, 6, 7]].all() and not m.rot[[4, 5]].any()


def test_radioss_refusals(tmp_path):
    r"""The section type ``Isect = 21`` raises an error that names it."""
    z = (0.,) * 6
    with pytest.raises(NotImplementedError, match='Isect = 21'):
        radioss(tmp_path, [('BEAM', sec(21, 2, (20., 2., 30., 1.5)), 1, 50., z)], [od.jc(1)])


def test_radioss_failure(tmp_path):
    r"""``/FAIL/JOHNSON`` on beams: mapping of the parameters and of ``FAILIP``, notes and errors

    Without ``FAILIP`` the first failed point removes the element, with it the given number of points does; OpenRadioss reads
    it in decks of release 2025 and later. Trusses and elastic
    beams keep their force in OpenRadioss, so the card only gives a note; other criteria are errors."""
    z, d = (0.,) * 6, (.02, .05, -3., .1, 0.)
    F = beamfail.johnson
    m = radioss(tmp_path, [('BEAM', p3, 1, 50., z), ('BEAM', beamfail.S18, 1, 50., z), ('BEAM', beamfail.S18, 2, 50., z),
                           ('TRUSS', lambda pid: od.p2(pid, 60.), 1, 50., z)],
                [od.jc(1) + F(1, d, .01), od.jc(2) + F(2, d, .01, failip=4)], release=2026)
    a, b, c, t = (m.radioss.parts[k] for k in (1, 2, 3, 4))
    assert a.failure.d == b.failure.d == (.02, .05, -3., .1) and a.failure.eps_dot0 == .01
    assert (b.fail_points, c.fail_points, c.fail_fraction) == (None, 4, 1.) and b.fail_fraction < 1e-6
    assert isinstance(t, Truss) and getattr(t, 'failure', None) is None
    m = radioss(tmp_path, [('BEAM', beamfail.S18, 1, 50., z)], [od.jc(1) + F(1, d, failip=4)])     # release 2024: not read
    assert m.radioss.parts[1].fail_points is None
    m = radioss(tmp_path, [('BEAM', p3, 1, 50., z)], [od.MATS['el'] + F(1, d)])
    assert m.radioss.parts[1].failure is None
    with pytest.raises(NotImplementedError, match='FAIL'):
        radioss(tmp_path, [('BEAM', p3, 1, 50., z)], [od.jc(1) + '/FAIL/COCKCROFT/1\n' + od.f20(.02) + od.f20(0.) + '\n'])


def test_openradioss_failure_times(tmp_path):
    r"""Time at which OpenRadioss starts to fade the force of an element, deck ``TRI`` of ``beamfail.py``: `D_1 = 0.02, D_2 = 0.05,
    D_3 = -3`, so tension fails before bending and compression. OpenRadioss writes every 0.004 ms; its fading starts within two
    output intervals"""
    M, F = beamfail.MOTION, beamfail.johnson
    tri = (.02, .05, -3., 0., 0.)
    C = [('BEAM', beamfail.S3, 1, 50., M['tension']), ('BEAM', beamfail.S18, 1, 50., M['tension']),
         ('BEAM', beamfail.S18, 1, 50., M['compression']), ('BEAM', beamfail.S18, 1, 50., M['bending y']),
         ('BEAM', beamfail.S18, 2, 50., M['bending y'])]
    m = radioss(tmp_path, C, [od.jc(1) + F(1, tri), od.jc(2) + F(2, tri, failip=4)], T=2., ramp=.04, release=2026)
    s = solver_from_radioss(m)
    off = {}
    while s.t < 1.9 and len(off) < 4:
        s.step()
        for k, b in m.radioss.parts.items():
            if float(b.off[0]) < 1.:                         # Beam: start of its fading
                off.setdefault(k, s.t)
    assert [off.get(k, math.inf) for k in range(1, 6)] == pytest.approx(OR_TRI, abs=0.008)


def test_radioss_releases(tmp_path):
    r"""Rotation codes of ``/PROP/BEAM`` and ``/PROP/TYPE18`` (``wX1 wY1 wZ1 wX2 wY2 wZ2``) reach the blocks

    ``010 001``: rotation about ``y`` released at node 1, about ``z`` at node 2; ``000 000`` is no release; blanks count
    as zeros."""
    z = (0.,) * 6
    want = np.array([[[0, 1, 0], [0, 0, 1]]], bool)
    m = radioss(tmp_path, [('BEAM', sec(1, 2, (10., 6.), dof='010 001'), 1, 50., z),
                           ('BEAM', lambda pid: od.p3(pid, 60., 180., 500., 480., dof='010 001'), 1, 50., z),
                           ('BEAM', p3, 1, 50., z), ('BEAM', sec(1, 2, (10., 6.)), 1, 50., z),
                           ('BEAM', lambda pid: od.p3(pid, 60., 180., 500., 480., dof=' 1    1'), 1, 50., z)], [od.jc(1)])
    r = [m.radioss.parts[k].release for k in (1, 2, 3, 4, 5)]
    assert (r[0] == want).all() and (r[1] == want).all() and r[2] is None and r[3] is None and (r[4] == want).all()


def test_openradioss_released_elements(tmp_path):
    r"""Single elements with released ends against OpenRadioss 2026 at the last output (deck ``RELE``, elastic)

    Extension and twist with both bending rotations released (code ``011 011``) and twist with released torsion: these do
    not depend on how the transverse shear is condensed, where OpenRadioss uses the factors of slender beams."""
    el = od.jc(1, a=1e10, b=0., n=1.)
    tw = (0., 0., 0., .2, 0., 0.)
    m = radioss(tmp_path, [('BEAM', lambda pid: od.p3(pid, 60., 180., 500., 480., dof='011 011'), 1, 50., od.mixed),
                           ('BEAM', sec(14, 2, (20., 2., 30., 1.5), dof='011 011'), 1, 50., od.mixed),
                           ('BEAM', sec(14, 2, (20., 2., 30., 1.5), dof='100 000'), 1, 50., tw)], [el], T=0.9906937)
    s = solver_from_radioss(m)
    s.run()
    a, b, c = (m.radioss.parts[k] for k in (1, 2, 3))
    assert (float(a.F[0, 0]), float(a.M[0, 0])) == pytest.approx((256.4, 37.34), rel=3e-4)      # printed digits
    assert (float(b.F[0, 0]), float(b.M[0, 0])) == pytest.approx((675.1, 2242.), rel=3e-4)
    for x in (a, b):
        assert float(x.M[0, 1:].abs().max()) < 1e-9 * abs(float(x.M[0, 0]))
    assert float(c.M[0, 0].abs()) < 1e-9 * 2242.


def test_temperature_term(tmp_path):
    r"""The Johnson-Cook temperature term is a note on beams and trusses, and the block leaves it out

    OpenRadioss leaves the rate and temperature terms out on trusses (Reference Guide, ``/MAT/LAW2``) and applies the
    temperature term to beams only with ``/HEAT/MAT`` (same page; its beams with and without the term have
    equal forces, deck ``THM``), so a block without them is the model of the deck; the reader names each term in
    the notes. A material without the terms gives no note."""
    z = (0.,) * 6
    hot = lambda mid, **k: od.jc(mid, **k).replace('\n' + od.f20(0.) * 4, '\n' + od.f20(1.) + od.f20(1800.) + od.f20(3.6)
                                                   + od.f20(298.))
    truss = ('TRUSS', lambda pid: od.p2(pid, 60.), 1, 50., z)
    m = radioss(tmp_path, [truss], [hot(1, c=0.05, e0=0.01)])
    assert not m.radioss.parts[1].hardening.m and m.radioss.parts[1].hardening.c == 0.
    notes = [n for n in m.radioss.notes if 'no effect on truss' in n]
    assert len(notes) == 2 and any('temperature term' in n for n in notes) and any('strain-rate term' in n for n in notes)
    m = radioss(tmp_path, [truss], [od.jc(1)])
    assert not [n for n in m.radioss.notes if 'no effect on truss' in n]
    for prop in (p3, sec(1, 2, (10., 6.))):
        m = radioss(tmp_path, [('BEAM', prop, 1, 50., z)], [hot(1)])
        b = m.radioss.parts[1]
        assert len([n for n in m.radioss.notes if 'temperature term has no effect on beam' in n]) == 1
        assert not getattr(getattr(b, 'hardening', None), 'm', 0.) and getattr(b, 'thermal', None) is None


def test_beam_rate_term_openradioss(tmp_path):
    """/PROP/TYPE3 with LAW2 c = 0.1: section forces of OpenRadioss 2026 at 1 ms (deck RAT2)"""
    V = ((5., 0, 0, 0, 0, 0), (0, 0, -5., 0, .2, 0), (0, 0, 0, .2, 0, 0))
    m = radioss(tmp_path, [('BEAM', p3, 1, 50., v) for v in V], [od.jc(1, c=0.1, e0=1e-3)], T=0.9906937, ramp=0.01)
    s = solver_from_radioss(m)
    s.run()
    b = [m.radioss.parts[k] for k in (1, 2, 3)]
    assert float(b[0].F[0, 0]) == pytest.approx(41.2549, rel=2e-3)
    assert (float(b[1].F[0, 0]), float(b[1].M[0, 1])) == pytest.approx((14.0227, 20.0818), rel=1e-2)
    assert float(b[2].M[0, 0]) == pytest.approx(39.175, rel=2e-3)


PLATE = ('/NODE\n%s/SHELL/50\n%s/PART/50\nplate\n' + od.i10(50) + od.i10(1) + od.i10(0) + '\n'
         '/PROP/SHELL/50\nsh\n' + od.i10(24) + od.i10(0) * 3 + '\n' + od.f20(0.) * 5 + '\n' + od.i10(3) + ' ' * 10 + od.f20(1.)
         + '\n/SURF/PART/9\ns\n' + od.i10(50) + '\n')


def test_contact_of_beam_nodes(tmp_path):
    """TYPE7: gap of beam and truss nodes sqrt(S)/2"""
    node = ''.join(od.i10(100 + k) + ''.join(od.f20(x) for x in X) + '\n' for k, X in enumerate(
        ((-20., -20., -4.5), (70., -20., -4.5), (70., 20., -4.5), (-20., 20., -4.5))))
    shell = od.i10(900) + ''.join(od.i10(100 + k) for k in range(4)) + '\n'
    t7 = '\n'.join(('/GRNOD/PART/77', 'g', od.i10(1) + od.i10(2),
                    '/INTER/TYPE7/7', 'c', od.i10(77) + od.i10(9) + od.i10(0) * 3 + ' ' * 10 + od.i10(1) + od.i10(0) * 3,
                    od.f20(0.) * 3 + ' ' * 20 + od.i10(0) * 2, od.f20(0.) * 4 + od.i10(0) * 2,
                    od.f20(1.) + od.f20(0.1) + od.f20(0.) * 3, ' ' * 7 + '000' + ' ' * 20 + od.i10(0) + od.f20(0.) * 3,
                    od.i10(0) * 2 + od.f20(0.) + od.i10(0) * 3 + od.f20(0.) + od.i10(0), ''))
    cases = [('BEAM', sec(1, 2, (8., 8.)), 1, 50., (0.,) * 6), ('TRUSS', lambda pid: od.p2(pid, 36.), 1, 50., (0.,) * 6)]
    m = radioss(tmp_path, cases, [od.jc(1)], strict=False, extra=PLATE % (node, shell) + t7)
    solver_from_radioss(m)
    p, = [p for p in m.contacts[0].passes if p.kind == 'ns']
    assert dict(zip(p.sec.tolist(), p.gs.tolist())) == pytest.approx({0: 4., 1: 4., 2: 3., 3: 3.})
    b, t = m.radioss.parts[1], m.radioss.parts[2]
    assert isinstance(b, FibreBeam) and isinstance(t, Truss)


def abaqus(tmp, text):
    f = os.path.join(str(tmp), 'a.inp')
    open(f, 'w').write(text)
    return model_from_abaqus(f, strict=False)


def test_abaqus_blocks(tmp_path):
    r"""Beam and truss sections of an Abaqus deck become the right blocks, with the right constants.

    References: the shear centre of the I-section printed by Abaqus 2023 (0.9457014), the area of a
    circle, and for the general section with ``I12`` the constants of its data line."""
    m = abaqus(tmp_path, abqdecks.deck())
    assert not m.abaqus.errors()
    B = {k.split(':')[0]: b for k, b in m.abaqus.blocks.items()}
    assert isinstance(B['ISECMIX'], FibreBeam) and B['ISECMIX'].section.zs == pytest.approx(0.9457014, abs=1e-6)
    assert np.allclose(B['PIPEAX'].yaxis, [[0., 0., -1.]]) and B['PIPEAX'].twist_axial and B['PIPEAX'].scf == 0.25
    assert isinstance(B['BG1'], Beam) and B['BG1'].A0[0] == pytest.approx(36 * np.pi)
    g = B['BG0'].section                                    # I11 = 5000, I12 = 300, I22 = 1600 on the 1- and 2-direction
    assert isinstance(B['BG0'], FibreBeam) and np.allclose(B['BG0'].yaxis, [[0., 0., -1.]])
    assert (g.area, g.Iyy, g.Iyz, g.Izz, g.J) == pytest.approx((200., 5000., 300., 1600., 3000.))
    assert isinstance(B['T1'], Truss) and B['T1'].area_rule == 'incompressible' and B['T3'].hardening.vp == 1
    assert B['CANT'].ne == 10 and m.rot[B['CANT'].conn].all() and not m.rot[B['T1'].conn].any()


INP = """*HEADING
x
*NODE
1, 0., 0., 0.
2, 50., 0., 0.
3, 0., 10., 0.
*ELEMENT, TYPE=%s, ELSET=E
1, 1, 2%s
%s
*MATERIAL, NAME=M
*ELASTIC
210000., 0.3
*DENSITY
7.85e-9
*STEP
*DYNAMIC, EXPLICIT
, 1e-4
*END STEP
"""


def test_abaqus_section_options(tmp_path):
    r"""Options of the Abaqus section keywords reach the block.

    The orientation node replaces the direction of the data line; the section points, the Poisson
    ratio, the transverse shear stiffness and its slenderness factor are those of the deck; the arbitrary
    section has the area of its segments (20 x 2 + 30 x 1); the general section is elastic with the given
    shear modulus."""
    s = '*BEAM SECTION, ELSET=E, MATERIAL=M, SECTION=RECT, POISSON=0.3\n10., 20.\n%s\n3, 7\n*TRANSVERSE SHEAR STIFFNESS\n4.E6, 8.E6, 0.1'
    b, = abaqus(tmp_path, INP % ('B31', ', 3', s % '0., 0., -1.')).blocks       # orientation node wins
    assert np.allclose(b.yaxis, [[0., 10., 0.]]) and b.section.np == 21 and b.section_poisson == 0.3
    G = 210000. / 2.6
    assert (b.section.kz * G * 200., b.section.ky * G * 200., b.scf) == pytest.approx((4e6, 8e6, 0.1))
    b, = abaqus(tmp_path, INP % ('B31', '', '*BEAM SECTION, ELSET=E, MATERIAL=M, SECTION=ARBITRARY\n'
                                 '2, 0., 0., 20., 0., 2.\n20., 30., 1.\n0., 1., 0.')).blocks
    assert b.section.area == pytest.approx(70.) and np.allclose(b.yaxis, [[0., 1., 0.]])
    b, = abaqus(tmp_path, INP % ('B31', '', '*BEAM GENERAL SECTION, ELSET=E, SECTION=L, DENSITY=7.85E-9\n20., 30., 2., 3.\n\n'
                                 '210000., 80000.')).blocks
    assert isinstance(b, FibreBeam) and b.hardening is None and b.G == pytest.approx(80000.)


@pytest.mark.parametrize('et, sec_, msg', [
    ('B31OS', '*BEAM SECTION, ELSET=E, MATERIAL=M, SECTION=I\n12., 30., 20., 16., 2., 3., 1.5\n0., 0., -1.', 'only B31'),
    ('B32OS', '*BEAM SECTION, ELSET=E, MATERIAL=M, SECTION=I\n12., 30., 20., 16., 2., 3., 1.5\n0., 0., -1.', 'as Abaqus/Explicit'),
    ('B31', '*BEAM GENERAL SECTION, ELSET=E, SECTION=RECT, DENSITY=7.85E-9, TAPER\n10., 20.\n8., 16.\n0., 0., -1.\n2.1E5, 8.E4', 'TAPER'),
    ('B31', '*BEAM SECTION, ELSET=E, MATERIAL=M, SECTION=ELBOW\n1., 2.', 'SECTION=ELBOW'),
    ('B31', '*BEAM SECTION, ELSET=E, MATERIAL=M, SECTION=CIRC\n5.\n1., 0., 0.', 'parallel'),
    ('B31', '*BEAM GENERAL SECTION, ELSET=E, SECTION=GENERAL\n1., 1., 0., 1., 1.\n\n2., 1.', 'DENSITY')])
def test_abaqus_refusals(tmp_path, et, sec_, msg):
    r"""Unsupported element types, sections and incomplete data are listed as errors of the reader."""
    m = abaqus(tmp_path, INP % (et, ', 3' if '32' in et else '', sec_))
    assert any(msg in str(e) for e in m.abaqus.errors())


def test_abaqus_quadratic(tmp_path):
    r"""``B32`` with both section keywords becomes QuadraticBeam; section moments against Abaqus/Explicit 2023 at 2 ms

    Deck ``p32``: moments about y and torque at the driven node of the pipe in bending and torsion, and the general section in
    combined motion (1 %, the plastic elements differ by up to 4 % in between)."""
    m = abaqus(tmp_path, abqdecks32.plastic(['PIPEBY', 'PIPETX', 'GEN']))
    assert not m.abaqus.errors()
    B = {k.split(':')[0]: b for k, b in m.abaqus.blocks.items()}
    assert all(isinstance(b, QuadraticBeam) for b in B.values()) and B['GEN'].hardening is None
    assert B['PIPEBY'].points.scf == pytest.approx(0.25 * 4e-4) and B['PIPEBY'].points.twist_axial == 'average'
    s = solver_from_abaqus(m)
    s.run()
    g = B['GEN'].section
    assert (g.area, g.Iyy, g.Izz, g.J) == pytest.approx((200., 5000., 1600., 3000.))
    tip = {k: int(b.conn[0, 2]) for k, b in B.items()}
    assert float(s.mint[tip['PIPEBY'], 1]) == pytest.approx(2.459e5, rel=5e-3)
    assert float(s.fint[tip['PIPEBY'], 0]) == pytest.approx(1.0329e4, rel=5e-3)
    assert s.fint[tip['GEN']].numpy() == pytest.approx(ABQ_GEN[:3], abs=1e-2 * 3.992e5)
    assert s.mint[tip['GEN']].numpy() == pytest.approx(ABQ_GEN[3:], abs=1e-2 * 4.1208e6)


@pytest.mark.parametrize('typ, crit, motion', [('B31', 'ductile', 'bending'), ('B31', 'shear', 'bending'), ('B31', 'jc', 'tension'),
                                               ('B32', 'ductile', 'tension')])
def test_abaqus_failure(tmp_path, typ, crit, motion):
    r"""Failure strain 0.05 by ``*SHEAR FAILURE`` and ``*DAMAGE INITIATION``: time of failure in Abaqus/Explicit 2023

    In tension all points fail and the element goes (a ``B32`` with its first section). In bending the points of the tension side fail between
    1.20 and 1.25 ms (output every 0.05 ms), the others keep their stress and the element stays."""
    m = abaqus(tmp_path, beamfail.abaqus_deck(crit, motion, typ))
    assert not m.abaqus.errors()
    s = solver_from_abaqus(m)
    b, = m.blocks
    p = getattr(b, 'points', b)
    while s.t < 1.4e-3 and bool(p.alive.all()):
        s.step()
    lo, hi = ABQ_FAIL[typ, motion]
    assert lo < s.t < hi
    s.step()
    if motion == 'bending':
        assert bool(b.active[0]) and p.sigf[0, 0, 0] == 0. and float(p.sigf[0, -1, 0]) == pytest.approx(-367.7, abs=2.)
    else:
        assert not bool(b.active[0]) and float(s.fint.abs().max()) == 0.


@pytest.mark.parametrize('crit, msg', [
    ('*DAMAGE INITIATION, CRITERION=DUCTILE\n0.05, 0.3333, 0.\n*DAMAGE EVOLUTION, TYPE=DISPLACEMENT\n1.\n', 'softening of beams'),
    ('*DAMAGE INITIATION, CRITERION=DUCTILE\n0.5, 0., 0.\n0.05, 0.3333, 0.\n*DAMAGE EVOLUTION, TYPE=DISPLACEMENT\n1.E-6\n', 'table of failure'),
    ('*DAMAGE INITIATION, CRITERION=SHEAR\n0.05, 1.8, 0.\n*DAMAGE EVOLUTION, TYPE=DISPLACEMENT\n1.E-6\n', 'one criterion'),
    ('*DAMAGE INITIATION, CRITERION=DUCTILE\n0.05, 0.3333, 0.\n*DAMAGE EVOLUTION, TYPE=ENERGY\n1.\n', 'TYPE=ENERGY')])
def test_abaqus_failure_refusals(tmp_path, crit, msg):
    r"""Failure that needs more than an immediate failure strain is an error"""
    m = abaqus(tmp_path, beamfail.abaqus_deck(crit, 'tension'))
    assert any(msg in str(e) for e in m.abaqus.errors())


def test_abaqus_failure_temperature(tmp_path):
    r"""Temperature term of the Johnson-Cook criterion at constant temperature: the factor `1 + d_5 \hat T` on `d_1` and `d_2`"""
    crit = ('*DAMAGE INITIATION, CRITERION=JOHNSON COOK\n0.05, 0.1, 1.5, 0.02, 2., 1793., 193., 3.\n*DAMAGE EVOLUTION, '
            'TYPE=DISPLACEMENT\n0.\n')
    text = beamfail.abaqus_deck(crit, 'tension').replace('*STEP\n', '*INITIAL CONDITIONS, TYPE=TEMPERATURE\nN, 593.\n*STEP\n', 1)
    text = text.replace('*NODE\n', '*NODE, NSET=N\n', 1)
    m = abaqus(tmp_path, text)
    f = m.blocks[0].failure
    assert f.d == pytest.approx((0.075, 0.15, -1.5, 0.02)) and f.eps_dot0 == 3.


def test_abaqus_product_of_inertia(tmp_path):
    r"""General section with ``I12`` = 1500 bent about one axis: reactions of Abaqus/Explicit 2023 (N, N mm, 0.4 ms)

    The last node turns by 3.8e-5 rad about y, its other motions are held. The moment about z is `E I_{12} \kappa_y`, and there is no
    force along y: the shear stiffnesses stay on the deck axes."""
    sec_ = ('*BEAM GENERAL SECTION, ELSET=E, SECTION=GENERAL, DENSITY=7.85E-9\n200., 5000., 1500., 1600., 3000.\n0., 0., -1.\n'
            '210000., 80769.23')
    text = (INP % ('B31', '', sec_)).replace(', 1e-4\n', ', 4e-4\n').replace('*STEP\n', '*AMPLITUDE, NAME=A\n0., 0., 4.E-5, 1., 1., 1.\n'
            '*BOUNDARY\n1, 1, 6\n*STEP\n').replace('*END STEP', '*BOUNDARY, TYPE=VELOCITY, AMPLITUDE=A\n2, 1, 4, 0.\n2, 5, 5, 0.1\n'
            '2, 6, 6, 0.\n*END STEP')
    m = abaqus(tmp_path, text[:text.index('*MATERIAL')] + text[text.index('*AMPLITUDE'):])
    assert not m.abaqus.errors()
    s = solver_from_abaqus(m)
    s.run()
    assert s.fint[1].numpy() == pytest.approx((0., 0., 40.8663), rel=1e-3, abs=1e-2)
    assert s.mint[:2].numpy() == pytest.approx(np.array([[0., 765.91, -239.4], [0., 1277.41, 239.4]]), rel=1e-3, abs=1e-2)


def test_abaqus_release(tmp_path):
    r"""``*RELEASE``: codes and ends reach the block, sets included; wrong data are errors

    ``M1`` and ``M2`` are the rotations about the first and second section axis, local ``y`` and ``z``; ``T`` about the
    beam axis. A general section with ``I12`` keeps these axes."""
    deck = lambda rel, s: INP % ('B31', '', s + '\n*ELSET, ELSET=S\n1\n*RELEASE\n' + rel)
    bad = lambda m: [e for e in m.abaqus.errors() if e['keyword'] == '*RELEASE']
    rect = '*BEAM SECTION, ELSET=E, MATERIAL=M, SECTION=RECT\n10., 20.\n0., 0., -1.'
    gen = '*BEAM GENERAL SECTION, ELSET=E, SECTION=GENERAL, DENSITY=7.85E-9\n200., 5000., 300., 1600., 3000.\n0., 0., -1.\n2.1E5, 8.E4'
    m = abaqus(tmp_path, deck('1, S1, M1\nS, S2, M2-T', rect))
    assert not bad(m)
    assert (m.blocks[0].release == np.array([[[0, 1, 0], [1, 0, 1]]], bool)).all()
    m = abaqus(tmp_path, deck('S, S2, ALLM', gen))
    assert not bad(m) and (m.blocks[0].release == np.array([[[0, 0, 0], [1, 1, 1]]], bool)).all()
    m = abaqus(tmp_path, deck('1, S1, M1', gen))
    assert not bad(m) and (m.blocks[0].release == np.array([[[0, 1, 0], [0, 0, 0]]], bool)).all()
    m = abaqus(tmp_path, INP % ('B32', ', 3', rect + '\n*RELEASE\n1, S1, M1\n1, S2, M2-T'))
    assert isinstance(m.blocks[0], QuadraticBeam) and not bad(m)
    assert (m.blocks[0].release == np.array([[[0, 1, 0], [1, 0, 1]]], bool)).all()
    for rel, s, msg in (('1, S3, M1', rect, 'data line'), ('1, S1, M3', rect, 'data line'), ('7, S1, M1', rect, 'no element')):
        assert any(msg in str(e) for e in abaqus(tmp_path, deck(rel, s)).abaqus.errors())


def test_abaqus_rotary_inertia(tmp_path):
    r"""``ROTARY INERTIA``: ``EXACT`` is the default, ``ISOTROPIC`` an approximation, on both keywords"""
    rect = '*BEAM SECTION, ELSET=E, MATERIAL=M, SECTION=RECT, ROTARY INERTIA=%s\n10., 20.\n0., 0., -1.'
    gen = ('*BEAM GENERAL SECTION, ELSET=E, SECTION=GENERAL, DENSITY=7.85E-9, ROTARY INERTIA=%s\n200., 5000., 0., 1600., 3000.\n'
           '0., 0., -1.\n2.1E5, 8.E4')
    for deck in rect, gen:
        for value, n in ('EXACT', 0), ('ISOTROPIC', 1):
            m = abaqus(tmp_path, INP % ('B31', '', deck % value))
            assert not [e for e in m.abaqus.errors() if 'SECTION' in e['keyword']]
            assert sum('ROTARY' in e['message'] and e['action'] == 'approximated' for e in m.abaqus.report) == n


def test_abaqus_adiabatic(tmp_path):
    r"""``*DYNAMIC, EXPLICIT, ADIABATIC``: temperature and end loads of Abaqus/Explicit 2023 at 2 ms (deck ``heat``)

    A pipe in tension and in torsion and a truss, steel with a tenth of its specific heat. The increments use the
    temperature of their start; Abaqus prints the forces of the last output point. Temperature rise within
    0.3 %, loads within 0.6 %."""
    import abqrel
    m = abaqus(tmp_path, abqrel.heat())
    assert not m.abaqus.errors()
    s = solver_from_abaqus(m)
    s.run()
    b, t = m.blocks
    rise = [float(b.temp[0, 0]) - 293., float(b.temp[2, 0]) - 293., float(t.temp[0]) - 293.]
    assert rise == pytest.approx([91.5042, 57.6100, 91.5042], rel=3e-3)
    assert (float(b.F[0, 0]), float(b.M[2, 0]), float(t.F[0])) == pytest.approx((48234.3, 243100., 23287.3), rel=6e-3)


def test_outputs(tmp_path):
    """Section forces, strain, plastic strain and failed fraction in the run folder and in the VTK file"""
    import h5py

    from crashproof.explicit.agent_output import AgentOutput
    from crashproof.explicit.vtk_out import VTK_LINE, mesh_arrays, read_vtu, write_vtu
    V = (1., 0, 0, 0, .1, 0)
    m = radioss(tmp_path / 'd', [('BEAM', sec(1, 2, (10., 6.)), 1, 50., V), ('BEAM', p3, 1, 50., V),
                                 ('TRUSS', lambda pid: od.p2(pid, 60.), 1, 50., (-1., 0, 0, 0, 0, 0))], [od.jc(1)])
    s = solver_from_radioss(m)
    out = AgentOutput(s, str(tmp_path / 'run'), hist_dt=0.1, fields_dt=0.5)
    out.run()
    b, r, t = (m.radioss.parts[k] for k in (1, 2, 3))
    with h5py.File(os.path.join(str(tmp_path / 'run'), 'history.h5'), 'r') as f:
        names = []
        f.visit(names.append)
        get = lambda k: f[next(n for n in names if n.split('/')[-1] == k)]
        i = {id(x): k for k, x in enumerate(m.blocks)}
        assert np.allclose(get('beam%d_force' % i[id(b)])[-1], b.F.numpy())
        assert np.allclose(get('beam%d_moment' % i[id(r)])[-1], r.M.numpy())
        assert np.allclose(get('truss%d_force' % i[id(t)])[-1], t.F.numpy())
        assert get('truss%d_peeq' % i[id(t)])[-1][0] == pytest.approx(float(t.epsp[0]))
    a = mesh_arrays(s)
    assert (a['types'] == VTK_LINE).all()
    write_vtu(s, str(tmp_path / 'a.vtu'))
    c = read_vtu(str(tmp_path / 'a.vtu'))['cell_data']
    k = i[id(b)]
    assert np.allclose(c['SF'][k], b.F.numpy()[0]) and np.allclose(c['SM'][k], b.M.numpy()[0])
    assert c['PEEQ'][k] == pytest.approx(float(b.peeq()[0])) and c['LE'][k] == pytest.approx(float(b.axial_strain(s)[0]))
    assert c['FAILED'][k] == 0. and c['Mises'][k] > 0.3 and np.isfinite(c['PEEQ']).all()


def test_restart(tmp_path):
    """A run continued from a restart file is bitwise the uninterrupted one"""
    from crashproof.explicit.restart import load_restart, save_restart
    V = (1., 0.3, 0, .05, .1, 0)

    def solver():
        return solver_from_radioss(radioss(tmp_path, [
            ('BEAM', sec(14, 2, (20., 2., 30., 1.5)), 1, 50., V), ('BEAM', p3, 1, 50., V),
            ('TRUSS', lambda pid: od.p2(pid, 60., 0.1), 1, 50., (-1., 0, 0, 0, 0, 0))], [od.jc(1, c=0.1, e0=1e-3)]))
    s = solver()
    for _ in range(60):
        s.step()
    save_restart(s, str(tmp_path / 'r.pt'))
    r = solver()
    load_restart(r, str(tmp_path / 'r.pt'))
    for _ in range(40):
        s.step()
        r.step()
    assert s.t == r.t
    for a, b in zip(s.model.blocks, r.model.blocks):
        assert torch.equal(a.F, b.F) and torch.equal(a.peeq(), b.peeq()) and torch.equal(a.eint, b.eint)
        assert float(a.peeq().max()) > 0.


@pytest.mark.parametrize('kind', ['fibre', 'truss'])
def test_pretension(kind):
    """Bolt of fibre beams or trusses with its ends held: tightened to 10 kN, then locked"""
    from crashproof.explicit.beam_sections import abaqus_section
    from crashproof.explicit.model import Amplitude, CrashModel, Prescribed
    from crashproof.explicit.pretension import ElementCut, PretensionSection, add_pretension
    from crashproof.explicit.solver import CrashSolver
    X = np.array([[0., 0., 0.], [50., 0., 0.], [100., 0., 0.]])
    c = np.array([[0, 1], [1, 2]])
    b = (FibreBeam(c, abaqus_section('CIRC', (5.,)), 210., 0.3, 7.85e-6) if kind == 'fibre'
         else Truss(c, 78.5, 210., 0.3, 7.85e-6))
    m = CrashModel(X0=X, rot=np.full(3, kind == 'fibre'), blocks=[b], T=2.,
                   prescribed=[Prescribed([0, 2], tuple(range(6 if kind == 'fibre' else 3)))])
    add_pretension(m, PretensionSection(ElementCut(b, [0]), force=10., amplitude=Amplitude('table', [0., 1., 9.], [0., 1., 1.]),
                                        t_lock=1.5, damping_ratio=1.))
    s = CrashSolver(m)
    s.run()
    assert b.F.reshape(2, -1)[:, 0].numpy() == pytest.approx([10., 10.], rel=1e-5)    # measured 3e-7 (vibration left)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_cuda(tmp_path):
    r"""Fibre and resultant beams give the same section forces on the CPU and on CUDA (1e-8 relative)."""
    out = []
    for d in ('cpu', 'cuda'):
        m = radioss(tmp_path, [('BEAM', sec(14, 2, (20., 2., 30., 1.5)), 1, 50., (1., 1., 2., .05, .02, -.03)),
                               ('BEAM', p3, 1, 50., (1., 1., 2., .05, .02, -.03))], [od.jc(1, c=0.1, e0=1e-3)])
        s = solver_from_radioss(m, device=d)
        s.run()
        out.append(torch.cat([b.F.cpu() for b in m.blocks] + [b.M.cpu() for b in m.blocks]))
    assert torch.allclose(out[0], out[1], rtol=1e-8, atol=1e-10)
