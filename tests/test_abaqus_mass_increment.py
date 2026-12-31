r"""
Largest increment and nonstructural mass of Abaqus decks (:mod:`test_abaqus_mass_increment`)
=============================================================================================

``*DYNAMIC, EXPLICIT`` with its fourth entry, and ``*NONSTRUCTURAL MASS``, read by :mod:`crashproof.explicit.from_abaqus`.
"""
import numpy as np
import pytest
import torch

from crashproof.explicit.solver import CrashSolver
from test_abaqus_reader import build


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


DECK = """
*Node
1, 0., 0., 0.
2, 4., 0., 0.
3, 8., 0., 0.
4, 0., 4., 0.
5, 4., 4., 0.
6, 8., 4., 0.
11, 0., 9., 0.
12, 3., 9., 0.
13, 3., 12., 0.
14, 0., 12., 0.
15, 0., 9., 2.
16, 3., 9., 2.
17, 3., 12., 2.
18, 0., 12., 2.
*Element, type=S4R, elset=A
1, 1, 2, 5, 4
*Element, type=S3R, elset=B
2, 2, 3, 6
3, 2, 6, 5
*Element, type=C3D8R, elset=C
4, 11, 12, 13, 14, 15, 16, 17, 18
*Elset, elset=AB
A, B
*Elset, elset=ALL
A, B, C
*Shell Section, elset=A, material=ALU
1., 5
*Shell Section, elset=B, material=STEEL
0.5, 5
*Solid Section, elset=C, material=STEEL
,
*Material, name=ALU
*Elastic
70000., 0.3
*Density
2.7e-9
*Material, name=STEEL
*Elastic
210000., 0.3
*Density
7.8e-9
%s
*Step
*Dynamic, Explicit%s
%s
%s
*End Step
"""


def _solver(tmp_path, model='', par='', line=', 1e-4', step='', **kw):
    m = build(tmp_path, DECK % (model or '**', par, line, step or '**'), **kw)
    return m, CrashSolver(m)


def test_largest_increment(tmp_path):
    r"""The fourth entry is a bound of the increment that ``SCALE FACTOR`` does not touch; above the stable increment, zero or blank it
    changes nothing; with a fixed increment it is reported as ignored, and below the ``DT`` of a mass scaling it is an error"""
    m0, s0 = _solver(tmp_path)
    dt0 = s0.dt
    for line, par, want in ((', 1e-4, , %r' % (0.4 * dt0), '', 0.4 * dt0), (', 1e-4, , %r' % (0.4 * dt0), ', scale factor=0.5', 0.4 * dt0),
                            (', 1e-4, , %r' % (0.8 * dt0), ', scale factor=0.5', 0.5 * dt0), (', 1e-4, , %r' % (3. * dt0), '', dt0),
                            (', 1e-4, , 0.', '', dt0), (', 1e-4, ,', '', dt0)):
        m, s = _solver(tmp_path, par=par, line=line)
        for _ in range(3):
            s.step()
        assert s.t == pytest.approx(3. * want, rel=1e-12), (line, par)
        assert float(s.mass.sum()) == float(s0.mass.sum())
    m, s = _solver(tmp_path, par=', fixed time incrementation', line=', 1e-4, , %r' % (0.4 * dt0))
    assert s.dt == dt0 and 'largest increment belongs to automatic' in str(m.abaqus.report)
    scaling = '*Fixed Mass Scaling, dt=%r, type=below min' % (2. * dt0)
    with pytest.raises(NotImplementedError, match='below the DT'):
        _solver(tmp_path, line=', 1e-4, , %r' % dt0, step=scaling)
    assert _solver(tmp_path, line=', 1e-4, , %r' % (3. * dt0), step=scaling)[1].dt == pytest.approx(2. * dt0, rel=1e-12)


def _masses(m, s):
    r"""Mass of the elements of the sets A, B, C, from the nodes: the sets share nodes 2 and 5, so by block"""
    out = {}
    for b in m.blocks:
        k = b.abaqus_label.split(':')[0]
        out[k] = out.get(k, 0.) + float(b.masses(torch.ones(b.ne, dtype=s.dtype))[0].sum())
    return out


A0, B0, C0 = 16. * 2.7e-9, 16. * 0.5 * 7.8e-9, 18. * 7.8e-9
VA, VB = 16., 8.
CASES = [('elset=AB, units=TOTAL MASS', 1e-7, A0 / (A0 + B0) * 1e-7, B0 / (A0 + B0) * 1e-7, 0.),
         ('elset=AB, units=TOTAL MASS, distribution=MASS PROPORTIONAL', 1e-7, A0 / (A0 + B0) * 1e-7, B0 / (A0 + B0) * 1e-7, 0.),
         ('elset=ALL, units=TOTAL MASS, distribution=VOLUME PROPORTIONAL', 1e-7, VA / 42. * 1e-7, VB / 42. * 1e-7, 18. / 42. * 1e-7),
         ('elset=ALL, units=MASS PER VOLUME', 1e-9, VA * 1e-9, VB * 1e-9, 18e-9), ('elset=AB, units=MASS PER AREA', 3e-9, 48e-9, 48e-9, 0.),
         ('elset=A, units=TOTAL MASS', -1e-8, -1e-8, 0., 0.)]


@pytest.mark.parametrize('par,value,a,b,c', CASES)
def test_nonstructural_mass(tmp_path, par, value, a, b, c):
    r"""Mass of each part against the sums by hand, to 1e-12; mass and rotary inertia of an element grow by one factor, its time step by the root"""
    m0, s0 = _solver(tmp_path)
    m, s = _solver(tmp_path, '*Nonstructural Mass, %s\n%r' % (par, value))
    got = _masses(m, s)
    assert got == pytest.approx({'A': A0 + a, 'B': B0 + b, 'C': C0 + c}, rel=1e-11)
    assert float(s.mass.sum()) == pytest.approx(A0 + B0 + C0 + a + b + c, rel=1e-11)
    for q, q0 in zip(m.blocks, m0.blocks):
        f = got[q.abaqus_label.split(':')[0]] / {'A': A0, 'B': B0, 'C': C0}[q.abaqus_label.split(':')[0]]
        one = torch.ones(q.ne, dtype=s.dtype)
        assert torch.allclose(q.masses(one)[1], f * q0.masses(one)[1], rtol=1e-11, atol=0.)
        assert torch.allclose(q.stable_dt(), f ** 0.5 * q0.stable_dt(), rtol=1e-11)


def test_nonstructural_masses_add_up_and_split_the_section(tmp_path):
    r"""Two definitions on one triangle of the section B: a block of its own, each share after the structural mass alone"""
    text = '*Elset, elset=T\n2\n*Nonstructural Mass, elset=T, units=TOTAL MASS\n%r\n*Nonstructural Mass, elset=T, units=MASS PER AREA\n1e-9' % (B0 / 2.)
    m, s = _solver(tmp_path, text)
    labels = [b.abaqus_label for b in m.blocks]
    assert len(labels) == len(set(labels)) == 4 and len(m.abaqus.blocks) == 4
    rho = {int(i): b.material.rho for b in m.blocks for i in b.elem_id}
    assert rho[3] == 7.8e-9 and rho[2] == pytest.approx(2. * 7.8e-9 + 1e-9 / 0.5, rel=1e-11)
    s.step()


@pytest.mark.parametrize('text,match', [('*Nonstructural Mass, elset=A, units=MASS PER LENGTH\n1.', 'MASS PER LENGTH'),
                                        ('*Nonstructural Mass, elset=ALL, units=MASS PER AREA\n1.', 'C3D8R'),
                                        ('*Nonstructural Mass, elset=NONE, units=TOTAL MASS\n1.', 'NONE'),
                                        ('*Nonstructural Mass, elset=A, units=TOTAL MASS\n-1.', 'times its structural mass'),
                                        ('*Nonstructural Mass, elset=A\n1.', 'UNITS'),
                                        ('*Node, nset=R\n99, 0., 0., 0.\n*Rigid Body, ref node=99, elset=A\n*Nonstructural Mass, elset=A, units=TOTAL MASS\n1.', 'RIGID BODY'),
                                        ('*Nonstructural Mass, elset=A, units=TOTAL MASS, distribution=EQUAL\n1.', 'EQUAL')])
def test_nonstructural_mass_refused(tmp_path, text, match):
    r"""What the reader does not map is an error that names it"""
    with pytest.raises(NotImplementedError, match=match):
        _solver(tmp_path, text)
