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
