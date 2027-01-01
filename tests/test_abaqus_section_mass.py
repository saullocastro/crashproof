r"""
Mass per area and silent parameters of Abaqus sections (:mod:`test_abaqus_section_mass`)
========================================================================================

``DENSITY`` of ``*SHELL SECTION``, and the parameters of the sections, ``*MASS`` and ``*ROTARY INERTIA`` that :mod:`crashproof.explicit.from_abaqus` must name.
"""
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


RHO, T, Q = 7.8e-6, 1.5, 2e-5
DECK = """
*Node
1, 0., 0., 0.
2, 12., 0., 0.
3, 12., 9., 0.
4, 0., 9., 0.
9, 6., 4., 0.
*Element, type=%s, elset=E
1, 1, 2, 3%s
%s
*Orientation, name=O
0., 1., 0., -1., 0., 0.
*Material, name=M
*Elastic
2.1e8, 0.3
*Density
%.17g
*Step
*Dynamic, Explicit
, 1e-4
*Dload
E, GRAV, 9810., 0., 0., -1.
*End Step
"""


def _deck(tmp_path, et, section, rho=RHO, **kw):
    return build(tmp_path, DECK % (et, '' if et == 'S3R' else ', 4', section, rho), **kw)


@pytest.mark.parametrize('et', ['S4R', 'S4', 'S3R'])
@pytest.mark.parametrize('section', ['*Shell Section, elset=E, material=M%s\n1.5, 5', '*Shell Section, elset=E, composite%s\n0.5, 3, M, 0.\n1.0, 3, M, 0.'])
def test_density_of_a_section_is_a_density_of_the_element(tmp_path, et, section):
    r"""Observed in Abaqus/Explicit 2021 (verif/crash/section_mass): mass, rotary inertia, increment and contact are those of the density ``rho + q / t``"""
    a = CrashSolver(_deck(tmp_path, et, section % (', density=%g' % Q)))
    b = CrashSolver(_deck(tmp_path, et, section % '', RHO + Q / T))
    area = 54. if et == 'S3R' else 108.
    assert float(a.mass.sum()) == pytest.approx((RHO * T + Q) * area, rel=1e-12)
    for s in (a, b):
        for _ in range(20):
            s.step()
    for k in ('mass', 'Ir', 'u'):
        x, y = getattr(a, k), getattr(b, k)
        assert torch.allclose(x, y, rtol=1e-9, atol=1e-15 * float(y.abs().max())), k
    assert a.dt_prev == pytest.approx(b.dt_prev, rel=1e-10)


def test_density_zero_keeps_every_bit(tmp_path):
    sec = '*Shell Section, elset=E, material=M%s\n1.5, 5'
    a, b = (CrashSolver(_deck(tmp_path, 'S4', sec % d)) for d in ('', ', density=0.'))
    assert torch.equal(a.mass, b.mass) and torch.equal(a.Ir, b.Ir)


def test_density_and_nonstructural_mass(tmp_path):
    r"""``TOTAL MASS`` comes on top of the mass with ``DENSITY``"""
    s = CrashSolver(_deck(tmp_path, 'S4R', '*Shell Section, elset=E, material=M, density=%g\n1.5, 5\n*Nonstructural Mass, elset=E, units=TOTAL MASS\n0.003' % Q))
    assert float(s.mass.sum()) == pytest.approx((RHO * T + Q) * 108. + 0.003, rel=1e-11)


@pytest.mark.parametrize('section', ['*Shell Section, elset=E, material=M, density=%g\n1.5, 5', '*Shell Section, elset=E, composite, density=%g\n0.5, 3, M\n1.0, 3, M'])
def test_shells_of_a_rigid_body_keep_their_mass(tmp_path, section):
    r"""``DENSITY`` and the plies count for the mass of the body; both were left out without a message"""
    m = _deck(tmp_path, 'S4R', section % Q + '\n*Rigid Body, ref node=9, elset=E', strict=False)      # strict: gravity on a rigid body is refused
    assert float(m.added_mass.sum()) == pytest.approx((RHO * T + Q) * 108., rel=1e-12)


SHELL, RIGID = '*Shell Section, elset=E, material=M, %s\n1.5, 5', '*Shell Section, elset=E, material=M, %s\n1.5, 5\n*Rigid Body, ref node=9, elset=E'
MASS = '*Shell Section, elset=E, material=M\n1.5, 5\n*Element, type=MASS, elset=P\n9, 1\n*Mass, elset=P, %s\n1.'


@pytest.mark.parametrize('text,name,action,match', [
    (SHELL, 'orientation=O', 'ignored', 'ORIENTATION'), (SHELL, 'thickness modulus=5.', 'ignored', 'THICKNESS MODULUS'), (SHELL, 'stack direction=1', 'ignored', 'STACK DIRECTION'),
    (SHELL, 'temperature=3', 'ignored', 'TEMPERATURE'), (SHELL, 'nodal thickness', 'error', 'NODAL THICKNESS'), (SHELL, 'shell thickness=D', 'error', 'SHELL THICKNESS'),
    (SHELL, 'density=-1.', 'error', 'DENSITY'),
    (RIGID, 'orientation=O', 'ignored', 'ORIENTATION'), (RIGID, 'poisson=0.3', 'ignored', 'POISSON'), (RIGID, 'offset=0.5', 'error', 'offset'),
    (RIGID, 'nodal thickness', 'error', 'NODAL THICKNESS'), (RIGID, 'shell thickness=D', 'error', 'SHELL THICKNESS'),
    (MASS, 'alpha=3.', 'ignored', 'ALPHA'), (MASS, 'type=ANISOTROPIC', 'error', 'ANISOTROPIC'), (MASS, 'composite=0.1', 'ignored', 'COMPOSITE')])
def test_no_parameter_is_left_out_silently(tmp_path, text, name, action, match):
    import re
    m = _deck(tmp_path, 'S4R', text % name, strict=False)
    assert any(r['action'] == action and re.search(match, r['message']) for r in m.abaqus.report), m.abaqus.report


def test_isotropic_mass_is_read(tmp_path):
    m = _deck(tmp_path, 'S4R', MASS % 'type=ISOTROPIC')
    assert float(CrashSolver(m).mass.sum()) == pytest.approx(1. + RHO * T * 108., rel=1e-12)


def test_density_plies_and_nonstructural_mass_together():
    r"""40 shells with ``DENSITY``, plies and every form of ``*NONSTRUCTURAL MASS`` at once: the masses of Abaqus/Explicit 2021 (``verif/crash/section_mass/both.py``)"""
    import importlib.util
    import os
    path = os.path.join(os.path.dirname(__file__), '..', 'verif', 'crash', 'section_mass', 'both.py')
    spec = importlib.util.spec_from_file_location('section_mass_both', path)
    both = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(both)
    for got, want in zip(both.masses(), both.ABAQUS):
        assert got == pytest.approx(want, rel=1e-6)
