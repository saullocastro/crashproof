r"""Transverse shear and rotary inertia of the S4 of Abaqus/Explicit in Shell4FI (``shear_field='centre'``, ``rotary='scaled'``), against observed values of ``verif/crash/shell_s4``"""
import json
import os
import sys
import warnings

import numpy as np
import pytest
import torch

VERIF = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'verif', 'crash')
sys.path[:0] = [os.path.join(VERIF, 'shell_s4'), os.path.join(VERIF, 'shell_viscosity')]
import element  # noqa: E402


@pytest.mark.parametrize('compiled', [False, True])
def test_strain_energy_of_the_modes(compiled):
    r"""Bending, twist and transverse shear of one element; the slenderness factor of Abaqus, 0.9964 here, is left out"""
    got = element.energies(compiled)
    for n, e in element.ENERGY.items():
        assert got[n] == pytest.approx(e, rel=4e-3), n


def test_former_field_is_stiffer():
    r"""The interpolated field, still the default of the element: twice the stiffness of the hourglass of the deflection"""
    got = element.energies(kinematics='qbat', shear_field='assumed')
    assert got['deflection_hourglass'] == pytest.approx(2. * element.ENERGY['deflection_hourglass'], rel=5e-3)
    assert got['shear'] == pytest.approx(element.ENERGY['shear'], rel=4e-3)


def test_rotary_inertia():
    got = element.inertias()
    for n, (_, _, r2) in element.SHAPES.items():
        assert got[n] == pytest.approx(r2, rel=2e-5), n


def test_the_compiled_element_is_the_torch_element():
    r"""Random velocities on distorted elements: forces and energy to round-off"""
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.solver import CrashSolver
    rng = np.random.default_rng(3)
    out = []
    v = torch.as_tensor(rng.normal(size=(4 * len(element.SHAPES), 3)) * 2000.)
    for compiled in (False, True):
        m = element.model('rotary')
        if compiled:
            fuse_model(m)
        s = CrashSolver(m)
        s.v += v
        s.w += v.flip(1) * .1
        for _ in range(40):
            s.step()
        out.append(torch.cat([s.u, s.v / 2000., s.w / 200.]).clone())
    assert float((out[0] - out[1]).abs().max()) < 1e-11 * float(out[0].abs().max())


def test_snaps_of_an_elastic_column():
    r"""A column that buckles elastically: up to 2 ms the kinetic energy of the snaps follows Abaqus within 5 %, with the former rotary inertia it was up to 20 % away. (Later one snap comes a little apart: 9 %.)"""
    import column
    with open(os.path.join(VERIF, 'shell_viscosity', 'column.json')) as f:
        r = json.load(f)['elastic']
    q = column.run('elastic')
    k = slice(5, 20)
    assert np.interp(r['time'][k], q['time'], q['ALLKE']) == pytest.approx(np.array(r['ALLKE'][k]), rel=0.05)
    assert np.interp(r['time'][k], q['time'], q['ALLIE']) == pytest.approx(np.array(r['ALLIE'][k]), rel=0.005)


def test_plastic_work_of_a_column():
    r"""The same column with plasticity: the plastic work within 0.2 % with the kinematics of S4, 1.1 % too much with ``kinematics='qbat'``"""
    import column
    with open(os.path.join(VERIF, 'shell_viscosity', 'column.json')) as f:
        r = json.load(f)['plastic']
    q = column.run('plastic')
    assert np.interp(r['time'][15:], q['time'], q['ALLPD']) == pytest.approx(np.array(r['ALLPD'][15:]), rel=0.003)
    q = column.run('plastic', kinematics='qbat', shear_field='centre')
    assert q['ALLPD'][-1] / r['ALLPD'][-1] == pytest.approx(1.011, abs=0.003)


@pytest.mark.parametrize('value, ithick', [('', True), (', POISSON=0.', False), (', POISSON=MATERIAL', True), (', POISSON=0.3', True), (', POISSON=ELASTIC', True)])
def test_reader_keeps_the_thickness_with_poisson_zero(value, ithick, tmp_path):
    r"""``POISSON=0`` of ``*SHELL SECTION`` is a constant thickness; a number or ``ELASTIC`` is reported as an approximation"""
    import column
    from crashproof.explicit.from_abaqus import model_from_abaqus
    f = tmp_path / 'column.inp'
    f.write_text('\n'.join(column.deck('plastic')).replace('*SHELL SECTION', '*SHELL SECTION' + value) + '\n')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        assert model_from_abaqus(str(f)).blocks[0].ithick is ithick
    assert any('POISSON=' in str(q.message) for q in w) is (value[-3:] in ('0.3', 'TIC'))


def test_plastic_work_with_constant_thickness():
    r"""The column with ``POISSON=0``: 2.5 % less plastic work in Abaqus, which the reader ignored (then 3.7 % too much, now 0.2 % too little)"""
    import column
    assert column.run('plastic', variant='constant thickness')['ALLPD'][-1] == pytest.approx(column.VARIANTS['constant thickness'][2], rel=0.004)


@pytest.mark.parametrize('variant', ['3 points', 'a tenth of the density', 'no hardening', 'no Poisson effect'])
def test_plastic_work_of_the_variants(variant):
    r"""Changes of the deck that changed the difference before (0.9 to 4.2 %): all within 0.2 %"""
    import column
    assert column.run('plastic', variant=variant)['ALLPD'][-1] == pytest.approx(column.VARIANTS[variant][2], rel=0.003)
