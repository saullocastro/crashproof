r"""Compiled hyperelastic, Prony-series and Mullins materials (:mod:`crashproof.explicit.fused_solid`)
against the torch blocks.

Cases of ``verif/crash/fused/check_hyper.py`` (the full comparison): single elements and small
blocks over whole runs, cantilevers one increment at a time against torch's own response to a
round-off perturbation, and the reasons of what stays in torch. The CUDA test is skipped
without a GPU (``pytest tests/test_fused_hyper.py -k cuda`` on a GPU node).
"""
import os
import re
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))

check_hyper = pytest.importorskip('check_hyper')
check_solid = pytest.importorskip('check_solid')
from crashproof.explicit import fused_solid  # noqa: E402
from crashproof.explicit.hex8r import ElasticSolid  # noqa: E402
from crashproof.explicit.tshell import TShell8  # noqa: E402
from crashproof.explicit.hyperelastic import (PolynomialHyperelastic, OgdenHyperelastic,  # noqa: E402
                                              ArrudaBoyceHyperelastic, Viscoelastic, Mullins, neo_hooke,
                                              reduced_polynomial)
from crashproof.explicit.solid_materials import J2JohnsonCookSolid  # noqa: E402
from crashproof.explicit.failure import FailureMaterial  # noqa: E402
from crashproof.explicit.ductile import DuctileDamage, DuctileInitiation  # noqa: E402

TOL = 1e-12
# The tracked shear modulus of the time step (state variable 1, 0.5 ds:de / de:de of the
# increment) is a ratio of small increments: compiled and torch differ in it more than in the
# stresses, displacements and energies, which agree to 1e-13.
HTOL = 1e-10
# The round-off of the stresses divided by the strain increment of the last step. It depends on the
# CPU type (MKL and the C mathematical library choose their code paths by the CPU): compiled against
# torch for h1_abinc (K / G = 20) 2.5e-11 on a Xeon Gold 5218 and 3.7e-10 on a Xeon E5-2640 v4. Two torch
# runs with coordinates scaled by 1 + 1e-15 differ by up to 2.3e-10. The modulus acts on the time step only.
GTOL = 2e-9


def _check(name, n=400, device='cpu', tol=HTOL):
    d, k, _ = check_solid.run_pair(check_hyper.CASES[name], n, device)
    # state variable 1 of the hyperelastic materials (tol HTOL): the shear modulus
    lim = lambda kk: GTOL if tol == HTOL and re.fullmatch(r'sv\d+_1', kk) else tol
    bad = {kk: v for kk, v in d.items() if not isinstance(v, str) and v > lim(kk)}
    assert not bad, (name, bad)
    assert d['deleted'] == '0/0'


@pytest.mark.parametrize('name', ['h1_poly2', 'h1_yeoh', 'h1_rpoly6', 'h1_polyinc', 'h1_ogden3', 'h1_oglog',
                                  'h1_ogd2', 'h1_ab', 'h1_abinc', 'h1_ogden3_corot', 'h1_yeoh_centre',
                                  'h1_ab_phys_tan'])
def test_hex_hyperelastic(name):
    r"""Polynomial, Ogden and Arruda-Boyce materials on Hex8R, compiled against
    torch over the whole run.

    The relative tolerance is 1e-10, and 2e-9 for the shear modulus tracked for the time step, a
    ratio of small increments that carries more round-off (see ``HTOL`` and ``GTOL``)."""
    # polynomial of any order, Ogden (both volumetric forms), Arruda-Boyce on Hex8R
    _check(name)


@pytest.mark.parametrize('name', ['h1c_vnh', 'h1c_vog_lt_rate', 'h1c_vpoly2_lt', 'h1c_vab_rate', 'h1c_vmr10',
                                  'h1c_vnh_phys_tan', 'h1c_vog_lt_rate_corot'])
def test_hex_prony(name):
    r"""Finite-strain Prony series on a Hex8R stretched and brought back, compiled against torch.

    Both options of the moduli and of the dissipation, and 1 to 10 terms. The tolerance is 1e-10,
    2e-9 for the tracked shear modulus (``HTOL``, ``GTOL``)."""
    # finite-strain Prony series: moduli instantaneous / long_term, dissipation balance / rate,
    # 1 to 10 terms; stretched and brought back
    _check(name)


@pytest.mark.parametrize('name', ['h1c_mnh', 'h1c_mog', 'h1c_mab', 'h1c_myeoh', 'h1c_mog_stiff_corot',
                                  'h1c_mnh0', 'h1_mnh0'])
def test_hex_mullins(name):
    r"""Mullins effect on Hex8R, mostly with unloading, compiled against torch (1e-10).

    The tracked shear modulus has the tolerance 2e-9 (``HTOL``, ``GTOL``)."""
    _check(name)


@pytest.mark.parametrize('name', ['t1_poly2', 't1_ogden3', 't1_oglog', 't1_vnh', 't1_mog', 'tblk_nodal_ogden3',
                                  'tblk_nodal_vog_lt_rate', 't10blk_ab', 't10blk_vpoly2_lt', 't10blk_mab',
                                  'p6blk_rpoly6', 'p6blk_vab_rate', 'p6blk_myeoh', 't10blkc_vnh', 'p6blkc_mog',
                                  't10blkc_vmr10_mean_corot', 'p6blkc_mnh_point'])
def test_point_solids_hyperelastic(name):
    r"""Hyperelastic, Prony and Mullins materials on Tet4, Tet10M and Penta6, compiled against torch.

    The tolerance is 1e-10 over the whole run, 2e-9 for the tracked shear modulus (``HTOL``,
    ``GTOL``)."""
    _check(name)


@pytest.mark.parametrize('name', ['h1_lv', 'h1_lv_lt', 'h1_lv_jaumann', 'h1_lv_phys_tan', 't1_lv_lt', 'ts1_lv',
                                  'ts1_lv_lt', 't10blk_lv', 'p6blk_lv_lt', 'tblk_nodal_lv', 'cant_lv_jaumann',
                                  'tsc_lv'])
def test_linear_prony(name):
    r"""Linear Prony series on ``ElasticSolid``, all solid blocks and TShell8,
    compiled against torch.

    The relative tolerance is 1e-12 (round-off); there is no tracked modulus in this material."""
    # Prony series on ElasticSolid: tensor state variables rotated with the Jaumann update
    _check(name, tol=TOL)


@pytest.mark.parametrize('name', ['cant_ogden3', 'cant_vnh', 'cant_mnh', 'tcant_yeoh', 'tcant_vog_lt_rate',
                                  'tcant_mog', 't10cant_mab'])
def test_cantilevers_one_increment(name):
    r"""One increment of hyperelastic cantilevers from the same state, compiled against torch.

    The difference is at most 1e-12, or 10 times the response of torch itself to a round-off
    perturbation (velocities 1e-15, stretch 1e-16) where that is larger."""
    # one increment from the same state against torch's response to a round-off perturbation
    # (velocities 1e-15, stretch 1e-16): the stresses and forces agree to that level; the
    # tracked shear modulus of the time step (sv column 1, a ratio of small increments)
    # within 10 times it (cant_ogden3: 5.7e-8 against 1.8e-8 over 400 increments)
    dd, k = check_solid.one_increment(check_hyper.CASES[name], 200)
    bad = {kk: (v, dd.get('sens_' + kk, 0.)) for kk, v in dd.items()
           if not kk.startswith('sens_') and v > max(TOL, 10. * dd.get('sens_' + kk, 0.))}
    assert not bad, (name, bad)


def test_reasons():
    r"""Hyperelastic materials outside the compiled path give the expected reason, the others none.

    Checked: the limits on the number of terms, bases without a compiled version, unknown
    attributes, and TShell8, which takes only the linear Prony series."""
    r = fused_solid._material_reason
    rho = 1e-9
    nh = neo_hooke(0.5, 0.02, rho)
    for m in (nh, check_hyper.HMATS['poly2'](), check_hyper.HMATS['ogden3'](), check_hyper.HMATS['oglog'](),
              check_hyper.HMATS['ab'](), check_hyper.HMATS['vmr10'](), check_hyper.HMATS['mog'](),
              check_hyper.HMATS['lv_lt']()):
        assert r(m) == '', (m, r(m))
    # limits
    big = reduced_polynomial([0.1] * 11, [0.02], rho)
    assert 'at most 10 compile (MAXHT)' in r(big)
    assert 'MAXHD' in r(PolynomialHyperelastic({(1, 0): 0.5}, [0.02] * 7, rho))
    assert 'MAXHT' in r(OgdenHyperelastic([0.1] * 11, [2.] * 11, [0.02], rho))
    assert 'MAXPRONY' in r(Viscoelastic(nh, [0.01] * 11, [0.] * 11, [1e-3] * 11))
    assert 'MAXHT' in r(Mullins(big, 2., 0.1, 0.1))
    # bases and wrappers without a compiled version
    j2 = J2JohnsonCookSolid(210000., 0.3, 7.85e-9, check_solid.jc())
    lv = Viscoelastic(ElasticSolid(2000., 0.4, rho), [0.3], [0.], [1e-3])
    assert r(lv) == ''
    lv.base = j2
    assert r(lv) == 'Viscoelastic on J2JohnsonCookSolid has no compiled version'
    fm = FailureMaterial(nh, [DuctileDamage([(DuctileInitiation([(0.1, 0.)]), None)])])
    assert r(fm) == 'FailureMaterial on PolynomialHyperelastic has no compiled version'
    m = Mullins(check_hyper.HMATS['ab'](), 2., 0.1, 0.1)
    m.extra = 1
    assert r(m) == 'Mullins with attributes unknown to the compiled path: extra'
    a = ArrudaBoyceHyperelastic(0.5, 3., 0.02, rho)
    a.option = 2
    assert 'hyperelastic material with attributes unknown' in r(Viscoelastic(a, [0.3], [0.], [1e-3]))
    # TShell8 takes no hyperelastic material; the linear Prony series compiles on it
    for mat, why in ((check_hyper.HMATS['ogden3'](), 'TShell8 takes no hyperelastic material'),
                     (check_hyper.HMATS['mnh'](), 'TShell8 takes no hyperelastic material'),
                     (check_hyper.HMATS['vnh'](), 'TShell8 takes no hyperelastic material'),
                     (check_hyper.HMATS['lv'](), '')):
        assert fused_solid.why_not(TShell8(np.arange(8)[None], mat)) == why


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
@pytest.mark.parametrize('name', ['h1_poly2', 'h1_ogden3', 'h1_oglog', 'h1_ab', 'h1c_vog_lt_rate', 'h1c_vmr10',
                                  'h1c_mog', 'h1_lv', 'h1_lv_jaumann', 'ts1_lv', 't1_vnh', 'tblk_nodal_ogden3',
                                  't10blk_mab', 'p6blkc_mog', 't10blkc_vmr10_mean_corot', 't10blk_lv'])
def test_cuda(name):
    r"""Compiled hyperelastic materials on CUDA (reproducible sums) against
    torch on CUDA, 400 increments.

    The tolerance is 1e-10 (2e-9 for the tracked shear modulus), and 1e-12 for the linear Prony
    series."""
    from crashproof.explicit.determinism import set_deterministic
    prev = set_deterministic(True)
    try:
        _check(name, 400, 'cuda', tol=TOL if '_lv' in name else HTOL)
    finally:
        set_deterministic(prev)
