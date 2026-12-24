r"""Compiled shell blocks with :class:`~crashproof.explicit.ply_damage.PlyDamage` plies against the
torch blocks.

Single shell elements of ``verif/crash/composite_damage`` (one ply, loaded to the middle of
the softening, unloaded, reloaded to full damage) run in lockstep with the torch and the
compiled block (``verif/crash/fused/check_plydamage.py``): histories and block states equal to
round-off per mode (fibre tension and compression with the immediate deletion, matrix tension,
compression and shear) and per criterion (Hashin; Puck in closed form with its modes A, B, C),
with and without viscous regularisation; configurations without a compiled version stay in
torch.
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))

check_plydamage = pytest.importorskip('check_plydamage')
from crashproof.explicit import fused_shell  # noqa: E402
from crashproof.explicit.composite import LayeredSection, OrthotropicPlaneStress, Ply  # noqa: E402
from crashproof.explicit.ply_damage import HashinCriterion, PlyDamage, PuckCriterion  # noqa: E402
from crashproof.explicit.shell4 import Shell4  # noqa: E402

TOL = 1e-12
KEYS = check_plydamage.KEYS


def _check(name):
    case, kw = check_plydamage.CASES[name]
    d, k, _, sm = check_plydamage.run_pair(case, None, 'cpu', **kw)
    for key in KEYS:
        assert d.get(key, 0.) < TOL, (name, key, d.get(key))
    n0, n1 = sm['deleted'].split('/')
    assert n0 == n1, (name, sm['deleted'])
    return sm


@pytest.mark.parametrize('crit', ['hashin', 'puck'])
@pytest.mark.parametrize('mode', ['ft', 'fc'])
def test_fibre_modes_full_damage_and_immediate_deletion(mode, crit):
    r"""Fibre tension and compression, compiled against torch to 1e-12 (Hashin and Puck)

    The path reaches full fibre damage: the damage variable is 1, the element is deleted in both
    runs, and energy is dissipated."""
    sm = _check('%s/%s' % (mode, crit))
    k = 0 if mode == 'ft' else 1
    assert sm['dvmax'][k] == 1.
    assert sm['deleted'] == '1/1'
    assert sm['ALLDMD'][0] > 0.


@pytest.mark.parametrize('name, k, dmin, modes', [('mt/hashin', 2, 0.99, None), ('mc/hashin', 3, 0.99, None),
                                                  ('sh/hashin', 3, 0.8, None), ('mt/puck', 2, 0.99, [1]),
                                                  ('sh/puck', 3, 0.8, [2]), ('mc/puck', 3, 0.99, [3])])
def test_matrix_modes(name, k, dmin, modes):
    r"""Matrix tension, compression and shear, compiled against torch to 1e-12 (Hashin and Puck)

    The damage of the mode passes the given level without deletion, because matrix damage alone does
    not fail a point. The Puck cases reach the modes A, B and C."""
    sm = _check(name)
    assert sm['dvmax'][k] > dmin      # shear: d_mc 0.804 at the end of the path
    assert sm['deleted'] == '0/0'      # matrix damage alone does not fail a point
    if modes is not None:              # Puck IFF mode A, B or C reached
        assert sm['modes'] == modes


@pytest.mark.parametrize('name', ['ftv/hashin', 'shv/puck', 'mcv/hashin'])
def test_viscous_regularisation(name):
    r"""Compiled against torch to 1e-12 with viscous regularisation of the damage (`\eta` not zero)"""
    _check(name)


def test_infinite_fracture_energy_mode():
    r"""Matrix tension with an infinite fracture energy: no damage, compiled against torch to 1e-12

    The dissipated energies are round-off (3e-14 per ply point and 2e-15 per element), so they are
    compared in absolute terms, to 1e-13 and 1e-14."""
    # no dissipation: the dissipated energies (ply 'ed', element 'edis') are round-off only
    # (|torch| ~ 3e-14 and 2e-15), so they are checked in absolute terms; the softening mt case
    # dissipates ~1 mJ/mm^3 and ~0.06 mJ
    case, kw = check_plydamage.CASES['mt/hashin_gcinf']
    orig, raw = check_plydamage._Max.rel, {}

    def rel(self, floors):
        raw.update(self.d)
        return orig(self, floors)
    check_plydamage._Max.rel = rel
    try:
        d, k, _, sm = check_plydamage.run_pair(case, None, 'cpu', **kw)
    finally:
        check_plydamage._Max.rel = orig
    for key in KEYS:
        if key not in ('ed', 'edis'):
            assert d.get(key, 0.) < TOL, (key, d.get(key))
    assert raw['ed'] < 1e-13 and raw['edis'] < 1e-14, (raw['ed'], raw['edis'])
    assert sm['dvmax'][2] == 0. and sm['deleted'] == '0/0'


@pytest.mark.parametrize('name', ['ft/hashin_dmax', 'sh/hashin_tensor', 'sh/hashin_a1', 'fc/hashin_progressive',
                                  'ft/hashin_qeph', 'mc/puck_qeph'])
def test_options(name):
    r"""Options of the ply damage, compiled against torch to 1e-12

    Damage limit ``dmax`` (the point fails at 0.9 and the element is deleted), tensor shear strain,
    the ``hashin_a1`` criterion, progressive erosion, and the QEPH shell."""
    sm = _check(name)
    if name == 'ft/hashin_dmax':
        assert 0.9 <= sm['dvmax'][0] < 1. and sm['deleted'] == '1/1'   # failed at dmax, deleted
    if name == 'fc/hashin_progressive':
        assert sm['deleted'] == '1/1'


def _mat(crit=None, **kw):
    crit = crit or HashinCriterion(2200., 1200., 60., 150., 80.)
    return PlyDamage(135000., 9000., 0.3, 5000., 1.6e-9, crit, (12., 10., 0.6, 1.2), **kw)


def _blk(*mats):
    sec = LayeredSection([Ply(0.1, a, m) for a, m in zip((0., 90., 45., -45.), mats)])
    return Shell4([[0, 1, 2, 3]], 0.4, sec, N=sec.N)


def test_supported_and_refused_configurations():
    r"""Which laminates of :class:`PlyDamage` plies have a compiled version

    Supported: Hashin and Puck, viscosity, progressive erosion, mixed with orthotropic plies. Kept
    in torch: the angle search of Puck, ``p_pp_c`` of 0.25, subclasses of material or criterion, and
    five different ply materials."""
    puck = PuckCriterion(2200., 1200., 60., 150., 80.)
    m = _mat()
    assert fused_shell.supported(_blk(m, m, m, m))
    assert fused_shell.supported(_blk(_mat(puck), m, _mat(eta=1e-6, erosion='progressive'), m))
    orth = OrthotropicPlaneStress(135000., 9000., 0.3, 5000., 1.6e-9)
    assert fused_shell.supported(_blk(m, orth, m, orth))
    # the fracture-angle search of Puck stays in torch
    srch = PuckCriterion(2200., 1200., 60., 150., 80., method='search')
    assert not fused_shell.supported(_blk(_mat(srch), m, m, m))
    unc = PuckCriterion(2200., 1200., 60., 150., 80., p_pp_c=0.25)
    assert not fused_shell.supported(_blk(_mat(unc), m, m, m))

    # subclasses (of the material and of the criteria) stay in torch
    class MyDamage(PlyDamage):
        pass

    class MyHashin(HashinCriterion):
        pass
    assert not fused_shell.supported(_blk(MyDamage(135000., 9000., 0.3, 5000., 1.6e-9, HashinCriterion(
        2200., 1200., 60., 150., 80.), (12., 10., 0.6, 1.2)), m, m, m))
    assert not fused_shell.supported(_blk(_mat(MyHashin(2200., 1200., 60., 150., 80.)), m, m, m))
    # more than MAXPLY ply materials
    assert not fused_shell.supported(Shell4([[0, 1, 2, 3]], 0.5, LayeredSection(
        [Ply(0.1, 0., _mat()) for _ in range(5)]), N=5))


def test_ply_parameters_layout():
    r"""Positions of the ply settings in the parameter array passed to the compiled block

    Type, number of state variables, ``dmax``, criterion and option flags, fracture energies and
    viscosities, against the values given to the material."""
    p = fused_shell._ply_params(_mat(PuckCriterion(2200., 1200., 60., 150., 80.), eta=(1e-6, 0., 2e-6, 0.),
                                     shear='tensor', dmax=0.9))
    assert len(p) == fused_shell.NPLYPAR
    assert p[0] == 2 and p[1] == 27 and p[27] == 0.9
    assert p[38:41] == [1, 1, 1]
    assert p[58:62] == [12., 10., 0.6, 1.2] and p[62:66] == [1e-6, 0., 2e-6, 0.]


@pytest.mark.parametrize('name, k', [('mt/hashin_fm', 2), ('mc/puck_fm', 3)])
def test_matrix_failure_option(name, k):
    r"""``failure='fibre+matrix'``: full matrix damage fails the point and deletes the element

    Compiled against torch to 1e-12. The default keeps the element (``test_matrix_modes``)."""
    # failure = 'fibre+matrix': full matrix damage fails the point; the single element is
    # deleted (immediate erosion), torch and compiled equal; the default keeps it (test_matrix_modes)
    sm = _check(name)
    assert sm['dvmax'][k] == 1.
    assert sm['deleted'] == '1/1'


def test_matrix_failure_option_argument():
    r"""An unknown ``failure`` raises ``ValueError``; the default is ``'fibre'``"""
    with pytest.raises(ValueError):
        PlyDamage(1e5, 8e3, 0.3, 4.5e3, 1.5e-9, HashinCriterion(2000., 1200., 50., 200., 80.), (1., 1., 1., 1.),
                  failure='matrix')
    assert PlyDamage(1e5, 8e3, 0.3, 4.5e3, 1.5e-9, HashinCriterion(2000., 1200., 50., 200., 80.),
                     (1., 1., 1., 1.)).failure == 'fibre'
