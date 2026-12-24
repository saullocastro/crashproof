r"""Compiled shell blocks with layered composite sections against the torch blocks.

:class:`~crashproof.explicit.composite.LayeredSection` of
:class:`~crashproof.explicit.composite.OrthotropicPlaneStress` and
:class:`~crashproof.explicit.composite.TsaiWuCompSh` plies in the compiled
:class:`~crashproof.explicit.fused_shell.FusedShell4` / ``FusedShellQEPH``: histories and end
states equal to the torch blocks to round-off on single elements and small plates
(``verif/crash/fused/check_composite.py`` runs all its cases; here a selection that covers the
options and reaches damage, plastic-work failure and erosion).
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'shell4'))

check_composite = pytest.importorskip('check_composite')
check_cases = check_composite.check_cases
from crashproof.explicit import fused_shell  # noqa: E402
from crashproof.explicit.composite import LayeredSection, OrthotropicPlaneStress, Ply  # noqa: E402
from crashproof.explicit.shell4 import ShellQEPH  # noqa: E402

TOL = 1e-12
KEYS = check_composite.KEYS


def _check(name):
    base, sname, opts = check_composite.CASES[name]
    d, k, _ = check_composite._run_pair(check_cases.ALL[base], 400, 'cpu', dict(opts), sname)
    for key in KEYS:
        assert d.get(key, 0.) < TOL, (name, key, d.get(key))
    assert d['nfused'].startswith('Fused')
    return d


@pytest.mark.parametrize('name', ['qal_membrane/ortho', 'al_membrane/ortho_gauss', 'qal_twist/ortho',
                                  'q_bend_warp1/ortho', 'bend_warp4/ortho_gauss', 'al_plate_impulse/ortho',
                                  'q_free_hourglass_warp_wz/ortho+drill', 'q_free_hourglass_warp_wz/ortho+zhu'])
def test_orthotropic(name):
    r"""Compiled shells with orthotropic plies equal the torch blocks over 400 increments.

    Histories and end states of :data:`KEYS` agree to 1e-12 relative (round-off), for membrane,
    twist, warped bending, impulse and hourglass cases, also with a drilling stiffness."""
    _check(name)


@pytest.mark.parametrize('name', ['qal_membrane/tw', 'al_membrane/tw_n03', 'qal_twist/tw_n1', 'qal_plate_impulse/tw',
                                  'al_plate_impulse/tw', 'qal_strip/tw', 'qal_plate_impulse/tw_rate',
                                  'al_plate_impulse/tw_ratefc', 'qal_plate_impulse/tw+zhu',
                                  'al_plate_impulse/tw+drill', 'al_plate_impulse/tw+ishell4'])
def test_tsai_wu(name):
    r"""Compiled shells with Tsai-Wu plies equal the torch blocks to 1e-12 relative over 400
    increments.

    The cases include rate effects, drilling and ``ishell = 4``; in each one a ply is damaged or
    reaches the yield surface (Tsai-Wu index 1)."""
    d = _check(name)
    assert max(d['ply'][:2]) > 0. or d['ply'][3] >= 1.      # damage or yield reached


@pytest.mark.parametrize('name', ['qal_membrane/tw_wp', 'al_membrane/tw_wpneg', 'qal_plate_impulse/tw_ioff1',
                                  'qal_membrane/tw_ioff2', 'al_membrane/tw_ioff3', 'qal_plate_impulse/tw_ioff4',
                                  'al_plate_impulse/tw_ioff5', 'qal_plate_impulse/tw_ioffm6',
                                  'qal_plate_impulse/sandw', 'al_plate_impulse/sandw_count', 'qal_membrane/two_tw'])
def test_failure_and_erosion(name):
    r"""Compiled and torch shells agree with plastic-work failure and every ``Ioff`` deletion rule.

    Histories and end states agree to 1e-12 relative and the number of deleted elements is equal."""
    d = _check(name)
    n0, n1 = d['deleted'].split('/')
    assert n0 == n1


def test_some_erosion_is_reached():
    r"""Two of the failure cases really delete elements, so that the deletion rules are exercised.
    """
    # the deletion rules are exercised: at least these cases delete elements
    for name in ('qal_membrane/tw_wp', 'qal_plate_impulse/sandw'):
        d = _check(name)
        assert int(d['deleted'].split('/')[0]) > 0, name


def test_supported_layered():
    r"""``fuse_model`` compiles a supported layered section and leaves the others as torch blocks.

    Not compiled: a ply material class without a compiled version, and more than ``MAXN`` points
    (``NotImplementedError`` with ``strict``)."""
    c = check_cases.CASES['qal_plate_impulse']
    m, blk = check_cases.build(c, False, dict(mat=check_composite._sec('sandw')))
    assert fused_shell.supported(blk) and fused_shell.fuse_model(m) == 1
    # a ply material without a compiled version stays in torch
    class OtherPly(OrthotropicPlaneStress):
        pass
    sec = LayeredSection([Ply(1., 0., check_composite.ortho()),
                          Ply(1., 90., OtherPly(40000., 10000., 0.3, 4000., 1.6e-3))])
    m2, blk2 = check_cases.build(c, False, dict(mat=sec))
    assert not fused_shell.supported(blk2) and fused_shell.fuse_model(m2) == 0 and type(m2.blocks[0]) is ShellQEPH
    # more points than the compiled block holds
    big = LayeredSection([Ply(1., 0., check_composite.ortho())] * (fused_shell.MAXN + 1))
    m3, blk3 = check_cases.build(c, False, dict(mat=big))
    assert not fused_shell.supported(blk3)
    with pytest.raises(NotImplementedError):
        fused_shell.fuse_model(m3, strict=True)



def test_immediate_erosion_is_compiled():
    r"""A layered section whose plies ask for immediate removal (ply_damage) is fused: the
    compiled block implements it (lay_imm; tests/test_fused_plydamage.py)."""
    from crashproof.explicit.composite import LayeredSection, OrthotropicPlaneStress
    from crashproof.explicit.fused_shell import _layered_supported
    m = OrthotropicPlaneStress.__new__(OrthotropicPlaneStress)
    sec = LayeredSection.__new__(LayeredSection)
    sec._groups = [(m, None)]
    sec.N, sec.nsv, sec.charlen_source = 4, 0, 'area'
    assert sec.erosion == 'progressive' and _layered_supported(sec)
    m.erosion = 'immediate'
    assert sec.erosion == 'immediate' and _layered_supported(sec)
