r"""Compiled shell blocks with :class:`~crashproof.explicit.composite.CCF3DPlaneStress` plies against
the torch blocks (``verif/crash/fused/check_ccf3d.py``).

- single elements of ``verif/crash/composite_damage/hashin_abaqus`` with a ccf3d ply, loaded in
  each mode (fibre tension and kinking, matrix tension, compression with the fracture-plane
  search, shear) to full damage, with viscosity, ``dmax``, the crack-band length of the PROPS and
  the QEPH element: histories and block states equal to round-off, the same deletions;
- shell cases of ``verif/crash/shell4`` with ccf3d sections (deletion rules, a sandwich with an
  orthotropic core, two ccf3d materials, the four compiled ply kinds in one section);
- the two state variables that plane stress leaves to the sign of a round-off quantity (7, d3;
  16, the fracture-plane angle) are not compared (``check_ccf3d.TIES``);
- the ply materials live in a device buffer of the block: the settings vector, the fallback
  reasons of the configurations that stay in torch;
- CUDA (skipped without a GPU): a few of the cases on the device.
"""
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))

check_ccf3d = pytest.importorskip('check_ccf3d')
from crashproof.explicit import fused_shell  # noqa: E402
from crashproof.explicit.composite import CCF3DPlaneStress, LayeredSection, Ply  # noqa: E402

TOL = 1e-12
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA device')


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _single(name, device='cpu', tol=TOL):
    case, kw = check_ccf3d.CASES[name]
    d, k, _, sm = check_ccf3d.run_pair(case, None, device, **kw)
    for key in check_ccf3d.KEYS:
        assert d.get(key, 0.) < tol, (name, key, d.get(key))
    n0, n1 = sm['deleted'].split('/')
    assert n0 == n1, (name, sm['deleted'])
    return sm


@pytest.mark.parametrize('name', ['ft', 'fc'])
def test_fibre_modes_to_deletion(name):
    r"""Compiled against torch shell in fibre tension and compression, one element to deletion:
    histories and block states agree to 1e-12 (round-off), d1 exceeds 0.99, both delete the element
    and energy is dissipated."""
    sm = _single(name)
    assert sm['dmax'][0] > 0.99          # d1 to the fibre failure, point and element deleted
    assert sm['deleted'] == '1/1'
    assert sm['Edis'][0] > 0.          # dissipated energy (ALLPD, see check_ccf3d.run_pair)


@pytest.mark.parametrize('name', ['mt', 'mc', 'sh'])
def test_matrix_modes(name):
    r"""Compiled against torch shell in matrix tension, matrix compression and shear, one element:
    histories and block states agree to 1e-12 (round-off), d2 or d6 exceeds 0.9 and energy is
    dissipated."""
    sm = _single(name)
    assert max(sm['dmax'][1], sm['dmax'][2]) > 0.9
    assert sm['Edis'][0] > 0.          # dissipated energy (ALLPD, see check_ccf3d.run_pair)


@pytest.mark.parametrize('name', ['ft_eta', 'mc_eta', 'ft_dmax', 'sh_l', 'ft_qeph', 'mc_qeph'])
def test_options(name):
    r"""Compiled against torch shell with viscosity, ``dmax`` 0.9, a crack-band length in the PROPS
    and the QEPH element: agreement to 1e-12 (round-off) and the same deletions.

    With ``dmax`` 0.9 the damage d1 stops at 0.9 and no element is deleted."""
    sm = _single(name)
    if name == 'ft_dmax':                # d1 <= 0.9: no fibre failure, no deletion
        assert sm['dmax'][0] == pytest.approx(0.9) and sm['deleted'] == '0/0'


@pytest.mark.parametrize('name', ['qal_membrane/ccf_count', 'al_plate_impulse/ccf_two', 'qal_plate_impulse/ccf_sandw',
                                  'qal_twist/ccf_eta', 'al_membrane/ccf_l', 'qal_plate_impulse/ccf_mix4',
                                  'al_plate_impulse/ccf_mix4', 'qal_plate_impulse/ccf+zhu'])
def test_shell_cases(name):
    r"""Compiled against torch shell in the plate, membrane and twist cases with ccf3d sections:
    over 400 increments the motion, forces, energies and states agree to 1e-12 (round-off), and
    the same number of elements is deleted."""
    d, k, _ = check_ccf3d.run_shell(name, 400, 'cpu')
    assert d['nfused'].startswith('Fused')
    for key in check_composite_keys():
        assert d.get(key, 0.) < TOL, (name, key, d.get(key))
    n0, n1 = d['deleted'].split('/')
    assert n0 == n1


def check_composite_keys():
    import check_composite
    return check_composite.KEYS


def test_settings_and_buffer():
    r"""Settings that the compiled shell gets from a ccf3d section: length of the vector, ply type 3
    with 31 state variables, and the 23 PROPS from entry 67 on. The block is reported as
    supported."""
    case, kw = check_ccf3d.CASES['ft']
    m, B = check_ccf3d.build(case, False, **kw)
    p = fused_shell._layered_params(B[0].material)
    assert len(p) == 8 + fused_shell.MAXN + fused_shell.MAXPLY * fused_shell.NPLYPAR
    q = fused_shell._ply_params(B[0].material._groups[0][0])
    assert q[0] == 3 and q[1] == 31 and q[67:] == [float(v) for v in B[0].material._groups[0][0].props]
    assert fused_shell.supported(B[0]) and fused_shell.why_not(B[0]) == ''


def test_fallback_reasons():
    r"""Sections that stay in torch: a subclass of the ccf3d ply and more than ``MAXPLY`` ply
    materials.

    ``why_not`` states the reason, ``fuse_model`` compiles nothing and reports it, and with
    ``strict=True`` it raises ``NotImplementedError``."""
    c = check_ccf3d.PROPS_T

    class MyCCF(CCF3DPlaneStress):
        pass
    import check_cases
    base = check_cases.ALL['qal_plate_impulse']
    sec = LayeredSection([Ply(1., a, MyCCF(c, 1.6e-3)) for a in (0., 90.)])
    m, blk = check_cases.build(base, False, dict(mat=sec))
    assert not fused_shell.supported(blk)
    assert 'MyCCF' in fused_shell.why_not(blk) and 'subclass' in fused_shell.why_not(blk)
    rep = []
    assert fused_shell.fuse_model(m, report=rep, solids=False) == 0
    assert rep and 'MyCCF' in rep[0][2]
    with pytest.raises(NotImplementedError, match='MyCCF'):
        fused_shell.fuse_model(m, strict=True, solids=False)
    # five ply materials: more than MAXPLY
    mats = [CCF3DPlaneStress(c, 1.6e-3) for _ in range(fused_shell.MAXPLY + 1)]
    sec5 = LayeredSection([Ply(1., 0., x) for x in mats])
    m5, blk5 = check_cases.build(base, False, dict(mat=sec5))
    assert 'ply materials' in fused_shell.why_not(blk5)


@cuda
@pytest.mark.parametrize('name', ['ft', 'mc', 'sh_l', 'mc_qeph'])
def test_cuda_single(name):
    r"""Compiled against torch shell on CUDA, one element in fibre tension, matrix compression and
    shear: histories and block states agree to 1e-11, with the same deletions."""
    _single(name, 'cuda', 1e-11)


@cuda
@pytest.mark.parametrize('name', ['qal_plate_impulse/ccf_sandw', 'al_plate_impulse/ccf_mix4'])
def test_cuda_shell_cases(name):
    r"""Compiled against torch shell on CUDA for a sandwich and a section with the four compiled ply
    kinds: motion, forces, energies and states agree to 1e-11 over 400 increments."""
    d, k, _ = check_ccf3d.run_shell(name, 400, 'cuda')
    for key in check_composite_keys():
        assert d.get(key, 0.) < 1e-11, (name, key, d.get(key))
