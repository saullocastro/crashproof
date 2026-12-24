r"""Compiled foams and honeycombs of the solid blocks against torch.

The cases are those of ``verif/crash/fused/check_foam.py``: a distorted Hex8R / Hex8RAxes pressed to about
60 %, sheared and released, and blocks of Hex8R, Hex8RAxes and Tet4, with every unloading rule of
TabulatedFoam and the curve, axes and failure options of Honeycomb. The CPU extension is built on first use;
the CUDA tests are skipped without a GPU.
"""
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))

cf = pytest.importorskip('check_foam')
from crashproof.explicit import fused_shell, fused_solid  # noqa: E402
from crashproof.explicit.foam import CurveTable, TabulatedFoam  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
TOL = 1e-10
FAIL = ('h_cfail', 'x_cfail', 'box_cfail', 't_cfail')


@pytest.fixture(autouse=True)
def _double():
    torch.set_default_dtype(torch.float64)


def _check(name, n, device='cpu', tol=TOL):
    d, k, _ = cf.cs.run_pair(cf.CASES[name], n, device)
    bad = {kk: v for kk, v in d.items() if not isinstance(v, str) and v > tol}
    assert not bad, (name, bad)
    n0, n1 = (int(x) for x in d['deleted'].split('/'))
    assert n0 == n1 and k > 50, (name, d['deleted'], k)
    return n0


@pytest.mark.parametrize('name', sorted(cf.CASES))
def test_foam(name):
    r"""Compiled foams and honeycombs against the torch blocks over a whole run on the CPU.

    All compared quantities agree to ``TOL`` (relative, round-off accumulated over the run), and the
    same number of elements is deleted. Elements are deleted in the cases of ``FAIL`` and in no other,
    so the failure strains are exercised where they are given and nowhere else."""
    nd = _check(name, 1500)
    assert (nd > 0) == (name in FAIL), (name, nd)


@pytest.mark.parametrize('name', ['h_f0rate', 'h_f2u', 'h_f4log', 'x_cproj', 'x_cfail', 'box_f0', 't_f4', 't_c12'])
def test_one_increment(name):
    r"""One compiled increment from the same state as the torch block, at every 20th state of a run.

    The difference has no history here: it is the round-off of one increment, below 1e-12 (relative)."""
    w, k = cf.cs.one_increment(cf.CASES[name], 1500, every=20)
    assert k > 50
    assert max(v for kk, v in w.items() if not kk.startswith('sens_')) < 1e-12, (name, w)


def test_fuse_and_reasons():
    r"""The honeycomb block with bound axes is switched, and unknown variants are refused with a reason.

    ``fuse_model`` makes a FusedHex8RAxes that is still a Hex8RAxes. ``why_not`` names an attribute that
    the compiled path does not know, a subclass of the curve table and a subclass of the material."""
    m = cf.CASES['x_c00'](False)
    assert fused_shell.fuse_model(m, strict=True) == 1
    assert type(m.blocks[0]) is fused_solid.FusedHex8RAxes and isinstance(m.blocks[0], cf.Hex8RAxes)
    why = fused_solid.why_not
    b = cf.CASES['h_f4'](False).blocks[0]
    b.material.new_option = 1
    assert 'new_option' in why(b)

    class Curve(CurveTable):
        pass
    b = cf.CASES['h_f4'](False).blocks[0]
    b.material.load.__class__ = Curve
    assert 'Curve' in why(b)

    class Sub(TabulatedFoam):
        pass
    b = cf.CASES['h_f4'](False).blocks[0]
    b.material.__class__ = Sub
    assert 'Sub' in why(b)


@cuda
@pytest.mark.parametrize('name', ['h_f0rate', 'h_f1u', 'h_f2u', 'h_f4log', 'x_cproj', 'x_cfail', 'box_f0', 'box_cglob',
                                  't_f4', 't_cfail'])
def test_foam_cuda(name):
    r"""Compiled foams and honeycombs on CUDA against the torch blocks, deterministic sums.

    As :func:`test_foam`; the tolerance is 1e-9 because the device evaluates the elementary functions
    with other roundings."""
    from crashproof.explicit.determinism import set_deterministic
    prev = set_deterministic(True)
    try:
        _check(name, 1500, 'cuda', tol=1e-9)
    finally:
        set_deterministic(prev)
