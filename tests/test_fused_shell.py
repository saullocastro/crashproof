r"""Compiled shell blocks (:mod:`crashproof.explicit.fused_shell`) against the torch blocks.

The compiled CPU extension is built on first use (about a minute, cached in
``$FEX_BUILD_DIR/shell_cpu``). The full comparison over all shell verification cases is
``verif/crash/fused/check_cases.py``; here a few cases per option.
"""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'shell4'))

check_cases = pytest.importorskip('check_cases')
from crashproof.explicit import fused_shell  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ShellQEPH  # noqa: E402
from crashproof.explicit.model import CrashModel  # noqa: E402
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress  # noqa: E402

TOL = 1e-12
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA device')


@pytest.mark.parametrize('name', ['q_plate_impulse', 'q_bend_warp1', 'q_free_hourglass_warp', 'qal_strip',
                                  'plate_impulse', 'bend_warp4', 'al_plate_impulse_dist'])
def test_cases(name):
    d, k, _ = check_cases.run_pair(check_cases.CASES[name], 150)
    for key in ('u', 'w', 'rf', 'res', 'E', 'dt', 'sig', 'sv', 'thk', 'hg', 'off', 'act'):
        assert d[key] < TOL, (name, key, d[key])


@pytest.mark.parametrize('name', ['qal_plate_impulse+converged', 'qal_plate_impulse+iplas0', 'qal_plate_impulse+vp1',
                                  'al_plate_impulse+vp3', 'qal_plate_impulse+erosion', 'al_plate_impulse+erosion',
                                  'qal_plate_impulse+N1', 'al_plate_impulse+v4normal', 'al_plate_impulse+full'])
def test_variants(name):
    base, opts = check_cases._variants()[name]
    d, k, _ = check_cases.run_pair(check_cases.CASES[base], 150, opts=opts)
    for key in ('u', 'w', 'rf', 'res', 'E', 'dt', 'sig', 'sv', 'thk', 'hg', 'off', 'act'):
        assert d[key] < TOL, (name, key, d[key])
    if 'erosion' in name:
        assert d['deleted'] != '0/0' and d['deleted'].split('/')[0] == d['deleted'].split('/')[1]


def test_stable_dt_current_cache():
    # the time steps stored by forces equal a fresh evaluation on the same geometry
    c = check_cases.CASES['qal_plate_impulse_dist']
    for fused_cls in (fused_shell.FusedShellQEPH, fused_shell.FusedShell4):
        m, blk = check_cases.build(dict(c, ishell=24 if fused_cls is fused_shell.FusedShellQEPH else 1), True)
        s = CrashSolver(m)
        for _ in range(30):
            s.step()
        cached = blk.stable_dt_current(s).clone()
        blk._u_ref = None
        fresh = blk.stable_dt_current(s).clone()
        ref = (ShellQEPH if fused_cls is fused_shell.FusedShellQEPH else Shell4).stable_dt_current(blk, s)
        assert torch.allclose(cached, fresh, rtol=1e-14, atol=0)
        assert torch.allclose(fresh, ref, rtol=1e-13, atol=0)


def test_fuse_model_and_unsupported():
    c = check_cases.CASES['q_plate']
    m, blk = check_cases.build(c, False)
    assert fused_shell.fuse_model(m) == 1 and type(m.blocks[0]) is fused_shell.FusedShellQEPH

    class OtherMat(J2JohnsonCookPlaneStress):
        pass
    m2, blk2 = check_cases.build(c, False)
    mat = check_cases.material(check_cases.CASES['qal_plate_impulse'])
    blk2.material = OtherMat(mat.E, mat.nu, mat.rho, mat.h)
    assert fused_shell.fuse_model(m2) == 0 and type(m2.blocks[0]) is ShellQEPH
    with pytest.raises(NotImplementedError):
        fused_shell.fuse_model(m2, strict=True)


@pytest.mark.parametrize('name', ['q_free_hourglass_warp_wz+drill', 'free_hourglass_dist_wz+drill',
                                  'qal_plate_impulse+drill', 'bend_warp4+drill', 'al_plate_impulse+erosion+drill',
                                  'qal_plate_impulse+drill_init', 'al_plate_impulse+drill_init',
                                  'al_plate_impulse+drill_cur'])
def test_drilling(name):
    # the drilling penalty (Shell4.drilling) in the compiled blocks: QEPH (warped, projection)
    # and Shell4 with rotation rates about the normal, Ishell 4, erosion
    base, opts = check_cases._variants()[name]
    d, k, _ = check_cases.run_pair(check_cases.ALL[base], 150, opts=opts)
    for key in ('u', 'w', 'rf', 'res', 'E', 'dt', 'sig', 'sv', 'thk', 'hg', 'off', 'act', 'drl'):
        assert d[key] < TOL, (name, key, d[key])


@pytest.mark.parametrize('name', ['q_free_hourglass_dist_wz+zhu', 'q_free_hourglass_warp_wz+zhu',
                                  'q_free_hourglass_warp_wz+zhu_k1', 'qal_plate_impulse+zhu',
                                  'qal_plate_impulse+erosion+zhu', 'q_bend_warp1+zhu',
                                  'qal_plate_impulse+zhu_radioss', 'q_free_hourglass_dist_wz+zhu_radioss'])
def test_drilling_zhu(name):
    # the drilling rotations of Zhu and Zacharia (ShellQEPH drilling_model='zhu') in the
    # compiled block: distorted and warped elements (projection), plasticity, erosion
    base, opts = check_cases._variants()[name]
    d, k, _ = check_cases.run_pair(check_cases.ALL[base], 150, opts=opts)
    for key in ('u', 'w', 'rf', 'res', 'E', 'dt', 'sig', 'sv', 'thk', 'hg', 'off', 'act', 'hgd'):
        assert d[key] < 1e-13, (name, key, d[key])


FLD = ['qal_plate_impulse+fld', 'al_plate_impulse+fld', 'qal_plate_impulse+fld_all', 'al_plate_impulse+fld_all',
       'qal_plate_impulse+fld_mid2', 'al_plate_impulse+fld_mid2', 'qal_plate_impulse+fld_count',
       'al_plate_impulse+fld_count', 'qal_plate_impulse+fld+vp2', 'al_plate_impulse+fld+drill']


def _fld(name, device='cpu', tol=TOL):
    base, opts = check_cases._variants()[name]
    m, blk = check_cases.build(check_cases.ALL[base], True, opts)
    assert fused_shell.why_not(blk) == ''
    d, k, _ = check_cases.run_pair(check_cases.ALL[base], 150, device=device, opts=opts)
    for key in ('u', 'w', 'rf', 'res', 'E', 'dt', 'sig', 'sv', 'thk', 'hg', 'off', 'act'):
        assert d[key] < tol, (name, key, d[key])
    n0, n1 = d['deleted'].split('/')
    assert n0 == n1, (name, d['deleted'])
    return int(n0)


@pytest.mark.parametrize('name', FLD)
def test_fld(name):
    # FailureMaterial with FLDFailure criteria (shell criterion) on J2 points in the compiled
    # blocks: Ifail_sh 1/2/3, the count rule, two criteria, charlen_current, rate term, drilling;
    # the elements are deleted at the same increments (state, erosion factors and flags)
    nd = _fld(name)
    print(name, 'deleted', nd)
    if name.endswith('+fld'):
        assert nd > 0, (name, 'no element reached the forming limit')


@cuda
@pytest.mark.parametrize('name', ['qal_plate_impulse+fld', 'al_plate_impulse+fld_mid2', 'al_plate_impulse+fld_count'])
def test_fld_cuda(name):
    _fld(name, 'cuda', 1e-11)


def test_fld_reasons():
    from crashproof.explicit.failure import FailureMaterial, FLDFailure, JohnsonCookFailure
    c = check_cases.CASES['qal_plate_impulse']
    jc = check_cases.material(c)
    flc = check_cases.FLC
    cases = [(FailureMaterial(jc, [FLDFailure(flc)], npts=5), ''),
             (FailureMaterial(jc, [JohnsonCookFailure(0.1, 0.2, -1.5, 0.)], npts=5),
              'FailureMaterial with criterion JohnsonCookFailure on a shell has no compiled version'),
             (FailureMaterial(jc, [FLDFailure(flc)] * 5, npts=5), 'FailureMaterial with 5 FLD criteria'),
             (FailureMaterial(jc, [FLDFailure(flc)], npts=3), 'FailureMaterial with npts = 3 on a shell of 5')]
    for mat, why in cases:
        m, blk = check_cases.build(c, False, dict(mat=mat))
        r = fused_shell.why_not(blk)
        assert (r == '') if why == '' else r.startswith(why), (why, r)
        assert fused_shell.supported(blk) == (why == '')
    # the solid path keeps its reason
    from crashproof.explicit import fused_solid
    assert 'shell criterion' in fused_solid._criterion_reason(None, FLDFailure(flc))
