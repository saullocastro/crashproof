r"""Compiled plane-stress materials and failure criteria (general instance of the shell kernel) against torch.

The cases are those of ``verif/crash/fused/check_shell_fail.py``: a patch of 4 x 4 distorted shells pulled
until elements are deleted, ShellQEPH (``q_``) and Shell4 (``b_``), with the tabulated and the thermal J2
materials and a FailureMaterial with every criterion, alone and several together. The CPU extension is built
on first use; the CUDA tests are skipped without a GPU.
"""
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))

csf = pytest.importorskip('check_shell_fail')
from crashproof.explicit import fused_shell, fused_solid  # noqa: E402
from crashproof.explicit.ductile import ductile_material  # noqa: E402
from crashproof.explicit.failure import FailureMaterial, FLDFailure, JohnsonCookFailure  # noqa: E402
from crashproof.explicit.tabulated import TabulatedJ2PlaneStress  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
TOL = 1e-10        # over the run: the round-off grows with the softening of the patch
# q_ftab3_band: stresses and states of already deleted elements are not reproducible: torch against torch with the
# velocities perturbed by 1e-15 separates by up to 5e-4 there, and stays at 1e-15 in the live elements, the
# displacements and the hourglass stresses. Only the live elements (sig_live, sv_live) are compared.
LIVE_ONLY = ('q_ftab3_band',)
NODEL = ('tab1', 'tab1_ip0', 'tab3', 'tab3_log_or', 'tab3_vp1', 'tab3_ip0', 'th', 'th_ip0', 'duc_keep')


def _check(name, n=300, device='cpu', tol=TOL):
    d, k, _ = csf.run_pair(name, n, device)
    skip = ('sig', 'sv') if name in LIVE_ONLY else ()
    bad = {kk: v for kk, v in d.items() if not isinstance(v, str) and v > tol and kk not in skip}
    assert not bad, (name, bad)
    n0, n1 = (int(x) for x in d['deleted'].split('/'))
    assert n0 == n1, (name, d['deleted'])
    return n0


@pytest.mark.parametrize('name', sorted(csf.CASES))
def test_shell_fail(name):
    r"""Compiled shells against torch over 300 increments, for every material and failure criterion.

    States, forces, energies and time steps agree to 1e-10 relative (the round-off grows with the
    softening of the patch) and the same number of elements is deleted. Every case outside
    ``NODEL`` must delete at least one element."""
    # states (with the damage dissipation), forces, energies, time steps and deleted elements over the run
    nd = _check(name)
    if name[2:] not in NODEL:
        assert nd > 0, (name, 'no element deleted')


@pytest.mark.parametrize('name', ['q_tab3', 'b_tab_tens_or', 'q_th', 'q_fjc', 'b_ftab3', 'q_fbq', 'b_fcl_neg', 'q_duc_two',
                                  'b_duc_mult', 'q_fmulti', 'b_fmulti_th'])
def test_one_increment(name):
    r"""One increment of the compiled block against the torch block from the same state, every 50
    increments of a torch run: forces and states to 1e-12 relative (round-off)."""
    # one increment from the same state, every 50 increments of a torch run
    (w, _), k = csf.one_increment(name, 300)
    assert k >= 100 and w and max(w.values()) < 1e-12, (name, w)


def _block(mat, n=5):
    return csf.cc.build(csf.BASE['q'], False, dict(mat=mat, N=n))[1]


def test_reasons():
    r"""``why_not`` is empty for every material of the cases and names the reason for models that
    cannot be compiled.

    The reasons are a wrong number of points, too many criteria, two ductile criteria, a missing
    temperature, an unknown attribute and a subclass of a material."""
    why = fused_shell.why_not
    jc, crit = csf.jc(), JohnsonCookFailure(0.1)
    for m in csf.MATS.values():
        assert why(_block(m())) == ''
    assert 'npts = 3' in why(_block(FailureMaterial(jc, [crit], npts=3)))
    assert '7 criteria' in why(_block(csf.fm(jc, [crit] * 7)))
    assert 'more than one DuctileDamage' in why(_block(csf.fm(jc, [csf._duc(), csf._duc()])))
    assert 'without a temperature' in why(_block(csf.fm(jc, [JohnsonCookFailure(0.05, d5=1., t_melt=900.)])))
    odd = JohnsonCookFailure(0.05)
    odd.new_option = 1
    assert 'new_option' in why(_block(csf.fm(jc, [odd])))
    mat = csf.tab()
    mat.new_option = 1
    b = _block(mat)
    assert 'new_option' in why(b) and not fused_shell.supported(b)

    class Sub(TabulatedJ2PlaneStress):
        pass
    sub = Sub(csf.E, csf.NU, csf.RHO, csf.tab().h)
    assert 'Sub' in why(_block(sub)) and 'Sub' in why(_block(csf.fm(sub, [crit])))


def test_instances():
    r"""Choice between the FLD instance and the general instance of the shell kernel, and the layout
    of the settings vector and table of a case with six criteria (exact)."""
    # the FLD instance is kept for what it reproduces; immediate removal, another length, other
    # criteria or materials take the general instance (settings vector: flags of the two instances)
    f = len(csf.CASES) and fused_shell._general
    fld = FLDFailure(csf.FLC)
    assert not f(csf.jc()) and not f(csf.fm(csf.jc(), [fld]))
    assert f(ductile_material(csf.jc(), [fld], npts=5)) and f(csf.fm(csf.jc(), [fld, JohnsonCookFailure(0.1)]))
    assert f(csf.tab()) and f(csf.jcth()) and f(csf.fm(csf.jc(), [fld] * 5))
    mat = csf.MATS['fmulti']()
    tab, extra = fused_solid._tab_buffer(mat, torch.device('cpu'))
    p = fused_shell._general_params(mat, extra)
    k = len(p) - fused_solid.NFAILX - 1 - fused_shell.NANMAT      # the anisotropic yield comes last
    assert not any(p[-1 - fused_shell.NANMAT:])
    assert p[k:k + 3] == [6., 1., 1.] and [p[k + 3 + 4 * j] for j in range(6)] == [0., 1., 2., 3., 4., 5.]
    o = int(p[k + 3 + 4 * 5 + 3])       # the FLD criterion: Ifail_sh, number of points, abscissae
    assert tab[o:o + 7].tolist() == [2., 5.] + list(csf.FLC[0])


def test_fld_immediate_removal():
    r"""With immediate erosion and FLD criteria only, the compiled shell is removed at once: its
    factor ``off`` is 0 or 1 in every increment, never between."""
    # erosion = 'immediate' of ductile_material: the element is removed at once also with FLD criteria
    # only (the FLD instance removed it progressively)
    m, b = csf.cc.build(csf.BASE['q'], True, dict(mat=csf.MATS['fld_imm']()))
    s = csf.CrashSolver(m)
    while bool(b.active.all()) and s.t < m.T:
        s.step()
        assert set(b.off.tolist()) <= {0., 1.}
    assert not bool(b.active.all())


def _elem_samp(fused):
    from crashproof.explicit.from_radioss import model_from_radioss
    d = os.path.join(ROOT, 'verif', 'crash', 'failure', 'runs', 'elem_samp')
    m = model_from_radioss(*(os.path.join(d, '1ELEM_SAMP_000%d.rad' % k) for k in (0, 1)), strict=False)
    if fused:
        assert fused_shell.fuse_model(m, strict=True) == len(m.blocks)
    return m


def test_openradioss_deck():
    r"""The OpenRadioss QA model ELEM_SAMP (/FAIL/TAB) read from its deck: compiled run against
    torch.

    Both elements fail in the same increments as in torch. Displacements agree to 1e-10 of the
    largest one, energies to 1e-10 relative."""
    # OpenRadioss QA test RUPTURE/FAIL_TAB/ELEM_SAMP as read from its deck (/MAT/PLAS_TAB with four rate
    # curves, /FAIL/TAB): every block compiles, both elements fail at the increments of the torch run
    out = []
    for fused in (False, True):
        m = _elem_samp(fused)
        s = csf.CrashSolver(m)
        fail, U = {}, []
        while s.t < m.T * (1 - 1e-12):
            s.step()
            U.append(s.u.clone())
            off = torch.cat([b.off for b in m.blocks])
            for e in torch.nonzero(off < 1.).reshape(-1).tolist():
                fail.setdefault(e, s.inc)
        out.append((fail, torch.stack(U), [float(s.E[k]) for k in ('ALLIE', 'ALLWK', 'ALLKE')]))
    (f0, u0, e0), (f1, u1, e1) = out
    assert len(f0) == 2 and f0 == f1
    assert float((u1 - u0).abs().max()) < 1e-10 * float(u0.abs().max())
    assert e1 == pytest.approx(e0, rel=1e-10)


@cuda
@pytest.mark.parametrize('name', ['q_tab3', 'b_tab_tens', 'q_th', 'q_fjc_th', 'q_ftab3', 'b_ftab3_band', 'q_fbq', 'b_fcl_neg',
                                  'q_duc_two', 'b_duc_mult', 'q_fmulti', 'b_fmulti', 'q_fmulti_th', 'q_fld_imm'])
def test_shell_fail_cuda(name):
    r"""Compiled shells on the GPU against torch over 300 increments, with deterministic sums: 1e-9
    relative and the same number of deleted elements."""
    from crashproof.explicit.determinism import set_deterministic
    prev = set_deterministic(True)
    try:
        _check(name, 300, 'cuda', tol=1e-9)
    finally:
        set_deterministic(prev)
