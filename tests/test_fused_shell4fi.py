r"""Compiled fully integrated shell (``FusedShell4FI``) against the torch block :class:`Shell4FI`.

The cases are those of ``verif/crash/fused/check_shell4fi.py``: the pulled patch with every material and option that
the block compiles, and a square tube crushed between its ends. The CPU extension is built on first use; the CUDA
tests are skipped without a GPU.
"""
import copy
import os
import sys
import types

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))

c4 = pytest.importorskip('check_shell4fi')
from crashproof.explicit import fused_shell as fsh  # noqa: E402
from crashproof.explicit.composite import LayeredSection, OrthotropicPlaneStress, Ply  # noqa: E402
from crashproof.explicit.plane_stress import (ElasticPlaneStress, J2JohnsonCookPlaneStress,  # noqa: E402
                                              JohnsonCookHardening)
from crashproof.explicit.restart import load_restart, save_restart  # noqa: E402
from crashproof.explicit.shell4fi import Shell4FI  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
TOL = 1e-10
DELETE = ('f_jc', 'f_fjc', 'f_fld_imm', 'f_duc_two', 'f_tab_tens', 'f_fmulti_th')   # elements fail in these runs
STATE = ('sig', 'sv', 'tau', 'thk', 'off', 'Ng', 'Mg', 'Qg', '_Nel', '_Mel', 'Nres', 'Mres', 'Qres', 'eint', 'edis',
         'edamp', 'taud', 'edrill')


def _check(name, n, device='cpu', tol=TOL):
    d, k, _, (n0, n1) = c4.run_pair(name, n, device)
    bad = {q: v for q, v in d.items() if v > tol}
    assert not bad, (name, bad)
    assert n0 == n1 and k > 50, (name, n0, n1, k)
    return n0


@pytest.mark.parametrize('name', sorted(set(c4.CASES) - set(DELETE)))
def test_against_torch(name):
    r"""Every material and option over 120 increments on the CPU: all histories and states to 1e-10 (relative)"""
    _check(name, 120)


@pytest.mark.parametrize('name', DELETE)
def test_elements_are_deleted(name):
    r"""The same over a run in which elements fail, by each kind of deletion: the same ones in both versions"""
    assert _check(name, 300) > 0


# ------------------------------------------------------------------------------------------------------------------
def jc(**kw):
    return J2JohnsonCookPlaneStress(71., .33, 2.8e-6, JohnsonCookHardening(
        **dict(dict(a=.35, b=.3, n=.4, c=.015, eps_dot0=1e-3), **kw)))


def warped(ne, seed=0, amp=5.):
    r"""Strip of ``ne`` distorted, warped elements with random velocities; the interface of the solver that a block uses"""
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.arange(ne + 1) * 10., np.arange(2) * 9., indexing='ij')
    X = np.stack((x, y, 0. * x), 2).reshape(-1, 3) + rng.uniform(-1., 1., (2 * ne + 2, 3))
    a = 2 * np.arange(ne)
    T = torch.as_tensor
    s = types.SimpleNamespace(dev=torch.device('cpu'), dtype=torch.float64, nn=len(X), X0=T(X), u=T(np.zeros_like(X)))
    s.v, s.w = T(amp * rng.standard_normal(X.shape)), T(.1 * amp * rng.standard_normal(X.shape))
    s.fint, s.mint = torch.zeros_like(s.X0), torch.zeros_like(s.X0)
    return s, np.stack((a, a + 2, a + 3, a + 1), 1)


def block(s, conn, material=None, fused=True, **kw):
    b = Shell4FI(conn, 1.6, material or jc(), **dict(dict(N=5, ithick=True), **kw))
    if fused:
        assert fsh.fuse_model(types.SimpleNamespace(blocks=[b]), strict=True) == 1
    b.setup(s)
    return b


def advance(s, b, n=15, dt=1e-3):
    for _ in range(n):
        s.u = s.u + dt * s.v
        s.fint.zero_(), s.mint.zero_()
        b.forces(s, dt)


def rel(a, b):
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-300)) if a.numel() else 0.


@pytest.mark.parametrize('ne', [1, 2, 3, 7, 8, 9, 21])
def test_same_bits_for_every_instruction_set_and_thread_count(ne):
    r"""Blocks shorter and longer than the vector registers: equal bits with every instruction set of the processor and
    1 to 4 threads, and round-off against torch"""
    ref, n0 = None, torch.get_num_threads()
    try:
        for isa in ('base', 'avx2', 'avx512'):
            for nt in (1, 3, 4):
                torch.set_num_threads(nt)
                s, conn = warped(ne)
                b = block(s, conn)
                try:
                    b.isa = isa
                except RuntimeError:
                    continue                                     # not on this processor
                assert b.isa == isa
                advance(s, b)
                out = [getattr(b, k).clone() for k in STATE] + [s.fint, s.mint, b.stable_dt_current(s).clone()]
                ref = ref or out
                assert all(torch.equal(x, y) for x, y in zip(out, ref)), (isa, nt)
    finally:
        torch.set_num_threads(n0)
    s, conn = warped(ne)
    t = block(s, conn, fused=False)
    advance(s, t)
    assert float(t.sv[..., 0].max()) > 1e-3
    for x, y in zip(ref, [getattr(t, k) for k in STATE] + [s.fint, s.mint, t.stable_dt_current(s)]):
        assert rel(x, y) < 1e-12


@pytest.mark.parametrize('name', ['f_jc', 'f_jc_or', 'f_jc_ip0', 'f_tab3', 'f_duc_two', 'f_elastic', 'f_jc+mean', 'f_jc+drill', 'f_jc+drilln'])
def test_scalar_instance(name):
    r"""The kernel for one element, which CUDA compiles, run on the CPU: one increment along a run of the patch against
    the vector loops, to round-off"""
    m = c4.build(name)
    fsh.fuse_model(m, strict=True)
    s = CrashSolver(m)
    for k in range(240):
        s.step()
        if k % 40:
            continue
        out = []
        for isa in ('base', 'scalar'):
            q, ns = copy.copy(m.blocks[0]), copy.copy(s)
            for nm, v in list(vars(q).items()):
                if torch.is_tensor(v):
                    setattr(q, nm, v.clone())
            ns.fint, ns.mint = torch.zeros_like(s.fint), torch.zeros_like(s.mint)
            q._bind(ns)
            q.isa = isa
            q.forces(ns, s.dt)
            out.append([getattr(q, nm) for nm in STATE] + [ns.fint, ns.mint, q.stable_dt_current(ns).clamp(max=1e9)])
        assert max(rel(a, b) for a, b in zip(*out)) < 1e-11


def test_nodal_drill_penalty_compiled():
    r"""``drill_model='nodal'`` on warped elements, one deleted and one that fades: torch, every instruction set and the scalar
    instance; the penalty takes a part of the energy"""
    out = []
    for isa in (None, 'base', 'avx2', 'avx512', 'scalar'):
        s, conn = warped(13)
        b = block(s, conn, fused=isa is not None, drilling=1., drill_model='nodal')
        if isa:
            try:
                b.isa = isa
            except RuntimeError:
                continue                                         # not on this processor
        b.active[3], b.off[3] = False, 0.
        b.off[5] = 0.8                                           # fades, still there after 6 increments
        advance(s, b, 6)
        out.append([getattr(b, k).clone() for k in STATE] + [s.fint, s.mint])
        assert float(b.edrill.max()) > 1e-3 * float(b.eint.max()) and float(b.edrill[3]) == 0.
        assert float(b.taud[5].abs().max()) > 0. and float(b.taud[3].abs().max()) == 0.
    for o in out[1:]:
        assert max(rel(x, y) for x, y in zip(o, out[0])) < 1e-12
    for o in out[2:-1]:
        assert all(torch.equal(x, y) for x, y in zip(o, out[1]))


def test_result_of_an_element_does_not_depend_on_its_neighbours():
    r"""Elements that share registers, some elastic, some plastic, one deleted: the state of each is the one it has in a
    block of its own, bit for bit"""
    s, conn = warped(11)
    s.v[8:] *= 1e-3                                              # the first ones yield, the others do not
    s.w[8:] *= 1e-3
    whole = block(s, conn)
    whole.active[2], whole.off[2] = False, 0.
    advance(s, whole)
    assert 0 < int((whole.sv[..., 0] > 0).flatten(1).any(1).sum()) < 10
    for e in range(11):
        s1, _ = warped(11)
        s1.v, s1.w = s.v, s.w
        one = block(s1, conn[e:e + 1])
        if e == 2:
            one.active[0], one.off[0] = False, 0.
        advance(s1, one)
        for k in STATE:
            assert torch.equal(getattr(one, k)[0], getattr(whole, k)[e]), (e, k)


@pytest.mark.parametrize('n', [0.02, 0.4, 0.99, 1.7])
def test_flow_stress_over_the_range_of_the_plastic_strain(n):
    r"""The power and the logarithm of the vector loops against those of torch: plastic strains from 1e-14 to 10 and
    strain rates from 1e-6 to 1e9 times the reference"""
    s, conn = warped(64)
    out = []
    for fused in (False, True):
        b = block(s, conn, jc(n=n, vp=3, eps_max=100.), fused)
        r = np.random.default_rng(1)
        b.sv[..., 0] = torch.as_tensor(10. ** r.uniform(-14, 1, tuple(b.sv.shape[:-1])))
        b.sv[0, 0, 0, 0] = 0.
        sc = torch.as_tensor(10. ** r.uniform(-9, 2, (s.nn, 1)))
        q = copy.copy(s)
        q.v, q.w = s.v * sc, s.w * sc
        q.fint, q.mint = torch.zeros_like(s.fint), torch.zeros_like(s.mint)
        b.forces(q, 1e-5)
        out.append(b)
    t, f = out
    assert float((f.sv[..., 2] / t.sv[..., 2] - 1.).abs().max()) < 1e-13
    assert float((f.sv[..., 0] / t.sv[..., 0].clamp_min(1e-300) - 1.)[t.sv[..., 0] > 0].abs().max()) < 1e-11
    assert rel(f.sig, t.sig) < 1e-13


def test_crushed_tube():
    r"""Tube crushed over 1200 increments (folds, plastic strains above 0.3). The path itself is not compared: after the
    first fold a change of the start by 1e-15 grows as much as the difference between the versions. From the state of the
    compiled run one increment of torch gives the same state to round-off; before the fold also the runs agree."""
    m = c4.tube(nz=16, h=80.)
    assert fsh.fuse_model(m, strict=True) == 1
    s = CrashSolver(m)
    for k in range(1200):
        s.step()
        if (k + 1) % 300:
            continue
        res = []
        for cls in (Shell4FI, None):
            q = copy.copy(s.model.blocks[0])
            for nm, v in list(vars(q).items()):
                if torch.is_tensor(v):
                    setattr(q, nm, v.clone())
            ns = copy.copy(s)
            ns.fint, ns.mint = torch.zeros_like(s.fint), torch.zeros_like(s.mint)
            if cls:
                q.__class__ = cls
            else:
                q._bind(ns)
            q.forces(ns, s.dt)
            res.append([getattr(q, nm) for nm in STATE if nm not in ('taud',)] + [ns.fint, ns.mint])
        assert max(rel(a, b) for a, b in zip(res[1], res[0])) < 1e-12
    assert float(s.model.blocks[0].sv[..., 0].max()) > 0.3
    out, _, _, _ = c4.run_tube(300, every=300, nz=16, h=80.)
    assert out[-1][1] < 1e-8 and out[-1][2] < 1e-10


# ------------------------------------------------------------------------------------------------------------------
def test_fuse_model_takes_it_and_gives_the_reason_when_not():
    r"""``fuse_model`` switches the block for the materials it has; other blocks stay in torch, ``why_not`` names what is missing"""
    conn = np.array([[0, 1, 2, 3]])
    ortho = OrthotropicPlaneStress(100., 10., .3, 5., 1.6e-6)
    ok = [(jc(), {}), (ElasticPlaneStress(70., .3, 2.7e-6), {}), (jc(), dict(N=15))]
    for m, kw in ok:
        b = Shell4FI(conn, 1., m, **kw)
        rep = []
        assert fsh.supported(b) and fsh.fuse_model(types.SimpleNamespace(blocks=[b]), report=rep) == 1 and not rep
        assert type(b) is fsh.FusedShell4FI and fsh.why_not(b) == ''

    class Other(Shell4FI):
        pass

    for b, word in ((Shell4FI(conn, 1., LayeredSection([Ply(1., 0., ortho)])), 'LayeredSection'),
                    (Shell4FI(conn, 1., c4.c3.ANISO['hill']()), 'AnisotropicPlaneStress'),
                    (Other(conn, 1., jc()), 'Other')):
        t = type(b)
        assert fsh.fuse_model(types.SimpleNamespace(blocks=[b])) == 0 and type(b) is t
        assert word in fsh.why_not(b)
    with pytest.raises(NotImplementedError, match='LayeredSection'):
        fsh.fuse_model(types.SimpleNamespace(blocks=[Shell4FI(conn, 1., LayeredSection([Ply(1., 0., ortho)]))]), strict=True)


def test_time_step_follows_the_geometry():
    r"""The time steps of the forces are used again for the same displacements only; deleted elements give infinity"""
    s, conn = warped(9)
    f, t = block(s, conn), block(s, conn, fused=False)
    advance(s, f, 3)
    t.active[4] = f.active[4] = False
    for k in range(2):
        s.u = s.u + .02 * s.v
        a, b = f.stable_dt_current(s), t.stable_dt_current(s)
        assert torch.isinf(a[4]) and torch.isinf(b[4])
        on = torch.arange(9) != 4
        assert float((a[on] / b[on] - 1.).abs().max()) < 1e-13


def test_increment_as_a_tensor():
    r"""``forces_dev`` (increment on the device) gives the bits of ``forces``, with a filtered strain rate too"""
    for m in (jc(), jc(fcut=20.)):
        s, conn = warped(9)
        a, b = block(s, conn, m), block(s, conn, m)
        for _ in range(12):
            s.u = s.u + 1e-3 * s.v
            f = []
            for q, dev in ((a, False), (b, True)):
                s.fint.zero_(), s.mint.zero_()
                q.forces_dev(s, torch.tensor(1e-3, dtype=torch.float64)) if dev else q.forces(s, 1e-3)
                f.append((s.fint.clone(), s.mint.clone()))
            assert torch.equal(f[0][0], f[1][0]) and torch.equal(f[0][1], f[1][1])
        assert all(torch.equal(getattr(a, k), getattr(b, k)) for k in STATE)


@pytest.mark.parametrize('dn', [0., 0.001])
def test_restart(tmp_path, dn):
    r"""A restarted run gives the bits of the run without interruption (all bound tensors are filled)"""
    def solver():
        m = c4.tube(nside=4, nz=6, h=60.)
        m.blocks[0].dn = dn
        fsh.fuse_model(m, strict=True)
        return CrashSolver(m)
    a = solver()
    for _ in range(150):
        a.step()
    save_restart(a, str(tmp_path / 'r.pt'))
    b = solver()
    load_restart(b, str(tmp_path / 'r.pt'))
    for _ in range(100):
        a.step(), b.step()
    assert torch.equal(a.u, b.u)
    for k in STATE:
        assert torch.equal(getattr(a.model.blocks[0], k), getattr(b.model.blocks[0], k)), k


# ------------------------------------------------------------------------------------------------------------------
@cuda
@pytest.mark.parametrize('name', sorted(c4.CASES))
def test_cuda_against_torch(name):
    r"""The CUDA kernel against the torch block on the GPU over 120 increments"""
    from crashproof.explicit.determinism import set_deterministic
    set_deterministic(True)
    try:
        _check(name, 120, 'cuda', 1e-8)
    finally:
        set_deterministic(False)


@cuda
@pytest.mark.parametrize('name', ['f_jc', 'f_duc_two', 'f_tab3', 'f_jc+drill', 'f_jc+N15'])
def test_cuda_one_increment(name):
    r"""One CUDA increment from the same state as torch along a run"""
    (w, _), k = c4.one_increment(name, 200, device='cuda')
    assert k >= 100 and w and max(w.values()) < 1e-10, (name, w)
