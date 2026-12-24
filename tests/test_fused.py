r"""The fused increment (:class:`crashproof.fused.FusedSolver`, ``csrc/fex_core.h`` compiled for
the CPU) against the torch :class:`crashproof.solver.Solver`, which is the reference
implementation of the same increment.

Model: a 2 x 2 x 2 block of distorted C3D8 (``block`` of ``test_solver_patch.py``), alternate
elements ccf3d (coupon properties read from ``tests/data/se_ccf_shear.inp``, material axes
rotated by 30 degrees about z, Green-Naghdi frame) and nylon J2 (E = 1430 MPa, nu = 0.26,
yield 58.49 MPa, Jaumann frame); nodes with z < 0.25 fixed, nodes with z > 0.75 moved by 0.3 mm
in x with a smooth step over 1.6e-5 s, the middle layer of nodes free; fixed mass scaling to
1e-7 s and bulk viscosity (0.06, 1.2). The run is dynamic (ALLKE about 17 % of ALLWK), the
ccf3d points damage and are deleted: the first element is deleted at increment 213, all four
ccf3d elements by increment 300.

The two implementations perform the same floating-point operations in a different order
(per-element loops and a node gather in place of tensor operations and a scatter-add), so
they agree to round-off, amplified only by the number of increments. Measured after 300
increments: displacements 1.1e-16 mm (of 0.27 mm), stress 1.1e-13 MPa (of 36 MPa), nylon SDVs
6e-15 (of 3.4), energies and reactions to 15 digits. Asserted: 1e-12 relative to the largest value of
each field (displacement, stress, SDVs, reactions, energies).

Notes
-----
Once an element is deleted, both implementations freeze its state: no material update, so
its SDVs, point deletion flags, frame and dissipated energy keep the values of the increment in
which it was deleted, and its strain is no longer accumulated. :func:`test_deleted_state_frozen`
checks this after all ccf3d elements are deleted (the torch Solver used to keep updating them:
ALLPD 2.353 vs 1.932 after 300 increments here, now ALLPD + ALLDMD).
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.deck import AbaqusDeck  # noqa: E402
from crashproof.materials.basic import J2PerfectPlastic  # noqa: E402
from crashproof.materials.ccf3d_mat import CCF3D  # noqa: E402
from crashproof.solver import Model, Solver  # noqa: E402
from test_solver_patch import block  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
TOL = 1e-12
ENERGIES = ('ALLIE', 'ALLWK', 'ALLKE', 'ALLVD', 'ALLPD', 'ALLDMD')


def model():
    r"""The mixed ccf3d / nylon block of the module docstring"""
    md = AbaqusDeck(os.path.join(DATA, 'se_ccf_shear.inp')).materials['MAT']
    X, conn, _ = block(2, 2, 2, seed=11)
    emat = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    th = np.radians(30.)
    Q = np.array([[np.cos(th), -np.sin(th), 0.], [np.sin(th), np.cos(th), 0.], [0., 0., 1.]])
    m = Model(X, conn, [CCF3D(md), J2PerfectPlastic(1430., 0.26, 58.49, 1.14e-9)], emat,
              np.tile(Q, (len(conn), 1, 1)))
    bot = np.nonzero(X[:, 2] < 0.25)[0]
    top = np.nonzero(X[:, 2] > 0.75)[0]
    m.prescribe(bot, slice(None), 0.)
    m.prescribe(top, slice(None), 0.)
    m.prescribe(top, 0, 0.3)
    m.groups['TOP'] = top
    m.mass_scaling_dt = 1e-7
    m.T = m.T_amp = 1.6e-5
    return m


@pytest.fixture(scope='module')
def runs():
    r"""States of both solvers after 200 increments (no element deleted yet) and after 300
    increments (all ccf3d elements deleted)"""
    from crashproof.fused import FusedSolver
    r, f = Solver(model()), FusedSolver(model())
    out = {}
    for n in (200, 300):
        while r.inc < n:
            r.step()
        f.advance(n - f.inc)
        f.sync()
        out[n] = dict(u=(r.u.clone(), f.u.clone()), stress=(r.stress.clone(), f.stress.clone()),
                      eact=(r.eact.clone(), f.eact.clone()),
                      ipact=(r.ipact.clone(), f.ipact.clone()),
                      sv=[(gr['sv'].clone(), gf['sv'].clone())
                          for gr, gf in zip(r.groups, f.groups)],
                      hist=(r.history(), f.history()))
    return out


def close(a, b):
    return float((a - b).abs().max()) <= TOL * max(float(a.abs().max()), 1e-300)


@pytest.mark.parametrize('n', [200, 300])
def test_fused_equals_torch(runs, n):
    r"""The fused increment equals the torch solver after ``n`` increments.

    Equal element deletion flags, and point deletion flags of the
    elements not deleted; displacements, stresses,
    reactions of the top face and the energies ALLIE, ALLWK, ALLKE, ALLVD equal to 1e-12
    relative; SDVs of the points that are not deleted equal to 1e-12 relative; no element
    deleted and ALLPD equal for n = 200."""
    o = runs[n]
    ea = o['eact'][0]
    assert torch.equal(*o['eact']) and torch.equal(o['ipact'][0][ea], o['ipact'][1][ea])
    assert close(*o['u']) and close(*o['stress'])
    hr, hf = o['hist']
    assert np.abs(hr['RF_TOP'] - hf['RF_TOP']).max() <= TOL * np.abs(hr['RF_TOP']).max()
    for k in ENERGIES[:4]:
        assert abs(hr[k] - hf[k]) <= TOL * abs(hr[k]), k
    live = o['ipact'][0] & o['eact'][0][:, None]
    emat = torch.as_tensor(model().emat)
    for (svr, svf), g in zip(o['sv'], (0, 1)):
        lv = live[emat == g]
        if bool(lv.any()):
            assert float((svr - svf)[lv].abs().max()) <= TOL * float(svr.abs().max())
    if n == 200:
        assert bool(o['eact'][0].all())
        for k in ('ALLPD', 'ALLDMD'):
            assert abs(hr[k] - hf[k]) <= TOL * abs(hr[k]), k


def test_no_deletion_without_delete_variable():
    r"""A ccf3d material without ``*Depvar, delete=`` deletes no point in either implementation.

    Regression: ``delete_sdv`` is None, although its state variable 31 drops to 0 where
    the fibres fail (here from increment 213 on). The fused kernel used to delete such points
    (and so the elements, del_mode 'any') whatever the deck said, while the torch Solver and
    Abaqus keep them: on the notched strip (deck without delete=) the two then followed
    different post-peak paths (end force 132-140 N fused vs 196 N torch, Abaqus 200 N).
    After 300 increments: no element deleted, SDV 31 = 0 at some ccf3d points, and the
    states agree to 1e-12 as in :func:`test_fused_equals_torch`."""
    from crashproof.fused import FusedSolver

    def mk():
        m = model()
        m.materials[0].delete_sdv = None          # as read from '*Depvar' without delete=
        return m
    r, f = Solver(mk()), FusedSolver(mk())
    while r.inc < 300:
        r.step()
    f.advance(300)
    f.sync()
    assert bool(r.eact.all()) and bool(f.eact.all())
    assert bool(r.ipact.all()) and bool(f.ipact.all())
    assert bool((f.groups[0]['sv'][..., 30] <= 0.).any())
    assert close(r.u, f.u) and close(r.stress, f.stress)
    for gr, gf in zip(r.groups, f.groups):
        assert close(gr['sv'], gf['sv'])
    hr, hf = r.history(), f.history()
    for k in ENERGIES:
        assert abs(hr[k] - hf[k]) <= TOL * abs(hr[k]), k


def test_deleted_state_frozen(runs):
    r"""After 300 increments (all ccf3d elements deleted) the SDVs of all points and ALLPD
    agree between the two implementations: both freeze the state of a deleted element."""
    o = runs[300]
    for svr, svf in o['sv']:
        assert close(svr, svf)
    hr, hf = o['hist']
    assert hr['ALLDMD'] > 0.
    for k in ('ALLPD', 'ALLDMD'):
        assert abs(hr[k] - hf[k]) <= TOL * abs(hr[k]), k


@pytest.mark.parametrize('precision', ['fp32', 'mixed'])
def test_reduced_precision(precision):
    r"""The reduced-precision builds (``precision='fp32'``, ``'mixed'``) follow the fp64 build.

    On the block of :func:`model`, after 300 increments (all ccf3d elements deleted): the same
    deletion flags as the fp64 build, displacements within 1e-4 and stresses within 1e-3 of their
    maximum, and the reaction and the energies ALLIE, ALLWK, ALLPD, ALLDMD within 1e-3 relative
    along the history. The fp64 attributes are refreshed from the reduced copies by sync()."""
    from crashproof.fused import FusedSolver
    f64, fr = FusedSolver(model()), FusedSolver(model(), precision=precision)
    assert fr.u.dtype == torch.float64 and fr._tensors()[1].dtype == (torch.float32 if precision == 'fp32'
                                                                    else torch.float64)
    assert fr._tensors()[25].dtype == torch.float32
    for _ in range(15):
        f64.advance(20)
        fr.advance(20)
        h64, hr = f64.history(), fr.history()
        assert abs(h64['RF_TOP'][0] - hr['RF_TOP'][0]) <= 1e-3 * max(abs(h64['RF_TOP'][0]), 1e-3)
        for k in ('ALLIE', 'ALLWK', 'ALLPD', 'ALLDMD'):
            assert abs(h64[k] - hr[k]) <= 1e-3 * max(abs(h64[k]), 1e-6), k
    assert torch.equal(f64.eact, fr.eact)
    assert float((f64.u - fr.u).abs().max()) <= 1e-4 * float(f64.u.abs().max())
    assert float((f64.stress - fr.stress).abs().max()) <= 1e-3 * float(f64.stress.abs().max())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA device')
@pytest.mark.parametrize('precision', ['fp64', 'fp32', 'mixed'])
def test_cuda_kernels(precision):
    r"""The CUDA kernels per material kind equal the one kernel for all materials, and the CPU
    build.

    The block of :func:`model` with isotropic and orthotropic elastic elements added, so
    that every element kernel runs (each kernel unit has its own copy of the material table). The
    kernels per material kind give the bits of the one kernel for all materials in fp64; in fp32 and
    mixed ``nvcc`` rounds the two kernels differently, and they agree to the tolerances of
    :func:`test_reduced_precision`. The same against the CPU build, in fp64 to round-off."""
    from crashproof.fused import FusedSolver
    from crashproof.materials.basic import ElasticIso, ElasticOrtho

    def mk():
        m = model()
        m.materials = list(m.materials) + [ElasticIso(3000., 0.3, 1.2e-9), ElasticOrtho(
            50000., 9000., 9000., 0.3, 0.3, 0.4, 4000., 4000., 3000., 1.5e-9)]
        m.emat = np.arange(len(m.conn)) % 4
        return m
    kinds, one = (FusedSolver(mk(), device='cuda', precision=precision) for _ in range(2))
    cpu = FusedSolver(mk(), precision=precision)
    assert sorted(kinds.kseg[::3]) == [0, 1, 2]
    one.kseg = []
    for s in (kinds, one, cpu):
        s.advance(200)
        s.sync()
    if precision == 'fp64':
        for q in ('u', 'v', 'stress', 'le', 'sdv', 'enerf', 'eie', 'evd', 'wkn', 'eact'):
            assert torch.equal(getattr(kinds, q), getattr(one, q)), q
    for s in (kinds, one):
        assert torch.equal(s.eact.cpu(), cpu.eact)
        for q, tol in (('u', 1e-4), ('stress', 1e-3)):
            a, b = getattr(s, q).cpu(), getattr(cpu, q)
            assert float((a - b).abs().max()) <= (1e-10 if precision == 'fp64' else tol) * float(b.abs().max()), q


def test_reduced_sources():
    r"""The generated fp32 sources: no ``double`` outside the FEX_KEEP lines, f-suffixed
    literals, and literals below the fp32 range clamped."""
    from crashproof.fused import _to_float_src
    src = 'double a = 0.5 * b + 1e-300 - 2.;\ndouble t; // FEX_KEEP\nint k = 3; x1e5 = 1.0e6;'
    out = _to_float_src(src).split('\n')
    assert out[0] == 'float a = 0.5f * b + 1e-37f - 2.f;'
    assert out[1] == 'double t; // FEX_KEEP'
    assert out[2] == 'int k = 3; x1e5 = 1.0e6f;'
