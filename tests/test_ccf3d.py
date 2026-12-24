"""Unit tests of the torch port of ccf3d (:mod:`crashproof.materials.ccf3d`), CPU, fast.

Properties checked against closed forms written in the tests (orthotropic elasticity, the
fibre-tension failure index ``phi1+ = s11/XT``, the maximum over fracture planes) and
invariances (inputs unchanged, batch composition and order); and one-step agreement with the
Fortran VUMAT ``scripts/umat/ccf3d_vumat.f`` of the project, from stored gfortran replays of
verification strain paths (``runs/sfea_verif/ccf3d/v1_paths``; those tests are skipped when the
project files are absent). The full comparison over all 28 paths is
``verif/ccf3d_port_check.py``.

SDV indices in the code are zero-based: 0-3 damage thresholds r1+ r1- r2+ r2-, 4-7 d1 d2 d3 d6,
12 phi1+, 14 phi2 (fracture-plane failure index), 15 alpha* (deg), 16 psi (deg), 19 l
(characteristic length used), 21 phiC (deg), 23 status; VUMAT state 24-29 total strain, 30
deletion flag (see the module docstring of :mod:`crashproof.materials.ccf3d`).
"""
import os
import math

import numpy as np
import pytest
import torch

from crashproof.materials.ccf3d import CCF3D, ccf3d_update, vumat_ccf3d

DT = torch.float64
# coupon inputs (fe_prepare.CCF_D), l = 0 -> charlen
CCFD = [62000.0, 3500.0, 3500.0, 0.41, 0.41, 0.45, 1900.0, 1900.0, 3500.0/2.9, 800.0,
        420.0, 17.9, 66.0, 43.4, 12.5, 12.5, 1.5,
        round(1.8/math.cos(math.radians(53.0)), 3), 1.8, 53.0, 0.0, 0.999, 0.0]
V1DIR = os.path.expanduser('~/2026_paper_Humberto_graph_NN/runs/sfea_verif/ccf3d/v1_paths')


def C0(p):
    E1, E2, E3, v12, v13, v23, G12, G13, G23 = p[:9]
    S = np.array([[1/E1, -v12/E1, -v13/E1], [-v12/E1, 1/E2, -v23/E2],
                  [-v13/E1, -v23/E2, 1/E3]])
    C = np.zeros((6, 6))
    C[:3, :3] = np.linalg.inv(S)
    C[3, 3], C[4, 4], C[5, 5] = G12, G13, G23
    return C


def random_state(n, seed=0, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    e_ref = torch.tensor([420/62000, 66/3500, 66/3500, 43.4/1900, 43.4/1900,
                          43.4*2.9/3500], dtype=DT)
    e0 = torch.randn(n, 6, generator=g, dtype=DT)*e_ref*scale
    de = torch.randn(n, 6, generator=g, dtype=DT)*e_ref*0.01
    return e0, de


def path_replay(m, path, cl, **kw):
    n = path.shape[1]
    e0 = torch.zeros(n, 6, dtype=DT)
    s0 = torch.zeros(n, 6, dtype=DT)
    sv = torch.zeros(n, 24, dtype=DT)
    out = []
    for e in path:
        s0, sv = m.update(e0, e - e0, s0, sv, 1.0, cl, **kw)
        e0 = e
        out.append((s0, sv))
    return out


def test_elastic_and_inputs_unchanged():
    r"""Below every damage threshold the update is orthotropic elastic and leaves its inputs
    unchanged.

    For random strains of 5 % of the strengths' strains the stress equals the orthotropic
    elastic ``C0 (e0 + de)`` of the engineering constants (closed form ``C0`` above) to 1e-12
    relative; the input tensors are not modified; the state is the initial one (thresholds 1,
    damage 0, status 0), with l = charlen (props l = 0) and phiC equal to the value of
    :class:`CCF3D`."""
    n = 50
    e0, de = random_state(n, scale=0.05)
    s0 = torch.zeros(n, 6, dtype=DT)
    sv = torch.zeros(n, 24, dtype=DT)
    cl = torch.full((n,), 0.3, dtype=DT)
    copies = [x.clone() for x in (e0, de, s0, sv, cl)]
    s1, sv1 = ccf3d_update(CCFD, e0, de, s0, sv, 1e-8, cl)
    for a, b in zip(copies, (e0, de, s0, sv, cl)):
        assert torch.equal(a, b)
    ref = (e0 + de).numpy() @ C0(CCFD).T
    assert np.abs(s1.numpy() - ref).max() <= 1e-12*np.abs(ref).max()
    assert torch.all(sv1[:, :4] == 1.0) and torch.all(sv1[:, 4:12] == 0.0)
    assert torch.all(sv1[:, 19] == 0.3) and torch.all(sv1[:, 23] == 0.0)
    m = CCF3D(CCFD)
    assert torch.allclose(sv1[:, 21], torch.full((n,), m.phic*180/math.pi, dtype=DT))


def test_uniaxial_fibre_tension_to_failure():
    r"""Fibre tension to failure against the closed form ``phi1+ = s11/XT``, and the deletion flag.

    The fibre-direction strain goes to 15 times the failure strain XT/E1 (600 steps): while
    undamaged, phi1+ (SDV 12) equals s11/XT to 1e-14 (the fibre tension criterion); the point ends
    failed (status 1, d1 >= 0.99) with s11 never above 1.02 XT (softening after onset). Through the
    VUMAT wrapper the deletion flag ends at 0 and SDV 24-29 hold the total strain of the path
    exactly."""
    m = CCF3D(CCFD)
    e1 = m.xt/m.e1
    path = torch.zeros(600, 1, 6, dtype=DT)
    path[:, 0, 0] = torch.linspace(0, 15*e1, 601, dtype=DT)[1:]
    # lateral strains of uniaxial stress below the strength: check phi1+ = s11/XT there
    out = path_replay(m, path, torch.full((1,), 0.3, dtype=DT))
    s = torch.stack([o[0][0] for o in out])
    sv = torch.stack([o[1][0] for o in out])
    el = sv[:, 12] < 1.0
    assert torch.allclose(sv[el, 12], s[el, 0]/m.xt, rtol=1e-14, atol=0)
    assert sv[-1, 23] == 1.0 and sv[-1, 4] >= 0.99     # fibre failure status
    assert s[:, 0].max() < 1.02*m.xt      # softening after onset
    # deletion flag through the VUMAT wrapper
    sv31 = torch.zeros(1, 31, dtype=DT)
    s0 = torch.zeros(1, 6, dtype=DT)
    for e in path:
        de = e - sv31[:, 24:30]
        s0, sv31 = vumat_ccf3d(m, None, de, s0, sv31, 1.0, torch.full((1,), 0.3, dtype=DT))
    assert sv31[0, 30] == 0.0 and sv31[0, 23] == 1.0
    assert torch.equal(sv31[0, 24:30], path[-1, 0])


def test_vumat_packaging_and_state():
    r"""The VUMAT wrapper :func:`vumat_ccf3d` against the elastic stress and :func:`ccf3d_update`.

    The packaging call (stepTime = 0) returns the undamaged elastic stress of the increment and
    leaves the state unchanged except the deletion flag 1; a normal call equals :func:`ccf3d_update`
    started from the strain stored in SDV 24-29, exactly, and stores ``e0 + de`` there."""
    m = CCF3D(CCFD)
    n = 8
    e0, de = random_state(n, seed=3, scale=0.05)
    sv31 = torch.zeros(n, 31, dtype=DT)
    sv31[:, 24:30] = e0
    s0 = torch.zeros(n, 6, dtype=DT)
    cl = torch.full((n,), 0.4, dtype=DT)
    s1, sv1 = vumat_ccf3d(m, None, de, s0, sv31, 1.0, cl, packaging=True)
    assert np.abs(s1.numpy() - de.numpy() @ C0(CCFD).T).max() < 1e-10
    assert torch.equal(sv1[:, :30], sv31[:, :30]) and torch.all(sv1[:, 30] == 1.0)
    s1, sv1 = vumat_ccf3d(m, None, de, s0, sv31, 1.0, cl)
    s2, sv2 = ccf3d_update(m, e0, de, s0, sv31[:, :24], 1.0, cl)
    assert torch.equal(s1, s2) and torch.equal(sv1[:, :24], sv2)
    assert torch.equal(sv1[:, 24:30], e0 + de) and torch.all(sv1[:, 30] == 1.0)


def test_search_modes_and_bound_skip():
    r"""The fracture-plane search modes agree bit for bit, and the skipped points lose nothing.

    The three fracture-plane search modes (compact, dense ``search=n``, fixed capacity
    ``search=n-1``) give bit-identical results on 3000 random points; points skipped by the bound
    (SDV 15 left at its sentinel 17) are exact (thresholds unchanged); a capacity too small sets
    ``last_overflow``; for a searched point phi2 (SDV 14) is at least the maximum over a dense 0.01
    degree scan of plane angles (to 1e-6 relative)."""
    m = CCF3D(CCFD)
    n = 3000
    e0, de = random_state(n, seed=5, scale=1.5)
    s0 = torch.zeros(n, 6, dtype=DT)
    sv = torch.zeros(n, 24, dtype=DT)
    g = torch.Generator().manual_seed(1)
    sv[:, 2] = 1.0 + 3.0*torch.rand(n, generator=g, dtype=DT)
    sv[:, 3] = sv[:, 2]
    sv[:, 15] = 17.0
    cl = torch.full((n,), 0.3, dtype=DT)
    a = m.update(e0, de, s0, sv, 1.0, cl)                       # compact
    b = m.update(e0, de, s0, sv, 1.0, cl, search=n)             # dense
    c = m.update(e0, de, s0, sv, 1.0, cl, search=n - 1)         # capacity
    for x, y in ((a, b), (a, c)):
        assert torch.equal(x[0], y[0]) and torch.equal(x[1], y[1])
    assert not bool(m.last_overflow)
    skipped = a[1][:, 15] == 17.0
    assert 0 < int(skipped.sum()) < n
    # the skip is exact: thresholds and damage as if searched (no growth possible)
    assert torch.all(a[1][skipped, 2] == sv[skipped, 2])
    # capacity too small: overflow flag set
    m.update(e0, de, s0, sv, 1.0, cl, search=5)
    assert bool(m.last_overflow)
    # a searched point gives the maximum over planes (dense 0.01 deg check)
    i = int(torch.nonzero(~skipped)[0])
    st = torch.stack(m._effstr((e0 + de)[i:i+1], *(1.0 - torch.clamp(sv[i:i+1, k], 0, 0.999999)
                                                    for k in (4, 5, 6))), 1)
    al = torch.linspace(0, math.pi, 18001, dtype=DT)
    f, _ = m._plane_angle(*(st[:, k] for k in range(1, 6)), al)
    assert a[1][i, 14] >= f.max() - 1e-6*f.max()


def test_batch_invariance_and_permutation():
    r"""The result of a point does not depend on the other points of the batch.

    Permuting 64 points permutes the results bit for bit (except psi, SDV 16, to 1e-12: torch's CPU
    atan2 differs by 1 ulp between vectorised and tail lanes), and single-point calls equal the
    batched ones (SDVs to 1e-12)."""
    m = CCF3D(CCFD)
    n = 64
    e0, de = random_state(n, seed=11, scale=2.0)
    s0 = torch.zeros(n, 6, dtype=DT)
    sv = torch.zeros(n, 24, dtype=DT)
    cl = torch.linspace(0.2, 0.5, n, dtype=DT)
    s, v = m.update(e0, de, s0, sv, 1.0, cl)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(2))
    sp, vp = m.update(e0[perm], de[perm], s0[perm], sv[perm], 1.0, cl[perm])
    assert torch.equal(sp, s[perm])
    # SDV 17 (psi, deg): torch's CPU atan2 differs by 1 ulp between SIMD and tail lanes
    assert torch.equal(vp[:, :16], v[perm, :16]) and torch.equal(vp[:, 17:], v[perm, 17:])
    assert torch.allclose(vp[:, 16], v[perm, 16], rtol=0, atol=1e-12)
    for k in (0, 7, 63):
        s1, v1 = m.update(e0[k:k+1], de[k:k+1], s0[k:k+1], sv[k:k+1], 1.0, cl[k:k+1])
        assert torch.equal(s1[0], s[k])
        assert torch.allclose(v1[0], v[k], rtol=0, atol=1e-12)


@pytest.mark.parametrize('case', ['X_random_0', 'X_kink+t13+t23', 'CCFD_random_1',
                                  'mode2-_l0.2', 'C3_2m_then_tension'])
def test_onestep_vs_fortran(case):
    r"""One increment of the torch port against the gfortran VUMAT, step by step on stored paths.

    Each increment starts from the stored Fortran state, for every step of five verification paths
    (random multiaxial, fibre kinking with transverse shear, random multiaxial with the coupon
    properties, transverse compression mode 2-, transverse compression then tension): stress equal
    to the gfortran VUMAT output to 1e-13 of the largest stress, the 24 ccfcore SDVs to 1e-12 of
    each SDV's range. Skipped without the project replay files."""
    d = os.path.join(V1DIR, 'replay_' + case)
    if not os.path.isfile(os.path.join(d, 'out.txt')):
        pytest.skip('Fortran replay output not available')
    lines = open(os.path.join(d, 'props.txt')).read().split('\n')
    props = [float(v) for v in lines[1].split()]
    celent = float(lines[2])
    P = np.loadtxt(os.path.join(d, 'path.txt')).reshape(-1, 6)
    out = np.loadtxt(os.path.join(d, 'out.txt')).reshape(len(P), 66)
    sF, svF = out[:, :6], out[:, 6:30]
    n = len(P)
    t = lambda x: torch.as_tensor(x, dtype=DT)  # noqa: E731
    e0 = np.vstack([np.zeros(6), P[:-1]])
    s, sv = ccf3d_update(props, t(e0), t(P) - t(e0), t(np.vstack([np.zeros(6), sF[:-1]])),
                         t(np.vstack([np.zeros(24), svF[:-1]])), 1.0,
                         torch.full((n,), celent, dtype=DT))
    assert np.abs(s.numpy() - sF).max() <= 1e-13*max(1.0, np.abs(sF).max())
    rng = np.maximum(np.abs(svF).max(axis=0), 1e-300)
    assert (np.abs(sv.numpy() - svF)/rng).max() <= 1e-12


@pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA')
def test_cuda_matches_cpu():
    r"""On CUDA (skipped otherwise), compact and dense search modes give the CPU stress to
    1e-12 relative (1e-9 MPa absolute) on 2000 random points."""
    m = CCF3D(CCFD)
    n = 2000
    e0, de = random_state(n, seed=9, scale=2.0)
    s0 = torch.zeros(n, 6, dtype=DT)
    sv = torch.zeros(n, 24, dtype=DT)
    cl = torch.full((n,), 0.3, dtype=DT)
    a = m.update(e0, de, s0, sv, 1.0, cl)
    for mode in ('compact', n):
        b = m.update(e0.cuda(), de.cuda(), s0.cuda(), sv.cuda(), 1.0, cl.cuda(), search=mode)
        assert b[0].device.type == 'cuda'
        assert torch.allclose(b[0].cpu(), a[0], rtol=1e-12, atol=1e-9)
