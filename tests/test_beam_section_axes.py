r"""Shears and moments on the section axes: ``shear_axes='section'`` of the two-node beams.

Single elements of 50 mm (units N, mm, t, s), node 1 held, node 2 moved by a combined motion in 2 ms, as in deck ``comb`` of
``verif/crash/connectors/fibre``; the references are the reactions of ``B31`` in Abaqus/Explicit 2023. The
other tests need no reference: balance of the nodal forces and moments, energy, rigid rotation, small strains, releases, restart.
"""
import copy

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from crashproof.explicit.beam import Beam, solve_releases
from crashproof.explicit.beam_sections import abaqus_section
from crashproof.explicit.fibre_beam import FibreBeam
from crashproof.explicit.model import Amplitude, CrashModel, Prescribed
from crashproof.explicit.plane_stress import JohnsonCookHardening
from crashproof.explicit.restart import load_restart, save_restart
from crashproof.explicit.solver import CrashSolver

E, NU, RHO, L, T = 210000., 0.3, 7.85e-9, 50., 2e-3
MIX, SHR, BIG = (.3, .5, -4., .1, .1, -.05), (0., 2., -4., 0., 0., 0.), (1., 3., -8., .3, .3, -.3)
#: forces and moments at both ends (node 1, node 2) after 2 ms, Abaqus/Explicit; forces of node 1 are minus those of node 2
ABQ = {('beam', MIX): ((383370., 171440., -85610.), (-715010., -2101600., -3194300.), (225600., -692330., -5254300.)),
       ('beam', SHR): ((163470., 212040., -181490.), (0., -4230000., -5159400.), (0., -4230000., -5159400.)),
       ('beam', BIG): ((1543600., 1025200., -136730.), (-4704300., -78786., -18260000.), (-2428100., 5331500., -30461000.)),
       ('fibre', MIX): ((51624., 171730., -51672.), (-335110., -1257200., -4206900.), (-154070., -1143500., -4421800.)),
       ('fibre', SHR): ((64638., 212920., -153530.), (0., -3724700., -5279500.), (0., -3724700., -5279500.))}


def _block(kind, **kw):
    r"""The sections ``G`` (``*BEAM GENERAL SECTION``, 200, 5000, 0, 1600, 3000) and ``R`` (10 x 20, Johnson-Cook) of the deck"""
    kw = dict(dict(shear_axes='section', yaxis=np.array([[0., 0., -1.]]), scf=0.25, twist_axial='average'), **kw)
    c = np.array([[0, 1]])
    if kind == 'beam':
        return Beam(c, 200., 5000., 1600., 3000., E, NU, RHO, shear_factors=(1., 1.), df=1e-30, **kw)
    kw.setdefault('hardening', JohnsonCookHardening(300., 500., 0.5))
    return FibreBeam(c, abaqus_section('RECT', (10., 20.)), E, NU, RHO, shear='elastic', **kw)


def _solver(b, end, R=np.eye(3), T=T):
    r"""Node 1 held, node 2 driven to the displacements and rotations ``end``; everything turned by ``R``"""
    X = np.array([[0., 0., 0.], [L, 0., 0.]]) @ R.T
    b.yaxis = np.asarray(b.yaxis) @ R.T
    v = np.r_[R @ end[:3], R @ end[3:]] / T
    amp = Amplitude('table', [0., 4e-5, 1.], [0., 1., 1.])
    return CrashSolver(CrashModel(X0=X, rot=np.ones(2, bool), blocks=[b], T=T, prescribed=[Prescribed([0], range(6))] + [
        Prescribed([1], (k,), 'velocity', x, amp) for k, x in enumerate(v)]))


def _out_of_balance(s, normal=None):
    r"""Resultant force and moment about node 1 of the nodal loads, over the largest of each; without the part along ``normal``"""
    x, f, m = s.X0 + s.u, s.fint, s.mint
    r = m.sum(0) + torch.linalg.cross(x[1] - x[0], f[1])
    if normal is not None:
        r = r - (r @ normal) * normal
    return float(f.sum(0).norm() / f.abs().max()), float(r.norm() / m.abs().max())


@pytest.mark.parametrize('kind,end', list(ABQ))
def test_abaqus(kind, end):
    r"""Reactions of Abaqus within 1 % for moderate strains, where the axes of the chord are 2 % to 10 % off

    The torque is excluded: Abaqus leaves out the torque of the shears, so that its nodal moments are not in balance."""
    F, M1, M2 = (np.array(x) for x in ABQ[kind, end])
    err = {}
    for axes in 'section', 'chord':
        s = _solver(_block(kind, shear_axes=axes), end)
        s.run()
        f, m = s.fint.numpy(), s.mint.numpy()
        err[axes] = np.abs(f[1] - F).max() / np.abs(F).max(), np.abs(m[:, 1:] - np.stack((M1, M2))[:, 1:]).max() / np.abs(M2).max()
    tol = 0.02 if end is BIG else 0.01
    assert max(err['section']) < tol and err['chord'][0] > 0.015 and err['chord'][0] > 4. * err['section'][0]


@pytest.mark.parametrize('kind', ['beam', 'fibre'])
@pytest.mark.parametrize('release', [None, (0, 2, 1), (0, 0, 2), (1, 0, 0), 'torsion'])
def test_balance_energy_and_orientation(kind, release):
    r"""Every increment is in balance (1e-12), the energy is the work of the supports, and the forces turn with the element

    ``release``: end, axis (0 the torsion) and a second axis of end 2; the released moments, on the axes of the section, vanish to
    the tolerance of the releases, 1e-8 of the largest moment. With torsion released at both ends nothing holds the torque of the shears
    about the normal of the section, and it is left out."""
    rel = None
    if release:
        rel = np.zeros((1, 2, 3), bool)
        if release == 'torsion':
            rel[0, :, 0] = True
        else:
            rel[0, release[0], release[1]] = rel[0, 1, release[2]] = True
    R = Rotation.from_rotvec([0.7, -0.4, 1.1]).as_matrix()
    f = []
    for Q in np.eye(3), R:
        b = _block(kind, release=rel)
        s = _solver(b, MIX, Q)
        for k in range(10 ** 6):
            if s.t >= T:
                break
            s.step()
            if k % 20 == 0 and float(s.mint.abs().max()) > 1.:
                normal = (b._tilt()[0].T @ b.triad[0])[0] if release == 'torsion' else None
                assert max(_out_of_balance(s, normal)) < 1e-12
        assert s.E['ALLIE'] + s.E['ALLKE'] == pytest.approx(s.E['ALLWK'], rel=2e-3)
        f.append((s.fint.numpy() @ Q, s.mint.numpy() @ Q))
    for x, y in zip(*f):
        assert np.abs(x - y).max() < 1e-6 * np.abs(x).max()
    if rel is not None:
        m = s.mint @ b.triad[0].T @ b._tilt()[0]    # line of the nodes, then section axes
        assert float(m[torch.as_tensor(rel[0])].abs().max()) < 1e-7 * float(m.abs().max())


@pytest.mark.parametrize('kind', ['beam', 'fibre'])
def test_rigid_rotation_of_a_sheared_element(kind):
    r"""A sheared, bent and twisted element turned by one radian keeps its section forces and shear strains"""
    b = _block(kind, hardening=None) if kind == 'fibre' else _block(kind)
    w = np.array([0.5, -0.3, np.sqrt(1. - 0.34)])
    tt = np.linspace(0., 1., 4001)
    ang = np.where(tt < 0.5, 0., 0.5 - 0.5 * np.cos(2. * np.pi * (tt - 0.5)))
    X = np.array([[0., 0., 0.], [L, 0., 0.]])
    pres = []
    for i, x in enumerate(X):
        q = i * np.array(MIX) * np.minimum(2. * tt, 1.)[:, None]
        u = Rotation.from_rotvec(ang[:, None] * w).apply(x + q[:, :3]) - x
        for k in range(3):
            pres.append(Prescribed([i], (k,), 'displacement', 1., Amplitude('table', tt * T, u[:, k])))
            pres.append(Prescribed([i], (3 + k,), 'velocity', 1., Amplitude('table', tt * T, np.gradient(q[:, 3 + k] + ang * w[k], tt * T))))
    s = CrashSolver(CrashModel(X0=X, rot=np.ones(2, bool), blocks=[b], T=T, prescribed=pres))
    while s.t < 0.51 * T:
        s.step()
    a = [x.clone() for x in (b.F, b.M, b.gam)]
    assert float(b.gam.abs().min()) > 5e-3
    s.run()
    for x, y in zip(a, (b.F, b.M, b.gam)):
        assert float((x - y).abs().max()) < 2e-3 * float(x.abs().max())


def test_small_strains():
    r"""For small motions both options are the same element: difference proportional to the motion"""
    d = []
    for a in 1e-3, 1e-4:
        f = []
        for axes in 'section', 'chord':
            s = _solver(_block('beam', shear_axes=axes, twist_axial=False), a * np.array(SHR))
            s.run()
            f.append(s.fint[1].clone())
        d.append(float((f[0] - f[1]).abs().max() / f[1].abs().max()))
    assert d[0] < 1e-3 and d[1] == pytest.approx(0.1 * d[0], rel=0.05)


@pytest.mark.parametrize('kind', ['beam', 'fibre'])
def test_restart(kind, tmp_path):
    r"""A restart in the middle gives the same run bit for bit"""
    mk = lambda: _solver(_block(kind), MIX)
    s = mk()
    for _ in range(100):
        s.step()
    save_restart(s, tmp_path / 'a.rst')
    q = mk()
    load_restart(q, tmp_path / 'a.rst')
    for x in s, q:
        for _ in range(100):
            x.step()
    a, b = s.model.blocks[0], q.model.blocks[0]
    assert a.gam.abs().max() > 0. and torch.equal(a.gam, b.gam) and torch.equal(s.fint, q.fint) and torch.equal(s.mint, q.mint)


def test_option():
    r"""Unknown names are refused"""
    for kind in 'beam', 'fibre':
        with pytest.raises(ValueError, match='shear_axes'):
            _block(kind, shear_axes='normal')


def test_solve_releases():
    r"""The solver of the releases on a linear and a kinked function; it warns when it stops early"""
    K = torch.diag_embed(torch.tensor([[2., 1., 4., 1., 1., 1.]], dtype=torch.float64))
    one, x = torch.ones(1, dtype=torch.float64), torch.zeros((1, 6), dtype=torch.float64)
    c = torch.tensor([[1., -2., 3., 0., 0., 0.]], dtype=torch.float64)
    y = solve_releases(lambda r: (c - r / torch.diagonal(K, dim1=1, dim2=2), one), copy.copy(x), K, 1e-12, 5)
    assert torch.allclose(y, c * torch.diagonal(K, dim1=1, dim2=2), rtol=1e-14)
    soft = lambda r: (c - torch.where(r.abs() < 1., r, r.sign() + 0.1 * (r - r.sign())), one)
    y = solve_releases(soft, copy.copy(x), K, 1e-10, 60)
    assert y[0, :3].tolist() == pytest.approx([1., -11., 21.], rel=1e-8)
    with pytest.warns(UserWarning, match='released beam ends'):
        solve_releases(soft, copy.copy(x), K, 1e-10, 2)
