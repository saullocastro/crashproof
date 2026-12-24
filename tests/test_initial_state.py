r"""Tests of :mod:`crashproof.explicit.initial_state` (/INISHE, /INIBRI, state files)

The agreement with OpenRadioss (a plastically bent plate continued from its state file) is in
``verif/crash/initial/inishe_plate.py``.
"""
import numpy as np
import pytest
import torch

from crashproof.explicit import initial_state as ist
from crashproof.explicit.model import CrashModel, Prescribed
from crashproof.explicit.shell4 import Shell4, ShellQEPH, thickness_rule
from crashproof.explicit.shell3 import Shell3
from crashproof.explicit.plane_stress import (ElasticPlaneStress, J2JohnsonCookPlaneStress,
                                            JohnsonCookHardening)
from crashproof.explicit.hex8r import Hex8R, ElasticSolid
from crashproof.explicit.solver import CrashSolver

E, NU, RHO = 210., 0.3, 7.8e-6


def plate(nx=3, ny=2, a=30., b=20., t=1.0, mat=None, cls=Shell4, angle=0., N=5):
    x, y = np.meshgrid(np.linspace(0, a, nx + 1), np.linspace(0, b, ny + 1), indexing='ij')
    X = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    c, s = np.cos(angle), np.sin(angle)
    X = X @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    nid = np.arange(len(X)).reshape(nx + 1, ny + 1)
    conn = np.array([[nid[i, j], nid[i + 1, j], nid[i + 1, j + 1], nid[i, j + 1]]
                     for i in range(nx) for j in range(ny)])
    mat = ElasticPlaneStress(E, NU, RHO) if mat is None else mat
    blk = cls(conn, t, mat, N=N)
    blk.elem_id = 101 + np.arange(len(conn))
    blk.elem_kind = 'SHELL'
    return CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[blk], T=1.), nid


def f20(x):
    return '%20.13E' % x


def strs_f_text(eids, sig, ep, thick=0., en=(0., 0., 0., 0., 0.), kw='/INISHE/STRS_F'):
    r"""Cards of /INISHE/STRS_F with one point in the plane; sig (ne, N, 5), ep (ne, N)"""
    out = [kw]
    for e, s, p in zip(eids, sig, ep):
        out.append('%10d%10d%10d%s' % (e, s.shape[0], 1, f20(thick)))
        out.append(''.join(f20(v) for v in en))
        for k in range(s.shape[0]):
            out.append(f20(s[k, 0]) + f20(s[k, 1]) + f20(s[k, 2]))
            out.append(f20(s[k, 3]) + f20(s[k, 4]) + f20(p[k]))
    return out


def blocks_of(lines):
    r"""Split text lines into the keyword blocks of the deck reader"""
    out = []
    for line in lines:
        if line.startswith('/'):
            out.append({'keyword': line, 'lines': []})
        else:
            out[-1]['lines'].append(line)
    return out


# -----------------------------------------------------------------------------------------------
def test_parse_strs_f_thick_epsp():
    r"""``/INISHE/STRS_F``, ``THICK`` and ``EPSP_F`` cards give back the values written to them.

    Stresses and plastic strains to 1e-12 relative (14 significant digits in the cards). ``EPSP_F``
    and ``THICK`` replace the values of ``STRS_F``."""
    rng = np.random.default_rng(0)
    sig = rng.normal(size=(2, 5, 5)) * 0.1
    ep = rng.uniform(size=(2, 5)) * 0.01
    lines = strs_f_text([7, 9], sig, ep, thick=1.5, en=(1., 2., 3., 4., 5.))
    lines += ['/INISHE/THICK', '%10d%20s%s' % (7, '', f20(1.25)),
              '/INISHE/EPSP_F', '%10d%10d%10d%s' % (9, 5, 1, f20(0.)),
              ''.join(f20(v) for v in ep[1] * 2)]
    st = ist.parse_initial_state(blocks_of(lines))
    # 14 significant digits in the cards
    np.testing.assert_allclose(st.shell[('SHELL', 7)]['sig'][0], sig[0], rtol=1e-12, atol=1e-16)
    np.testing.assert_allclose(st.shell[('SHELL', 9)]['epsp'][0], 2 * ep[1], rtol=1e-12)
    assert st.thick[('SHELL', 7)] == 1.25 and st.thick[('SHELL', 9)] == 1.5
    np.testing.assert_array_equal(st.shell[('SHELL', 7)]['energy'], [1., 2., 3., 4., 5.])


def test_parse_multi_point_order():
    r"""With 4 in-plane and 2 thickness points the in-plane point runs fastest in
    ``/INISHE/STRS_F``.

    The stresses number the points, so that the order is checked exactly."""
    # npg = 4, npt = 2: the in-plane point runs fastest
    lines = ['/INISHE/STRS_F', '%10d%10d%10d%s' % (1, 2, 4, f20(1.)), f20(0.) * 2]
    for k in range(2):
        for i in range(4):
            lines += [f20(10 * k + i) + f20(0.) + f20(0.), f20(0.) + f20(0.) + f20(k)]
    st = ist.parse_initial_state(blocks_of(lines))
    s = st.shell[('SHELL', 1)]['sig']
    assert s.shape == (4, 2, 5)
    np.testing.assert_array_equal(s[:, 1, 0], [10, 11, 12, 13])
    np.testing.assert_array_equal(st.shell[('SHELL', 1)]['epsp'][2], [0, 1])


@pytest.mark.parametrize('cls', [Shell4, ShellQEPH])
def test_apply_round_trip_and_resultants(cls):
    r"""A random shell state is applied to the solver and written back to cards without loss.

    Thickness, stresses and plastic strains equal the input, and the resultants are the
    thickness integrals `t \sum w^N_k \sigma_k` and `t^2 \sum w^M_k \sigma_k` (1e-14 absolute). The
    internal energy is the membrane plus bending energy of the cards. The state written by
    ``write_inishe`` and read again equals the input to 1e-14."""
    model, _ = plate(cls=cls)
    rng = np.random.default_rng(1)
    ne = len(model.blocks[0].conn)
    sig = rng.normal(size=(ne, 5, 5)) * 0.05
    sig[..., 3:] = sig[:, :1, 3:]                        # transverse shear constant through t
    ep = rng.uniform(size=(ne, 5)) * 0.02
    mat = J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(a=0.3, b=0.5, n=0.3))
    model.blocks[0].material = mat
    lines = strs_f_text(model.blocks[0].elem_id, sig, ep, thick=1.2,
                        en=(0.5, 0.25, 0.01, -0.02, 0.03))
    st = ist.parse_initial_state(blocks_of(lines))
    assert ist.apply_to_model(model, st) == ne
    s = CrashSolver(model)
    info = ist.apply_to_solver(s, st)
    b = model.blocks[0]
    assert torch.allclose(b.thk, torch.full((ne,), 1.2, dtype=torch.float64))
    np.testing.assert_allclose(b.sig.numpy(), sig[..., :3], rtol=0, atol=1e-14)
    np.testing.assert_allclose(b.sv[..., 0].numpy(), ep, rtol=0, atol=1e-15)
    np.testing.assert_allclose(b.tau.numpy(), sig[:, 0, [4, 3]], atol=1e-14)
    z, wN, wM = thickness_rule(5)
    np.testing.assert_allclose(b.Nres.numpy(), 1.2 * np.einsum('k,ekj->ej', wN, sig[..., :3]),
                               atol=1e-14)
    np.testing.assert_allclose(b.Mres.numpy(), 1.44 * np.einsum('k,ekj->ej', wM, sig[..., :3]),
                               atol=1e-14)
    # energy = Em + Eb per element (what OpenRadioss reports)
    assert info['E0'] == pytest.approx(0.75 * ne, rel=1e-14)
    assert s.E['ALLIE'] == pytest.approx(0.75 * ne, rel=1e-14)
    if cls is Shell4:
        np.testing.assert_allclose(b.hgf.numpy(), np.tile([0.01, -0.02, 0.03], (ne, 1)))
    # round trip: solver -> cards -> state -> solver
    back = ist.state_from_solver(s)
    txt = ist.write_inishe(back)
    st2 = ist.parse_initial_state(blocks_of(txt.splitlines()))
    for k, rec in st2.shell.items():
        e = k[1] - 101
        np.testing.assert_allclose(rec['sig'][0, :, :3], sig[e, :, :3], atol=1e-14)
        np.testing.assert_allclose(rec['sig'][0, :, 3:], sig[e, :, 3:], atol=1e-14)
        np.testing.assert_allclose(rec['epsp'][0], ep[e], atol=1e-14)
        assert st2.thick[k] == pytest.approx(1.2, rel=1e-13)


def test_elastic_energy_and_equilibrium_of_uniform_membrane_prestress():
    r"""Uniform membrane pre-stress of a free plate: equilibrium and closed-form elastic energy.

    The energy is `A t (\sigma_1^2 + \sigma_2^2 - 2\nu\sigma_1\sigma_2 + 2(1+\nu)\sigma_{12}^2) /
    2E` (1e-13 relative) and the force on the edge `x = a` is `\sigma_1 t b` (1e-12). The forces
    vanish at the interior nodes and sum to zero (round-off)."""
    # a free plate with a uniform membrane stress: the internal forces vanish at interior
    # nodes and sum to zero; the energy is A t (s1^2 + s2^2 - 2 nu s1 s2 + 2 (1 + nu) s12^2) / 2E
    model, nid = plate(nx=4, ny=4, a=40., b=40.)
    ne = len(model.blocks[0].conn)
    s1, s2, s12 = 0.1, -0.05, 0.03
    sig = np.zeros((ne, 5, 5))
    sig[..., 0], sig[..., 1], sig[..., 2] = s1, s2, s12
    st = ist.parse_initial_state(blocks_of(strs_f_text(model.blocks[0].elem_id, sig,
                                                       np.zeros((ne, 5)))))
    s = CrashSolver(model)
    info = ist.apply_to_solver(s, st, energy='elastic')
    w = (s1 ** 2 + s2 ** 2 - 2 * NU * s1 * s2 + 2 * (1 + NU) * s12 ** 2) / (2 * E)
    assert info['E0'] == pytest.approx(40. * 40. * 1. * w, rel=1e-13)
    inner = nid[1:-1, 1:-1].ravel()
    f = s.fint.numpy()
    assert np.abs(f[inner]).max() < 1e-14
    assert np.abs(f.sum(0)).max() < 1e-13
    assert np.abs(s.a.numpy()[inner]).max() < 1e-8
    # boundary forces: s1 t b on the edge x = a
    assert -f[nid[-1], 0].sum() == pytest.approx(-s1 * 40. * 1.0, rel=1e-12)


@pytest.mark.parametrize('membrane, bending, dt_factor, nsteps, rtol', [
    (0., 0.1, 0.9, 400, 1e-3),
    (0.02, 0., 0.1, 900, 2e-3)])
def test_energy_balance_of_released_prestress(membrane, bending, dt_factor, nsteps, rtol):
    r"""A clamped elastic plate released from a bending or membrane pre-stress keeps its energy.

    Internal plus kinetic energy minus external work stays the initial elastic energy to 1e-3
    (bending) and 2e-3 (membrane, at a tenth of the stable step: the balance of central differences
    holds only to `O((\omega \Delta t)^2)`). More than 5 % of the energy is kinetic at the end."""
    # elastic plate, edge x = 0 clamped, pre-stress released at t = 0: ALLIE + ALLKE stays E0.
    # A membrane pre-stress unloads the edge elements within one increment; the balance of
    # central differences then holds to O((omega dt)^2) only (-4e-2 at dt_factor 0.9, -7e-3 at
    # 0.3, -1e-3 at 0.1), hence the small increment of the membrane case
    model, nid = plate(nx=4, ny=2, a=40., b=20.)
    model.prescribed = [Prescribed(nid[0], tuple(range(6)), 'fixed')]
    model.dt_factor = dt_factor
    ne = len(model.blocks[0].conn)
    z, _, _ = thickness_rule(5)
    sig = np.zeros((ne, 5, 5))
    sig[..., 0] = membrane + bending * z[None, :]
    st = ist.parse_initial_state(blocks_of(strs_f_text(model.blocks[0].elem_id, sig,
                                                       np.zeros((ne, 5)))))
    s = CrashSolver(model)
    info = ist.apply_to_solver(s, st, energy='elastic')
    E0 = info['E0']
    assert s.E['ALLKE'] == 0.
    for _ in range(nsteps):
        s.step()
    tot = s.E['ALLIE'] + s.E['ALLKE'] - s.E['ALLWK']
    assert s.E['ALLKE'] > 0.05 * E0
    assert tot == pytest.approx(E0, rel=rtol)


def test_global_stress_rotated_to_element_frame():
    r"""Global stresses (``STRS_F_GLOB``) on a plate turned by 90 degrees about z.

    The global `\sigma_{XX}` becomes the element `\sigma_{22}`, `\sigma_{11}` is zero and the shear
    stress keeps its magnitude; its sign is not checked (1e-14 absolute)."""
    # plate rotated by 90 degrees about z: a global sigma_XX is the element sigma_22
    model, _ = plate(angle=np.pi / 2)
    ne = len(model.blocks[0].conn)
    lines = ['/INISHE/STRS_F_GLOB']
    for e in model.blocks[0].elem_id:
        lines += ['%10d%10d%10d%s' % (e, 5, 1, f20(0.)), f20(0.) * 5]
        for k in range(5):
            lines += [f20(0.1) + f20(0.) + f20(0.), f20(0.02) + f20(0.) + f20(0.) + f20(0.) + f20(k)]
    st = ist.parse_initial_state(blocks_of(lines))
    s = CrashSolver(model)
    ist.apply_to_solver(s, st)
    b = model.blocks[0]
    np.testing.assert_allclose(b.sig[..., 1].numpy(), 0.1, atol=1e-14)
    np.testing.assert_allclose(b.sig[..., 0].numpy(), 0., atol=1e-14)
    np.testing.assert_allclose(b.sig[..., 2].abs().numpy(), 0.02, atol=1e-14)


def test_shell3_and_epsp_per_element():
    r"""``/INISH3/EPSP`` and ``/INISH3/THICK`` set the plastic strain of all points and the
    thickness.

    One triangle, values compared with those of the cards."""
    x = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0]], float)
    mat = J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(a=0.3, b=0.5, n=0.3))
    blk = Shell3(np.array([[0, 1, 2]]), 1.0, mat, N=3)
    blk.elem_id, blk.elem_kind = np.array([5]), 'SH3N'
    model = CrashModel(X0=x, rot=np.ones(3, bool), blocks=[blk])
    lines = ['/INISH3/EPSP', '%10d%20s%s' % (5, '', f20(0.07)), '/INISH3/THICK',
             '%10d%20s%s' % (5, '', f20(0.8))]
    st = ist.parse_initial_state(blocks_of(lines))
    ist.apply_to_model(model, st)
    s = CrashSolver(model)
    ist.apply_to_solver(s, st)
    np.testing.assert_allclose(blk.sv[0, :, 0].numpy(), 0.07)
    assert float(blk.thk[0]) == 0.8


def test_inibri_global_and_local():
    r"""Global stress of ``/INIBRI/STRS_FGLO`` on a cube: element state and closed-form elastic
    energy.

    The global stress is stored unchanged and the local one is `\boldsymbol E^T \boldsymbol\sigma
    \boldsymbol E` in the element frame (1e-15 absolute). The energy is `V \boldsymbol\sigma :
    \boldsymbol\varepsilon / 2` (1e-12 relative) and the nodal forces sum to zero."""
    X = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float) * 2.
    blk = Hex8R(np.arange(8)[None], ElasticSolid(E, NU, RHO))
    blk.elem_id, blk.elem_kind = np.array([3]), 'BRICK'
    model = CrashModel(X0=X, blocks=[blk])
    sg = [0.1, -0.02, 0.03, 0.01, 0.0, -0.04]
    lines = ['/INIBRI/STRS_FGLO', '%10d%10d%10d%10d' % (3, 1, 8, 1), f20(0.) + f20(RHO),
             f20(sg[0]) + f20(sg[1]) + f20(sg[2]), f20(sg[3]) + f20(sg[4]) + f20(sg[5]), f20(0.)]
    st = ist.parse_initial_state(blocks_of(lines))
    s = CrashSolver(model)
    info = ist.apply_to_solver(s, st)
    np.testing.assert_allclose(blk.sig[0].numpy(), sg, atol=1e-15)
    Ef = blk.E0[0].numpy()
    S = np.array([[sg[0], sg[3], sg[5]], [sg[3], sg[1], sg[4]], [sg[5], sg[4], sg[2]]])
    L = Ef.T @ S @ Ef
    np.testing.assert_allclose(blk.sig_loc[0].numpy(), [L[0, 0], L[1, 1], L[2, 2], L[0, 1],
                                                        L[1, 2], L[0, 2]], atol=1e-15)
    C = np.linalg.inv(np.array([[1, -NU, -NU], [-NU, 1, -NU], [-NU, -NU, 1]]) / E)
    eps = np.linalg.solve(C, sg[:3])
    w = 0.5 * np.dot(sg[:3], eps) + (1 + NU) / E * np.sum(np.square(sg[3:]))
    assert info['E0'] == pytest.approx(8. * w, rel=1e-12)
    # pre-stressed cube: the nodal forces sum to zero
    assert np.abs(s.fint.numpy().sum(0)).max() < 1e-14


def test_state_file(tmp_path):
    r"""A state file with comments gives the thickness, coordinates, stresses and plastic strain
    typed in it."""
    txt = """#RADIOSS STATE FILE
/BEGIN
P
      2024         0
/SHELL/         1
#  SHELLID      NOD1      NOD2      NOD3      NOD4                                THK
       101         1         2         3         4                               1.1000000000000E+00
/NODE
#    NODID               XCOOR               YCOOR               ZCOOR
         1 0.0000000000000E+00 0.0000000000000E+00 0.5000000000000E+00
/INISHE/STRS_F
#  comment
       101         1         1 1.1000000000000E+00
 1.0000000000000E+00 2.0000000000000E+00 0.0000000000000E+00 0.0000000000000E+00 0.0000000000000E+00
 5.0000000000000E-02 1.0000000000000E-02-2.0000000000000E-02
 0.0000000000000E+00 0.0000000000000E+00 3.0000000000000E-03
#ENDDATA
"""
    p = tmp_path / 'A_0001.sta'
    p.write_text(txt)
    st = ist.read_state_file(str(p))
    assert st.thick[('SHELL', 101)] == 1.1
    np.testing.assert_array_equal(st.nodes[1], [0., 0., 0.5])
    np.testing.assert_allclose(st.shell[('SHELL', 101)]['sig'][0, 0], [0.05, 0.01, -0.02, 0, 0])
    np.testing.assert_allclose(st.shell[('SHELL', 101)]['epsp'][0], [3e-3])
    # the thickness of the element cards alone (columns 81-100, as the engine writes them; case cards of
    # verif/crash/conventions), before the /INISHE cards give theirs
    tri = '/SH3N/         1\n#   SH3NID\n' + ''.join('%10d' % k for k in (102, 1, 2, 3)) + ' ' * 40 + ' 1.2345678901235E+00\n'
    p.write_text(txt.split('/INISHE')[0] + tri + '#ENDDATA\n')
    st = ist.read_state_file(str(p))
    assert st.thick == {('SHELL', 101): 1.1, ('SH3N', 102): 1.2345678901235}


def test_nodal_to_element_thickness():
    r"""The element thickness is the mean over the distinct nodes: 4 for a quadrilateral, 3 for a
    triangle."""
    conn = np.array([[0, 1, 2, 3], [1, 4, 5, 5]])
    t = np.array([1., 2., 3., 4., 5., 6.])
    np.testing.assert_allclose(ist.nodal_to_element_thickness(conn, t), [2.5, (2 + 5 + 6) / 3])
