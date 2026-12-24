r"""Layered sections (:mod:`crashproof.explicit.composite`) in the shell blocks
:class:`~crashproof.explicit.shell4.Shell4`, :class:`~crashproof.explicit.shell4.ShellQEPH` and
:class:`~crashproof.explicit.shell3.Shell3`.

The shell interface of the section: the points through the thickness come from the section, the
ply axes are fixed from the initial element frame (``bind``), the characteristic length
`\sqrt{A}` reaches the ply material and the transverse shear uses the section stiffness ``Gts``.
Checked on the distorted 4 x 4 patch mesh (quadrilaterals, and the same mesh cut into triangles)
with element axes that differ from element to element: a uniform membrane strain increment, a
uniform curvature increment and a uniform transverse shear give in every element the resultants
of classical lamination theory for the unsymmetric [0/90/45/-45] laminate (plies along the
global x axis, Gauss points: exact) rotated into the element axes, and the forces cancel at the
interior nodes. Finally, a whole run of the solver (ShellQEPH, smooth ramp of a uniform membrane
strain and curvature prescribed at all nodes) ends on the same resultants, and its internal
energy is the CLT strain energy.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.composite import (LayeredSection, OrthotropicPlaneStress, Ply,  # noqa: E402
                                         reduced_stiffness, rotate_strain, rotate_stress,
                                         transformed_stiffness)
from crashproof.explicit.model import Amplitude, CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.shell3 import Shell3  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ShellQEPH  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

E1, E2, NU12, G12, G13, G23, RHO = 140000., 10000., 0.3, 5000., 5000., 3500., 1.6e-9
LAM = [0., 90., 45., -45.]
T = 2.0


def ortho():
    return OrthotropicPlaneStress(E1, E2, NU12, G12, RHO, G13=G13, G23=G23)


def section(npt=2):
    return LayeredSection([Ply(T / 4, a, ortho(), npt) for a in LAM], rule='gauss')


def abd_global():
    r"""CLT ABD (6, 6) of [0/90/45/-45], plies from the global x axis"""
    Q = reduced_stiffness(E1, E2, NU12, G12)
    h = T / len(LAM)
    A, B, D = np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3))
    for k, a in enumerate(LAM):
        Qb = transformed_stiffness(Q, math.radians(a))
        z0, z1 = -T / 2 + k * h, -T / 2 + (k + 1) * h
        A += Qb * (z1 - z0)
        B += Qb * (z1 ** 2 - z0 ** 2) / 2
        D += Qb * (z1 ** 3 - z0 ** 3) / 3
    return np.block([[A, B], [B, D]])


def gts_global():
    r"""Section transverse shear stiffness (2, 2) in global x, y"""
    G = np.zeros((2, 2))
    for a in LAM:
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        Tm = np.array([[c, s], [-s, c]])
        G += 0.25 * Tm.T @ np.diag([G13, G23]) @ Tm
    return G


class _State:
    """Minimal stand-in for the solver in direct calls of ``forces``"""

    def __init__(self, X0, u, v, w):
        tt = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)
        self.X0, self.u, self.v, self.w = tt(X0), tt(u), tt(v), tt(w)
        self.nn = len(X0)
        self.dev, self.dtype = torch.device('cpu'), torch.float64
        self.fint = torch.zeros(self.nn, 3, dtype=torch.float64)
        self.mint = torch.zeros(self.nn, 3, dtype=torch.float64)


def _mesh(tri):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    'verif', 'crash', 'shell4'))
    from cases import plate
    X, conn, edge = plate(4, 20., 0.15)
    if tri:
        conn = np.concatenate((conn[:, [0, 1, 2]], conn[:, [0, 2, 3]]))
    return X, conn, edge


KINDS = {'shell4': (Shell4, dict(rotation_correction='none', hm=0., hf=0., hr=0.), False),
         'qeph': (ShellQEPH, dict(dm=0., dn=0.), False),
         'shell3': (Shell3, dict(ish3n=1), True)}


def _setup(kind, sec, **kw):
    cls, opts, tri = KINDS[kind]
    X, conn, edge = _mesh(tri)
    b = cls(conn, T, sec, **{**opts, **kw})
    b.setup(_State(X, 0 * X, 0 * X, 0 * X))
    return b, X, edge


def _frames(b, X):
    R = b.geometry(torch.as_tensor(X)[b.c])[0]
    assert float(R[:, 2, 2].min()) > 0.999          # normals along +z
    a = torch.atan2(R[:, 0, 1], R[:, 0, 0])
    return R, torch.cos(a), torch.sin(a)


@pytest.mark.parametrize('kind', list(KINDS))
def test_points_and_bind(kind):
    r"""The shell takes the section points (N ignored) and binds the section to its initial
    frames: ``psi`` is minus the angle of `\boldsymbol{e}_1` from global x"""
    sec = section(npt=3)
    b, X, _ = _setup(kind, sec, N=5)
    assert b.N == sec.N == 12
    assert np.allclose(b.zeta.numpy(), sec.zeta) and np.allclose(b.wM.numpy(), sec.wM)
    _, c, s = _frames(b, X)
    assert torch.allclose(torch.cos(sec.psi), c, atol=1e-14)
    assert torch.allclose(torch.sin(sec.psi), -s, atol=1e-14)
    assert tuple(sec.Gts.shape) == (b.ne, 2, 2)


@pytest.mark.parametrize('kind', list(KINDS))
def test_membrane_patch_against_clt(kind):
    r"""Uniform membrane strain increment: ``N = A eps`` and ``M = B eps`` (CLT, rotated into
    each element frame) to 1e-10, forces cancel at the interior nodes"""
    sec = section()
    b, X, edge = _setup(kind, sec)
    G = np.array([[1e-3, 4e-4, 0.], [-2e-4, -5e-4, 0.], [0., 0., 0.]])
    dt = 1e-9
    s = _State(X, 0 * X, X @ G.T, 0 * X)      # increments of 1e-12: no geometric terms
    b.forces(s, dt)
    eps = dt * np.array([G[0, 0], G[1, 1], G[0, 1] + G[1, 0]])
    K = abd_global()
    _, c, sn = _frames(b, X)
    Nexp = rotate_stress(torch.as_tensor(K[:3, :3] @ eps).expand(b.ne, 3), c, sn)
    Mexp = rotate_stress(torch.as_tensor(K[3:, :3] @ eps).expand(b.ne, 3), c, sn)
    sc = float(Nexp.abs().max())
    assert float((b.Nres - Nexp).abs().max()) < 1e-10 * sc
    assert float((b.Mres - Mexp).abs().max()) < 1e-10 * sc * T
    inner = [k for k in range(len(X)) if k not in set(edge)]
    f = s.fint.numpy()
    assert np.abs(f[inner]).max() < 1e-10 * np.abs(f).max()


@pytest.mark.parametrize('kind', list(KINDS))
def test_bending_patch_against_clt(kind):
    r"""Uniform curvature increment (angular velocities omega_y = k1 x + k3 y,
    omega_x = -k2 y; transverse shear off): ``M = D kappa`` and ``N = B kappa`` to 1e-10,
    moments cancel at the interior nodes"""
    sec = section()
    b, X, edge = _setup(kind, sec, shear_factor=0.)
    k1, k2, k3 = 1e-3, -4e-4, 3e-4
    w = np.zeros_like(X)
    w[:, 1] = k1 * X[:, 0] + k3 * X[:, 1]
    w[:, 0] = -k2 * X[:, 1]
    s = _State(X, 0 * X, 0 * X, w)
    b.forces(s, 1.0)
    kap = np.array([k1, k2, k3])
    K = abd_global()
    _, c, sn = _frames(b, X)
    Mexp = rotate_stress(torch.as_tensor(K[3:, 3:] @ kap).expand(b.ne, 3), c, sn)
    Nexp = rotate_stress(torch.as_tensor(K[:3, 3:] @ kap).expand(b.ne, 3), c, sn)
    sc = float(Mexp.abs().max())
    assert float((b.Mres - Mexp).abs().max()) < 1e-10 * sc
    assert float((b.Nres - Nexp).abs().max()) < 1e-10 * sc / T
    inner = [k for k in range(len(X)) if k not in set(edge)]
    mm = s.mint.numpy()
    assert np.abs(mm[inner]).max() < 1e-10 * np.abs(mm).max()


@pytest.mark.parametrize('kind', list(KINDS))
def test_transverse_shear_uses_section_stiffness(kind):
    r"""Uniform transverse shear (v_z = a x + b y, no rotation): ``Q = k t Gts gamma`` with the
    ply-weighted stiffness of the section, rotated into each element frame"""
    sec = section()
    b, X, _ = _setup(kind, sec)
    ga = np.array([2e-4, -3e-4])
    v = np.zeros_like(X)
    v[:, 2] = X[:, :2] @ ga
    dt = 1e-6
    b.forces(_State(X, 0 * X, v / dt, 0 * X), dt)
    R, _, _ = _frames(b, X)
    Qg = b.kshear * T * gts_global() @ ga
    Qexp = torch.einsum('eij,j->ei', R[:, :2, :2], torch.as_tensor(Qg))
    assert float((b.Qres - Qexp).abs().max()) < 1e-10 * float(Qexp.abs().max())


class _RecordingPly(OrthotropicPlaneStress):
    """Orthotropic ply that records the characteristic length it receives"""
    seen = None

    def update(self, deps, sig_old, sv, dt, epsd=None, charlen=None):
        _RecordingPly.seen = charlen
        return super().update(deps, sig_old, sv, dt, epsd=epsd)


@pytest.mark.parametrize('kind', list(KINDS))
def test_charlen_reaches_the_ply(kind):
    r"""``charlen`` = `\sqrt{A}` of the element at every point of its ply"""
    m = _RecordingPly(E1, E2, NU12, G12, RHO, G13=G13, G23=G23)
    sec = LayeredSection([Ply(1., a, m, 2) for a in LAM], rule='gauss')
    b, X, _ = _setup(kind, sec)
    _RecordingPly.seen = None
    b.forces(_State(X, 0 * X, 0 * X, 0 * X), 1e-6)
    A = b.A0.abs()
    assert _RecordingPly.seen is not None
    assert torch.allclose(_RecordingPly.seen.reshape(b.ne, -1),
                          A.sqrt()[:, None].expand(b.ne, sec.N), rtol=1e-13)


def test_qeph_run_ends_on_clt_resultants_and_energy():
    r"""A solver run of ``ShellQEPH`` ends on the resultants and the strain energy of lamination
    theory.

    A uniform membrane strain and curvature (displacements and rotations of every node, small) are
    ramped by a smooth step. The final resultants are the CLT ones (5e-4: the geometric terms of the
    corotational update) and the internal energy is ``A_tot (eps, kappa) . ABD (eps, kappa) / 2``
    (1e-3)."""
    sec = section()
    X, conn, _ = _mesh(False)
    b = ShellQEPH(conn, T, sec, dm=0., dn=0.)
    eps = np.array([2e-5, -1e-5, 1.5e-5])
    kap = np.array([1e-6, -5e-7, 4e-7])
    x, y = X[:, 0], X[:, 1]
    # u = eps x (membrane), w = -(k1 x^2 + k2 y^2 + k3 x y)/2, theta_x = w_y, theta_y = -w_x
    ux = eps[0] * x + 0.5 * eps[2] * y
    uy = eps[1] * y + 0.5 * eps[2] * x
    w = -0.5 * (kap[0] * x * x + kap[1] * y * y + kap[2] * x * y)
    thx = -(kap[1] * y + 0.5 * kap[2] * x)
    thy = kap[0] * x + 0.5 * kap[2] * y
    val = np.stack((ux, uy, w, thx, thy, 0 * x), 1)
    Tend = 2e-3
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[b], T=Tend, dt_factor=0.5,
                   prescribed=[Prescribed(np.arange(len(X)), (0, 1, 2, 3, 4, 5), 'displacement',
                                          val, Amplitude('smooth', T=0.8 * Tend))])
    s = CrashSolver(m)
    while s.t < Tend * (1 - 1e-12):
        s.step()
    K = abd_global()
    NM = K @ np.concatenate((eps, kap))
    _, c, sn = _frames(b, X)
    Nexp = rotate_stress(torch.as_tensor(NM[:3]).expand(b.ne, 3), c, sn)
    Mexp = rotate_stress(torch.as_tensor(NM[3:]).expand(b.ne, 3), c, sn)
    assert float((b.Nres - Nexp).abs().max()) < 5e-4 * float(Nexp.abs().max())
    assert float((b.Mres - Mexp).abs().max()) < 5e-4 * float(Mexp.abs().max())
    U = 0.5 * float(b.A0.abs().sum()) * float(np.concatenate((eps, kap)) @ NM)
    assert abs(float(b.eint.sum()) - U) < 1e-3 * U


def test_layered_section_wave_speed_is_openradioss_global_material():
    r"""The wave speed of a soft-core sandwich is that of the layered shell of OpenRadioss.

    Skins 0/90 of 0.15 (E1 = 40, E2 = 10), core 2 x 0.35 of E = 3. ``E`` is the thickness-weighted
    plane-stress modulus `\sum h_k A_{11,k}` and the wave speed `\sqrt{E/\rho}` equals 0.9 L / dt of
    the OpenRadioss run of this section (``/PROP/SH_SANDW`` + ``/MAT/COMPSH``, one 10 x 10 element:
    dt = 2.552569e-3) to 1e-6, the digits of dt. The speed of the stiffest ply is 1.67 times larger.
    """
    skin = OrthotropicPlaneStress(40., 10., 0.3, 4., 1.6e-6)
    core = OrthotropicPlaneStress(3., 3., 0.35, 1.1, 1e-6)
    sec = LayeredSection([Ply(0.15, 0., skin), Ply(0.35, 0., core), Ply(0.35, 0., core),
                          Ply(0.15, 90., skin)])
    a11 = 0.3 * 40. / (1. - 0.3 * 0.075) + 0.7 * 3. / (1. - 0.35 ** 2)
    assert abs(sec.E - a11) < 1e-12 * a11
    assert abs(sec.rho - 1.18e-6) < 1e-18
    c_or = 0.9 * 10. / 2.552569e-3
    assert abs(math.sqrt(sec.E / sec.rho) / c_or - 1.) < 1e-6
