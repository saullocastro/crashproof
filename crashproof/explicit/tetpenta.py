r"""
Tetrahedra and pentahedra of the general explicit solver (:mod:`crashproof.explicit.tetpenta`)
==============================================================================================

.. currentmodule:: crashproof.explicit.tetpenta

Element blocks of :class:`crashproof.explicit.solver.CrashSolver` for meshes of tetrahedra and
wedges, with the block interface of :class:`crashproof.explicit.hex8r.Hex8R` (``setup``,
``masses``, ``stable_dt``, ``stable_dt_current``, ``forces``, ``eint``, ``active`` ...) and the
material interface of :mod:`crashproof.explicit.solid_materials` (elastic, J2/Johnson-Cook,
tabulated, failure wrappers of :mod:`crashproof.explicit.failure`):

* :class:`Tet4`: four-node linear tetrahedron, one point (constant strain; Abaqus C3D4,
  OpenRadioss ``/TETRA4`` with ``Itetra4 = 1000``), with the average nodal pressure option
  against volumetric locking (``pressure = 'nodal'``; OpenRadioss ``Itetra4 = 3``).
* :class:`Tet10M`: ten-node *composite* tetrahedron of Thoutireddy, Molinari, Repetto and Ortiz
  (2002): twelve linear sub-tetrahedra, a linear strain field obtained by `L^2` projection,
  four points, positive lumped masses. A modified ten-node tetrahedron for explicit dynamics in
  the sense of Abaqus C3D10M, but **not** the Abaqus formulation, whose details are not
  published (see the Notes of :class:`Tet10M`).
* :class:`Penta6`: six-node wedge (Abaqus C3D6 node numbering), six points (three triangle
  points times two axial points) with the mean dilatation (B-bar) of
  Hughes (1980): no hourglass modes, no hourglass parameter.

:func:`external_faces` gives the outer faces of a block as contact segments
(:class:`crashproof.explicit.contact.Surface`), :func:`brick_to_tet_penta` turns degenerated
eight-node bricks into tetrahedra and wedges.

Hyperelastic materials (``uses_F``, :mod:`crashproof.explicit.hyperelastic`) get the
deformation gradient of each point (:meth:`_PointSolid.deformation_gradient`; with the mean
dilatation the `\bar{\boldsymbol F}`), and the time step on the current geometry follows their
effective tangent modulus (``wave_modulus_points``).

All blocks are vectorised over the elements in torch (``float64``, CPU or CUDA); compiled
versions (C++/OpenMP and CUDA, equal to these to round-off) are
:class:`~crashproof.explicit.fused_solid.FusedTet4`,
:class:`~crashproof.explicit.fused_solid.FusedTet10M` and
:class:`~crashproof.explicit.fused_solid.FusedPenta6` (``fuse_model``). Units are those of the
model.
"""
import math

import numpy as np
import torch

from ..hex8 import det3
from .determinism import index_add
from .step_bound import point_solid
from .hex8r import _adjugate, _rotation, _voigt, _tensor, _stress_voigt, _rotate_sv

__all__ = ['Tet4', 'Tet10M', 'Penta6', 'external_faces', 'face_stiffness', 'brick_to_tet_penta',
           'box_mesh',
           'TET10_EDGES', 'TET10_SUBTETS']

#: Corner pairs of the mid-edge nodes 5-10 of the ten-node tetrahedron (0-based), the order of
#: Abaqus C3D10/C3D10M (Abaqus Theory Guide, Triangular, tetrahedral, and wedge elements).
TET10_EDGES = np.array([[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]])

#: The twelve sub-tetrahedra of :class:`Tet10M` (node 10 is the centre node, the mean of the
#: six mid-edge nodes): four corner tetrahedra, then the octahedron of the mid-edge nodes cut
#: into eight tetrahedra with the centre node. Positively oriented for a positive parent.
TET10_SUBTETS = np.array([[0, 4, 6, 7], [1, 5, 4, 8], [2, 6, 5, 9], [3, 8, 7, 9],
                          [4, 6, 7, 10], [4, 8, 5, 10], [6, 5, 9, 10], [7, 9, 8, 10],
                          [4, 5, 6, 10], [4, 7, 8, 10], [6, 9, 7, 10], [5, 8, 9, 10]])

# outward faces (nodes counter-clockwise seen from outside) of positive elements
_TET_FACES = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
_PENTA_TRI = np.array([[0, 2, 1], [3, 4, 5]])
_PENTA_QUAD = np.array([[0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5]])


def _bary_nodes_tet10():
    r"""Barycentric coordinates (11, 4) of the corner, mid-edge and centre nodes"""
    L = np.zeros((11, 4))
    L[:4] = np.eye(4)
    for k, (a, b) in enumerate(TET10_EDGES):
        L[4 + k] = 0.5 * (np.eye(4)[a] + np.eye(4)[b])
    L[10] = L[4:10].mean(0)
    return L


def _tet10_tables():
    r"""Constant tables of the composite tetrahedron

    Returns ``P`` (4, 12) the projection operator at the points without the metric (see
    :class:`Tet10M`), ``msab`` (12, 4, 4), ``rs`` (12, 4) and ``lam_g`` (4, 4)."""
    L = _bary_nodes_tet10()
    msab = np.zeros((12, 4, 4))
    rs = np.zeros((12, 4))
    for k, s in enumerate(TET10_SUBTETS):
        Ls = L[s]                                           # (4 vertices, 4 lambdas)
        rs[k] = Ls.mean(0)                                  # mean of lambda_a over the sub-tet
        # exact mean of lambda_a lambda_b over a tetrahedron with linear lambdas
        msab[k] = (Ls.T @ Ls + np.outer(Ls.sum(0), Ls.sum(0))) / 20.
    a, b = 0.5854101966249685, 0.1381966011250105         # 4-point rule, degree 2
    lam_g = np.full((4, 4), b)
    np.fill_diagonal(lam_g, a)
    return msab, rs, lam_g


# ---------------------------------------------------------------------------------------------
class _PointSolid:
    r"""Common machinery of the solid blocks with ``ng`` points (see :class:`Tet4`)

    A subclass defines ``nen``, ``ng``, ``elem_type``, ``_geom(xe)`` returning a dict with ``B``
    (ne, ng, nen, 3) the point gradient vectors (`\boldsymbol B_{gI} = W_g \nabla N_{gI}`),
    ``W`` (ne, ng) the point volumes, ``ok`` (ne,) positive sub-volumes; ``_mass_fractions(x0)``
    (ne, nen) the lumped mass per unit density; and ``_corner_jacobian(xe)`` (ne, 3, 3) for the
    corotational frame.
    """
    nen = ng = 0
    elem_type = 'other'
    #: bound of the time step: 'standard', 'element' or 'auto' (:mod:`crashproof.explicit.step_bound`)
    dt_bound = 'standard'

    _keep_increment, _inc = False, None

    def __init__(self, conn, material, stress_update='jaumann', bulk_viscosity=(0.06, 1.2),
                 bv_form='abaqus', volumetric='point', erosion='any', bv_energy='end'):
        self.conn = np.asarray(conn, dtype=np.int64).reshape(-1, self.nen)
        self.ne = len(self.conn)
        self.material = material
        if stress_update not in ('corotational', 'jaumann'):
            raise ValueError(stress_update)
        if bv_form not in ('radioss', 'abaqus'):
            raise ValueError(bv_form)
        if volumetric not in ('point', 'mean'):
            raise ValueError(volumetric)
        if erosion not in ('any', 'all'):
            raise ValueError(erosion)
        self.stress_update, self.bv_form, self.volumetric = stress_update, bv_form, volumetric
        self.erosion = erosion
        if bv_energy not in ('end', 'trapezoid'):
            raise ValueError('bv_energy must be end or trapezoid')
        self.bv_energy = bv_energy
        self.b_lin, self.b_quad = (float(x) for x in bulk_viscosity)

    # -----------------------------------------------------------------------------------------
    def setup(self, solver):
        r"""Create the state tensors on the device of ``solver`` (``solver.dev``, ``.dtype``)"""
        dev, dt = solver.dev, solver.dtype
        self.dev, self.dtype, self.nn = dev, dt, solver.nn
        ne, ng = self.ne, self.ng
        self.c = torch.as_tensor(self.conn, device=dev)
        self._tables(dev, dt)
        self.X0 = solver.X0
        x0 = solver.X0[self.c]
        g = self._geom(x0)
        if not bool(g['ok'].all()):
            raise ValueError('%s: elements with non-positive initial volume: %s'
                             % (type(self).__name__,
                                torch.nonzero(~g['ok']).flatten()[:10].tolist()))
        self.V0 = g['W'].sum(1)
        self.V = self.V0.clone()
        if getattr(self.material, 'uses_F', False):     # hyperelastic: F = sum x_a grad_X N_a
            self._gradX = g['B'] / g['W'][:, :, None, None]
        self.mfrac = self._mass_fractions(x0)                                    # (ne, nen)
        self.J0i = torch.linalg.inv(self._corner_jacobian(x0))
        mat = self.material
        nsv = int(getattr(mat, 'nsv', 0))
        sv0 = mat.sv0(ne * ng) if nsv else torch.zeros(ne * ng, 0)
        self.sv = torch.as_tensor(sv0, dtype=dt, device=dev).reshape(ne, ng, nsv).clone()
        z = lambda *s: torch.zeros(*s, dtype=dt, device=dev)
        self.sig, self.sig_loc = z(ne, ng, 6), z(ne, ng, 6)
        self.eint, self.ehg, self.evd, self.edis = z(ne), z(ne), z(ne), z(ne)
        self.edmd = z(ne)      # damage part of edis (ductile damage)
        self._q_old = z(ne)    # bulk viscosity pressure of the last increment (bv_energy 'trapezoid')
        self.active = torch.ones(ne, dtype=torch.bool, device=dev)
        self.failed_pts = torch.zeros(ne, ng, dtype=torch.bool, device=dev)
        self._dp = z(ne, ng)
        self._c = math.sqrt(mat.wave_modulus / mat.rho)
        self._setup_extra(solver)

    def _tables(self, dev, dt):
        pass

    def _setup_extra(self, solver):
        pass

    # -----------------------------------------------------------------------------------------
    def masses(self, scale):
        r"""Lumped nodal masses `\rho_0 m_I s_e` (``scale`` (ne,) mass factors); no rotary
        inertia"""
        me = self.material.rho * self.mfrac * scale[:, None]
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        index_add(m, self.c.flatten(), me.flatten())
        return m, torch.zeros_like(m)

    def char_length(self, xe=None, g=None):
        r"""Characteristic length `L` of the time step (see Notes of :class:`Tet4`), initial
        geometry by default"""
        if g is None:
            g = self._geom(self.X0[self.c] if xe is None else xe)
        W = torch.where(g['W'] > 0, g['W'], torch.full_like(g['W'], math.inf))
        s = ((g['B'] ** 2).sum(-1) / (W[:, :, None] * self.mfrac[:, None, :])).sum((1, 2))
        return 2. / torch.sqrt(s)

    def stable_dt(self):
        r"""Element time steps on the initial geometry (before the safety factor)"""
        if self.dt_bound == 'element':
            return point_solid(self, self._geom(self.X0[self.c]))
        f = math.sqrt(1. + self.b_lin ** 2) - self.b_lin
        return self.char_length() / self._c * f

    def stable_dt_current(self, solver):
        r"""Element time steps on the current geometry; eroded elements give `+\infty`"""
        f = math.sqrt(1. + self.b_lin ** 2) - self.b_lin
        g = self._geom((solver.X0 + solver.u)[self.c])
        if self.dt_bound == 'element':
            return torch.where(self.active & g['ok'], point_solid(self, g, solver.v[self.c]), torch.full_like(self.V0, math.inf))
        dte = self.char_length(g=g) / self._c * f
        if hasattr(self.material, 'wave_modulus_points'):     # current tangent (hyperelastic)
            M = self.material.wave_modulus_points(self.sv.reshape(self.ne * self.ng, -1))
            M = M.reshape(self.ne, self.ng).max(1).values
            dte = dte * torch.sqrt(self.material.wave_modulus / M)
        ok = self.active & g['ok']
        return torch.where(ok, dte, torch.full_like(dte, math.inf))

    # -----------------------------------------------------------------------------------------
    def _frame(self, xe, act):
        r"""Element rotation `R(F)` of the corner deformation gradient, the unit matrix for elements that are not active"""
        return _rotation(self._corner_jacobian(xe) @ self.J0i, act)

    def _pressure_for_forces(self, p, act, W1):
        r"""Pressure (ne, ng) used in the forces; the identity here (see :class:`Tet4`)"""
        return p

    def forces(self, s, dt):
        r"""Internal forces at the end of the increment

        Parameters
        ----------
        s : CrashSolver
            Solver: reads ``X0``, ``u`` (time ``n + 1``) and ``v`` (half step); adds to ``fint``.
        dt : float
            Increment.
        """
        c = self.c
        ne, ng = self.ne, self.ng
        ve = s.v[c]
        x1 = (s.X0 + s.u)[c]
        du = dt * ve
        xm = x1 - 0.5 * du
        gm, g1 = self._geom(xm), self._geom(x1)
        act = self.active & gm['ok'] & g1['ok']
        actf = act.to(self.dtype)
        one = torch.ones_like(gm['W'])
        Wm = torch.where(act[:, None], gm['W'], one)
        W1 = torch.where(act[:, None], g1['W'], one)
        Vm, V1 = Wm.sum(1), W1.sum(1)
        I3 = torch.eye(3, dtype=self.dtype, device=self.dev)
        H = torch.einsum('eai,egaj->egij', du, gm['B']) / Wm[:, :, None, None]   # (ne, ng, 3, 3)
        if self.volumetric == 'mean':
            bbar = gm['B'].sum(1)
            trb = torch.einsum('eai,eai->e', du, bbar) / Vm
            trg = torch.diagonal(H, dim1=2, dim2=3).sum(-1)
            H = H + ((trb[:, None] - trg) / 3.)[:, :, None, None] * I3
        H = H * actf[:, None, None, None]
        mat = self.material
        if self.stress_update == 'corotational':
            Em = self._frame(xm, act)[:, None]
            E1 = self._frame(x1, act)[:, None]
            Hl = Em.transpose(-1, -2) @ H @ Em
            deps = _voigt(0.5 * (Hl + Hl.transpose(-1, -2)))
            sig_old = self.sig_loc
        else:
            Wt = 0.5 * (H - H.transpose(-1, -2))
            dR = torch.linalg.solve(I3 - 0.5 * Wt, I3 + 0.5 * Wt)
            sig_old = _stress_voigt(dR @ _tensor(self.sig) @ dR.transpose(-1, -2))
            deps = _voigt(0.5 * (H + H.transpose(-1, -2)))
            if getattr(mat, 'sv_tensors', None):          # tensor state variables (viscoelastic)
                self.sv = _rotate_sv(self.sv, mat.sv_tensors, dR)
        kw = {}
        if getattr(mat, 'uses_F', False):
            F = self.deformation_gradient(x1, act, V1)
            if self.stress_update == 'corotational':
                F = E1.transpose(-1, -2) @ F
            kw['F'] = F.reshape(ne * ng, 3, 3)
        if getattr(mat, 'charlen_source', None) == 'volume':   # V^(1/3) (ductile damage)
            kw['charlen'] = (self.V0 ** (1. / 3.))[:, None].expand(ne, ng).reshape(-1)
        sig_new, sv_new, dener = mat.update(deps.reshape(ne * ng, 6), sig_old.reshape(ne * ng, 6),
                                            self.sv.reshape(ne * ng, -1), dt, **kw)
        sig_new = sig_new.reshape(ne, ng, 6)
        if self._keep_increment:                     # for the hourglass control of C3D10M
            self._inc = (deps, sig_new - sig_old)
        sv_new = sv_new.reshape(ne, ng, -1)
        dener = dener.reshape(ne, ng)
        keep = act[:, None, None]
        sig_new = torch.where(keep, sig_new, sig_old)
        self.sv = torch.where(keep, sv_new, self.sv)
        if hasattr(mat, 'delete_flag'):
            fl = mat.delete_flag(self.sv.reshape(ne * ng, -1)).reshape(ne, ng)
        else:
            fl = torch.zeros(ne, ng, dtype=torch.bool, device=self.dev)
        self.failed_pts = fl
        self.edis = self.edis + (Wm * dener * actf[:, None]).sum(1)
        dmd = getattr(mat, 'last_dmd', None)
        if dmd is not None:
            self.edmd = self.edmd + (Wm * dmd.reshape(ne, ng) * actf[:, None]).sum(1)
        # global stresses at the points
        if self.stress_update == 'corotational':
            self.sig_loc = sig_new
            Sg = E1 @ _tensor(sig_new) @ E1.transpose(-1, -2)
        else:
            Sg = _tensor(sig_new)
        self.sig = torch.where(keep, _stress_voigt(Sg), self.sig)
        # pressure used in the forces (average nodal pressure of Tet4, mean dilatation): an
        # isotropic shift dp of the material stress, the same in every frame
        p = torch.diagonal(Sg, dim1=2, dim2=3).sum(-1) / 3.
        pf = self._pressure_for_forces(p, act, W1)
        if self.volumetric == 'mean':
            pf = ((W1 * pf).sum(1) / V1)[:, None].expand_as(pf)
        dp = torch.where(keep[..., 0], pf - p, self._dp)
        S_used = Sg + dp[:, :, None, None] * I3
        # stress work, trapezoid on the stresses used in the forces
        w = torch.tensor([1., 1., 1., 0., 0., 0.], dtype=self.dtype, device=self.dev)
        so_u = sig_old + self._dp[:, :, None] * w
        sn_u = sig_new + dp[:, :, None] * w
        dW = (Wm * (0.5 * (so_u + sn_u) * deps).sum(-1)).sum(1) * actf
        self._dp = dp
        # bulk viscosity on the mean volumetric rate
        rho = mat.rho * self.V0 / V1
        bbar1 = g1['B'].sum(1)
        ev = torch.diagonal(H, dim1=2, dim2=3).sum(-1)
        ev = (Wm * ev).sum(1) / Vm / dt
        L = torch.where(act, self.char_length(g=dict(B=g1['B'], W=W1)), torch.ones_like(V1))
        cs = self._c
        if self.bv_form == 'radioss':
            ad = torch.clamp(-ev, min=0.)
            q = rho * ad * L * (self.b_quad ** 2 * ad * L + self.b_lin * cs)
        else:
            q = -self.b_lin * rho * cs * L * ev + rho * (self.b_quad * L * ev) ** 2 * (ev < 0)
        q = q * actf
        if self.bv_energy == 'trapezoid':
            dvd = -0.5 * (self._q_old + q) * ev * dt * Vm * actf
            self._q_old = q
        else:
            dvd = -q * ev * dt * Vm * actf
        self.evd = self.evd + dvd
        fe = torch.einsum('egij,egaj->eai', S_used, g1['B']) - q[:, None, None] * bbar1
        dEh = self._extra_forces(fe, x1, ve, g1, act, rho, dt)
        self.eint = self.eint + dW + dvd + dEh
        self.V = torch.where(act, V1, self.V)
        fe = fe * actf[:, None, None]
        index_add(s.fint, c.flatten(), fe.reshape(-1, 3))
        dead = fl.any(1) if self.erosion == 'any' else fl.all(1)
        self.active = act & ~dead

    def _extra_forces(self, fe, x1, ve, g1, act, rho, dt):
        return 0.

    def deformation_gradient(self, x1, act=None, V1=None):
        r"""Deformation gradient at the points (ne, ng, 3, 3), global axes (materials with
        ``uses_F``)

        `\boldsymbol F = \sum_a \boldsymbol x_a \otimes \nabla_{\boldsymbol X} N_a` with the
        reference gradients of the point; with ``volumetric = 'mean'`` the
        `\bar{\boldsymbol F} = (\bar J/J)^{1/3}\boldsymbol F`, `\bar J = V/V_0` (de Souza
        Neto, Peric, Dutko and Owen 1996), the finite-strain form of the mean dilatation; the
        identity for elements not in ``act``.
        """
        F = torch.einsum('eai,egaj->egij', x1, self._gradX)
        if self.volumetric == 'mean':
            if V1 is None:
                V1 = self._geom(x1)['W'].sum(1)
            J = det3(F)
            Jb = (V1 / self.V0)[:, None]
            r = torch.where(J > 0, Jb / torch.where(J > 0, J, torch.ones_like(J)), torch.ones_like(J))
            F = F * (r ** (1. / 3.))[:, :, None, None]
        if act is not None:
            I3 = torch.eye(3, dtype=F.dtype, device=F.device).expand_as(F)
            F = torch.where(act[:, None, None, None], F, I3)
        return F

    # -----------------------------------------------------------------------------------------
    def faces(self, X0=None):
        r"""External faces of the block as contact segments, see :func:`external_faces`"""
        X = self.X0 if X0 is None else X0
        X = X.detach().cpu().numpy() if isinstance(X, torch.Tensor) else np.asarray(X, float)
        return external_faces(self.conn, X)


# ---------------------------------------------------------------------------------------------
class Tet4(_PointSolid):
    r"""Block of four-node linear tetrahedra, one point (constant strain)

    Parameters
    ----------
    conn : (ne, 4) int array
        Connectivity (0-based), Abaqus C3D4 / OpenRadioss ``/TETRA4`` order; elements of
        negative volume are refused (reorder two nodes).
    material : object
        Material with the interface of :mod:`crashproof.explicit.solid_materials`.
    pressure : {'element', 'nodal'}
        ``'element'`` (default): the stress of the point; ``'nodal'``: average nodal pressure,
        see Notes (OpenRadioss ``Itetra4 = 3``).
    stress_update : {'jaumann', 'corotational'}
        Objective stress update, as :class:`~crashproof.explicit.hex8r.Hex8R`; the corotational
        frame is the rotation of the polar decomposition of the element deformation gradient.
        Default ``'jaumann'`` (Abaqus/Explicit solids, OpenRadioss ``Iframe = 1``).
    bulk_viscosity : tuple of float
        ``(b_lin, b_quad)``, default ``(0.06, 1.2)`` (Abaqus/Explicit).
    bv_form : {'abaqus', 'radioss'}
        Form of the bulk viscosity pressure, as :class:`~crashproof.explicit.hex8r.Hex8R`.
        Default ``'abaqus'``.
    erosion : {'any', 'all'}
        An element is deleted when the material flags any (default) or all of its points; the same
        with the one point of this element.
    bv_energy : {'end', 'trapezoid'}
        Integration of the bulk viscosity work, as :class:`~crashproof.explicit.hex8r.Hex8R`:
        `-q^{n+1}\dot\varepsilon_v\Delta t V` (default) or `-\tfrac12(q^n +
        q^{n+1})\dot\varepsilon_v\Delta t V`, the work of the nodal forces. Energies only.

    Attributes
    ----------
    sig : (ne, 1, 6) tensor
        Cauchy stress ``11, 22, 33, 12, 23, 13`` (global axes) of the material at the point,
        without the bulk viscosity and before the pressure averaging.
    sv : (ne, 1, nsv) tensor
        State variables. ``eint``, ``evd``, ``edis``, ``ehg`` (zero), ``V``, ``active``: as
        :class:`~crashproof.explicit.hex8r.Hex8R`.

    Notes
    -----
    **Kinematics.** With the gradient vectors `\boldsymbol b_I = \partial V/\partial
    \boldsymbol x_I = V \nabla N_I` (exact; `\boldsymbol b_0 = -\sum_{I>0}\boldsymbol b_I`) the
    strain increment is the symmetric part of `\boldsymbol H = V^{-1}\sum_I \Delta\boldsymbol
    u_I \otimes \boldsymbol b_I` on the mid-increment geometry and the internal forces
    `\boldsymbol f_I = \boldsymbol\sigma \boldsymbol b_I` on the end geometry, as in
    :class:`~crashproof.explicit.hex8r.Hex8R` (a rigid rotation gives no strain). The element
    has no hourglass modes; it is the constant strain tetrahedron of Abaqus C3D4 and
    OpenRadioss ``/TETRA4`` (``Itetra4 = 1000``).

    **Average nodal pressure** (``pressure = 'nodal'``). The pressures `p_e` of the elements
    are averaged at the nodes with the current volumes, `p_a = \sum_{e \ni a} V_e p_e /
    \sum_{e \ni a} V_e`, and the forces use `\boldsymbol\sigma_e - p_e \boldsymbol 1 + \bar p_e
    \boldsymbol 1` with `\bar p_e = \tfrac14 \sum_{a \in e} p_a`. For a pressure linear in the
    volume this is the average nodal pressure tetrahedron of Bonet and Burton (1998), `p_a =
    K (V_a - V_a^0)/V_a^0` with the nodal volumes `V_a = \sum_e V_e / 4`, to first order: the
    incompressibility is imposed on the nodal volumes (about one constraint per node instead of
    about five per node), which removes the volumetric locking of the constant strain
    tetrahedron in plasticity and near-incompressible elasticity. The forces are those of the
    power `\sum_a p_a \dot V_a` plus the deviatoric power, so the scheme conserves energy;
    the element stress work ``eint`` is that of the stress used in the forces (its sum is the
    total stress work). The material keeps its own pressure history; its deviatoric response
    (and the plastic flow of J2 materials) is unchanged. Deleted elements leave the averages.
    The OpenRadioss ``Itetra4 = 3`` formulation is documented only as "average nodal pressure"
    (Radioss Reference Guide, /PROP/TYPE14); this implementation follows Bonet and Burton.

    **Masses** `\rho_0 V_0/4` per node (Abaqus C3D4: "the total mass divided equally over the
    nodes").

    **Time step.** For any element of this module with point gradient vectors
    `\boldsymbol B_{gI}`, point volumes `W_g` and lumped masses `m_I`, the strain energy
    density satisfies `\boldsymbol\varepsilon : \mathbf D : \boldsymbol\varepsilon \le
    (\lambda + 2G) |\nabla \boldsymbol u|^2` and, by the Cauchy-Schwarz inequality, `|\nabla
    \boldsymbol u_g|^2 \le \sum_I |\boldsymbol u_I|^2 m_I \sum_I |\boldsymbol B_{gI}|^2/(W_g^2
    m_I)`, so that the largest frequency is bounded by

    .. math::
        \omega_{max}^2 \le c^2 \rho_0 \sum_g \sum_I \frac{|\boldsymbol B_{gI}|^2}{W_g m_I},
        \qquad \Delta t_e = \frac{2}{\omega_{bound}} = \frac{L}{c}, \quad
        L = 2 \Big(\rho_0 \sum_g \sum_I \frac{|\boldsymbol B_{gI}|^2}{W_g m_I}\Big)^{-1/2},

    `c = \sqrt{(\lambda + 2G)/\rho_0}` (``material.wave_modulus``). For :class:`Tet4`, `L =
    (V V_0/\sum_I |\boldsymbol b_I|^2)^{1/2}`; the bound is within 0.65-1.0 of the exact
    largest eigenvalue of the element (sampled shapes, `\nu` from 0 to 0.49; 1.0 at `\nu
    \to 0.5`), while the often used minimum altitude `3V/A_{max}` exceeds the stable step by
    up to 35 % for this lumped mass. The step is reduced for the linear bulk viscosity,
    `\Delta t_e = (L/c)(\sqrt{1 + b_{lin}^2} - b_{lin})`, on the current geometry
    (:meth:`stable_dt_current`). The same `L` is the length of the bulk viscosity.

    **Erosion** as :class:`~crashproof.explicit.hex8r.Hex8R` (material ``delete_flag`` or a
    non-positive volume).

    **Verification** (``tests/test_tetpenta.py``, ``verif/crash/tetpenta``): patch tests,
    energy conservation, Abaqus/Explicit C3D4 single elements and cantilevers, OpenRadioss
    ``/TETRA4`` (see :doc:`/explicit_verification`).

    References
    ----------
    - Bonet, J. and Burton, A. J., A simple average nodal pressure tetrahedral element for
      incompressible and nearly incompressible dynamic explicit applications, Communications in
      Numerical Methods in Engineering, 14(5), 437-449, 1998.
      https://doi.org/10.1002/(SICI)1099-0887(199805)14:5<437::AID-CNM162>3.0.CO;2-W
    - Dassault Systemes, Abaqus 2021 Theory Guide, Triangular, tetrahedral, and wedge elements.
    - Altair Engineering, Radioss Reference Guide, /TETRA4 and /PROP/TYPE14 (SOLID), release 2026,
      https://help.altair.com/hwsolvers/rad/
    """
    nen, ng = 4, 1
    elem_type = 'tet4'
    #: domain decomposition: completes the nodal sums of `p V` and `V` over the partitions
    #: (:class:`crashproof.explicit.distributed_hooks.NodalPressureSum`); ``None`` in one process
    nodal_sum = None

    def __init__(self, conn, material, pressure='element', stress_update='jaumann',
                 bulk_viscosity=(0.06, 1.2), bv_form='abaqus', erosion='any', bv_energy='end'):
        super().__init__(conn, material, stress_update=stress_update,
                         bulk_viscosity=bulk_viscosity, bv_form=bv_form, volumetric='point',
                         erosion=erosion, bv_energy=bv_energy)
        if pressure not in ('element', 'nodal'):
            raise ValueError(pressure)
        self.pressure = pressure

    @classmethod
    def radioss(cls, conn, material, itetra4=1000, qa=1.1, qb=0.05, iframe=1):
        r"""Block with the settings of an OpenRadioss ``/PROP/SOLID`` for ``/TETRA4``

        Parameters
        ----------
        conn : (ne, 4) int array
            Connectivity (0-based), as :class:`Tet4`.
        material : object
            Material of the points, as :class:`Tet4`.
        itetra4 : {1000, 0, 3}
            ``Itetra4``: 1000 (default) or 0, constant strain; 3, average nodal pressure.
        qa, qb : float
            Quadratic and linear bulk viscosity coefficients. Defaults 1.1 and 0.05.
        iframe : {1, 2}
            ``Iframe``: 1 (default), Jaumann stress update; 2, corotational.

        Returns
        -------
        Tet4
            The block.
        """
        if itetra4 not in (0, 1000, 3):
            raise ValueError('Itetra4 = %d not supported (0, 1000, 3)' % itetra4)
        return cls(conn, material, pressure='nodal' if itetra4 == 3 else 'element',
                   stress_update='corotational' if iframe == 2 else 'jaumann',
                   bulk_viscosity=(qb, qa), bv_form='radioss')

    def _geom(self, xe):
        Ed = xe[:, 1:] - xe[:, :1]                                                # rows x_k - x_0
        V = det3(Ed) / 6.
        adj = _adjugate(Ed)                                                       # det * inv
        b123 = adj.transpose(1, 2) / 6.                     # rows V grad lambda_k
        b = torch.cat((-b123.sum(1, keepdim=True), b123), 1)                      # (ne, 4, 3)
        return dict(B=b[:, None], W=V[:, None], ok=V > 0)

    def _mass_fractions(self, x0):
        return (self.V0 / 4.)[:, None].expand(-1, 4).clone()

    def _corner_jacobian(self, xe):
        return (xe[:, 1:] - xe[:, :1]).transpose(1, 2)

    def _pressure_for_forces(self, p, act, W1):
        if self.pressure == 'element':
            return p
        V = W1[:, 0] * act
        pv = p[:, 0] * V
        num = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        den = torch.zeros_like(num)
        idx = self.c.flatten()
        index_add(num, idx, pv[:, None].expand(-1, 4).flatten())
        index_add(den, idx, V[:, None].expand(-1, 4).flatten())
        if self.nodal_sum is not None:
            num, den = self.nodal_sum(num, den)
        pa = num / torch.where(den > 0, den, torch.ones_like(den))
        return pa[self.c].mean(1)[:, None]


# ---------------------------------------------------------------------------------------------
class Tet10M(_PointSolid):
    r"""Block of ten-node composite tetrahedra (modified quadratic tetrahedron), four points

    Parameters
    ----------
    conn : (ne, 10) int array
        Connectivity (0-based): corners 1-4 then the mid-edge nodes on the edges 1-2, 2-3, 3-1,
        1-4, 2-4, 3-4 (Abaqus C3D10/C3D10M; :data:`TET10_EDGES`). The mid-edge nodes need not be
        at the middle of the edges.
    material : object
        Material with the interface of :mod:`crashproof.explicit.solid_materials`.
    stress_update : {'jaumann', 'corotational'}
        As :class:`Tet4` (the corotational frame from the four corner nodes).
    volumetric : {'point', 'mean'}
        ``'point'`` (default): the projected strain at each point; ``'mean'``: the volumetric
        part replaced by its element mean (mean dilatation, Hughes 1980), see :class:`Penta6`.
    bulk_viscosity, bv_form : tuple of float, str
        As :class:`Tet4`.
    erosion : {'any', 'all'}
        An element is deleted when the material flags any (default) or all of its points.
    bv_energy : {'end', 'trapezoid'}
        As :class:`Tet4`.

    Attributes
    ----------
    sig : (ne, 4, 6) tensor
        Stress at the four points (global axes, without the bulk viscosity).
    sv : (ne, 4, nsv) tensor
        State variables at the points. Other attributes as :class:`Tet4`.

    Notes
    -----
    **Composite element** (Thoutireddy et al. 2002, after the composite triangle of Guo et al.
    2000). An eleventh node at the centroid of the mid-edge nodes, with the mean of their
    velocities, splits the element into twelve linear sub-tetrahedra (:data:`TET10_SUBTETS`):
    four at the corners and eight filling the octahedron of the mid-edge nodes. In each
    sub-tetrahedron `s` the displacement increment is linear, with the constant gradient
    `\boldsymbol H_s = V_s^{-1} \sum_I \Delta\boldsymbol u_I \otimes \boldsymbol b^s_I`.
    This piecewise constant field is projected in `L^2` onto the fields linear in the
    barycentric coordinates `\lambda_a` of the parent element:

    .. math::
        \bar{\boldsymbol H}(\xi) = \sum_{a=1}^4 \lambda_a(\xi) \boldsymbol H_a, \qquad
        \sum_b M_{ab} \boldsymbol H_b = \sum_s V_s \langle\lambda_a\rangle_s \boldsymbol H_s,
        \qquad M_{ab} = \sum_s V_s \langle\lambda_a \lambda_b\rangle_s,

    with `\langle\cdot\rangle_s` the means over the sub-tetrahedra (exact, constant tables),
    and evaluated at the four points `\xi_g` of the degree-2 rule of the tetrahedron. The point
    weights are the metric-consistent ones, `\sum_g W_g \lambda_a(\xi_g) = \sum_b M_{ab}`
    (equal to `V/4` for straight edges and a centred centre node); with them `\sum_g
    \boldsymbol B_{gI} = \sum_s \boldsymbol b^s_I` exactly, so the patch test also holds on
    curved or distorted elements, whereas `W_g = V/4` fails it there. Hence the point gradient
    vectors `\boldsymbol B_{gI} = W_g \sum_s
    [\lambda(\xi_g)^T \boldsymbol M^{-1}]_a \langle\lambda_a\rangle_s \boldsymbol b^s_I` (the
    centre node's share given to the mid-edge nodes, one sixth each), the strain increments and
    forces of :class:`Tet4` at each point, `\boldsymbol f_I = \sum_g \boldsymbol\sigma_g
    \boldsymbol B_{gI}`, which are the derivatives of the power `\sum_g W_g
    \boldsymbol\sigma_g : \bar{\boldsymbol L}_g`. A uniform strain is reproduced exactly
    (patch test); the element has only the six rigid-body zero-energy modes (checked on
    distorted shapes), so it needs no hourglass control. All the projections are done on the
    mid-increment geometry (strains) and on the end geometry (forces).

    **Masses**: each sub-tetrahedron gives a quarter of its mass to its vertices, the centre
    node's mass going in equal sixths to the mid-edge nodes: for straight edges the corners
    carry `\rho V/32` each, the mid-edge nodes `7\rho V/48` each, all positive (row-sum lumping
    of the quadratic tetrahedron would give negative corner masses).

    **Time step**: the bound of :class:`Tet4`; on undistorted shapes 0.5-0.97 of the exact
    largest frequency of the element, i.e. conservative by up to a factor 2. For straight
    edges the exact stable step is about 0.64 of that of the four-node tetrahedron on the
    same corners.

    **What is not C3D10M.** Abaqus describes C3D10M as a "modified second-order" tetrahedron
    with four points, lumped mass, minimal shear and volumetric locking, robustness in contact
    and, in Abaqus/Standard with the total stiffness approach, hourglass control of its
    internal degrees of freedom (Abaqus 2021 Analysis User's Guide, Solid (continuum)
    elements; Section controls). Its interpolation is not published. The composite element
    shares these properties (piecewise linear interpolation with internal structure, four
    points, positive lumped masses, faces made of four flat triangles for contact) but it is
    a different element; agreement with C3D10M is to discretisation error, see
    :doc:`/explicit_verification`. Abaqus' ``Itetra10`` counterpart in OpenRadioss is the
    standard quadratic tetrahedron (``/TETRA10``, four points), also not this element.

    References
    ----------
    - Thoutireddy, P., Molinari, J. F., Repetto, E. A. and Ortiz, M., Tetrahedral composite
      finite elements, International Journal for Numerical Methods in Engineering, 53(6),
      1337-1351, 2002. https://doi.org/10.1002/nme.338
    - Guo, Y., Ortiz, M., Belytschko, T. and Repetto, E. A., Triangular composite finite elements,
      International Journal for Numerical Methods in Engineering, 47(1-3), 287-316, 2000.
      https://doi.org/10.1002/(SICI)1097-0207(20000110/30)47:1/3<287::AID-NME772>3.0.CO;2-I
    - Hughes, T. J. R., Generalization of selective integration procedures to anisotropic and
      nonlinear media, International Journal for Numerical Methods in Engineering, 15(9),
      1413-1418, 1980. https://doi.org/10.1002/nme.1620150914
    - Dassault Systemes, Abaqus 2021 Analysis User's Guide, Solid (continuum) elements.
    """
    nen, ng = 10, 4
    elem_type = 'tet10'
    dt_bound = 'auto'                           # the closer bound where it holds (step_bound.settle_bounds)

    def __init__(self, conn, material, stress_update='jaumann', volumetric='point',
                 bulk_viscosity=(0.06, 1.2), bv_form='abaqus', erosion='any', bv_energy='end'):
        super().__init__(conn, material, stress_update=stress_update,
                         bulk_viscosity=bulk_viscosity, bv_form=bv_form, volumetric=volumetric,
                         erosion=erosion, bv_energy=bv_energy)

    @classmethod
    def radioss(cls, conn, material, qa=1.1, qb=0.05, iframe=1):
        r"""Block with the bulk viscosity and frame of an OpenRadioss ``/PROP/SOLID``

        Parameters
        ----------
        conn : (ne, 10) int array
            Connectivity (0-based), as :class:`Tet10M`.
        material : object
            Material of the points, as :class:`Tet10M`.
        qa, qb : float
            Quadratic and linear bulk viscosity coefficients. Defaults 1.1 and 0.05.
        iframe : {1, 2}
            ``Iframe``: 1 (default), Jaumann stress update; 2, corotational.

        Returns
        -------
        Tet10M
            The block.
        """
        return cls(conn, material, stress_update='corotational' if iframe == 2 else 'jaumann',
                   bulk_viscosity=(qb, qa), bv_form='radioss')

    def _tables(self, dev, dt):
        msab, rs, lam_g = _tet10_tables()
        t = lambda a: torch.as_tensor(a, dtype=dt, device=dev)
        self._msab, self._rs, self._lam = t(msab), t(rs), t(lam_g)                  # lam[g, a]
        S = torch.as_tensor(TET10_SUBTETS, device=dev)
        self._S = S
        # fold of the centre node (10) onto the mid-edge nodes: (11, 10)
        fold = np.zeros((11, 10))
        fold[:10, :10] = np.eye(10)
        fold[10, 4:10] = 1. / 6.
        self._fold = t(fold)

    def _x11(self, xe):
        return torch.cat((xe, xe[:, 4:10].mean(1, keepdim=True)), 1)

    def _geom(self, xe):
        x = self._x11(xe)
        P = x[:, self._S]                                                         # (ne, 12, 4, 3)
        Ed = P[:, :, 1:] - P[:, :, :1]
        Vs = det3(Ed) / 6.                                                        # (ne, 12)
        b123 = _adjugate(Ed).transpose(-1, -2) / 6.
        bs = torch.cat((-b123.sum(2, keepdim=True), b123), 2)                     # (ne, 12, 4, 3)
        ok = (Vs > 0).all(1)
        M = torch.einsum('es,sab->eab', Vs, self._msab)
        M = torch.where(ok[:, None, None], M, torch.eye(4, dtype=M.dtype, device=M.device)
                        .expand_as(M))
        C = self._lam @ torch.linalg.inv(M)                                       # (ne, 4g, 4a)
        A = torch.einsum('ega,sa->egs', C, self._rs)                              # (ne, 4, 12)
        # point weights integrating the barycentric functions exactly with the metric:
        # sum_g W_g lambda_a(xi_g) = int lambda_a dV = sum_b M_ab
        W = torch.linalg.solve(self._lam.T.expand_as(M), M.sum(2, keepdim=True))[..., 0]
        ok = ok & (W > 0).all(1)
        # gradient vectors of the 11 nodes per sub-tet, then folded onto 10 nodes
        ne = xe.shape[0]
        b11 = torch.zeros(ne, 12, 11, 3, dtype=xe.dtype, device=xe.device)
        b11.scatter_(2, self._S[None, :, :, None].expand(ne, -1, -1, 3), bs)
        B = W[:, :, None, None] * torch.einsum('egs,esni,nm->egmi', A, b11, self._fold)
        return dict(B=B, W=W, ok=ok, Vs=Vs)

    def _mass_fractions(self, x0):
        g = self._geom(x0)
        Vs = g['Vs']
        ne = x0.shape[0]
        m11 = torch.zeros(11, ne, dtype=x0.dtype, device=x0.device)
        index_add(m11, self._S.flatten(), (Vs[:, :, None] / 4.).expand(-1, -1, 4).reshape(ne, -1).t())
        return m11.t().contiguous() @ self._fold

    def _corner_jacobian(self, xe):
        return (xe[:, 1:4] - xe[:, :1]).transpose(1, 2)

    def faces(self, X0=None):
        r"""External faces as four flat triangles each (corner triangles and the middle one),
        see :func:`external_faces`

        Parameters
        ----------
        X0 : (nn, 3) array, optional
            Initial nodal coordinates, passed to :func:`external_faces`. Default ``None``.

        Returns
        -------
        tuple
            As :func:`external_faces`.
        """
        return super().faces(X0)


# ---------------------------------------------------------------------------------------------
class Penta6(_PointSolid):
    r"""Block of six-node wedges (pentahedra), six points with mean dilatation

    Parameters
    ----------
    conn : (ne, 6) int array
        Connectivity (0-based), Abaqus C3D6 order: triangle 1-2-3 (counter-clockwise seen from
        the second triangle), then 4-5-6 above nodes 1-3.
    material : object
        Material with the interface of :mod:`crashproof.explicit.solid_materials`.
    volumetric : {'mean', 'point'}
        ``'mean'`` (default): mean dilatation (B-bar) against volumetric locking; ``'point'``:
        plain six-point integration.
    stress_update, bulk_viscosity, bv_form, erosion, bv_energy : str or tuple of float
        As :class:`Tet10M`.

    Notes
    -----
    **Interpolation** `N_I = \lambda_i(g, h)(1 \pm r)/2` (Abaqus Theory Guide). **Integration**:
    six points, the three interior triangle points `(g, h) = (1/6, 1/6), (2/3, 1/6), (1/6,
    2/3)` times the two Gauss points `r = \mp 1/\sqrt3`, weights `W_g = \tfrac16
    \det\boldsymbol J(\xi_g)`, which integrate the volume exactly; point gradient vectors
    `\boldsymbol B_{gI} = W_g \nabla N_I(\xi_g)`. The two-point rule on the axis (Abaqus/
    Standard C3D6) was tried and rejected: the axial torsion with opposite twists of the two
    triangles gives zero strain on the axis, a seventh zero-energy mode. The six points see
    all twelve deformation modes (no zero-energy mode besides the rigid motions), so no
    hourglass control and no
    hourglass parameter are needed. With ``volumetric = 'mean'`` the strain increment of each
    point has the volumetric part of the element mean, `\bar{\boldsymbol H}_g = \boldsymbol
    H_g + \tfrac13(\operatorname{tr}\bar{\boldsymbol H} - \operatorname{tr}\boldsymbol H_g)
    \boldsymbol 1` with `\operatorname{tr}\bar{\boldsymbol H} = V^{-1} \sum_I \Delta\boldsymbol
    u_I \cdot \bar{\boldsymbol b}_I`, `\bar{\boldsymbol b}_I = \sum_g \boldsymbol B_{gI}`, and
    the forces are those of the power `\sum_g W_g \boldsymbol\sigma_g : \bar{\boldsymbol
    L}_g`: `\boldsymbol f_I = \sum_g \operatorname{dev}\boldsymbol\sigma_g \boldsymbol B_{gI}
    + \bar p \bar{\boldsymbol b}_I`, `\bar p = V^{-1}\sum_g W_g p_g` (Hughes 1980). As every
    fully integrated linear element, it is stiff in bending through the extrusion direction
    (parasitic shear).

    **Choice.** Abaqus/Standard C3D6 is fully integrated (Abaqus Theory Guide);
    Abaqus/Explicit runs C3D6 as the reduced-integration C3D6R with hourglass control (Analysis
    User's Guide, Solid elements: "When element types C3D6 ... are used in Abaqus/Explicit
    analyses, they appear in the output database as C3D6R"), with coefficients that are not
    published; OpenRadioss has ``/PENTA6`` only as a thick shell (``Isolid 15``) and meshes
    solid wedges as degenerated ``/BRICK``. Full integration is chosen because it needs no
    calibrated hourglass coefficients and has no spurious modes; wedges are filler elements
    (Abaqus' advice), for which robustness matters more than coarse-mesh bending accuracy.

    **Masses** `m_I = \rho_0 \int N_I \, dV` (exact, six points: positive for any valid
    wedge; `V/6` for a right prism). **Time step** as :class:`Tet4`.

    References
    ----------
    - Hughes, T. J. R., Generalization of selective integration procedures to anisotropic and
      nonlinear media, International Journal for Numerical Methods in Engineering, 15(9),
      1413-1418, 1980. https://doi.org/10.1002/nme.1620150914
    - Dassault Systemes, Abaqus 2021 Theory Guide (Triangular, tetrahedral, and wedge
      elements) and Analysis User's Guide (Solid (continuum) elements).
    """
    nen, ng = 6, 6
    elem_type = 'wedge6'

    def __init__(self, conn, material, volumetric='mean', stress_update='jaumann',
                 bulk_viscosity=(0.06, 1.2), bv_form='abaqus', erosion='any', bv_energy='end'):
        super().__init__(conn, material, stress_update=stress_update,
                         bulk_viscosity=bulk_viscosity, bv_form=bv_form, volumetric=volumetric,
                         erosion=erosion, bv_energy=bv_energy)

    @classmethod
    def radioss(cls, conn, material, qa=1.1, qb=0.05, iframe=1):
        r"""Block with the bulk viscosity and frame of an OpenRadioss ``/PROP/SOLID``

        Parameters
        ----------
        conn : (ne, 6) int array
            Connectivity (0-based), as :class:`Penta6`.
        material : object
            Material of the points, as :class:`Penta6`.
        qa, qb : float
            Quadratic and linear bulk viscosity coefficients. Defaults 1.1 and 0.05.
        iframe : {1, 2}
            ``Iframe``: 1 (default), Jaumann stress update; 2, corotational.

        Returns
        -------
        Penta6
            The block.
        """
        return cls(conn, material, stress_update='corotational' if iframe == 2 else 'jaumann',
                   bulk_viscosity=(qb, qa), bv_form='radioss')

    @staticmethod
    def shape_derivatives(g, h, r):
        r"""``dN[a, j]`` (6, 3), derivatives of the six shape functions with respect to
        ``(g, h, r)`` at one point

        Parameters
        ----------
        g, h : float
            Triangle coordinates (dimensionless), each and their sum between 0 and 1.
        r : float
            Coordinate along the axis (dimensionless), between -1 and 1.

        Returns
        -------
        (6, 3) ndarray
            The derivatives.
        """
        lam = np.array([1. - g - h, g, h])
        dlam = np.array([[-1., -1.], [1., 0.], [0., 1.]])
        dN = np.zeros((6, 3))
        for k, sgn in ((0, -1.), (1, 1.)):
            f = 0.5 * (1. + sgn * r)
            dN[3 * k:3 * k + 3, :2] = dlam * f
            dN[3 * k:3 * k + 3, 2] = 0.5 * sgn * lam
        return dN

    @staticmethod
    def shape(g, h, r):
        r"""The six shape functions at one point

        Parameters
        ----------
        g, h : float
            Triangle coordinates (dimensionless), each and their sum between 0 and 1.
        r : float
            Coordinate along the axis (dimensionless), between -1 and 1.

        Returns
        -------
        (6,) ndarray
            Values of the shape functions.
        """
        lam = np.array([1. - g - h, g, h])
        return np.concatenate((lam * 0.5 * (1. - r), lam * 0.5 * (1. + r)))

    def _tables(self, dev, dt):
        a = 1. / math.sqrt(3.)
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=dt, device=dev)
        pts = [(gg, hh, rr) for rr in (-a, a)
               for (gg, hh) in ((1. / 6., 1. / 6.), (2. / 3., 1. / 6.), (1. / 6., 2. / 3.))]
        self._dNg = t([self.shape_derivatives(*p) for p in pts])                  # (6, 6, 3)
        self._Ng = t([self.shape(*p) for p in pts])                               # (6, 6)
        self._dN0 = t(self.shape_derivatives(1. / 3., 1. / 3., 0.))

    def _geom(self, xe):
        J = torch.einsum('eai,gaj->egij', xe, self._dNg)
        det = det3(J)
        adj = _adjugate(J)
        B = torch.einsum('gaj,egji->egai', self._dNg, adj) / 6.
        W = det / 6.
        return dict(B=B, W=W, ok=(det > 0).all(1))

    def _mass_fractions(self, x0):
        W = self._geom(x0)['W']
        return torch.einsum('eq,qa->ea', W, self._Ng)

    def _corner_jacobian(self, xe):
        return torch.einsum('eai,aj->eij', xe, self._dN0)


# ---------------------------------------------------------------------------------------------
def _local_faces(nen):
    r"""Faces (list of node tuples, outward for a positive element) of a ``nen``-node solid;
    four-node faces are quadrilaterals, three-node ones triangles"""
    if nen == 4:
        return [tuple(f) for f in _TET_FACES]
    if nen == 6:
        return [tuple(f) for f in _PENTA_TRI] + [tuple(f) for f in _PENTA_QUAD]
    if nen == 10:
        mid = {}
        for k, (a, b) in enumerate(TET10_EDGES):
            mid[(a, b)] = mid[(b, a)] = 4 + k
        out = []
        for a, b, c in _TET_FACES:
            mab, mbc, mca = mid[(a, b)], mid[(b, c)], mid[(c, a)]
            out += [(a, mab, mca), (b, mbc, mab), (c, mca, mbc), (mab, mbc, mca)]
        return out
    raise ValueError(nen)


def external_faces(conn, X):
    r"""External faces of a block of tetrahedra or wedges as contact segments

    Parameters
    ----------
    conn : (ne, nen) int array
        Connectivity of :class:`Tet4` (4), :class:`Penta6` (6), :class:`Tet10M` (10) or
        :class:`~crashproof.explicit.c3d10m.C3D10M` (11, the internal node has no face).
    X : (nn, 3) array
        Nodal coordinates (for the orientation check).

    Returns
    -------
    segs : (ns, 4) int64 array
        Segments for :class:`crashproof.explicit.contact.Surface`: quadrilaterals, or triangles
        with the third node repeated, numbered so that `(\boldsymbol x_3 - \boldsymbol x_1)
        \times (\boldsymbol x_4 - \boldsymbol x_2)` points out of the element.
    elem : (ns,) int64 array
        Element of each segment (for the deletion of the segments of eroded elements).

    Notes
    -----
    A face is external when no other element of ``conn`` has a face with the same nodes.
    The ten-node faces are split into their four flat triangles (corners and middle), the faces
    of the composite element; the same split of OpenRadioss for ``/TETRA10`` surfaces ("four
    triangular segments are created for each tetra10 element face", Radioss Reference Guide).
    """
    conn = np.asarray(conn, np.int64)
    if conn.shape[1] == 11:
        conn = conn[:, :10]
    ne, nen = conn.shape
    lf = _local_faces(nen)
    segs, elem = [], []
    if nen == 10:
        # external parent faces from the corner triangles, then their four sub-triangles
        par = conn[:, _TET_FACES].reshape(-1, 3)
        key = np.sort(par, 1)
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        ext = (cnt[inv.reshape(-1)] == 1).reshape(ne, 4)
        for f in range(4):
            e = np.nonzero(ext[:, f])[0]
            for k in range(4):
                tri = conn[e][:, list(lf[4 * f + k])]
                segs.append(np.concatenate((tri, tri[:, 2:3]), 1))
                elem.append(e)
    else:
        for f in lf:
            fn = conn[:, list(f)]
            segs.append(np.concatenate((fn, fn[:, 2:3]), 1) if len(f) == 3 else fn)
            elem.append(np.arange(ne))
        segs = np.concatenate(segs)
        elem = np.concatenate(elem)
        key = np.array([sorted(set(s)) + [-1] * (4 - len(set(s))) for s in segs.tolist()])
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        ext = cnt[inv.reshape(-1)] == 1
        segs, elem = [segs[ext]], [elem[ext]]
    segs = np.concatenate(segs) if segs else np.zeros((0, 4), np.int64)
    elem = np.concatenate(elem) if elem else np.zeros(0, np.int64)
    # orientation check: the normal points away from the element centroid
    X = np.asarray(X, float)
    if len(segs):
        xs = X[segs]
        n = np.cross(xs[:, 2] - xs[:, 0], xs[:, 3] - xs[:, 1])
        cen = X[conn[elem, :4 if nen == 10 else nen]].mean(1)
        inward = (n * (xs.mean(1) - cen)).sum(1) < 0
        tri = segs[:, 2] == segs[:, 3]
        ft, fq = inward & tri, inward & ~tri
        segs[ft] = segs[ft][:, [0, 2, 1, 1]]
        segs[fq] = segs[fq][:, [0, 3, 2, 1]]
    return segs.astype(np.int64), elem.astype(np.int64)


# ---------------------------------------------------------------------------------------------
def _signed_volume_tet(X, t):
    x = X[t]
    return np.einsum('ij,ij->i', np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0])


def face_stiffness(segs, elem, X, V, K, nen):
    r"""Contact stiffness ``K S^2 / V`` of the outer faces of a block of solids

    Parameters
    ----------
    segs, elem : arrays
        Output of :func:`external_faces`.
    X : (nn, 3) float array
        Nodal coordinates.
    V : (ne,) float array
        Element volumes.
    K : float
        Bulk modulus.
    nen : int
        Nodes per element (4, 6 or 10).

    Returns
    -------
    kseg : (ns,) float array
        Segment stiffness for :class:`crashproof.explicit.contact.Surface`.

    Notes
    -----
    `k = K S^2 / V` with the segment area `S` and the volume `V` of the element under it, the
    stiffness of the OpenRadioss interfaces for solids (``Stfac B S^2/V``, Radioss Reference
    Guide). The ten-node faces are split into four triangles of a quarter of the face area;
    the volume under each is that of the sub-tetrahedron, `V/8` for straight edges. Using the
    element volume there would make the penalty 16 times softer than that of the four-node
    tetrahedron on the same corners (in the ball impact of ``verif/crash/tetpenta`` most of the
    impact energy then went into the penalty).
    """
    xf = np.asarray(X, float)[segs]
    S = 0.5 * np.linalg.norm(np.cross(xf[:, 2] - xf[:, 0], xf[:, 3] - xf[:, 1]), axis=1)
    Ve = np.asarray(V, float)[elem] / (8. if nen in (10, 11) else 1.)
    return K * S ** 2 / Ve


def _wedge_from_hex(c):
    r"""Six-node wedge from a hexahedron (8 node ids) with two parallel collapsed edges on one
    face, or ``None``"""
    from ..hex8 import NXI, NETA, NZETA
    xi = np.stack((NXI, NETA, NZETA), 1).astype(int)
    pairs = [(a, b) for a in range(8) for b in range(a + 1, 8)
             if (np.abs(xi[a] - xi[b]).sum() == 2) and c[a] == c[b]]
    if len(pairs) != 2:
        return None
    (a1, b1), (a2, b2) = pairs
    d = int(np.nonzero(xi[a1] != xi[b1])[0][0])                                   # edge direction
    if int(np.nonzero(xi[a2] != xi[b2])[0][0]) != d:
        return None
    n = [k for k in range(3) if k != d and xi[a1][k] == xi[a2][k]]
    if len(n) != 1:
        return None
    n = n[0]
    e = 3 - d - n                                                                 # extrusion axis
    tri = []
    for side in (-1, 1):
        nodes = [k for k in range(8) if xi[k][e] == side]
        # order around the face: by angle in the (d, n) plane, merged pair once
        seen, row = set(), []
        for k in sorted(nodes, key=lambda k: math.atan2(xi[k][n], xi[k][d])):
            if c[k] not in seen:
                seen.add(c[k])
                row.append((k, c[k]))
        if len(row) != 3:
            return None
        tri.append(row)
    bot = tri[0]
    top = []
    for k, _ in bot:
        # top node: same (d, n) natural coordinates
        kk = [j for j in range(8)
              if xi[j][e] == 1 and xi[j][d] == xi[k][d] and xi[j][n] == xi[k][n]][0]
        top.append(c[kk])
    return [nid for _, nid in bot] + top


def brick_to_tet_penta(conn, X):
    r"""Split degenerated eight-node bricks into hexahedra, wedges and tetrahedra

    Parameters
    ----------
    conn : (ne, 8) int array
        Brick connectivity (``/BRICK`` order, 0-based), some with repeated nodes.
    X : (nn, 3) array
        Coordinates (orientation of the results).

    Returns
    -------
    dict
        ``'hex'``, ``'penta'``, ``'tet'``, ``'other'``: ``(rows, conn)`` with the element rows of
        ``conn`` and the connectivity (8, 6, 4 nodes; ``other`` the bricks left as they are:
        five distinct nodes (pyramids) or collapse patterns that are not a wedge).

    Notes
    -----
    A brick with four distinct nodes is a tetrahedron; one with six distinct nodes and two
    parallel edges of one face collapsed (e.g. the usual ``n3 = n4``, ``n7 = n8``) is a wedge
    whose triangles are the two faces holding the collapsed edges. The nodes are reordered
    for a positive volume.
    """
    conn = np.asarray(conn, np.int64)
    X = np.asarray(X, float)
    out = {k: ([], []) for k in ('hex', 'penta', 'tet', 'other')}
    for i, c in enumerate(conn.tolist()):
        u = list(dict.fromkeys(c))
        if len(u) == 8:
            out['hex'][0].append(i)
            out['hex'][1].append(c)
        elif len(u) == 4:
            out['tet'][0].append(i)
            out['tet'][1].append(u)
        elif len(u) == 6:
            w = _wedge_from_hex(c)
            if w is None:
                out['other'][0].append(i)
                out['other'][1].append(c)
            else:
                out['penta'][0].append(i)
                out['penta'][1].append(w)
        else:
            out['other'][0].append(i)
            out['other'][1].append(c)
    res = {}
    for k, (rows, cc) in out.items():
        nen = {'hex': 8, 'penta': 6, 'tet': 4, 'other': 8}[k]
        cc = np.array(cc, np.int64).reshape(-1, nen)
        if k == 'tet' and len(cc):
            neg = _signed_volume_tet(X, cc) < 0
            cc[neg] = cc[neg][:, [0, 2, 1, 3]]
        if k == 'penta' and len(cc):
            x = X[cc]
            n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
            h = x[:, 3:].mean(1) - x[:, :3].mean(1)
            neg = (n * h).sum(1) < 0
            cc[neg] = cc[neg][:, [0, 2, 1, 3, 5, 4]]
        res[k] = (np.array(rows, np.int64), cc)
    return res


# ---------------------------------------------------------------------------------------------
def box_mesh(nx, ny, nz, size=(1., 1., 1.), kind='tet4'):
    r"""Structured mesh of a box `[0, a] \times [0, b] \times [0, c]` with tetrahedra or wedges

    Parameters
    ----------
    nx, ny, nz : int
        Hexahedral cells along x, y, z.
    size : tuple of float
        ``(a, b, c)``.
    kind : {'tet4', 'tet10', 'penta6'}
        Six tetrahedra per cell (Kuhn split along the main diagonal, conforming), the same with
        mid-edge nodes (shared between elements, at the middle of the edges), or two wedges per
        cell (triangles in the x-y plane, extruded along z).

    Returns
    -------
    X : (nn, 3) array
    conn : (ne, nen) int64 array
        Positively oriented connectivity of :class:`Tet4`, :class:`Tet10M` or :class:`Penta6`.
    """
    xs, ys, zs = (np.linspace(0., s, n + 1) for s, n in zip(size, (nx, ny, nz)))
    idx = lambda i, j, k: (k * (ny + 1) + j) * (nx + 1) + i
    X = np.array([[x, y, z] for z in zs for y in ys for x in xs])
    hexes = np.array([[idx(i, j, k), idx(i + 1, j, k), idx(i + 1, j + 1, k), idx(i, j + 1, k),
                       idx(i, j, k + 1), idx(i + 1, j, k + 1), idx(i + 1, j + 1, k + 1),
                       idx(i, j + 1, k + 1)]
                      for k in range(nz) for j in range(ny) for i in range(nx)], np.int64)
    if kind == 'penta6':
        conn = np.concatenate((hexes[:, [0, 1, 2, 4, 5, 6]], hexes[:, [0, 2, 3, 4, 6, 7]]))
        return X, conn
    # Kuhn split: paths from (0,0,0) to (1,1,1) along the six permutations of the axes
    bit = {(0, 0, 0): 0, (1, 0, 0): 1, (1, 1, 0): 2, (0, 1, 0): 3, (0, 0, 1): 4, (1, 0, 1): 5,
           (1, 1, 1): 6, (0, 1, 1): 7}
    tets = []
    import itertools
    for perm in itertools.permutations(range(3)):
        p = [0, 0, 0]
        path = [bit[tuple(p)]]
        for a in perm:
            p[a] = 1
            path.append(bit[tuple(p)])
        tets.append(path)
    conn = hexes[:, np.array(tets)].reshape(-1, 4)
    neg = _signed_volume_tet(X, conn) < 0
    conn[neg] = conn[neg][:, [0, 2, 1, 3]]
    if kind == 'tet4':
        return X, conn
    if kind != 'tet10':
        raise ValueError(kind)
    e = conn[:, TET10_EDGES].reshape(-1, 2)
    key = np.sort(e, 1)
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    Xm = 0.5 * (X[uk[:, 0]] + X[uk[:, 1]])
    mid = len(X) + inv.reshape(-1, 6)
    return np.vstack((X, Xm)), np.concatenate((conn, mid), 1).astype(np.int64)
