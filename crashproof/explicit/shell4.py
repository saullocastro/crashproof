r"""
Four-node shell with one in-plane point (:mod:`crashproof.explicit.shell4`)
===========================================================================

:class:`Shell4` is an element block of the general explicit solver
(:class:`crashproof.explicit.solver.CrashSolver`): four-node shells with one in-plane integration
point, ``N`` points through the thickness, corotational kinematics of Belytschko, Lin and Tsay
(1984), rotations at the nodes and the hourglass control of the OpenRadioss ``Ishell = 1`` and
``Ishell = 4`` shells. :class:`ShellQEPH` is the one-point shell with the physical hourglass
stabilisation of Zeng and Combescure (1998), the OpenRadioss ``Ishell = 24`` (QEPH). The
materials of the integration points are those of :mod:`crashproof.explicit.plane_stress`
(re-exported here: :class:`ElasticPlaneStress`). Vectorised over the elements in torch
(``float64``, CPU or CUDA); the reference of the fused kernels written later.

Units are those of the model (e.g. kg, mm, ms with forces in kN and stresses in GPa).
"""
import math

import inspect
import warnings

import numpy as np
import torch

from .plane_stress import ElasticPlaneStress, shell_equivalent_strain_rate
from .determinism import index_add
from . import s4r_hourglass, shell_viscosity
from .section_shear import bind_section, check_factor, dt_factor
from .step_bound import laminate_factor

__all__ = ['Shell4', 'ShellQEPH', 'thickness_rule', 'section_points', 'ElasticPlaneStress', 'set_dt_delete',
           'set_dt_damaged', 'MAX_THICKNESS_POINTS']


# ---------------------------------------------------------------------------------------------
def scaled_gyration2(x, A, t):
    r"""Rotary inertia of a node over its mass in S4 and S4R of Abaqus/Explicit, `A/12 + R\,t^2/12`; see the Notes of :class:`Shell4`, Masses

    Parameters
    ----------
    x : (ne, 4, 3) tensor
        Initial positions of the nodes.
    A, t : (ne,) tensors
        Initial area and thickness.

    Returns
    -------
    (ne,) tensor
        Squared radius of gyration, length^2.
    """
    a, b = 0.25 * (x[:, 1] + x[:, 2] - x[:, 0] - x[:, 3]), 0.25 * (x[:, 2] + x[:, 3] - x[:, 0] - x[:, 1])
    L = 2. * torch.linalg.cross(a, b).norm(dim=1) / torch.maximum(a.norm(dim=1), b.norm(dim=1))
    return A / 12. + t * t / 12. * (16. + (0.75 * L * L / (t * t)) ** 4) ** 0.25


def _blocks_of(model, blocks, ok, what):
    r"""Indices of the blocks of ``model`` (all or ``blocks``) for which ``ok(block)``; a named
    block that fails ``ok`` raises ``ValueError`` (``what``: the option)"""
    idx = range(len(model.blocks)) if blocks is None else blocks
    out = []
    for i in idx:
        b = model.blocks[i]
        if not ok(b):
            if blocks is not None:
                raise ValueError('block %d (%s) has no %s' % (i, type(b).__name__, what))
            continue
        out.append(i)
    return out


def _dt_shell_types():
    from .shell3 import Shell3
    from .shell4fi import Shell4FI
    return (Shell4, Shell3, Shell4FI)


def set_dt_delete(model, dt=0., ratio=0., blocks=None, per_element=False):
    r"""Switch on the time-step deletion of the shell blocks (off by default)

    Parameters
    ----------
    model : Model
        Its :class:`Shell4` / :class:`ShellQEPH` blocks (also the compiled ones),
        :class:`~crashproof.explicit.shell3.Shell3` and
        :class:`~crashproof.explicit.shell4fi.Shell4FI` blocks get the attributes; call before
        the solver is created (the thresholds are fixed in ``setup``).
    dt : float, optional
        Absolute threshold, model time units, before the safety factor (``dt_delete``).
    ratio : float, optional
        Threshold as a fraction of the initial element time step (``dt_delete_ratio``): of the
        smallest one of each block by default, of each element's own with ``per_element``.
    blocks : sequence of int, optional
        Indices of the blocks; default all shell blocks of the types above.
    per_element : bool, optional
        Compare each element's time step with ``ratio`` times its own initial time step (the
        stable time increment ratio of Abaqus/Explicit) instead of the smallest of the block
        (``dt_delete_per_element``). Default False.

    Returns
    -------
    list of int
        Indices of the blocks changed.

    Notes
    -----
    A live element whose time step on the current geometry falls below
    `\max(dt,\ ratio\,\min_e \Delta t_e^0)` (block ratio) or `\max(dt,\ ratio\,\Delta
    t_e^0)` (``per_element``) is deleted; see the Notes of :class:`Shell4` (time-step deletion).
    Other element types are not changed (a ``ValueError`` if one is named in ``blocks``).
    """
    if dt < 0 or ratio < 0 or ratio >= 1:
        raise ValueError('dt >= 0 and 0 <= ratio < 1')
    out = _blocks_of(model, blocks, lambda b: isinstance(b, _dt_shell_types()), 'time-step deletion')
    for i in out:
        b = model.blocks[i]
        b.dt_delete, b.dt_delete_ratio = float(dt), float(ratio)
        b.dt_delete_per_element = bool(per_element)
    return out


def set_dt_damaged(model, on=True, floor=0.01, blocks=None):
    r"""Time step of the shells on the current damaged moduli (off by default)

    Parameters
    ----------
    model : Model
        Its shell blocks (:class:`Shell4`, :class:`ShellQEPH`, also compiled,
        :class:`~crashproof.explicit.shell3.Shell3`,
        :class:`~crashproof.explicit.shell4fi.Shell4FI`) with a layered section whose plies are
        all :class:`~crashproof.explicit.ply_damage.PlyDamage` or elastic
        :class:`~crashproof.explicit.composite.OrthotropicPlaneStress`; call before the solver
        is created.
    on : bool, optional
        Switch on (default) or off (``dt_damaged``).
    floor : float, optional
        Smallest stiffness ratio `r_{min}` (``dt_damaged_floor``): the time step grows at most
        by `1/\sqrt{r_{min}}` (default 0.01: 10 times).
    blocks : sequence of int, optional
        Indices of the blocks; default all the blocks above.

    Returns
    -------
    list of int
        Indices of the blocks changed.

    Raises
    ------
    ValueError
        If a named block is of another type or has another material, or ``floor`` is not in
        (0, 1].

    Notes
    -----
    See the Notes of :class:`Shell4` (time step on the damaged moduli).
    """
    if not 0. < floor <= 1.:
        raise ValueError('floor must be in (0, 1]')
    out = _blocks_of(model, blocks, lambda b: isinstance(b, _dt_shell_types()) and _dmg_section_ok(b.material),
                     'layered section of PlyDamage / OrthotropicPlaneStress plies (time step on the damaged moduli)')
    for i in out:
        b = model.blocks[i]
        b.dt_damaged, b.dt_damaged_floor = bool(on), float(floor)
    return out


def _dmg_section_ok(sec):
    r"""True for a layered section whose plies are all PlyDamage or elastic orthotropic"""
    from .composite import LayeredSection, OrthotropicPlaneStress
    from .ply_damage import PlyDamage
    return isinstance(sec, LayeredSection) and all(type(m) in (PlyDamage, OrthotropicPlaneStress)
                                                   for m, _ in sec._groups)


def _ply_q(m, sv):
    r"""In-plane stiffness `Q_{11}, Q_{12}, Q_{22}, Q_{66}` (n, 4) of points of the ply material
    ``m`` in the ply axes, with the damage and signs of the states ``sv`` (n, nsv) and undamaged
    (PlyDamage, as :meth:`PlyDamage.stress`); the elastic orthotropic ply gives its ``Q`` twice"""
    from .ply_damage import SV, PlyDamage
    n = sv.shape[0]
    if isinstance(m, PlyDamage):
        e, dv = sv[:, SV['eps']], sv[:, SV['dv']]
        t1, t2, _ = m.signs(e, dv)
        out = []
        for df, dm, ds in (m._select(dv, t1, t2), (torch.zeros_like(e[:, 0]),) * 3):
            D = 1. - (1. - df) * (1. - dm) * m.nu12 * m.nu21
            out.append(torch.stack(((1. - df) * m.E1 / D, (1. - df) * (1. - dm) * m.nu21 * m.E1 / D,
                                    (1. - dm) * m.E2 / D, (1. - ds) * m.G12), 1))
        return out
    Q = m.Q
    q = torch.tensor([Q[0, 0], Q[0, 1], Q[1, 1], Q[2, 2]], dtype=sv.dtype, device=sv.device).expand(n, 4)
    return q, q


def _section_stiffness(sec, sv, c, s, wN):
    r"""Damaged and undamaged membrane stiffness (ne, 3, 3) of a layered section in the element
    axes, `\sum_k w_k T_k^T Q_k T_k` over the points (states ``sv`` (ne, N, nsv), ply-angle
    cosines and sines ``c``, ``s`` (ne, N), weights ``wN`` (N,))"""
    ne, N = sv.shape[0], sv.shape[1]
    q = torch.zeros(ne, N, 4, dtype=sv.dtype, device=sv.device)
    q0 = torch.zeros_like(q)
    for m, slots in sec._groups:
        sl = torch.as_tensor(slots, device=sv.device)
        a, b = _ply_q(m, sv[:, sl].reshape(ne * len(slots), -1))
        q[:, sl], q0[:, sl] = a.reshape(ne, len(slots), 4), b.reshape(ne, len(slots), 4)
    cc, ss, cs = c * c, s * s, c * s
    z = torch.zeros_like(c)
    T = torch.stack((torch.stack((cc, ss, cs), -1), torch.stack((ss, cc, -cs), -1),
                     torch.stack((-2. * cs, 2. * cs, cc - ss), -1)), -2)          # (ne, N, 3, 3)
    out = []
    for x in (q, q0):
        Q = torch.stack((torch.stack((x[..., 0], x[..., 1], z), -1), torch.stack((x[..., 1], x[..., 2], z), -1),
                         torch.stack((z, z, x[..., 3]), -1)), -2)
        out.append(torch.einsum('n,enai,enab,enbj->eij', wN, T, Q, T))
    return out


def _cubic_max(I1, I2, I3):
    r"""Largest root of `\lambda^3 - I_1\lambda^2 + I_2\lambda - I_3` (three real roots),
    trigonometric form (``cubic_max`` of ``csrc/fex_shell.h``)"""
    a = I1 / 3.
    p = I2 - I1 * a
    q = -2. * a * a * a + a * I2 - I3
    neg = p < 0.
    ps = torch.where(neg, p, -torch.ones_like(p))
    m = 2. * torch.sqrt(-ps / 3.)
    x = torch.clamp(3. * q / (ps * m), -1., 1.)
    trig = a + m * torch.cos(torch.acos(x) / 3.)
    cb = a + torch.sign(-q) * (-q).abs() ** (1. / 3.)
    return torch.where(neg, trig, cb)


def _lam_gc(gxx, gyy, gxy, C):
    r"""Largest eigenvalue (ne,) of `G C` with `G` of the centre derivatives (normalised) and the
    section stiffness ``C`` (ne, 3, 3) (``lam_gc`` of ``csrc/fex_shell.h``)"""
    z = torch.zeros_like(gxx)
    G = torch.stack((torch.stack((gxx, z, gxy), -1), torch.stack((z, gyy, gxy), -1),
                     torch.stack((gxy, gxy, gxx + gyy), -1)), -2)
    P = G @ C
    I1 = P[:, 0, 0] + P[:, 1, 1] + P[:, 2, 2]
    I2 = (P[:, 0, 0] * P[:, 1, 1] - P[:, 0, 1] * P[:, 1, 0]) + (P[:, 0, 0] * P[:, 2, 2] - P[:, 0, 2] * P[:, 2, 0]) \
        + (P[:, 1, 1] * P[:, 2, 2] - P[:, 1, 2] * P[:, 2, 1])
    I3 = torch.linalg.det(P)
    return _cubic_max(I1, I2, I3)


def dmg_dt_factor(sec, sv, c, s, wN, G, Gts, kshear, rot):
    r"""Factor of the element time step on the damaged moduli, see the Notes of :class:`Shell4`

    Parameters
    ----------
    sec : LayeredSection
        Section (PlyDamage or elastic orthotropic plies).
    sv : (ne, N, nsv) tensor
        States of the points.
    c, s : (ne, N) tensors
        Cosine and sine of the ply angle of each point in the element axes.
    wN : (N,) tensor
        Weights of the points (sum 1).
    G : tuple of three (ne,) tensors
        `G_{xx} = \sum_I m_I^{-1} b_{xI}^2`, `G_{yy}`, `G_{xy}` of the centre strain operator
        of the current geometry with the nodal masses `m_I` relative to their mean.
    Gts : (ne, 2, 2) tensor
        Transverse shear stiffness of the section (element axes).
    kshear : float
        Transverse shear factor.
    rot : (ne,) tensor
        `m_I / I_I` of the nodes (mass over rotary inertia), for the transverse shear bound.

    Returns
    -------
    (ne,) tensor
        `1/\sqrt{r}`, 1 where the geometry is degenerate.
    """
    gxx, gyy, gxy = G
    sg = gxx + gyy
    ok = (sg > 0) & torch.isfinite(sg)
    sg1 = torch.where(ok, sg, torch.ones_like(sg))
    gxx, gyy, gxy = gxx / sg1, gyy / sg1, gxy / sg1
    C, C0 = _section_stiffness(sec, sv, c, s, wN)
    l0 = _lam_gc(gxx, gyy, gxy, C0)
    ok = ok & (l0 > 0)
    l0 = torch.where(ok, l0, torch.ones_like(l0))
    r = _lam_gc(gxx, gyy, gxy, C) / l0
    h = 0.5 * (Gts[:, 0, 0] - Gts[:, 1, 1])
    gts = 0.5 * (Gts[:, 0, 0] + Gts[:, 1, 1]) + torch.sqrt(h * h + Gts[:, 0, 1] * Gts[:, 0, 1])
    hg = 0.5 * (gxx - gyy)
    g2 = 0.5 * (gxx + gyy) + torch.sqrt(hg * hg + gxy * gxy)
    rts = kshear * gts * (g2 + rot / (4. * sg1)) / l0
    r = torch.where(r >= rts, r, rts)
    return r, ok, l0


#: Largest number of points through the thickness of :func:`thickness_rule` (the Abaqus limit
#: of Simpson integration of a homogeneous shell section)
MAX_THICKNESS_POINTS = 15


def thickness_rule(N, rule='trapezoid'):
    r"""Positions and weights of the points through the thickness

    Parameters
    ----------
    N : int
        Number of points, ``1 <= N <= 15``.
    rule : {'trapezoid', 'simpson'}
        Weights of the ``N`` equally spaced points: ``'trapezoid'`` (default; the OpenRadioss
        rule, see Notes) or ``'simpson'`` (composite Simpson rule, Abaqus' default for a
        homogeneous shell section; ``N`` odd).

    Returns
    -------
    zeta : (N,) ndarray
        Positions as fractions of the thickness, from ``-1/2`` (bottom) to ``1/2`` (top).
    wN : (N,) ndarray
        Weights of the membrane resultants, ``N = t sum_k wN_k sigma_k`` (sum 1).
    wM : (N,) ndarray
        Weights of the moments, ``M = t^2 sum_k wM_k sigma_k``.

    Notes
    -----
    **Trapezoid** (default). The rule of the Radioss Theory Manual (Forces and Moments
    Calculation, Table 4) for ``/PROP/SHELL`` with ``N`` points: ``N`` equally spaced points
    from the bottom to the top surface, ``zeta_k = -1/2 + k h`` with ``h = 1/(N - 1)``, and a
    stress varying linearly between two points. With the hat functions `\phi_k(\zeta)` of that
    interpolation the resultants are

    .. math::
        N = t \sum_k \sigma_k \int_{-1/2}^{1/2} \phi_k \, d\zeta, \qquad
        M = t^2 \sum_k \sigma_k \int_{-1/2}^{1/2} \zeta \phi_k \, d\zeta

    which give the trapezoidal weights `w^N_k = h` (`h/2` at the surfaces) and
    `w^M_k = h \zeta_k` (`h/2 \, (\pm 1/2 \mp h/3)` at the surfaces); the values of Table 4 of the
    manual, e.g. `w^M = \pm 0.0521, \pm 0.0625, 0` for ``N = 5``. Both are exact for the elastic
    stress, linear in `\zeta`. ``N = 1`` is a membrane: `w^N = 1`, `w^M = 0`.

    **Simpson** (``rule='simpson'``). The same points with the composite Simpson weights
    `w^N_k = \tfrac{h}{3} (1, 4, 2, 4, \dots, 2, 4, 1)_k` and `w^M_k = w^N_k \zeta_k`, the rule
    of Abaqus for homogeneous shell sections (Abaqus Analysis User's Guide, *Using a shell
    section integrated during the analysis*: Simpson's rule by default, an odd number of
    points, at most 15, the first and last on the surfaces). Exact for a stress up to cubic in
    `\zeta`, so equal to the trapezoid for elastic resultants; in plasticity it weighs the
    inner points more (``N = 5``: `w^N = (1, 4, 2, 4, 1)/12` against `(1, 2, 2, 2, 1)/8`).
    ``N`` must be odd; ``N = 1`` is the membrane.
    """
    N = int(N)
    if N < 1 or N > MAX_THICKNESS_POINTS:
        raise ValueError('N must be 1 to %d' % MAX_THICKNESS_POINTS)
    if rule not in ('trapezoid', 'simpson'):
        raise ValueError("rule must be 'trapezoid' or 'simpson'")
    if N == 1:
        return np.zeros(1), np.ones(1), np.zeros(1)
    h = 1. / (N - 1)
    z = -0.5 + h * np.arange(N)
    if rule == 'simpson':
        if N % 2 == 0:
            raise ValueError('the Simpson rule needs an odd number of points (N = %d)' % N)
        wN = np.where(np.arange(N) % 2 == 1, 4., 2.) * h / 3.
        wN[[0, -1]] = h / 3.
        return z, wN, wN * z
    wN = np.full(N, h)
    wN[[0, -1]] = h / 2
    wM = h * z
    wM[0] = -h / 2 * (0.5 - h / 3)
    wM[-1] = h / 2 * (0.5 - h / 3)
    return z, wN, wM


def _check_rule(rule, material, N):
    r"""Validate the ``thickness_rule`` of a shell block (``N`` and the rule, see
    :func:`thickness_rule`); a layered section keeps its own points"""
    if hasattr(material, 'zeta'):
        if rule not in ('trapezoid', 'simpson'):
            raise ValueError("thickness_rule must be 'trapezoid' or 'simpson'")
        return rule
    thickness_rule(N, rule)
    return rule


def _accepts(fn, name):
    r"""``True`` if the callable ``fn`` has a parameter ``name``"""
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def section_points(material, N, rule='trapezoid', offset=0.):
    r"""Points through the thickness of a shell with ``material``

    Parameters
    ----------
    material : object
        Point material; a layered section (:class:`crashproof.explicit.composite.LayeredSection`)
        has ``zeta``, ``wN``, ``wM`` and ``N``.
    N : int
        Number of points of :func:`thickness_rule`, used when the material has no ``zeta``.
    rule : {'trapezoid', 'simpson'}
        Rule of :func:`thickness_rule` (not used for a layered section).
    offset : float
        Distance from the mid-surface to the surface of the nodes along the normal, as a fraction of the thickness. Default 0.

    Returns
    -------
    zeta, wN, wM : (N,) ndarrays
        Positions and weights, the meaning of :func:`thickness_rule`; with an offset measured from the surface of the nodes.

    Notes
    -----
    With the offset `o` the point at `\zeta` from the mid-surface is at `\zeta - o` from the nodes: `w^N` stays, and the moment about the
    surface of the nodes `\int \sigma (\zeta - o)\, d\zeta` gives `w^M - o\,w^N`, for every rule.
    """
    if hasattr(material, 'zeta'):
        z, wN, wM = (np.asarray(getattr(material, k), float) for k in ('zeta', 'wN', 'wM'))
    else:
        z, wN, wM = thickness_rule(N, rule)
    return (z - offset, wN, wM - offset * wN) if offset else (z, wN, wM)


def check_offset(offset, material):
    r"""The argument ``offset`` of a shell block

    Parameters
    ----------
    offset : float
        Distance from the mid-surface to the surface of the nodes along the normal, as a fraction of the thickness.
    material : object
        Material or layered section of the block.

    Returns
    -------
    float
        The offset.

    Raises
    ------
    ValueError
        An offset outside of -0.5 to 0.5: the rotary inertia of Abaqus/Explicit is not known there (:func:`offset_gyration2`).
    NotImplementedError
        With a material whose strain rate is that of the element (``vp = 2``): its bending part is that of the mid-surface.
    """
    o = float(offset)
    if not abs(o) <= 0.5:
        raise ValueError('offset must be a fraction of the thickness from -0.5 to 0.5, not %g' % o)
    if o:
        todo = [p.material for p in material.plies] if hasattr(material, 'plies') else [material]
        for m in todo:
            m = getattr(m, 'material', m)                       # within a failure model
            h = getattr(m, 'h', None)
            if getattr(h, 'vp', 1) == 2 and (getattr(h, 'c', 0.) != 0. or np.size(getattr(h, 'rates', None) or 0.) > 1):
                raise NotImplementedError('a shell with an offset and a material with the strain rate of the element (vp = 2)')
    return o


def offset_gyration2(offset, t, L):
    r"""Rotary inertia that an offset adds to a node of a shell, over the mass of the node, as Abaqus/Explicit has it

    Parameters
    ----------
    offset : float
        Offset `o` as a fraction of the thickness, -0.5 to 0.5.
    t : (ne,) tensor
        Thickness `h`, unit of length.
    L : (ne,) tensor
        Length of the element in the scaling of the rotary inertia: `2|\boldsymbol g_1\times\boldsymbol g_2| / \max(|\boldsymbol g_1|,
        |\boldsymbol g_2|)` of a quadrilateral, the shortest side of a triangle (:func:`~crashproof.explicit.shell_viscosity.viscous_lengths`).

    Returns
    -------
    (ne,) tensor
        The addition, unit of length squared; 0 without an offset.

    Notes
    -----
    Abaqus/Explicit keeps the mass and its centre on the surface of the nodes: there is no coupling between translation and rotation. Its manual
    says that the rotary inertia is scaled with the square of the offset, for stability, and that this can be an error for large
    offsets (Elements Guide 2021, *Defining the initial geometry of conventional shell elements*). It gives no equation. Measured on the kinetic
    energy of single elements (S4R, S4, S3R, ``verif/crash/shell_offset``), with `h_o = h\,(1 + |o|)`:

    .. math::
        \frac{I}{m} = \frac{A}{12} + \frac{h_o^2}{12} R(h_o) + k\,R(h_o)^2\,(o h)^2, \qquad
        R(h) = \left[16 + \left(\frac{3 L^2}{4 h^2}\right)^4\right]^{1/4} .

    `k = 3/4` for `h \le L/4`, where the equation meets Abaqus to 1e-5. In thicker elements `k` changes to 3 without a simple law; here it is
    linear up to `h = L/3` and lower than Abaqus: at the offset 0.5 Abaqus has up to 1.4 times this
    value for `h` from `L/3` to `L/2`, 2.1 times it for `h = L`, and for small offsets the ratio can be larger.
    The addition is this value less the one for `o = 0`.

    **It is large**: for `h \ll L` about `0.083\,L^4/h^2` at the offset 0.5, a radius of gyration of `3.6\,L` for `h = 0.08\,L`. The true one is
    `|o| h`. Waves shorter than some ten times this radius are slowed down, in Abaqus and here; the remedy is a shell with its
    nodes on the mid-surface.
    """
    if not offset:
        return torch.zeros_like(t)
    o = abs(float(offset))
    R = lambda h: (16. + (0.75 * L * L / (h * h)) ** 4) ** 0.25
    ho = t * (1. + o)
    k = 0.75 + 2.25 * ((t / L - 0.25) * 12.).clamp(0., 1.)
    return ho * ho / 12. * R(ho) - t * t / 12. * R(t) + k * (R(ho) * o * t) ** 2


# ---------------------------------------------------------------------------------------------
class Shell4:
    r"""Block of four-node shells with one-point in-plane integration

    Parameters
    ----------
    conn : (ne, 4) int array
        Connectivity (0-based node indices), counter-clockwise about the normal. A triangle is a
        quadrilateral with ``conn[:, 2] == conn[:, 3]`` (no hourglass control then).
    t : float or (ne,) array
        Initial thickness.
    material : object
        Material of the points through the thickness with the interface of
        :mod:`crashproof.explicit.plane_stress` (``E``, ``nu``, ``rho``, ``nsv``, ``sv0``,
        ``update(deps, sig_old, sv, dt, epsd)`` returning ``(sig, sv, dener, de33)``, optional
        ``delete_flag(sv)``); the element strain rate of
        :func:`~crashproof.explicit.plane_stress.shell_equivalent_strain_rate` is passed as
        ``epsd``, and `\sqrt{A}` as ``charlen`` when ``update`` accepts it. A layered section
        (:class:`~crashproof.explicit.composite.LayeredSection`) also gives the points through the
        thickness (``N``, ``zeta``, ``wN``, ``wM``), the ply axes from ``bind(R0)`` and the
        transverse shear stiffness ``Gts``.
    N : int
        Number of points through the thickness (1 to 15), see :func:`thickness_rule`.
        Default 5. Ignored for a layered section (``material.N``).
    ishell : int
        1 or 4, the OpenRadioss formulation flag of ``/PROP/SHELL`` reproduced: 1 (flat
        kinematics), 4 (with the correction for warped elements). Default 1. ``Ishell = 24``
        is :class:`ShellQEPH`.
    hm, hf, hr : float
        Hourglass coefficients of the membrane, out-of-plane and rotational modes (``/PROP/SHELL``
        defaults 0.01).
    shear_factor : float or 'section'
        Transverse shear factor, default 5/6, of the mean transverse shear moduli of the plies. ``'section'``: the stiffness
        of the layered section from the equilibrium of the plies, in two directions (:mod:`crashproof.explicit.section_shear`);
        needed for a sandwich. 5/6 for a single material.
    ithick : bool
        Update the thickness from the thickness strain of the points (``Ithick = 1``).
        Default ``False`` (constant thickness, the OpenRadioss default ``Ithick = 2``).
    frame : str
        Local frame: ``'bisector'`` (default, OpenRadioss without ``/SHFRA``) or ``'v4'``
        (OpenRadioss with ``/SHFRA/V4``); see :meth:`local_frame`.
    rotation_correction : str
        Second-order correction of the membrane strain increments for the rotation of the
        element during the increment: ``'full'`` (default), ``'normal'`` (normal strains only),
        ``'radioss'`` (the term of OpenRadioss for the chosen ``ishell``) or ``'none'``; see Notes.
    hg_energy : str
        Integration of the work of the elastic hourglass forces: ``'trapezoid'`` (default) or
        ``'radioss'`` (end-of-increment force, as OpenRadioss); see Notes.
    wave_speed : float, optional
        Wave speed `c` of the element time step. Default `\sqrt{E/\rho}`, the value OpenRadioss
        uses for its 4-node shells with ``/MAT/LAW1`` and ``/MAT/PLAS_JOHNS`` (element time step
        printed by its starter); `\sqrt{E/(\rho(1-\nu^2))}` is the plane-stress value.
    drilling : float
        Factor `s` of the drilling penalty of Abaqus/Explicit (its drill stiffness scale factor
        of ``*SECTION CONTROLS``): 0 (default) no stiffness about the normal, as OpenRadioss
        ``Idrill = 0``; 1 the default drill stiffness of Abaqus/Explicit S4R and S4RS. See Notes
        (drilling).
    drill_geometry : {None, 'initial', 'current'}
        Area and thickness of the drilling stiffness: ``'initial'`` (constant, energy-conserving)
        or ``'current'`` (the formulation before 2026-12, which creates energy in crushed
        elements). Default ``None``: the class attribute ``drill_geometry``, ``'initial'``.
        See Notes (drilling).
    thickness_rule : {'trapezoid', 'simpson'}
        Weights of the ``N`` points, see :func:`thickness_rule`: ``'trapezoid'`` (default, the
        OpenRadioss rule) or ``'simpson'`` (Abaqus S4R/S3R homogeneous sections; ``N`` odd).
        Ignored for a layered section.
    hg_visc_energy : {'end', 'trapezoid'}
        Integration of the work of the viscous hourglass forces: with their value at the end of
        the increment (default) or the mean of its two ends, which is the work they do in the
        discrete energy balance; see Notes. The motion is the same. Read at :meth:`setup`, so it
        can also be set as an attribute of the blocks made by a reader.
    hourglass : {'radioss', 'abaqus'}
        Hourglass control: that of ``hm``, ``hf`` and ``hr`` (default), or the one of S4R in Abaqus/Explicit with its transverse shear
        (:mod:`crashproof.explicit.s4r_hourglass`), which does not use these coefficients. The reader of Abaqus decks sets ``'abaqus'`` for S4R, with
        ``ishell=4``, without which a warped element that rotates gathers hourglass energy; see Notes.
    rotary : {'area', 'scaled'}
        Rotary inertia of the nodes: that of OpenRadioss (default) or of S4R in Abaqus/Explicit; see Notes (masses).
    offset : float
        Distance from the mid-surface to the surface of the nodes along the normal, as a fraction of the thickness, -0.5 to 0.5: 0.5 for nodes
        on the top face (``OFFSET`` of Abaqus). Default 0. See :func:`~crashproof.explicit.shell4.section_points` and
        :func:`~crashproof.explicit.shell4.offset_gyration2`; contacts need :func:`~crashproof.explicit.offset_surface.set_offset_surface`.

    Attributes
    ----------
    eint, ehg : (ne,) tensors
        Cumulative internal energy (membrane, bending, transverse shear and hourglass) and
        hourglass energy of each element.
    sig : (ne, N, 3) tensor
        Stresses ``[11, 22, 12]`` at the points, element axes.
    sv : (ne, N, nsv) tensor
        State variables of the material.
    tau : (ne, 2) tensor
        Transverse shear stresses ``[13, 23]`` (constant through the thickness).
    Nres, Mres, Qres : (ne, 3), (ne, 3), (ne, 2) tensors
        Membrane forces, moments and transverse shear forces per unit length, element axes.
    thk : (ne,) tensor
        Current thickness.
    hgf : (ne, 3) tensor
        Elastic part of the hourglass forces of the modes ``x``, ``y``, ``z``.
    hga : (ne, 12) tensor or None
        State of the control of S4R (``hourglass='abaqus'``), see :func:`crashproof.explicit.s4r_hourglass.setup`.
    active : (ne,) bool tensor
        Elements not eroded.
    off : (ne,) tensor
        Element factor of the progressive erosion (1 intact, 0 deleted).
    edis : (ne,) tensor
        Cumulative energy dissipated by the material (sum of ``dener`` times the volume of the
        points).
    mdr : (ne, 4) tensor
        Drilling moments of the nodes about the element normal (``drilling > 0``).
    edrill : (ne,) tensor
        Cumulative energy of the drilling moments (included in ``eint``, not in ``ehg``).

    Notes
    -----
    **Frame and kinematics.** At every increment the element axes `\boldsymbol{e}_1`,
    `\boldsymbol{e}_2`, `\boldsymbol{n}` are built on the current nodal positions
    `\boldsymbol{x}^{n+1}` (:meth:`local_frame`) and the half-step nodal velocities
    `\boldsymbol{v}^{n+1/2}` and angular velocities `\boldsymbol{\omega}^{n+1/2}` are expressed in
    them; the stresses are stored in these axes, which turn with the element (corotational
    formulation of Belytschko, Lin and Tsay, 1984). With
    the local coordinates `x_I`, `y_I` of the nodes and the area
    `A = \tfrac12 (x_{31} y_{42} - x_{42} y_{31})`, `x_{IJ} = x_I - x_J`, the derivatives of the
    bilinear shape functions at the centre are (Belytschko and Bachrach, 1986)

    .. math::
        \boldsymbol{b}_x = \frac{1}{2A}(y_{24}, y_{31}, y_{42}, y_{13}), \qquad
        \boldsymbol{b}_y = \frac{1}{2A}(x_{42}, x_{13}, x_{24}, x_{31})

    and the velocity strains, curvature rates and transverse shear strain rates are, with
    `\bar\omega = \tfrac14 \sum_I \omega_I`,

    .. math::
        \dot\varepsilon_{xx} = \boldsymbol{b}_x \cdot \boldsymbol{v}_x, \quad
        \dot\varepsilon_{yy} = \boldsymbol{b}_y \cdot \boldsymbol{v}_y, \quad
        \dot\gamma_{xy} = \boldsymbol{b}_y \cdot \boldsymbol{v}_x
                        + \boldsymbol{b}_x \cdot \boldsymbol{v}_y,

        \dot\kappa_{xx} = \boldsymbol{b}_x \cdot \boldsymbol{\omega}_y, \quad
        \dot\kappa_{yy} = -\boldsymbol{b}_y \cdot \boldsymbol{\omega}_x, \quad
        \dot\kappa_{xy} = \boldsymbol{b}_y \cdot \boldsymbol{\omega}_y
                        - \boldsymbol{b}_x \cdot \boldsymbol{\omega}_x,

        \dot\gamma_{xz} = \boldsymbol{b}_x \cdot \boldsymbol{v}_z + \bar\omega_y, \quad
        \dot\gamma_{yz} = \boldsymbol{b}_y \cdot \boldsymbol{v}_z - \bar\omega_x

    (Radioss Theory Manual, Mechanical Properties); the strain at the height `z` is
    `\varepsilon(z) = \varepsilon + z \kappa`. The increments are the rates times `\Delta t`.
    Because the axes and the gradients are those of the end of the increment, a rigid rotation
    `\theta` in the increment gives the displacement gradient `\boldsymbol{H} = \boldsymbol{I} -
    \boldsymbol{R}^T` with the symmetric part `(1 - \cos\theta)\boldsymbol{I}`, a spurious
    strain `\theta^2/2` per increment that accumulates. With ``rotation_correction = 'full'`` the
    increment is the incremental Almansi strain on the end configuration,
    `\Delta\varepsilon_{\alpha\beta} = \tfrac12 (H_{\alpha\beta} + H_{\beta\alpha}
    - H_{k\alpha} H_{k\beta})`, `H_{k\alpha} = \Delta t\, \partial v_k / \partial x_\alpha`
    (`k = x, y, z`, `\alpha, \beta = x, y`, engineering shear twice the off-diagonal term), exact
    for a rigid rotation of a flat element; ``'normal'``
    keeps only `-\tfrac12 H_{z\alpha}^2` in the normal strains (the variant used
    for ``Ishell = 4``), ``'none'`` uses `\Delta t\,
    \dot\varepsilon`. ``'radioss'`` is ``'normal'`` for ``ishell = 4`` and, for ``ishell = 1``,
    a correction that reproduces the OpenRadioss ``Ishell = 1`` runs of ``verif/crash/shell4``: with
    `v_{z13} = v_{z1} - v_{z3}`, `v_{z24} = v_{z2} - v_{z4}`, the in-plane velocity differences
    along the diagonals are corrected by `c_1 = \Delta t (v_{z13} - v_{z24})^2 / (4A(b_{y1} +
    b_{y2}))` (`v_{x13} \mathrel{-}= c_1`, `v_{x24} \mathrel{+}= c_1`) and `c_2 = \Delta t
    (v_{z13} + v_{z24})^2 / (4A(b_{x2} - b_{x1}))` (`v_{y13}`, `v_{y24} \mathrel{+}= c_2`)
    before the membrane strain rates are formed, which adds `(c_1(b_{x2} - b_{x1}),\
    c_2(b_{y1} + b_{y2}),\ c_1(b_{y2} - b_{y1}) + c_2(b_{x1} + b_{x2}))`. For a rectangle this is
    `-\Delta t (\partial v_z/\partial x_\alpha)^2` in the normal strain rates, twice the
    term of ``'normal'``: a rigid rotation `\theta` per increment then gives the strain
    `-\theta^2/2`. The hourglass rates are not corrected. Needed to reproduce OpenRadioss when
    the rotation per increment is not small (plate impulse at 50 m/s: energies 3.5e-2 with
    ``'full'``, 1e-4 with ``'radioss'``; ``verif/crash/shell4``).

    For ``ishell = 4`` the nodes of a warped element are out of its mean plane by
    `z_I - \bar z` (`\pm h/2` with the normal along `\boldsymbol{d}_{13} \times
    \boldsymbol{d}_{24}`), and the in-plane velocities that a rigid rotation gives them are removed
    before the strains and the hourglass rates are computed,
    `v_{\alpha I} \leftarrow v_{\alpha I} + (\boldsymbol{b}_\alpha \cdot \boldsymbol{v}_z)
    (z_I - \bar z)`, the warping correction of Belytschko, Wong and Chiang (1992); the transposed
    operator adds the corresponding transverse forces, so the power stays consistent.

    **Through the thickness.** The material is called at the ``N`` points of
    :func:`thickness_rule` with the increments `\Delta\varepsilon + \zeta_k t \Delta\kappa`; the
    resultants are `N = t \sum w^N_k \sigma_k`, `M = t^2 \sum w^M_k \sigma_k`. The transverse
    shear is elastic, `\tau \mathrel{+}= k G \Delta\gamma` with the shear factor `k` (5/6 by
    default, Reissner), `Q = t \tau`. A layered section
    (:class:`~crashproof.explicit.composite.LayeredSection`) gives its own points and weights
    (one or more per ply) in place of :func:`thickness_rule`, receives the element axes of the
    initial geometry once (``bind``; the ply angles stay fixed in the corotational frame, the
    OpenRadioss ``Iorth = 0``) and gives the transverse shear stiffness in element axes,
    `\tau \mathrel{+}= k\, \boldsymbol{G}_{ts} \Delta\gamma`. With ``ithick`` the thickness is updated as
    `\Delta t = t \sum_k w^N_k \Delta\varepsilon_{33,k}`.

    **Internal forces** (element axes, then rotated to global axes):

    .. math::
        f_{xI} = A (N_{xx} b_{xI} + N_{xy} b_{yI}), \quad
        f_{yI} = A (N_{xy} b_{xI} + N_{yy} b_{yI}), \quad
        f_{zI} = A (Q_x b_{xI} + Q_y b_{yI}),

        m_{xI} = -A (M_{yy} b_{yI} + M_{xy} b_{xI}) - \tfrac14 A Q_y, \quad
        m_{yI} = A (M_{xx} b_{xI} + M_{xy} b_{yI}) + \tfrac14 A Q_x

    the gradient of the internal power `A (N : \dot\varepsilon + M : \dot\kappa + Q \cdot
    \dot\gamma)` with respect to the nodal velocities; no drilling moment. The internal energy
    is integrated with the trapezoidal rule, `\Delta E = A (\bar N : \Delta\varepsilon +
    \bar M : \Delta\kappa + \bar Q \cdot \Delta\gamma)`, `\bar{(\cdot)}` the mean of the values
    at the start and the end of the increment, as OpenRadioss does.

    **Hourglass control** (perturbation, OpenRadioss ``Ishell = 1, 2, 4``; Radioss Theory Manual,
    Hourglass Modes and Hourglass Resistance). The hourglass shape vector of Flanagan and
    Belytschko (1981) and Belytschko and Tsay (1983),
    `\gamma_I = \Gamma_I - (\boldsymbol{\Gamma} \cdot \boldsymbol{x}) b_{xI}
    - (\boldsymbol{\Gamma} \cdot \boldsymbol{y}) b_{yI}`, `\boldsymbol\Gamma = (1, -1, 1, -1)`,
    is orthogonal to the rigid-body and linear velocity fields; the hourglass rates are
    `\dot q_i = \boldsymbol\gamma \cdot \boldsymbol{v}_i` (`i = x, y, z`) and
    `\dot r_i = \boldsymbol\Gamma \cdot \boldsymbol\omega_i` (`i = x, y`). The generalised
    hourglass forces are an elastic part, accumulated incrementally, plus a quadratic viscous
    part,

    .. math::
        H_\alpha \mathrel{+}= \frac{h_m E t}{8} \dot q_\alpha \Delta t, \qquad
        H_z \mathrel{+}= \frac{h_f k G t^3}{3 (d_{13}^2 + d_{24}^2)} \dot q_z \Delta t,

        F_\alpha = H_\alpha + 12.5\, \rho h_m t \sqrt{A}\, |\dot q_\alpha| \dot q_\alpha, \quad
        F_z = H_z + 12.5\, \rho h_f t^2 \sqrt{\frac{k}{3 (1 + \nu)}}\, |\dot q_z| \dot q_z, \quad
        R_i = \frac{25\sqrt3}{48} \rho h_r t^2 A\, |\dot r_i| \dot r_i

    (`d_{13}`, `d_{24}` the diagonals), with nodal forces `F_i \gamma_I` and moments
    `R_i \Gamma_I`. The membrane elastic term is the `h_m E t/8` of the Theory Manual; the
    out-of-plane stiffness, the viscous constants (the manual's coefficients with its factors
    0.5 of the elastic and viscous parts) and the absence of a linear viscous term are not in the
    manual; they reproduce OpenRadioss runs (``verif/crash/shell4``). The hourglass energy grows by
    `\Delta t (\sum F_i \dot q_i + \sum R_i \dot r_i)` with the elastic part of `F_i` the mean
    of its values at the start and the end of the increment (``hg_energy = 'trapezoid'``, which
    keeps the energy balance); OpenRadioss takes the end value (``'radioss'``), which adds
    `\tfrac12 K \Delta q^2` per increment, e.g. +45 % of the energy of a free membrane hourglass
    oscillation after two periods at `\omega \Delta t = 0.07`. The viscous parts are booked with
    their end values, `F_v^{n+1} \dot q\,\Delta t`; the central-difference scheme takes the work
    `\tfrac12(F_v^n + F_v^{n+1})\,\dot q\,\Delta t` out of the motion, and ``hg_visc_energy =
    'trapezoid'`` books that (the forces `F_v` of the last increment are kept in ``hgv``, zero at
    the start). The difference is of first order in the increment and one-signed only while the
    rates grow or decay.

    *Hourglass stiffness and damage.* The elastic hourglass stiffnesses use the modulus ``E``
    and Poisson's ratio of the material (for a layered section the thickness-weighted
    `A_{11}` of the plies, :class:`~crashproof.explicit.composite.LayeredSection`), the
    undamaged values, as the material modulus of the OpenRadioss hourglass control: a damaged
    or softened element keeps its hourglass stiffness. In the stacked-shell impact
    demonstrator the elastic membrane hourglass of crushed top-ply elements (`d_{mc} = 1`,
    fibres intact) took 390 of the 580 mJ of ALLHG gained between 2.0 and 2.3 ms (h = 1.6 mm).
    Scaling the elastic membrane hourglass forces secant-wise by `C_{11}/C^0_{11}`,
    `C_{22}/C^0_{22}` of the damaged section (tried 2026-12, commit 5bc9a55, reverted) made it
    worse: the crushed elements then collapse in the hourglass modes, the top ply crushed
    (its ALLDMD at 2.6 ms 172 -> 1079 mJ, h = 2.667 mm) and ALLHG/ALLIE rose from 15 to 32 %
    (Gauss 2,2,2 plies: 3 to 17 %), much of it in the viscous part. The undamaged
    hourglass stiffness is what keeps such elements stable (``verif/crash/hourglass``). An eroded or deleted element contributes
    no hourglass force; its hourglass energy stays in ``ehg`` and ``eint`` (ALLHG, ALLIE), so
    the energy balance is unchanged by the deletion
    (``test_hourglass_energy_kept_after_deletion``).

    *Bending-free sections* (a warning at :meth:`setup`). With all points on the mid-surface
    (``N = 1``, or a layered section of one ply with ``npt = 1``) `\boldsymbol M = 0`: the
    curvature modes of the nodal rotations have no stiffness, the transverse shear holds only
    the mean rotation of each element and the rotational hourglass control is viscous only.
    The rotations are then mechanisms. In the stacked-shell impact demonstrator
    (``verif/crash/hourglass``: plies as separate shells, cohesive interfaces whose arms turn
    with the nodal rotations) ALLHG reached 21 % of ALLIE at 2.6 ms (34 % at 10 ms; h = 1.6
    mm); at h = 2.667 mm (15 % at 2.6 ms) the viscous rotational hourglass of intact elements
    of the two 1-point outer plies was 68 % of it, and 2 or 3 points per ply brought ALLHG to
    3 to 4 % of ALLIE. Use at least two points per layer for shells that bend
    (``Ply(..., npt=2)`` with ``rule='gauss'`` gives the exact elastic bending stiffness of
    the ply).

    *Control of S4R* (``hourglass='abaqus'``). Stiffnesses against the hourglass patterns in the plane and of the rotations, of which 90 % relax within some
    hundred increments and which fall to a tenth while the material flows, and an elastic transverse shear that varies over the element. Laws, and what
    of them is documented and what observed: :func:`~crashproof.explicit.s4r_hourglass.hourglass`, :func:`~crashproof.explicit.s4r_hourglass.flow_factor`.
    With ``ishell=1`` the hourglass rate of a warped element in rigid rotation is not zero (`\gamma \cdot z \ne 0`), with either control; the
    warping correction of ``ishell=4`` takes it out. In Abaqus such an element spins freely.

    **Masses** (:meth:`masses`): lumped, `m_I = \rho t A_0 / 4` and the isotropic rotary
    inertia `I_I = m_I (A_0/9 + t^2/12)`, the "inertia stability" choice of the Radioss Theory
    Manual (Mechanical Properties: `f = 9` for the four-node shells other than QBAT), equal for
    the three axes. ``rotary='scaled'`` (S4R of Abaqus/Explicit): `I_I = m_I (A_0/12 + R\,t^2/12)`, `R = [16 + (\tfrac34 L^2/t^2)^4]^{1/4}`, `L` the area over the longer line between
    the middles of opposite sides (:func:`scaled_gyration2`; `R` is documented, `A_0/12` observed).

    **Time step** (:meth:`stable_dt`): `\Delta t_e = L_c / c` with
    `L_c = \max(A / \max(d_{13}, d_{24}), \min(l_{12}, l_{23}, l_{34}, l_{41}, d_{13}, d_{24}))`
    (Radioss Theory Manual, Stability Time Step) and the wave speed `c` of the material
    (``wave_speed``, `\sqrt{E/\rho}` by default as in OpenRadioss); the solver
    multiplies it by its safety factor. :meth:`stable_dt_current` evaluates it on the current
    geometry, as OpenRadioss does at every cycle. The hourglass length of the manual,
    `\tfrac12 (L_1 + L_2) / \max(h_m, h_f)`, only matters for `h > 1/2` and is included.

    **Erosion.** When the material flags a failed point (``delete_flag``), the element factor
    is set to 0.8 and multiplied by 0.8 at each following increment; the resultants and the
    hourglass control are scaled by it and the element is deleted (``active`` False, no forces)
    once the factor at the start of an increment is below 0.1: a progressive removal that
    reproduces OpenRadioss for ``/MAT/PLAS_JOHNS`` (single shell ``sh_smax_fail_ip1`` of
    ``verif/crash/materials``). ``P_thick_fail`` is not applied, one failed point suffices
    (Radioss Reference Guide, ``/PROP/TYPE1`` and ``/MAT/LAW2``). A material (or layered section)
    with ``erosion = 'immediate'`` sets the factor to 0 at once instead: the resultants of the
    increment are zero and the element is deleted, the removal of Abaqus/Explicit
    (:class:`~crashproof.explicit.ply_damage.PlyDamage`).

    **Time-step deletion** (off by default; :func:`set_dt_delete`). With a threshold
    `\Delta t_{del} = \max(\Delta t_{abs},\ r\,\min_e \Delta t_e^0) > 0` (attributes
    ``dt_delete`` `= \Delta t_{abs}` and ``dt_delete_ratio`` `= r`, `\Delta t_e^0` the element
    time steps on the initial geometry, before the safety factor), a live element whose time
    step on the geometry of the increment (:meth:`stable_dt_of`, evaluated at the end of
    :meth:`forces`) is below `\Delta t_{del}` is deleted at once (``off`` 0, ``active`` False):
    its forces of that increment are kept, it contributes no forces from the next increment on
    and no longer limits the time step. This is the distortion-based deletion of
    Abaqus/Explicit on the stable time increment (``*SECTION CONTROLS, DELETE DISTORTED
    ELEMENT``, "Controlling distortion-based element deletion in Abaqus/Explicit", Abaqus
    Analysis User's Guide, Section controls; Abaqus applies its ratio to each element's own
    initial increment, here to the smallest of the block) and of the minimum shell time step of
    OpenRadioss with element deletion (``/DT/SHELL/DEL``, Radioss Reference Guide). Its internal
    energy stays in ``eint`` (the energy balance is unchanged); its mass stays on the nodes.
    With ``dt_delete_per_element`` (:func:`set_dt_delete` ``per_element=True``) the threshold of
    element `e` is `\max(\Delta t_{abs},\ r\,\Delta t_e^0)`, its own initial time step: Abaqus
    bases the deletion criteria on "a ratio of the deletion measure over the original value"
    of the element (Abaqus Analysis User's Guide 2021, Section controls, "Controlling
    distortion-based element deletion in Abaqus/Explicit", first data line of ``DELETE
    DISTORTED ELEMENT``: stable time increment ratio).

    **Time step on the damaged moduli** (off by default; :func:`set_dt_damaged`, attributes
    ``dt_damaged`` and ``dt_damaged_floor`` `= r_{min}`; layered sections of
    :class:`~crashproof.explicit.ply_damage.PlyDamage` and elastic orthotropic plies).
    Abaqus/Explicit computes the element time step with the current dilatational wave speed
    from effective moduli of the constitutive response, and for shells with a section
    integrated during the analysis "by integrating the effective moduli at the section points
    through the thickness" (Abaqus Analysis User's Guide 2021, "Explicit dynamic analysis",
    Dilatational wave speed and Stability), so that a damaged element does not limit the
    increment. Abaqus measures isotropic effective moduli from the stress and strain
    increments; here the current secant stiffness of the plies is used, the stiffness the
    damage model gives the next increment while the damage does not grow:
    `\boldsymbol{Q}_k(d_f, d_m, d_s)` of :meth:`PlyDamage.stress` with the damage variables
    selected by the current signs (as the stress update), rotated to the element axes and
    summed over the points, `\boldsymbol{C} = \sum_k w^N_k \boldsymbol{T}_k^T \boldsymbol{Q}_k
    \boldsymbol{T}_k`, and `\boldsymbol{C}_0` the same undamaged. The damage of a ply is
    directional (a crushed [0/45/-45/90]s shell keeps its hoop stiffness and loses the axial
    and shear stiffness), so a scalar modulus does not describe it: with the centre
    derivatives `\boldsymbol{b}_x, \boldsymbol{b}_y` of the current geometry and `\boldsymbol{G}
    = \boldsymbol{B}\boldsymbol{B}^T` of the one-point strain operator (`G_{11} = \sum_I
    b_{xI}^2`, `G_{22} = \sum_I b_{yI}^2`, `G_{13} = G_{23} = \sum_I b_{xI} b_{yI}`, `G_{33} =
    G_{11} + G_{22}`, `G_{12} = 0`), the largest membrane eigenvalue of the element with equal
    nodal masses is proportional to `\lambda(\boldsymbol{C}) = \lambda_{max}(\boldsymbol{G}
    \boldsymbol{C})` (cubic in closed form), and the time step is

    .. math::
        \Delta t_e = \frac{\Delta t_e^{def}}{\sqrt{r_e}}, \qquad
        r_e = \min\Big(1,\ \max\Big(\frac{\lambda(\boldsymbol{C})}{\lambda(\boldsymbol{C}_0)},\
        r_{ts},\ r_{min}\Big)\Big), \qquad
        r_{ts} = \frac{k\, g_{ts}\,\big(\lambda_{max}(\boldsymbol{G}_2) + m/(4 I)\big)}
        {\lambda(\boldsymbol{C}_0)}

    with `\Delta t_e^{def}` the default time step of the current geometry (`L_c/c`),
    `\boldsymbol{G}_2` the upper 2x2 block of `\boldsymbol{G}`, `g_{ts}` the largest eigenvalue
    of the transverse shear stiffness ``Gts`` of the section, `k` the shear factor and
    `m/I = 1/(A_0/9 + t^2/12)` of the lumped masses: `r_{ts}` bounds the transverse shear mode
    with the nodal rotations, which PlyDamage does not damage (the Abaqus manual: "When the
    transverse shear stiffness is defined for shell elements, the stable time increment will
    also be based on the transverse shear behavior"); `r_{min}` (default 0.01) bounds the growth
    of the time step to `1/\sqrt{r_{min}}` for the parts of the element that keep their
    undamaged moduli (hourglass control, drilling penalty). An undamaged element keeps exactly
    its default time step. The bending stiffness is not used (as for the default time step,
    the rotary inertia keeps the bending modes below the membrane ones). :class:`ShellQEPH`
    uses `r_{min} \ge 0.5` (growth at most `\sqrt 2`): its physical hourglass stabilisation keeps
    the undamaged section modulus, and with the full growth a crushed, flattened QEPH element
    was unstable (2.3 to 2.7 times its exact limit). Element-alone checks with the measured
    tangent stiffness (``verif/crash/plydt/dt_damaged_eigen.py``; five layups, intact, crushed,
    matrix-damaged and fully damaged, three aspect ratios): the option stays at or below 1.00
    (Shell4), 0.88 (ShellQEPH) and 0.87 (Shell4FI) of the exact stable increment of the element.

    **Drilling** (``drilling = s > 0``; the drill constraint of Abaqus/Explicit S4R and S4RS).
    Abaqus documents a penalty that "acts to keep the element nodal rotations in the direction
    of the shell normal consistent with the average in-plane rotation of the element", with a
    stiffness proportional to the transverse shear stiffness and a scale factor (Abaqus Analysis
    User's Guide: Section controls, "Selecting a scale factor for the drill stiffness in
    Abaqus/Explicit"; Shell section behavior, "Drill stiffness and transverse shear"; Using a
    shell section integrated during the analysis: "the average of the direct components of the
    transverse shear stiffness multiplied by a scaling factor"; Abaqus Keywords Guide,
    ``*SECTION CONTROLS``, eighth entry of the data line). The coefficient is not documented; it was
    identified on Abaqus/Explicit 2023 single elements (S4R and S4RS, identical; a rotation about
    the normal at one node or at all nodes, the element rotated rigidly with the nodal drilling
    rotations held: six geometries with `A/t^2` from 25 to 400, `\nu` = 0 and 0.3, a distorted
    quadrilateral; ``verif/crash/shell4/drill_element.py``): the moment at node `I` is
    `k(\theta_I - \omega)` with no coupling between the nodes, `\omega` the in-plane rotation of
    the element, and, to 1e-6 on all six,

    .. math::
        k = s\, K_{ts}\, \frac{t^2 A}{2 (A + 10\, t^2)}, \qquad K_{ts} = \kappa G t

    (`\kappa` the shear factor, without the thin-shell factor `f_p` of the transverse shear;
    for a layered section `G` is the mean of the direct transverse shear moduli). Here in rate
    form, in element axes: with the spin `\dot\omega = \tfrac12 (\boldsymbol b_x \cdot
    \boldsymbol v_y - \boldsymbol b_y \cdot \boldsymbol v_x)` (the mean of the skew part of the
    velocity gradient of the bilinear field) and the nodal rotation rates `\omega_{zI}` about
    the normal, `m_I \mathrel{+}= k(\omega_{zI} - \dot\omega)\Delta t`; the nodal moments
    `m_I` about the normal and the forces `f_{xI} = \tfrac12 (\sum m) b_{yI}`, `f_{yI} =
    -\tfrac12 (\sum m) b_{xI}` are the gradient of the power `\sum_I m_I (\omega_{zI} -
    \dot\omega)`. A rigid motion gives no drilling rate (also for a warped element: `\boldsymbol
    b \cdot \boldsymbol\Gamma = 0`), a linear velocity field with nodal rotation rates equal to
    its spin none (patch test); energy by the trapezoidal rule in ``edrill`` and ``eint``
    (Abaqus books it in ALLAE). The penalty is elastic and does not enter the time step: with
    the rotary inertias of these blocks the drilling mode is at least three times slower than
    the stable increment for `s = 1` (`s` above about 9 can make it unstable, as a factor of 100
    does in Abaqus/Explicit). Effect (``verif/crash/shell4/drill_bench.py``): with the weak
    hourglass control of :class:`Shell4` (as with S4R) it removes the in-plane mechanisms
    (MacNeal-Harder cantilever, in-plane shear, regular mesh: tip deflection 1.335 without,
    0.0652 with, exact 0.1081; twisted beam 0.106 / 5.21e-3, exact 5.424e-3); with
    :class:`ShellQEPH` it stiffens the in-plane bending (0.0977 without, 0.0402 with).

    *Geometry of the drilling stiffness* (``drill_geometry``). The moments are updated in rate
    form, `m_I \mathrel{+}= k\,\Delta\phi_I`; this stores the energy `\tfrac12 k\phi^2` and gives
    it back only if `k` stays constant. With ``'initial'`` (default) `k` is evaluated once, on
    the initial area `A_0` and thickness `t_0` of the element, so `m_I = k\phi_I` and the
    penalty is exactly elastic for any motion (a closed drilling cycle returns the energy and
    the moments to zero). With ``'current'`` (the formulation before 2026-12) `k` follows the
    current area and thickness. A spring loaded at `k_0` and unloaded at `k_1 < k_0` then gives
    back `k_0/k_1` times what it stored. In an element crushed across its width, `k` falls with
    the area and the penalty becomes a source of energy. Example: a ply with complete matrix
    damage, `d_{mc} = 1`, has no transverse or shear stiffness and is flattened in the impact
    demonstrator with layer contact; `A` fell from 2.56 to 0.003 mm², the drilling energy of
    the element went from -0.5 to -60 mJ in 5 µs, and the run blew up (``verif/crash/ply_blowup``).
    The identification on Abaqus single elements (above) does not distinguish the two settings:
    it used undeformed elements.

    Limits: no membrane damping ``dm``, small
    strain options of OpenRadioss (``Ismstr = 1, 3``) not reproduced (``Ismstr = 4``).

    References
    ----------
    - Belytschko, T., Lin, J. I. and Tsay, C.-S., Explicit algorithms for the nonlinear dynamics
      of shells, Computer Methods in Applied Mechanics and Engineering, 42(2), 225-251, 1984.
      https://doi.org/10.1016/0045-7825(84)90026-4
    - Belytschko, T. and Tsay, C.-S., A stabilization procedure for the quadrilateral plate
      element with one-point quadrature, International Journal for Numerical Methods in
      Engineering, 19(3), 405-419, 1983. https://doi.org/10.1002/nme.1620190308
    - Belytschko, T. and Bachrach, W. E., Efficient implementation of quadrilaterals with high
      coarse-mesh accuracy, Computer Methods in Applied Mechanics and Engineering, 54(3),
      279-301, 1986. https://doi.org/10.1016/0045-7825(86)90107-6
    - Flanagan, D. P. and Belytschko, T., A uniform strain hexahedron and quadrilateral with
      orthogonal hourglass control, International Journal for Numerical Methods in Engineering,
      17(5), 679-706, 1981. https://doi.org/10.1002/nme.1620170504
    - Belytschko, T., Wong, B. L. and Chiang, H.-Y., Advances in one-point quadrature shell
      elements, Computer Methods in Applied Mechanics and Engineering, 96(1), 93-107, 1992.
      https://doi.org/10.1016/0045-7825(92)90100-X
    - Altair Engineering, Radioss Theory Manual and Reference Guide (/PROP/TYPE1 (SHELL)),
      release 2026, https://help.altair.com/hwsolvers/rad/ (sections cited above).
    """

    GAMMA = (1., -1., 1., -1.)

    def __init__(self, conn, t, material, N=5, ishell=1, hm=0.01, hf=0.01, hr=0.01,
                 shear_factor=5. / 6., ithick=False, frame='bisector', rotation_correction='full',
                 hg_energy='trapezoid', wave_speed=None, drilling=0., drill_geometry=None,
                 thickness_rule='trapezoid', hg_visc_energy='end', hourglass='radioss', rotary='area', offset=0.):
        self.conn = np.asarray(conn, dtype=np.int64)
        self.ne = len(self.conn)
        self.t0 = np.broadcast_to(np.asarray(t, float), (self.ne,)).copy()
        self.material = material
        # a layered section fixes the points through the thickness
        self.N = int(material.N) if hasattr(material, 'zeta') else int(N)
        self.thickness_rule = _check_rule(thickness_rule, material, self.N)
        self.offset = check_offset(offset, material)
        if ishell not in (1, 4):
            raise ValueError('ishell must be 1 or 4')
        self.ishell = ishell
        self.hm, self.hf, self.hr = float(hm), float(hf), float(hr)
        self.shear_factor = check_factor(shear_factor)
        self.kshear = 5. / 6. if self.shear_factor == 'section' else self.shear_factor
        self.ithick = bool(ithick)
        if frame not in ('bisector', 'v4'):
            raise ValueError(frame)
        self.frame = frame
        if rotation_correction not in ('full', 'normal', 'radioss', 'none'):
            raise ValueError(rotation_correction)
        self.rotation_correction = rotation_correction
        if hg_energy not in ('trapezoid', 'radioss'):
            raise ValueError(hg_energy)
        self.hg_energy = hg_energy
        if hg_visc_energy not in ('end', 'trapezoid'):
            raise ValueError('hg_visc_energy must be end or trapezoid')
        self.hg_visc_energy = hg_visc_energy
        if hourglass not in ('radioss', 'abaqus'):
            raise ValueError("hourglass must be 'radioss' or 'abaqus'")
        if rotary not in ('area', 'scaled'):
            raise ValueError("rotary must be 'area' or 'scaled'")
        self.hourglass, self.rotary = hourglass, rotary
        self.wave_speed = math.sqrt(material.E / material.rho) if wave_speed is None else float(wave_speed)
        self._pass_epsd = _accepts(material.update, 'epsd')
        self._pass_charlen = _accepts(material.update, 'charlen')
        self.drilling = float(drilling)
        if self.drilling < 0.:
            raise ValueError('drilling must be >= 0')
        if drill_geometry is not None:
            if drill_geometry not in ('initial', 'current'):
                raise ValueError("drill_geometry must be 'initial' or 'current'")
            self.drill_geometry = drill_geometry

    # -----------------------------------------------------------------------------------------
    #: time-step deletion (see Notes): absolute threshold, model time units (0: off)
    dt_delete = 0.
    #: time-step deletion: fraction of the smallest initial element time step (0: off)
    dt_delete_ratio = 0.
    #: time-step deletion: ratio applied to each element's own initial time step
    dt_delete_per_element = False
    #: time step on the damaged moduli (see Notes; :func:`set_dt_damaged`)
    dt_damaged = False
    #: smallest stiffness ratio of the time step on the damaged moduli
    dt_damaged_floor = 0.01
    #: factor of the element time steps of a layered section in which bending or shear governs (ne,), or None
    #: (:func:`~crashproof.explicit.section_shear.dt_factor`)
    _dt_f = None
    #: hourglass control and rotary inertia, see the parameters (class attributes for blocks without them: ShellQEPH)
    hourglass = 'radioss'
    rotary = 'area'
    _khg = hga = None
    #: linear bulk viscosity (:mod:`crashproof.explicit.shell_viscosity`): coefficient, points of an element that have it
    b_lin = 0.
    bv_section = 1
    #: surface of the nodes above the mid-surface, fraction of the thickness (:func:`section_points`, :func:`offset_gyration2`)
    offset = 0.
    #: bound of the time step: 'standard' or 'element' (:mod:`crashproof.explicit.step_bound`)
    dt_bound = 'standard'
    #: geometry of the drilling stiffness: ``'initial'`` area and thickness (default, constant
    #: stiffness, energy-conserving) or ``'current'`` (before 2026-12; see Notes, drilling)
    drill_geometry = 'initial'

    def setup(self, solver):
        r"""Create the state tensors on the device of ``solver`` (``solver.dev``, ``solver.dtype``)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        dev, dt = solver.dev, solver.dtype
        self.dev, self.dtype, self.nn = dev, dt, solver.nn
        ne, N = self.ne, self.N
        self.c = torch.as_tensor(self.conn, device=dev)
        self.tri = self.c[:, 2] == self.c[:, 3]
        z, wN, wM = section_points(self.material, N, getattr(self, 'thickness_rule', 'trapezoid'), self.offset)
        if not np.any(np.asarray(wM) != 0.):
            warnings.warn(
                '%s: the section has no bending stiffness (all points on the mid-surface, e.g. '
                'N = 1 or a single ply with npt = 1): the nodal rotations are held only by the '
                'transverse shear and the viscous rotational hourglass control. In stacked-shell '
                'models (cohesive interfaces with offsets) this feeds large hourglass energy; use '
                'at least 2 points per layer (see the Notes, Bending-free sections).'
                % type(self).__name__, stacklevel=2)
        self.zeta = torch.as_tensor(z, dtype=dt, device=dev)
        self.wN = torch.as_tensor(wN, dtype=dt, device=dev)
        self.wM = torch.as_tensor(wM, dtype=dt, device=dev)
        # a copy: the compiled blocks update thk in place
        self.thk = torch.as_tensor(self.t0, dtype=dt, device=dev).clone()
        self.sig = torch.zeros(ne, N, 3, dtype=dt, device=dev)
        nsv = int(getattr(self.material, 'nsv', 0))
        if hasattr(self.material, 'sv0'):
            sv = torch.as_tensor(self.material.sv0(ne * N), dtype=dt).to(dev).reshape(ne, N, nsv)
        else:
            sv = torch.zeros(ne, N, nsv, dtype=dt, device=dev)
        self.sv = sv.clone()
        self.off = torch.ones(ne, dtype=dt, device=dev)
        self.tau = torch.zeros(ne, 2, dtype=dt, device=dev)
        self.Nres = torch.zeros(ne, 3, dtype=dt, device=dev)
        self.Mres = torch.zeros(ne, 3, dtype=dt, device=dev)
        self.Qres = torch.zeros(ne, 2, dtype=dt, device=dev)
        self.hgf = torch.zeros(ne, 3, dtype=dt, device=dev)
        self.eint = torch.zeros(ne, dtype=dt, device=dev)
        self.ehg = torch.zeros(ne, dtype=dt, device=dev)
        if self.hg_visc_energy == 'trapezoid':
            # viscous hourglass forces of the last increment: Shell4 (x, y, z, rx, ry, -), QEPH the
            # six generalised forces v1, v2, vf1, vf2, vc5, vc6
            self.hgv = torch.zeros(ne, 6, dtype=dt, device=dev)
        self.edis = torch.zeros(ne, dtype=dt, device=dev)
        self.edmd = torch.zeros(ne, dtype=dt, device=dev)
        self.active = torch.ones(ne, dtype=torch.bool, device=dev)
        self.Gam = torch.tensor(self.GAMMA, dtype=dt, device=dev)
        self.mdr = torch.zeros(ne, 4, dtype=dt, device=dev)
        self.edrill = torch.zeros(ne, dtype=dt, device=dev)
        self.X0 = solver.X0
        R0, _, _, xl0, yl0, _, A0 = self.geometry(solver.X0[self.c])
        self.A0 = A0
        self._xl0, self._yl0 = xl0, yl0
        shell_viscosity.setup(self)
        # ply axes fixed in the corotational frame of the initial geometry
        bind_section(self, R0)
        if self.hourglass == 'abaqus':
            s4r_hourglass.setup(self)
        self._set_dt_factor()
        self._setup_dt_options()

    # -----------------------------------------------------------------------------------------
    def local_frame(self, xe):
        r"""Element axes from the nodal positions

        Parameters
        ----------
        xe : (ne, 4, 3) tensor
            Nodal positions.

        Returns
        -------
        e1, e2, n : (ne, 3) tensors
            Orthonormal element axes.

        Notes
        -----
        With the mid-side axes `\boldsymbol{g}_1 = \boldsymbol{x}_2 + \boldsymbol{x}_3 -
        \boldsymbol{x}_1 - \boldsymbol{x}_4` and `\boldsymbol{g}_2 = \boldsymbol{x}_3 +
        \boldsymbol{x}_4 - \boldsymbol{x}_1 - \boldsymbol{x}_2`, the normal is
        `\boldsymbol{n} = \boldsymbol{g}_1 \times \boldsymbol{g}_2 / |\cdot|`, parallel to the cross
        product of the diagonals (Radioss Theory Manual, Local Reference Frame). For
        ``frame = 'bisector'`` `\boldsymbol{e}_1` bisects `\boldsymbol{g}_1` and
        `\boldsymbol{g}_2` turned by -90 degrees about `\boldsymbol{n}`,
        `\boldsymbol{e}_1 \propto \boldsymbol{g}_1 + (|\boldsymbol{g}_1|/|\boldsymbol{g}_2|)\,
        \boldsymbol{g}_2 \times \boldsymbol{n}`, which does not depend on which node is first
        and follows the mean in-plane rotation of the element; for ``'v4'``,
        `\boldsymbol{e}_1 \propto |\boldsymbol{g}_2|^2 \boldsymbol{g}_1 + \boldsymbol{g}_2 \times
        (\boldsymbol{g}_1 \times \boldsymbol{g}_2)`. These are the frames of OpenRadioss without
        and with ``/SHFRA/V4``, measured on distorted ``Ishell = 1`` shells (case
        ``frame`` of ``verif/crash/conventions``); ``Ishell = 24`` keeps the first with the option.
        `\boldsymbol{e}_2 = \boldsymbol{n} \times \boldsymbol{e}_1`.
        """
        g1 = xe[:, 1] + xe[:, 2] - xe[:, 0] - xe[:, 3]
        g2 = xe[:, 2] + xe[:, 3] - xe[:, 0] - xe[:, 1]
        n3 = torch.cross(g1, g2, dim=1)
        n = n3 / n3.norm(dim=1, keepdim=True).clamp_min(1e-300)
        if self.frame == 'bisector':
            r = (g1.norm(dim=1) / g2.norm(dim=1).clamp_min(1e-300))[:, None]
            e1 = g1 + r * torch.cross(g2, n, dim=1)
        else:
            e1 = (g2 * g2).sum(1, keepdim=True) * g1 + torch.cross(g2, n3, dim=1)
        e1 = e1 / e1.norm(dim=1, keepdim=True).clamp_min(1e-300)
        e2 = torch.cross(n, e1, dim=1)
        return e1, e2, n

    def geometry(self, xe):
        r"""Element axes, local nodal coordinates, shape function derivatives and area

        Parameters
        ----------
        xe : (ne, 4, 3) tensor
            Nodal positions.

        Returns
        -------
        R : (ne, 3, 3) tensor
            Rows `\boldsymbol{e}_1`, `\boldsymbol{e}_2`, `\boldsymbol{n}`: local = ``R @`` global.
        bx, by : (ne, 4) tensors
            Derivatives of the shape functions at the centre (see the Notes of :class:`Shell4`).
        xl, yl, zl : (ne, 4) tensors
            Local coordinates of the nodes relative to their centroid.
        A : (ne,) tensor
            Area of the projection on the element plane.
        """
        e1, e2, n = self.local_frame(xe)
        R = torch.stack((e1, e2, n), 1)
        dx = xe - xe.mean(1, keepdim=True)
        loc = torch.einsum('eij,eaj->eai', R, dx)
        xl, yl, zl = loc.unbind(2)
        x31, x42 = xl[:, 2] - xl[:, 0], xl[:, 3] - xl[:, 1]
        y31, y42 = yl[:, 2] - yl[:, 0], yl[:, 3] - yl[:, 1]
        A = 0.5 * (x31 * y42 - x42 * y31)
        i2A = 0.5 / A
        bx = torch.stack((-y42, y31, y42, -y31), 1) * i2A[:, None]
        by = torch.stack((x42, -x31, -x42, x31), 1) * i2A[:, None]
        return R, bx, by, xl, yl, zl, A

    # -----------------------------------------------------------------------------------------
    def masses(self, scale):
        r"""Lumped masses and rotary inertias of the nodes

        Parameters
        ----------
        scale : (ne,) tensor
            Mass factor of each element (conventional mass scaling; 1 = none).

        Returns
        -------
        m, Ir : (nn,) tensors
            Contributions of the block to the nodal masses and isotropic rotary inertias; see the
            Notes of :class:`Shell4`.
        """
        t = self.thk
        me = self.material.rho * t * self.A0 * scale / 4.
        Ie = me * self.gyration2()
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        Ir = torch.zeros_like(m)
        index_add(m, self.c.flatten(), me[:, None].expand(-1, 4).flatten())
        index_add(Ir, self.c.flatten(), Ie[:, None].expand(-1, 4).flatten())
        return m, Ir

    def _with_offset(self, r2):
        r"""Rotary inertia over mass ``r2`` of the nodes, with the part of the offset (:func:`offset_gyration2`)"""
        if not self.offset:
            return r2
        _, _, _, xl, yl = self.geometry(self.X0[self.c])[:5]
        return r2 + offset_gyration2(self.offset, self.thk, shell_viscosity.viscous_lengths(xl, yl, self.A0)[1])

    def gyration2(self):
        r"""Rotary inertia of a node over its mass, (ne,) tensor, length^2 (``rotary``; see the Notes, Masses)"""
        t = self.thk
        return self._with_offset(self.A0 / 9. + t * t / 12. if self.rotary == 'area' else scaled_gyration2(self.X0[self.c], self.A0, t))

    def char_length(self, xe=None):
        r"""Characteristic length `L_c` of each element (initial geometry by default); see the
        Notes of :class:`Shell4`

        Parameters
        ----------
        xe : (ne, 4, 3) tensor, optional
            Nodal positions of the elements. Default ``None``: the initial ones.

        Returns
        -------
        (ne,) tensor
            Characteristic lengths, in the length unit of the model.
        """
        if xe is None:
            xe = self.X0[self.c]
        _, _, _, xl, yl, _, A = self.geometry(xe)
        p = torch.stack((xl, yl), 2)
        l2 = lambda i, j: ((p[:, i] - p[:, j]) ** 2).sum(1)
        d13, d24 = l2(0, 2), l2(1, 3)
        sides = torch.stack((l2(0, 1), l2(1, 2), l2(2, 3), l2(3, 0), d13, d24), 1)
        sides = torch.where(sides > 0, sides, torch.full_like(sides, float('inf')))
        lmin2 = sides.min(1).values
        L1 = A * A / torch.maximum(d13, d24)
        Lc2 = torch.maximum(L1, lmin2)
        hmax = max(self.hm, self.hf)
        if hmax > 0:
            Lc2 = torch.minimum(Lc2, 0.5 * (lmin2 + Lc2) / hmax)
        return Lc2.sqrt()

    def _set_dt_factor(self):
        r"""Factor of the time steps for the bending and shear modes of the section (``setup``)"""
        self._dt_f = None
        self._dt_f = laminate_factor(self, self.X0[self.c]) if self.dt_bound == 'element' else dt_factor(self, self.X0[self.c])
        if self.b_lin > 0.:                                  # bulk viscosity
            f = self._dt_f if self._dt_f is not None else torch.ones(self.ne, dtype=self.dtype, device=self.dev)
            self._dt_f = f * shell_viscosity.dt_factor(self)

    def _dt_section(self, dte):
        r"""Element time steps with the factor of :meth:`_set_dt_factor`"""
        return dte if self._dt_f is None else dte * self._dt_f

    def stable_dt(self):
        r"""Element time steps `L_c / c` on the initial geometry (before the safety factor)"""
        return self._dt_section(self.char_length() / self.wave_speed)

    def stable_dt_current(self, solver):
        r"""Element time steps on the current geometry ``solver.X0 + solver.u`` (before the
        safety factor), as OpenRadioss recomputes them at every cycle; eroded elements give
        `+\infty`. With :attr:`dt_damaged`, on the damaged moduli (see Notes).

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Returns
        -------
        (ne,) tensor
            Time steps before the safety factor, in the time unit of the model.
        """
        dte = self._dt_now((solver.X0 + solver.u)[self.c])
        return torch.where(self.active, dte, torch.full_like(dte, math.inf))

    def stable_dt_of(self, xe):
        r"""Element time steps `L_c / c` of the nodal positions ``xe`` (ne, 4, 3)

        Parameters
        ----------
        xe : (ne, 4, 3) tensor
            Nodal positions of the elements.

        Returns
        -------
        (ne,) tensor
            Time steps before the safety factor, in the time unit of the model.
        """
        return self._dt_section(self.char_length(xe) / self.wave_speed)

    def dt_delete_threshold(self):
        r"""Time-step deletion threshold `\Delta t_{del}` of the block (0: off); see the Notes.
        With :attr:`dt_delete_per_element` the absolute part only (the ratio applies per
        element)"""
        d = float(self.dt_delete)
        if self.dt_delete_ratio > 0 and not self.dt_delete_per_element:
            d = max(d, float(self.dt_delete_ratio) * float(self.stable_dt().min()))
        return d

    def _setup_dt_options(self):
        r"""Thresholds of the time-step deletion and checks of the damaged time step (end of
        ``setup``)"""
        self._dt_del = self.dt_delete_threshold()
        self._dt_rel = float(self.dt_delete_ratio) if self.dt_delete_per_element else 0.
        self._dte0 = self.stable_dt().clone() if self._dt_rel > 0 else None
        if self.dt_damaged and self.offset:
            raise NotImplementedError('%s: dt_damaged with an offset' % type(self).__name__)
        if self.dt_damaged and not _dmg_section_ok(self.material):
            raise ValueError('%s: dt_damaged needs a layered section of PlyDamage / OrthotropicPlaneStress plies'
                             % type(self).__name__)

    def _dt_threshold(self):
        r"""Deletion threshold, a float or (ne,) tensor (per element)"""
        if self._dt_rel > 0:
            return torch.clamp(self._dt_rel * self._dte0, min=self._dt_del)
        return self._dt_del

    def _dt_now(self, xe):
        r"""Element time steps of the positions ``xe`` with the options (damaged moduli)"""
        dte = self.stable_dt_of(xe)
        if self.dt_damaged:
            dte = dte * self._dmg_factor(xe)
        return dte

    def _dmg_factor(self, xe):
        r"""Factor `1/\sqrt{r_e}` of the time step on the damaged moduli (see Notes)"""
        _, bx, by, _, _, _, _ = Shell4.geometry(self, xe)
        G = ((bx * bx).sum(1), (by * by).sum(1), (bx * by).sum(1))
        t = self.thk
        rot = 1. / self.gyration2()
        sec = self.material
        c, s = sec._angles(self.ne, self.thk)
        r, ok, _ = dmg_dt_factor(sec, self.sv, c, s, self.wN, G, sec.Gts, self.kshear, rot)
        fl = self._dmg_floor()
        r = torch.clamp(torch.where(r >= fl, r, torch.full_like(r, fl)), max=1.)
        return torch.where(ok, 1. / torch.sqrt(r), torch.ones_like(r))

    #: smallest stiffness ratio of the damaged time step set by the element (ShellQEPH: 0.5)
    _DMG_FLOOR = 0.

    def _dmg_floor(self):
        r"""Floor of the stiffness ratio: ``dt_damaged_floor``, at least that of the element"""
        return max(float(self.dt_damaged_floor), self._DMG_FLOOR)

    def _l0n(self, xe):
        r"""Undamaged `\lambda(\boldsymbol{C}_0)` of the normalised `\boldsymbol{G}` (diagnostics)"""
        _, bx, by, _, _, _, _ = Shell4.geometry(self, xe)
        G = ((bx * bx).sum(1), (by * by).sum(1), (bx * by).sum(1))
        sec = self.material
        c, s = sec._angles(self.ne, self.thk)
        rot = 1. / self.gyration2()
        return float(dmg_dt_factor(sec, self.sv, c, s, self.wN, G, sec.Gts, self.kshear, rot)[2][0])

    def _delete_small_dt(self, xe):
        r"""Time-step deletion at the end of :meth:`forces` (positions ``xe`` of the increment)"""
        if self._dt_del > 0 or self._dt_rel > 0:
            kill = self.active & (self._dt_now(xe) < self._dt_threshold())
            self.off = torch.where(kill, torch.zeros_like(self.off), self.off)
            self.active = self.active & ~kill

    # -----------------------------------------------------------------------------------------
    def forces(self, s, dt):
        r"""Internal forces and moments at the end of the increment

        Parameters
        ----------
        s : CrashSolver
            Solver: reads ``X0``, ``u`` (time ``n + 1``), ``v`` and ``w`` (half step), adds to
            ``fint`` and ``mint``.
        dt : float
            Time increment, in the time unit of the model.

        Notes
        -----
        Updates the stresses, the resultants, the hourglass forces, the thickness and the
        energies of the block; see the Notes of :class:`Shell4` for the formulation.
        """
        c = self.c
        xe = (s.X0 + s.u)[c]
        R, bx, by, xl, yl, zl, A = self.geometry(xe)
        vl = torch.einsum('eij,eaj->eai', R, s.v[c])
        wl = torch.einsum('eij,eaj->eai', R, s.w[c])
        vx, vy, vz = vl.unbind(2)
        wx, wy = wl[..., 0], wl[..., 1]
        gzx = (bx * vz).sum(1)
        gzy = (by * vz).sum(1)
        if self.ishell == 4:
            zr = zl - zl.mean(1, keepdim=True)
            vx = vx + gzx[:, None] * zr
            vy = vy + gzy[:, None] * zr
        # velocity strains, curvature and transverse shear rates
        exx = (bx * vx).sum(1)
        eyy = (by * vy).sum(1)
        exy = (by * vx + bx * vy).sum(1)
        kxx = (bx * wy).sum(1)
        kyy = -(by * wx).sum(1)
        kxy = (by * wy - bx * wx).sum(1)
        gxz = gzx + wy.mean(1)
        gyz = gzy - wx.mean(1)
        if self._khg is not None:
            gxz, gyz = s4r_hourglass.centre_shear(self, vz, wx, wy, xl, yl)
        de = torch.stack((exx, eyy, exy), 1) * dt
        dk = torch.stack((kxx, kyy, kxy), 1) * dt
        dg = torch.stack((gxz, gyz), 1) * dt
        if self.rotation_correction == 'full':
            # incremental Almansi strain on the end configuration, H = grad(du) (2 x 3 used)
            hxx, hxy = (bx * vx).sum(1) * dt, (by * vx).sum(1) * dt
            hyx, hyy = (bx * vy).sum(1) * dt, (by * vy).sum(1) * dt
            hzx, hzy = gzx * dt, gzy * dt
            de = de - torch.stack((0.5 * (hxx * hxx + hyx * hyx + hzx * hzx),
                                   0.5 * (hxy * hxy + hyy * hyy + hzy * hzy),
                                   hxx * hxy + hyx * hyy + hzx * hzy), 1)
        elif self.rotation_correction == 'normal' or (self.rotation_correction == 'radioss'
                                                      and self.ishell == 4):
            ax, ay = gzx * dt, gzy * dt
            de = de - torch.stack((0.5 * ax * ax, 0.5 * ay * ay, torch.zeros_like(ax)), 1)
        elif self.rotation_correction == 'radioss':
            # OpenRadioss Ishell = 1: diagonal in-plane velocity differences corrected (Notes)
            vz13, vz24 = vz[:, 0] - vz[:, 2], vz[:, 1] - vz[:, 3]
            sgn = lambda a: torch.where(a >= 0, a.clamp_min(1e-20), a.clamp_max(-1e-20))
            bxd, bys = bx[:, 1] - bx[:, 0], by[:, 0] + by[:, 1]
            c1 = 0.25 * dt * (vz13 - vz24) ** 2 / sgn(A * bys)
            c2 = 0.25 * dt * (vz13 + vz24) ** 2 / sgn(A * bxd)
            de = de + dt * torch.stack((c1 * bxd, c2 * bys, c1 * (by[:, 1] - by[:, 0])
                                        + c2 * (bx[:, 0] + bx[:, 1])), 1)
        self._xe_cur = xe                          # for the time-step length of size-regularised failure
        de, dk, dg, Nn, Mn, Qn = self._resultants(de, dk, dg, A, dt)
        act = self.active
        if self.b_lin > 0.:
            n, m = shell_viscosity.viscous_resultants(self, xl, yl, A, de, dk, dt)
            Nn, Mn = Nn + torch.stack((n, n, 0. * n), 1), Mn + torch.stack((m, m, 0. * m), 1)
        # nodal forces and moments, element axes
        fx = A[:, None] * (Nn[:, 0:1] * bx + Nn[:, 2:3] * by)
        fy = A[:, None] * (Nn[:, 2:3] * bx + Nn[:, 1:2] * by)
        fz = A[:, None] * (Qn[:, 0:1] * bx + Qn[:, 1:2] * by)
        mx = -A[:, None] * (Mn[:, 1:2] * by + Mn[:, 2:3] * bx) - 0.25 * (A * Qn[:, 1])[:, None]
        my = A[:, None] * (Mn[:, 0:1] * bx + Mn[:, 2:3] * by) + 0.25 * (A * Qn[:, 0])[:, None]
        if self._khg is not None:
            fz, mx, my = s4r_hourglass.shear_forces(self, Qn, A, xl, yl)
            mx = mx - A[:, None] * (Mn[:, 1:2] * by + Mn[:, 2:3] * bx)
            my = my + A[:, None] * (Mn[:, 0:1] * bx + Mn[:, 2:3] * by)
        # hourglass
        hx, hy, hz, hrx, hry, e_hg = self._hourglass(vx, vy, vz, wx, wy, xl, yl, bx, by, A, dt)
        fx, fy, fz = fx + hx, fy + hy, fz + hz
        mx, my = mx + hrx, my + hry
        self.ehg = self.ehg + e_hg
        self.eint = self.eint + e_hg
        mz = torch.zeros_like(mx)
        if self.drilling > 0.:
            dfx, dfy, mz = self._drilling(vx, vy, wl[..., 2], bx, by, A, dt)
            fx, fy = fx + dfx, fy + dfy
        if self.ishell == 4:
            # transpose of the warping correction: power of fx, fy on gzx * zr, gzy * zr
            sx = (fx * zr).sum(1, keepdim=True)
            sy = (fy * zr).sum(1, keepdim=True)
            fz = fz + sx * bx + sy * by
        fl = torch.stack((fx, fy, fz), 2) * act[:, None, None]
        ml = torch.stack((mx, my, mz), 2) * act[:, None, None]
        fg = torch.einsum('eji,eaj->eai', R, fl)
        mg = torch.einsum('eji,eaj->eai', R, ml)
        index_add(s.fint, c.flatten(), fg.reshape(-1, 3))
        index_add(s.mint, c.flatten(), mg.reshape(-1, 3))
        self._delete_small_dt(xe)

    def drilling_stiffness(self, A):
        r"""Drilling penalty `k` of each node (moment per radian about the element normal) for
        the areas ``A`` (ne,); see the Notes (drilling). With ``drill_geometry = 'initial'``
        the initial area and thickness are used (``A`` ignored)

        Parameters
        ----------
        A : (ne,) tensor
            Element areas, in length^2 of the model.

        Returns
        -------
        (ne,) tensor
            Moment per radian at each node of the element.
        """
        t = self.thk
        if self.drill_geometry == 'initial':
            t = torch.as_tensor(self.t0, dtype=self.dtype, device=self.dev)
            A = self.A0
        Gts = getattr(self.material, 'Gts', None)
        if Gts is not None:      # layered section: mean of the direct transverse shear moduli
            Gm = 0.5 * (Gts[:, 0, 0] + Gts[:, 1, 1])
        else:
            Gm = self.material.E / (2. * (1. + self.material.nu))
        Kts = self.kshear * Gm * t                           # transverse shear stiffness
        A = A.abs()
        return self.drilling * Kts * t * t * A / (2. * (A + 10. * t * t))

    def _drilling(self, vx, vy, wz, bx, by, A, dt):
        r"""Drilling moments (elastic, incremental) and their in-plane nodal forces, element
        axes; updates ``mdr``, ``edrill`` and ``eint``. See the Notes (drilling).

        Parameters
        ----------
        vx, vy, wz : (ne, 4) tensors
            In-plane velocities and angular velocities about the normal, element axes.
        bx, by : (ne, 4) tensors
            Shape function derivatives at the centre.
        A : (ne,) tensor
            Area.
        dt : float
            Increment.

        Returns
        -------
        fx, fy, mz : (ne, 4) tensors
        """
        act = self.active.to(self.dtype)
        spin = 0.5 * ((bx * vy).sum(1) - (by * vx).sum(1))          # in-plane rotation rate
        dd = (wz - spin[:, None]) * dt * act[:, None]
        k = self.drilling_stiffness(A)
        old = self.mdr
        self.mdr = (self.mdr + k[:, None] * dd) * act[:, None]
        de = (0.5 * (old + self.mdr) * dd).sum(1) * self.off
        self.edrill = self.edrill + de
        self.eint = self.eint + de
        m = self.mdr * self.off[:, None]
        S = m.sum(1, keepdim=True)
        return 0.5 * S * by, -0.5 * S * bx, m

    def _resultants(self, de, dk, dg, A, dt):
        r"""Erosion factor, material update at the points through the thickness and resultants

        Parameters
        ----------
        de, dk, dg : (ne, 3), (ne, 3), (ne, 2) tensors
            Increments of the membrane strains, curvatures and transverse shear strains.
        A : (ne,) tensor
            Area.
        dt : float
            Increment.

        Returns
        -------
        de, dk, dg : tensors
            The increments, zero for eroded elements.
        Nn, Mn, Qn : (ne, 3), (ne, 3), (ne, 2) tensors
            Resultants at the end of the increment, scaled by the erosion factor.

        Notes
        -----
        Updates ``off``, ``active``, ``sig``, ``sv``, ``tau``, ``thk``, ``edis``, ``eint`` and
        the stored resultants; the old state variables are kept in ``self._sv_old``. See the
        Notes of :class:`Shell4` (through the thickness, internal energy, erosion).
        """
        # erosion (OpenRadioss progressive removal): an element factor 0.8 at the first failed
        # point, times 0.8 at every following increment, element deleted below 0.1
        off_old = self.off
        off = torch.where(off_old < 0.1, torch.zeros_like(off_old),
                          torch.where(off_old < 1., 0.8 * off_old, off_old))
        self.active = self.active & (off > 0)
        act = self.active
        de = de * act[:, None]
        dk = dk * act[:, None]
        dg = dg * act[:, None]
        # material at the points
        t = self.thk
        ne, N = self.ne, self.N
        zt = self.zeta[None, :] * t[:, None]
        deps = de[:, None, :] + zt[..., None] * dk[:, None, :]
        kw = {}
        if self._pass_epsd:
            epsd = shell_equivalent_strain_rate(de, dk, t, dt)
            kw['epsd'] = epsd[:, None].expand(ne, N).reshape(-1)
        if self._pass_charlen:
            if getattr(self.material, 'charlen_source', 'area') == 'timestep':
                lc = self.char_length(self._xe_cur)    # L_c of the time step (OpenRadioss ALDT)
            else:
                lc = A.abs().sqrt()
            kw['charlen'] = lc[:, None].expand(ne, N).reshape(-1)
        self._sv_old = self.sv
        out = self.material.update(deps.reshape(ne * N, 3), self.sig.reshape(ne * N, 3),
                                   self.sv.reshape(ne * N, -1), dt, **kw)
        sig = out[0].reshape(ne, N, 3)
        self.sv = out[1].reshape(ne, N, -1)
        if self.ithick:
            if len(out) > 3:
                de33 = out[3].reshape(ne, N)
            else:   # elastic part of plane stress plus incompressible plastic part
                E, nu = self.material.E, self.material.nu
                ds = (sig - self.sig)[..., :2].sum(2)
                de33 = -deps[..., :2].sum(2) + (1. - 2. * nu) / E * ds
            self.thk = t + t * (self.wN[None, :] * de33).sum(1) * act
        self.edis = self.edis + t * A * (self.wN[None, :] * out[2].reshape(ne, N)).sum(1) * act
        dmd = getattr(self.material, 'last_dmd', None)
        if dmd is not None:       # damage part of edis (ductile damage)
            self.edmd = self.edmd + t * A * (self.wN[None, :] * dmd.reshape(ne, N)).sum(1) * act
        sig0, self.sig = self.sig, sig
        if self._khg is not None:
            s4r_hourglass.flow_factor(self, sig0, deps)
        if hasattr(self.material, 'delete_flag'):
            failed = self.material.delete_flag(self.sv.reshape(ne * N, -1)).reshape(ne, N).any(1)
            f0 = 0. if getattr(self.material, 'erosion', 'progressive') == 'immediate' else 0.8
            off = torch.where(failed & (off == 1.) & act, torch.full_like(off, f0), off)
        self.off = off * act
        Gts = getattr(self.material, 'Gts', None)
        if Gts is not None:   # transverse shear stiffness of a layered section, element axes
            self.tau = self.tau + self.kshear * torch.einsum('eij,ej->ei', Gts, dg)
        else:
            G = self.material.E / (2. * (1. + self.material.nu))
            self.tau = self.tau + self.kshear * G * dg
        Nn = t[:, None] * (self.wN[None, :, None] * sig).sum(1)
        Mn = (t * t)[:, None] * (self.wM[None, :, None] * sig).sum(1)
        Qn = t[:, None] * self.tau
        Nn = Nn + self._membrane_damping(de, t, A, dt)
        sc = self.off[:, None]
        Nn, Mn, Qn = Nn * sc, Mn * sc, Qn * sc
        self.eint = self.eint + A * (0.5 * (self.Nres + Nn) * de).sum(1) \
            + A * (0.5 * (self.Mres + Mn) * dk).sum(1) + A * (0.5 * (self.Qres + Qn) * dg).sum(1)
        self.Nres, self.Mres, self.Qres = Nn, Mn, Qn
        return de, dk, dg, Nn, Mn, Qn

    def _membrane_damping(self, de, t, A, dt):
        r"""Viscous membrane resultants of the increment (none for :class:`Shell4`)"""
        return torch.zeros_like(de)

    def _hourglass(self, vx, vy, vz, wx, wy, xl, yl, bx, by, A, dt):
        r"""Hourglass forces (element axes) and the hourglass energy increment; see the Notes of
        :class:`Shell4`"""
        if self.hourglass == 'abaqus':
            return s4r_hourglass.hourglass(self, vx, vy, vz, wx, wy, xl, yl, bx, by, A, dt)
        Gm = self.Gam[None, :]
        gam = Gm - (Gm * xl).sum(1, keepdim=True) * bx - (Gm * yl).sum(1, keepdim=True) * by
        on = (self.active & ~self.tri).to(self.dtype) * self.off
        gam = gam * on[:, None]
        qx, qy, qz = (gam * vx).sum(1), (gam * vy).sum(1), (gam * vz).sum(1)
        rx, ry = (Gm * wx).sum(1) * on, (Gm * wy).sum(1) * on
        mat = self.material
        t, rho, E, nu = self.thk, mat.rho, mat.E, mat.nu
        G = E / (2. * (1. + nu))
        d2 = ((xl[:, 2] - xl[:, 0]) ** 2 + (yl[:, 2] - yl[:, 0]) ** 2
              + (xl[:, 3] - xl[:, 1]) ** 2 + (yl[:, 3] - yl[:, 1]) ** 2)
        km = self.hm * E * t / 8.
        kf = self.hf * self.kshear * G * t ** 3 / (3. * d2)
        hold = self.hgf
        self.hgf = self.hgf + torch.stack((km * qx, km * qy, kf * qz), 1) * dt * on[:, None]
        hel = 0.5 * (hold + self.hgf) if self.hg_energy == 'trapezoid' else self.hgf
        cm = 12.5 * rho * self.hm * t * A.abs().sqrt()
        cf = 12.5 * rho * self.hf * t * t * math.sqrt(self.kshear / (3. * (1. + nu)))
        cr = 25. * math.sqrt(3.) / 48. * rho * self.hr * t * t * A
        Fx = self.hgf[:, 0] + cm * qx.abs() * qx
        Fy = self.hgf[:, 1] + cm * qy.abs() * qy
        Fz = self.hgf[:, 2] + cf * qz.abs() * qz
        Rx = cr * rx.abs() * rx
        Ry = cr * ry.abs() * ry
        e = dt * ((hel[:, 0] + Fx - self.hgf[:, 0]) * qx + (hel[:, 1] + Fy - self.hgf[:, 1]) * qy
                  + (hel[:, 2] + Fz - self.hgf[:, 2]) * qz + Rx * rx + Ry * ry)
        if self.hg_visc_energy == 'trapezoid':
            Fv = torch.stack((cm * qx.abs() * qx, cm * qy.abs() * qy, cf * qz.abs() * qz, Rx, Ry, torch.zeros_like(Rx)), 1)
            r = torch.stack((qx, qy, qz, rx, ry, torch.zeros_like(rx)), 1)
            e = dt * ((hel * r[:, :3]).sum(1) + (0.5 * (self.hgv + Fv) * r).sum(1))
            self.hgv = Fv
        return (Fx[:, None] * gam, Fy[:, None] * gam, Fz[:, None] * gam,
                Rx[:, None] * Gm, Ry[:, None] * Gm, e)


# ---------------------------------------------------------------------------------------------
_D13 = (1., 0., -1., 0.)
_D24 = (0., 1., 0., -1.)
# natural coordinates of the nodes and, for the Allman functions of Zhu and Zacharia (1996),
# Eq. (12), the neighbour on the same edge xi = xi_I (J) and on the edge eta = eta_I (L)
_XI = (-1., 1., 1., -1.)
_ET = (-1., -1., 1., 1.)
_JN = (3, 2, 1, 0)
_LN = (1, 0, 3, 2)

# weights of the yield criterion of the hourglass stresses of ShellQEPH, measured on single-element
# OpenRadioss runs (see its Notes): constant bending, membrane hourglass, bending hourglass; the same
# numbers in qeph_hourglass (csrc/fex_shell.h)
_HG_YIELD = (0.694, 0.722, 0.282)
_HG_FLOOR = 1e-3        # smallest factor of a yielding hourglass stress (measured, same runs)
_EP_SLOPE = 1e-7        # smallest plastic strain in the slope of the hardening curve (measured)


class ShellQEPH(Shell4):
    r"""Block of four-node shells with one-point quadrature and physical hourglass stabilisation
    (QEPH, OpenRadioss ``Ishell = 24``)

    Parameters
    ----------
    conn : (ne, 4) int array
        Connectivity (0-based node indices), counter-clockwise about the normal.
    t : float or (ne,) array
        Initial thickness.
    material : object
        Material of the points through the thickness, as for :class:`Shell4`. With
        :class:`~crashproof.explicit.plane_stress.J2JohnsonCookPlaneStress` the hourglass
        stresses follow the plasticity of the points (see Notes).
    N : int
        Number of points through the thickness (1 to 15), see :func:`thickness_rule`. Default 5.
        Ignored for a layered section (``material.N``).
    dn : float
        Coefficient of the hourglass damping (``dn`` of ``/PROP/SHELL``). Default 0.015, the
        OpenRadioss default of ``Ishell = 24``.
    dm : float
        Coefficient of the membrane damping (``dm``). Default 0.015, the value OpenRadioss uses
        for ``Ishell = 24`` with ``/MAT/LAW1`` and ``/MAT/PLAS_JOHNS`` when ``dm`` is 0.
    shear_factor : float or 'section'
        Transverse shear factor, default 5/6 (0 for ``N = 1``), of the mean transverse shear moduli of the plies. ``'section'``: the stiffness
        of the layered section from the equilibrium of the plies, in two directions (:mod:`crashproof.explicit.section_shear`);
        needed for a sandwich. 5/6 for a single material.
    ithick : bool
        Update the thickness (``Ithick = 1``). Default ``False``.
    projection : bool
        Projection of Belytschko and Leviathan (1994) for warped elements. Default ``True``.
    wave_speed : float, optional
        Wave speed `c` of the time step, default `\sqrt{E/\rho}`.
    idrill : int
        ``Idrill`` of OpenRadioss: 1 selects ``drilling_model = 'zhu'``. Default 0.
    drilling : float
        Factor of the drilling penalty of Abaqus/Explicit (see :class:`Shell4`), default 0;
        not the ``Idrill = 1`` formulation of OpenRadioss.
    drilling_model : {None, 'zhu'}
        ``'zhu'``: drilling rotations of Zhu and Zacharia (1996), the formulation of
        ``Idrill = 1`` of OpenRadioss (see Notes, drilling). Default ``None`` (no drilling
        stiffness, unless ``drilling > 0``).
    kdrill : float
        Factor `k` of the drilling modulus `\gamma = kG` of ``drilling_model = 'zhu'``.
        Default 1e-3 (the value of OpenRadioss; the paper uses 1).
    drill_coupling : {'none', 'radioss'}
        Drilling rotations in the constant membrane strains (``drilling_model = 'zhu'``):
        ``'none'`` (default; passes the membrane patch test) or ``'radioss'``, minus the mean
        of their linear Allman field over the element, as OpenRadioss does (differs only for
        elements that are not parallelograms; see Notes, drilling).
    drill_geometry : {None, 'initial', 'current'}
        Geometry of the drilling penalty stiffness, as for :class:`Shell4`.
    thickness_rule : {'trapezoid', 'simpson'}
        As :class:`Shell4`.
    hg_visc_energy : {'end', 'trapezoid'}
        Booking of the viscous hourglass work, as :class:`Shell4`. Default ``'end'``.

    Attributes
    ----------
    eint : (ne,) tensor
        Cumulative internal energy: work of the resultants (with the membrane damping), elastic
        energy of the hourglass stresses and work of the hourglass damping.
    ehg : (ne,) tensor
        Work of the hourglass damping (``hg_visc_energy``). OpenRadioss reports no hourglass energy for this element
        (the damping work only enters its part balance), and its internal energy is
        ``eint - ehg`` with the hourglass part of the previous cycle (its energy balance is
        evaluated before the hourglass forces).
    estab : (ne,) tensor
        Elastic energy of the hourglass stresses.
    hgs : (ne, 12) tensor
        Hourglass stresses (see Notes).
    hgd : (ne, 7) tensor
        ``drilling_model = 'zhu'``: in-plane shear hourglass stresses (`\xi`, `\eta`),
        drilling stresses of the hourglass (`\xi`, `\eta`), constant drilling stress,
        twisting hourglass stresses (`\xi`, `\eta`); zero otherwise.
    edrill : (ne,) tensor
        Energy of the drilling stresses (``drilling_model = 'zhu'``; part of ``estab``) or of
        the drilling penalty (``drilling > 0``).
    sig, sv, tau, Nres, Mres, Qres, thk, off, active, edis
        As in :class:`Shell4`; ``Nres`` includes the membrane damping.

    Notes
    -----
    **Kinematics.** Element axes as the ``'bisector'`` frame of :class:`Shell4` on the
    positions `\boldsymbol x^{n+1}`; local coordinates `x_I, y_I` of the nodes relative to their
    mean, the warping `z_I = Z \Gamma_I`, `\boldsymbol\Gamma = (1, -1, 1, -1)` (`Z = 0` and the
    element treated as flat when `Z^2 < 10^{-8} (l_{13}^2 + l_{24}^2)/8`, or ``N = 1``). With
    `x_{IJ} = (x_I - x_J)/2`, `\bar x_{IJ} = (x_I + x_J)/2` (same for `y`) and the shape
    function derivatives `\boldsymbol b_x, \boldsymbol b_y` of :class:`Shell4`, the
    rates (velocities `\boldsymbol v_I`, angular velocities `\boldsymbol\omega_I` in element
    axes) are those of the one-point element of the Radioss Theory Manual (One-Point
    Quadrature Shell Element), from Zeng and Combescure (1998):

    .. math::
        \dot\varepsilon = (\boldsymbol b_x\cdot\boldsymbol v_x,\ \boldsymbol b_y\cdot
        \boldsymbol v_y,\ \boldsymbol b_y\cdot\boldsymbol v_x + \boldsymbol b_x\cdot
        \boldsymbol v_y), \qquad
        \dot\kappa = (\boldsymbol b_x\cdot\boldsymbol\omega_y,\ -\boldsymbol b_y\cdot
        \boldsymbol\omega_x,\ \boldsymbol b_y\cdot\boldsymbol\omega_y - \boldsymbol b_x\cdot
        \boldsymbol\omega_x) + \frac{4Z}{A^2}(\boldsymbol w_x\cdot\boldsymbol v_x,\
        \boldsymbol w_y\cdot\boldsymbol v_y,\ \boldsymbol w_x\cdot\boldsymbol v_y +
        \boldsymbol w_y\cdot\boldsymbol v_x)

    with `\boldsymbol w_x = x_{13}\boldsymbol d_{13} - x_{24}\boldsymbol d_{24}`,
    `\boldsymbol w_y = y_{13}\boldsymbol d_{13} - y_{24}\boldsymbol d_{24}`, `\boldsymbol
    d_{13} = (1, 0, -1, 0)`, `\boldsymbol d_{24} = (0, 1, 0, -1)` (the curvature terms of a
    warped element), the transverse shear rates of the assumed-strain field at the centre
    (Belytschko and Leviathan, 1994a)

    .. math::
        \dot\gamma_{xz} = \boldsymbol b_x\cdot\boldsymbol v_z + \tfrac14\textstyle\sum
        \omega_{yI} + \bar x_{13}\, \boldsymbol e\cdot\boldsymbol\omega_y - \bar y_{13}\,
        \boldsymbol e\cdot\boldsymbol\omega_x, \quad
        \dot\gamma_{yz} = \boldsymbol b_y\cdot\boldsymbol v_z - \tfrac14\textstyle\sum
        \omega_{xI} + \bar y_{13}\, \boldsymbol f\cdot\boldsymbol\omega_x - \bar x_{13}\,
        \boldsymbol f\cdot\boldsymbol\omega_y,

    `\boldsymbol e = (y_{24}\boldsymbol d_{13} + y_{13}\boldsymbol d_{24})/A`, `\boldsymbol f
    = (x_{13}\boldsymbol d_{24} + x_{24}\boldsymbol d_{13})/A`, and six hourglass rates: membrane
    `\dot q_1 = \boldsymbol\gamma\cdot\boldsymbol v_x + Z\,\boldsymbol b_x\cdot\boldsymbol
    v_z`, `\dot q_2 = \boldsymbol\gamma\cdot\boldsymbol v_y + Z\,\boldsymbol b_y\cdot
    \boldsymbol v_z`, bending `\dot q_3 = \boldsymbol\gamma\cdot\boldsymbol\omega_y`,
    `\dot q_4 = -\boldsymbol\gamma\cdot\boldsymbol\omega_x` with `\boldsymbol\gamma =
    \boldsymbol\Gamma/4 - \bar x_{13}\boldsymbol b_x - \bar y_{13}\boldsymbol b_y`, and
    transverse shear

    .. math::
        \dot q_{5,6} = 4\big[\boldsymbol\Gamma\cdot\boldsymbol v_z - \bar y_{13}\textstyle
        \sum\omega_{xI} + \bar x_{13}\sum\omega_{yI} + \bar y_{\alpha}\,\boldsymbol
        d_\pm\cdot\boldsymbol\omega_x - \bar x_{\alpha}\,\boldsymbol d_\pm\cdot
        \boldsymbol\omega_y\big]

    (`\alpha = 23`, `\boldsymbol d_+ = \boldsymbol d_{13} + \boldsymbol d_{24}` for `q_5`;
    `\alpha = 34`, `\boldsymbol d_- = \boldsymbol d_{13} - \boldsymbol d_{24}` for `q_6`).
    All 14 rates are one linear operator `\boldsymbol B` of the 24 nodal velocities
    (:meth:`_bmatrix`); the nodal forces are `\boldsymbol B^T` times the conjugate generalised
    forces `A(\boldsymbol N, \boldsymbol M, \boldsymbol Q)` and `F_1 \dots F_6`, so the
    element power is exact. As in OpenRadioss, the in-plane velocities are first rotated back by
    half the rotation of the element in the increment, `v_x \leftarrow v_x - \tfrac12\Delta t
    (\boldsymbol b_x\cdot\boldsymbol v_z) v_z - \theta_1 v_y`, `v_y \leftarrow v_y -
    \tfrac12\Delta t(\boldsymbol b_y\cdot\boldsymbol v_z) v_z - \theta_2 v_x`, `\theta_1 =
    \tfrac14\Delta t\,(\boldsymbol d_{13} - \boldsymbol d_{24})\cdot\boldsymbol v_y/(x_{13} -
    x_{24})`, `\theta_2 = \tfrac14\Delta t\,(\boldsymbol d_{13} + \boldsymbol d_{24})\cdot
    \boldsymbol v_x/(y_{13} + y_{24})` (in place of the incremental-strain correction of
    :class:`Shell4`; the forces are not rotated back). For a warped element the velocities
    and then the nodal forces are projected (Belytschko and Leviathan, 1994b): the least-squares
    components on the three rigid rotations about the centre and on the four drilling
    rotations about the normals `\boldsymbol n_I` of the bilinear surface at the nodes are
    removed (:meth:`_project`), so a rigid rotation of a warped element gives no strain.

    **Hourglass stresses** (Radioss Theory Manual, One-Point Quadrature Shell Element and Advanced
    Elasto-plastic Hourglass Control; Zeng and Combescure, 1998). With `\phi = \xi\eta` and the
    gradients of `\xi, \eta` at the centre,

    .. math::
        \phi_{,x} = \eta\,\xi_{,x} + \xi\,\eta_{,x},\quad
        \xi_{,x} = -\tfrac2A(y_{13} + y_{24}),\ \eta_{,x} = \tfrac2A(y_{13} - y_{24}),\
        \xi_{,y} = \tfrac2A(x_{13} + x_{24}),\ \eta_{,y} = -\tfrac2A(x_{13} - x_{24}),

    the hourglass part of the membrane strain rate is `\dot\varepsilon_{xx} = \phi_{,x}\dot q_1`,
    `\dot\varepsilon_{yy} = \phi_{,y}\dot q_2`, without in-plane shear (no shear locking); the
    curvatures are the same with `\dot q_3, \dot q_4`, and the transverse shear strains are linear
    in `\eta` (`\dot q_5`) and `\xi` (`\dot q_6`) with the gradients of `\xi` and `\eta` over 16.
    The stresses follow by increments with `C_{11} = E/(1 - \nu^2)`, `C_{12} = \nu C_{11}` and
    `k_s G`. They are stored in ``hgs`` as the coefficients of `(\eta, -\xi)` in `\sigma_{xx}`
    (0, 1; of the curvature part 4, 5), of `(-\eta, \xi)` in `\sigma_{yy}` (2, 3; 6, 7) and of
    `(\eta, \xi)` in the transverse shear (8-11). The generalised forces `F_1 \dots F_6` are the
    work-conjugate integrals over the element with `\int\xi^2 dA = \int\eta^2 dA = A/3`: `t A/3`
    times stress and strain coefficients, and `\tfrac{t^3}{12}\tfrac A3` in bending (none for a
    section with all its points on the mid-surface).

    **Plasticity of the hourglass stresses.** The manual asks for one yield criterion of the element
    that includes the hourglass stresses and corrects only these (a non-radial return), and for the
    tangent modulus of the points in the hourglass stiffness; it gives no formulas. Here only the
    increments that load the hourglass stresses are reduced. An increment unloads where the work of
    the stresses of the start on its strains is negative, membrane and bending stresses judged apart;
    unloading is elastic, and so is the transverse shear. While at least one point yields in
    the increment, the membrane increments are multiplied by the mean `\lambda_m` over the points of
    `E_t/E = H/(E + H)` (1 at a point that does not yield) and the bending increments by `10^{-3}`.
    `H` and the flow stress are taken at the start of the increment, `H` at a plastic strain of at
    least `10^{-7}`. While no point yields, the criterion of the element is checked on the trial
    stresses, with `\sigma_y` the mean flow stress of the points:

    .. math::
        Q = Q_m + \frac{c_b\,\bar\sigma^2(6\boldsymbol M/t^2) + h_b\,\Phi(\boldsymbol S^b)}
        {\sigma_y^2},\quad
        Q_m = \frac{\bar\sigma^2(\boldsymbol N/t) + h_m\,\Phi(\boldsymbol S^m)}{\sigma_y^2},\quad
        \Phi = \max_{\xi,\eta = \pm1}(\sigma_x^2 + \sigma_y^2 + |\sigma_x\sigma_y|),

    with `\bar\sigma` the plane-stress von Mises stress and `\boldsymbol S^m, \boldsymbol S^b` the
    hourglass stresses of the membrane and of bending at `z = t/2`. For `Q \ge 1` the membrane
    increments are multiplied by `\max(1 - Q_m, 10^{-3})` and the bending increments by `10^{-3}`; the
    stresses reached before are kept. With the drilling formulation the in-plane shear hourglass
    stresses `S^s_\alpha` belong to the membrane and the twist ones `S^t_\alpha` to the bending
    stresses, in the work and in `\Phi`, which gets `3\sum_\alpha (S_\alpha)^2` more; the increments of
    both have the membrane factor. The form of `Q` (a sum of squares without products of different
    contributions, but the corner values), the weights `c_b = 0.694`, `h_m = 0.722`, `h_b = 0.282`, the factor `10^{-3}`, the
    plastic strain `10^{-7}` and the rule of loading were measured on single-element runs of
    OpenRadioss (latest-20260615, used as a black box): hourglass modes driven alone and together,
    to saturation and back, for three Poisson's ratios, with and without constant stresses, with
    hardening moduli from 0 to `E`, with and without drilling
    (``verif/crash/shell4/qeph_hourglass_probe.py``). With 6, 7 and 10 points through the thickness
    OpenRadioss behaves differently in these runs, as if a point yielded from the start (bending factor
    `10^{-3}` in the elastic range, no criterion); this is not reproduced.

    The sign of the work decides between the factors 1 and `10^{-3}`, so the rule is not continuous. Where a shell without
    hourglass bending (a flat box wall at a first impact) yields within one increment, the sign is that of round-off, and runs that
    round differently (torch and compiled blocks, another number of processes) then follow different paths: the hourglass stresses
    of such elements differed by 20 % and the largest acceleration by 0.2 % in a box of 12 elements (``verif/crash/matrix``).

    **Damping.** Viscous hourglass forces: the elastic forces with the strain rates in place of the
    strains and the moduli `C_{11}`, `C_{12}`, `k_s G` replaced by `v`, `\sqrt\nu\,v` and
    `d_n\sqrt{12\rho k_s G A}`, `v = d_n\sqrt{\rho C_{11} A}`; `\sqrt{12}` times larger in bending.
    The coefficients were measured on OpenRadioss runs. Membrane damping: `\boldsymbol N
    \mathrel{+}= t\eta(\Delta\varepsilon_{xx} + \tfrac12\Delta\varepsilon_{yy},\
    \Delta\varepsilon_{yy} + \tfrac12\Delta\varepsilon_{xx},\ \tfrac13\Delta\gamma_{xy})`, `\eta =
    \sqrt2\, d_m\rho c\sqrt A/\Delta t`.

    **Energies.** Resultants as in :class:`Shell4`; the elastic-plastic hourglass work goes into
    ``estab`` (trapezoidal rule) and the viscous one into ``ehg`` (forces of the end of the
    increment, or the trapezoidal rule with ``hg_visc_energy = 'trapezoid'``); ``eint`` includes
    both.

    **Masses and time step.** `m_I = \rho t A/4`, `I_I = m_I (A + t^2)/12`. Time step
    (OpenRadioss conventions for ``Ishell = 24``, checked against its runs): `\Delta t_e =
    L (\sqrt{1 + \mu^2} - \mu)/c` with `\mu = \max(d_n, d_m)` and `L = A/\sqrt{2 f_1 f_2
    (5/4 + h_s) \max(l_{13}, l_{24})^2/4}`, `f_1 = 1 + \min(\tfrac12, \tfrac14(r_{max}/r_{min}
    - 1))` (`r` the lengths of the mid-side axes), `f_2 = 0.78 + 0.22\,(3.413\max(0,
    4A/(r_1 r_2) - 0.7071))^3`, `h_s = \max(|\boldsymbol x_2\times\boldsymbol x_4|,
    |\boldsymbol x_1\times\boldsymbol x_3|)/A` (positions relative to the centre); on the
    current geometry at every increment (:meth:`stable_dt_current`).

    Erosion and the points through the thickness as in :class:`Shell4`. Limits: no offset.

    **Drilling** (``drilling_model = 'zhu'``, ``Idrill = 1`` of OpenRadioss; Zhu and Zacharia
    1996, equation numbers (Z.n); full specification in ``doc/source/explicit_qeph_drilling.rst``).
    The in-plane velocity gets the Allman terms of the nodal drilling rates `\omega_{zI}`
    (Z.9, Z.11, Z.12) and the drilling strain rate is `\dot d = \tfrac12(\partial_x v_y -
    \partial_y v_x) - N_I\omega_{zI}` (Z.23, Z.76) with the stress `\gamma\dot d`, `\gamma =
    kG` (Z.15, Z.20; ``kdrill``). The derivatives of the Allman functions are expanded to first
    order in `\xi, \eta` with the Jacobian matrix linear and its determinant at the centre
    (Z.63-Z.66). Added to the rates of QEPH (:meth:`_zhu_bmatrix`): the Allman parts of the
    membrane hourglass strains (`\omega_z` columns of Z.68b, c, added to `\boldsymbol h^x q_1`,
    `\boldsymbol h^y q_2`), the in-plane shear hourglass (shear rows of Z.68b, c: translations
    and Allman terms), the twisting hourglass (shear rows of Z.68e, f), the constant and linear
    drilling rates (Z.77a-c). The centre values of the drilling terms of the constant membrane
    strains (Z.68a) are left out (they make the alternating drilling mode plus a uniform
    stretch a mechanism of the element); with ``drill_coupling = 'radioss'`` the constant
    membrane strain rates get instead `-(J_1 \boldsymbol N^\xi + J_2 \boldsymbol N^\eta)/(3J_0)`
    (minus the mean of the linear Allman field over the element, `J = J_0 + J_1\xi +
    J_2\eta`; zero for a parallelogram), the convention of OpenRadioss, which leaves drilling
    moments at the interior nodes of an irregular patch under a uniform stress (the default
    passes that patch test). Stresses (:attr:`hgd`) by increments: shear and twist
    `G`, reduced in plasticity by the factor of the membrane hourglass increments (the mid-surface
    tangent of Z.85), drilling `kG`; generalised forces with `\int\xi^2 dA = A/3` (Z.93):
    `t\tfrac A3`, `\tfrac{t^3}{12}\tfrac A3` (twist), `tA` (constant drilling). No damping of the
    new terms; the time step is unchanged. Warped elements: only the rigid rotations are
    projected out (Z.48-Z.51) and the nodal rotations are mapped by (Z.46) (:meth:`_zhu_P`).
    Conventions settled by black-box measurements of OpenRadioss latest-20260615 (single-element
    stiffness, ``verif/crash/shell4/drill_zhu_probe.py``, and the cases of ``drill_gap.py``; the
    OpenRadioss source was not read): no centre coupling to the constant strains but the mean
    term above (``'radioss'``), `k = 10^{-3}`, shear and twisting hourglass restored, no
    damping, the time step;
    this reduction was chosen as the closest of the candidates on the plastic cases. The added
    stiffness equals that of OpenRadioss to 2e-5 (square, rectangle, parallelogram, distorted
    quadrilateral with ``'radioss'``). The alternating drilling mode of a parallelogram has no stiffness (one
    zero-energy mode beyond the rigid ones, as in OpenRadioss).

    The drilling penalty of Abaqus/Explicit (``drilling``, see :class:`Shell4`) is available
    here too but is not that option: it stiffens the in-plane bending of this element
    (MacNeal-Harder, regular mesh: 0.0402 against 0.0977 without) and changes the tube far more
    than ``Idrill = 1`` does (mean force +13 %, internal energy +10 %).

    References
    ----------
    - Zeng, Q. and Combescure, A., A new one-point quadrature, general non-linear
      quadrilateral shell element with physical stabilization, International Journal for
      Numerical Methods in Engineering, 42(7), 1307-1338, 1998.
      https://doi.org/10.1002/(SICI)1097-0207(19980815)42:7<1307::AID-NME444>3.0.CO;2-%23
    - Belytschko, T. and Leviathan, I., Physical stabilization of the 4-node shell element
      with one point quadrature, Computer Methods in Applied Mechanics and Engineering,
      113(3-4), 321-350, 1994 (1994a). https://doi.org/10.1016/0045-7825(94)90052-3
    - Belytschko, T. and Leviathan, I., Projection schemes for one-point quadrature shell
      elements, Computer Methods in Applied Mechanics and Engineering, 115(3-4), 277-286,
      1994 (1994b). https://doi.org/10.1016/0045-7825(94)90063-9
    - Zhu, Y. and Zacharia, T., A new one-point quadrature, quadrilateral shell element with
      drilling degrees of freedom, Computer Methods in Applied Mechanics and Engineering,
      136(1-2), 165-203, 1996. https://doi.org/10.1016/0045-7825(96)01059-6
    - Altair Engineering, Radioss Theory Manual (Element Library: Shell Formulations, One-Point
      Quadrature Shell Element, Advanced Elasto-plastic Hourglass Control), release 2026,
      https://help.altair.com/hwsolvers/rad/
    """

    #: the physical stabilisation keeps the undamaged moduli: the time step on the damaged
    #: moduli grows at most by 1/sqrt(0.5) (Notes of Shell4, verif/crash/plydt/dt_damaged_eigen.py)
    _DMG_FLOOR = 0.5

    def __init__(self, conn, t, material, N=5, dn=0.015, dm=0.015, shear_factor=5. / 6.,
                 ithick=False, projection=True, wave_speed=None, idrill=0, drilling=0.,
                 drilling_model=None, kdrill=1e-3, drill_coupling='none', drill_geometry=None,
                 thickness_rule='trapezoid', hg_visc_energy='end'):
        super().__init__(conn, t, material, N=N, ishell=1, hm=0., hf=0., hr=0.,
                         shear_factor=shear_factor, ithick=ithick, frame='bisector',
                         rotation_correction='none', wave_speed=wave_speed, drilling=drilling,
                         drill_geometry=drill_geometry, thickness_rule=thickness_rule,
                         hg_visc_energy=hg_visc_energy)
        self.dn = float(dn)
        self.dm = float(dm)
        self.dt_damping = max(self.dn, self.dm)
        self.projection = bool(projection)
        if idrill not in (0, 1):
            raise ValueError('idrill must be 0 or 1')
        self.idrill = int(idrill)
        if drilling_model in (None, 'none'):
            drilling_model = 'zhu' if self.idrill == 1 else None
        if drilling_model not in (None, 'zhu'):
            raise ValueError("drilling_model must be None or 'zhu'")
        self.drilling_model = drilling_model
        self.zhu = drilling_model == 'zhu'
        if self.zhu and self.drilling > 0.:
            raise ValueError("drilling (the Abaqus penalty) and drilling_model='zhu' exclude each other")
        self.kdrill = float(kdrill)
        if self.kdrill < 0.:
            raise ValueError('kdrill must be >= 0')
        if drill_coupling not in ('none', 'radioss'):
            raise ValueError("drill_coupling must be 'none' or 'radioss'")
        self.drill_coupling = drill_coupling

    def setup(self, solver):
        super().setup(solver)
        if self.N == 1:
            self.kshear = 0.
        self.hgs = torch.zeros(self.ne, 12, dtype=self.dtype, device=self.dev)
        self.estab = torch.zeros(self.ne, dtype=self.dtype, device=self.dev)
        # Zhu-Zacharia drilling: in-plane shear hourglass stresses (xi, eta), drilling stresses
        # of the hourglass (xi, eta) and constant part, twisting (bending shear) hourglass
        # stresses (xi, eta)
        self.hgd = torch.zeros(self.ne, 7, dtype=self.dtype, device=self.dev)
        dt = self.dtype
        self._d13 = torch.tensor(_D13, dtype=dt, device=self.dev)
        self._d24 = torch.tensor(_D24, dtype=dt, device=self.dev)

    # -----------------------------------------------------------------------------------------
    def masses(self, scale):
        r"""Lumped masses `\rho t A/4` and rotary inertias `m (A + t^2)/12` of the nodes

        Parameters
        ----------
        scale : (ne,) tensor
            Mass factor of each element (mass scaling).

        Returns
        -------
        m : (nn,) tensor
            Nodal masses, in the mass unit of the model.
        Ir : (nn,) tensor
            Nodal rotary inertias, mass times length^2.
        """
        t = self.thk
        me = self.material.rho * t * self.A0 * scale / 4.
        Ie = me * (self.A0 + t * t) / 12.
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        Ir = torch.zeros_like(m)
        index_add(m, self.c.flatten(), me[:, None].expand(-1, 4).flatten())
        index_add(Ir, self.c.flatten(), Ie[:, None].expand(-1, 4).flatten())
        return m, Ir

    def _geom(self, xe):
        r"""Element axes and the local geometric quantities of the QEPH formulation"""
        R, bx, by, xl, yl, zl, A = self.geometry(xe)
        g = dict(R=R, bx=bx, by=by, xl=xl, yl=yl, A=A)
        g['X13'] = 0.5 * (xl[:, 0] - xl[:, 2])
        g['X24'] = 0.5 * (xl[:, 1] - xl[:, 3])
        g['Y13'] = 0.5 * (yl[:, 0] - yl[:, 2])
        g['Y24'] = 0.5 * (yl[:, 1] - yl[:, 3])
        g['MX13'] = 0.5 * (xl[:, 0] + xl[:, 2])
        g['MY13'] = 0.5 * (yl[:, 0] + yl[:, 2])
        g['MX23'] = 0.5 * (xl[:, 1] + xl[:, 2])
        g['MY23'] = 0.5 * (yl[:, 1] + yl[:, 2])
        g['MX34'] = 0.5 * (xl[:, 2] + xl[:, 3])
        g['MY34'] = 0.5 * (yl[:, 2] + yl[:, 3])
        Z1 = zl[:, 0]
        L13 = g['X13'] ** 2 + g['Y13'] ** 2
        L24 = g['X24'] ** 2 + g['Y24'] ** 2
        g['L13'], g['L24'] = L13, L24
        flat = Z1 * Z1 < 0.5 * (L13 + L24) * 1e-8
        if self.N == 1:
            flat = torch.ones_like(flat)
        g['flat'] = flat
        g['Z1'] = torch.where(flat, torch.zeros_like(Z1), Z1)
        return g

    def char_length(self, xe=None):
        r"""Characteristic length of the time step of each element (initial geometry by
        default); see the Notes

        Parameters
        ----------
        xe : (ne, 4, 3) tensor, optional
            Nodal positions of the elements. Default ``None``: the initial ones.

        Returns
        -------
        (ne,) tensor
            Characteristic lengths, in the length unit of the model.
        """
        if xe is None:
            xe = self.X0[self.c]
        g = self._geom(xe)
        xl, yl, A = g['xl'], g['yl'], g['A']
        rx = (xl[:, 1] + xl[:, 2]) - (xl[:, 0] + xl[:, 3])
        ry = (yl[:, 1] + yl[:, 2]) - (yl[:, 0] + yl[:, 3])
        sx = (xl[:, 2] + xl[:, 3]) - (xl[:, 0] + xl[:, 1])
        sy = (yl[:, 2] + yl[:, 3]) - (yl[:, 0] + yl[:, 1])
        c1 = torch.sqrt(rx * rx + ry * ry)
        c2 = torch.sqrt(sx * sx + sy * sy)
        f1 = 1. + torch.clamp(0.25 * (torch.maximum(c1, c2) / torch.minimum(c1, c2) - 1.), max=0.5)
        f2 = 3.413 * torch.clamp(4. * A / (c1 * c2) - 0.7071, min=0.)
        f2 = 0.78 + 0.22 * f2 ** 3
        cr1 = xl[:, 1] * yl[:, 3] - yl[:, 1] * xl[:, 3]
        cr2 = xl[:, 0] * yl[:, 2] - yl[:, 0] * xl[:, 2]
        hs = torch.maximum(cr1.abs(), cr2.abs()) / A
        ll = torch.maximum(g['L13'], g['L24'])
        s = torch.sqrt(2. * f1 * f2 * (1.25 + hs) * ll).clamp_min(1e-10)
        return A / s

    def stable_dt(self):
        r"""Element time steps on the initial geometry (before the safety factor)"""
        return self.stable_dt_of(self.X0[self.c])

    def stable_dt_of(self, xe):
        r"""Element time steps of the nodal positions ``xe`` (ne, 4, 3); see the Notes

        Parameters
        ----------
        xe : (ne, 4, 3) tensor
            Nodal positions of the elements.

        Returns
        -------
        (ne,) tensor
            Time steps before the safety factor, in the time unit of the model.
        """
        mu = self.dt_damping
        return self._dt_section(self.char_length(xe) * (math.sqrt(1. + mu * mu) - mu) / self.wave_speed)

    # -----------------------------------------------------------------------------------------
    def _bmatrix(self, g):
        r"""Operator from the local nodal velocities (ne, 4, 6) to the 14 generalised rates"""
        ne, dtp, dev = self.ne, self.dtype, self.dev
        A, bx, by, Z1 = g['A'], g['bx'], g['by'], g['Z1']
        d13, d24 = self._d13[None, :], self._d24[None, :]
        Gm = self.Gam[None, :]
        one = torch.ones_like(Gm)
        col = lambda s: s[:, None]
        X13, X24, Y13, Y24 = col(g['X13']), col(g['X24']), col(g['Y13']), col(g['Y24'])
        MX13, MY13 = col(g['MX13']), col(g['MY13'])
        MX23, MY23, MX34, MY34 = col(g['MX23']), col(g['MY23']), col(g['MX34']), col(g['MY34'])
        Ai = col(1. / A)
        B = torch.zeros(ne, 14, 4, 6, dtype=dtp, device=dev)
        # membrane strain rates
        B[:, 0, :, 0] = bx
        B[:, 1, :, 1] = by
        B[:, 2, :, 0] = by
        B[:, 2, :, 1] = bx
        # curvature rates, with the coupling to the in-plane velocities of a warped element
        cw = col(4. * Z1 / (A * A))
        wx = X13 * d13 - X24 * d24
        wy = Y13 * d13 - Y24 * d24
        B[:, 3, :, 4] = bx
        B[:, 3, :, 0] = cw * wx
        B[:, 4, :, 3] = -by
        B[:, 4, :, 1] = cw * wy
        B[:, 5, :, 4] = by
        B[:, 5, :, 3] = -bx
        B[:, 5, :, 1] = cw * wx
        B[:, 5, :, 0] = cw * wy
        # transverse shear strain rates at the centre
        e = (Y24 * d13 + Y13 * d24) * Ai
        f = (X13 * d24 + X24 * d13) * Ai
        B[:, 6, :, 2] = bx
        B[:, 6, :, 4] = 0.25 + MX13 * e
        B[:, 6, :, 3] = -MY13 * e
        B[:, 7, :, 2] = by
        B[:, 7, :, 3] = -0.25 + MY13 * f
        B[:, 7, :, 4] = -MX13 * f
        # hourglass rates
        gam = 0.25 * Gm - MX13 * bx - MY13 * by
        B[:, 8, :, 0] = gam
        B[:, 8, :, 2] = col(Z1) * bx
        B[:, 9, :, 1] = gam
        B[:, 9, :, 2] = col(Z1) * by
        B[:, 10, :, 4] = gam
        B[:, 11, :, 3] = -gam
        B[:, 12, :, 2] = 4. * Gm
        B[:, 12, :, 3] = -4. * (MY13 * one - MY23 * (d13 + d24))
        B[:, 12, :, 4] = -4. * (MX23 * (d13 + d24) - MX13 * one)
        B[:, 13, :, 2] = 4. * Gm
        B[:, 13, :, 3] = -4. * (MY13 * one - MY34 * (d13 - d24))
        B[:, 13, :, 4] = -4. * (MX34 * (d13 - d24) - MX13 * one)
        return B

    def _zhu_bmatrix(self, g):
        r"""Operator from the local nodal velocities (ne, 4, 6) to the nine rates of the drilling
        formulation of Zhu and Zacharia (1996) (``drilling_model = 'zhu'``; see the Notes):
        the Allman parts of the membrane hourglass strains (``0:2`` added to the coefficients
        `\boldsymbol h^x q_1` of `\varepsilon_{xx}`, ``2:4`` to `\boldsymbol h^y q_2` of
        `\varepsilon_{yy}`), the in-plane shear hourglass rates `\dot s_\xi, \dot s_\eta`
        (``4:6``) and the drilling rates `\dot d_0, \dot d_\xi, \dot d_\eta` (``6:9``)"""
        ne, dtp, dev = self.ne, self.dtype, self.dev
        xl, yl, A, Z1 = g['xl'], g['yl'], g['A'], g['Z1']
        XI = xl.new_tensor(_XI)[None, :]
        ET = xl.new_tensor(_ET)[None, :]
        Hm = self.Gam[None, :]
        col = lambda v: v[:, None]
        sm = lambda a, b: (a * b).sum(1)
        J0 = col(A / 4.)
        # Jacobian of the bilinear map, linear in xi and eta: x_xi = (sxx + eta shx), etc.
        sxx, sex, shx = sm(XI, xl) / 4., sm(ET, xl) / 4., sm(Hm, xl) / 4.
        sxy, sey, shy = sm(XI, yl) / 4., sm(ET, yl) / 4., sm(Hm, yl) / 4.
        z0 = torch.zeros_like(sxx)
        # J^-1 = [[y_eta, -y_xi], [-x_eta, x_xi]] / J, Eq. (60), (const, xi, eta) coefficients
        jxix = torch.stack((sey, shy, z0), 1)[..., None] / J0[..., None]
        jetx = -torch.stack((sxy, z0, shy), 1)[..., None] / J0[..., None]
        jxiy = -torch.stack((sex, shx, z0), 1)[..., None] / J0[..., None]
        jety = torch.stack((sxx, z0, shx), 1)[..., None] / J0[..., None]

        def mul(a, b):      # product of two linear fields, second-order terms dropped
            return torch.stack((a[:, 0] * b[:, 0], a[:, 0] * b[:, 1] + a[:, 1] * b[:, 0],
                                a[:, 0] * b[:, 2] + a[:, 2] * b[:, 0]), 1)

        JN, LN = list(_JN), list(_LN)
        der = {}
        # Allman functions, Eq. (11): N_xI from y_IJ, y_IL, N_yI from -x_IJ, -x_IL
        for comp, cIJ, cIL in (('x', yl - yl[:, JN], yl - yl[:, LN]),
                               ('y', -(xl - xl[:, JN]), -(xl - xl[:, LN]))):
            zz = torch.zeros_like(cIJ)
            Nxi = torch.stack((cIJ * XI, -2. * cIL, zz), 1) / 16.     # Eq. (63a, c)
            Net = torch.stack((cIL * ET, zz, -2. * cIJ), 1) / 16.     # Eq. (63b, d)
            der[comp + 'x'] = mul(jxix, Nxi) + mul(jetx, Net)         # Eq. (64)-(66)
            der[comp + 'y'] = mul(jxiy, Nxi) + mul(jety, Net)
        Nxx, Nxy, Nyx, Nyy = der['xx'], der['xy'], der['yx'], der['yy']
        # derivatives of xi * eta, Eq. (58): b_x,xi ...
        bxxi, bxet = col(-sm(XI, yl) / A), col(sm(ET, yl) / A)
        byxi, byet = col(sm(XI, xl) / A), col(-sm(ET, xl) / A)
        bx, by = g['bx'], g['by']
        gam = 0.25 * Hm - col(g['MX13']) * bx - col(g['MY13']) * by
        Zb = col(Z1)
        B = torch.zeros(ne, 11, 4, 6, dtype=dtp, device=dev)
        # Allman parts of the normal hourglass strains, QEPH coefficient order (eta, -xi)
        B[:, 0, :, 5] = Nxx[:, 2]
        B[:, 1, :, 5] = -Nxx[:, 1]
        B[:, 2, :, 5] = -Nyy[:, 2]
        B[:, 3, :, 5] = Nyy[:, 1]
        # in-plane shear hourglass, Eq. (68b, c), with q1, q2 of the warped element
        for r, (cy, cx, k) in enumerate(((byxi, bxxi, 1), (byet, bxet, 2))):
            B[:, 4 + r, :, 0] = cy * gam
            B[:, 4 + r, :, 1] = cx * gam
            B[:, 4 + r, :, 2] = Zb * (cy * bx + cx * by)
            B[:, 4 + r, :, 5] = Nyx[:, k] + Nxy[:, k]
        # drilling strain rates, Eq. (76)-(77)
        B[:, 6, :, 0] = -0.5 * by
        B[:, 6, :, 1] = 0.5 * bx
        B[:, 6, :, 5] = 0.5 * (Nyx[:, 0] - Nxy[:, 0]) - 0.25
        for r, (cy, cx, k, nat) in enumerate(((byxi, bxxi, 1, XI), (byet, bxet, 2, ET))):
            B[:, 7 + r, :, 0] = -0.5 * cy * gam
            B[:, 7 + r, :, 1] = 0.5 * cx * gam
            B[:, 7 + r, :, 5] = 0.5 * (Nyx[:, k] - Nxy[:, k]) - 0.25 * nat
        # twisting hourglass (shear row of the bending hourglass, Eq. (68e, f)), with q3 = gam . wy
        # and q4 = -gam . wx
        for r, (cy, cx) in enumerate(((byxi, bxxi), (byet, bxet))):
            B[:, 9 + r, :, 4] = cy * gam
            B[:, 9 + r, :, 3] = -cx * gam
        # constant membrane strain rates of the drilling rotations: minus the mean of their
        # linear (hourglass) field over the element, -(J1 N_xi + J2 N_eta) / (3 J0) with
        # J = J0 + J1 xi + J2 eta (zero for a parallelogram; see the Notes)
        J1 = col(sxx * shy - shx * sxy)
        J2 = col(shx * sey - sex * shy)
        c3 = -1. / (3. * J0)
        Bc = torch.stack((c3 * (J1 * Nxx[:, 1] + J2 * Nxx[:, 2]), c3 * (J1 * Nyy[:, 1] + J2 * Nyy[:, 2]),
                          c3 * (J1 * (Nyx[:, 1] + Nxy[:, 1]) + J2 * (Nyx[:, 2] + Nxy[:, 2]))), 1)
        return B, Bc

    def _zhu_normals(self, g):
        r"""Pseudo-normals `\hat{\boldsymbol n}_I` (ne, 4, 3) of a warped element at its nodes,
        local axes (Zhu and Zacharia 1996, Section 4.1)"""
        p = torch.stack((g['xl'], g['yl'], g['Z1'][:, None] * self.Gam[None, :]), 2)
        nxt, prv = [1, 2, 3, 0], [3, 0, 1, 2]
        nI = torch.cross(p[:, nxt] - p, p[:, prv] - p, dim=2)
        return nI / nI.norm(dim=2, keepdim=True)

    @staticmethod
    def _zhu_P(nI, w, transpose=False):
        r"""Drilling projection of Zhu and Zacharia (1996), Eq. (46), applied to the nodal
        rotations ``w`` (ne, 4, 3), or its transpose to the nodal moments"""
        if not transpose:
            wn = (w * nI).sum(2, keepdim=True)
            out = w - wn * nI
            return torch.cat((out[..., 0:2], wn), 2)
        mt = torch.cat((w[..., 0:2], torch.zeros_like(w[..., 2:3])), 2)
        return mt - (w[..., 0:2] * nI[..., 0:2]).sum(2, keepdim=True) * nI + w[..., 2:3] * nI

    def _rigid_basis(self, g):
        r"""Rigid rotations and nodal drilling rotations (ne, 4, 6, 7) of a warped element"""
        xl, yl = g['xl'], g['yl']
        zl = g['Z1'][:, None] * self.Gam[None, :]
        p = torch.stack((xl, yl, zl), 2)
        W = torch.zeros(self.ne, 4, 6, 7, dtype=self.dtype, device=self.dev)
        eye = torch.eye(3, dtype=self.dtype, device=self.dev)
        for k in range(3):
            W[:, :, 0:3, k] = torch.cross(eye[k].expand_as(p), p, dim=2)
            W[:, :, 3 + k, k] = 1.
        nxt, prv = [1, 2, 3, 0], [3, 0, 1, 2]
        nI = torch.cross(p[:, nxt] - p, p[:, prv] - p, dim=2)
        nI = nI / nI.norm(dim=2, keepdim=True)
        for J in range(4):
            W[:, J, 3:6, 3 + J] = nI[:, J]
        return W

    def _project(self, W, x, mask):
        r"""Remove from ``x`` (ne, 4, 6) its least-squares components on the columns of ``W``"""
        k = W.shape[-1]
        Wf = W.reshape(self.ne, 24, k)
        xf = x.reshape(self.ne, 24)
        G = torch.einsum('eik,eil->ekl', Wf, Wf)
        G = torch.where(mask[:, None, None], G, torch.eye(k, dtype=G.dtype, device=G.device))
        a = torch.linalg.solve(G, torch.einsum('eik,ei->ek', Wf, xf)[..., None])[..., 0]
        a = a * mask[:, None]
        return (xf - torch.einsum('eik,ek->ei', Wf, a)).reshape(self.ne, 4, 6)

    def _membrane_damping(self, de, t, A, dt):
        r"""Viscous membrane resultants `t\,\eta\,(\Delta\varepsilon_{xx} + \tfrac12
        \Delta\varepsilon_{yy}, \Delta\varepsilon_{yy} + \tfrac12\Delta\varepsilon_{xx},
        \tfrac13\Delta\gamma_{xy})` with `\eta = \sqrt2\, d_m \rho c \sqrt{A} / \Delta t`
        (not accumulated); see the Notes"""
        if self.dm == 0.:
            return torch.zeros_like(de)
        eta = math.sqrt(2.) * self.dm * self.material.rho * self.wave_speed * A.abs().sqrt() / dt
        return (t * eta)[:, None] * torch.stack((de[:, 0] + 0.5 * de[:, 1], de[:, 1] + 0.5 * de[:, 0],
                                                 de[:, 2] / 3.), 1)

    def _plastic_factors(self):
        r"""Mean of `E_t/E` over the points (ne,), whether any point flows in the increment (ne,) bool
        and the mean yield stress (ne,), from the state of the points at the start of the increment;
        ``None`` for a material without isotropic hardening (see the Notes)"""
        m = self.material
        while getattr(m, 'last_yield', None) is None and hasattr(m, 'criteria'):
            m = m.material                       # the material below its failure criteria
        yld, h = getattr(m, 'last_yield', None), getattr(m, 'h', None)
        if yld is None or h is None:
            return None
        sv = self._sv_old.reshape(self.ne * self.N, -1)
        fac = h.rate_factor(sv[:, 1])
        if getattr(m, 'thermal', None) is not None:
            fac = fac * h.thermal_factor(sv[:, 3])
        sy = h.flow(sv[:, 0], fac)[0]
        H = torch.clamp(h.flow(torch.clamp(sv[:, 0], min=_EP_SLOPE), fac)[1], min=0.)
        lam = torch.where(yld, H / (H + self.material.E), torch.ones_like(H)).reshape(self.ne, self.N)
        return lam.mean(1), yld.reshape(self.ne, self.N).any(1), sy.reshape(self.ne, self.N).mean(1)

    def _hourglass_criterion(self, S, Nn, Mn, sy, Sd=None):
        r"""Yield criterion of the element with its hourglass stresses ``S``, squared and over
        ``sy**2``: whole value and membrane part, (ne,) each; ``Sd`` (ne, 4) shear and twist
        stresses of the drilling formulation (see the Notes)"""
        def mises(s):
            return s[:, 0] ** 2 + s[:, 1] ** 2 - s[:, 0] * s[:, 1] + 3. * s[:, 2] ** 2

        def corners(s, d):       # largest value over the corners eta = +-1, xi = +-1; shear terms d
            r = []
            for x in (1., -1.):
                sx, syy = s[:, 0] + x * s[:, 1], s[:, 2] + x * s[:, 3]
                r.append(sx ** 2 + syy ** 2 + (sx * syy).abs())
            r = torch.maximum(r[0], r[1])
            return r if d is None else r + 3. * (d ** 2).sum(1)
        t, iy2 = self.thk[:, None], 1. / sy ** 2
        cb, hm, hb = _HG_YIELD
        qm = (mises(Nn / t) + hm * corners(S[:, 0:4], None if Sd is None else Sd[:, 0:2])) * iy2
        sb = corners(0.5 * t * S[:, 4:8], None if Sd is None else 0.5 * t * Sd[:, 2:4])
        return qm + (cb * mises(6. * Mn / t ** 2) + hb * sb) * iy2, qm

    def _hourglass_factors(self, S, Nn, Mn, wm, wb, lm, flow, sy, Sd=None):
        r"""Factors (ne,) of the increments of the membrane and bending hourglass stresses from the
        trial stresses ``S``, ``Sd``, the signs of the work ``wm``, ``wb`` of the stresses of the start
        (unloading where negative) and the plastic factors of the points (see the Notes)"""
        Q, qm = self._hourglass_criterion(S, Nn, Mn, sy, Sd)
        over, one = Q >= 1., torch.ones_like(qm)
        # points flowing: tangent modulus; else only the hourglass stresses yield
        fm = torch.where(flow, lm, torch.where(over, torch.clamp(1. - qm, min=_HG_FLOOR), one))
        fb = torch.where(flow | over, _HG_FLOOR * one, one)
        return torch.where(wm < 0., one, fm), torch.where(wb < 0., one, fb)

    # -----------------------------------------------------------------------------------------
    def forces(self, s, dt):
        r"""Internal forces and moments at the end of the increment (see :meth:`Shell4.forces`)

        Parameters
        ----------
        s : CrashSolver
            The solver; its nodal force arrays are added to.
        dt : float
            Time increment, in the time unit of the model.
        """
        c = self.c
        xe = (s.X0 + s.u)[c]
        g = self._geom(xe)
        R, A, bx, by = g['R'], g['A'], g['bx'], g['by']
        ne = self.ne
        vl = torch.einsum('eij,eaj->eai', R, s.v[c])
        wl = torch.einsum('eij,eaj->eai', R, s.w[c])
        vx, vy, vz = vl.unbind(2)
        # velocities rotated back by half the rotation of the element in the increment
        thy = 0.5 * dt * (bx * vz).sum(1, keepdim=True)
        thx = 0.5 * dt * (by * vz).sum(1, keepdim=True)
        V13, V24 = vl[:, 0] - vl[:, 2], vl[:, 1] - vl[:, 3]
        den1 = g['X13'] - g['X24']
        den2 = g['Y13'] + g['Y24']
        ok1, ok2 = den1.abs() >= 1e-10, den2.abs() >= 1e-10
        z0 = torch.zeros_like(den1)
        rz1 = torch.where(ok1, 0.25 * dt * (V13[:, 1] - V24[:, 1]) / torch.where(ok1, den1, 1. + z0), z0)
        rz2 = torch.where(ok2, 0.25 * dt * (V13[:, 0] + V24[:, 0]) / torch.where(ok2, den2, 1. + z0), z0)
        vx2 = vx - thy * vz - rz1[:, None] * vy
        vy2 = vy - thx * vz - rz2[:, None] * vx
        x = torch.cat((torch.stack((vx2, vy2, vz), 2), wl), 2)
        warped = ~g['flat']
        proj = self.projection and bool(warped.any())
        if proj:
            W = self._rigid_basis(g)
            if self.zhu:
                # rigid rotations removed, nodal drilling rotations kept (Eq. (46), (48)-(51))
                W = W[..., 0:3]
                x = self._project(W, x, warped)
                nI = self._zhu_normals(g)
                wm = warped[:, None, None]
                x = torch.cat((x[..., 0:3], torch.where(wm, self._zhu_P(nI, x[..., 3:6]), x[..., 3:6])), 2)
            else:
                x = self._project(W, x, warped)
        B = self._bmatrix(g)
        if self.zhu:
            Bz, Bc = self._zhu_bmatrix(g)
            if self.drill_coupling == 'radioss':
                B[:, 0:3, :, 5] = Bc
        r = torch.einsum('ekin,ein->ek', B, x)
        de, dk, dg = r[:, 0:3] * dt, r[:, 3:6] * dt, r[:, 6:8] * dt
        self._xe_cur = xe                          # for the time-step length of size-regularised failure
        de, dk, dg, Nn, Mn, Qn = self._resultants(de, dk, dg, A, dt)
        act = self.active
        F = torch.zeros(ne, 14, dtype=self.dtype, device=self.dev)
        F[:, 0:3] = A[:, None] * Nn
        F[:, 3:6] = A[:, None] * Mn
        F[:, 6:8] = A[:, None] * Qn
        if self.zhu:
            rz = torch.einsum('ekin,ein->ek', Bz, x) * act[:, None]
            F[:, 8:14], Fz = self._hourglass_qeph(g, r[:, 8:14] * act[:, None], dt, Nn, Mn, rz)
        else:
            F[:, 8:14] = self._hourglass_qeph(g, r[:, 8:14] * act[:, None], dt, Nn, Mn)
        if self.b_lin > 0.:
            n, m = shell_viscosity.viscous_resultants(self, g['xl'], g['yl'], A, de, dk, dt)
            F[:, 0:2] += (A * n)[:, None]
            F[:, 3:5] += (A * m)[:, None]
        F = F * act[:, None]
        fl = torch.einsum('ekin,ek->ein', B, F)
        if self.zhu:
            fl = fl + torch.einsum('ekin,ek->ein', Bz, Fz * act[:, None])
        if proj:
            if self.zhu:
                fl = torch.cat((fl[..., 0:3], torch.where(wm, self._zhu_P(nI, fl[..., 3:6], True),
                                                          fl[..., 3:6])), 2)
            fl = self._project(W, fl, warped)
        if self.drilling > 0.:
            # the velocities of the increment, not rotated back (exact spin of a linear field)
            dfx, dfy, mz = self._drilling(vx, vy, wl[..., 2], bx, by, A, dt)
            fl = fl + torch.stack((dfx, dfy, torch.zeros_like(dfx), torch.zeros_like(dfx),
                                   torch.zeros_like(dfx), mz), 2) * act[:, None, None]
        fg = torch.einsum('eji,eaj->eai', R, fl[..., 0:3])
        mg = torch.einsum('eji,eaj->eai', R, fl[..., 3:6])
        index_add(s.fint, c.flatten(), fg.reshape(-1, 3))
        index_add(s.mint, c.flatten(), mg.reshape(-1, 3))
        self._delete_small_dt(xe)

    def _hourglass_qeph(self, g, q, dt, Nn, Mn, rz=None):
        r"""Update of the hourglass stresses and the generalised hourglass forces (ne, 6)
        conjugate to the hourglass rates ``q`` (ne, 6); energies"""
        E, nu = self.material.E, self.material.nu
        t, A, off = self.thk, g['A'], self.off
        C11 = E / (1. - nu * nu)
        C12, Gk = nu * C11, self.kshear * E / (2. * (1. + nu))
        # gradients of xi and eta at the centre: phi_,x = eta xi_x + xi eta_x
        xi_x, eta_x = -2. * (g['Y13'] + g['Y24']) / A, 2. * (g['Y13'] - g['Y24']) / A
        xi_y, eta_y = 2. * (g['X13'] + g['X24']) / A, -2. * (g['X13'] - g['X24']) / A
        # coefficients of (eta, -xi) in phi_,x and of (-eta, xi) in phi_,y; of (eta, xi) in the shear
        hx, hy = torch.stack((xi_x, -eta_x), 1), torch.stack((-xi_y, eta_y), 1)
        s5, s6 = torch.stack((xi_x, xi_y), 1) / 16., torch.stack((eta_x, eta_y), 1) / 16.
        dq = q * dt
        ax, ay = hx * dq[:, 0:1], hy * dq[:, 1:2]
        bx, by = hx * dq[:, 2:3], hy * dq[:, 3:4]
        if rz is not None:
            dz = rz * dt
            ax, ay = ax + dz[:, 0:2], ay + dz[:, 2:4]
        old = self.hgs
        dS = torch.cat((C11 * ax - C12 * ay, C11 * ay - C12 * ax, C11 * bx - C12 * by, C11 * by - C12 * bx,
                        Gk * s5 * dq[:, 4:5], Gk * s6 * dq[:, 5:6]), 1)
        lam = torch.ones_like(t)
        pf = self._plastic_factors()
        if pf is not None:
            wm = (old[:, 0:2] * ax).sum(1) + (old[:, 2:4] * ay).sum(1)
            wb = (old[:, 4:6] * bx).sum(1) + (old[:, 6:8] * by).sum(1)
            Sd = None
            if rz is not None:   # shear and twist stresses of the drilling formulation
                od, dd = self.hgd[:, [0, 1, 5, 6]], dz[:, [4, 5, 9, 10]]
                wm = wm + (od[:, 0:2] * dd[:, 0:2]).sum(1)
                wb = wb + (od[:, 2:4] * dd[:, 2:4]).sum(1)
                Sd = od + E / (2. * (1. + nu)) * dd
            lam, lb = self._hourglass_factors(old + dS, Nn, Mn, wm, wb, *pf, Sd)
            one4 = torch.ones_like(dS[:, 0:4])
            dS = dS * torch.cat((lam[:, None] * one4, lb[:, None] * one4, one4), 1)
        S = old + dS
        a3 = off * t * A / 3.
        # no bending stress in a section with all its points on the mid-surface
        b3 = a3 * t * t / 12. if bool((self.wM != 0.).any()) else 0. * a3

        def forces(S):
            return torch.stack((a3 * (hx * S[:, 0:2]).sum(1), a3 * (hy * S[:, 2:4]).sum(1),
                                b3 * (hx * S[:, 4:6]).sum(1), b3 * (hy * S[:, 6:8]).sum(1),
                                a3 * (s5 * S[:, 8:10]).sum(1), a3 * (s6 * S[:, 10:12]).sum(1)), 1)
        F0, F = forces(old), forces(S)
        self.hgs = S
        de = (0.5 * (F0 + F) * dq).sum(1)
        # hourglass damping: viscous stresses from the hourglass strain rates, not accumulated
        rho = self.material.rho
        v11 = self.dn * math.sqrt(rho * C11) * A.abs().sqrt()[:, None]
        v12, r12 = math.sqrt(nu) * v11, math.sqrt(12.)
        vs = r12 * self.dn * math.sqrt(rho * Gk) * A.abs().sqrt()[:, None]
        rx, ry, px, py = hx * q[:, 0:1], hy * q[:, 1:2], hx * q[:, 2:3], hy * q[:, 3:4]
        Fv = forces(torch.cat((v11 * rx - v12 * ry, v11 * ry - v12 * rx, r12 * (v11 * px - v12 * py),
                               r12 * (v11 * py - v12 * px), vs * s5 * q[:, 4:5], vs * s6 * q[:, 5:6]), 1))
        if self.hg_visc_energy == 'trapezoid':
            dv = (0.5 * (self.hgv + Fv) * dq).sum(1)
            self.hgv = Fv
        else:
            dv = (Fv * dq).sum(1)
        if rz is not None:       # drilling formulation: shear, drilling and twist stresses
            G = E / (2. * (1. + nu))
            od, kG, Gp = self.hgd, self.kdrill * G, (G * lam)[:, None]
            self.hgd = od + torch.cat((Gp * dz[:, 4:6], kG * dz[:, 7:9], kG * dz[:, 6:7],
                                       Gp * dz[:, 9:11]), 1)
            t3 = t ** 3 / 12. if bool((self.wM != 0.).any()) else 0. * t
            Fz = self._zhu_gen(S, self.hgd, A, t, off, t3)
            w = 0.5 * (self._zhu_gen(old, od, A, t, off, t3) + Fz) * dz
            de = de + w.sum(1)
            self.edrill = self.edrill + w[:, 6:9].sum(1)       # part of estab
        self.estab = self.estab + de
        self.ehg = self.ehg + dv
        self.eint = self.eint + de + dv
        return F + Fv if rz is None else (F + Fv, Fz)

    @staticmethod
    def _zhu_gen(S, Sd, A, t, off, t3):
        r"""Generalised forces (ne, 11) conjugate to the rates of :meth:`_zhu_bmatrix`: `t\tfrac A3`
        times the membrane hourglass stresses (Allman parts), the shear hourglass stresses and
        the drilling stresses of the hourglass, `tA` times the constant drilling stress,
        `\tfrac{t^3}{12}\tfrac A3` times the twisting hourglass stresses"""
        a3 = (off * t * A / 3.)[:, None]
        return torch.cat((a3 * S[:, 0:4], a3 * Sd[:, 0:2], (off * t * A)[:, None] * Sd[:, 4:5],
                          a3 * Sd[:, 2:4], (off * t3 * A / 3.)[:, None] * Sd[:, 5:7]), 1)
