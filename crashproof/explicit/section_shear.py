r"""
Transverse shear stiffness of layered shells (:mod:`crashproof.explicit.section_shear`)
=======================================================================================

.. currentmodule:: crashproof.explicit.section_shear

What ``shear_factor='section'`` does in :class:`~crashproof.explicit.shell4.Shell4`,
:class:`~crashproof.explicit.shell4.ShellQEPH`, :class:`~crashproof.explicit.shell4fi.Shell4FI` and
:class:`~crashproof.explicit.shell3.Shell3`, and the warning at the set-up for the blocks that use a number.
The theory is in :ref:`section-shear`.

Example::

    ShellQEPH(conn, t, LayeredSection([Ply(1., 0., face), Ply(18., 0., core), Ply(1., 0., face)]), shear_factor='section')
"""
import math
import warnings

import numpy as np
import torch

from .composite import LayeredSection, _transverse_moduli
from .interlaminar import TransverseShear, _turned, ply_stiffness

__all__ = ['mean_shear_moduli', 'section_factor', 'stiffness_ratio', 'dt_factor', 'warn_shear_factor', 'SHEAR_WARN_RATIO']

#: The set-up warns when the transverse shear stiffness in use is more than this factor above or below that of the section
SHEAR_WARN_RATIO = 2.


def check_factor(shear_factor):
    r"""The argument ``shear_factor`` of a shell: a float, or ``'section'``

    Parameters
    ----------
    shear_factor : float or str
        The argument.

    Returns
    -------
    float or str
        The number, or ``'section'``.

    Raises
    ------
    ValueError
        Another string.
    """
    if isinstance(shear_factor, str):
        if shear_factor != 'section':
            raise ValueError("shear_factor must be a number or 'section'")
        return shear_factor
    return float(shear_factor)


def mean_shear_moduli(section):
    r"""Mean of the transverse shear moduli of the plies over the thickness

    Parameters
    ----------
    section : LayeredSection
        The section.

    Returns
    -------
    (2, 2) ndarray
        `\sum_k h_k \boldsymbol T_k^T \operatorname{diag}(G_{13}, G_{23})_k \boldsymbol T_k` with `\sum h_k = 1`, axes of
        the section, stress unit of the model.
    """
    M = np.zeros((2, 2))
    for w, k in zip(section.wN, section.ply_of_point):
        p = section.plies[k]
        a = math.radians(p.angle)
        c, s = math.cos(a), math.sin(a)
        T = np.array([[c, s], [-s, c]])
        M += w * T.T @ np.diag(_transverse_moduli(p.material)) @ T
    return M


def section_factor(section):
    r"""Transverse shear stiffness of a section as one factor and a stiffness in two directions

    Parameters
    ----------
    section : LayeredSection
        The section.

    Returns
    -------
    k : float
        The factor of the mean moduli with the same mean stiffness of the two directions; 5/6 for a homogeneous section.
    S : (2, 2) ndarray
        The stiffness per unit thickness divided by ``k``, axes of the section, stress unit of the model.

    Raises
    ------
    ValueError
        A ply without elastic constants or without transverse shear stiffness, or ``given_shear`` not positive definite.

    Notes
    -----
    `\boldsymbol K = k\,h\,\boldsymbol S` is ``section.given_shear`` times the thickness when it is given, else :meth:`TransverseShear.stiffness
    <crashproof.explicit.interlaminar.TransverseShear.stiffness>`, `k = \operatorname{tr}\boldsymbol K /
    (h\operatorname{tr}\bar{\boldsymbol G})` with the mean moduli `\bar{\boldsymbol G}` of :func:`mean_shear_moduli`. The trace
    does not depend on the axes, so `k` is the same for all elements. The shells use `k` also in the control of
    the hourglass modes and in the drilling stiffness, which so follow the stiffness of the section.
    """
    if any(min(_transverse_moduli(p.material)) <= 0. for p in section.plies):
        raise ValueError('a ply has no transverse shear stiffness')
    if getattr(section, 'given_shear', None) is not None:
        G = np.asarray(section.given_shear, float).reshape(2, 2)
        if abs(G[0, 1] - G[1, 0]) > 1e-12 * abs(G).max() or np.linalg.eigvalsh(G)[0] <= 0.:
            raise ValueError('given_shear must be symmetric and positive definite')
    else:
        G = TransverseShear(section).G
    k = float(np.trace(G) / np.trace(mean_shear_moduli(section)))
    return k, 0.5 * (G + G.T) / k


def stiffness_ratio(section, factor):
    r"""Transverse shear stiffness of a shell with a number as factor, relative to that of the section

    Parameters
    ----------
    section : LayeredSection
        The section.
    factor : float
        The ``shear_factor`` of the shell.

    Returns
    -------
    (2,) ndarray
        Smallest and largest ratio over the directions of the shear force; ``5/6 / k`` for a section with the factor ``k``.

    Notes
    -----
    Eigenvalues of `\boldsymbol K^{-1}\,(\text{factor}\; h\bar{\boldsymbol G})`.
    """
    k, S = section_factor(section)
    return np.sort(np.linalg.eigvals(np.linalg.solve(k * S, float(factor) * mean_shear_moduli(section))).real)


def bind_section(block, R0):
    r"""Ply axes and transverse shear stiffness of the section of a shell block, in its ``setup``

    Parameters
    ----------
    block : object
        The shell block; ``shear_factor`` is read, and with ``'section'`` ``kshear`` is set.
    R0 : (n, 3, 3) tensor
        Axes of the elements, or of their Gauss points, on the initial geometry.
    """
    m = block.material
    own = getattr(block, 'shear_factor', None) == 'section'
    if own:
        block.kshear = 5. / 6.
    if isinstance(m, LayeredSection):
        m.shear_stiffness = None                              # a section used by another block before
        if own:
            block.kshear, m.shear_stiffness = section_factor(m)
    if hasattr(m, 'bind'):
        m.bind(R0)


def _section_matrix(section, factor='section', offset=0.):
    r"""Stiffness (8, 8) per unit thickness on the strains, the curvatures times the thickness and the transverse shear
    strains, section axes, from the points through the thickness; ``factor``: the ``shear_factor`` of the shell, ``offset`` the one of the shell"""
    Q = np.array([_turned(ply_stiffness(p.material), math.radians(p.angle)) for p in section.plies])[section.ply_of_point]
    z, w = np.asarray(section.zeta) - offset, np.asarray(section.wN)
    A, B, D = [((w * z ** k)[:, None, None] * Q).sum(0) for k in (0, 1, 2)]
    C = np.zeros((8, 8))
    C[:3, :3], C[:3, 3:6], C[3:6, :3], C[3:6, 3:6] = A, B, B, D
    if factor == 'section':
        k, S = section_factor(section)
        C[6:, 6:] = k * S
    else:
        C[6:, 6:] = factor * mean_shear_moduli(section)
    return C


def _operators(block, xe):
    r"""Operator (ne, 8, 5 n) of the strains, curvatures times thickness and shear strains at the centre on the nodal dofs
    `u, v, w, \omega_x, \omega_y` (element axes), masses and rotary inertias (ne, n) for unit density, axes and area"""
    from .shell3 import Shell3
    from .shell4 import Shell4, ShellQEPH
    t = torch.as_tensor(block.t0, dtype=xe.dtype, device=xe.device)
    if isinstance(block, Shell3):
        R, bx, by, xl, yl, A = block.geometry(xe)
        cxx, cxy, cyx, cyy = block.shear_operator(bx, by, xl, yl)
        m = (t * A)[:, None] * block._node_fractions(xe)
        Ir = m * block._with_offset(2. * A / 9. + t * t / 12.)[:, None]
    else:
        R, bx, by, _, _, _, A = Shell4.geometry(block, xe)
        q = torch.full_like(bx, 0.25)
        cxx, cxy, cyx, cyy = torch.zeros_like(q), q, -q, torch.zeros_like(q)
        m = (0.25 * t * A)[:, None].expand_as(bx)
        a = getattr(block, 'inertia_factor', 12. if isinstance(block, ShellQEPH) else 9.)
        Ir = m * (block.gyration2() if getattr(block, 'rotary', 'area') == 'scaled' else block._with_offset(A / a + t * t / 12.))[:, None]
    z, h = torch.zeros_like(bx), t[:, None]
    row = lambda *x: torch.cat(x, 1)
    B = torch.stack((row(bx, z, z, z, z), row(z, by, z, z, z), row(by, bx, z, z, z),
                     row(z, z, z, z, h * bx), row(z, z, z, -h * by, z), row(z, z, z, -h * bx, h * by),
                     row(z, z, bx, cxx, cxy), row(z, z, by, cyx, cyy)), 1)
    return B, m, Ir, R, A


def element_frequencies(block, xe):
    r"""Highest natural frequencies of the elements of a layered shell, each alone and free

    Parameters
    ----------
    block : object
        Shell block with a :class:`~crashproof.explicit.composite.LayeredSection`.
    xe : (ne, n, 3) tensor
        Positions of the nodes of the elements.

    Returns
    -------
    w, wm : (ne,) tensors
        Highest circular frequency of all modes, and of the membrane modes without the coupling to bending, rad per time unit.

    Notes
    -----
    Stiffness `\boldsymbol K_e = A\,t\,\boldsymbol B^T\boldsymbol C\boldsymbol B` of the constant strains, curvatures and transverse
    shear strains with the elastic stiffness of the section, lumped masses and rotary inertias `\boldsymbol M` of the block. The
    nonzero eigenvalues of `\boldsymbol M^{-1}\boldsymbol K_e` are those of the 8 x 8 matrix `A\,t\,\boldsymbol C^{1/2}
    \boldsymbol B\boldsymbol M^{-1}\boldsymbol B^T\boldsymbol C^{1/2}`.
    """
    sec = block.material
    B, m, Ir, R, A = _operators(block, xe)
    t = torch.as_tensor(block.t0, dtype=xe.dtype, device=xe.device)
    if sec.ref is None:
        c, s = torch.ones_like(A), torch.zeros_like(A)
    else:
        v = torch.as_tensor(sec.ref, dtype=xe.dtype, device=xe.device)
        psi = torch.atan2(R[:, 1] @ v, R[:, 0] @ v)
        c, s = torch.cos(psi), torch.sin(psi)
    T = torch.zeros(len(A), 8, 8, dtype=xe.dtype, device=xe.device)
    for o in (0, 3):                                          # strains in the axes of the section
        for i, r in enumerate(((c * c, s * s, c * s), (s * s, c * c, -c * s), (-2. * c * s, 2. * c * s, c * c - s * s))):
            for j, x in enumerate(r):
                T[:, o + i, o + j] = x
    T[:, 6, 6], T[:, 6, 7], T[:, 7, 6], T[:, 7, 7] = c, s, -s, c
    C = _section_matrix(sec, 'section' if getattr(block, 'shear_factor', None) == 'section' else float(block.kshear), block.offset)
    e, V = np.linalg.eigh(C)
    root = torch.as_tensor((V * np.sqrt(np.clip(e, 0., None))) @ V.T, dtype=xe.dtype, device=xe.device)
    em, Vm = np.linalg.eigh(C[:3, :3])
    rm = torch.as_tensor((Vm * np.sqrt(np.clip(em, 0., None))) @ Vm.T, dtype=xe.dtype, device=xe.device)
    f = torch.sqrt(A * t / sec.rho)[:, None, None]
    TB = f * (T @ B) / torch.cat((m, m, m, Ir, Ir), 1).sqrt()[:, None, :]
    H, Hm = root @ TB, rm @ TB[:, :3]
    top = lambda X: torch.linalg.eigvalsh(X @ X.transpose(1, 2))[:, -1].clamp_min(0.).sqrt()
    return top(H), top(Hm)


def dt_factor(block, xe):
    r"""Factor of the element time steps of a layered shell in which bending or transverse shear governs

    Parameters
    ----------
    block : object
        Shell block, bound to its section, with its time steps not yet reduced.
    xe : (ne, n, 3) tensor
        Initial positions of the nodes of the elements.

    Returns
    -------
    (ne,) tensor or None
        Factors, at most 1; ``None`` when no element needs one, for a block without a layered section, and for plies without
        elastic constants.

    Notes
    -----
    The time step `\Delta t_e = L_c/c` of the shells is that of the membrane waves. The faces of a sandwich give a bending stiffness of
    up to three times that of a homogeneous section with the same membrane stiffness, and in a thick element the bending mode
    can then be the fastest one. With the frequencies of :func:`element_frequencies`,

    .. math::
        f_e = \min\left(1, \frac{2}{\omega_{max}\,\Delta t_e}\right) \quad\text{where}\quad \omega_{max} > \omega_m ,

    and 1 where a membrane mode is the fastest: the step is then that of a homogeneous shell. The rotary inertias do not change during the run and the
    membrane and bending modes have the same dependence on the size of the element, so the factor of the start is kept. The transverse shear
    stiffness is the one of the block, from the section or from a number as ``shear_factor``.
    """
    if not isinstance(block.material, LayeredSection) or block.ne == 0:
        return None
    try:
        w, wm = element_frequencies(block, xe)
    except (ValueError, np.linalg.LinAlgError):
        if getattr(block, 'shear_factor', None) == 'section':
            raise
        return None                                           # plies without elastic constants
    f = torch.where(w > wm * (1. + 1e-6), (2. / (block.stable_dt() * w)).clamp(max=1.), torch.ones_like(w))
    return f if bool((f < 1. - 1e-9).any()) else None


def warn_shear_factor(blocks, names=None):
    r"""Warn for each layered shell block whose transverse shear stiffness is not that of its section

    Parameters
    ----------
    blocks : sequence
        Blocks of the model; those that are not layered shells are passed over.
    names : sequence of str, optional
        Names used in the message. Default ``None``: the numbers of the blocks.

    Notes
    -----
    The warning comes when :func:`stiffness_ratio` leaves the range from `1/r` to `r`, `r` = :data:`SHEAR_WARN_RATIO`, in
    a direction. It is given once per block. The choice of `r` is explained in :ref:`section-shear`.
    """
    for i, b in enumerate(blocks):
        sec, k = getattr(b, 'material', None), getattr(b, 'kshear', 0.)
        if not isinstance(sec, LayeredSection) or not k or getattr(b, 'shear_factor', None) in (None, 'section') \
                or b.__dict__.get('_shear_checked'):
            continue
        b._shear_checked = True
        if b.N == 1:
            continue
        try:
            q = stiffness_ratio(sec, k)
            own = section_factor(sec)[0]
        except (ValueError, np.linalg.LinAlgError):           # plies without elastic constants
            continue
        if q[1] > SHEAR_WARN_RATIO or q[0] < 1. / SHEAR_WARN_RATIO:
            x = q[1] if q[1] > SHEAR_WARN_RATIO else q[0]
            warnings.warn("%s (%s): shear_factor = %.4g makes the shell %.3g times as stiff in transverse shear as its layered section, "
                          "whose factor is %.4g; deflections and frequencies are affected. Use shear_factor='section'."
                          % (names[i] if names is not None else 'block %d' % i, type(b).__name__, k, x, own), stacklevel=3)
