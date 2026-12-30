r"""
Bulk viscosity of beams and trusses (:mod:`crashproof.explicit.line_viscosity`)
===============================================================================

Linear bulk viscosity of the line elements :class:`~crashproof.explicit.truss.Truss`, :class:`~crashproof.explicit.beam.Beam`,
:class:`~crashproof.explicit.fibre_beam.FibreBeam` and :class:`~crashproof.explicit.quadratic_beam.QuadraticBeam`, as Abaqus/Explicit has it by
default: a viscous axial stress on the rate of the axial strain, in beams with the bending moments that go with it. Shear and
torsion are not damped. The counterpart for shells is :mod:`crashproof.explicit.shell_viscosity`.

A block has it when its attribute ``b_lin`` is above zero when the solver is made; :func:`set_line_viscosity` sets it for a model, and the reader
of Abaqus decks sets it from ``*BULK VISCOSITY``. The default is 0: no viscosity.
"""
import math

import torch

__all__ = ['set_line_viscosity', 'viscous_constants', 'axial_ratio', 'product_factor']

#: length of the viscosity over the length of the point, at the two Gauss points of a quadratic beam: `2 / \sqrt 6`; measured on Abaqus 2021
QUADRATIC_LENGTH = 2. / math.sqrt(6.)


def set_line_viscosity(model, b1=0.06, blocks=None):
    r"""Switch the linear bulk viscosity of beams and trusses on or off

    Parameters
    ----------
    model : CrashModel
        Model, before the solver is made.
    b1 : float
        Coefficient `b_1`, dimensionless. Default 0.06, that of Abaqus/Explicit; 0 switches the viscosity off.
    blocks : sequence of blocks, optional
        The beam and truss blocks concerned. Default: all of the model.

    Returns
    -------
    int
        Number of blocks set.

    Raises
    ------
    ValueError
        For a negative or infinite coefficient, or a block in ``blocks`` that is no beam or truss.

    See Also
    --------
    viscous_constants : the equations.
    crashproof.explicit.shell_viscosity.set_shell_viscosity : the same for shells.

    Examples
    --------
    >>> from crashproof.explicit.line_viscosity import set_line_viscosity
    >>> set_line_viscosity(model, 0.06)                             # doctest: +SKIP
    """
    b1 = float(b1)
    if not 0. <= b1 < math.inf:
        raise ValueError('b1 must be a number >= 0, not %g' % b1)
    given = model.blocks if blocks is None else blocks
    lines = [b for b in given if hasattr(b, 'bv_line')]
    if blocks is not None and len(lines) < len(blocks):
        raise ValueError('set_line_viscosity: a block is not a Truss, Beam, FibreBeam or QuadraticBeam')
    for b in lines:
        b.b_lin = b1
    return len(lines)


def viscous_constants(block, section, factor=1.):
    r"""State and constants of the viscosity of a line block, at the end of its ``setup``

    Parameters
    ----------
    block : object
        A line block with its initial length ``L0``.
    section : sequence of float or (ne,) tensors
        Truss: ``(1,)``. Beams: `(A, I_{yy}, I_{zz}, A z_c, -A y_c, -A y_c z_c)`, inertias about the line of the nodes.
    factor : float
        Length of the viscosity over the length of the element or point, 1 except for quadratic beams.

    Notes
    -----
    Sets ``evd`` (ne,), the viscous energy; with ``b_lin > 0`` also ``_qbv`` (ne, 1 or 3), the viscous force (and moments) of the last increment,
    and ``_kbv``, the entries of ``section`` times `b_1 \sqrt{E \rho_0 L_0}`. Without viscosity the two are ``None``.

    **Law.** The viscous stress of a point is

    .. math::
        \sigma_v = b_1\, \rho\, c\, L\, \dot\varepsilon, \qquad c = \sqrt{E / \rho}, \qquad \rho = \rho_0 L_0 / L ,

    that is `b_1 \sqrt{E \rho_0 L_0 L}\, \dot\varepsilon`, with `L` the current length. A truss has the force `A \sigma_v`, `A` its current area. A beam has the axial
    force from the strain rate of its centroid, `\dot\varepsilon_0 + z_c \dot\kappa_y - y_c \dot\kappa_z`, and about the centroid a moment from each curvature rate alone, with the initial
    section. On the line of the nodes:

    .. math::
        \begin{pmatrix} N_v \\ M_{y,v} \\ M_{z,v} \end{pmatrix} = b_1 \sqrt{E \rho_0 L_0 L}
        \begin{pmatrix} A & A z_c & -A y_c \\ A z_c & I_{yy} & -A y_c z_c \\ -A y_c & -A y_c z_c & I_{zz} \end{pmatrix}
        \begin{pmatrix} \dot\varepsilon_0 \\ \dot\kappa_y \\ \dot\kappa_z \end{pmatrix}

    The Abaqus manuals (2021, Analysis Guide, *Explicit dynamic analysis*) document the form `b_1 \rho c L \dot\varepsilon`, the default 0.06, and that
    the linear part acts in all elements. They do not say what beams and trusses do with it. Measured on 138 single elements of Abaqus/Explicit 2021
    (``verif/crash/line_viscosity``): the speed is that of a bar for every `\nu`; there is no quadratic part; tension and compression are alike; bending
    is as if every point of the section had the stress of its own strain rate, but the product of inertia about the centroid has no part in it (an L bent about two axes,
    and a general section with `I_{12}`: ``tests/test_line_readers.py``); shear and torsion have nothing; a B32 has at both Gauss points `L / \sqrt 6`; with mass
    scaling the density is the scaled one.

    Different from Abaqus: the wave speed stays the elastic one in plastic flow, where Abaqus has less (0.33 to 0.45 of the power in two cases of a B31, 0.95 in two of a T3D2);
    PIPE31 has 0.72 to 1 of this value in Abaqus, less with a larger `\nu`, for which no rule was found.

    The work is booked in ``evd`` and, as in the shells, also in ``eint``, with the mean of the viscous forces of the start and the end of the
    increment, the rule of the elastic forces. The section forces ``F`` and ``M`` do not contain the viscosity.

    **Time step.** Viscosity in proportion to the stiffness (all but the product of inertia) damps a mode of the frequency `\omega` with the ratio `\xi = \tfrac12 b_1 \sqrt{\rho_0 L_0 L/E}\,
    \omega`; its limit is `2 (\sqrt{1 + \xi^2} - \xi)/\omega`. For the axial mode of a free element with half its mass at each end `\xi = b_1`, so the factor
    is `\sqrt{1 + b_1^2} - b_1`, as documented.

    In an offset section the highest mode mixes the strain and the curvatures, whatever mode is the highest without the offset, so the ratio is used for all modes. A
    product of inertia `I_{yz,c}` about the centroid is in the stiffness and not in the viscosity, which can then be above the proportional one. By the
    largest eigenvalues of the two, `\lambda_v \le (1 + |I_{yz,c}| / \max(I_{yy}, I_{zz}))\, \lambda`: :func:`product_factor`, times `\xi`.
    """
    f64 = dict(dtype=block.dtype, device=block.dev)
    block.evd = torch.zeros(block.ne, **f64)
    block._qbv = block._kbv = None
    if not block.b_lin > 0.:
        return
    k = block.b_lin * factor * torch.sqrt(block.E * block.rho * block.L0)
    block._kbv = torch.stack([k * s for s in section], 1).contiguous()
    block._qbv = torch.zeros(block.ne, 1 if len(section) == 1 else 3, **f64)


def axial_ratio(block, L, factor=1.):
    r"""Viscous over elastic axial stiffness, `b_1 \sqrt{\rho_0 L_0 L / E}`, unit of time; ``factor`` as in :func:`viscous_constants`. Mass
    scaling is not in it, as the time step of an element is that without it (the ratio `\xi` is the same with it)"""
    return block.b_lin * factor * torch.sqrt(block.rho / block.E * block.L0 * L)


def product_factor(section):
    r"""Bound of the largest eigenvalue of the viscous over that of the elastic section matrix, both in units of the axial one: 1 without a product of
    inertia about the centroid, at most 1.5"""
    return 1. + abs(section.Iyz - section.area * section.yc * section.zc) / max(section.Iyy, section.Izz)


def section_matrix(block, L):
    r"""Viscous forces ``(N, Vy, Vz, Mx, My, Mz)`` per unit rate of their deformations at the length ``L``, (ne, 6, 6)"""
    k, C = block._kbv * torch.sqrt(L)[:, None], torch.zeros(len(L), 6, 6, dtype=L.dtype, device=L.device)
    C[:, 0, 0], C[:, 4, 4], C[:, 5, 5] = k[:, 0], k[:, 1], k[:, 2]
    C[:, 0, 4] = C[:, 4, 0] = k[:, 3]
    C[:, 0, 5] = C[:, 5, 0] = k[:, 4]
    C[:, 4, 5] = C[:, 5, 4] = k[:, 5]
    return C


def section_forces(block, L, de, dk, on, dt):
    r"""Viscous forces ``N, My, Mz`` (ne, 3) of a beam block for the increments ``de`` (ne,) and ``dk`` (ne, 3); ``on`` (ne,) is 0 for removed
    elements. None in cycle 0 of an initial state (``dt`` below 1e-200)"""
    r = torch.sqrt(L) * on * (1. / dt if dt > 1e-200 else 0.)
    k, y, z = block._kbv, dk[:, 1], dk[:, 2]
    return torch.stack((k[:, 0] * de + k[:, 3] * y + k[:, 4] * z, k[:, 3] * de + k[:, 1] * y + k[:, 5] * z,
                        k[:, 4] * de + k[:, 5] * y + k[:, 2] * z), 1) * r[:, None]


def book(block, q, Lm, de, dk):
    r"""Take the viscous forces ``q`` of :func:`section_forces` as those of the increment and return their work (ne,), ``Lm`` the mean length"""
    p = 0.5 * (block._qbv + q)
    block._qbv = q
    return Lm * (p[:, 0] * de + p[:, 1] * dk[:, 1] + p[:, 2] * dk[:, 2])
