r"""
Bulk viscosity of shells (:mod:`crashproof.explicit.shell_viscosity`)
=====================================================================

Linear bulk viscosity of the shell blocks :class:`~crashproof.explicit.shell4.Shell4`, :class:`~crashproof.explicit.shell4.ShellQEPH`,
:class:`~crashproof.explicit.shell4fi.Shell4FI` and :class:`~crashproof.explicit.shell3.Shell3`, as Abaqus/Explicit has it by default: a viscous
membrane force on the rate of the area and a viscous moment on the rate of the mean curvature. It damps the vibration of the smallest
wave lengths of the mesh and hardly touches slow motion.

A block has it when its attribute ``b_lin`` is above zero when the solver is made; :func:`set_shell_viscosity` sets it for a model, and the
reader of Abaqus decks sets it from ``*BULK VISCOSITY`` and ``*SECTION CONTROLS``. The default is 0: no viscosity.

All blocks call the same functions: :func:`setup` at the end of their set-up, :func:`viscous_resultants` in ``forces``.
"""
import math

import numpy as np
import torch

from .composite import LayeredSection
from .section_shear import _section_matrix

__all__ = ['set_shell_viscosity', 'wave_modulus', 'viscous_lengths', 'viscous_resultants']

#: factor of the membrane length of the fully integrated shell (S4); measured on Abaqus 2021
S4_LENGTH = 0.98
#: factor of the part of the area strain rate that varies in the fully integrated shell (S4); measured on Abaqus 2021, rectangles
S4_VARIATION = 0.71


def set_shell_viscosity(model, b1=0.06, blocks=None):
    r"""Switch the linear bulk viscosity of shells on or off

    Parameters
    ----------
    model : CrashModel
        Model, before the solver is made.
    b1 : float
        Coefficient `b_1`, dimensionless. Default 0.06, that of Abaqus/Explicit; 0 switches the viscosity off.
    blocks : sequence of blocks, optional
        The shell blocks concerned. Default: all of the model.

    Returns
    -------
    int
        Number of blocks set.

    Raises
    ------
    ValueError
        For a negative or infinite coefficient, or a block in ``blocks`` that is not a shell of this kind.

    See Also
    --------
    viscous_resultants : the equations.

    Examples
    --------
    >>> from crashproof.explicit.shell_viscosity import set_shell_viscosity
    >>> set_shell_viscosity(model, 0.06)                            # doctest: +SKIP
    """
    b1 = float(b1)
    if not 0. <= b1 < math.inf:
        raise ValueError('b1 must be a number >= 0, not %g' % b1)
    given = model.blocks if blocks is None else blocks
    shells = [b for b in given if hasattr(b, 'bv_section')]
    if blocks is not None and len(shells) < len(blocks):
        raise ValueError('set_shell_viscosity: a block is not a Shell3, Shell4, ShellQEPH or Shell4FI')
    for b in shells:
        b.b_lin = b1
    return len(shells)


def wave_modulus(E, nu, plane=True):
    r"""Modulus of the wave speed of the viscosity, for an isotropic material

    Parameters
    ----------
    E, nu : float
        Young's modulus (unit of stress) and Poisson's ratio.
    plane : bool
        ``True`` (default): the modulus of the membrane part, and of the bending part of S4. ``False``: that of the bending part of the
        shells with one point in the plane (S4R, S3R).

    Returns
    -------
    float
        `M`, in the unit of ``E``; the wave speed is `c_d = \sqrt{M / \rho}`.

    Notes
    -----
    The Abaqus manuals give `c_d = \sqrt{(\hat\lambda + 2 \hat\mu)/\rho}` with effective Lame constants. Measured on single elements (2021,
    19 values of `\nu`): the bending of S4R and S3R has the constants of the solid, `M = E (1 - \nu)/((1 + \nu)(1 - 2 \nu))`; all else
    has those of plane stress, `M = E / (1 - \nu^2)`, up to `\nu = 0.4`, and above it that value times
    `(1 - \nu)(17 - 25 \nu)/(21 (1 - 2 \nu))`. This last factor is a fit: it meets the nine values measured above 0.4 to 1e-4 and is in no manual.
    """
    if not plane:
        return E * (1. - nu) / ((1. + nu) * (1. - 2. * nu))
    f = (1. - nu) * (17. - 25. * nu) / (21. * (1. - 2. * nu)) if nu > 0.4 else 1.
    return f * E / (1. - nu * nu)


def _moduli(block):
    r"""Moduli of the membrane and of the bending part of a block. A layered section has for both the mean of its two direct membrane
    moduli in its own axes, undamaged: for one unidirectional ply that is 1.4 % above the value measured on Abaqus"""
    m = block.material
    if isinstance(m, LayeredSection):
        try:
            C = _section_matrix(m, 5. / 6.)
            return (0.5 * float(C[0, 0] + C[1, 1]),) * 2
        except (ValueError, np.linalg.LinAlgError):                    # plies without elastic constants
            pass
    E, nu = float(m.E), float(m.nu)
    return wave_modulus(E, nu), wave_modulus(E, nu, plane=block.bv_section == 4)


def setup(block):
    r"""State and constants of the viscosity of a shell block, at the end of its ``setup``

    Parameters
    ----------
    block : object
        A shell block with its initial area ``A0``.

    Notes
    -----
    Sets ``evd`` (ne,), the viscous energy; with ``b_lin > 0`` also ``_qbv`` (ne, 2 P), the viscous resultants of the last increment at the P
    points of the element, and ``_kbv`` (ne, 2), the constants `b_1 \ell \sqrt{M m}` and `b_1 (h_0^2 / 12) \sqrt{M_b m}` of
    :func:`viscous_resultants`, `m = \rho h_0 A_0` the mass of the element. Without viscosity the two are ``None``.
    """
    f64 = dict(dtype=block.dtype, device=block.dev)
    block.evd = torch.zeros(block.ne, **f64)
    block._qbv = block._kbv = None
    if not block.b_lin > 0.:
        return
    h0, P = torch.as_tensor(block.t0, **f64), block.bv_section
    M, Mb = _moduli(block)
    m = block.material.rho * h0 * block.A0.abs()
    block._qbv = torch.zeros(block.ne, 2 * P, **f64)
    block._kbv = block.b_lin * torch.stack(((S4_LENGTH if P == 4 else 1.) * (M * m).sqrt(), h0 * h0 / 12. * (Mb * m).sqrt()), 1)


def scale_mass(block, scale):
    r"""Take the mass factors of conventional mass scaling into the viscosity: as in Abaqus the density is the scaled one

    Parameters
    ----------
    block : object
        Any block after its ``setup``; one without this viscosity is left alone.
    scale : (ne,) tensor
        Mass factor of each element, 1 for none.
    """
    k = getattr(block, '_kbv', None)
    if k is not None:
        k *= scale.sqrt()[:, None]


def dt_factor(block):
    r"""Factor `\sqrt{1 + b_1^2} - b_1` of the time steps of a shell block, 1 without viscosity

    Parameters
    ----------
    block : object
        The shell block.

    Returns
    -------
    float
        The factor, at most 1.
    """
    return math.sqrt(1. + block.b_lin ** 2) - block.b_lin


def viscous_lengths(x, y, A):
    r"""Lengths of the membrane and of the bending part of the viscosity

    Parameters
    ----------
    x, y : (ne, 3) or (ne, 4) tensors
        Coordinates of the nodes in the plane of the element, unit of length.
    A : (ne,) tensor
        Area.

    Returns
    -------
    Lm, Lb : (ne,) tensors
        Lengths, in the unit of the coordinates.

    Notes
    -----
    Membrane: `L_e = A / \sqrt{\sum_I |\boldsymbol B_I|^2}`, `\boldsymbol B_I` the integral of the gradient of the shape function of node I
    (Abaqus 2021, Theory Guide, *Explicit dynamic analysis*, stability). For a quadrilateral `\sum |\boldsymbol B_I|^2 = (d_{13}^2 +
    d_{24}^2)/2` with the diagonals `d`; for a triangle it is a quarter of the sum of the squared sides, and the measured length is
    `2/\sqrt 3` times larger. Bending: the length for the scaling of the rotary inertia, `2 |\boldsymbol g_1 \times \boldsymbol g_2| /
    \max(|\boldsymbol g_1|, |\boldsymbol g_2|)` with the tangents at the centre, natural coordinates from -1 to 1 (Theory Guide,
    *Finite-strain shell element formulation*), and the shortest side of a triangle (6.14 edition of the same section).
    """
    sq = lambda i, j: (x[:, i] - x[:, j]) ** 2 + (y[:, i] - y[:, j]) ** 2
    A = A.abs()
    if x.shape[1] == 3:
        a, b, c = sq(1, 0), sq(2, 1), sq(0, 2)
        return A * (16. / 3. / (a + b + c)).sqrt(), torch.minimum(torch.minimum(a, b), c).sqrt()
    r = (x[:, 1] + x[:, 2] - x[:, 0] - x[:, 3]) ** 2 + (y[:, 1] + y[:, 2] - y[:, 0] - y[:, 3]) ** 2
    s = (x[:, 2] + x[:, 3] - x[:, 0] - x[:, 1]) ** 2 + (y[:, 2] + y[:, 3] - y[:, 0] - y[:, 1]) ** 2
    return A * (2. / (sq(2, 0) + sq(3, 1))).sqrt(), 2. * A / torch.maximum(r, s).sqrt()


def viscous_resultants(block, x, y, A, de, dk, dt, j=None):
    r"""Viscous membrane force and moment of the increment; books their work

    Parameters
    ----------
    block : object
        A shell block with ``b_lin > 0``, its thickness and removal factor updated.
    x, y : (ne, 3) or (ne, 4) tensors
        Coordinates of the nodes in the plane of the element at the end of the increment.
    A : (ne,) tensor
        Area.
    de, dk : (ne, 3) or (ne, 4, 3) tensors
        Increments of the membrane strains and of the curvatures, ``[11, 22, 12]``, at the point or the four Gauss points.
    dt : float
        Time increment, in the time unit of the model.
    j : (ne, 4) tensor, optional
        Areas of the four Gauss points; not for one point.

    Returns
    -------
    n, m : (ne,) or (ne, 4) tensors
        To be added to both direct membrane forces (force per length) and to both direct moments (moment per length).

    Notes
    -----
    .. math::
        n = b_1\, \rho c_d L_e\, h\, (\dot\varepsilon_{11} + \dot\varepsilon_{22}), \qquad
        m = b_1\, \frac{h_0^2}{12}\, \rho c_b L\, h\, (\dot\kappa_{11} + \dot\kappa_{22}), \qquad
        c_d = \sqrt{M/\rho},\quad c_b = \sqrt{M_b/\rho},

    with the current density `\rho`, thickness `h`, lengths `L_e`, `L` (:func:`viscous_lengths`), the initial thickness `h_0` and the
    moduli of :func:`wave_modulus`. The form is that of the Abaqus manuals (2021, Theory Guide, *Explicit dynamic analysis*, bulk viscosity and
    rotational bulk viscosity for shell elements); there is no quadratic term in shells. As the mass `m_e = \rho h A` of the element is constant,
    `\rho c_d h = \sqrt{M m_e h / A}`, which is what is evaluated.

    Not in the manuals, but measured on single elements of Abaqus 2021 (``verif/crash/shell_viscosity``): S4 evaluates both at each of its four
    Gauss points, with 0.98 times the length `L_e`. The part of the area strain rate that varies in the element, that of in-plane bending, comes
    with the factor 0.71, once in the rate and once in the force, here `n_g \propto \bar e + 0.71^2 (e_g - \bar e)`. The factor holds for
    rectangles; in a parallelogram with an angle of 53 degrees it was 0.43. It is no
    constant of the viscosity: the direct strains of S4 are enhanced, their sum has the factor `(1 - 0.29)\rho`, 0.71 and 0.426 for these two
    shapes. With ``kinematics='s4'`` the strains have it already and nothing is added here.

    Different from Abaqus: the wave speed is the elastic one. Abaqus takes effective moduli of the increment, which lowers `c_d` to 0.76 of it
    where the whole section flows plastically.

    The work is booked in ``evd`` and, as in the solid blocks, also in ``eint``, with the mean of the resultants of the start and the end of
    the increment: the rule of the elastic forces, so the energy balance of the central differences keeps it. The resultants ``Nres``,
    ``Mres`` do not contain the viscosity, as the section forces of Abaqus do not.
    """
    h, off = block.thk, block.off * block.active
    Lm, Lb = viscous_lengths(x, y, A)
    r = (h / A.abs()).sqrt() * off
    dt = torch.as_tensor(dt, dtype=h.dtype, device=h.device)             # double: cycle 0 of the solver has the increment 1e-300
    r = torch.where(dt > 0., r / dt, torch.zeros_like(r))
    cn, cm = block._kbv[:, 0] * r * Lm, block._kbv[:, 1] * r * Lb
    on = block.active if j is None else block.active[:, None]                # nothing of a deleted element
    e, k = (de[..., 0] + de[..., 1]) * on, (dk[..., 0] + dk[..., 1]) * on
    if j is None:
        n, m = cn * e, cm * k
        q, w = torch.stack((n, m), 1), torch.stack((A * e, A * k), 1)
    else:
        mean = ((j * e).sum(1) / A)[:, None]
        v = 1. if getattr(block, 'kinematics', 'qbat') == 's4' else S4_VARIATION ** 2
        n, m = cn[:, None] * (mean + v * (e - mean)), cm[:, None] * k
        q, w = torch.cat((n, m), 1), torch.cat((j * e, j * k), 1)
    work = (0.5 * (block._qbv + q) * w).sum(1)
    block._qbv = q
    block.evd = block.evd + work
    block.eint = block.eint + work
    return n, m
