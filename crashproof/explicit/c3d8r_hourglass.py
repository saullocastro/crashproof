r"""
Hourglass control of C3D8R of Abaqus/Explicit (:mod:`crashproof.explicit.c3d8r_hourglass`)
===========================================================================================

The controls that :class:`~crashproof.explicit.hex8r.Hex8R` has with ``hourglass='abaqus'``
(``RELAX STIFFNESS``, the default of C3D8R), ``'abaqus_stiffness'`` (``STIFFNESS``) and
``'enhanced'`` (``ENHANCED``), which the reader of Abaqus decks takes. :class:`Hex8R` calls the
functions of this module; the compiled kernel has the same in ``csrc/fex_hex_hg.h``. The flow
factor and the limit of the work also serve :class:`~crashproof.explicit.c3d10m.C3D10M`.
"""
import math

import torch

from .plane_stress import JohnsonCookHardening

__all__ = ['KINDS', 'trilinear', 'enhanced_stiffness', 'effective_modulus', 'flow_factor', 'hardening_factor', 'positive_work']

#: the values of ``hourglass`` that this module serves
KINDS = ('abaqus', 'abaqus_stiffness', 'enhanced')
#: stiffness of a pattern over `G V \sum_I |\nabla N_I|^2`
CONTROL = 1. / 120.
#: share of the stiffness that stays, and what an increment leaves of the rest
STAYS, DECAY = 0.1, math.exp(-1. / 1000.)
#: smallest factor of the stiffness while the material flows, and the strain increment below which a point counts as elastic
FLOOR, STILL = 0.1, 1e-12
#: the same for ``'enhanced'``, and the slope of a tabulated hardening over `E` from which on a point keeps its factor when it does not flow
FLOOR_ENHANCED, KEEPS = 0.02, 0.0043
#: round-off of the hourglass energy, over G V
NOISE = 1e-26


def trilinear(a, nu):
    r"""Stiffness factor (ne, 3) of the trilinear patterns

    Parameters
    ----------
    a : (ne, 3) tensor
        Half-edges.
    nu : float or (ne,) tensor
        Poisson's ratio.

    Returns
    -------
    (ne, 3) tensor
        `1/f_i`: the strain energy is that of the direct strain alone times this factor.

    Notes
    -----
    With `B = (a_i/a_j)^2`, `C = (a_i/a_k)^2`, `\kappa = \nu/(1 - \nu)`

    .. math::
        f_i = \frac{(1 + \nu)(1 - 2\nu)}{1 - \nu} + \frac{(1 - \nu^2)\,(1 + \kappa (B + C))^2}{B^2 + C^2 + 2\nu BC},

    the smallest complementary energy `1 + p^2 + r^2 + 2\nu(p + r) - 2\nu pr` of three direct stresses `1, -p, -r` with `pB + rC = 1`. Found from 41 boxes and Poisson's ratios in
    Abaqus/Explicit 2021, all met to six digits.
    """
    s = a * a
    k, out = nu / (1. - nu), []
    for i in range(3):
        B, C = s[:, i] / s[:, (i + 1) % 3], s[:, i] / s[:, (i + 2) % 3]
        out.append(1. / ((1. + nu) * (1. - 2. * nu) / (1. - nu) + (1. - nu * nu) * (1. + k * (B + C)) ** 2 / (B * B + C * C + 2. * nu * B * C)))
    return torch.stack(out, 1)


def enhanced_stiffness(material, factor, a, V, q):
    r"""Increments of the generalised forces of ``'enhanced'``

    Parameters
    ----------
    material : object
        With ``G`` and ``nu``.
    factor : (ne,) tensor or float
        `\varphi`, :func:`hardening_factor` and at least 0.02.
    a : (ne, 3) tensor
        Half-edges `a_j = |\boldsymbol g_j|`, `\boldsymbol g_j` the natural axes at the centre.
    V : (ne,) tensor
        Volumes.
    q : (ne, 3, 4) tensor
        Increments of the hourglass displacements `\boldsymbol\gamma_\alpha\cdot\Delta\boldsymbol u`, components along `\boldsymbol g_j/a_j`.

    Returns
    -------
    (ne, 3, 4) tensor
        Forces on the patterns.

    Notes
    -----
    The matrix of ``'physical'`` (:class:`~crashproof.explicit.hex8r.Hex8R`) with the shear modulus `\varphi G`, the bulk modulus of the material, so that
    `\nu^* = (3K - 2\varphi G)/(6K + 2\varphi G)`, the current half-edges, and :func:`trilinear` in the trilinear patterns.
    """
    G, nu = material.G, material.nu
    K3 = 2. * G * (1. + nu) / (1. - 2. * nu)                                      # 3 K
    Gs = factor * G if torch.is_tensor(factor) else torch.full_like(a[:, 0], factor * G)
    n = (K3 - 2. * Gs) / (2. * K3 + 2. * Gs)
    n1, n2, tri = 2. / (1. - n), 2. * n / (1. - n), trilinear(a, n)
    p = V * Gs / 192.                                                             # V/3, and 1/8 for the displacement and for the force
    h = p[:, None, None] / (a[:, :, None] * a[:, None, :])
    out = torch.zeros_like(q)
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        out[:, i, i] = (h[:, j, j] + h[:, k, k]) * q[:, i, i] + h[:, i, j] * q[:, j, j] + h[:, i, k] * q[:, k, k]
        for m in (j, k):
            out[:, i, m] = n1 * h[:, i, i] * q[:, i, m] + n2 * h[:, i, m] * q[:, m, i]
        out[:, i, 3] = 2. / 3. * (1. + n) * h[:, i, i] * tri[:, i] * q[:, i, 3]
    return out


def effective_modulus(G, deps, ds):
    r"""Effective shear modulus of an increment over the elastic one

    Parameters
    ----------
    G : float
        Elastic shear modulus.
    deps, ds : (ne, 6) tensors
        Increments of the strain (engineering shear) and of the stress.

    Returns
    -------
    (ne,) tensor
        `m = \Delta\boldsymbol\sigma:\Delta\boldsymbol e/(2G\,\Delta\boldsymbol e:\Delta\boldsymbol e)`, `\Delta\boldsymbol e` the deviator of the strain increment; 1 for a point that stands still.
    """
    e = torch.cat((deps[:, :3] - deps[:, :3].mean(1, keepdim=True), .5 * deps[:, 3:]), 1)
    w = torch.tensor([1., 1., 1., 2., 2., 2.], dtype=e.dtype, device=e.device)
    ee = (e * e * w).sum(1)
    still = ee < STILL * STILL
    return torch.where(still, torch.ones_like(ee), (ds * e * w).sum(1) / (2. * G * torch.where(still, torch.ones_like(ee), ee)))


def flow_factor(m, x):
    r"""Factor of the stiffness of ``'abaqus'`` and ``'abaqus_stiffness'``

    Parameters
    ----------
    m : (ne,) tensor
        :func:`effective_modulus`.
    x : (ne,) tensor
        Factor of the increment before, 1 at the start.

    Returns
    -------
    (ne,) tensor
        The factor, kept for the next increment.

    Notes
    -----
    `x \leftarrow \max(m, (x + m)/2)` with `m` between 0.1 and 1: it falls by halves and rises at once. Close to the rule of S4R
    (:func:`crashproof.explicit.s4r_hourglass.flow_factor`), whose factor rises by halves too. Observed (Abaqus/Explicit 2021).
    """
    m = m.clamp(FLOOR, 1.)
    return torch.maximum(m, .5 * (x + m))


def hardening_factor(material, sv, m, x):
    r"""Factor of the stiffness of ``'enhanced'``

    Parameters
    ----------
    material : object
        Material.
    sv : (ne, nsv) tensor
        State variables at the end of the increment.
    m, x : (ne,) tensors
        :func:`effective_modulus`, and the factor of the increment before (1 at the start).

    Returns
    -------
    (ne,) tensor
        The factor before its lower limit 0.02, kept for the next increment.

    Notes
    -----
    With the slope `H` of the yield stress over the plastic strain and the share `f` of the increment in which the point flows,

    .. math::
        \bar m = 1 - f\Big(1 - \frac HE\Big), \quad f = \frac{(1 - m)(3G + H)}{3G}, \qquad x \leftarrow \begin{cases}\tfrac12(x + \bar m) & \bar m < x\\ 0.1 x + 0.9 \bar m & \bar m \ge x\end{cases}

    In steady flow the factor is `H/E`, which may be above 1. With a tabulated hardening of `H/E` above 0.0043 (between 0.0040 and 0.0045) `f = 1` from the first yield on, also while
    the point unloads or stands still. Observed (Abaqus/Explicit 2021): 24 slopes and pairs of slopes, Johnson-Cook hardening up to a plastic strain of 0.6, with and without rate
    and damage; the elastic factor of a damaged point (`1 - D` in Abaqus) is not followed. Another material, which was not measured, has `f = 1 - m`, `H = 0`.
    """
    base = getattr(material, 'base', material)
    if not hasattr(base, 'h'):
        r, f = torch.zeros_like(m), 1. - m
    else:
        q = base.h.rate_factor(sv[:, 1])
        if getattr(base, 'thermal', None) is not None:
            q = q * base.h.thermal_factor(sv[:, 4])
        H = base.h.flow(sv[:, 0], q)[1]
        r, f = H / base.E, (1. - m) * (1. + H / (3. * base.G))
    f = f.clamp(0., 1.)
    if hasattr(base, 'h') and not isinstance(base.h, JohnsonCookHardening):
        f = torch.where((sv[:, 0] > 0.) & (r >= KEEPS), torch.ones_like(f), f)
    mb = 1. - f * (1. - r)
    return torch.where(mb < x, .5 * (x + mb), .1 * x + .9 * mb)


def positive_work(Q0, Q1, p, W, floor):
    r"""Hourglass forces whose work does not become negative

    Parameters
    ----------
    Q0, Q1 : (ne, 3, 4) tensors
        Forces at the start and, by the stiffness, at the end of the increment.
    p : (ne, 3, 4) tensor
        Increments of the conjugate hourglass displacements.
    W : (ne, 3, 4) tensor
        Work of each force up to the start of the increment.
    floor : (ne,) tensor
        Energy below which nothing is done (round-off), `10^{-26} G V`.

    Returns
    -------
    Q, W : (ne, 3, 4) tensors
        Forces and their work at the end of the increment.

    Notes
    -----
    The stiffness falls when the element flows, so a force built up by the elastic element would give back more work than it took. Where `W + (Q_0 + Q_1) p/2 < 0`, the force
    is set such that the work is zero, `Q = -Q_0 - 2 W/p`; if the displacement goes on, the force of the next increment has the other sign and resists.

    Observed (Abaqus/Explicit 2021), for each of the twelve forces on its own.
    """
    W1 = W + .5 * (Q0 + Q1) * p
    off = W1 < -floor[:, None, None]
    Q = torch.where(off, -Q0 - 2. * W / torch.where(off, p, torch.ones_like(p)), Q1)
    return Q, torch.where(off, torch.zeros_like(W1), W1)
