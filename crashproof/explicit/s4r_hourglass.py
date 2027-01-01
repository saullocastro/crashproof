r"""
Hourglass control of S4R of Abaqus/Explicit (:mod:`crashproof.explicit.s4r_hourglass`)
======================================================================================

The stabilisation that :class:`~crashproof.explicit.shell4.Shell4` has with ``hourglass='abaqus'``, which the reader of Abaqus decks takes for S4R:
elastic transverse shear that varies over the element, and two hourglass patterns (in the plane, and of the rotations) against a stiffness that
relaxes. For warped elements it needs ``ishell=4``. :class:`Shell4` calls :func:`setup` at the end of its set-up, :func:`centre_shear` for the shear strains and :func:`hourglass` for the forces; the compiled
kernel has the same in ``csrc/fex_shell_hg.h``.
"""
import math

import torch

from .composite import LayeredSection

__all__ = ['setup', 'flow_factor', 'side_shear', 'centre_shear', 'shear_forces', 'hourglass', 'hourglass_modulus']

#: stiffness of the patterns in the plane and of the rotations, of the butterfly, and of the crop circle over that of the butterfly
CONTROL, BUTTERFLY, CROP = 0.0125, 1. / 12., 0.001
#: share of the stiffness that stays, share that relaxes, and what an increment leaves of it
STAYS, RELAXES, DECAY = 0.1001, 0.9, math.exp(-1. / 500.)
#: smallest factor of the moduli in plastic flow, and the strain increment below which a point counts as elastic
FLOOR, STILL = 0.1, 1e-12
#: nodes of the sides along xi (1-2, 4-3) and along eta (2-3, 1-4)
SIDES = ((0, 1), (3, 2), (1, 2), (0, 3))
_I, _J = [list(k) for k in zip(*SIDES)]
_CIRCLE = (-1., 1., -1., 1.)


def hourglass_modulus(material):
    r"""Shear modulus of the hourglass control, a mean through the thickness

    Parameters
    ----------
    material : object
        Material of the section: with ``E`` and ``nu``, or a :class:`~crashproof.explicit.composite.LayeredSection`.

    Returns
    -------
    float
        `\bar G`, in the unit of ``E``.

    Notes
    -----
    The shear modulus of an isotropic material. A lamina has `\tfrac14 (Q_{11} + Q_{22} - 2 Q_{12})` in its own axes, whatever its angle, and a section of plies
    the mean over the thickness. Measured (six sections of Abaqus/Explicit 2021, five digits); the manual has another formula, for general shell
    sections. Undamaged moduli.
    """
    iso = lambda m: m.E / (2. * (1. + m.nu))
    if not isinstance(material, LayeredSection):
        return iso(material)
    out = 0.
    for m, sl in material._groups:
        w = float(sum(float(x) for x in torch.as_tensor(material.wN).reshape(-1)[sl]))
        if hasattr(m, 'E1'):
            n21 = m.nu12 * m.E2 / m.E1
            out += w * 0.25 * (m.E1 + m.E2 - 2. * m.nu12 * m.E2) / (1. - m.nu12 * n21)
        else:
            out += w * iso(m)
    return out


def _side_weights(xl, yl):
    r"""Weights (ne, 4) of the side shears in the butterfly strain: the unit vector that is normal to the crop circle and to every constant shear"""
    c = torch.tensor(_CIRCLE, dtype=xl.dtype, device=xl.device).expand(len(xl), 4)
    tx, ty = xl[:, _J] - xl[:, _I], yl[:, _J] - yl[:, _I]
    out = []
    for k in range(4):                                              # the 3 x 3 minors of the rows tx, ty, c
        p, q, r = [m for m in range(4) if m != k]
        d = tx[:, p] * (ty[:, q] * c[:, r] - ty[:, r] * c[:, q]) - tx[:, q] * (ty[:, p] * c[:, r] - ty[:, r] * c[:, p]) \
            + tx[:, r] * (ty[:, p] * c[:, q] - ty[:, q] * c[:, p])
        out.append(d if k % 2 == 0 else -d)
    w = torch.stack(out, 1)
    return w / w.norm(dim=1, keepdim=True).clamp_min(1e-300)


def setup(block):
    r"""Constants and state of the control, at the end of the ``setup`` of the block

    Parameters
    ----------
    block : Shell4
        The block, with its initial geometry and its section bound.

    Notes
    -----
    Sets ``_khg`` (ne, 7): `0.0125\,\bar G`, `\bar C/12` with the initial thickness, the square root of the slenderness factor of the start, the four
    weights of the sides; and ``hga`` (ne, 12), the forces: the part that stays of the two patterns in the plane and the two of the rotations, butterfly,
    crop circle, the part that relaxes of the first four; and `y` and `x` of :func:`flow_factor`, 1 at the start.
    """
    f64 = dict(dtype=block.dtype, device=block.dev)
    t, Gts = torch.as_tensor(block.t0, **f64), getattr(block.material, 'Gts', None)
    G = block.material.E / (2. * (1. + block.material.nu)) if Gts is None else 0.5 * (Gts[:, 0, 0] + Gts[:, 1, 1])
    k = torch.full_like(t, CONTROL * hourglass_modulus(block.material))
    f = 1. / (1. + 0.25e-4 * block.A0.abs() / (t * t))
    block._khg = torch.cat((torch.stack((k, block.kshear * G * t * BUTTERFLY, f.sqrt()), 1), _side_weights(block._xl0, block._yl0)), 1).contiguous()
    block.hga = torch.zeros(block.ne, 12, **f64)
    block.hga[:, 10:] = 1.


def flow_factor(block, sig0, deps):
    r"""Factor of the hourglass modulus while the material flows; updates the last two columns of ``hga``

    Parameters
    ----------
    block : Shell4
        The block, with the stresses of the end of the increment.
    sig0, deps : (ne, N, 3) tensors
        Stresses at the start of the increment and increments of the strains at the section points, element axes.

    Notes
    -----
    Effective shear modulus of the increment at a section point, over the elastic one, and its mean with the weights `w_k` of the section:

    .. math::
        m_k = \max\!\left(0.1,\; \frac{\Delta\boldsymbol\sigma_k : \Delta\boldsymbol e_k}{2 G\, \Delta\boldsymbol e_k : \Delta\boldsymbol e_k}\right), \qquad
        y \leftarrow \tfrac12 \Big(y + \sum_k w_k m_k\Big), \qquad x \leftarrow \max\!\big(y, \tfrac12 (x + y)\big)

    `\Delta\boldsymbol e` the deviator of the strain increment (the strain along the normal from plane stress and plastic flow without change of volume). Points that do not
    strain have 1. The effective modulus and its integral through the thickness are documented for the wave speed (Abaqus 2021, Analysis Guide, *Explicit dynamic analysis*,
    "Dilatational wave speed"; Theory Guide, *Explicit dynamic analysis*). That the hourglass control in the plane and of the rotations takes it, the limit 0.1 and
    the halving per increment, twice for a falling factor and once for a rising one, are observed: single elements with an hourglass motion during the flow, eleven slopes of hardening in shear, four other directions, bending with three
    to nine points, start and end of the flow (``verif/crash/shell_s4r/flow.py``). Shear and bending with hardening are within 3e-3 of the rule. Two cases are not met: bending without hardening
    has 0.27 for five points, not 0.25; and in a stretch with hardening the factor of Abaqus is higher by about the ratio of the thickness of the start to the current one (up to 0.034 after 4 % in both directions). A section of plies keeps the factor 1 (not measured with plies that flow), and the factor is not allowed above 1.
    """
    if isinstance(block.material, LayeredSection):
        return
    E, nu = block.material.E, block.material.nu
    ds = block.sig - sig0
    e33 = (1. - 2. * nu) / E * (ds[..., 0] + ds[..., 1]) - deps[..., 0] - deps[..., 1]
    mean = (deps[..., 0] + deps[..., 1] + e33) / 3.
    e1, e2, e3, g = deps[..., 0] - mean, deps[..., 1] - mean, e33 - mean, deps[..., 2]
    ee = e1 * e1 + e2 * e2 + e3 * e3 + 0.5 * g * g
    still = ee < STILL * STILL
    m = (ds[..., 0] * e1 + ds[..., 1] * e2 + ds[..., 2] * g) * (1. + nu) / (E * torch.where(still, torch.ones_like(ee), ee))
    m = torch.where(still, torch.ones_like(m), m.clamp(FLOOR, 1.))
    y0, x0 = block.hga[:, 10], block.hga[:, 11]
    y = 0.5 * (y0 + (block.wN[None, :] * m).sum(1))
    x = torch.maximum(y, 0.5 * (x0 + y))
    block.hga = torch.cat((block.hga[:, :10], torch.where(block.active, y, y0)[:, None], torch.where(block.active, x, x0)[:, None]), 1)


def side_shear(vz, wx, wy, xl, yl):
    r"""Covariant transverse shear rates at the middle of the four sides

    Parameters
    ----------
    vz, wx, wy : (ne, 4) tensors
        Velocity along the normal and angular velocities of the nodes, element axes.
    xl, yl : (ne, 4) tensors
        Coordinates of the nodes, element axes.

    Returns
    -------
    g, tx, ty : (ne, 4) tensors
        Shear rates times half the length of the side, and half the vectors of the sides; order ``SIDES``.

    Notes
    -----
    `g_k = \tfrac12 (v_{zJ} - v_{zI}) + \tfrac12 [t_x (\omega_{yI} + \omega_{yJ}) - t_y (\omega_{xI} + \omega_{xJ})]` for the side from node I to node J
    (Theory Guide, *Transverse shear treatment*).
    """
    tx, ty = 0.5 * (xl[:, _J] - xl[:, _I]), 0.5 * (yl[:, _J] - yl[:, _I])
    return 0.5 * (vz[:, _J] - vz[:, _I]) + 0.5 * (tx * (wy[:, _I] + wy[:, _J]) - ty * (wx[:, _I] + wx[:, _J])), tx, ty


def _nodal(f, tx, ty):
    r"""Transpose of :func:`side_shear`: nodal ``fz, mx, my`` of the forces ``f`` (ne, 4) on the side shears"""
    fz, mx, my, h = torch.zeros_like(f), torch.zeros_like(f), torch.zeros_like(f), 0.5 * f
    for k, (i, j) in enumerate(SIDES):
        fz[:, j] = fz[:, j] + h[:, k]
        fz[:, i] = fz[:, i] - h[:, k]
        for n in (i, j):
            my[:, n] = my[:, n] + h[:, k] * tx[:, k]
            mx[:, n] = mx[:, n] - h[:, k] * ty[:, k]
    return fz, mx, my


def _contravariant(tx, ty):
    r"""Half the contravariant base vectors at the centre, `G^\xi/2` and `G^\eta/2`, as four (ne,) tensors"""
    ax, ay, bx, by = [0.5 * (q[:, k] + q[:, k + 1]) for k in (0, 2) for q in (tx, ty)]
    d = 0.5 / (ax * by - ay * bx)
    return by * d, -bx * d, -ay * d, ax * d


def centre_shear(block, vz, wx, wy, xl, yl):
    r"""Transverse shear rates of the centre, ``(gxz, gyz)``, times the square root of the slenderness factor

    Parameters
    ----------
    block : Shell4
        The block.
    vz, wx, wy, xl, yl : (ne, 4) tensors
        As for :func:`side_shear`.

    Returns
    -------
    (ne,), (ne,) tensors

    Notes
    -----
    The mean of the two opposite sides in each direction, `\gamma = \tfrac12 [G^\xi (g_{12} + g_{43}) + G^\eta (g_{23} + g_{14})]`. The stiffness is that of the
    section times `f = 1/(1 + 0.25 \cdot 10^{-4} A/t^2)` (Elements Guide, *Shell section behavior*), here with the area and the thickness of the start. `\sqrt f` is put on the
    strains here and on the forces in :func:`shear_forces`, so stresses ``tau`` and resultants ``Qres`` are `1/\sqrt f` times those of Abaqus (0.1 % for A = 100 t^2).
    """
    g, tx, ty = side_shear(vz, wx, wy, xl, yl)
    ux, uy, wx_, wy_ = _contravariant(tx, ty)
    r, a, b = block._khg[:, 2], g[:, 0] + g[:, 1], g[:, 2] + g[:, 3]
    return r * (ux * a + wx_ * b), r * (uy * a + wy_ * b)


def shear_forces(block, Q, A, xl, yl):
    r"""Nodal ``fz, mx, my`` (ne, 4) of the transverse shear resultants ``Q`` (ne, 2): the transpose of :func:`centre_shear` times the area ``A``"""
    tx, ty = 0.5 * (xl[:, _J] - xl[:, _I]), 0.5 * (yl[:, _J] - yl[:, _I])
    ux, uy, wx_, wy_ = _contravariant(tx, ty)
    s = A * block._khg[:, 2]
    a, b = s * (ux * Q[:, 0] + uy * Q[:, 1]), s * (wx_ * Q[:, 0] + wy_ * Q[:, 1])
    return _nodal(torch.stack((a, a, b, b), 1), tx, ty)


def hourglass(block, vx, vy, vz, wx, wy, xl, yl, bx, by, A, dt):
    r"""Nodal forces and moments of the hourglass control, and its work in the increment

    Parameters
    ----------
    block : Shell4
        The block; its thickness and removal factor are those of the end of the increment, ``hga`` is updated.
    vx, vy, vz, wx, wy : (ne, 4) tensors
        Velocities and angular velocities of the nodes, element axes.
    xl, yl, bx, by : (ne, 4) tensors
        Coordinates of the nodes and derivatives of the shape functions at the centre, element axes.
    A : (ne,) tensor
        Area.
    dt : float
        Increment.

    Returns
    -------
    fx, fy, fz, mx, my : (ne, 4) tensors
    e : (ne,) tensor
        Work of the forces, the mean of both ends of the increment times the motion.

    Notes
    -----
    With `\gamma_I` the hourglass vector of Flanagan and Belytschko (Notes of :class:`~crashproof.explicit.shell4.Shell4`), `s = A \sum_I (b_{xI}^2 + b_{yI}^2)` on the
    current geometry and the current thickness `t`, and `x` the factor of :func:`flow_factor`:

    .. math::
        \dot q_\alpha = \boldsymbol\gamma \cdot \boldsymbol v_\alpha, \quad K_m = 0.0125\,x\,\bar G\,t\,s; \qquad
        \dot r_\alpha = \boldsymbol\gamma \cdot \boldsymbol\omega_\alpha, \quad K_r = t^2 K_m,

        Q(t) = \int_0^t K\,\Big[0.1001 + 0.9\,e^{-(n(t) - n(t'))/500}\Big]\,\dot q\,dt',

    `n` the number of the increment. That the control is such an integral is documented (Abaqus 2021, Elements Guide, *Section controls*, integral viscoelastic approach, the default of S4R);
    the kernel, its decay with the **number of increments** and not with the time, and the two stiffnesses are observed: single elements, forces within 2e-7 of the
    law over 1,000 to 4,000 increments, with two lengths of the increment and two of the step; the same for other moduli, densities, sizes, thicknesses and shapes. The
    factor 0.0125 is a quarter of the 0.05 in the Theory Guide (*In-plane displacement hourglass control*), whose hourglass vector is scaled otherwise. Plastic flow acts through `x` only, and not on the shear below. ``HOURGLASS=STIFFNESS`` of Abaqus has the kernel 1, ``ENHANCED`` other stiffnesses; neither is here.

    Transverse shear (Theory Guide, *Transverse shear treatment*, "One point integration plus stabilization"): with the side shears `g` of :func:`side_shear`

    .. math::
        \gamma_{bf} = \sum_k c_k g_k, \quad \gamma_{cc} = -g_{12} + g_{43} - g_{23} + g_{14}, \quad
        U = \tfrac12\,\frac{\bar C f}{12}\,2 s\,(\gamma_{bf}^2 + 0.001\,\gamma_{cc}^2)

    `\bar C` the mean direct shear stiffness of the section with the initial thickness, `f` the slenderness factor of the current geometry. It is elastic and no hourglass option of
    Abaqus changes it. The manual gives the weights `c` for rectangles, `\pm\tfrac12`, and says that they are constants of the reference geometry; the unit vector
    normal to the crop circle and to all constant shears gives the forces of eleven shapes to 1e-6, the scale `2 s` too. Left out: two more constants
    (`c_\xi, c_\eta` of the manual), which mix the crop circle into the shear of the centre of elements that are no parallelograms. Their rule was not found;
    the natural frequencies of single elements change by less than 1 % for usual distorted shapes, by 4 % for the worst.

    Nothing of this acts in a triangle (two nodes in one).

    References
    ----------
    - Flanagan, D. P. and Belytschko, T., A uniform strain hexahedron and quadrilateral with orthogonal hourglass control, International Journal for
      Numerical Methods in Engineering, 17(5), 679-706, 1981. https://doi.org/10.1002/nme.1620170504
    - Dassault Systemes, Abaqus 2021 Theory Guide, "Finite-strain shell element formulation"; Abaqus 2021 Elements Guide, "Section controls".
    """
    Gm = block.Gam[None, :]
    gam = Gm - (Gm * xl).sum(1, keepdim=True) * bx - (Gm * yl).sum(1, keepdim=True) * by
    on, t, k = (block.active & ~block.tri).to(block.dtype) * block.off, block.thk, block._khg
    g, tx, ty = side_shear(vz, wx, wy, xl, yl)
    circle = -g[:, 0] + g[:, 1] - g[:, 2] + g[:, 3]
    d = torch.stack(((gam * vx).sum(1), (gam * vy).sum(1), (gam * wx).sum(1), (gam * wy).sum(1), (k[:, 3:] * g).sum(1), circle), 1) * (on * dt)[:, None]
    s = A * (bx * bx + by * by).sum(1)
    km = block.hga[:, 11] * k[:, 0] * t * s
    kr = km * t * t
    ks = 2. * s * k[:, 1] / (1. + 0.25e-4 * A / (t * t))
    K = torch.stack((km, km, kr, kr), 1)
    old = block.hga
    stay, relax = old[:, :4] + STAYS * K * d[:, :4], DECAY * old[:, 6:10] + RELAXES * K * d[:, :4]
    shear = old[:, 4:6] + torch.stack((ks, CROP * ks), 1) * d[:, 4:]
    F0, F = torch.cat((old[:, :4] + old[:, 6:10], old[:, 4:6]), 1), torch.cat((stay + relax, shear), 1)
    block.hga = torch.cat((stay, shear, relax, old[:, 10:]), 1)
    e = (0.5 * (F0 + F) * d).sum(1)
    F = F * on[:, None]
    fz, mx, my = _nodal(F[:, 4:5] * k[:, 3:] + F[:, 5:6] * torch.tensor(_CIRCLE, dtype=F.dtype, device=F.device), tx, ty)
    return F[:, 0:1] * gam, F[:, 1:2] * gam, fz, mx + F[:, 2:3] * gam, my + F[:, 3:4] * gam, e
