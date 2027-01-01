r"""
Closer bound of the element time step (:mod:`crashproof.explicit.step_bound`)
=============================================================================

The time steps of the solid blocks come from simple bounds of the largest element frequency, and that of a layered shell from the moduli of its plies
without their angles. With ``dt_bound = 'element'`` a block takes the frequency of its own element, exactly or from a bound a few percent
above it, with the bulk viscosity and the hourglass control on top. The increments get longer: by 1.2 for tetrahedra ``Tet4`` and by 1.6 to 2 for ``Tet10M``.
:func:`set_step_bound` switches it on for a model. The default is ``'standard'``, and for ``Tet10M`` ``'auto'``: the closer bound wherever it is one (:func:`settle_bounds`).
"""
import math
import warnings

import torch

from .c3d8r_hourglass import CONTROL

__all__ = ['set_step_bound', 'settle_bounds', 'why_no_bound', 'one_point', 'trace_norm', 'step', 'point_solid', 'hexahedron', 'laminate_factor']


def why_no_bound(block):
    r"""Why a block keeps its standard time step, or ``None``

    Parameters
    ----------
    block : object
        Block of a model.

    Returns
    -------
    str or None
        The reason; ``None`` if the block can take ``dt_bound = 'element'``.

    Notes
    -----
    The bounds need isotropic elastic constants that plastic flow and damage only lower: :class:`~crashproof.explicit.hex8r.ElasticSolid` and
    :class:`~crashproof.explicit.solid_materials.J2JohnsonCookSolid`, also inside a failure model. Shells need a layered section with elastic constants.
    :class:`~crashproof.explicit.shell4.ShellQEPH` is left out: the physical hourglass stiffness and its damping are not in :func:`laminate_factor`, and with them the
    frequency of a square quasi-isotropic element is 4 % and its critical step 10 % off, on the unsafe side.
    """
    from .composite import LayeredSection
    from .failure import FailureMaterial
    from .hex8r import ElasticSolid, Hex8R
    from .shell4 import ShellQEPH
    from .solid_materials import J2JohnsonCookSolid
    from .tetpenta import _PointSolid
    m = block.material if hasattr(block, 'material') else None
    if hasattr(block, 'bv_section'):
        if not isinstance(m, LayeredSection):
            return 'shell with one material'
        return 'section: ShellQEPH, whose hourglass stiffness is not in the bound' if isinstance(block, ShellQEPH) else None
    if not isinstance(block, (Hex8R, _PointSolid)):
        return 'no closer bound for this kind of block'
    m = m.material if isinstance(m, FailureMaterial) else m
    return None if type(m) in (ElasticSolid, J2JohnsonCookSolid) else 'material %s' % type(m).__name__


def set_step_bound(model, bound='element', blocks=None):
    r"""Choose the bound of the element time steps of a model

    Parameters
    ----------
    model : CrashModel
        Model, before the solver is made.
    bound : {'element', 'standard'}
        ``'element'``: from the largest frequency of each element (see the module); ``'standard'``: the steps described at the blocks.
    blocks : sequence of blocks, optional
        The blocks concerned. Default: all those that can take it (:func:`why_no_bound`); the others keep the standard step.

    Returns
    -------
    int
        Number of blocks set.

    Raises
    ------
    ValueError
        For another ``bound``, or a block in ``blocks`` that cannot take it.

    See Also
    --------
    step : the condition of stability.

    Notes
    -----
    The step of an increment is the smallest one of the model, so one block with a standard step can take the gain away; a
    warning names the solid blocks and layered shells that keep it. With the option, the solver adds the stiffness of the contacts to that of the elements (:func:`step`).

    Examples
    --------
    >>> from crashproof.explicit.step_bound import set_step_bound
    >>> set_step_bound(model)                                       # doctest: +SKIP
    """
    if bound not in ('element', 'standard'):
        raise ValueError("bound must be 'element' or 'standard', not %r" % (bound,))
    n = 0
    for i, b in enumerate(model.blocks if blocks is None else blocks):
        why = why_no_bound(b) if bound == 'element' else None
        if why and blocks is not None:
            raise ValueError('set_step_bound: block %d (%s): %s' % (i, type(b).__name__, why))
        if why:
            if why.startswith(('material', 'section')):
                warnings.warn('set_step_bound: block %d (%s) keeps the standard time step: %s' % (i, type(b).__name__, why), stacklevel=2)
            continue
        b.dt_bound, b._dt_auto = bound, None
        n += 1
    return n


def settle_bounds(model):
    r"""Decide which blocks with ``dt_bound = 'auto'``, the default of ``Tet10M``, take the closer bound

    Called by the solvers before they set their blocks up. A choice of the user (:func:`set_step_bound`) is left alone.

    Parameters
    ----------
    model : CrashModel
        Model; its blocks with ``'auto'`` get ``dt_bound = 'element'`` or ``'standard'``.

    Notes
    -----
    ``'element'`` is a bound of the mesh if every stiffness of the model is in it or added to it. The standard step of ``Tet10M`` is up to half the critical one, which covers what
    is missing; so it stays with

    - a material without a closer bound (:func:`why_no_bound`);
    - the nodal time step or selective mass scaling, which take the stiffness of the elements from their standard steps;
    - blocks other than solids, shells, beams and trusses: cohesive elements, springs and fasteners put their stiffness on nodes whose mass the tetrahedra
      need themselves, and the solver takes the smaller one of the two steps;
    - ties by penalty, whose springs are in no step.

    The contacts add their stiffness to that of the elements (:func:`step`).
    """
    from .beam import Beam
    from .hex8r import Hex8R
    from .increment_penalty import IncrementPenalty
    from .tetpenta import _PointSolid
    from .tied_rupture import TiedType2Rupture
    from .truss import Truss
    from .tshell import TShell8
    if getattr(model, 'designs', None) is not None:             # a batch: each design has chosen, and equal choices were joined
        return
    auto = [b for b in model.blocks if getattr(b, 'dt_bound', None) == 'auto' or getattr(b, '_dt_auto', None) == getattr(b, 'dt_bound', 0)]
    if not auto:
        return
    ok = not getattr(model, 'dt_nodal', None) and model.ams is None
    ok = ok and all(hasattr(b, 'bv_section') or isinstance(b, (Hex8R, _PointSolid, TShell8, Beam, Truss)) or not hasattr(b, 'stable_dt') for b in model.blocks)
    ok = ok and not any(isinstance(h, (IncrementPenalty, TiedType2Rupture)) for h in list(model.rigid) + list(model.contacts))
    for b in auto:
        b.dt_bound = b._dt_auto = 'element' if ok and why_no_bound(b) is None else 'standard'


def one_point(G, lam, mu, iterations=4):
    r"""Largest eigenvalue of `(\lambda \boldsymbol 1\boldsymbol 1^T + 2 \mu \boldsymbol I)\,\mathrm{diag}(g_1, g_2, g_3)`

    Parameters
    ----------
    G : (ne, 3, 3) tensor
        Symmetric positive semi-definite matrices with the eigenvalues `g_i`.
    lam, mu : float or (ne,) tensor
        Lame constants, `\lambda \ge 0`.
    iterations : int
        Newton steps. Default 4: at most 0.2 % above the eigenvalue in the tests, where eigenvalues nearly meet.

    Returns
    -------
    (ne,) tensor
        The eigenvalue, from above.

    Notes
    -----
    An element with one point, volume `V`, gradient vectors `\boldsymbol b_I = V \nabla N_I` and nodal masses `m_I` has the stiffness `\boldsymbol K =
    \boldsymbol{\mathcal B}^T \boldsymbol C \boldsymbol{\mathcal B} / V`. The non-zero eigenvalues of `\boldsymbol M^{-1}\boldsymbol K` are those of `\boldsymbol C
    \boldsymbol{\mathcal B}\boldsymbol M^{-1}\boldsymbol{\mathcal B}^T/V` (6 x 6), which depends on the element only through `\boldsymbol G = \sum_I
    \boldsymbol b_I \boldsymbol b_I^T / (V m_I)`. In the principal axes of `\boldsymbol G` the shear strains part from the direct ones: they give `\mu (g_i + g_j)`,
    the direct strains the matrix above. Its largest eigenvalue is at least `(\lambda + 2\mu) g_1`, so the shear strains never govern, and

    .. math::
        x^3 - (\lambda + 2\mu) I_1 x^2 + 4\mu(\lambda + \mu) I_2 x - 4\mu^2(3\lambda + 2\mu) I_3 = 0

    with the invariants of `\boldsymbol G` gives `\omega_{max}^2` exactly, without its eigenvalues. All roots are real (the matrix is similar to a symmetric
    one). For real roots with the sum `a` and the sum of products `b`, the largest one is at most `a/3 + \tfrac23\sqrt{a^2 - 3b}`; to the right of the
    largest root the cubic is convex and increasing, so Newton's iteration from there decreases and stays above it.
    The standard step has `\omega^2 \le (\lambda + 2\mu) I_1`, the Cauchy-Schwarz bound.

    References
    ----------
    - Flanagan, D. P. and Belytschko, T., A uniform strain hexahedron and quadrilateral with orthogonal hourglass control, Int. J. Numer. Methods Eng.
      17(5), 679-706, 1981 (one-point elements and their gradient vectors).
    """
    I1 = G.diagonal(dim1=1, dim2=2).sum(1)
    I2 = 0.5 * (I1 * I1 - (G * G).sum((1, 2)))
    I3 = torch.linalg.det(G)
    a, b, c = (lam + 2. * mu) * I1, 4. * mu * (lam + mu) * I2, 4. * mu * mu * (3. * lam + 2. * mu) * I3
    x = a / 3. + 2. / 3. * torch.sqrt(torch.clamp(a * a - 3. * b, min=0.))
    for _ in range(iterations):
        p, d = ((x - a) * x + b) * x - c, (3. * x - 2. * a) * x + b
        ok = (p > 0.) & (d > 1e-12 * a * a)
        x = torch.where(ok, x - p / torch.where(ok, d, torch.ones_like(d)), x)
    return x


def trace_norm(A):
    r"""`(\operatorname{tr} \boldsymbol A^8)^{1/8}` of symmetric positive semi-definite matrices

    Parameters
    ----------
    A : (ne, n, n) tensor
        The matrices.

    Returns
    -------
    (ne,) tensor
        Between the largest eigenvalue and `n^{1/8}` times it.

    Notes
    -----
    `\operatorname{tr}\boldsymbol A^8 = \sum_i \lambda_i^8 \ge \lambda_{max}^8`, for the price of two products of matrices.
    """
    t = A.diagonal(dim1=1, dim2=2).sum(1)
    B = A / t[:, None, None]
    B = B @ B
    B = B @ B
    return t * (B * B).sum((1, 2)) ** 0.125


def step(w2, beta):
    r"""Stable increment for bounds of the stiffness and of the damping of an element

    Parameters
    ----------
    w2, beta : (ne,) tensors
        Upper bounds of the largest eigenvalues of `\boldsymbol M^{-1}\boldsymbol K` (1/time^2) and `\boldsymbol M^{-1}\boldsymbol C` (1/time).

    Returns
    -------
    (ne,) tensor
        `\Delta t`, before the safety factor of the solver.

    Notes
    -----
    The increment `\boldsymbol M(\boldsymbol v^+ - \boldsymbol v^-)/\Delta t + \boldsymbol C \boldsymbol v^- + \boldsymbol K \boldsymbol u = 0`,
    `\boldsymbol u^+ = \boldsymbol u + \Delta t\,\boldsymbol v^+`, multiplied by the mean of the two velocities, gives for symmetric positive semi-definite
    `\boldsymbol K` and `\boldsymbol C` an energy

    .. math::
        \tfrac12 \boldsymbol v^T\left(\boldsymbol M - \tfrac{\Delta t^2}{4}\boldsymbol K - \tfrac{\Delta t}{2}\boldsymbol C\right)\boldsymbol v
        + \tfrac12 \bar{\boldsymbol u}^T \boldsymbol K \bar{\boldsymbol u}

    that never grows (`\bar{\boldsymbol u}` the mean of two positions). So the increment is stable when the matrix in brackets is positive definite. All three matrices are
    sums over the elements: it is enough that each element fulfils it, whatever the mesh, and that is what makes the frequency of a single element a
    safe bound. With `\omega^2` and `\beta` it reads `\Delta t^2 \omega^2/4 + \Delta t\,\beta/2 \le 1`, so `\Delta t = 2/(\beta/2 + \sqrt{\beta^2/4 +
    \omega^2})`, the usual `(2/\omega)(\sqrt{1 + \xi^2} - \xi)` with `\xi = \beta/(2\omega)`.

    Another stiffness on the same nodes adds to `\boldsymbol K`: the smaller one of two steps is then **not** safe. A spring that alone
    allows `\Delta t_c` and elements that allow `\Delta t_e` together allow at least `(\Delta t_e^{-2} + \Delta t_c^{-2})^{-1/2}`, which the
    solver takes for the contacts when a block has ``dt_bound = 'element'``.

    The proof is for a linear problem. Two effects remain for the safety factor of the solver: the stress terms of the tangent
    stiffness, of the size of stress over modulus, and the change of the element during the increment.
    """
    h = 0.5 * beta
    return 2. / (h + torch.sqrt(h * h + w2))


def _moduli(block, sv):
    r"""``lam`` (ne,) or float, not negative, ``mu``: elastic constants; with the logarithmic pressure law of J2 materials the current bulk modulus `K
    e^{-\varepsilon_v}` where it is above `K`"""
    m = getattr(block.material, 'base', block.material)
    if hasattr(m, 'h') and m.pressure == 'radioss':
        e = sv[..., 3].reshape(block.ne, -1).min(1).values
        return torch.clamp(m.K * torch.clamp(torch.exp(-e), min=1.) - 2. * m.G / 3., min=0.), m.G
    return max(m.K - 2. * m.G / 3. if hasattr(m, 'h') else m.lam, 0.), m.G


def _viscosity(block, v, b, V, L):
    r"""Viscosity `\kappa` of the volume, `q = -\kappa\dot\varepsilon_v`, of the bulk viscosity at the velocities ``v`` (None: at rest)"""
    m = block.material
    ad = 0. if v is None else torch.clamp(-(v * b).sum((1, 2)) / V, min=0.)
    return m.rho * block.V0 / V * L * (block.b_lin * block._c + block.b_quad ** 2 * L * ad)


def point_solid(block, g, v=None):
    r"""Time steps of ``Tet4``, ``Tet10M`` and ``Penta6`` (``dt_bound = 'element'``)

    Parameters
    ----------
    block : Tet4, Tet10M or Penta6
        The block, after its ``setup``.
    g : dict
        Its geometry (``_geom``): ``B`` (ne, ng, nen, 3), ``W`` (ne, ng), ``ok``.
    v : (ne, nen, 3) tensor, optional
        Velocities of the nodes, for the quadratic bulk viscosity. Default ``None``: none.

    Returns
    -------
    (ne,) tensor
        Time steps before the safety factor.

    Notes
    -----
    One point (``Tet4``): :func:`one_point`, exact. With the nodal pressure the average is a projection in the scalar product of the
    volumes with norm 1, so it only lowers the stiffness of the volume. Several points: with `\boldsymbol A_{gI} = \boldsymbol B_{gI}/\sqrt{W_g m_I}`
    and `|\mathrm{sym}\nabla \boldsymbol u| \le |\nabla\boldsymbol u|`,

    .. math::
        \omega^2 \le \lambda\,\lambda_{max}(\boldsymbol D) + 2\mu\,\lambda_{max}(\boldsymbol F),\quad
        D_{gh} = \sum_I \boldsymbol A_{gI}\cdot\boldsymbol A_{hI},\quad F_{gi,hj} = \sum_I A_{gIi} A_{hIj},

    and :func:`trace_norm` in place of the two eigenvalues. The bulk viscosity acts on the mean of the rate of the volume, at most `\kappa` times the sum over the
    points, so `\beta = \kappa\,\lambda_{max}(\boldsymbol D)`. The mean dilatation is a projection as well. The standard step has the trace of
    `\boldsymbol D` and adds the points as if they moved the same nodes in step.
    """
    ne = block.ne
    W = torch.where(g['ok'][:, None], g['W'], torch.ones_like(g['W']))
    lam, mu = _moduli(block, block.sv)
    V, bb, rho = W.sum(1), g['B'].sum(1), block.material.rho
    kv = _viscosity(block, v, bb, V, block.char_length(g=dict(B=g['B'], W=W)))
    A = g['B'] / torch.sqrt(W[:, :, None, None] * block.mfrac[:, None, :, None])
    if block.ng == 1:
        G = torch.einsum('eIi,eIj->eij', A[:, 0], A[:, 0])
        return step(one_point(G, lam, mu) / rho, kv * G.diagonal(dim1=1, dim2=2).sum(1) / rho)
    F = torch.einsum('egIi,ehIj->egihj', A, A)
    d = trace_norm(torch.einsum('egihi->egh', F))
    f = trace_norm(F.reshape(ne, 3 * block.ng, 3 * block.ng))
    return step((lam * d + 2. * mu * f) / rho, kv * d / rho)


_HG = ((1, 1, -1, -1, -1, -1, 1, 1), (1, -1, -1, 1, -1, 1, 1, -1), (1, -1, 1, -1, 1, -1, 1, -1), (-1, 1, -1, 1, 1, -1, 1, -1))


def hourglass_bounds(block, x, b, V, v=None):
    r"""Hourglass vectors of ``Hex8R`` and bounds of the stiffness and viscosity that its control puts on them

    Parameters
    ----------
    block : Hex8R
        The block, after its ``setup``.
    x, b : (ne, 8, 3) tensors
        Positions of the nodes and mean gradients times the volume.
    V : (ne,) tensor
        Volume.
    v : (ne, 8, 3) tensor, optional
        Velocities of the nodes, for the viscous control. Default ``None``: at rest.

    Returns
    -------
    gam : (ne, 4, 8) tensor or None
        The vectors `\boldsymbol\gamma_k`; None without hourglass control.
    ks, cv : (ne,) tensors or float
        Largest stiffness and viscosity: the forces on the nodes are at most those of `k_s` and `c_v` on each vector and direction.

    Notes
    -----
    For the physical control the largest row sum of its matrix takes the place of the matrix; for ``'enhanced'`` it is multiplied by the
    largest row sum of the cosines between the natural axes.
    """
    if block.hourglass == 'none':
        return None, 0., 0.
    m, rho = block.material, block.material.rho
    mu = _moduli(block, block.sv)[1]
    H = torch.tensor(_HG, dtype=x.dtype, device=x.device)
    g = torch.einsum('kI,eIi->eki', H, x - x[:, :1])
    gam = H - torch.einsum('eki,eIi->ekI', g, b) / V[:, None, None]
    c3, rh = V ** (1. / 3.), rho * block.V0 / V
    if block.hourglass in ('viscous', 'stiffness'):
        qd = 0. if v is None else torch.sqrt((torch.einsum('ekI,eIi->eki', gam, v) ** 2).sum(2).max(1).values)
        cv = block.h / 4. * rh * c3 * c3 * (block._c + block.hq * block.h / 4. * qd)
        ks = block.hs / 4. * m.wave_modulus * c3 if block.hourglass == 'stiffness' else 0.
    elif block.hourglass in ('abaqus', 'abaqus_stiffness'):
        ks, cv = CONTROL * mu * (b * b).sum((1, 2)) / V, 0.
    elif block.hourglass == 'enhanced':
        ax = torch.einsum('eIi,Ij->eij', x, block.dN0)
        r = 1. / ax.norm(dim=1)
        cos = (ax.transpose(1, 2) @ ax).abs() * r[:, :, None] * r[:, None, :]
        rows = [(r * r).sum(1, keepdim=True) - r * r + r * (r.sum(1, keepdim=True) - r)]
        rows += [(2. * r * r + 2. * abs(m.nu) * r * torch.roll(r, k, 1)) / (1. - m.nu) for k in (1, 2)]
        ks, cv = mu * V / 192. * torch.cat(rows, 1).max(1).values * cos.sum(2).max(1).values, 0.
    else:
        nu = m.nu
        n1, n2, n3 = (4. / 3., 2. / 3., 4. / 9.) if block.icpre else (2. / (1. - nu), 2. * abs(nu) / (1. - nu), 2. * (1. + nu) / 3.)
        a = block.a0
        r = 1. / a
        s2 = (r * r).sum(1, keepdim=True)
        rows = [s2 - r * r + r * (r.sum(1, keepdim=True) - r), n3 * r * r]
        rows += [n1 * r * r + n2 * r * torch.roll(r, k, 1) for k in (1, 2)]
        p = a.prod(1) * (8. / 3.) * torch.cat(rows, 1).max(1).values / 64.
        ks, cv = mu * p, block.dn * rh * block._c * c3 / 200. * p
    return gam, ks, cv


def hexahedron(block, x, b, V, L, v=None):
    r"""Time steps of ``Hex8R`` (``dt_bound = 'element'``)

    Parameters
    ----------
    block : Hex8R
        The block, after its ``setup``.
    x, b : (ne, 8, 3) tensors
        Positions of the nodes and mean gradients times the volume.
    V, L : (ne,) tensors
        Volume and characteristic length (of the bulk viscosity).
    v : (ne, 8, 3) tensor, optional
        Velocities of the nodes. Default ``None``: at rest.

    Returns
    -------
    (ne,) tensor
        Time steps before the safety factor.

    Notes
    -----
    The point alone allows the step `t` of :func:`one_point` and :func:`step`. The hourglass control adds the stiffness `k_s` and the viscosity `c_v` on the
    vectors `\boldsymbol\gamma_k`, which the standard step leaves out. At `t`, with `m` the nodal mass and the largest row sum `S` of
    `\boldsymbol\gamma_k\cdot\boldsymbol\gamma_l`, it takes at most the share `\beta_h = (t^2 k_s/4 + t c_v/2) S/m` of the mass, the point the share 1. In a
    parallelepiped the two act on orthogonal vectors. Else they couple by `\boldsymbol X_k = \sum_I \gamma_{kI}\boldsymbol b_I`, and the largest eigenvalue of the sum of
    `\boldsymbol P\boldsymbol P^T` and `\boldsymbol Q\boldsymbol Q^T` is at most that of the matrix of the norms,

    .. math::
        \varphi = \tfrac12(1 + \beta_h) + \sqrt{\tfrac14(1 - \beta_h)^2 + c^2},\quad
        c^2 = \left(\tfrac{t^2}{4}(3\lambda + 2\mu) + \tfrac{3t}{2}\kappa\right)\left(\tfrac{t^2}{4}k_s + \tfrac t2 c_v\right)\frac{\sum_k|\boldsymbol X_k|^2}{V m^2} .

    All shares are at most proportional to the step below `t`, so `t/\max(1, \varphi)` is safe. For the physical control `k_s` contains the largest
    row sum of its matrix.
    """
    m, rho = block.material, block.material.rho
    lam, mu = _moduli(block, block.sv)
    im = 8. / (rho * block.V0)
    G, sc = torch.einsum('eIi,eIj->eij', b, b), im / V
    kv = _viscosity(block, v, b, V, L)
    t = step(one_point(G, lam, mu) * sc, kv * G.diagonal(dim1=1, dim2=2).sum(1) * sc)
    if block.hourglass == 'none':
        return t
    gam, ks, cv = hourglass_bounds(block, x, b, V, v)
    X2 = (torch.einsum('ekI,eIi->eki', gam, b) ** 2).sum((1, 2))
    S = (gam @ gam.transpose(1, 2)).abs().sum(2).max(1).values
    u = (0.25 * t * t * ks + 0.5 * t * cv) * im
    be = u * S
    c2 = u * (0.25 * t * t * (3. * lam + 2. * mu) + 1.5 * t * kv) * X2 * sc
    phi = 0.5 * (1. + be) + torch.sqrt(0.25 * (1. - be) ** 2 + c2)
    return t / torch.clamp(phi, min=1.)


def laminate_factor(block, xe):
    r"""Factor of the time steps of a layered shell from its section with the ply angles (``dt_bound = 'element'``)

    Parameters
    ----------
    block : object
        Shell block with a :class:`~crashproof.explicit.composite.LayeredSection`, with its time steps not yet reduced.
    xe : (ne, n, 3) tensor
        Initial positions of the nodes of the elements.

    Returns
    -------
    (ne,) tensor
        Factors of the standard steps, below or above 1.

    Notes
    -----
    The standard step has the wave speed of the thickness-weighted `A_{11}` of the plies, each in its own axes. Here

    .. math::
        f_e = \min\left(\sqrt{\frac{E_s}{\max_\theta A_{11}(\theta)/h}},\ \frac{2}{\omega_{max}\,\Delta t_e}\right)

    with the modulus `E_s` of the standard step, the largest membrane stiffness of the turned section over all directions, and the largest frequency
    `\omega_{max}` of the membrane, bending and shear modes of the element at the start
    (:func:`~crashproof.explicit.section_shear.element_frequencies`), without its hourglass control and drill stiffness. The second term keeps the step of the start below that of the element; the first one keeps the
    direction of the stiffest plies when the element changes its shape. Damaged plies only soften the section.
    """
    from .section_shear import _section_matrix, _turned, element_frequencies
    if getattr(block, 'dt_damaged', False):
        raise ValueError("%s: dt_damaged scales the standard time step and cannot be combined with dt_bound = 'element'" % type(block).__name__)
    sec = block.material
    A = _section_matrix(sec, 5. / 6.)[:3, :3]
    top = max(float(_turned(A, math.radians(k))[0, 0]) for k in range(180))
    w, _ = element_frequencies(block, xe)
    f = block.wave_speed / math.sqrt(1.001 * top / sec.rho)          # 1.001: directions in steps of one degree
    return torch.clamp(2. / (block.stable_dt() * w), max=f)
