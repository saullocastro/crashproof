r"""
Kinematics of the S4 shell of Abaqus/Explicit (:mod:`crashproof.explicit.s4_kinematics`)
========================================================================================

The option ``kinematics='s4'`` of :class:`~crashproof.explicit.shell4fi.Shell4FI`: strains, axes and forces of the four Gauss points and the
transverse shear as the fully integrated finite-membrane-strain shell of Abaqus/Explicit has them. Material points, thickness, viscosity, drill
penalty and masses are those of the element. Torch reference; compiled in ``csrc/fex_shell_fi_s4.h``.

Notes
-----
*Documented* means the Abaqus Theory Guide 2021, "Finite-strain shell element formulation"; *observed* means measured on single elements of
Abaqus/Explicit 2021 that follow a given motion (``verif/crash/shell_s4/given_motion.py``).

**Axes of a point** (documented). `\boldsymbol t_3` is the normal of the surface; `\boldsymbol t_1, \boldsymbol t_2` are turned in the plane until the
deformation gradient of the surface from the initial geometry, `f_{\alpha\beta} = \boldsymbol t_\alpha \cdot \partial\boldsymbol x/\partial S_\beta`, is
symmetric: the axes follow the rotation of the polar decomposition.

**Membrane** (documented but for the equation of the enhancement). The increment is the logarithm of the stretch of the increment, here
`\boldsymbol E + \boldsymbol E^2` with `\boldsymbol E = \mathrm{sym}\boldsymbol H - \tfrac12 \boldsymbol H^T\boldsymbol H`, `\boldsymbol H` the gradient of the
displacement increment on the geometry of its end (error of third order). The manual states that the rate of deformation is enhanced such that in-plane
bending does not lock, that the direct strains get the lateral strain of bending, and that the mean of the enhancement over the element is zero;
it gives no equation. Observed, on 46 plane quadrilaterals within 3e-6: with the bisectors `\boldsymbol e_1, \boldsymbol e_2` of the diagonals, the
velocity `\boldsymbol q` of the hourglass mode (free of linear fields) and `\boldsymbol b = (j_0/j)(\eta\,\boldsymbol G^1 + \xi\,\boldsymbol G^2)`,

.. math::
    \dot\varepsilon_{12} = \dot\varepsilon_{12}(0, 0), \qquad \dot\varepsilon_{11} = \dot\varepsilon_{11}(0, 0) + \rho\,(u_1 - 0.29\,u_2), \qquad
    \dot\varepsilon_{22} = \dot\varepsilon_{22}(0, 0) + \rho\,(u_2 - 0.29\,u_1), \qquad u_i = (\boldsymbol q\cdot\boldsymbol e_i)(\boldsymbol b\cdot\boldsymbol e_i),

.. math::
    \rho = 2 - \frac{1 + d}{\sqrt{1 + d^2}}, \qquad d = \min(1, \max_{corners} |\cot\varphi|),

`\varphi` the angles of the corners of the initial element. The factor 0.29 does not depend on Poisson's ratio (0 to 0.49), the thickness or the material.
On a warped element the bisectors are those of the diagonals projected on the tangent plane of the point, the other parts of the strains at the
point stay, and `\boldsymbol q` is taken without the part of a rigid rotation, `\boldsymbol q = \boldsymbol v_h - \dots + z_h \nabla v_3`, `z_h` the warp.

**Curvature** (documented). `\Delta\kappa_{\alpha\beta} = \mathrm{sym}\,[\boldsymbol t_\alpha\cdot(\partial\Delta\boldsymbol\varphi/\partial s_\beta \times \boldsymbol
t_3)]`, the gradient of the rotation alone: it gives moments and no forces, on a warped element too.

**Transverse shear** (documented). Not a rate but the total strain of the sides, `\gamma_k = \boldsymbol d_k\cdot\boldsymbol s_k - \boldsymbol D_k\cdot\boldsymbol S_k`, `\boldsymbol
s_k` half the side, `\boldsymbol d_k` a director that starts as the normal at the middle of the side and turns with the mean rotation of its two nodes. The force is
elastic on the initial metric and thickness. The energy is `\tfrac12 A_0(\bar\gamma\cdot\boldsymbol C\bar\gamma + \tfrac1{12}\bar C\,[\gamma_{bf}^2 + 0.001\,\gamma_{cc}^2])`,
`\bar\gamma` the means of opposite sides, `\gamma_{cc}` their crop circle strain, `\gamma_{bf} = \sum \Gamma_k\gamma_k`. Observed: `\Gamma = (-1 - 2\alpha, 1 - 2\alpha, -1 - 2\beta, 1 -
2\beta)`, normalised to length 1, for the sides `\eta = -1, 1`, `\xi = -1, 1`, `\alpha = |\boldsymbol t\,\boldsymbol b|/j_0`, `\beta = |\boldsymbol a\,\boldsymbol t|/j_0` with
`\boldsymbol x = \boldsymbol a\xi + \boldsymbol b\eta + \boldsymbol t\xi\eta`; and the slenderness factor `1/(1 + 0.25\cdot 10^{-4} A/t^2)` (Elements Guide, "Shell section behavior")
with the current `A` and `t`.

Limits: the distortion coefficients `c_\xi, c_\eta` of the manual are zero on parallelograms and symmetric trapezoids; for other shapes their formula was not
found and they are left out (nodal forces of the crop circle mode: 0.2 to 2.5 % on random quadrilaterals, up to 23 % on very distorted ones).
Abaqus evaluates stresses with the axes of half an increment earlier and keeps the total rotation in the drill penalty; both vanish with the increment.

References
----------
- Dassault Systèmes, Abaqus 2021 Theory Guide, "Finite-strain shell element formulation"; Elements Guide, "Shell section behavior".
"""
import torch

from . import shell_viscosity

__all__ = ['setup', 'forces', 'LATERAL', 'COLUMNS']

LATERAL = 0.29                                                               # lateral strain of in-plane bending
#: columns of the state tensor ``s4``: inverse initial metric of the points, directors, initial and last shear strains of the sides, stiffness 11, 22, 12, factors of the sides, rho
COLUMNS = dict(inv=slice(0, 16), director=slice(16, 28), start=slice(28, 32), last=slice(32, 36), stiffness=slice(36, 39), gamma=slice(39, 43), rho=43)
_G = 3. ** -0.5
_XI, _ETA = (-_G, _G, _G, -_G), (-_G, -_G, _G, _G)
_I, _J = [0, 3, 0, 1], [1, 2, 3, 2]                                          # nodes of the sides eta = -1, 1, xi = -1, 1
_dot = lambda a, b: (a * b).sum(-1)
_cross = torch.linalg.cross
_unit = lambda a: a / a.norm(dim=-1, keepdim=True)


def _modes(q):
    r"""Mean, `\xi`, `\eta` and `\xi\eta` part of a nodal field (ne, 4, 3)"""
    a, b, c, d = q.unbind(1)
    return 0.25 * (a + b + c + d), 0.25 * (b + c - a - d), 0.25 * (c + d - a - b), 0.25 * (a + c - b - d)


def _point(X, xi, eta):
    r"""Tangents, projected bisectors of the diagonals ``e``, normal and area Jacobian at a point, from the modes of the positions"""
    g1, g2 = X[1] + eta * X[3], X[2] + xi * X[3]
    n = _cross(g1, g2)
    j = n.norm(dim=1)
    n = n / j[:, None]
    p, q = X[1] + X[2], X[2] - X[1]
    p, q = p - _dot(p, n)[:, None] * n, q - _dot(q, n)[:, None] * n
    e1 = _unit(p * (_dot(q, q) / _dot(p, p)).sqrt()[:, None] - q)
    return g1, g2, torch.stack((e1, _cross(n, e1), n), 1), j


def _tangents(e, g1, g2):
    r"""`\boldsymbol e_\alpha\cdot\boldsymbol g_\beta` (ne, 2, 2)"""
    return torch.stack((_dot(e[:, 0], g1), _dot(e[:, 0], g2), _dot(e[:, 1], g1), _dot(e[:, 1], g2)), 1).reshape(-1, 2, 2)


def setup(block):
    r"""State tensor ``s4`` (ne, 44) of a block on its initial geometry (layout: ``COLUMNS``)

    Parameters
    ----------
    block : Shell4FI
        The block, its ``X0``, ``thk`` and section already set up.
    """
    x = block.X0[block.c]
    R = torch.stack(block.local_frame(x)[:3], 1)
    X = _modes(torch.einsum('eij,eaj->eai', R, x))
    ne = block.ne
    S = torch.zeros(ne, 44, dtype=block.dtype, device=block.dev)
    ex = torch.zeros_like(X[0])
    ex[:, 0] = 1.
    for p in range(4):                                                       # initial axes: e1 of the element in the tangent plane, as the plies
        g1, g2, e, _ = _point(X, _XI[p], _ETA[p])
        t1 = _unit(ex - e[:, 2, :1] * e[:, 2])
        S[:, 4 * p:4 * p + 4] = torch.linalg.inv(_tangents(torch.stack((t1, _cross(e[:, 2], t1)), 1), g1, g2)).reshape(-1, 4)
    a, b, t = X[1][:, :2], X[2][:, :2], X[3][:, :2]
    det = lambda u, v: u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    d = torch.zeros_like(a[:, 0])
    for xi in (-1., 1.):
        for eta in (-1., 1.):
            g1, g2 = a + eta * t, b + xi * t
            d = torch.maximum(d, (_dot(g1, g2) / det(g1, g2)).abs())
    d = d.clamp(max=1.)
    S[:, COLUMNS['rho']] = 2. - (1. + d) / (1. + d * d).sqrt()
    j0 = det(a, b)
    al, be = det(t, b) / j0, det(a, t) / j0
    S[:, COLUMNS['gamma']] = _unit(torch.stack((-1. - 2. * al, 1. - 2. * al, -1. - 2. * be, 1. - 2. * be), 1))
    n = torch.stack([_point(X, xi, eta)[2][:, 2] for xi, eta in ((0., -1.), (0., 1.), (-1., 0.), (1., 0.))], 1)
    d = torch.einsum('eji,ekj->eki', R, n)
    S[:, COLUMNS['director']] = d.reshape(-1, 12)
    S[:, COLUMNS['start']] = 0.5 * _dot(d, x[:, _J] - x[:, _I])
    G = getattr(block.material, 'Gts', None)
    G = torch.eye(2, dtype=block.dtype, device=block.dev)[None] * block.material.E / (2. * (1. + block.material.nu)) if G is None else G.reshape(ne, 4, 2, 2).mean(1)
    up = torch.stack((b[:, 1], -b[:, 0], -a[:, 1], a[:, 0]), 1).reshape(-1, 2, 2) / j0[:, None, None]
    C = 4. * (j0 * block.kshear * block.thk)[:, None, None] * (up @ G @ up.transpose(1, 2))      # with the area
    S[:, COLUMNS['stiffness']] = torch.stack((C[:, 0, 0], C[:, 1, 1], 0.5 * (C[:, 0, 1] + C[:, 1, 0])), 1)
    block.s4 = S


def _side_forces(S, f, y):
    r"""Forces conjugate to the shear strains ``y`` of the sides; f: factor of the stiffness"""
    c1, c2, c3 = (S[:, COLUMNS['stiffness']] * f[:, None]).unbind(1)
    m1, m2, G = 0.5 * (y[:, 0] + y[:, 1]), 0.5 * (y[:, 2] + y[:, 3]), S[:, COLUMNS['gamma']]
    ce = (c1 + c2) / 24.
    q1, q2 = c1 * m1 + c3 * m2, c3 * m1 + c2 * m2
    hc = 0.001 * ce * (y[:, 1] - y[:, 0] - y[:, 3] + y[:, 2])
    return torch.stack((0.5 * q1 - hc, 0.5 * q1 + hc, 0.5 * q2 + hc, 0.5 * q2 - hc), 1) + (ce * _dot(G, y))[:, None] * G, q1, q2


def forces(block, s, dt):
    r"""Internal forces and moments at the end of the increment, as :meth:`~crashproof.explicit.shell4fi.Shell4FI.forces`

    Parameters
    ----------
    block : Shell4FI
        The block with ``kinematics='s4'``.
    s : CrashSolver
        The solver.
    dt : float
        Time increment, in the time unit of the model.
    """
    c, ne = block.c, block.ne
    act = block.active[:, None, None]
    xe = torch.where(act, (s.X0 + s.u)[c], s.X0[c])
    R = torch.stack(block.local_frame(xe)[:3], 1)
    loc = torch.einsum('eij,eaj->eai', R, xe - xe.mean(1, keepdim=True))
    vl, wl = torch.einsum('eij,eaj->eai', R, s.v[c]), torch.einsum('eij,eaj->eai', R, s.w[c])
    X, U, W = _modes(loc), _modes(vl * dt), _modes(wl * dt)
    S = block.s4
    # hourglass mode in the plane of the centre
    a, b, t, z = X[1][:, :2], X[2][:, :2], X[3][:, :2], X[3][:, 2:]
    j0 = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    G1, G2 = torch.stack((b[:, 1], -b[:, 0]), 1) / j0[:, None], torch.stack((-a[:, 1], a[:, 0]), 1) / j0[:, None]
    t1, t2 = _dot(G1, t)[:, None], _dot(G2, t)[:, None]
    q = U[3][:, :2] - t1 * U[1][:, :2] - t2 * U[2][:, :2] + z * (G1 * U[1][:, 2:] + G2 * U[2][:, 2:])
    ec = _point(X, 0., 0.)[2]
    e = ec[:, :2, :2]
    qe, r = torch.einsum('eab,eb->ea', e, q), S[:, COLUMNS['rho']]
    b1, b2 = torch.einsum('eab,eb->ea', e, G1) * j0[:, None], torch.einsum('eab,eb->ea', e, G2) * j0[:, None]

    def strain(p, xi, eta):
        g1, g2, e3, j = p
        up = torch.linalg.inv(_tangents(e3, g1, g2))                          # rows: xi, eta; columns: e1, e2
        H = torch.einsum('eai,eik->eak', e3, torch.stack((U[1] + eta * U[3], U[2] + xi * U[3]), 2)) @ up
        E = 0.5 * (H[:, :2] + H[:, :2].transpose(1, 2)) - 0.5 * H.transpose(1, 2) @ H
        return up, E + E @ E

    pc = _point(X, 0., 0.)
    upc, Ec = strain(pc, 0., 0.)
    de, dk, geo = [], [], []
    for p in range(4):
        xi, eta = _XI[p], _ETA[p]
        pt = _point(X, xi, eta)
        g1, g2, e3, j = pt
        up, E = strain(pt, xi, eta)
        gr = (eta * b1 + xi * b2) / j[:, None]
        u = qe * gr
        E = torch.stack((E[:, 0, 0] + r * (u[:, 0] - LATERAL * u[:, 1]) - u[:, 0], E[:, 1, 1] + r * (u[:, 1] - LATERAL * u[:, 0]) - u[:, 1], Ec[:, 0, 1]), 1)
        # rotation gradient times the normal: t1 . (w x n) = w . e2, t2 . (w x n) = -w . e1
        K = torch.stack((e3[:, 1], -e3[:, 0]), 1) @ torch.stack((W[1] + eta * W[3], W[2] + xi * W[3]), 2) @ up
        K = torch.stack((K[:, 0, 0], K[:, 1, 1], 0.5 * (K[:, 0, 1] + K[:, 1, 0])), 1)
        f = _tangents(e3, g1, g2) @ S[:, 4 * p:4 * p + 4].reshape(-1, 2, 2)
        cs = torch.stack((f[:, 0, 0] + f[:, 1, 1], f[:, 1, 0] - f[:, 0, 1]), 1)
        cs = torch.stack((cs[:, 0] ** 2 - cs[:, 1] ** 2, 2. * cs[:, 0] * cs[:, 1]), 1) / _dot(cs, cs)[:, None]     # of twice the angle from e1 to the material axis
        de.append(_turn(E, cs[:, 0], cs[:, 1]))
        dk.append(_turn(K, cs[:, 0], cs[:, 1]))
        geo.append((e3, up, j, gr, cs))
    j = torch.stack([g[2] for g in geo], 1)
    A = j.sum(1)
    de, dk = torch.stack(de, 1), torch.stack(dk, 1)
    de[..., 2] *= 2.
    dk[..., 2] *= 2.
    # transverse shear: totals of the sides, in global axes
    m = act.to(block.dtype)
    ph = 0.5 * dt * m * (s.w[c[:, _I]] + s.w[c[:, _J]])
    h = 0.5 * ph * (1. + _dot(ph, ph)[..., None] / 12.)                       # tangent of half the angle
    d = S[:, COLUMNS['director']].reshape(ne, 4, 3)
    hd = _cross(h, d)
    d = d + 2. / (1. + _dot(h, h)[..., None]) * (hd + _cross(h, hd))
    sd = 0.5 * (xe[:, _J] - xe[:, _I])
    y, yo = _dot(d, sd) - S[:, COLUMNS['start']], S[:, COLUMNS['last']]
    sf = 1. / (1. + 1e-4 * j0 / block.thk ** 2)                               # 0.25e-4 times the area
    P, q1, q2 = _side_forces(S, sf, y)
    Po = _side_forces(S, sf, yo)[0]
    S = S.clone()
    S[:, COLUMNS['director']], S[:, COLUMNS['last']] = d.reshape(ne, 12), torch.where(act[:, 0], y, yo)
    block.s4 = S
    block._xe_cur = xe
    Nn, Mn, _ = block._resultants(de, dk, torch.zeros(ne, 4, 2, dtype=block.dtype, device=block.dev), j, A, dt)
    on = block.off * block.active
    block.eint = block.eint + 0.5 * on * ((P + Po) * (y - yo)).sum(1)
    Q = torch.stack((a[:, 0] * q1 + b[:, 0] * q2, a[:, 1] * q1 + b[:, 1] * q2), 1) / (4. * j0[:, None])
    Q = Q * on[:, None]                                                       # section force in the axes of the element
    block.Qg = Q[:, None].expand(-1, 4, 2).clone()
    block.tau = block.Qg / block.thk[:, None, None]
    block.Qres = Q
    N, M = (Nn * on[:, None, None]), (Mn * on[:, None, None])
    if block.b_lin > 0.:
        nv, mv = shell_viscosity.viscous_resultants(block, loc[..., 0], loc[..., 1], A, de, dk, dt, j)
        N = torch.cat((N[..., :2] + nv[..., None], N[..., 2:]), 2)
        M = torch.cat((M[..., :2] + mv[..., None], M[..., 2:]), 2)
    FV, FW = [torch.zeros(ne, 3, dtype=block.dtype, device=block.dev) for _ in range(4)], [torch.zeros(ne, 3, dtype=block.dtype, device=block.dev) for _ in range(4)]
    n12, fq = 0., 0.
    for p, (e3, up, jp, gr, cs) in enumerate(geo):
        xi, eta = _XI[p], _ETA[p]
        n, k = _turn(N[:, p], cs[:, 0], -cs[:, 1]) * jp[:, None], _turn(M[:, p], cs[:, 0], -cs[:, 1]) * jp[:, None]
        n12 = n12 + n[:, 2]
        fq = fq + torch.stack((r * (n[:, 0] - LATERAL * n[:, 1]) - n[:, 0], r * (n[:, 1] - LATERAL * n[:, 0]) - n[:, 1]), 1) * gr
        f = torch.stack((n[:, :1] * e3[:, 0], n[:, 1:2] * e3[:, 1]), 1)
        g = torch.stack((k[:, :1] * e3[:, 1] - k[:, 2:] * e3[:, 0], k[:, 2:] * e3[:, 1] - k[:, 1:2] * e3[:, 0]), 1)
        for F, x in ((FV, up @ f), (FW, up @ g)):
            F[1], F[2], F[3] = F[1] + x[:, 0], F[2] + x[:, 1], F[3] + eta * x[:, 0] + xi * x[:, 1]
    x = upc @ (n12[:, None, None] * torch.stack((pc[2][:, 1], pc[2][:, 0]), 1))
    FV[1], FV[2] = FV[1] + x[:, 0], FV[2] + x[:, 1]
    fq = torch.einsum('eab,ea->eb', e, fq)
    f3 = torch.cat((fq, torch.zeros_like(z)), 1)
    ez = torch.zeros_like(f3)
    ez[:, 2] = 1.
    FV[1] = FV[1] - t1 * f3 + z * _dot(G1, fq)[:, None] * ez
    FV[2] = FV[2] - t2 * f3 + z * _dot(G2, fq)[:, None] * ez
    FV[3] = FV[3] + f3
    nodes = lambda F: 0.25 * torch.stack((F[3] - F[1] - F[2], F[1] - F[2] - F[3], F[1] + F[2] + F[3], F[2] - F[1] - F[3]), 1)
    fv, mo = nodes(FV), nodes(FW)
    if block._kdr is not None:
        mo = mo + block._nodal_drilling(loc, vl, wl, dt, fv)
    fg, mg = torch.einsum('eji,eaj->eai', R, fv), torch.einsum('eji,eaj->eai', R, mo)
    P = 0.5 * (P * on[:, None])[..., None]
    fs, ms = P * d, P * _cross(d, sd)
    for k in range(4):
        fg[:, _I[k]] -= fs[:, k]
        fg[:, _J[k]] += fs[:, k]
        mg[:, _I[k]] += ms[:, k]
        mg[:, _J[k]] += ms[:, k]
    return xe, fg, mg


def _turn(q, c, s):
    r"""Components 11, 22, 12 of a symmetric tensor in axes turned by an angle, ``c`` and ``s`` the cosine and sine of its double"""
    a, b, t = q.unbind(1)
    m, r = 0.5 * (a + b), 0.5 * (a - b)
    d = c * r + s * t
    return torch.stack((m + d, m - d, c * t - s * r), 1)
