r"""Increment from the largest frequency of the assembled solid elements

The stable increment of a mesh is at least that of its worst element taken alone (:func:`crashproof.explicit.step_bound.step`), and mostly longer: in a block of equal
bricks 1.3 to 1.4 times, more where a few small elements lie among large ones, because the neighbours cannot all move in the worst shape of the
element. :class:`GlobalStep` estimates the largest frequency of the assembled solid blocks from time to time and bounds in between how
much it can have grown. An option, off by default: :func:`set_global_step`.
"""
import math

import torch

from .ams import touch_dt
from .step_bound import _moduli, _viscosity, hourglass_bounds, why_no_bound

__all__ = ['GlobalStep', 'set_global_step']


def _estimated(b):
    r"""Whether a block is in the estimate: not the element C3D10M, whose hourglass stiffness is not in its operator"""
    return not hasattr(b, 'bv_section') and why_no_bound(b) is None and getattr(b, 'nen', 0) != 11


def set_global_step(model, every=200, check=10, drift=0.03, margin=0.02):
    r"""Take the increment of a model from the assembled mesh of its solid blocks

    Parameters
    ----------
    model : CrashModel
        Model, before the solver is made.
    every : int
        Increments after which the frequency is estimated again. Default 200.
    check : int
        Increments between two evaluations of the drift. Default 10.
    drift : float
        Drift (share of the frequency) above which it is estimated again, after ``every / 4`` increments, earlier in proportion if the drift is larger. Default 0.03.
    margin : float
        Margin on the estimated eigenvalue. Default 0.02.

    Returns
    -------
    int
        Number of blocks in the estimate: ``Hex8R``, ``Tet4``, ``Tet10M`` and ``Penta6`` with elastic or J2 points, also with a failure model. The other blocks
        keep their element steps, and the increment is the smallest of all.

    Raises
    ------
    ValueError
        If no block can take part, or together with selective mass scaling or the nodal time step.

    See Also
    --------
    GlobalStep : the theory and its limits.

    Examples
    --------
    >>> from crashproof.explicit.global_step import set_global_step
    >>> set_global_step(model)                                      # doctest: +SKIP
    """
    if model.ams is not None or model.dt_nodal is not None or model.dt_min_target:
        raise ValueError('set_global_step: not with mass scaling to an increment or the nodal time step')
    blocks = [b for b in model.blocks if _estimated(b)]
    if not blocks:
        raise ValueError('set_global_step: no solid block with elastic or J2 points (C3D10M keeps the step of its elements)')
    for b in blocks:
        if hasattr(b, 'time_step'):
            b.time_step = 'current'                         # the changes of the element steps guard the time between two evaluations of the drift
    model.dt_global = dict(every=int(every), check=int(check), drift=float(drift), margin=float(margin))
    return len(blocks)


class GlobalStep:
    r"""Stable increment of the assembled solid blocks of a solver

    Parameters
    ----------
    solver : CrashSolver
        The solver, after the ``setup`` of its blocks.
    every, check, drift, margin
        See :func:`set_global_step`.

    Notes
    -----
    **Condition.** With the stiffness `\boldsymbol K` and the damping `\boldsymbol C` the increment `t` is stable if (:func:`~crashproof.explicit.step_bound.step`)

    .. math::
        \lambda_{max}\left(\boldsymbol M^{-1}\boldsymbol A(t)\right) \le 1,\qquad \boldsymbol A(t) = \tfrac{t^2}{4}\boldsymbol K + \tfrac t2 \boldsymbol C .

    `\boldsymbol A(t)` is a sum over the points of the elements: with the gradient vectors `\boldsymbol B_{gI}`, weights `W_g`, the viscosity `\kappa` of the volume, and
    `k_s`, `c_v` of the hourglass control on the vectors `\boldsymbol\gamma_k`, it is the stiffness of elastic points with

    .. math::
        \lambda' = \tfrac{t^2}{4}\lambda + \tfrac t2\kappa,\quad \mu' = \tfrac{t^2}{4}\mu,\quad h' = \tfrac{t^2}{4}k_s + \tfrac t2 c_v .

    The elastic constants bound the tangent of J2 plasticity and damage from above. `\boldsymbol M` has the masses of these blocks only: what other blocks,
    added masses and mass scaling put on the same nodes lowers the frequency, and so do supports, ties and rigid bodies, which restrict the
    motion, and deleted elements, whose mass stays.

    **Estimate.** Lanczos iteration from a random vector without storing the basis. It approaches the largest eigenvalue from below; taken is the Ritz value `\theta` plus the norm of
    its residual, `\beta_k|y_k|`, times ``1 + margin``, once the residual is below 0.3 % (15 to 30 products,
    at most 100). This is an estimate, not a proof: the residual shows that an eigenvalue is near the Ritz value, not that it is the largest one (for the error with a random
    start see Kuczynski and Wozniakowski 1992). In 940 random starts on eight meshes the lowest result before the margin was 1.8 % below the largest eigenvalue, at any
    tolerance from 1 % to 0.1 %; the default margin of 2 % covers that.

    **Between two estimates** the growth is bounded. `\boldsymbol A = \boldsymbol Q^T\boldsymbol Q` with one block of rows per element, and the triangle inequality of the operator
    norm with the bound of a sum over elements by its worst element give, at the same `t_0`,

    .. math::
        \|\boldsymbol Q\| \le q = \sqrt{g}\,(q_0 + \delta),\qquad \delta^2 = \max_e\left[(\lambda'_0 + 2\mu'_0)\sum_{gI}\frac{|\Delta\boldsymbol B_{gI}|^2}{m_I}
        + h'_0 \sum_{kI}\frac{\Delta\gamma_{kI}^2}{m_I}\right],

    `\boldsymbol B_{gI}` divided by `\sqrt{W_g}`, and `g \ge 1` the largest growth of a coefficient `\lambda'`, `\mu'`, `h'` in an element. Since `\boldsymbol A(st_0) \le s\,\boldsymbol A(t_0)`
    for `s \le 1` and `\le s^2\boldsymbol A(t_0)` for `s \ge 1`, the increment is `t_0/q^2` for `q \ge 1` and `t_0/q` for `q < 1`. This part is rigorous for the linearised
    problem. It counts a rigid rotation as a drift, which makes it careful for bodies that turn. The drift is evaluated every ``check`` increments and extrapolated by the change since the last evaluation;
    in between the increment is divided by the largest shortening of an element step since then, and at 5 % the drift is evaluated at once.

    The step of the worst element with ``dt_bound = 'element'`` is a bound too, and if all these blocks have it, the increment is the larger one of the two. The standard
    step is none (it leaves a stiff hourglass control out), and only its changes are used.

    **Other blocks** with masses of their own keep their element steps, and the smallest step counts: the stiffness and the mass are sums over the blocks. The stiffness of
    blocks without mass (cohesive elements, fasteners, springs) is added, as that of the contacts.

    **Contacts** add their stiffness to that of the elements, `(\Delta t_e^{-2} + \Delta t_c^{-2})^{-1/2}`, as with ``dt_bound = 'element'``. Their first
    force acts for a whole increment before it is known, and the assembled increment is so long that it gave a cube falling on a block 15 % more energy at the first touch
    (3 % with element steps). The pairs in reach therefore count before they touch, as with selective mass scaling (:meth:`crashproof.explicit.ams.AMS.touch_dt`),
    and the pairs are searched before an increment in which others could touch.
    In reach means within the margin of the contact search; with a margin as large as an element the neighbours in the same surface count too, and most of the gain is lost. The
    increment is never shorter than without the option, unless blocks without mass are in the model. Not in the estimate, and left to the
    safety factor of the solver, are the stress terms of the tangent stiffness and springs of penalty ties.

    References
    ----------
    - Lanczos, C., An iteration method for the solution of the eigenvalue problem of linear differential and integral operators, J. Res. Natl. Bur. Stand. 45(4), 255-282, 1950.
    - Kuczynski, J. and Wozniakowski, H., Estimating the largest eigenvalue by the power and Lanczos algorithms with a random start, SIAM J. Matrix Anal. Appl. 13(4), 1094-1122, 1992.
    """

    def __init__(self, solver, every=200, check=10, drift=0.03, margin=0.02):
        self.every, self.check, self.drift, self.margin = every, check, drift, margin
        self.ids = [i for i, b in enumerate(solver.model.blocks) if _estimated(b)]
        # blocks between nodes that have their mass from others (cohesive elements, springs): their stiffness is added
        self.massless = [i for i, b in enumerate(solver.model.blocks) if i not in self.ids
                         and not float(b.masses(torch.ones_like(solver._dt_last[i]))[0].abs().max()) > 0.]
        self.blocks = [solver.model.blocks[i] for i in self.ids]
        self.conn = [torch.as_tensor(b.conn, device=solver.dev) for b in self.blocks]
        m = torch.zeros(solver.nn, dtype=solver.dtype, device=solver.dev)
        self.me = []
        for b, c in zip(self.blocks, self.conn):
            me = b.material.rho * (b.mfrac if hasattr(b, 'mfrac') else (b.V0 / 8.)[:, None].expand(-1, 8))
            self.me.append(me)
            m.index_add_(0, c.reshape(-1), me.reshape(-1))
        self.r = torch.where(m > 0., 1. / torch.sqrt(torch.where(m > 0., m, torch.ones_like(m))), torch.zeros_like(m))
        self.close = all(getattr(b, 'dt_bound', 'standard') == 'element' for b in self.blocks)
        self.t0 = None                          # no estimate yet
        # compiled blocks: their loops store, compare and multiply the parts (csrc/fex_global_step_v.h, the same equations)
        self.blk = [q if hasattr(q, 'global_step') else None for q in (getattr(b, '_blk', None) for b in self.blocks)]
        self.rec = [None if q is None else torch.zeros((b.conn.shape[0] + 7) // 8 * 8 * self._entries(b), dtype=torch.float64)
                    for b, q in zip(self.blocks, self.blk)]
        self.products = self.estimates = 0
        self._touch = None                      # step of the contact pairs in reach

    @staticmethod
    def _entries(b):
        r"""Numbers per element in the record of a compiled block"""
        return 33 if hasattr(b, 'hourglass') else {4: 15, 10: 123, 6: 111}[b.conn.shape[1]]

    # -- the matrix A(t) in factors ------------------------------------------------------------
    def _parts(self, s, i):
        r"""Block ``i`` at the present state: ``(B, gam, lam, mu, kv, ks, cv)`` with ``B`` (ne, ng, nen, 3) divided by `\sqrt{W}`, ``gam`` (ne, 4, 8) or None"""
        b, c = self.blocks[i], self.conn[i]
        x, v = (s.X0 + s.u)[c], s.v[c]
        lam, mu = _moduli(b, b.sv)
        on = b.active[:, None, None].to(x.dtype)
        if hasattr(b, 'hourglass'):
            B, V = b.gradients(x)[:2]
            ok = V > 0.
            V = torch.where(ok, V, torch.ones_like(V))
            kv = _viscosity(b, v, B, V, b.char_length(x, B, V))
            gam, ks, cv = hourglass_bounds(b, x, B, V, v)
            on = on * ok[:, None, None]
            return B[:, None] / torch.sqrt(V)[:, None, None, None] * on[..., None], None if gam is None else gam * on, lam, mu, kv, ks, cv
        g = b._geom(x)
        W = torch.where(g['ok'][:, None], g['W'], torch.ones_like(g['W']))
        kv = _viscosity(b, v, g['B'].sum(1), W.sum(1), b.char_length(g=dict(B=g['B'], W=W)))
        return g['B'] / torch.sqrt(W)[:, :, None, None] * (on * g['ok'][:, None, None])[..., None], None, lam, mu, kv, 0., 0.

    @staticmethod
    def _coefficients(p, t):
        r"""``lam'``, ``mu'``, ``h'`` at the increment ``t``, each (ne,)"""
        _, _, lam, mu, kv, ks, cv = p
        f = lambda x: x if torch.is_tensor(x) else torch.full_like(kv, x)
        return f(0.25 * t * t * lam + 0.5 * t * kv), f(0.25 * t * t * mu), f(0.25 * t * t * ks + 0.5 * t * cv)

    def _times(self, x):
        r"""`\boldsymbol M^{-1/2}\boldsymbol A(t_0)\boldsymbol M^{-1/2}\boldsymbol x`, ``x`` (nn, 3)"""
        y = self.r[:, None] * x
        out = torch.zeros_like(x)
        for q, rec, c, ref, coef in zip(self.blk, self.rec, self.conn, self.ref, self.coef):
            if q is not None:
                q.global_step(y, y, y, out, rec, 0., 2)
                continue
            (B, gam), (lam, mu, h) = ref, coef
            ye = y[c]
            L = torch.einsum('eIi,egIj->egij', ye, B)
            S = mu[:, None, None, None] * (L + L.transpose(2, 3))
            S = S + (lam[:, None] * L.diagonal(dim1=2, dim2=3).sum(2))[..., None, None] * torch.eye(3, dtype=x.dtype, device=x.device)
            f = torch.einsum('egij,egIj->eIi', S, B)
            if gam is not None:
                f = f + torch.einsum('ekI,eki->eIi', gam, h[:, None, None] * torch.einsum('ekI,eIi->eki', gam, ye))
            out.index_add_(0, c.reshape(-1), f.reshape(-1, 3))
        self.products += 1
        return self.r[:, None] * out

    def largest(self, kmax=100, tol=0.003):
        r"""Largest eigenvalue of `\boldsymbol M^{-1}\boldsymbol A(t_0)`: Ritz value plus residual, by a Lanczos iteration

        Parameters
        ----------
        kmax : int
            Most products with the matrix. Default 100.
        tol : float
            Residual over Ritz value at which the iteration ends. Default 0.003.

        Returns
        -------
        float
            The estimate, before the margin.
        """
        gen = torch.Generator().manual_seed(1234 + self.estimates)          # another vector each time, the same in each run
        q = torch.randn(len(self.r), 3, dtype=self.r.dtype, generator=gen).to(self.r.device) * (self.r[:, None] > 0.)
        q = q / q.norm()
        old, beta, a, b = torch.zeros_like(q), 0., [], []
        for k in range(kmax):
            w = self._times(q) - beta * old
            a.append(float((w * q).sum()))
            w = w - a[-1] * q
            beta = float(w.norm())
            if k % 4 == 3 or beta == 0. or k == kmax - 1:
                T = torch.diag(torch.tensor(a, dtype=torch.float64))
                if b:
                    T += torch.diag(torch.tensor(b, dtype=torch.float64), 1) + torch.diag(torch.tensor(b, dtype=torch.float64), -1)
                e, Y = torch.linalg.eigh(T)
                res = beta * abs(float(Y[-1, -1]))
                if res <= tol * float(e[-1]):
                    break
            b.append(beta)
            old, q = q, w / beta
        self.estimates += 1
        return float(e[-1]) + res

    @staticmethod
    def _state(s):
        return s.X0.contiguous(), s.u.contiguous(), s.v.contiguous()

    # -- the increment ----------------------------------------------------------------------------
    def store(self, s, t):
        r"""Take the present state and the increment ``t`` as `\boldsymbol A(t_0)`

        Parameters
        ----------
        s : CrashSolver
            The solver.
        t : float
            Increment `t_0`, without the safety factor.
        """
        self.t0, self.ref, self.coef = t, [], []
        for i, (q, rec) in enumerate(zip(self.blk, self.rec)):
            if q is not None:
                q.global_step(*self._state(s), s.X0, rec, t, 0)
            p = self._parts(s, i) if q is None else None
            self.ref.append(p and p[:2])
            self.coef.append(p and self._coefficients(p, t))

    def _estimate(self, s, t):
        self.store(s, t)
        self.q0 = math.sqrt(self.largest() * (1. + self.margin))
        self.at, self.last = s.inc, (0., 1.)

    def _bound(self, s):
        r"""Drift ``(delta, g)`` of the present state from that of the estimate"""
        d2, g = 0., 1.
        for i, q in enumerate(self.blk):
            if q is not None:
                a, b = q.global_step(*self._state(s), s.X0, self.rec[i], self.t0, 1)
                d2, g = max(d2, a), max(g, b)
                continue
            p, (B0, g0), (l0, m0, h0), on = self._parts(s, i), self.ref[i], self.coef[i], self.blocks[i].active
            im = 1. / self.me[i]
            e = (l0 + 2. * m0) * (((p[0] - B0) ** 2).sum((1, 3)) * im).sum(1)
            if g0 is not None:
                e = e + h0 * (((p[1] - g0) ** 2).sum(1) * im).sum(1)
            d2 = max(d2, float((e * on).max()))
            for x, y in zip(self._coefficients(p, self.t0), (l0, m0, h0)):
                g = max(g, float(torch.where(on & (y > 0.), x / torch.where(y > 0., y, torch.ones_like(y)), torch.ones_like(x)).max()))
        return math.sqrt(d2), g

    def _step_of(self, d, g):
        q = math.sqrt(g) * (self.q0 + d)
        return self.t0 / (q * q if q > 1. else q)

    def __call__(self, s, dte, te):
        r"""The stable increment, before the safety factor

        Parameters
        ----------
        s : CrashSolver
            The solver, before an increment.
        dte : list of (ne,) tensors
            Element time steps of the blocks ``ids``.
        te : float
            The smallest of them.

        Returns
        -------
        float
            The increment; not less than ``te`` if all blocks have ``dt_bound = 'element'``.
        """
        if not 0. < te < math.inf:
            return te
        if self.t0 is None:
            self._estimate(s, te)
            self._estimate(s, self._step_of(0., 1.))            # at about the final increment, where stiffness and viscosity have their true shares
            self._mark(s, dte)
        r = max(float((y / x).max()) for x, y in zip(dte, self.dte))                                 # shortening since the last look
        since = s.inc - self.at
        if s.inc - self.seen >= self.check or r > 1.05:
            d, g = self._bound(s)
            x = d + math.sqrt(g) - 1.
            if since >= self.every or (x > self.drift and x * since > self.drift * self.every / 4.):        # a fast change earlier than a slow one
                self._estimate(s, self._step_of(d, g))
                self.now = self._step_of(0., 1.)
            else:                                                        # what the last interval added may come again in the next one
                self.now = self._step_of(d + max(0., d - self.last[0]), g * max(1., g / self.last[1]))
                self.last = d, g
            self._mark(s, dte)
            r = 1.
        now = self.now / max(1., r)
        return max(te, now) if self.close else now

    def touch(self, s, d):
        r"""The step ``d`` of the elements limited for the pairs of the contacts that can touch in the next increment

        Parameters
        ----------
        s : CrashSolver
            The solver, before an increment.
        d : float
            Step of the elements, before the safety factor.

        Returns
        -------
        float
        """
        if not s.model.contacts:
            return d
        f = s.model.dt_factor                                  # pairs that no search has seen yet, as in the first increment, are not in reach of touch_dt
        ahead = min([c.search_ahead(s, f * d) for c in s.model.contacts if hasattr(c, 'search_ahead')] + [math.inf]) / f
        self._touch = touch_dt(s, self._touch)
        return min(ahead, s._join_dt(d, self._touch[1]))

    def _mark(self, s, dte):
        self.seen, self.dte = s.inc, [torch.where(torch.isfinite(x), x, torch.zeros_like(x)) for x in dte]
        if s.inc == self.at:
            self.now = self._step_of(0., 1.)
