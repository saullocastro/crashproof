r"""
Spring elements of the general explicit solver (:mod:`crashproof.explicit.spring`)
==================================================================================

Two element blocks of :class:`crashproof.explicit.solver.CrashSolver` for the OpenRadioss spring
elements ``/SPRING``:

- :class:`Spring4`: the axial spring of ``/PROP/SPRING`` (``/PROP/TYPE4``), two nodes, force along
  the current direction from node 1 to node 2;
- :class:`Spring13`: the beam-type spring of ``/PROP/SPR_BEAM`` (``/PROP/TYPE13``), two nodes with
  rotations, six uncoupled force-deformation laws (tension, two shears, torsion, two bendings) in a
  corotational frame, with the moments of the shear forces over the length.

The force-deformation law of each degree of freedom is a :class:`SpringLaw`: linear stiffness and
damping, or a nonlinear curve ``fct_ID1`` with the hardening flags ``H = 0, 1, 2, 4, 7``, the
strain-rate factors ``A, B, D``, the curve ``fct_ID2`` with ``E, F``, and failure at
``DeltaMin, DeltaMax``. :func:`springs_from_deck` builds the blocks from a deck read by
:func:`crashproof.radioss.read_starter`.

Units are those of the model (e.g. kg, mm, ms with forces in kN).
"""
import math
from dataclasses import dataclass

import numpy as np
import torch

from .determinism import index_add
from .device_loads import Derived
from .joint_sum import bound_of_step, joint_sum, largest_at_nodes

__all__ = ['SpringLaw', 'Spring4', 'Spring13', 'springs_from_deck', 'massless_dt']


# ---------------------------------------------------------------------------------------------
def _interp(xs, ys, x):
    r"""Piecewise-linear interpolation with linear extrapolation by the end segments"""
    n = xs.numel()
    i = torch.searchsorted(xs, x.contiguous()).clamp(1, n - 1)
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    return y0 + (y1 - y0) / (x1 - x0) * (x - x0)


def _curve(c):
    if c is None:
        return None
    x, y = (np.asarray(a, float) for a in c)
    if len(x) < 2 or np.any(np.diff(x) <= 0):
        raise ValueError('a spring curve needs at least two points with increasing abscissae')
    return x, y


@dataclass
class SpringLaw:
    r"""Force-deformation law of one degree of freedom of a spring (``/PROP/TYPE4`` card set)

    Parameters
    ----------
    K : float
        Stiffness (force/length, moment/radian; force or moment per unit strain with ``Ileng``).
    C : float
        Damping (force times time per length).
    A, B, D : float
        Rate factor of the curve, ``A + B ln(max(1, |dδ/dt / D|))``; used only with ``fct``.
        Defaults ``A = 1, B = 0, D = 1`` (also when 0 is given, as in OpenRadioss).
    fct : (x, y) tuple of arrays, optional
        ``fct_ID1``: force (or moment) against deformation ``δ / Ascale``. ``None``: linear,
        `F = K δ + C \dot\delta`.
    H : int
        Hardening flag of ``fct``: 0 nonlinear elastic, 1 elastic-plastic with isotropic hardening,
        2 elastic-plastic with tension and compression decoupled, 4 kinematic hardening between
        ``fct`` (upper) and ``fct3`` (lower), 7 elastic hysteresis (loading ``fct``, unloading
        ``fct3``; without ``fct3`` it becomes 2, as in OpenRadioss).
    fct2 : (x, y), optional
        ``fct_ID2``: dimensionless factor `g` of the curve against ``(dδ/dt) / F``, weighted by ``E``.
    fct3 : (x, y), optional
        ``fct_ID3``: second curve of ``H = 4`` and ``H = 7``.
    E, F : float
        Weight of ``fct2``, dimensionless (default 1; 0 when ``fct`` is ``None``), and velocity
        scale of ``fct2`` (length or radian per time, default 1).
    Ascale : float
        Abscissa scale of ``fct`` and ``fct3`` (default 1).
    dmin, dmax : float
        Failure deformations ``DeltaMin < 0 < DeltaMax`` in units of the abscissa of ``fct``
        (multiplied by ``Ascale``); 0 = no failure.

    Notes
    -----
    Generalised force at the end of an increment, from the deformation `\delta` and its rate
    `\dot\delta = \Delta\delta / \Delta t` (Radioss Reference Guide, ``/PROP/TYPE4``):

    .. math::
        F = \Big[A + B \ln \max\big(1, |\dot\delta / D|\big) + E\, g(\dot\delta / F_s)\Big]
            f_H(\delta) + C \dot\delta

    with `f_H` the elastic-plastic part:

    - linear (no curve): `f = K \delta` (and `A = 1, B = E = 0`);
    - ``H = 0``: `f = f_1(\delta / A_{scale})`;
    - ``H = 1``: elastic predictor `f^* = f^{n} + K_u \Delta\delta` and return to the curve
      evaluated at the equivalent deformation `\pm \delta_p + f^* / K_u` (sign of `f^*`), the
      cumulated plastic deformation `\delta_p` growing by `|f^* - f_1| / K_u`;
    - ``H = 2``: separate plastic offsets in tension and compression, `f = \min(K_u (\delta -
      \delta_p^+), f_1(\delta))` beyond the tension offset, the mirror in compression, 0 between;
    - ``H = 4``: `f = \max(\min(f^*, f_1(\delta)), f_3(\delta))`;
    - ``H = 7``: `f^*` capped by `f_1` on loading (`|\delta|` increasing) and floored by `f_3` on
      unloading.

    The unloading stiffness is `K_u = \max(K / A, \max f_1' / A_{scale})`, the largest slope of the
    curve, as the OpenRadioss starter raises it; `A K_u` is also the stiffness of the time step.
    The internal energy is the trapezoidal work `\sum \Delta\delta (F^{n} + F^{n+1}) / 2` of the
    total force, damping included (as in the OpenRadioss spring energy). Flags 3, 5, 6, 8, 9,
    ``fct_ID4`` (``Hscale``) and the sensors are not implemented.

    References
    ----------
    - Altair Engineering, Radioss Reference Guide, ``/PROP/TYPE4 (SPRING)`` and
      ``/PROP/TYPE13 (SPR_BEAM)``, release 2026, https://help.altair.com/hwsolvers/rad/.
    """
    K: float = 0.
    C: float = 0.
    A: float = 1.
    B: float = 0.
    D: float = 1.
    fct: tuple = None
    H: int = 0
    fct2: tuple = None
    fct3: tuple = None
    E: float = 1.
    F: float = 1.
    Ascale: float = 1.
    dmin: float = 0.
    dmax: float = 0.

    def normalised(self):
        r"""Copy with the OpenRadioss defaults applied (zeros replaced, curves checked)"""
        p = SpringLaw(**self.__dict__)
        p.fct, p.fct2, p.fct3 = _curve(p.fct), _curve(p.fct2), _curve(p.fct3)
        p.A = p.A or 1.
        p.D = p.D or 1.
        p.E = 1. if p.E == 0 else p.E
        p.F = p.F or 1.
        p.Ascale = p.Ascale or 1.
        if p.fct is None:
            p.A, p.B, p.E, p.H = 1., 0., 0., 0
        if p.H == 7 and p.fct3 is None:
            p.H = 2
        if p.H not in (0, 1, 2, 4, 7):
            raise NotImplementedError('spring hardening flag H = %d' % p.H)
        if p.H == 4 and (p.fct3 is None or p.K == 0):
            raise ValueError('H = 4 needs fct3 and K')
        p.dmin = -math.inf if p.dmin == 0 else p.dmin * p.Ascale
        p.dmax = math.inf if p.dmax == 0 else p.dmax * p.Ascale
        return p

    def unload_stiffness(self):
        r"""Unloading stiffness `K_u` (see the Notes; the law must be :meth:`normalised`)"""
        k = self.K / self.A
        if self.fct is not None:
            x, y = self.fct
            k = max(k, float(np.max(np.diff(y) / np.diff(x))) / self.Ascale)
        return k


class _Law:
    r"""Device copy of one :class:`SpringLaw` and its update (vectorised over the elements)"""

    def __init__(self, law, dev, dtype):
        p = law.normalised()
        self.p = p
        t = lambda c: None if c is None else tuple(torch.as_tensor(a, dtype=dtype, device=dev)
                                                    for a in c)
        self.f1, self.g, self.f3 = t(p.fct), t(p.fct2), t(p.fct3)
        self.Ku = p.unload_stiffness()
        self.kdt = p.A * self.Ku
        self.linear = p.fct is None

    def update(self, x, xold, dt, st, j):
        r"""Force for the deformation ``x`` (end of increment) and ``xold`` (start)

        ``st`` holds (ne, ndof) tensors ``f`` (total force), ``fep`` (elastic-plastic part),
        ``dp``, ``dp2`` (plastic offsets); column ``j`` is updated in place except ``f``.
        """
        p = self.p
        ddx = x - xold
        # the forces of the initial state (cycle 0, dt = 1e-300): no elongation rate, although a node that the start of the run
        # has moved (the master of a rigid body) gives the elongation a value, or a round-off
        v = torch.zeros_like(ddx) if j == 0 and dt < 1e-200 else ddx / dt
        fep, dp, dp2 = st['fep'][:, j], st['dp'][:, j], st['dp2'][:, j]
        if self.linear:
            fe = p.K * x
        else:
            f1 = lambda s: _interp(*self.f1, s / p.Ascale)
            Ku = self.Ku
            if p.H == 0:
                fe = f1(x)
            elif p.H == 1:
                tr = fep + Ku * ddx
                pos = tr >= 0
                y = f1(torch.where(pos, dp, -dp) + tr / Ku)
                up = pos & (tr > y)
                dn = ~pos & (tr < y)
                dp = dp + torch.where(up | dn, (tr - y).abs() / Ku, torch.zeros_like(dp))
                fe = torch.where(up | dn, y, tr)
            elif p.H == 2:
                y = f1(x)
                ten = x > dp
                com = ~ten & (x < dp2)
                ft = torch.minimum(Ku * (x - dp), y)
                fc = torch.maximum(Ku * (x - dp2), y)
                fe = torch.where(ten, ft, torch.where(com, fc, torch.zeros_like(x)))
                dp = torch.where(ten, x - ft / Ku, dp)
                dp2 = torch.where(com, x - fc / Ku, dp2)
            else:
                f3 = lambda s: _interp(*self.f3, s / p.Ascale)
                tr = fep + Ku * ddx
                y1, y3 = f1(x), f3(x)
                if p.H == 4:
                    fe = torch.maximum(torch.minimum(tr, y1), y3)
                else:                                   # H = 7
                    load = x >= xold
                    ten = x >= 0
                    fe = torch.where(ten & load, torch.minimum(tr, y1),
                         torch.where(ten & ~load, torch.maximum(tr, y3),
                         torch.where(~ten & load, torch.minimum(tr, y3), torch.maximum(tr, y1))))
        st['fep'][:, j], st['dp'][:, j], st['dp2'][:, j] = fe, dp, dp2
        fac = p.A
        if p.B != 0:
            fac = fac + p.B * torch.log(torch.clamp((v / p.D).abs(), min=1.))
        if self.g is not None and p.E != 0:
            fac = fac + p.E * _interp(*self.g, v / p.F)
        return fac * fe + p.C * v


def _new_state(ne, ndof, dev, dtype):
    z = lambda: torch.zeros(ne, ndof, dtype=dtype, device=dev)
    return dict(f=z(), fep=z(), dp=z(), dp2=z(), d=z(), e=z())


def _crit_dt(m, k, c):
    r"""`m / (\sqrt{c^2 + m k} + c)`, the critical step of a damped two-mass spring"""
    return m / torch.clamp(torch.sqrt(c * c + m * k) + c, min=1e-15)


def massless_dt(m, conn, k, c, lam=None):
    r"""Stable time step of massless springs/dashpots from the masses of their nodes

    Parameters
    ----------
    m : (nn,) tensor
        Nodal masses (of the other blocks and added masses).
    conn : (ne, 2) long tensor
        Nodes of each spring; ``-1`` for a grounded end.
    k, c : float or (ne,) tensor
        Stiffness of the time step and damping coefficient.
    lam : (nn,) tensor, optional
        Largest element eigenvalue bound `(2/\Delta t_e)^2` of the other blocks at each node.

    Returns
    -------
    (ne,) tensor
        `\Delta t = 2 / (\sqrt{\omega^2 + \beta^2} + \beta)` with `q = \sum_{ends} 1/m_I`
        (the compliance of the relative coordinate; a grounded end adds nothing),
        `\omega^2 = k q + \max_I \lambda_I`, `\beta = c q / 2`. A node without mass counts as
        ground (a support: only springs and prescribed motion on it; a free node without mass
        has no acceleration anyway).

    Notes
    -----
    A spring of stiffness `k` and damping `c` between two point masses has, for its relative
    coordinate, the reduced mass `1/q` and the critical step of the central-difference method
    with damping, `(2/\omega)(\sqrt{1 + \xi^2} - \xi)`, `\omega^2 = k q`, `\xi = c q /
    (2\omega)`, which is the expression above (also for `k = 0`: a dashpot, `2/(c q)`). With
    `q = 4/m` it is the element time step `m/(\sqrt{c^2 + m k} + c)` of a spring with its own
    mass `m` lumped at its ends (:class:`Spring4`). The largest eigenvalue bound of the other
    elements at the nodes is added to `\omega^2` (a Gershgorin-type bound of the coupled
    system), as for the massless connectors of :class:`~crashproof.explicit.fastener.Fasteners`
    (effective coupling mass). The blocks pass for `k` and `c` the largest, over the two
    nodes, of the sums of `k` and `c` of all the massless springs at the node, so that springs
    and dashpots on the same nodes (Abaqus ``SPRINGA`` and ``DASHPOTA`` side by side) give the
    step of the combined element.

    The reference node of a coupling (:class:`~crashproof.explicit.rbe.RBE3`) has no mass either, but it is not a support: its
    independent nodes carry the spring. For a spring with such an end the blocks replace `1/m_I` by the largest row sum of the absolute
    compliance of the reference node (:class:`~crashproof.explicit.rbe.CouplingCompliance`; for :class:`Spring13` that of the
    rotations with `k_r` is added), sum the products `k q` and `c q` of all massless springs at each node that carries them, add the
    bounds of the elements and other joints there, and take the largest sum, as
    :class:`~crashproof.explicit.connector.Connectors` do.
    """
    dev, dt = m.device, m.dtype
    mm = torch.cat([m, m.new_zeros(1)])
    cn = torch.where(conn >= 0, conn, torch.full_like(conn, len(m)))
    me = mm[cn]
    real = conn >= 0
    q = torch.where(real & (me > 0), 1. / torch.clamp(me, min=1e-300), torch.zeros_like(me)).sum(1)
    om2 = k * q
    if lam is not None:
        la = torch.cat([lam, lam.new_zeros(1)])[cn]
        om2 = om2 + torch.where(real, la, torch.zeros_like(la)).max(1).values
    beta = 0.5 * c * q
    den = torch.sqrt(om2 + beta * beta) + beta
    return torch.where(den > 0, 2. / torch.clamp(den, min=1e-300), torch.full_like(den, math.inf))


class _Massless:
    r"""Time step of a massless block from the masses of its nodes (mixin, see
    :func:`massless_dt`)"""

    @property
    def dt_of_others(self):
        r"""Whether the time steps depend on those of the elements at the nodes (no mass): evaluated after them"""
        return self.massless

    def _node_masses(self, rotary=False):
        r"""Nodal masses (``rotary``: rotary inertias) of the other blocks and the added masses
        (no scaling), before the solver has its masses"""
        s = self._solver
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        for b in s.model.blocks:
            if b is self or not hasattr(b, 'masses') or getattr(b, 'massless', False):
                continue
            try:
                mb = b.masses(torch.ones(getattr(b, 'ne', 1), dtype=self.dtype, device=self.dev))
            except Exception:
                continue
            m = m + mb[1 if rotary else 0]
        if s.model.added_mass is not None and not rotary:
            m = m + torch.as_tensor(np.asarray(s.model.added_mass), dtype=self.dtype, device=self.dev)
        return m

    def _lam_nodes(self, solver):
        r"""Largest element eigenvalue bound `(2/\Delta t_e)^2` of the other blocks at each node
        (their element time steps of the last evaluation), and the parts of the other joints if there are any"""
        J = joint_sum(solver)
        if J is not None:
            return J.nodal(solver, springs=False)
        lam = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        last = getattr(solver, '_dt_last', None) or {}
        for i, b in enumerate(solver.model.blocks):
            x = last.get(i)
            if b is self or getattr(b, 'massless', False) or x is None:
                continue
            conn = next((q for q in (getattr(b, k, None) for k in ('dt_conn', 'c', 'conn')) if q is not None), None)
            if conn is None:
                continue
            conn = torch.as_tensor(np.asarray(conn.cpu() if isinstance(conn, torch.Tensor) else conn),
                                   device=self.dev)
            x = torch.as_tensor(x, dtype=self.dtype, device=self.dev).reshape(-1)
            if conn.ndim != 2 or conn.shape[0] != x.shape[0]:
                continue
            le = torch.where(torch.isfinite(x) & (x > 0), (2. / x.clamp_min(1e-300)) ** 2, torch.zeros_like(x))
            ok = conn >= 0
            lam.scatter_reduce_(0, conn.clamp_min(0).reshape(-1),
                                torch.where(ok, le[:, None].expand_as(conn), torch.zeros_like(conn, dtype=le.dtype))
                                .reshape(-1), reduce='amax')
        return lam

    def _sums(self):
        r"""Stiffness and damping of each spring for its time step: the largest, over its two
        nodes, of the sums over all the massless springs of the model at that node (a spring
        and a dashpot on the same nodes count together)"""
        nn = self.nn
        ks = torch.zeros(nn + 1, dtype=self.dtype, device=self.dev)
        cs = torch.zeros_like(ks)
        for b in self._solver.model.blocks:
            if not getattr(b, 'massless', False) or not hasattr(b, '_dtconn'):
                continue
            cn = torch.where(b._dtconn >= 0, b._dtconn, torch.full_like(b._dtconn, nn))
            on = b.active.to(self.dtype)
            for j in range(2):
                index_add(ks, cn[:, j], on * torch.as_tensor(b._kdt, dtype=self.dtype, device=self.dev)
                          .expand(b.ne))
                index_add(cs, cn[:, j], on * torch.as_tensor(b._cdt, dtype=self.dtype, device=self.dev)
                          .expand(b.ne))
        ks[nn], cs[nn] = 0., 0.
        cn = torch.where(self._dtconn >= 0, self._dtconn, torch.full_like(self._dtconn, nn))
        return ks[cn].max(1).values, cs[cn].max(1).values

    _coupled = None

    def _couple(self, solver):
        r"""Look for ends on reference nodes of couplings (:class:`~crashproof.explicit.rbe.RBE3`), which have no mass: ``dt_conn`` gets the
        nodes that carry each spring, and the time step the sum of all joints at them"""
        from .rbe import RBE3, CouplingCompliance
        self._coupled = None
        self.__dict__.pop('dt_conn', None)
        self.__dict__.pop('sum_alone', None)
        ref = {int(r.ref): r for r in getattr(solver.model, 'rigid', None) or () if isinstance(r, RBE3)}
        on = [[int(n) in ref for n in row] for row in self.conn]
        if not any(map(any, on)):
            return
        mine = {int(n) for b in solver.model.blocks if getattr(b, 'massless', False) for n in np.asarray(b.conn).reshape(-1)}
        rows = [np.unique(np.concatenate([np.append(ref[n].nodes_np, n) if n in ref else [n] for n in row])) for row in self.conn.tolist()]
        pad = np.full((self.ne, max(map(len, rows))), -1)
        for e, r in enumerate(rows):
            pad[e, :len(r)] = r
        self.dt_conn, self.sum_alone = torch.as_tensor(pad, device=self.dev), True
        self._coupled = Derived(at=torch.as_tensor(np.any(on, 1), device=self.dev),
                                compliance=CouplingCompliance([r for n, r in ref.items() if n in mine], self.dev, self.dtype))

    def _coupled_dt(self, m, lam, dte):
        r"""``dte`` (ne,) with the steps of the springs on couplings: the nodes of the coupling carry the end (:func:`massless_dt`, Notes)"""
        s, C, nn = self._solver, self._coupled.compliance, self.nn
        inverse = lambda a: torch.where(a > 0, 1. / a.clamp_min(1e-300), torch.zeros_like(a))
        inv = torch.cat([inverse(m)[:, None].expand(-1, 3), inverse(s.Ir)[:, None].expand(-1, 3)], 1)
        S = C(s, inv * (~s.presc).to(inv.dtype)).abs()
        qt, qr = (torch.cat([inverse(a), a.new_zeros(1)]).index_copy(0, C.ref, S[:, i:i + 3, i:i + 3].sum(2).max(1).values)
                  for a, i in ((m, 0), (s.Ir, 3)))
        sums = [m.new_zeros(nn + 1), m.new_zeros(nn + 1)]
        for b in s.model.blocks:
            if not getattr(b, 'massless', False) or not hasattr(b, '_dtconn'):
                continue
            ends = lambda q: q[torch.where(b._dtconn >= 0, b._dtconn, nn)].sum(1) * b.active.to(q.dtype)
            at = getattr(b, 'dt_conn', b._dtconn)
            for to, k, kr in ((sums[0], '_kdt', '_krdt'), (sums[1], '_cdt', '_crdt')):
                x = getattr(b, k) * ends(qt) + (getattr(b, kr) * ends(qr) if hasattr(b, kr) else 0.)
                index_add(to, torch.where(at >= 0, at, nn).reshape(-1), x[:, None].expand(at.shape).reshape(-1))
        at = torch.where(self.dt_conn >= 0, self.dt_conn, nn)
        w2, c = sums[0][:nn] + (0. if lam is None else lam), sums[1][:nn]
        w2, c = (torch.cat([x, x.new_zeros(1)])[at].max(1).values for x in (w2, c))
        den = torch.sqrt(w2 + 0.25 * c * c) + 0.5 * c
        return torch.where(self._coupled.at, 2. / den.clamp_min(1e-300), dte)

    def _massless_dt(self, m, lam):
        k, c = self._sums()
        dte = massless_dt(m, self._dtconn, k, c, lam)
        if self._coupled is not None and hasattr(self._solver, 'presc') and hasattr(self._solver, 'mass'):
            dte = self._coupled_dt(m, lam, dte)
        return torch.where(self.active, dte, torch.full_like(dte, math.inf))

    def _stable_dt_massless(self):
        return self._massless_dt(self._node_masses(), None)

    def _stable_dt_current_massless(self, solver):
        r"""Time steps with the nodal masses of the model and the element bounds of the other
        blocks (see :func:`massless_dt`); failed springs give `+\infty`"""
        return self._massless_dt(solver.mass, self._lam_nodes(solver))

    def joint_part(self, solver):
        r"""Part of the block in the bound of the frequency at each node, for models with several blocks of joints

        Parameters
        ----------
        solver : CrashSolver
            The solver (reads ``X0``, ``u`` and the nodal masses).

        Returns
        -------
        (nn,) tensor
            `\lambda^k_I`, 1 / time^2, zero at the nodes without a joint of the block; see :mod:`crashproof.explicit.joint_sum`.
        """
        return largest_at_nodes(self.nn, self._dtconn if self._coupled is None else self.dt_conn, bound_of_step(self._own_step(solver)))

    def _own_step(self, solver):
        r"""Time steps from all springs without mass at the nodes, without the elements and the other joints"""
        return self._massless_dt(solver.mass, None)


# ---------------------------------------------------------------------------------------------
class Spring4(_Massless):
    r"""Block of axial springs (OpenRadioss ``/SPRING`` with ``/PROP/SPRING``, ``TYPE4``)

    Parameters
    ----------
    conn : (ne, 2) int array
        Node indices (0-based) of node 1 and node 2.
    mass : float
        Mass of each spring (per unit length with ``ileng``), lumped half at each node; 0: a
        massless spring (Abaqus ``SPRINGA`` / ``DASHPOTA``; OpenRadioss requires a positive
        mass), whose time step comes from the masses of its nodes (:func:`massless_dt`).
    law : SpringLaw
        Force-elongation law.
    ileng : bool
        ``Ileng = 1``: mass, stiffness, damping and the curves are per unit length (deformation =
        engineering strain `\delta / L_0`).

    Attributes
    ----------
    f : (ne,) tensor
        Axial force (positive in tension), the ``FX`` of ``/TH/SPRING``.
    dl : (ne,) tensor
        Elongation `L - L_0`, the ``LX`` of ``/TH/SPRING``.
    eint, ehg, active : (ne,) tensors
        Cumulative internal energy (damping included), zero hourglass energy, failure flag.

    Notes
    -----
    **Kinematics** (Radioss Reference Guide, ``/PROP/TYPE4``): the force acts along the current
    unit vector `e = (x_2 - x_1)/L` at the end of the increment, `f_{int,1} = -F e`,
    `f_{int,2} = F e`, so that the direction follows large rotations; the elongation is the total
    `\delta = L - L_0` and its rate the increment over the time step. The law is
    :class:`SpringLaw`. With ``DeltaMax``/``DeltaMin`` the spring fails (no force from the next
    increment on) when `\delta` leaves `[\Delta_{min} A_{scale}, \Delta_{max} A_{scale}]`.

    **Time step**. A free spring of mass `m` lumped half at each node, stiffness `k` and damping
    `c` has the relative coordinate `\delta` with reduced mass `m/4`, frequency
    `\omega = 2\sqrt{k/m}` and damping ratio `\xi = c / \sqrt{m k}`. The central-difference
    stability limit of a damped oscillator, `\Delta t = (2/\omega)(\sqrt{1 + \xi^2} - \xi)`, is then

    .. math::
        \Delta t = \frac{m}{\sqrt{c^2 + m k} + c}

    which is the time step `(\sqrt{m k + c^2} - c)/k` of the Radioss Theory Manual (Beam Type
    Spring Elements, Time Step) in a form without cancellation, with `k = A K_u` (see
    :class:`SpringLaw`) and, with ``Ileng``, `m L_0`, `k / L_0`, `c / L_0`. It uses the spring's
    own mass only, not the nodal masses. A massless spring (``mass = 0``) uses the masses of
    its nodes instead, on the current masses at every increment (:func:`massless_dt`).
    """

    def __init__(self, conn, mass, law, ileng=False):
        self.conn = np.asarray(conn, dtype=np.int64).reshape(-1, 2)
        self.ne = len(self.conn)
        self.mass = float(mass)
        if self.mass < 0:
            raise ValueError('a spring needs a non-negative mass')
        self.massless = self.mass == 0.
        self.law = law
        self.ileng = bool(ileng)

    def setup(self, solver):
        r"""Create the state tensors on the device of the solver

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        dev, dt = solver.dev, solver.dtype
        self.dev, self.dtype, self.nn = dev, dt, solver.nn
        self.c = torch.as_tensor(self.conn, device=dev)
        d = solver.X0[self.c[:, 1]] - solver.X0[self.c[:, 0]]
        self.L0 = d.norm(dim=1)
        self.xl0 = self.L0 if self.ileng else torch.ones_like(self.L0)
        self._law = _Law(self.law, dev, dt)
        self.st = _new_state(self.ne, 1, dev, dt)
        self.f = torch.zeros(self.ne, dtype=dt, device=dev)
        self.dl = torch.zeros_like(self.f)
        self.eint = torch.zeros_like(self.f)
        self.ehg = torch.zeros_like(self.f)
        self.active = torch.ones(self.ne, dtype=torch.bool, device=dev)
        self.__dict__.pop('stable_dt_current', None)
        if self.massless:
            self._solver = solver
            self._dtconn = self.c
            self._couple(solver)
            self._kdt = self._law.kdt / self.xl0
            self._cdt = self._law.p.C / self.xl0
            self.stable_dt_current = self._stable_dt_current_massless

    def masses(self, scale):
        r"""Lumped masses: half of the spring mass at each node

        Parameters
        ----------
        scale : (ne,) tensor
            Mass factor of each element (mass scaling).

        Returns
        -------
        m, Ir : (nn,) tensors
            Nodal masses, in the mass unit of the model, and zero rotary inertias.
        """
        me = 0.5 * self.mass * self.xl0 * scale
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        index_add(m, self.c[:, 0], me)
        index_add(m, self.c[:, 1], me)
        return m, torch.zeros_like(m)

    def stable_dt(self):
        r"""Element time steps on the initial geometry

        Returns
        -------
        (ne,) tensor
            Time steps before the safety factor, in the time unit of the model.

        Notes
        -----
        `\Delta t = m / (\sqrt{c^2 + m k} + c)`, see the ``Notes`` of the class.
        """
        if self.massless:
            return self._stable_dt_massless()
        p = self._law
        m = self.mass * self.xl0
        return _crit_dt(m, p.kdt / self.xl0, p.p.C / self.xl0)

    def forces(self, s, dt):
        r"""Axial forces at the end of the increment, added to ``s.fint``

        Parameters
        ----------
        s : CrashSolver
            Reads ``X0`` and ``u`` (time ``n + 1``).
        dt : float
            Time increment, in the time unit of the model.
        """
        c1, c2 = self.c[:, 0], self.c[:, 1]
        x = s.X0 + s.u
        d = x[c2] - x[c1]
        L = d.norm(dim=1)
        e = d / torch.clamp(L, min=1e-15)[:, None]
        dl = L - self.L0
        st = self.st
        fold = st['f'][:, 0]
        f = self._law.update(dl / self.xl0, st['d'][:, 0] / self.xl0, dt, st, 0)
        f = f * self.active
        self.eint = self.eint + (dl - st['d'][:, 0]) * (f + fold) * 0.5
        st['f'][:, 0], st['d'][:, 0] = f, dl
        self.f, self.dl = f, dl
        p = self._law.p
        self.active = self.active & (dl <= p.dmax) & (dl >= p.dmin)
        fe = f[:, None] * e
        index_add(s.fint, c1, -fe)
        index_add(s.fint, c2, fe)


# ---------------------------------------------------------------------------------------------
def _unit(a):
    return a / torch.clamp(a.norm(dim=1, keepdim=True), min=1e-300)


def _frame_y(ex, y_old, theta):
    r"""``y_old`` made orthogonal to ``ex`` and turned by ``theta`` about ``ex``"""
    z = _unit(torch.cross(ex, y_old, dim=1))
    y = torch.cross(z, ex, dim=1)
    return _unit(y * torch.cos(theta)[:, None] + z * torch.sin(theta)[:, None])


class Spring13(_Massless):
    r"""Block of beam-type springs (OpenRadioss ``/SPRING`` with ``/PROP/SPR_BEAM``, ``TYPE13``)

    Parameters
    ----------
    conn : (ne, 2) or (ne, 3) int array
        Node indices (0-based) of node 1, node 2 and the optional node 3 (``-1``: none) that
        defines the local y axis with node 1.
    mass, inertia : float
        Mass and rotary inertia of each spring, lumped half at each node (the nodes need rotations,
        ``model.rot[i] = True``). Both 0: a massless spring whose time step comes from the masses
        and rotary inertias of its nodes (see the Notes); only one of them 0: it is replaced by
        1e-20 (a very small time step).
    laws : sequence of 6 SpringLaw
        Laws of the tension (x), the two shears (y, z), the torsion (rx) and the two bendings
        (ry, rz), in the element frame.
    skew : (3, 3) array, optional
        Rows: X, Y, Z axes of the skew system of the property; default the global axes.
    ileng : bool
        Inputs per unit length (deformations divided by `L_0`).

    Attributes
    ----------
    f : (ne, 6) tensor
        Local forces and moments ``FX FY FZ MX MY MZ`` of ``/TH/SPRING``.
    d : (ne, 6) tensor
        Local deformations ``LX LY LZ RX RY RZ`` of ``/TH/SPRING``.
    ey : (ne, 3) tensor
        Current y axis of the element frame.
    eint, ehg, active : (ne,) tensors

    Notes
    -----
    **Frame** (corotational, as the beams of Belytschko, Schwer and Klein, 1977): `e_x` is the
    current direction from node 1 to node 2; the y axis is carried from increment to increment,
    made orthogonal to `e_x` and turned about it by the mean torsion
    `\tfrac12(\omega_1 + \omega_2) \cdot e_x \Delta t`; `e_z = e_x \times e_y`. Its initial
    direction is node 3 - node 1, else the Y axis of the skew system, else (when parallel to the
    spring) its X axis: the order of the Radioss Reference Guide (``/PROP/TYPE13``).

    **Deformations**: tension `\delta_x = L - L_0`; the shears and the rotations are summed
    increments in the mid-increment frame (`e^{1/2}` from `x^{n+1} - \tfrac12 \Delta t v`, y axis
    turned by half the torsion):

    .. math::
        \Delta\delta_y = (v_{21} \cdot e_y - L\, \bar\omega \cdot e_z)\Delta t, \quad
        \Delta\delta_z = (v_{21} \cdot e_z + L\, \bar\omega \cdot e_y)\Delta t, \quad
        \Delta\theta_i = (\omega_2 - \omega_1) \cdot e_i \Delta t

    with `v_{21} = v_2 - v_1`, `\bar\omega = (\omega_1 + \omega_2)/2`: the shear deformation is the
    transverse relative displacement less the mean rotation times the length.

    **Nodal forces** (end-of-increment frame): `f_{int,1} = -F`, `f_{int,2} = F` with
    `F = F_x e_x + F_y e_y + F_z e_z`; moments `m_{int,1} = -(M_x, M_y - \tfrac L2 F_z,
    M_z + \tfrac L2 F_y)`, `m_{int,2} = (M_x, M_y + \tfrac L2 F_z, M_z - \tfrac L2 F_y)` in the
    local axes, which balance the moment of the shear forces (the signs match the OpenRadioss cases
    ``t13_*`` of ``verif/crash/connectors/spring``). Their power is
    `\sum_i F_i \dot\delta_i`, so the internal energy is the sum of the trapezoidal works of the
    six laws.

    **Time step** (Radioss Reference Guide, ``/PROP/TYPE13``, in a form without cancellation):
    `\min(\Delta t_t, \Delta t_r)` with `\Delta t_t = m / (\sqrt{c_t^2 + m k_t} + c_t)`,
    `k_t = \max_{x,y,z} A K_u`, `c_t = \max_{x,y,z} C`, and the same with the inertia `I`,
    `k_r = \max_{rx,ry,rz} A K_u + L^2 \max_{y,z} A K_u`, `c_r = \max_{rx,ry,rz} C +
    L^2 \max_{y,z} C` (current length: :meth:`stable_dt_current`).

    **Massless spring** (``mass = inertia = 0``; OpenRadioss requires positive values): the
    bound of :func:`massless_dt` for the translations, with the nodal masses and `k_t, c_t`
    (summed at each node with the other massless springs, as for :class:`Spring4`), and the same
    bound for the rotations with the nodal rotary inertias of the other blocks and `k_r, c_r`
    (summed over the massless ``Spring13`` at the node); the smaller one. With `q = 4/m` and
    `4/I` (the spring's own mass and inertia lumped half at each end) these are the two steps
    above. A node without mass (rotary inertia) counts as ground for that bound, as in
    :func:`massless_dt`; the rotations of such a node must be held by other elements or
    prescribed, otherwise they have no inertia at all.

    Failure: uniaxial (``Ifail = 0``, ``Ifail2 = 0``), when any deformation leaves its
    `[\Delta_{min}, \Delta_{max}]`. Not implemented: ``Ifail = 1``, ``Ifail2 > 0``, sensors, the
    rate-dependent failure card and the coupled flags ``H = 3``.

    References
    ----------
    - Belytschko, T., Schwer, L. and Klein, M. J., Large displacement, transient analysis of
      space frames, International Journal for Numerical Methods in Engineering, 11(1), 65-84,
      1977. https://doi.org/10.1002/nme.1620110108
    - Altair Engineering, Radioss Reference Guide, ``/PROP/TYPE13 (SPR_BEAM)``, release 2026,
      https://help.altair.com/hwsolvers/rad/.
    """

    def __init__(self, conn, mass, inertia, laws, skew=None, ileng=False):
        conn = np.asarray(conn, dtype=np.int64)
        if conn.ndim == 1:
            conn = conn[None]
        if conn.shape[1] == 2:
            conn = np.concatenate([conn, -np.ones((len(conn), 1), np.int64)], 1)
        self.conn = conn
        self.ne = len(conn)
        if float(mass) < 0 or float(inertia) < 0:
            raise ValueError('a spring needs a non-negative mass and inertia')
        self.massless = float(mass) == 0. and float(inertia) == 0.
        if self.massless:
            self.mass, self.inertia = 0., 0.
        else:
            self.mass, self.inertia = max(float(mass), 1e-20), max(float(inertia), 1e-20)
        if len(laws) != 6:
            raise ValueError('Spring13 needs six laws')
        self.laws = list(laws)
        self.skew = np.eye(3) if skew is None else np.asarray(skew, float)
        self.ileng = bool(ileng)

    def setup(self, solver):
        r"""Create the state tensors and the initial frames on the device of the solver

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        dev, dt = solver.dev, solver.dtype
        self.dev, self.dtype, self.nn = dev, dt, solver.nn
        self.c = torch.as_tensor(self.conn[:, :2], device=dev)
        X0 = solver.X0
        d = X0[self.c[:, 1]] - X0[self.c[:, 0]]
        self.L0 = d.norm(dim=1)
        self.xl0 = self.L0 if self.ileng else torch.ones_like(self.L0)
        self._laws = [_Law(l, dev, dt) for l in self.laws]
        # initial y axis: node 3, else skew Y, else skew X (first one not parallel to the spring)
        sk = torch.as_tensor(self.skew, dtype=dt, device=dev)
        ey = sk[1].expand(self.ne, 3).clone()
        n3 = torch.as_tensor(self.conn[:, 2], device=dev)
        has3 = n3 >= 0
        if bool(has3.any()):
            r3 = X0[n3.clamp(min=0)] - X0[self.c[:, 0]]
            ey = torch.where(has3[:, None], r3, ey)
        par = lambda y: torch.cross(d, y, dim=1).norm(dim=1) < 1e-5 * y.norm(dim=1) * self.L0
        bad = par(ey)
        ey = torch.where(bad[:, None], sk[1].expand(self.ne, 3), ey)
        bad = par(ey)
        ey = torch.where(bad[:, None], sk[0].expand(self.ne, 3), ey)
        short = self.L0 <= 1e-15
        ex = torch.where(short[:, None], torch.tensor([1., 0., 0.], dtype=dt, device=dev),
                         d / torch.clamp(self.L0, min=1e-300)[:, None])
        ey = torch.where(short[:, None], torch.tensor([0., 1., 0.], dtype=dt, device=dev), ey)
        self.ey = _frame_y(ex, ey, torch.zeros(self.ne, dtype=dt, device=dev))
        self.st = _new_state(self.ne, 6, dev, dt)
        self.f = self.st['f']
        self.d = self.st['d']
        self.eint = torch.zeros(self.ne, dtype=dt, device=dev)
        self.ehg = torch.zeros_like(self.eint)
        self.active = torch.ones(self.ne, dtype=torch.bool, device=dev)
        self.__dict__.pop('stable_dt_current', None)
        if self.massless:
            self._solver = solver
            self._dtconn = self.c
            self._couple(solver)
            self._set_massless_k(self.L0)
            self.stable_dt_current = self._stable_dt_current_massless13

    def _set_massless_k(self, L):
        r"""Translational and rotational stiffness and damping of the time step of each spring
        (``_kdt, _cdt``: summed with the other massless springs by :meth:`_sums`; ``_krdt,
        _crdt``: rotations, length ``L``)"""
        kd = [l.kdt for l in self._laws]
        cd = [l.p.C for l in self._laws]
        xl0 = self.xl0
        self._kdt, self._cdt = max(kd[:3]) / xl0, max(cd[:3]) / xl0
        self._krdt = (max(kd[3:]) + max(kd[1:3]) * L * L) / xl0
        self._crdt = (max(cd[3:]) + max(cd[1:3]) * L * L) / xl0

    def _rot_sums(self):
        r"""Rotational stiffness and damping of each spring for its time step: the largest, over
        its two nodes, of the sums over the massless ``Spring13`` of the model at the node"""
        nn = self.nn
        ks = torch.zeros(nn + 1, dtype=self.dtype, device=self.dev)
        cs = torch.zeros_like(ks)
        for b in self._solver.model.blocks:
            if not (isinstance(b, Spring13) and b.massless and hasattr(b, '_krdt')):
                continue
            cn = torch.where(b._dtconn >= 0, b._dtconn, torch.full_like(b._dtconn, nn))
            on = b.active.to(self.dtype)
            for j in range(2):
                index_add(ks, cn[:, j], on * torch.as_tensor(b._krdt, dtype=self.dtype, device=self.dev).expand(b.ne))
                index_add(cs, cn[:, j], on * torch.as_tensor(b._crdt, dtype=self.dtype, device=self.dev).expand(b.ne))
        ks[nn], cs[nn] = 0., 0.
        cn = torch.where(self._dtconn >= 0, self._dtconn, torch.full_like(self._dtconn, nn))
        return ks[cn].max(1).values, cs[cn].max(1).values

    def _massless13_dt(self, m, Ir, lam):
        dtt = self._massless_dt(m, lam)
        kr, cr = self._rot_sums()
        dtr = massless_dt(Ir, self._dtconn, kr, cr, lam)
        return torch.where(self.active, torch.minimum(dtt, dtr), torch.full_like(dtt, math.inf))

    def _stable_dt_current_massless13(self, solver):
        self._current_k(solver)
        return self._massless13_dt(solver.mass, solver.Ir, self._lam_nodes(solver))

    def _current_k(self, solver):
        r"""Stiffness and damping of the springs for the time step, with their current lengths"""
        x = solver.X0 + solver.u
        self._set_massless_k((x[self.c[:, 1]] - x[self.c[:, 0]]).norm(dim=1))

    def _own_step(self, solver):
        r"""As :class:`Spring4`, the smaller of the steps of the translations and the rotations"""
        self._current_k(solver)
        return self._massless13_dt(solver.mass, solver.Ir, None)

    def masses(self, scale):
        r"""Lumped masses and inertias: half of those of each spring at each of its two nodes

        Parameters
        ----------
        scale : (ne,) tensor
            Mass factor of each element (mass scaling).

        Returns
        -------
        m, Ir : (nn,) tensors
            Nodal masses and rotary inertias, in the units of the model.
        """
        me = 0.5 * self.mass * self.xl0 * scale
        ie = 0.5 * self.inertia * self.xl0 * scale
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        Ir = torch.zeros_like(m)
        for k in (0, 1):
            index_add(m, self.c[:, k], me)
            index_add(Ir, self.c[:, k], ie)
        return m, Ir

    def _dt(self, L):
        kd = [l.kdt for l in self._laws]
        cd = [l.p.C for l in self._laws]
        xl0 = self.xl0
        m, I = self.mass * xl0, self.inertia * xl0
        kt, ct = max(kd[:3]) / xl0, max(cd[:3]) / xl0
        kr = (max(kd[3:]) + max(kd[1:3]) * L * L) / xl0
        cr = (max(cd[3:]) + max(cd[1:3]) * L * L) / xl0
        return torch.minimum(_crit_dt(m, kt, ct), _crit_dt(I, kr, cr))

    def stable_dt(self):
        r"""Element time steps on the initial length (see the Notes)

        Returns
        -------
        (ne,) tensor
            Time steps before the safety factor, in the time unit of the model.
        """
        if self.massless:
            return self._massless13_dt(self._node_masses(), self._node_masses(rotary=True), None)
        return self._dt(self.L0)

    def stable_dt_current(self, s):
        r"""Element time steps on the current length

        Parameters
        ----------
        s : CrashSolver
            The solver.

        Returns
        -------
        (ne,) tensor
            Time steps before the safety factor, in the time unit of the model.
        """
        x = s.X0 + s.u
        return self._dt((x[self.c[:, 1]] - x[self.c[:, 0]]).norm(dim=1))

    def dt_of_deleted(self, solver):
        r"""Time steps of deleted springs: with a mass of their own those of the current length, as before the deletion; else infinite

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Returns
        -------
        (ne,) tensor
            Before the safety factor, in the time unit of the model.
        """
        if self.massless:
            return torch.full((self.ne,), math.inf, dtype=self.dtype, device=self.dev)
        return Spring13.stable_dt_current(self, solver)

    def forces(self, s, dt):
        r"""Forces and moments at the end of the increment, added to ``s.fint`` and ``s.mint``

        Parameters
        ----------
        s : CrashSolver
            Reads ``X0``, ``u`` (time ``n + 1``), ``v`` and ``w`` (half step).
        dt : float
            Time increment, in the time unit of the model.
        """
        c1, c2 = self.c[:, 0], self.c[:, 1]
        x = s.X0 + s.u
        v21 = s.v[c2] - s.v[c1]
        w1, w2 = s.w[c1], s.w[c2]
        wbar, w21 = 0.5 * (w1 + w2), w2 - w1
        d = x[c2] - x[c1]
        dm = d - 0.5 * dt * v21
        L, Lm = d.norm(dim=1), dm.norm(dim=1)
        gx = torch.tensor([1., 0., 0.], dtype=self.dtype, device=self.dev)
        gy = torch.tensor([0., 1., 0.], dtype=self.dtype, device=self.dev)
        ex = torch.where((L <= 1e-15)[:, None], gx, d / torch.clamp(L, min=1e-300)[:, None])
        exm = torch.where((Lm <= 1e-15)[:, None], gx, dm / torch.clamp(Lm, min=1e-300)[:, None])
        yold = self.ey
        theta = (wbar * exm).sum(1) * dt
        eym = torch.where((Lm <= 1e-15)[:, None], gy, _frame_y(exm, yold, 0.5 * theta))
        ey = torch.where((L <= 1e-15)[:, None], gy, _frame_y(ex, yold, theta))
        ezm = torch.cross(exm, eym, dim=1)
        ez = torch.cross(ex, ey, dim=1)
        self.ey = ey
        st = self.st
        dold = st['d'].clone()
        dnew = dold.clone()
        dnew[:, 0] = L - self.L0
        dnew[:, 1] += ((v21 * eym).sum(1) - Lm * (wbar * ezm).sum(1)) * dt
        dnew[:, 2] += ((v21 * ezm).sum(1) + Lm * (wbar * eym).sum(1)) * dt
        dnew[:, 3] += (w21 * exm).sum(1) * dt
        dnew[:, 4] += (w21 * eym).sum(1) * dt
        dnew[:, 5] += (w21 * ezm).sum(1) * dt
        fold = st['f'].clone()
        xl0 = self.xl0
        f = torch.stack([law.update(dnew[:, j] / xl0, dold[:, j] / xl0, dt, st, j)
                         for j, law in enumerate(self._laws)], 1)
        f = f * self.active[:, None]
        self.eint = self.eint + ((dnew - dold) * (f + fold)).sum(1) * 0.5
        st['f'], st['d'] = f, dnew
        self.f, self.d = f, dnew
        ok = torch.ones_like(self.active)
        for j, law in enumerate(self._laws):
            ok = ok & (dnew[:, j] / xl0 <= law.p.dmax) & (dnew[:, j] / xl0 >= law.p.dmin)
        self.active = self.active & ok
        # nodal forces and moments
        Fx, Fy, Fz, Mx, My, Mz = f.unbind(1)
        F = Fx[:, None] * ex + Fy[:, None] * ey + Fz[:, None] * ez
        h = 0.5 * L
        M1 = Mx[:, None] * ex + (My - h * Fz)[:, None] * ey + (Mz + h * Fy)[:, None] * ez
        M2 = Mx[:, None] * ex + (My + h * Fz)[:, None] * ey + (Mz - h * Fy)[:, None] * ez
        index_add(s.fint, c1, -F)
        index_add(s.fint, c2, F)
        index_add(s.mint, c1, -M1)
        index_add(s.mint, c2, M2)


# ---------------------------------------------------------------------------------------------
def _num(tok, kind=float):
    tok = tok.strip()
    if not tok:
        return kind(0)
    return kind(float(tok.replace('d', 'e').replace('D', 'E')))


def _split(line, widths):
    out, k = [], 0
    for w in widths:
        out.append(line[k:k + w] if k < len(line) else '')
        k += w
    return out


def _law_cards(lines, functs):
    r"""SpringLaw from the three cards ``K C A B D`` / ``fct_ID1 H fct_ID2 fct_ID3 fct_ID4 _ DeltaMin
    DeltaMax`` / ``F E Ascale Hscale`` of ``/PROP/TYPE4`` and of each dof of ``/PROP/TYPE13``"""
    lines = list(lines) + [''] * 3
    K, C, A, B, D = (_num(t) for t in _split(lines[0], [20] * 5))
    t = _split(lines[1], [10, 10, 10, 10, 10, 10, 20, 20])
    f1, H, f2, f3, f4 = (_num(x, int) for x in t[:5])
    dmin, dmax = _num(t[6]), _num(t[7])
    F, E, As, Hs = (_num(x) for x in _split(lines[2], [20] * 4))
    if f4:
        raise NotImplementedError('spring fct_ID4 (h, Hscale)')
    fc = lambda i: None if i == 0 else (functs[i]['x'], functs[i]['y'])
    return SpringLaw(K=K, C=C, A=A, B=B, D=D, fct=fc(f1), H=H, fct2=fc(f2), fct3=fc(f3), E=E,
                     F=F, Ascale=As, dmin=dmin, dmax=dmax)


def springs_from_deck(deck):
    r"""Spring blocks of a deck read by :func:`crashproof.radioss.read_starter`

    Parameters
    ----------
    deck : crashproof.radioss.RadiossDeck
        The ``/SPRING``, ``/PROP/SPRING`` (``TYPE4``) and ``/PROP/SPR_BEAM`` (``TYPE13``) blocks
        are taken from ``deck.unknown`` (fixed format, input version 2017 or later), the part to
        property link from ``deck.parts`` and the curves from ``deck.functs``.

    Returns
    -------
    blocks : list of Spring4 and Spring13
        One block per part of springs.
    rot_nodes : (n,) int array
        Node indices (0-based) that need rotations (``Spring13`` nodes).

    Raises
    ------
    NotImplementedError
        For other spring properties and the unsupported options of :class:`SpringLaw`.
    """
    props, springs = {}, {}
    for u in deck.unknown:
        parts = u['keyword'].strip().split('/')[1:]
        if parts[0] == 'PROP' and parts[1] in ('SPRING', 'TYPE4', 'SPR_BEAM', 'TYPE13'):
            props[int(parts[2])] = ('4' if parts[1] in ('SPRING', 'TYPE4') else '13', u['lines'])
        elif parts[0] == 'SPRING':
            springs.setdefault(int(parts[1]), []).extend(l for l in u['lines'] if l.strip())
    blocks, rot = [], []
    for pid, lines in springs.items():
        prop = deck.parts[pid]['prop_ID']
        kind, pl = props[prop]
        rows = [[_num(t, int) for t in _split(l, [10] * 7)] for l in lines]
        ids = np.array([r[1:4] for r in rows], np.int64)
        conn = np.full(ids.shape, -1, np.int64)
        for k in range(3):
            m = ids[:, k] > 0
            if m.any():
                conn[m, k] = deck.node_index(ids[m, k])
        pl = list(pl) + [''] * 40
        if kind == '4':
            m_, _, sens, isflag, ileng = _split(pl[1], [20, 30, 10, 10, 10])
            if _num(sens, int):
                raise NotImplementedError('spring sensors')
            law = _law_cards(pl[2:5], deck.functs)
            blocks.append(Spring4(conn[:, :2], _num(m_), law, ileng=bool(_num(ileng, int))))
            blocks[-1].elem_id = np.array([r[0] for r in rows], np.int64)
            blocks[-1].part_id = pid
        else:
            t = _split(pl[1], [20, 20, 10, 10, 10, 10, 10, 10])
            mass, inertia = _num(t[0]), _num(t[1])
            skew_id, sens, ifail, ileng, ifail2 = (_num(t[k], int) for k in (2, 3, 5, 6, 7))
            if sens or ifail or ifail2:
                raise NotImplementedError('TYPE13 sensors / Ifail / Ifail2')
            if skew_id:
                raise NotImplementedError('TYPE13 skew_ID (pass skew= to Spring13)')
            laws = [_law_cards(pl[2 + 3 * j:5 + 3 * j], deck.functs) for j in range(6)]
            blocks.append(Spring13(conn, mass, inertia, laws, ileng=bool(ileng)))
            blocks[-1].elem_id = np.array([r[0] for r in rows], np.int64)
            blocks[-1].part_id = pid
            rot.extend(conn[:, :2].ravel().tolist())
    return blocks, np.unique(np.array(rot, np.int64))
