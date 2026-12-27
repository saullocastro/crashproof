r"""
Tied interface with rupture (:mod:`crashproof.explicit.tied_rupture`)
=====================================================================

:class:`TiedType2Rupture` is the ``/INTER/TYPE2`` of OpenRadioss with ``Spotflag`` 20, 21 or 22
("spotweld with failure", glue): each secondary node is tied to a point of its closest main
segment by a penalty spring whose force is limited by stress functions of the relative
displacement, and released when the relative displacement reaches the rupture criterion.

The law is that of the Radioss Reference Guide (``/INTER/TYPE2``, comment 6); the formulation
details that it does not give (how the tie force is built, its stiffness, the stress rate) are
chosen here and stated in the Notes of the class. OpenRadioss source code was not used.
"""
import math

import numpy as np
import torch

from .determinism import index_add
from .device_loads import Derived, FixedSum
from .joint_sum import joint_sum, largest_at_nodes
from .model import quad_segments
from .tied import project_nodes


def _interp(x, y, v):
    r"""Piecewise-linear table ``(x, y)`` at ``v`` (constant beyond the ends; a 1-point table is
    a constant)"""
    if len(x) == 1:
        return torch.full_like(v, float(y[0]))
    xt = torch.as_tensor(x, dtype=v.dtype, device=v.device)
    yt = torch.as_tensor(y, dtype=v.dtype, device=v.device)
    vc = v.clamp(float(x[0]), float(x[-1]))
    i = torch.searchsorted(xt, vc.contiguous(), right=True).clamp(1, len(x) - 1)
    x0, x1, y0, y1 = xt[i - 1], xt[i], yt[i - 1], yt[i]
    w = (vc - x0) / torch.where(x1 > x0, x1 - x0, torch.ones_like(x1))
    return y0 + w * (y1 - y0)


class TiedType2Rupture:
    r"""Penalty tied interface with stress-limited forces and rupture (``/INTER/TYPE2``,
    ``Spotflag`` 20-22)

    Parameters
    ----------
    secondary : (ns,) int array_like
        Secondary nodes (0-based).
    main : (nm, 4) int array_like
        Main segments (0-based; a triangle repeats its third node).
    sn, st : (x, y) pair of sequences
        Largest normal and tangential stress as functions of the normal and tangential relative
        displacement (``fct_IDsn``, ``fct_IDst``; abscissa in length / ``scale_dist``).
    k : float or (ns,) array_like
        Penalty stiffness of each tie, force / length (see Notes).
    sr : (x, y) pair of sequences, optional
        Stress factor as a function of the stress rate / ``scale_rate`` (``fct_IDsr``); ``None``:
        factor 1.
    rupt : {1, 2}, optional
        Rupture criterion: 1, `(\delta_N/\delta_{N,max})^2 + (\delta_T/\delta_{T,max})^2 \ge
        1`; 2 (default), `\delta_N \ge \delta_{N,max}` or `\delta_T \ge \delta_{T,max}`.
    dn_max, dt_max : float, optional
        ``Max_N_Dist``, ``Max_T_Dist``: relative displacements at rupture, in the length unit of
        the model. Default ``1e20``.
    isym : {0, 1}, optional
        1: asymmetric, only separation (tension) limits and breaks the normal part. Default 0.
    ifiltr : {0, 1}, optional
        1: the stresses of the limit are filtered, `\sigma \leftarrow \alpha\sigma + (1 -
        \alpha)\sigma_{old}`.
    alpha : float, optional
        Filter coefficient. Default 1.
    scale_stress, scale_rate, scale_dist : float, optional
        ``Fscalestress``, ``Fscalestr_rate``, ``Fscaledist`` (0 means 1).
    area : float, optional
        Area of a secondary node whose shells give none (``Area``), in the length unit squared.
    area_node : (ns,) array_like, optional
        Area of each secondary node, length^2 (default: :attr:`area`; the reader gives the quarter
        areas of the shells at the node, ``Spotflag`` 21).
    dsearch : float, optional
        Search distance of the projection. Default 0: per segment ``max(0.05 d, 0.6 (t_main +
        t_sec))`` (``d`` its longer diagonal), the OpenRadioss default of TYPE2.
    t_main, t_sec : float or (nm,) array_like, optional
        Thicknesses of the main segments and of the secondary side for the default search
        distance.
    name : str, optional
        Label used in messages.

    Attributes
    ----------
    f : (ns, 3) tensor
        Force of each tie on its secondary node (the main points get `-f`).
    dn, dtg : (ns,) tensors
        Normal (signed, + separation) and tangential relative displacement.
    sig_n, sig_t : (ns,) tensors
        Normal and tangential stress of the last increment (after the limit).
    active : (ns,) bool tensor
        ``False`` once a tie has broken (``t_fail`` its time).
    eint : (ns,) tensor
        Work done by the tie forces (internal energy of the interface: elastic energy of the
        springs plus the work dissipated by the limited sliding).

    Notes
    -----
    **Law** (Reference Guide, ``/INTER/TYPE2``, comment 6). With the stress `\sigma_N`,
    `\sigma_T` of the tie force over the area `A` of the secondary node, the limits

    .. math::
        \sigma_{N,max} = F_{scale}(\dot\sigma)\, f_{sn}(\delta_N / s_d), \quad
        \sigma_{T,max} = F_{scale}(\dot\sigma)\, f_{st}(\delta_T / s_d), \quad
        F_{scale}(\dot\sigma) = s_\sigma\, f_{sr}(\dot\sigma / s_r)

    and the reduction coefficients `Fac_N = \min(\sigma_{N,max}^2/\max(\sigma_N^2, 10^{-20}),
    1)`, `Fac_T` alike, which scale the normal and tangential parts of the force. The tie breaks
    (and is removed) at the criterion ``rupt``.

    **Formulation chosen here** (not stated by the Reference Guide): the tie force is an
    incremental penalty force, `f^{trial} = f^n - k\,\Delta\boldsymbol\delta` with
    `\boldsymbol\delta = (x_s - \sum_j H_j x_j) - \boldsymbol d_0` the relative displacement of
    the secondary node from its projection (shape functions `H_j` fixed at time 0, `\boldsymbol
    d_0` the initial offset), split along the current segment normal `n` into the normal and
    tangential parts, each multiplied by its `Fac` computed from the trial stress. Above the
    limit the transmitted stress is then `\sigma_{max}^2/\sigma^{trial}`, just below
    `\sigma_{max}`, and the tie slides: the force plateaus at `\sigma_{max} A`. This is what
    OpenRadioss computes on a lap joint (``verif/crash/connectors/tied/or_type2_rupture.py``:
    plateau `\sigma_{max} A` and rupture at ``Max_T_Dist``). The stress rate is that of the
    trial stress magnitude `\sqrt{\sigma_N^2 + \sigma_T^2}`. `\delta_N = \boldsymbol\delta\cdot
    n` with `n` oriented from the main segment to the secondary node at time 0 (a node on the
    segment: `\delta_N` counts in absolute value, as the Reference Guide states for ``Isym``);
    `\delta_T = |\boldsymbol\delta - \delta_N n|`. The stiffness `k` is a parameter; the reader
    takes `k = 0.1\,(k_s + k_m)/2` (``from_radioss.TYPE2_RUPTURE_STFAC``), a tenth of the mean
    nodal stiffness of the two sides (shell `E t`, the documented default of the penalty
    ``Spotflag`` 25). OpenRadioss does not document its stiffness for 20-22; the reduction
    gives the plateau `\sigma_{max} A` only while the force increment of an increment,
    `k\,\Delta\delta`, is small against `\sigma_{max} A` (otherwise the transmitted stress
    `\sigma_{max}^2/\sigma^{trial}` falls below `\sigma_{max}` and depends on the time step),
    which a soft tie ensures. Only translations are tied.

    The forces act on the secondary node (`f`) and on the main nodes (`-H_j f`); each secondary
    node keeps its own mass. Time step: `\Delta t \le 2/\sqrt{k (1/m_s + \sum_j H_j^2/m_j)}`, the limit of one tie on free masses,
    reduced by the other ties, the elements and the other joints at its nodes: :mod:`crashproof.explicit.joint_sum`.

    References
    ----------
    Altair Engineering, Radioss Reference Guide, ``/INTER/TYPE2`` (Spotflag 20-22, rupture card,
    comment 6), https://help.altair.com/hwsolvers/rad/topics/solvers/rad/inter_type2_starter_r.htm
    """

    dt_of_others = True             # evaluated after the elements at its nodes
    sum_alone = True                # the step of one tie on free masses is not a bound for the model

    def __init__(self, secondary, main, sn, st, k, sr=None, rupt=2, dn_max=1e20, dt_max=1e20,
                 isym=0, ifiltr=0, alpha=1., scale_stress=1., scale_rate=1., scale_dist=1.,
                 area=0., area_node=None, dsearch=0., t_main=0., t_sec=0., name='TYPE2 rupture'):
        if rupt not in (1, 2):
            raise ValueError('rupt must be 1 or 2')
        self.secondary = np.asarray(secondary, np.int64).ravel()
        if len(np.unique(self.secondary)) < len(self.secondary):
            raise ValueError('%s: repeated secondary nodes (each copy would add its own tie force)' % name)
        self.main = quad_segments(main)
        self.sn = (np.asarray(sn[0], float), np.asarray(sn[1], float))
        self.st = (np.asarray(st[0], float), np.asarray(st[1], float))
        self.sr = None if sr is None else (np.asarray(sr[0], float), np.asarray(sr[1], float))
        self.k_in = k
        self.rupt, self.dn_max, self.dt_max = int(rupt), float(dn_max), float(dt_max)
        self.isym, self.ifiltr, self.alpha = int(isym), int(ifiltr), float(alpha)
        self.scale_stress = float(scale_stress) or 1.
        self.scale_rate = float(scale_rate) or 1.
        self.scale_dist = float(scale_dist) or 1.
        self.area, self.area_node_in = float(area), area_node
        self.dsearch, self.name = float(dsearch), name
        self.t_main, self.t_sec = t_main, float(t_sec)

    # -----------------------------------------------------------------------------------------
    def setup(self, solver):
        r"""Project the secondary nodes and create the state of the ties

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Raises
        ------
        ValueError
            If a secondary node finds no main segment or has no area.
        """
        dev, dt_ = solver.dev, solver.dtype
        self.dev, self.dtype, self.nn = dev, dt_, solver.nn
        X0 = solver.X0.cpu().numpy()
        sec = self.secondary
        P = X0[self.main]
        diag = np.maximum(np.linalg.norm(P[:, 2] - P[:, 0], axis=1), np.linalg.norm(P[:, 3] - P[:, 1], axis=1))
        tm = np.broadcast_to(np.asarray(self.t_main, float), (len(self.main),))
        ds = np.full(len(self.main), self.dsearch) if self.dsearch > 0 else \
            np.maximum(np.maximum(0.05 * diag, 0.6 * (tm + self.t_sec)), 1e-12)
        iseg, H, _, _ = project_nodes(X0[sec], X0, self.main, ds)
        if (iseg < 0).any():
            raise ValueError('%s: secondary nodes %s find no main segment' % (self.name, sec[iseg < 0][:10].tolist()))
        tt = lambda a: torch.as_tensor(np.asarray(a), dtype=dt_, device=dev)
        self.ns = len(sec)
        self.sec = torch.as_tensor(sec, device=dev)
        self.seg = torch.as_tensor(self.main[iseg], device=dev)
        self.H = tt(H)
        an = np.full(self.ns, self.area) if self.area_node_in is None else np.asarray(self.area_node_in, float)
        an = np.where(an > 0, an, self.area)
        if (an <= 0).any():
            raise ValueError('%s: secondary nodes without area (give Area)' % self.name)
        self.A = tt(an)
        self.k = tt(np.broadcast_to(np.asarray(self.k_in, float), (self.ns,)).copy())
        self.d0 = self._offset(solver.X0)
        n0 = self._normal(solver.X0)
        side = (self.d0 * n0).sum(1)
        diag_t = tt(diag[iseg])
        self.side = torch.where(side.abs() > 1e-6 * diag_t, torch.sign(side), torch.zeros_like(side))
        z = lambda: torch.zeros(self.ns, dtype=dt_, device=dev)
        self.f = torch.zeros(self.ns, 3, dtype=dt_, device=dev)
        self.delta = torch.zeros(self.ns, 3, dtype=dt_, device=dev)
        self.dn, self.dtg, self.sig_n, self.sig_t, self.sig_eq = z(), z(), z(), z(), z()
        self.eint = z()
        self.active = torch.ones(self.ns, dtype=torch.bool, device=dev)
        self.t_fail = torch.full((self.ns,), math.nan, dtype=dt_, device=dev)
        self.ne = self.ns
        self._fn_old = torch.zeros(self.ns, 4, 3, dtype=dt_, device=dev)
        self._fs_old = torch.zeros(self.ns, 3, dtype=dt_, device=dev)

    def _offset(self, x):
        return x[self.sec] - (self.H[:, :, None] * x[self.seg]).sum(1)

    def _normal(self, x):
        P = x[self.seg]
        n = torch.linalg.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1])
        return n / n.norm(dim=1, keepdim=True).clamp_min(1e-300)

    def masses(self, scale):
        r"""Nodal masses of the ties: zero

        Parameters
        ----------
        scale : (ns,) tensor
            Mass factors (mass scaling). Not used.

        Returns
        -------
        m, Ir : (nn,) tensors
            Zeros.
        """
        z = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        return z, z.clone()

    def stable_dt(self):
        r"""Time steps at the start: no limit, the current ones are given by :meth:`stable_dt_current`

        Returns
        -------
        (ns,) tensor
            ``inf``.
        """
        return torch.full((self.ns,), math.inf, dtype=self.dtype, device=self.dev)

    def stable_dt_current(self, s):
        r"""Time steps of the penalty springs with the current nodal masses

        Parameters
        ----------
        s : CrashSolver
            The solver.

        Returns
        -------
        (ns,) tensor
            Time steps before the safety factor, in the time unit of the model; ``inf`` for broken
            ties.

        Notes
        -----
        `\Delta t = 2/\sqrt{\lambda}`, `\lambda = k\,(1/m_s + \sum_j H_j^2/m_j)`: the only non-zero
        eigenvalue of a spring between the secondary node and its projection. `\Delta t \le 2/\omega` is
        the limit of the central-difference scheme.
        """
        J = joint_sum(s)
        if J is not None:
            return J.steps(s, self.dt_conn, self.active)
        m = s.mass
        inv = lambda a: torch.where(a > 0, 1. / a.clamp_min(1e-300), torch.zeros_like(a))
        c = inv(m[self.sec]) + (self.H ** 2 * inv(m[self.seg])).sum(1)
        lam = self.k * c
        dt = 2. / torch.sqrt(lam.clamp_min(1e-300))
        return torch.where(self.active & (lam > 0), dt, torch.full_like(dt, math.inf))

    @property
    def dt_conn(self):
        r"""Secondary node and main nodes of each tie, (ns, 5) long tensor"""
        return torch.cat((self.sec[:, None], self.seg), 1)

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
        q = self.__dict__.get('_shared')
        if q is None:
            nd, inv = torch.unique(self.dt_conn, return_inverse=True)
            b = torch.cat((torch.ones_like(self.H[:, :1]), self.H.abs()), 1)
            q = self._shared = Derived(nodes=nd, inv=inv, b=b, add=FixedSum(inv.reshape(-1), len(nd)))
        k, m = torch.where(self.active, self.k, torch.zeros_like(self.k)), solver.mass.index_select(0, q.nodes)
        S = q.add((k[:, None] * q.b).reshape(-1))              # stiffness of all ties at each of the nodes
        c = torch.where(m > 0, S / m.clamp_min(1e-300), torch.zeros_like(m))
        lam = torch.where(self.active, (q.b * c[q.inv]).sum(1), torch.zeros_like(self.k))
        return largest_at_nodes(self.nn, self.dt_conn, torch.where(q.b > 0, lam[:, None], torch.zeros_like(q.b)))

    # -----------------------------------------------------------------------------------------
    def _limit(self, d, ds):
        r"""Largest stress (n,) for the relative displacement ``d`` of a direction"""
        return _interp(ds[0], ds[1], d / self.scale_dist)

    def forces(self, s, dt):
        r"""Tie forces at the current displacements, with limit and rupture, added to the internal forces

        Parameters
        ----------
        s : CrashSolver
            The solver.
        dt : float
            Time increment, in the time unit of the model.
        """
        x = s.X0 + s.u
        delta = self._offset(x) - self.d0
        n = self._normal(x) * torch.where(self.side != 0, self.side, torch.ones_like(self.side))[:, None]
        ddel = delta - self.delta
        ftr = self.f - self.k[:, None] * ddel
        act = self.active
        # stresses of the trial force (tie force on the secondary node: separation -> f.n < 0)
        fn = (ftr * n).sum(1)
        ftv = ftr - fn[:, None] * n
        sn_tr = fn.abs() / self.A
        st_tr = ftv.norm(dim=1) / self.A
        if self.ifiltr:
            a = self.alpha
            sn_tr = a * sn_tr + (1. - a) * self.sig_n
            st_tr = a * st_tr + (1. - a) * self.sig_t
        seq = torch.sqrt(sn_tr ** 2 + st_tr ** 2)
        dn = (delta * n).sum(1)
        dn_abs = torch.where(self.side != 0, dn, dn.abs())
        dtg = (delta - dn[:, None] * n).norm(dim=1)
        fs = self.scale_stress
        if self.sr is not None and dt > 0:
            rate = (seq - self.sig_eq).abs() / dt
            fs = fs * _interp(self.sr[0], self.sr[1], rate / self.scale_rate)
        dn_r = dn_abs.clamp_min(0.) if self.isym else dn_abs.abs()
        smax_n = fs * self._limit(dn_r, self.sn)
        smax_t = fs * self._limit(dtg, self.st)
        fac_n = torch.clamp(smax_n ** 2 / torch.clamp(sn_tr ** 2, min=1e-20), max=1.)
        fac_t = torch.clamp(smax_t ** 2 / torch.clamp(st_tr ** 2, min=1e-20), max=1.)
        if self.isym:
            # compression (f.n > 0 on the node: pushed back towards the main side) not limited
            fac_n = torch.where(fn > 0, torch.ones_like(fac_n), fac_n)
        f = (fac_n * fn)[:, None] * n + fac_t[:, None] * ftv
        f = f * act[:, None]
        # rupture
        if self.rupt == 1:
            broke = (dn_r / self.dn_max) ** 2 + (dtg / self.dt_max) ** 2 >= 1.
        else:
            broke = (dn_r >= self.dn_max) | (dtg >= self.dt_max)
        broke = act & broke
        f = torch.where(broke[:, None], torch.zeros_like(f), f)
        self.t_fail = torch.where(broke, torch.full_like(self.t_fail, s.t + dt), self.t_fail)
        self.active = act & ~broke
        self.sig_n = (f * n).sum(1).abs() / self.A
        self.sig_t = (f - (f * n).sum(1)[:, None] * n).norm(dim=1) / self.A
        self.sig_eq = seq
        self.f, self.delta, self.dn, self.dtg = f, delta, dn, dtg
        # nodal forces (external-like: added to fint with the opposite sign)
        Fm = -self.H[:, :, None] * f[:, None, :]                          # (ns, 4, 3) on main nodes
        index_add(s.fint, self.sec, -f)
        index_add(s.fint, self.seg.reshape(-1), -Fm.reshape(-1, 3))
        # work of the tie forces on the nodes (trapezoidal): minus the work of the forces they apply
        if dt > 0:
            du_s = s.v[self.sec] * dt
            du_m = s.v[self.seg] * dt
            w = 0.5 * ((f + self._fs_old) * du_s).sum(1) + 0.5 * ((Fm + self._fn_old) * du_m).sum((1, 2))
            self.eint = self.eint - w
        self._fs_old, self._fn_old = f, Fm

    def history(self):
        r"""Current state of the ties as numpy arrays

        Returns
        -------
        dict
            ``force`` (ns, 3), ``dn``, ``dt`` (normal and tangential relative displacement),
            ``sig_n``, ``sig_t`` (stresses) and ``failed`` (0 or 1), each (ns,), in the units of
            the model.
        """
        c = lambda a: a.detach().cpu().numpy().copy()           # the compiled block updates its arrays in place
        return dict(force=c(self.f), dn=c(self.dn), dt=c(self.dtg), sig_n=c(self.sig_n),
                    sig_t=c(self.sig_t), failed=c(~self.active).astype(np.uint8))
