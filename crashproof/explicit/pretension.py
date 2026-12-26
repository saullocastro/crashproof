r"""
Bolt pretension sections (:mod:`crashproof.explicit.pretension`)
================================================================

A :class:`PretensionSection` cuts a fastener (a bolt modelled with beams, springs, solids or a
:class:`~crashproof.explicit.fastener.Fasteners` connector) into two parts and gives the cut one
scalar degree of freedom, the *tightening adjustment* `\delta` (the change of length of the
fastener across the cut, positive when the fastener is shortened). As in the prescribed assembly
loads of Abaqus/Standard (Abaqus Analysis User's Guide 6.14, section 34.5.1, "Prescribed
assembly loads"), the run has two phases:

1. **load control** (``t < t_lock``): a preload force `F(t)` (``force`` times ``amplitude``)
   acts on `\delta`; the fastener shortens until the force carried across the cut, `T`, equals
   `F`. Damping of `\delta` (``damping_ratio`` or ``alpha``) and of the structure
   (:class:`~crashproof.explicit.damping.RayleighDamping` or
   :class:`~crashproof.explicit.damping.DynamicRelaxation` with ``tstop = t_lock``) makes this a
   quasi-static preload phase in the explicit run;
2. **lock** (``t >= t_lock``): `\delta` is fixed (the Abaqus ``*BOUNDARY, FIXED`` on the
   pre-tension node); the fastener is an ordinary deformable part and the force across the cut
   changes with the loading of the joint (crash phase).

A prescribed adjustment (``mode='adjust'``: `\delta(t)` = ``adjust`` times ``amplitude``, the
Abaqus ``*BOUNDARY`` on the pre-tension node) is also available.

Cuts
----
- :class:`ElementCut`: two-node elements (:class:`~crashproof.explicit.beam.Beam`,
  :class:`~crashproof.explicit.spring.Spring4` with mass, :class:`~crashproof.explicit.spring.Spring13`).
  The section is at the last node of the element, its normal from the first to the last node
  (the Abaqus convention for truss and beam elements).
- :class:`SurfaceCut`: solids (or any blocks with a connectivity) cut by a surface given by its
  nodes; the elements on the *underlying* side are those given, or those whose centroid lies on
  the side opposite to the normal.
- :class:`FastenerCut`: connectors of a :class:`~crashproof.explicit.fastener.Fasteners` block;
  `\delta` shortens the normal (local 3) relative displacement of the connector.

The section plugs into :class:`~crashproof.explicit.solver.CrashSolver` through the interface of
the rigid walls (``model.walls``: ``setup``, ``update_velocity``, ``update_acceleration``,
``work``); :func:`add_pretension` attaches it to a model before the solver is built, in front of
the damping objects.
"""
import math

import numpy as np
import torch

from .determinism import index_add
from .device_loads import AmplitudeTable, Derived, FixedSum, amplitude_why_not, hostprop, to_device_scalars
from .model import Amplitude

__all__ = ['ElementCut', 'SurfaceCut', 'FastenerCut', 'PretensionSection', 'add_pretension']

INF = math.inf


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if not n > 0:
        raise ValueError('zero normal')
    return v / n


def _conn_blocks(model):
    r"""Blocks of ``model`` with a 2-D numpy connectivity ``conn`` (not fasteners)"""
    out = []
    for b in model.blocks:
        c = getattr(b, 'conn', None)
        if isinstance(c, np.ndarray) and c.ndim == 2 and not hasattr(b, 'law'):
            out.append(b)
    return out


# ---------------------------------------------------------------------------------------------
class ElementCut:
    r"""Pretension sections at the last node of two-node elements (one section per element)

    Parameters
    ----------
    block : Beam, Spring4 or Spring13
        The block of the fastener elements (before the solver is built).
    elements : int or sequence of int
        Rows of the elements in ``block``; each gets its own section and adjustment.
    normal : (3,) or (k, 3) array_like, optional
        Normal of the sections. Default: from the first to the last node of each element.
    """

    kind = 'element'

    def __init__(self, block, elements, normal=None):
        self.block = block
        self.elements = np.atleast_1d(np.asarray(elements, np.int64))
        self.normal = normal

    def attach(self, model, ghost_of):
        r"""Give each cut element a ghost copy of its last node and re-connect the element to it

        Parameters
        ----------
        model : CrashModel
            The model, before its solver is built.
        ghost_of : callable
            ``ghost_of(node)`` creates a ghost of a node and returns its index.

        Returns
        -------
        int
            Number of sections.
        """
        b = self.block
        X = np.asarray(model.X0, float)
        conn = b.conn
        k = len(self.elements)
        masters = conn[self.elements, 1].copy()
        if self.normal is None:
            d = X[masters] - X[conn[self.elements, 0]]
            n = d / np.linalg.norm(d, axis=1, keepdims=True)
        else:
            n = np.broadcast_to(np.asarray(self.normal, float), (k, 3))
            n = n / np.linalg.norm(n, axis=1, keepdims=True)
        ghosts = []
        for i, e in enumerate(self.elements):
            g = ghost_of(int(masters[i]), new=True)
            conn[e, 1] = g
            ghosts.append(g)
        self.ghosts = np.asarray(ghosts, np.int64)
        self.masters = masters
        self.sec = np.arange(k)
        self.n = np.asarray(n, float)
        return k

    def k_estimate(self, solver):
        r"""Axial stiffness `EA/L` (beams) or the spring stiffness, per section

        Parameters
        ----------
        solver : CrashSolver
            The solver, for the device and the precision.

        Returns
        -------
        (k,) tensor or None
            Stiffness in force per length; ``None`` when the block does not give one.
        """
        b = self.block
        e = torch.as_tensor(self.elements, device=solver.dev)
        if hasattr(b, 'E') and hasattr(b, 'A') and hasattr(b, 'L0'):
            return (b.E * b.A[e] / b.L0[e]).to(solver.dtype)
        if hasattr(b, '_kdt'):
            return torch.broadcast_to(torch.as_tensor(b._kdt, dtype=solver.dtype, device=solver.dev),
                                      (b.ne,))[e]
        if hasattr(b, '_laws'):
            return torch.as_tensor(b._laws[0].kdt, dtype=solver.dtype, device=solver.dev) / b.xl0[e]
        return None


class SurfaceCut:
    r"""Pretension section of a solid fastener cut by a surface

    Parameters
    ----------
    nodes : array_like of int
        Nodes of the cutting surface (0-based).
    normal : (3,) array_like, optional
        Normal of the section, pointing away from the underlying elements. Default: the normal
        of the plane fitted through ``nodes``, oriented away from the centroid of ``elements``
        (required then).
    elements : dict or list of (block, rows), optional
        Underlying elements (one side of the cut). Default: of the elements that have a node in
        ``nodes``, those whose centroid lies on the side opposite to ``normal``.

    Notes
    -----
    Abaqus/Standard finds the underlying elements from the faces of the surface and from the
    elements that share faces with them (User's Guide 34.5.1); for a straight bolt cut by a
    plane the centroid test used here gives the same two groups. Shells or other elements that
    lie in the cutting plane (centroid on the plane) raise ``ValueError``.
    """

    kind = 'surface'

    def __init__(self, nodes, normal=None, elements=None):
        self.nodes = np.unique(np.asarray(nodes, np.int64))
        self.normal = normal
        self.elements = elements

    def attach(self, model, ghost_of):
        r"""Find the elements under the surface, create the ghosts of its nodes and re-connect them

        Parameters
        ----------
        model : CrashModel
            The model, before its solver is built.
        ghost_of : callable
            ``ghost_of(node)`` creates a ghost of a node and returns its index.

        Returns
        -------
        int
            Number of sections (1).
        """
        X = np.asarray(model.X0, float)
        S = self.nodes
        xs = X[S].mean(0)
        sel = []
        if self.elements is not None:
            items = self.elements.items() if isinstance(self.elements, dict) else self.elements
            for b, rows in items:
                sel.append((b, np.atleast_1d(np.asarray(rows, np.int64))))
        if self.normal is None:
            if not sel:
                raise ValueError('SurfaceCut: give the normal or the underlying elements')
            _, _, vt = np.linalg.svd(X[S] - xs)
            n = vt[2]
            cen = np.concatenate([X[b.conn[r]].mean(1) for b, r in sel]).mean(0)
            if np.dot(cen - xs, n) > 0:
                n = -n
        else:
            n = _unit(self.normal)
        inS = np.zeros(len(X), bool)
        inS[S] = True
        under = []
        for b in _conn_blocks(model):
            rows = np.nonzero(inS[np.clip(b.conn, 0, None)].any(1) & (b.conn >= 0).any(1))[0]
            if not len(rows):
                continue
            given = [r for bb, r in sel if bb is b]
            if sel:
                u = np.intersect1d(rows, np.concatenate(given)) if given else np.zeros(0, np.int64)
            else:
                c = b.conn[rows]
                cen = np.array([X[np.unique(ci[ci >= 0])].mean(0) for ci in c])
                side = (cen - xs) @ n
                h = np.array([np.ptp(X[np.unique(ci[ci >= 0])] @ n) for ci in c])
                if np.any(np.abs(side) <= 1e-6 * np.maximum(h, 1e-300)):
                    raise ValueError('SurfaceCut: elements with their centroid in the cutting '
                                     'plane; give the underlying elements')
                u = rows[side < 0]
            if len(u):
                under.append((b, u))
        if not under:
            raise ValueError('SurfaceCut: no underlying element')
        ghost = {}
        for i in S:
            ghost[int(i)] = ghost_of(int(i), new=True)
        for b, rows in under:
            c = b.conn[rows]
            m = inS[np.clip(c, 0, None)] & (c >= 0)
            c[m] = [ghost[int(v)] for v in c[m]]
            b.conn[rows] = c
        self.under = under
        self.masters = S.copy()
        self.ghosts = np.array([ghost[int(i)] for i in S], np.int64)
        self.sec = np.zeros(len(S), np.int64)
        self.n = n[None, :]
        return 1

    def k_estimate(self, solver):
        r"""Stiffness of one layer of underlying elements, `\sum_e E V_e / h_e^2` (an upper
        bound of the axial stiffness of the fastener at the cut)

        Parameters
        ----------
        solver : CrashSolver
            The solver, for the coordinates, the device and the precision.

        Returns
        -------
        tensor or None
            Stiffness in force per length; ``None`` when a material has no modulus ``E``.
        """
        n = torch.as_tensor(self.n[0], dtype=solver.dtype, device=solver.dev)
        k = torch.zeros((), dtype=solver.dtype, device=solver.dev)
        for b, rows in self.under:
            E = getattr(getattr(b, 'material', None), 'E', None)
            if E is None:
                return None
            c = torch.as_tensor(b.conn[rows], device=solver.dev)
            x = solver.X0[c.clamp_min(0)]
            z = x @ n
            h = (z.max(1).values - z.min(1).values).clamp_min(1e-300)
            V = getattr(b, 'V0', None)
            if V is None:
                return None
            k = k + (float(E) * V[torch.as_tensor(rows, device=solver.dev)].abs() / h ** 2).sum()
        return k.reshape(1)


class FastenerCut:
    r"""Pretension of connectors of a :class:`~crashproof.explicit.fastener.Fasteners` block

    Parameters
    ----------
    block : Fasteners
        The fastener block.
    connectors : int or sequence of int
        Connectors (rows of the block); each gets its own section. The adjustment shortens
        the normal (local 3) relative displacement: `f_3 = k_n (u_3 + \delta)`.
    """

    kind = 'fastener'

    def __init__(self, block, connectors):
        self.block = block
        self.elements = np.atleast_1d(np.asarray(connectors, np.int64))

    def attach(self, model, ghost_of):
        r"""Check the block; the cut acts inside the fastener law and creates no ghost nodes

        Parameters
        ----------
        model : CrashModel
            The model, before its solver is built.
        ghost_of : callable
            Not used.

        Returns
        -------
        int
            Number of sections, one per element.

        Raises
        ------
        TypeError
            The block has no fastener law.
        """
        self.ghosts = self.masters = np.zeros(0, np.int64)
        self.sec = np.zeros(0, np.int64)
        self.n = np.zeros((len(self.elements), 3))
        if not hasattr(self.block, 'law'):
            raise TypeError('FastenerCut needs a Fasteners block')
        return len(self.elements)

    def k_estimate(self, solver):
        r"""Normal stiffness ``law.kn`` of the fasteners

        Parameters
        ----------
        solver : CrashSolver
            The solver, for the device and the precision.

        Returns
        -------
        (k,) tensor
            Stiffness in force per length.
        """
        return torch.full((len(self.elements),), float(self.block.law.kn), dtype=solver.dtype,
                          device=solver.dev)


# ---------------------------------------------------------------------------------------------
class PretensionSection:
    r"""Bolt pretension: load-controlled tightening, then a locked length

    Parameters
    ----------
    cut : ElementCut, SurfaceCut or FastenerCut
        Where the fastener is cut (``k`` sections; one for a surface).
    force : float or (k,) array_like
        Preload force `F_0` (force units, tension positive). Default 0.
    amplitude : Amplitude, optional
        Time function of the force (or of the adjustment with ``mode='adjust'``). Default: a
        smooth step from 0 at ``t = 0`` to 1 at ``t_ramp``.
    t_ramp : float, optional
        Duration of the default smooth step. Default ``t_lock / 2`` (``0`` if ``t_lock`` is
        infinite: a constant force).
    t_lock : float, optional
        Time at which the adjustment is locked (default ``inf``: load control for the whole run).
    mode : {'force', 'adjust', 'locked'}
        ``'force'``: preload force `F(t) = F_0 a(t)` until ``t_lock``; ``'adjust'``: prescribed
        adjustment `\delta(t)` = ``adjust`` `a(t)` until ``t_lock``; ``'locked'``: `\delta` fixed
        at ``delta0`` from the start (hand-over of a preloaded state).
    adjust : float or (k,) array_like
        Adjustment of ``mode='adjust'`` (length units).
    delta0 : float or (k,) array_like
        Initial adjustment. Default 0. The ghost nodes start at ``master + delta0 n``; with a
        hand-over of a preloaded state, give the adjustment of the implicit run.
    damping_ratio : float
        Damping of `\delta` in the load-control phase as a fraction of critical, with the
        stiffness estimate of the cut (``cut.k_estimate``: `EA/L` of a beam, the spring or
        connector stiffness, one layer of solid elements). Default 0.
    alpha : float, optional
        Mass-proportional damping coefficient of `\delta` (1/time); replaces ``damping_ratio``.
    mass : float or (k,) array_like, optional
        Inertia of `\delta` (mass units). Default: the mass of the section nodes on both sides
        (element and surface cuts), `4 k_n \Delta t^2` (fastener cuts).
    name : str, optional
        Name of the history datasets (``<name>_force`` ...). Default ``pretension<i>``.

    Attributes
    ----------
    delta, delta_dot : (k,) tensors
        Adjustment and its rate (half step).
    T : (k,) tensor
        Force carried across the section (tension positive), at time ``n``.
    F : (k,) tensor
        Applied preload force (load control; ``nan`` once locked or with ``mode='adjust'``).
    work : float
        Work done on the structure by the adjustment, `\int T\,d\delta` (part of ``ALLWK``).
    t_locked : float
        Time at which the section was locked (``nan`` before).

    Notes
    -----
    **Kinematics** (element and surface cuts). The section nodes `m` are duplicated: the
    underlying elements are re-connected to *ghost* nodes `g` with

    .. math:: x_g = x_m + \delta\, n, \qquad v_g = v_m + \dot\delta\, n, \qquad \omega_g = \omega_m

    with `n` the normal of the section, fixed in the initial configuration (as Abaqus/Standard:
    "the normal is not updated when performing large-displacement analysis"). A positive
    `\delta` pulls the underlying part across the cut toward the other part: with both ends of the
    fastener held, it stretches the fastener (tension); a free fastener gets shorter by `\delta`.
    The ghost nodes carry no mass: their element masses and rotary inertias are moved to the
    master nodes at set-up, which keeps the nodal masses of the uncut model. Their net forces
    `f_g` (and moments) go to the master nodes; the force carried across the cut is

    .. math:: T = -\sum_g f_g \cdot n

    **Load control.** `\delta` is integrated with central differences as a degree of freedom of
    mass `M_\delta`:

    .. math:: M_\delta\,\ddot\delta = F(t) - T - \alpha M_\delta \dot\delta

    (the damping term implicit in the half-step velocity). In a static equilibrium `T = F`, the
    condition imposed by Abaqus/Standard with a concentrated load on the pre-tension node.
    `M_\delta` (default: the masses of the master nodes, which include the ghost masses) is a
    parameter of the transient only; it is not part of the kinetic energy of the structure.
    Since the stiffness of `\delta` is that of the elements at the ghost nodes, `M_\delta`
    of the nodes keeps the increment stable at the element time step.

    **Lock.** For ``t >= t_lock`` `\dot\delta = 0`: the ghost nodes move with their masters and
    the fastener keeps its adjusted length (Abaqus ``*BOUNDARY, FIXED`` on the pre-tension node).

    **Energy.** The work done on the structure by the adjustment, `W = \int T\, d\delta`
    (trapezoidal), is added to ``ALLWK`` (the solver adds the ``work`` of the objects in
    ``model.walls``): the internal energy of the elements includes the work of the ghost
    motion, so the balance ``ALLKE + ALLIE = ALLWK`` holds. The kinetic energy and the damping of
    `\delta` are not part of it (they act on `\delta` only).

    **Fastener cut.** The connector force becomes `f_3 = k_n (u_3 + \delta)`; `T` is the
    (damaged) connector force `f_3`, the connector's internal energy gets `\int f_3\, d\delta`.

    Restrictions: section nodes may not have prescribed dofs, be slaves of rigid bodies, RBE2,
    ties or of another section (``ValueError``); not combined with selective mass scaling.
    Contacts keep the original (master) nodes.

    **Device-time mode.** :meth:`update_velocity_dev` and :meth:`update_acceleration_dev` do the operations of the default mode with
    device scalars. The lock is a comparison of the time on the device, so it takes place in the same increment, and the host does
    not see it. A smooth amplitude (the default one) differs in the last bits
    (:class:`~crashproof.explicit.device_loads.AmplitudeTable`).

    References
    ----------
    Abaqus Analysis User's Guide 6.14, 34.5.1 "Prescribed assembly loads"; Abaqus Keywords
    Reference Guide 6.14, ``*PRE-TENSION SECTION``.
    OpenRadioss Reference Guide, ``/PRELOAD`` and ``/PRELOAD/AXIAL`` (Altair Engineering,
    help.altair.com/hwsolvers/rad), which apply the preload with a reduced element stiffness
    instead; see :func:`crashproof.explicit.from_radioss.model_from_radioss`.
    """

    device_hook = True                                         # device-time mode: hook_why_not
    work = hostprop('_wk', 'Work done on the structure by the adjustment (part of ``ALLWK``)')
    t_locked = hostprop('_tlk', 'Time at which the section was locked (``nan`` before)')

    #: the solver computes the initial accelerations through the hooks (ghost-node forces)
    needs_cycle0 = True
    #: first in ``model.walls`` (before damping): see :func:`add_pretension`
    hook_first = True

    def __init__(self, cut, force=0., amplitude=None, t_ramp=None, t_lock=INF, mode='force',
                 adjust=0., delta0=0., damping_ratio=0., alpha=None, mass=None, name=None):
        if mode not in ('force', 'adjust', 'locked'):
            raise ValueError(mode)
        self.cut = cut
        self.force0, self.adjust0, self.delta00 = force, adjust, delta0
        self.t_lock = float(t_lock)
        if amplitude is None:
            tr = (0.5 * self.t_lock if math.isfinite(self.t_lock) else 0.) if t_ramp is None else t_ramp
            amplitude = Amplitude('smooth', T=float(tr)) if tr > 0 else Amplitude('const')
        self.amplitude = amplitude
        self.mode = mode
        self.damping_ratio, self.alpha_in, self.mass_in = float(damping_ratio), alpha, mass
        self.name = name
        self.work = 0.
        self.attached = False

    # -----------------------------------------------------------------------------------------
    def attach(self, model):
        r"""Create the ghost nodes in ``model`` and re-connect the underlying elements

        Called by :func:`add_pretension`; changes ``model.X0`` (and ``rot``, ``v0``, ``w0``,
        ``added_mass``) and the connectivity ``conn`` of the cut blocks.

        Parameters
        ----------
        model : CrashModel
            The model, before its solver is built.

        Raises
        ------
        RuntimeError
            The section is already attached.
        """
        if self.attached:
            raise RuntimeError('section already attached')
        X0 = np.asarray(model.X0, float)
        nn0 = len(X0)
        if not hasattr(model, 'nn_nodes'):
            model.nn_nodes = nn0                # nodes of the model without the ghost nodes

        def ghost_of(m, new=True):
            new_nodes.append(m)
            return nn0 + len(new_nodes) - 1
        new_nodes = []
        self.k = self.cut.attach(model, ghost_of)
        new = new_nodes
        if new:
            mst = np.asarray(new, np.int64)
            model.X0 = np.concatenate([X0, X0[mst]])
            if model.rot is not None:
                r = np.asarray(model.rot, bool)
                model.rot = np.concatenate([r, r[mst]])
            for nm in ('v0', 'w0'):
                a = getattr(model, nm)
                if a is not None:
                    a = np.asarray(a, float)
                    setattr(model, nm, np.concatenate([a, a[mst]]))
            if model.added_mass is not None:
                model.added_mass = np.concatenate([np.asarray(model.added_mass, float),
                                                   np.zeros(len(mst))])
            # the ghosts start at master + delta0 n (reference geometry of the underlying
            # elements; the stress of a preloaded state comes with the hand-over)
            d0 = np.broadcast_to(np.asarray(self.delta00, float), (self.k,))
            model.X0[self.cut.ghosts] += (d0[self.cut.sec])[:, None] * self.cut.n[self.cut.sec]
        self.attached = True
        return self

    # -----------------------------------------------------------------------------------------
    def setup(self, s):
        r"""Move the ghost masses to the masters; state tensors

        Parameters
        ----------
        s : CrashSolver
            The solver.
        """
        dev, dt_ = s.dev, s.dtype
        c = self.cut
        tt = lambda a: torch.as_tensor(np.asarray(a, float), dtype=dt_, device=dev)
        k = self.k
        self.g = torch.as_tensor(c.ghosts, device=dev)
        self.m = torch.as_tensor(c.masters, device=dev)
        self.sec = torch.as_tensor(c.sec, device=dev)
        self.n = tt(c.n)
        b = lambda x: torch.broadcast_to(tt(x), (k,)).clone()
        self.F0 = b(self.force0)
        self.A0 = b(self.adjust0)
        self.delta = b(self.delta00)
        self.delta_dot = torch.zeros(k, dtype=dt_, device=dev)
        self.ddot = torch.zeros(k, dtype=dt_, device=dev)
        self.T = torch.zeros(k, dtype=dt_, device=dev)
        self.F = torch.full((k,), math.nan, dtype=dt_, device=dev)
        self.t_locked = 0. if self.mode == 'locked' else math.nan
        self._dt = 0.
        self._T_old = self.T.clone()
        self._d_old = self.delta.clone()
        if len(c.ghosts):
            g, m = self.g, self.m
            for r in s.model.rigid:
                for att in ('slaves', 'dep', 'secondary'):
                    try:
                        x = getattr(r, att, None)
                    except Exception:            # properties that do not apply to the object
                        x = None
                    if x is not None:
                        x = np.asarray(x.cpu() if isinstance(x, torch.Tensor) else x).ravel()
                        if np.isin(np.r_[c.ghosts, c.masters], x).any():
                            raise ValueError('%s: section nodes are slaves of a rigid body, RBE2 '
                                             'or tie' % self.name)
            if bool(s.presc[g].any()) or bool(s.presc[m].any()):
                raise ValueError('%s: section nodes with prescribed degrees of freedom' % self.name)
            if not hasattr(s, '_pretension_nodes'):
                s._pretension_nodes = torch.zeros(s.nn, dtype=torch.bool, device=dev)
            if bool(s._pretension_nodes[g].any()):
                raise ValueError('%s: ghost node in two sections' % self.name)
            s._pretension_nodes[g] = True
            if s.model.ams is not None:
                raise ValueError('pretension sections are not combined with selective mass scaling')
            self.mg = s.mass[g].clone()
            index_add(s.mass, m, self.mg)
            s.mass[g] = 0.
            Ig = s.Ir[g].clone()
            index_add(s.Ir, m, Ig)
            s.Ir[g] = 0.
            s.ke_mask[g] = False
            mm = torch.zeros(k, dtype=dt_, device=dev)
            um = torch.unique(m)
            # mass of the masters (incl. ghost masses) per section
            first = torch.zeros(s.nn, dtype=torch.long, device=dev)
            first[m] = self.sec
            index_add(mm, first[um], s.mass[um])
            self.Md = mm
            self.delta_ref = self.delta.clone()      # X_g = X_m + delta0 n
            s.u[g] = s.u[m]
            s.v[g] = s.v[m]
            s.w[g] = s.w[m]
        else:
            blk = c.block
            blk.pre_rows = torch.as_tensor(c.elements, device=dev)
            if getattr(blk, 'pre_delta', None) is None:
                blk.pre_delta = torch.zeros(blk.ne, dtype=dt_, device=dev)
            blk.pre_delta[blk.pre_rows] = self.delta
            self.Md = torch.full((k,), 4. * float(blk.law.kn) * s.dt ** 2, dtype=dt_, device=dev)
        if self.mass_in is not None:
            self.Md = b(self.mass_in)
        if self.alpha_in is not None:
            self.alpha = b(self.alpha_in)
        else:
            ke = c.k_estimate(s) if self.damping_ratio > 0 else None
            if self.damping_ratio > 0 and ke is None:
                raise ValueError('%s: no stiffness estimate for damping_ratio; give alpha' % self.name)
            self.alpha = (2. * self.damping_ratio * torch.sqrt(ke / self.Md) if ke is not None
                          else torch.zeros(k, dtype=dt_, device=dev))
        self.k_est = c.k_estimate(s)

    # -----------------------------------------------------------------------------------------
    def _state(self, t):
        r"""``'force'``, ``'adjust'`` or ``'locked'`` at time ``t``"""
        if self.mode == 'locked' or t >= self.t_lock * (1 - 1e-12):
            return 'locked'
        return self.mode

    def update_velocity(self, s, dtavg, dt=None):
        r"""Adjustment rate over the increment; velocities (and positions) of the ghost nodes

        Parameters
        ----------
        s : CrashSolver
            The solver.
        dtavg : float
            Mean of the current and the previous time increment, with which the adjustment rate is
            integrated (time unit of the model).
        dt : float, optional
            Time increment, in the time unit of the model. Default ``None``: 0.
        """
        dt = float(dt) if dt is not None else 0.
        self._dt = dt
        t0 = float(s.t)
        st = self._state(t0)
        if st == 'locked':
            if math.isnan(self.t_locked):
                self.t_locked = t0
            self.delta_dot = torch.zeros_like(self.delta)
        elif st == 'adjust':
            tgt = self.A0 * self.amplitude(t0 + dt)
            self.delta_dot = (tgt - self.delta) / dt if dt > 0 else torch.zeros_like(self.delta)
        else:
            ca = 0.5 * self.alpha * dtavg
            self.delta_dot = (self.delta_dot * (1. - ca) + dtavg * self.ddot) / (1. + ca)
        self._d_old = self.delta.clone()
        self.delta = self.delta + dt * self.delta_dot
        if len(self.cut.ghosts):
            self._move_ghosts(s)
        else:
            self.cut.block.pre_delta[self.cut.block.pre_rows] = self.delta

    def _move_ghosts(self, s):
        r"""Positions and velocities of the ghost nodes from their masters and the adjustment"""
        g, m, sec, n = self.g, self.m, self.sec, self.n
        s.u[g] = s.u[m] + (self._d_old - self.delta_ref)[sec, None] * n[sec]
        s.v[g] = s.v[m] + self.delta_dot[sec, None] * n[sec]
        s.w[g] = s.w[m]

    def update_acceleration(self, s, a, wd):
        r"""Transfer the ghost forces to the masters; force across the cut; `\ddot\delta`

        Parameters
        ----------
        s : CrashSolver
            The solver.
        a : (nn, 3) tensor
            Accelerations of the nodes, changed in place.
        wd : (nn, 3) tensor
            Angular accelerations of the nodes, 1/time^2, changed in place.
        """
        t1 = float(s.t) + self._dt
        if len(self.cut.ghosts):
            g, m, sec, n = self.g, self.m, self.sec, self.n
            um = torch.unique(m)

            def to_masters(x):
                add = torch.zeros_like(a)
                index_add(add, m, x)
                return add[um]

            def to_sections(x):
                T = torch.zeros(self.k, dtype=s.dtype, device=s.dev)
                index_add(T, sec, x)
                return T
            T = self._ghost_forces(s, a, wd, um, bool(s.rot[g].any()), to_sections, to_masters)
        else:
            blk = self.cut.block
            T = blk.f[blk.pre_rows, 2].clone()
        st = self._state(t1)
        if st == 'force':
            F = self.F0 * self.amplitude(t1)
            self.ddot = (F - T) / self.Md
            self.F = F
        else:
            self.ddot = torch.zeros_like(T)
            self.F = torch.full_like(T, math.nan)
        if len(self.cut.ghosts):
            a[g] = a[m] + self.ddot[sec, None] * n[sec]
            wd[g] = wd[m]
        if self._dt > 0:
            self.work += float((0.5 * (self._T_old + T) * (self.delta - self._d_old)).sum())
        self._T_old = T
        self.T = T

    def _ghost_forces(self, s, a, wd, um, rot, to_sections, to_masters):
        r"""Forces (and moments with ``rot``) of the ghost nodes to their masters (``um``: each once), in place in ``a`` and ``wd``;
        returns the force across the cut. ``to_sections`` and ``to_masters`` add the rows of the ghost nodes."""
        g, sec, n = self.g, self.sec, self.n
        fg = (s.fext + s.fcont - s.fint)[g]
        T = to_sections(-(fg * n[sec]).sum(1))
        msafe = torch.where(s.mass > 0, s.mass, torch.ones_like(s.mass))
        a[um] += to_masters(fg) / msafe[um, None]
        if rot:
            mg = (s.mext + s.mcont - s.mint)[g] * s.rot[g, None]
            Isafe = torch.where(s.Ir > 0, s.Ir, torch.ones_like(s.Ir))
            wd[um] += to_masters(mg) / Isafe[um, None] * s.rot[um, None]
        return T

    # --- device-time mode -------------------------------------------------------------------
    def device_why_not(self, model):
        r"""Reason why the section cannot run in the device-time mode

        Parameters
        ----------
        model : CrashModel
            The model.

        Returns
        -------
        str or None
            The reason, ``None`` if it can.
        """
        return amplitude_why_not(self.amplitude) if self.mode != 'locked' else None

    def start_dev(self, s):
        r"""Prepare the device-time mode: device scalars, the amplitude and the master nodes

        Parameters
        ----------
        s : CrashSolver
            The solver.
        """
        self._dt = self._dt if isinstance(self._dt, torch.Tensor) else float(self._dt)
        to_device_scalars(self, ('_wk', '_tlk', '_dt'), s)
        table = None
        if self.mode != 'locked':
            table = AmplitudeTable(s.dev, s.dtype)
            table.add(self.amplitude)
            table.build(1)
        um, i = torch.unique(self.m, return_inverse=True)
        self._at = Derived(table=table, um=um, rot=bool(s.rot[self.g].any()), to_sections=FixedSum(self.sec, self.k),
                           to_masters=FixedSum(i, len(um)))

    def _locked_dev(self, t):
        r"""Whether the section is locked at the time ``t``: ``bool``, or a device scalar with a finite ``t_lock``"""
        return self.mode == 'locked' or (t >= self.t_lock * (1 - 1e-12) if math.isfinite(self.t_lock) else False)

    def update_velocity_dev(self, s, dtavg, dt):
        r"""As :meth:`update_velocity`, without synchronisation

        Parameters
        ----------
        s : CrashSolver
            The solver.
        dtavg, dt : 0-d tensors
            Averaged increment and increment, in the time unit of the model.
        """
        self._dt, D = dt, self.__dict__
        t0 = s._t_dev()
        lock, zero = self._locked_dev(t0), torch.zeros_like(self.delta)
        if self._at.table is not None:
            self._at.table.evaluate([t0 + dt])
        if lock is True:
            rate = zero
        elif self.mode == 'adjust':
            rate = (self.A0 * self._at.table.A[0, 0] - self.delta) / dt
        else:
            ca = 0.5 * self.alpha * dtavg
            rate = (self.delta_dot * (1. - ca) + dtavg * self.ddot) / (1. + ca)
        if lock is not False:
            on = lock if torch.is_tensor(lock) else torch.ones((), dtype=torch.bool, device=s.dev)
            D['_tlk'] = torch.where(on & torch.isnan(D['_tlk']), t0, D['_tlk'])
            rate = torch.where(on, zero, rate)
        self.delta_dot = rate
        self._d_old = self.delta.clone()
        self.delta = self.delta + dt * self.delta_dot
        if len(self.cut.ghosts):
            self._move_ghosts(s)
        else:
            self.cut.block.pre_delta.index_copy_(0, self.cut.block.pre_rows, self.delta)

    def update_acceleration_dev(self, s, a, wd):
        r"""As :meth:`update_acceleration`, without synchronisation

        Parameters
        ----------
        s : CrashSolver
            The solver.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations of the nodes, changed in place.
        """
        g, m, sec, n, D = self.g, self.m, self.sec, self.n, self.__dict__
        q, ghosts = self._at, len(self.cut.ghosts) > 0
        if ghosts:
            T = self._ghost_forces(s, a, wd, q.um, q.rot, q.to_sections, q.to_masters)
        else:
            T = self.cut.block.f.index_select(0, self.cut.block.pre_rows)[:, 2]
        lock, none = self._locked_dev(s._t_dev() + self._dt), torch.full_like(T, math.nan)
        if self.mode != 'force' or lock is True:
            ddot, F = torch.zeros_like(T), none
        else:
            F = self.F0 * self._at.table.A[0, 0]
            ddot = (F - T) / self.Md
            if lock is not False:
                ddot, F = torch.where(lock, torch.zeros_like(T), ddot), torch.where(lock, none, F)
        self.ddot, self.F = ddot, F
        if ghosts:
            a[g] = a[m] + ddot[sec, None] * n[sec]
            wd[g] = wd[m]
        D['_wk'] = D['_wk'] + (0.5 * (self._T_old + T) * (self.delta - self._d_old)).sum()
        self._T_old, self.T = T.clone(), T

    def work_t(self):
        r"""The work as a device scalar (device-time mode)"""
        return self.__dict__['_wk']

    def kinetic_energy(self):
        r"""Kinetic energy of the section: zero, its ghost nodes have no mass

        Returns
        -------
        float
            0.
        """
        return 0.

    # -----------------------------------------------------------------------------------------
    def history(self):
        r"""``{'force', 'target', 'delta', 'delta_dot'}`` (k,) arrays and ``locked`` (bool)"""
        n = lambda x: x.detach().cpu().numpy().copy()
        return dict(force=n(self.T), target=n(self.F), delta=n(self.delta),
                    delta_dot=n(self.delta_dot), locked=not math.isnan(self.t_locked))

    def agent_probes(self, index, Probe):
        r"""History datasets ``<name>_force`` (force across the cut), ``<name>_target`` (applied
        preload force, nan once locked), ``<name>_delta`` (adjustment) and ``<name>_work``

        Parameters
        ----------
        index : int
            Number of the section, for the name of an unnamed one.
        Probe : type
            The class :class:`~crashproof.explicit.agent_output.Probe`.

        Returns
        -------
        list of Probe
            The four histories.
        """
        pre = self.name or 'pretension%d' % index
        n = lambda x: x.detach().cpu().numpy()
        if self.k == 1:
            f = lambda x: float(x[0])
            sh, key = (), True
        else:
            f = n
            sh, key = (self.k,), False
        return [Probe(pre + '_force', lambda s: f(self.T), 'force',
                      'force across the pretension section (tension +)', key=key, shape=sh),
                Probe(pre + '_target', lambda s: f(self.F), 'force',
                      'applied preload force (nan when locked)', key=False, shape=sh),
                Probe(pre + '_delta', lambda s: f(self.delta), 'length',
                      'tightening adjustment (shortening +)', key=key, shape=sh),
                Probe(pre + '_work', lambda s: float(self.work), 'energy',
                      'work of the adjustment on the structure (in ALLWK)', key=False)]


def add_pretension(model, *sections):
    r"""Attach pretension sections to a model (before the solver is built)

    Creates the ghost nodes, re-connects the underlying elements and inserts the sections in
    ``model.walls`` before the damping objects (:func:`~crashproof.explicit.damping.add_damping`)
    and rigid walls: the ghost forces go to the master nodes before the damping acts on their
    accelerations. Unnamed sections get ``pretension<i>``.

    Parameters
    ----------
    model : CrashModel
        The model, before its solver is built.
    *sections : PretensionSection
        The sections.

    Returns
    -------
    list of PretensionSection
    """
    i0 = sum(isinstance(w, PretensionSection) for w in model.walls)
    k = 0
    while k < len(model.walls) and getattr(model.walls[k], 'hook_first', False):
        k += 1
    for j, sct in enumerate(sections):
        if sct.name is None:
            sct.name = 'pretension%d' % (i0 + j)
        sct.attach(model)
        model.walls.insert(k + j, sct)
    return list(sections)
