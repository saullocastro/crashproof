r"""
Kinematic joints of the general explicit solver (:mod:`crashproof.explicit.joints`)
===================================================================================

:class:`KJoint2` is the joint spring of OpenRadioss ``/PROP/KJOINT2`` (``/PROP/TYPE45``) on a
two-node ``/SPRING`` element: a penalty connection between two nodes, usually nodes of two
rigid bodies, that blocks the relative translations and rotations of the joint type with a
stiff spring and a critical damping, and leaves the others free or with a user spring and
damper:

======  ==============  ==============================================
Type    Joint           blocked (local axes)
======  ==============  ==============================================
1       spherical       dx, dy, dz
2       revolute        dx, dy, dz, ry, rz (free rotation about x)
3       cylindrical     dy, dz, ry, rz (free translation and rotation along x)
4       planar          dx, ry, rz
6       translational   dy, dz, rx, ry, rz (free translation along x)
7       Oldham          dx, rx, ry, rz
8       fixed           all
9       free            none
======  ==============  ==============================================

The universal joint (type 5, its own frame of two body-fixed axes) is not implemented.

The class is an element block of :class:`crashproof.explicit.solver.CrashSolver` (interface of
``notes/crash_solver_design.md``): its forces and moments are internal forces of its two nodes,
so that the rigid bodies owning the nodes collect them like any element force. No change of the
solver is needed.
"""
import numpy as np
import torch

from .rigid import expso3
from .determinism import index_add

__all__ = ['KJoint2', 'JOINT_BLOCKED']

#: blocked local dofs (dx, dy, dz, rx, ry, rz) of each joint type
JOINT_BLOCKED = {1: (1, 1, 1, 0, 0, 0), 2: (1, 1, 1, 0, 1, 1), 3: (0, 1, 1, 0, 1, 1),
                 4: (1, 0, 0, 0, 1, 1), 6: (0, 1, 1, 1, 1, 1), 7: (1, 0, 0, 1, 1, 1),
                 8: (1, 1, 1, 1, 1, 1), 9: (0, 0, 0, 0, 0, 0)}


def joint_frame(x1, x2, x3=None, x4=None, jtype=1, axes=None):
    r"""Local frame of a joint from its nodes (rows: unit axes in global axes)

    Parameters
    ----------
    x1, x2 : (3,) array_like
        Positions of the two joint nodes.
    x3, x4 : (3,) array_like, optional
        Positions of the third and fourth nodes of the ``/SPRING`` element.
    jtype : int
        Joint type.
    axes : (3, 3) array_like, optional
        Frame of a skew (``Skew_ID1``): columns are the unit axes in global axes; used when the
        nodes cannot define the frame.

    Returns
    -------
    (3, 3) ndarray
        Rows ``e_x, e_y, e_z``.

    Notes
    -----
    Frame rules of the Radioss Reference Guide (``/PROP/KJOINT2``: "the local skew is taken
    from the joint's nodes if possible, otherwise ``Skew_ID1``"); the axes agree with those
    measured on OpenRadioss to 1e-7 (case ``joint`` of ``verif/crash/conventions``), except for a
    spherical joint with two separate nodes, which has the global axes there. With a fourth node,
    `e_x` points from node 1 to node 3 and `e_y` lies in the plane of nodes 1, 3, 4
    (orthogonalised); with three nodes, `e_x` points from node 1 to node 3; with two separate nodes,
    from node 1 to node 2. In the last two cases `e_y` is the vector `(-a_y, a_x, 0)` when the
    largest component of `a = e_x` is not `z`, else `(0, a_z, -a_y)`, normalised, and `e_z = e_x
    \times e_y`. Two coincident nodes of a spherical or fixed joint without skew use the global
    axes.
    """
    x1, x2 = np.asarray(x1, float), np.asarray(x2, float)

    def ortho(ex):
        ex = ex / np.linalg.norm(ex)
        h = int(np.argmax(np.abs(ex)[::-1]))      # last index of the largest component
        h = 2 - h
        ey = np.array([-ex[1], ex[0], 0.]) if h < 2 else np.array([0., ex[2], -ex[1]])
        ey = ey / np.linalg.norm(ey)
        return np.array([ex, ey, np.cross(ex, ey)])

    L = np.linalg.norm(x2 - x1)
    if x4 is not None and x3 is not None:
        ex = np.asarray(x3, float) - x1
        ey = np.asarray(x4, float) - x1
        ex = ex / np.linalg.norm(ex)
        ez = np.cross(ex, ey)
        if np.linalg.norm(ez) < 0.2 * np.linalg.norm(ey):
            raise ValueError('joint frame: nodes 1, 3, 4 nearly collinear')
        ez = ez / np.linalg.norm(ez)
        return np.array([ex, np.cross(ez, ex), ez])
    if x3 is not None:
        return ortho(np.asarray(x3, float) - x1)
    if axes is not None:
        return np.asarray(axes, float).reshape(3, 3).T.copy()
    if L > 1e-10:
        return ortho(x2 - x1)
    if jtype in (1, 8, 9):
        return np.eye(3)
    raise ValueError('joint frame: type %d with coincident nodes needs a third node or a skew'
                     % jtype)


class KJoint2:
    r"""Penalty joint between pairs of nodes (OpenRadioss ``/PROP/KJOINT2``)

    Parameters
    ----------
    conn : (ne, 2) or (ne, 3) or (ne, 4) int array_like
        Nodes of each joint (0-based): nodes 1 and 2 (the connected bodies), optional nodes 3
        and 4 for the local frame (:func:`joint_frame`; ``-1`` = none).
    jtype : int
        Joint type (1-4, 6-9; table of the module docstring).
    kn : float
        Stiffness of the blocked translations (``Kn``, force/length). Must be positive: the
        automatic value of ``Kn = 0`` (computed by OpenRadioss from the masses, nodal
        stiffnesses and time step of the run) raises ``NotImplementedError``.
    scf : float, optional
        ``ScF``: the blocked rotations get the stiffness ``kn * max(scf, L0^2)``, ``L0`` the
        initial joint length (force x length per radian). Default 10 (the OpenRadioss default
        with ``Kn > 0``).
    cr : float, optional
        Critical damping factor of the blocked dofs (``Cr``). Default 0.05; 0 means 0.05 as in
        OpenRadioss; a negative value switches the damping off.
    k_free, c_free : sequence of 6 floats, optional
        Linear stiffness ``Kti``/``Kri`` and viscosity ``Cti``/``Cri`` of the free dofs (local
        dx, dy, dz, rx, ry, rz; ignored at blocked dofs). Default 0.
    axes : (3, 3) array_like, optional
        ``Skew_ID1`` frame (columns: unit axes in global axes) for joints whose nodes do not
        define the frame.
    name : str, optional
        Label used in messages.

    Attributes
    ----------
    E : (ne, 3, 3) tensor
        Local frames (rows: axes in global axes), time ``n``.
    D, TH : (ne, 3) tensors
        Relative displacement `E (x_2 - x_1) - E^0 (x_2^0 - x_1^0)` and relative rotation of
        node 2 with respect to node 1, local axes, time ``n``.
    F, M : (ne, 3) tensors
        Joint force and moment, local axes (positive: tension, the rotation of node 2
        relative to node 1 resisted).
    eint : (ne,) tensor
        Cumulative energy of the joint (elastic and damping work).

    Notes
    -----
    Joint spring of the Radioss Reference Guide (``/PROP/KJOINT2``: forces, blocked and free
    degrees of freedom, moment transfer). The update of the frame and of the relative rotation
    is derived here; a pendulum agrees with OpenRadioss to 1.6e-6 in the angle
    (``verif/crash/kinematics/or_kin_compare.py``). At every increment,
    with the half-step angular velocities `\omega_1, \omega_2`:

    - the frame turns with the mean rotation of the nodes, `E \leftarrow E
      \exp(\widehat{\Delta\theta})^T`, `\Delta\theta = \tfrac12(\omega_1 + \omega_2)\Delta t`;
    - the relative rotation is accumulated in the new frame, `\theta \mathrel{+}= E(\omega_2 -
      \omega_1)\Delta t` (an incremental rotation vector, exact for rotation about one axis);
    - the relative displacement is `D = E(x_2 - x_1) - D_0` with `D_0` the initial local
      vector (current positions at ``n + 1``); rates are the differences over the increment;
    - local force and moment, per dof `k`:

      .. math::
          F_k = K_k D_k + \left(c_k\sqrt{K_k\, m^*} + C_k\right)\dot D_k, \qquad
          M_k = K_k \theta_k + \left(c_k\sqrt{K_k\, I^*} + C_k\right)\dot\theta_k ,

      `K_k = K_n` (translations) or `K_n \max(ScF, L_0^2)` (rotations) and `c_k = C_r` at
      blocked dofs, `K_k, C_k` the user values and `c_k = 0` at free ones; `m^* = m_1 m_2 /
      (m_1 + m_2)` and `I^*` likewise, with `m_i, I_i` the mass and the mean principal inertia
      of the rigid body that owns node `i` (else the nodal mass and rotary inertia);
    - node 1 receives `E^T F` and `E^T(M + \tfrac12 D_\ell\times F)`, node 2 `-E^T F` and
      `-E^T(M - \tfrac12 D_\ell \times F)`, `D_\ell = E(x_2 - x_1)`: force and moment balance
      exactly.

    The joint has no mass. Its stable increment (:meth:`stable_dt_current`, evaluated every
    increment by the solver) is that of the damped two-mass oscillators of its springs on the
    effective masses of the nodes; :meth:`stable_dt` (before the masses are known) is
    infinite, so a model whose only blocks are joints takes its increment from them, but
    conventional mass scaling to a target (``model.dt_min_target``) does not see the joints.
    Rotations need rotational dofs at both nodes: :meth:`setup` gives them. A node that does
    not belong to a rigid body and whose dofs are not all prescribed needs a mass and a rotary
    inertia from an element or an added mass (``ValueError`` otherwise); a node with all
    translations (rotations) prescribed counts as an infinite mass (inertia).

    Not implemented: functions of the free dofs, stop displacements and angles, friction,
    sensors, initial angles from ``Skew_ID2``, the automatic ``Kn``, the universal joint.
    Not combined with selective mass scaling (``NotImplementedError``).

    References
    ----------
    Altair Engineering (2026). Radioss Reference Guide, Starter input ``/PROP/TYPE45
    (KJOINT2)``, and the Radioss help page "Spring Joint TYPE45 (/PROP/KJOINT2)".
    """

    def __init__(self, conn, jtype, kn, scf=10., cr=0.05, k_free=None, c_free=None, axes=None,
                 name='KJOINT2'):
        jtype = int(jtype)
        if jtype == 5:
            raise NotImplementedError('%s: universal joint (type 5) not implemented' % name)
        if jtype not in JOINT_BLOCKED:
            raise ValueError('%s: joint type %d' % (name, jtype))
        if not kn > 0:
            raise NotImplementedError('%s: automatic blocking stiffness (Kn = 0) not '
                                      'implemented: give Kn > 0' % name)
        c = np.asarray(conn, np.int64)
        c = c.reshape(1, -1) if c.ndim == 1 else c
        if c.shape[1] < 2 or c.shape[1] > 4:
            raise ValueError('%s: conn needs 2 to 4 nodes per joint' % name)
        self.conn = np.full((len(c), 4), -1, np.int64)
        self.conn[:, :c.shape[1]] = c
        self.ne = len(c)
        self.jtype = jtype
        self.kn, self.scf = float(kn), float(scf) if scf else 10.
        self.cr = 0.05 if cr == 0 else max(float(cr), 0.)
        self.k_free = np.zeros(6) if k_free is None else np.asarray(k_free, float).reshape(6)
        self.c_free = np.zeros(6) if c_free is None else np.asarray(c_free, float).reshape(6)
        self.axes = axes
        self.name = name

    # -----------------------------------------------------------------------------------------
    def setup(self, solver):
        r"""Frames, stiffnesses; rotational dofs at the joint nodes

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Raises
        ------
        NotImplementedError
            The model uses selective mass scaling.
        """
        if solver.model.ams is not None:
            raise NotImplementedError('%s: not combined with selective mass scaling' % self.name)
        dev, dt_ = solver.dev, solver.dtype
        self.dev, self.dtype, self.nn = dev, dt_, solver.nn
        X = solver.X0.cpu().numpy()
        E, L0 = [], []
        for c in self.conn:
            x3 = X[c[2]] if c[2] >= 0 else None
            x4 = X[c[3]] if c[3] >= 0 else None
            E.append(joint_frame(X[c[0]], X[c[1]], x3, x4, self.jtype, self.axes))
            L0.append(np.linalg.norm(X[c[1]] - X[c[0]]))
        E, L0 = np.asarray(E), np.asarray(L0)
        tt = lambda a: torch.as_tensor(a, dtype=dt_, device=dev)
        self.E = tt(E)
        self.n1 = torch.as_tensor(self.conn[:, 0], device=dev)
        self.n2 = torch.as_tensor(self.conn[:, 1], device=dev)
        solver.rot[self.n1] = True
        solver.rot[self.n2] = True
        x = solver.X0 + solver.u
        self.D0 = (self.E @ (x[self.n2] - x[self.n1])[:, :, None])[:, :, 0]
        blk = np.asarray(JOINT_BLOCKED[self.jtype], bool)
        K = np.zeros((self.ne, 6))
        K[:, :3] = np.where(blk[:3], self.kn, self.k_free[:3])
        K[:, 3:] = np.where(blk[3:], (self.kn * np.maximum(self.scf, L0 ** 2))[:, None],
                            self.k_free[3:])
        self.K = tt(K)
        self.crit = tt(np.where(blk, self.cr, 0.))
        self.C = tt(np.where(blk, 0., self.c_free))
        z = lambda: torch.zeros(self.ne, 3, dtype=dt_, device=dev)
        self.D, self.TH, self.F, self.M = z(), z(), z(), z()
        self.eint = torch.zeros(self.ne, dtype=dt_, device=dev)
        self.ehg = torch.zeros(self.ne, dtype=dt_, device=dev)
        self._mi = None

    def masses(self, scale):
        r"""No mass: zeros

        Parameters
        ----------
        scale : (ne,) tensor
            Mass factor of each element (mass scaling).

        Returns
        -------
        m : (nn,) tensor
            Nodal masses, in the mass unit of the model.
        Ir : (nn,) tensor
            Nodal rotary inertias, mass times length^2.
        """
        z = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        return z, z.clone()

    def stable_dt(self):
        r"""Infinite: the joint's increment needs the masses, see :meth:`stable_dt_current`"""
        return torch.full((self.ne,), float('inf'), dtype=self.dtype, device=self.dev)

    def _body_masses(self, solver):
        r"""Mass and inertia seen by each joint node; (2, ne) tensors ``m, I, ime, iIe``

        ``m, I``: the mass and mean principal inertia of the rigid body that owns the node, else
        the nodal values (the damping masses of OpenRadioss). ``ime, iIe``: inverse effective
        mass and inertia for the stable increment, ``1/M + |d|^2/J_min`` and ``1/J_min`` for a
        node at the offset ``d`` from the centre of a body, ``1/m`` and ``1/I`` for a free node.
        """
        owner = getattr(solver, 'rigid_owner', None)
        bodies = {getattr(r, 'id', None): r for r in solver.model.rigid if hasattr(r, 'Jp')}
        x = solver.X0 + solver.u
        out = [[], [], [], []]
        for nodes in (self.n1, self.n2):
            mm, ii = solver.mass[nodes].clone(), solver.Ir[nodes].clone()
            ime = 1. / mm
            iie = 1. / ii
            if owner is not None:
                for k, n in enumerate(nodes.tolist()):
                    b = bodies.get(int(owner[n]))
                    if b is not None:
                        mm[k] = b.M
                        ii[k] = float(b.Jp.mean())
                        jmin = float(b.Jp.min())
                        d2 = float(((x[n] - x[b.master]) ** 2).sum())
                        ime[k] = 1. / b.M + d2 / jmin
                        iie[k] = 1. / jmin
            for o, v in zip(out, (mm, ii, ime, iie)):
                o.append(v)
        return [torch.stack(o) for o in out]

    def _reduced(self, solver):
        r"""Masses and inertias of the two sides and the reduced ones (cached at first use)

        A node whose three translations (rotations) are prescribed counts as an infinite mass
        (inertia). Raises ``ValueError`` if another node has no mass or no rotary inertia.
        Returns ``ime, iIe`` (2, ne) and the reduced damping mass and inertia ``m*, I*`` (ne,).
        """
        if self._mi is None:
            m, I, ime, iIe = self._body_masses(solver)
            for k, nodes in enumerate((self.n1, self.n2)):
                pt, pr = solver.presc[nodes, :3].all(1), solver.presc[nodes, 3:].all(1)
                if bool((~pt & (m[k] <= 0)).any()) or bool((~pr & (I[k] <= 0)).any()):
                    raise ValueError('%s: a joint node without mass or rotary inertia (give it '
                                     'a rigid body, an element or an added mass)' % self.name)
                m[k] = torch.where(pt, torch.full_like(m[k], float('inf')), m[k])
                I[k] = torch.where(pr, torch.full_like(I[k], float('inf')), I[k])
                ime[k] = torch.where(pt, torch.zeros_like(ime[k]), ime[k])
                iIe[k] = torch.where(pr, torch.zeros_like(iIe[k]), iIe[k])
            ms = 1. / (1. / m[0] + 1. / m[1])
            Is = 1. / (1. / I[0] + 1. / I[1])
            self._mi = (ime, iIe, ms, Is)
        return self._mi

    def stable_dt_current(self, solver):
        r"""Stable increment of the two-mass oscillators of the blocked and free springs (ne,)

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Returns
        -------
        (ne,) tensor
            Time steps before the safety factor, in the time unit of the model.

        Notes
        -----
        `(2/\omega)(\sqrt{1 + \xi^2} - \xi)` (the stability limit of central differences with
        viscous damping) with the bound `\omega^2 \le \sum_k K_k (1/m_{1k} + 1/m_{2k})` (the
        trace of the stiffness times the inverse mass, over the six dofs; rotations with the
        inertias) on the effective masses of :meth:`_body_masses` (a node of a rigid body away
        from its centre moves under a force as a lighter mass, and its translations and
        rotations couple), and `\xi` the largest damping ratio of the joint damping on them.
        """
        ime, iIe, ms, Is = self._reduced(solver)
        w2, xi = 0., 0.
        for K, inv, mr, cr in ((self.K[:, :3], ime, ms, self.crit[:3]),
                               (self.K[:, 3:], iIe, Is, self.crit[3:])):
            iv = (inv[0] + inv[1])[:, None]
            w2 = w2 + (K * iv).sum(1)
            # damping ratio of the critical damping c sqrt(K m*) on the effective mass
            x = torch.nan_to_num(0.5 * cr * torch.sqrt(mr[:, None] * iv), nan=0., posinf=0.)
            xi = torch.maximum(torch.as_tensor(xi, dtype=self.dtype), x.max(1).values)
        return torch.where(w2 > 0, 2. / torch.sqrt(w2) * (torch.sqrt(1. + xi ** 2) - xi),
                           torch.full_like(w2, float('inf')))

    def forces(self, solver, dt):
        r"""Joint forces and moments at ``n + 1``; added to ``solver.fint``, ``solver.mint``

        Parameters
        ----------
        solver : CrashSolver
            Positions ``X0 + u`` (``n + 1``), half-step angular velocities ``w``.
        dt : float
            Increment, in s (``1e-300`` in the cycle 0 of the solver: no change of state).
        """
        _, _, ms, Is = self._reduced(solver)
        n1, n2 = self.n1, self.n2
        w1, w2 = solver.w[n1], solver.w[n2]
        E = self.E
        if dt > 1e-200:
            dth = 0.5 * (w1 + w2) * dt
            E = torch.stack([E[k] @ expso3(dth[k]).T for k in range(self.ne)])
            TH = self.TH + (E @ ((w2 - w1) * dt)[:, :, None])[:, :, 0]
        else:
            TH = self.TH
        x = solver.X0 + solver.u
        DL = (E @ (x[n2] - x[n1])[:, :, None])[:, :, 0]
        D = DL - self.D0
        rate = lambda new, old: (new - old) / dt if dt > 1e-200 else torch.zeros_like(new)
        vD, vT = rate(D, self.D), rate(TH, self.TH)
        K, C, cr = self.K, self.C, self.crit
        F = K[:, :3] * D + (cr[:3] * torch.sqrt(K[:, :3] * ms[:, None]) + C[:3]) * vD
        M = K[:, 3:] * TH + (cr[3:] * torch.sqrt(K[:, 3:] * Is[:, None]) + C[3:]) * vT
        if dt > 1e-200:
            self.eint = self.eint + 0.5 * (((D - self.D) * (F + self.F)).sum(1)
                                           + ((TH - self.TH) * (M + self.M)).sum(1))
            self.E, self.TH, self.D, self.F, self.M = E, TH, D, F, M
        h = 0.5 * torch.linalg.cross(DL, F)
        Et = E.transpose(1, 2)
        fg = (Et @ F[:, :, None])[:, :, 0]
        m1 = (Et @ (M + h)[:, :, None])[:, :, 0]
        m2 = (Et @ (M - h)[:, :, None])[:, :, 0]
        # forces acting on the nodes: node 1 +fg, m1; node 2 -fg, -m2 (fint is minus these)
        index_add(solver.fint, n1, -fg)
        index_add(solver.fint, n2, fg)
        index_add(solver.mint, n1, -m1)
        index_add(solver.mint, n2, m2)

    def history(self):
        r"""Local relative displacements, rotations, forces and moments (dict of ndarrays)"""
        c = lambda z: z.detach().cpu().numpy().copy()
        return dict(D=c(self.D), TH=c(self.TH), F=c(self.F), M=c(self.M), eint=c(self.eint))
