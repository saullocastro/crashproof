r"""
Selective mass scaling (:mod:`crashproof.explicit.ams`)
=======================================================

:class:`AMS` adds to the lumped mass matrix a non-diagonal mass per element that lowers the
highest element frequencies to a target time step while leaving rigid-body translations, and so
the total mass, unchanged (selective mass scaling, the OpenRadioss keywords ``/AMS`` and
``/DT/AMS``). The accelerations then follow from a linear system with the scaled mass matrix,
solved every increment by a Jacobi-preconditioned conjugate-gradient method. All operations are
element-by-element products and segmented sums over the nodes: no sparse matrix is assembled,
and the same code runs on the CPU and the GPU.

The model hook (:class:`crashproof.explicit.model.CrashModel` ``ams``), called by
:class:`crashproof.explicit.solver.CrashSolver`, is

- ``setup(solver)``: element data, initial added masses, scaled rotary inertias and the first
  increment ``solver.dt``;
- ``next_dt(solver)``: the increment of the next step (called by
  :meth:`~crashproof.explicit.solver.CrashSolver.next_dt`);
- ``accelerations(solver, fnet, mnet, dt, acc) -> (a, wd)``: in place of the lumped-mass
  division, at ``t = 0`` and in every increment;
- ``coupling_force()``: the force of the added mass on the nodes, `-\Delta\mathbf M \mathbf a`,
  which the solver keeps in ``solver.fadd`` and the rigid bodies add to the forces of their
  nodes;
- ``reactions(solver, a, fnet)``: the reactions at the prescribed translations,
  `(\hat{\mathbf M}\mathbf a - \mathbf f)_i`;
- ``kinetic_energy_added(v)``: the kinetic energy of the added mass, part of ``ALLKE``.
"""
import math
import warnings

import numpy as np
import torch

from .determinism import index_add
from .joint_sum import start_joints
from .rigid import contact_masses


def _cross(a, b):
    return torch.linalg.cross(a, b)


def touch_dt(solver, last=None):
    r"""Time step that the contacts need when their pairs in reach touch (:meth:`AMS.touch_dt`)

    Parameters
    ----------
    solver : CrashSolver
        The solver, at the end of an increment.
    last : tuple, optional
        The last result, returned again as long as no contact has searched its pairs since. Default ``None``.

    Returns
    -------
    tuple
        The numbers of the searches, and the time step before the safety factor (``inf`` without a pair in reach).
    """
    cs = [c for c in solver.model.contacts if hasattr(c, 'touch_stiffness')]
    key = tuple(int(c.inc_build) for c in cs)
    if last is not None and last[0] == key:
        return last
    d = math.inf
    if cs:
        k = sum(c.touch_stiffness(solver) for c in cs)
        on = k > 0.
        if bool(on.any()):
            d = float(torch.sqrt(2. * contact_masses(solver)[on] / k[on]).min())
    return key, d


class AMS:
    r"""Selective (advanced) mass scaling with a conjugate-gradient solve per increment

    Parameters
    ----------
    dtmin : float
        Target time step `\Delta t_{min}` (OpenRadioss ``/DT/AMS`` field ``Tmin``), in the time
        unit of the model: the increment of the analysis wherever the elements of the scaled
        blocks are the limit.
    tsca : float, optional
        Time-step scale factor `f` of the scaled elements (``/DT/AMS`` field ``Tsca``). Default
        ``None``: ``model.dt_factor`` (OpenRadioss uses the ``/DT`` factor when ``Tsca`` is 0).
    tol : float, optional
        Convergence tolerance on the squared residual, relative to the squared residual of the
        initial (Jacobi) guess: the iterations stop when
        `\|r_k\|^2 \le \mathrm{tol}\, \|r_0\|^2`. Default 1e-5: displacement errors below 0.2 % for 40 % to 55 % more iterations than with
        1e-3, the default of OpenRadioss, which gave up to 5 % (table in the Notes).
    niter : int, optional
        Maximum number of iterations per increment (default 1000, the OpenRadioss default),
        limited to the number of unknowns.
    res_floor : float, optional
        No iteration when `\|r_0\|^2` is below this value, in force squared units of the model
        (OpenRadioss: 1e-10). Default 1e-10.
    blocks : sequence of int, optional
        Indices into ``model.blocks`` of the scaled blocks. Default ``None``: all blocks
        with elements (gravity is a block without).
    elements : dict, optional
        ``{block index: (ne,) bool array}``: the scaled elements of a block (a part selection,
        as the part group of ``/AMS``). Default: all elements of the scaled blocks.
    update : bool, optional
        Recompute the added masses every increment from the element time steps on the current
        geometry (blocks with ``stable_dt_current``), as OpenRadioss does; the added mass of an
        element never decreases. Default True. False: initial geometry only.
    rotary : bool, optional
        Scale the rotary inertias of the nodes of scaled shells so that the rotations are stable
        at the target time step (OpenRadioss nodal treatment of the rotations). Default True.
    contact_dt : bool, optional
        Limit the increment to what the contacts need (Notes, "Contacts"). Default True. False: element time steps only, as OpenRadioss
        under ``/DT/AMS`` without an interface time-step option; a warning then says once when the increment is too long for a contact.

    Attributes
    ----------
    dmel : list of (ne,) tensors
        Added element mass `\Delta m_e` of each scaled block.
    iters, iters_total : int
        Conjugate-gradient iterations of the last increment and of the whole run.
    res0, res : float
        Squared residuals of the initial guess and at exit, last increment.
    converged : bool
        Last solve met the tolerance (False: stopped at ``niter``).
    work : float
        Kinetic energy that the added mass has gained by its own change (growth, deletion of elements) and by prescribed velocities that
        overwrite others; part of ``ALLWK``.
    dt_touch : float
        Limit of the contacts for the current increment, with the safety factor.

    Notes
    -----
    **Added mass.** For an element ``e`` of a scaled block with the nodal mass share `m_e`
    (lumped element mass divided by the number of nodes; for a triangle the smallest nodal share)
    and the time step `\Delta t_e` of its stiffness estimate `k_e = 2 m_e / \Delta t_e^2`, the
    added mass that brings the element time step to the target is given below. For solids
    `\Delta t_e` is the element time step of the block (before the safety factor); for shells
    it is that step computed with the plane-stress modulus `E/(1-\nu^2)` in place of the
    modulus of the block's wave speed (``wave_speed``, `\sqrt{E/\rho}` by default), i.e. the
    block step times `\sqrt{1-\nu^2}`, which is the stiffness estimate of OpenRadioss under
    ``/DT/AMS`` (checked on its element time steps). Then

    .. math::
        \Delta m_e = \max\Big(\Delta m_e^{old},\;
        2 m_e \big[(\Delta t^* / \Delta t_e)^2 - 1\big]\Big), \qquad
        \Delta t^* = \Delta t_{min} / f,

    so that `f \sqrt{(2 m_e + \Delta m_e)/k_e} = \Delta t_{min}`. The added mass matrix of the
    element over its `n` node slots is

    .. math::
        \Delta\mathbf M_e = \kappa_e\,(n\,\mathbf I - \mathbf 1\mathbf 1^T), \qquad
        \kappa_e = \Delta m_e / 6 \text{ (shells, 3 and 4 nodes)}, \quad
        \kappa_e = \Delta m_e / (2 n) \text{ (solids)},

    applied to each translation direction. Its rows sum to zero: a rigid translation
    `\ddot{\mathbf u} = \mathbf 1 \otimes \mathbf g` gives `\Delta\mathbf M_e \ddot{\mathbf u} = 0`,
    so rigid-body translations, the total mass and the linear momentum are those of the lumped
    mass `\mathbf M`, and only the deformation modes of the element become heavier (their
    eigenvalues are `n \kappa_e`). The form is that of Olovsson et al. (2005); the factors
    `\kappa_e` and the update rule are the conventions of OpenRadioss (``/AMS``, ``/DT/AMS``).
    A two-node element with `\kappa_e = \Delta m_e / 4` reaches exactly
    `2/\omega_{max} = \Delta t^*`; the shell factor 1/6 adds a little more than this bound
    requires.

    **Accelerations.** With `\hat{\mathbf M} = \mathbf M + \sum_e \Delta\mathbf M_e` the
    accelerations solve `\hat{\mathbf M}\,\mathbf a = \mathbf f` (`\mathbf f` = external +
    contact - internal forces). The product `\hat{\mathbf M}\mathbf x` is evaluated element by
    element, `(\Delta\mathbf M_e \mathbf x_e)_a = \kappa_e (n\,\mathbf x_a - \sum_b \mathbf x_b)`,
    and scattered to the nodes by a segmented sum over the node-sorted element slots
    (deterministic, no atomics). The diagonal `\hat M_{ii} = M_i + \sum_e \kappa_e (n c_{ei} -
    c_{ei}^2)` (`c_{ei}` the number of slots of node ``i`` in ``e``) is the Jacobi
    preconditioner; the initial guess is `\mathbf a_0 = \mathrm{diag}(\hat{\mathbf M})^{-1}
    \mathbf f` and the conjugate-gradient iterations (Hestenes and Stiefel 1952) stop on the
    criterion of ``tol`` or after ``niter`` iterations (both as in OpenRadioss).
    The added mass has no resultant in an exact solution. The residual that is left changes the total momentum by an error of the order of
    `\sqrt{\mathrm{tol}}` of the largest impulse (small free assembly, 84 increments: 2.5e-3 with ``tol = 1e-4``, 3.7e-5 with 1e-8).
    Largest relative error of the displacements against ``tol = 1e-12``, and iterations per increment, for that assembly and for a
    projectile on a plate, each at 2 and 6 times the element time step:

    ========  ==============================  =======================
    ``tol``   error of the displacements      iterations
    ========  ==============================  =======================
    1e-3      5.4e-3, 6.1e-3, 2.0e-2, 5.4e-2  5.2, 12.1, 8.9, 31.3
    1e-4      1.5e-3, 3.1e-3, 6.3e-3, 1.3e-2  6.5, 15.2, 11.5, 39.1
    1e-5      5.0e-4, 1.7e-3, 1.8e-3, 1.7e-3  7.2, 17.9, 13.9, 45.0
    1e-6      1.5e-4, 1.1e-3, 4.8e-4, 8.1e-4  8.0, 20.0, 16.8, 47.4
    1e-8      1.0e-5, 2.5e-5, 4.8e-5, 4.9e-5  9.9, 26.0, 16.5, 48.5
    ========  ==============================  =======================

    The energy balance hardly shows this error.

    **Constraints.** Prescribed translational dofs (``solver.presc``) are eliminated: their
    accelerations (argument ``acc``) enter the right-hand side through the coupling terms, and
    the reaction is the one of the scaled mass, `(\hat{\mathbf M}\mathbf a - \mathbf f)_i`
    (:meth:`reactions`). Rigid bodies whose nodes belong to scaled elements enter the system
    with their six accelerations
    (`\mathbf a_i = \mathbf A + \dot{\boldsymbol\omega} \times \mathbf r_i +
    \boldsymbol\omega \times (\boldsymbol\omega \times \mathbf r_i)`), with the body mass and
    inertia tensor and the gyroscopic term of :mod:`crashproof.explicit.rigid`; prescribed
    master dofs are eliminated. OpenRadioss also projects the rigid bodies inside its
    conjugate gradient, but only with the master translation. After the solve the force of the
    added mass on the nodes, `-\Delta\mathbf M \mathbf a` (:meth:`coupling_force`), is kept
    by the solver in ``solver.fadd``; the rigid-body update adds it to the forces of its nodes
    and so reproduces the accelerations of the solve (exactly at convergence). Its sum over all
    nodes is zero (the rows of `\Delta\mathbf M` sum to zero), so the linear momentum balance
    is that of the external, contact and internal forces.

    **Rigid walls** (:mod:`crashproof.explicit.rwall`) act on the half-step velocities after the update. The nodes in contact get the
    impulses `\mathbf J` that give them the velocity of the wall law, and all nodes the velocities of
    `\hat{\mathbf M}\,\Delta\mathbf v = \mathbf J` (:meth:`wall_impulse`), so the added mass between a stopped node and its neighbours
    takes part in the impact. For two nodes of mass `m` joined by `\kappa`, of which one with velocity `v` is stopped, the other changes
    by `-v \kappa / (m + \kappa)`. Stopping the node alone would raise the kinetic energy for `\kappa > m`. A node that only the added
    mass would pull to the wall is released. Limits: the friction filter (``ifq``) is not applied; several walls act one after the other;
    elements at nodes of rigid bodies are left out of the impulse, and wall nodes of a rigid body keep the rule of the lumped mass.

    **Damping.** The forces of :class:`~crashproof.explicit.damping.RayleighDamping` and
    :class:`~crashproof.explicit.damping.DynamicRelaxation` are on the right-hand side, with `\mathbf C = \alpha \mathbf M` of the lumped
    mass: `(\hat{\mathbf M} + \tfrac12 \Delta t\, \mathbf C)\,\mathbf a = \mathbf f + \mathbf f_d`. The added mass is not damped.

    **Rotations.** The rotational dofs of shells are not in the system (diagonal rotary
    inertia, as in OpenRadioss). Their inertia is raised so that they are stable at the target
    step: with the element rotational stiffness estimate `k_{r,e} = k_e \rho_e`, where
    `\rho_e` is the ratio of rotary inertia to mass of the element lumping (`A/9 + t^2/12` for
    the Belytschko-Tsay shell, `(A + t^2)/12` for QEPH, `2A/9 + t^2/12` for the triangle;
    thickness `t`, area `A`), summed at the nodes, `I_i = \max(I_i,\, \tfrac12 k_{r,i}
    (\Delta t^*)^2 \cdot 1.00001)` (the nodal rule of OpenRadioss for ``/DT/AMS``, whose
    rotational stiffness of an element has the same ratio to its translational one). This adds
    rotary inertia only, not mass.

    **Time step.** The element time step of a scaled element is
    `f\,\Delta t_e \sqrt{1 + \Delta m_e/(2 m_e)}` (`= \Delta t_{min}` once scaled), of an
    unscaled one `f\,\Delta t_e`, of the other blocks ``model.dt_factor`` `\Delta t_e`; the
    increment is the smallest of these and, with ``contact_dt``, of the limit of the contacts.

    **Contacts.** The added mass does not resist a motion that a patch of elements has in common, so a contact spring still acts on the
    lumped masses of its nodes. Its force at the first touch lasts a whole increment. A node that enters a spring with
    `r = \Delta t / \Delta t_c`, `\Delta t_c = 2\sqrt{m/k}`, can leave it with up to `(4 r^2 - 1)^2` times its energy: 9 times at `r = 1`
    and 225 times at `r = 2`. A shorter increment after the touch comes too late. With ``contact_dt`` the increment is therefore
    limited before the touch: the pairs that can touch in the next increment are searched, their stiffnesses are summed at the nodes,
    and the increment is ``model.dt_factor`` times the smallest `\sqrt{2 m_i / k_i}`. It grows by at most 2 % from one increment to the next,
    because abrupt changes feed energy to vibrations. The increment returns to the target when no pair is in reach.

    While a contact of full stiffness is in reach, the increment is then about that of the contact, and selective mass scaling
    gains little. With ``contact_dt=False`` the result can be wrong without a sign in the energy balance: a plate that fell flat on another
    with 10 m/s left with 206 m/s at 8 times the element time step, and ``ALLCT`` became negative by the energy gained. A clearly
    negative ``ALLCT`` is the sign to look for.

    **Kinetic energy.** The kinetic energy of the scaled mass is
    `\tfrac12 \mathbf v^T \hat{\mathbf M} \mathbf v`; :meth:`kinetic_energy_added` returns the
    part `\tfrac12 \mathbf v^T \Delta\mathbf M \mathbf v` beyond the lumped mass, which the
    solver adds to ``ALLKE`` (with the full-step velocity), as OpenRadioss includes it in its
    kinetic energy. It is not zero for an initial velocity field that is not a rigid motion.

    **Energy balance.** ``ALLKE + ALLIE + ALLCT - ALLWK`` can be judged as without mass scaling. Its error is the term
    `\tfrac18 \Delta t^2\, \mathbf a^T \hat{\mathbf M} \mathbf a` of central differences between the start and the end, which is of second order
    in the increment and does not accumulate with a constant one; it is larger than without mass scaling because the increment is. The rows of
    ``verif/crash/matrix`` stay within 10 % (walls 9 %, Rayleigh damping 8 %, contacts 1 %), and
    half the target gives less than half of that. Two cases stay outside, also without ``/AMS``:
    :class:`~crashproof.explicit.nodal_dt.NodalContactMassScaling`, whose mass changes the momentum, and a sensor that switches a loaded
    contact off, whose stored energy is lost.

    **Output order in OpenRadioss.** Under ``/AMS`` the OpenRadioss engine writes the elements
    of a ``/TH/SHEL`` group in its internal order, which differs from the order of the
    identifiers (the time-history file and the ``th_to_csv`` column titles carry the
    identifiers): element histories must be matched by identifier, not by position.

    References
    ----------
    Olovsson, L., Simonsson, K. and Unosson, M. (2005). Selective mass scaling for explicit
    finite element analyses. International Journal for Numerical Methods in Engineering, 63(10),
    1436-1445. https://doi.org/10.1002/nme.1293

    Hestenes, M. R. and Stiefel, E. (1952). Methods of conjugate gradients for solving linear
    systems. Journal of Research of the National Bureau of Standards, 49(6), 409.
    https://doi.org/10.6028/jres.049.044

    OpenRadioss (release latest-20260615): keywords ``/AMS`` and ``/DT/AMS`` (fields ``Tsca``,
    ``Tmin``, tolerance and maximum iterations; defaults as printed in the engine listing).
    """

    #: largest growth of the contact limit from one increment to the next: abrupt changes of the increment feed energy to vibrations
    GROWTH = 1.02

    def __init__(self, dtmin, tsca=None, tol=1e-5, niter=1000, res_floor=1e-10, blocks=None,
                 elements=None, update=True, rotary=True, contact_dt=True):
        self.dtmin = float(dtmin)
        self.tsca = None if tsca is None else float(tsca)
        self.tol = float(tol)
        self.niter = int(niter)
        self.res_floor = float(res_floor)
        self.block_ids = None if blocks is None else [int(b) for b in blocks]
        self.elements = {} if elements is None else dict(elements)
        self.update = bool(update)
        self.rotary = bool(rotary)
        self.contact_dt = bool(contact_dt)
        self.iters = self.iters_total = 0
        self.res0 = self.res = 0.
        self.converged = True
        self.work = 0.
        self.dt_touch = math.inf
        self._warned = False
        self._touch = None                               # searches of the contacts and touch_dt

    # ---------------------------------------------------------------------------------------
    @staticmethod
    def _plane_stress_factor(b):
        r"""`E / ((1 - \nu^2) \rho c^2)`: ratio of the plane-stress stiffness to the one of the
        wave speed ``c`` of the block's time step (1 when the block already uses
        `\sqrt{E/((1-\nu^2)\rho)}`)"""
        mat = b.material
        c = getattr(b, 'wave_speed', None) or math.sqrt(mat.E / mat.rho)
        return mat.E / ((1. - mat.nu ** 2) * mat.rho * c * c)

    @staticmethod
    def _element_data(b, solver):
        r"""Per-element data of a block: dict with the nodal mass share ``m`` `m_e` (ne,),
        the divisor ``c`` of `\kappa_e = \Delta m_e / c`, and for shells ``shell=True`` and
        ``rot_factor`` (ne,), the ratio of the element rotary inertia to its translational mass
        used by the rotary-inertia rule, and ``kfac``, the stiffness factor of the time step (see
        the Notes of :class:`AMS`). Another block type provides this dict through a method
        ``ams_element_data(solver)``.

        Raises
        ------
        TypeError
            For a block type without selective mass scaling.
        """
        names = [k.__name__ for k in type(b).__mro__]
        if hasattr(b, 'ams_element_data'):
            return b.ams_element_data(solver)
        if 'Shell4' in names:
            t0 = torch.as_tensor(b.t0, dtype=b.dtype, device=b.dev)
            m = b.material.rho * t0 * b.A0 / 4.
            if 'ShellQEPH' in names:
                rf = (b.A0 + t0 * t0) / 12.
            else:
                rf = b.A0 / 9. + t0 * t0 / 12.
            return dict(m=m, c=6., shell=True, rot_factor=rf, kfac=AMS._plane_stress_factor(b))
        if 'Shell3' in names:
            t0 = torch.as_tensor(b.t0, dtype=b.dtype, device=b.dev)
            p = b._node_fractions(solver.X0[b.c])
            m = b.material.rho * t0 * b.A0 * p.min(1).values
            return dict(m=m, c=6., shell=True, rot_factor=2. * b.A0 / 9. + t0 * t0 / 12.,
                        kfac=AMS._plane_stress_factor(b))
        if 'Hex8R' in names:
            m = b.material.rho * b.V0 / 8.
            return dict(m=m, c=2. * b.c.shape[1], shell=False)
        raise TypeError(f'AMS: element block {type(b).__name__} has no selective mass scaling '
                        '(supported: Shell4/ShellQEPH, Shell3, Hex8R, or a block with '
                        'ams_element_data())')

    def scaled_ids(self, blocks):
        r"""Indices of the scaled blocks

        Parameters
        ----------
        blocks : list
            ``model.blocks``.

        Returns
        -------
        list of int
            ``blocks`` of the class, or by default all but those without elements (``no_elements``: gravity, a fixed time step).
        """
        if self.block_ids is not None:
            return self.block_ids
        return [i for i, b in enumerate(blocks) if not getattr(b, 'no_elements', False)]

    def setup(self, solver):
        r"""Element data, initial added masses and rotary inertias, time step

        Parameters
        ----------
        solver : CrashSolver
            After the block setup and the lumped masses; sets ``solver.dt`` and
            ``solver.dt_prev`` to the increment of :meth:`next_dt` (without the contact time
            steps, not yet known).
        """
        model = solver.model
        self.dev, self.dtype, self.nn = solver.dev, solver.dtype, solver.nn
        if self.tsca is None:
            self.tsca = float(model.dt_factor)
        ids = self.scaled_ids(model.blocks)
        self.blocks = [model.blocks[i] for i in ids]
        self.others = [b for i, b in enumerate(model.blocks) if i not in ids]
        self.data, self.sel, self.dmel, self.kappa, self.conn = [], [], [], [], []
        self.dte0 = []
        slots_node = []
        for i, b in zip(ids, self.blocks):
            d = self._element_data(b, solver)
            c = torch.as_tensor(np.asarray(b.conn), dtype=torch.long, device=self.dev)
            ne = c.shape[0]
            sel = self.elements.get(i)
            sel = torch.ones(ne, dtype=torch.bool, device=self.dev) if sel is None else \
                torch.as_tensor(np.asarray(sel, bool), device=self.dev)
            # multiplicity of the node of each slot in its element (degenerate elements)
            cnt = (c[:, :, None] == c[:, None, :]).sum(2).to(self.dtype)
            d['cnt'] = cnt
            self.data.append(d)
            self.sel.append(sel)
            self.conn.append(c)
            self.dmel.append(torch.zeros(ne, dtype=self.dtype, device=self.dev))
            self.kappa.append(torch.zeros(ne, dtype=self.dtype, device=self.dev))
            self.dte0.append(b.stable_dt().to(self.dtype))
            slots_node.append(c.flatten())
        # segmented sum over the node-sorted slots of all scaled blocks
        nodes = torch.cat(slots_node) if slots_node else torch.zeros(0, dtype=torch.long,
                                                                        device=self.dev)
        self._perm = torch.argsort(nodes, stable=True)
        self._len = torch.bincount(nodes, minlength=self.nn)
        self.in_sys = self._len > 0                      # nodes of scaled-block elements
        # nodes of the scaled elements: rotary inertia and rigid-body coupling
        sysn = torch.zeros(self.nn, dtype=torch.bool, device=self.dev)
        for c, sel in zip(self.conn, self.sel):
            sysn[c[sel].flatten()] = True
        self.scaled_nodes = sysn
        rigid_nodes = np.zeros(self.nn, bool)
        for r in model.rigid:
            if not hasattr(r, 'master'):                       # its nodes give their mass to the main surface
                raise NotImplementedError('%s: a tied interface is not combined with selective mass scaling (model.ams)'
                                          % getattr(r, 'name', type(r).__name__))
            rigid_nodes[int(r.master)] = True
            rigid_nodes[np.asarray(r.slaves, np.int64)] = True
        self._rigid_nodes = torch.as_tensor(rigid_nodes, device=self.dev)
        self._bodies = None
        self._update(solver, initial=True)
        self.dma = torch.zeros(self.nn, 3, dtype=self.dtype, device=self.dev)
        solver.dt = self.next_dt(solver, contacts=False)
        solver.dt_prev = solver.dt

    # ---------------------------------------------------------------------------------------
    def _update(self, solver, initial=False, book=False):
        r"""Added masses `\Delta m_e`, factors `\kappa_e`, effective element time steps, the
        diagonal of the scaled mass and the rotary inertias from the current element time steps"""
        dts = self.dtmin / self.tsca
        self.dt_eff = []
        start_joints(solver)
        kr = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        for k, b in enumerate(self.blocks):
            d, sel = self.data[k], self.sel[k]
            if self.update and not initial and hasattr(b, 'stable_dt_current'):
                dte = b.stable_dt_current(solver).to(self.dtype)
            else:
                dte = self.dte0[k]
            m = d['m']
            dte = dte / math.sqrt(d.get('kfac', 1.))       # step of the stiffness estimate
            new = 2. * m * ((dts / dte) ** 2 - 1.)
            dm = torch.where(sel, torch.maximum(self.dmel[k], new), torch.zeros_like(new))
            self.dmel[k] = dm
            act = getattr(b, 'active', None)
            on = torch.ones_like(dm) if act is None else act.to(self.dtype)
            kap = dm / d['c'] * on
            if book:                                       # kinetic energy that the change of the mass gives at constant velocity
                ve = solver.v[self.conn[k]]
                q = ve.shape[1] * (ve * ve).sum((1, 2)) - (ve.sum(1) ** 2).sum(1)
                self.work += 0.5 * float(((kap - self.kappa[k]) * q).sum())
            self.kappa[k] = kap
            eff = torch.where(sel, self.tsca * dte * torch.sqrt(1. + dm / (2. * m)),
                              solver.model.dt_factor * dte)
            if act is not None:
                eff = torch.where(act, eff, torch.full_like(eff, math.inf))
            self.dt_eff.append(eff)
            if self.rotary and d.get('shell', False):
                kre = 2. * m / dte ** 2 * d['rot_factor'] * on
                kre = torch.where(sel, kre, torch.zeros_like(kre))
                index_add(kr, self.conn[k].flatten(),
                              kre[:, None].expand(-1, self.conn[k].shape[1]).flatten())
        # diagonal of the scaled mass
        self.diag = solver.mass + self._scatter(
            [(self.kappa[k][:, None] * (self.conn[k].shape[1] - self.data[k]['cnt']))
             for k in range(len(self.blocks))]).squeeze(1)
        if self.rotary:
            target = 0.5 * kr * dts ** 2 * 1.00001
            mask = self.scaled_nodes & solver.rot & ~self._rigid_nodes
            Ir = torch.where(mask, torch.maximum(solver.Ir, target), solver.Ir)
            if book:
                self.work += 0.5 * float(((Ir - solver.Ir)[:, None] * solver.w ** 2).sum())
            solver.Ir = Ir

    def _scatter(self, vals):
        r"""Sum per node of slot values: ``vals`` list of (ne, nen[, k]) per block -> (nn, k)"""
        v = torch.cat([x.reshape(x.shape[0] * x.shape[1], -1) for x in vals], 0)
        return torch.segment_reduce(v[self._perm], 'sum', lengths=self._len, axis=0,
                                    unsafe=True, initial=0.)

    def dm_matvec(self, x, kappa=None):
        r"""Product `\Delta\mathbf M \mathbf x` of the added mass with nodal vectors

        Parameters
        ----------
        x : (nn, 3) tensor
        kappa : list of (ne,) tensors, optional
            Factors `\kappa_e` of each scaled block. Default: the current ones.

        Returns
        -------
        (nn, 3) tensor
        """
        if not self.blocks:
            return torch.zeros_like(x)
        vals = []
        for k, c in enumerate(self.conn):
            xe = x[c]                                       # (ne, nen, 3)
            n = c.shape[1]
            vals.append((self.kappa if kappa is None else kappa)[k][:, None, None] * (n * xe - xe.sum(1, keepdim=True)))
        return self._scatter(vals)

    def matvec(self, solver, x):
        r"""Product of the scaled mass matrix and nodal vectors

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        x : (nn, 3) tensor
            Nodal vectors.

        Returns
        -------
        (nn, 3) tensor
            The product, mass times the unit of ``x``.

        Notes
        -----
        `\hat{\mathbf M}\mathbf x = \mathbf M \mathbf x + \Delta\mathbf M \mathbf x`, with `\mathbf M` the
        lumped mass ``solver.mass``.
        """
        return solver.mass[:, None] * x + self.dm_matvec(x)

    def kinetic_energy_added(self, v):
        r"""Kinetic energy of the added mass, zero for rigid translations

        Parameters
        ----------
        v : (nn, 3) tensor
            Nodal velocities, units of the model.

        Returns
        -------
        float
            `\tfrac12 \mathbf v^T \Delta\mathbf M \mathbf v`, in the energy unit of the model.
        """
        return 0.5 * float((v * self.dm_matvec(v)).sum())

    def total_mass(self, solver):
        r"""`\mathbf 1^T \hat{\mathbf M} \mathbf 1` per direction (equal to the lumped total
        mass ``solver.mass.sum()``)

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Returns
        -------
        (3,) tensor
            Total scaled mass seen by a unit acceleration along each axis.
        """
        one = torch.ones(self.nn, 3, dtype=self.dtype, device=self.dev)
        return self.matvec(solver, one).sum(0)

    def dense(self, solver):
        r"""Assembled `\hat{\mathbf M}` of one direction (nn, nn), for tests on small models

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Returns
        -------
        (nn, nn) tensor
            The matrix, in the mass unit of the model.
        """
        e = torch.eye(self.nn, dtype=self.dtype, device=self.dev)
        cols = [self.matvec(solver, e[:, j:j + 1].expand(-1, 3).contiguous())[:, 0]
                for j in range(self.nn)]
        return torch.stack(cols, 1)

    # ---------------------------------------------------------------------------------------
    def next_dt(self, solver, contacts=True):
        r"""Increment of the next step

        The smallest effective element time step (see Notes) of the scaled blocks,
        ``model.dt_factor`` times that of the other blocks and, with ``contact_dt`` and
        ``contacts``, ``model.dt_factor`` times the contact time steps. Called by
        :meth:`crashproof.explicit.solver.CrashSolver.next_dt`; sets ``solver.dt_elem`` and
        ``solver.dt`` and returns the increment.

        Parameters
        ----------
        solver : CrashSolver
        contacts : bool, optional
            Include the contact time steps when ``contact_dt`` is set (default True; False at
            set-up, before the first contact search).

        Returns
        -------
        float
        """
        model = solver.model
        d = min([float(e.min()) for e in self.dt_eff if e.numel()] + [math.inf])
        start_joints(solver)
        for b in self.others:
            dte = b.stable_dt_current(solver) if hasattr(b, 'stable_dt_current') else b.stable_dt()
            d = min(d, model.dt_factor * float(dte.min()))
        solver.dt_elem = d
        if contacts and self.contact_dt:
            d = self.contact_limit(solver, d, min([float(c.stable_dt()) for c in model.contacts if hasattr(c, 'stable_dt')] + [math.inf]))
        elif contacts:
            self._warn_contacts(solver, d)
        solver.dt = d
        return d

    def contact_limit(self, solver, d, active):
        r"""Increment ``d`` reduced for the contacts

        Parameters
        ----------
        solver : CrashSolver
            The solver, at the end of an increment (of a decomposed run: its shared nodes).
        d : float
            Increment that the elements allow, in the time unit of the model.
        active : float
            Smallest time step of the pairs in contact (``contact.stable_dt()``, before the safety factor).

        Returns
        -------
        float
            In the time unit of the model.
        """
        ahead = min([c.search_ahead(solver, d) for c in solver.model.contacts if hasattr(c, 'search_ahead')] + [math.inf])
        dc = solver.model.dt_factor * min(active, ahead, self.touch_dt(solver))
        self.dt_touch = min(dc, self.GROWTH * self.dt_touch)
        return min(d, self.dt_touch)

    def _warn_contacts(self, solver, d):
        r"""Warn once when the increment ``d`` is longer than the pairs in reach allow (``contact_dt=False``)"""
        if self._warned or not solver.model.contacts:
            return
        dc = solver.model.dt_factor * self.touch_dt(solver)
        if d > dc * (1. + 1e-9):
            self._warned = True
            warnings.warn('selective mass scaling: the increment %.3g is longer than the contacts allow (%.3g). An impact can then create energy, '
                          'which appears as a negative contact energy ALLCT and not in the energy balance. Use AMS(..., contact_dt=True), '
                          'softer contacts, or a smaller target increment.' % (d, dc), stacklevel=2)

    def touch_dt(self, solver):
        r"""Time step that the contacts need when their pairs in reach touch (before the safety factor)

        Evaluated again only after a new search of the pairs.

        Parameters
        ----------
        solver : CrashSolver
            The solver, at the end of an increment.

        Returns
        -------
        float
            Time unit of the model; ``inf`` without a pair in reach.

        Notes
        -----
        `\min_i \sqrt{2 m_i / k_i}` with the lumped masses `m_i` and the sums `k_i` of the stiffnesses of the pairs at the nodes
        (:meth:`crashproof.explicit.contact.Type7.touch_stiffness`). As the weights of a pair have the sum 2 of their magnitudes, `2 k_i / m_i` bounds
        the highest eigenvalue `\omega^2` of all pairs together (Gershgorin). A single pair is not enough: 54 pairs of lines that
        touched at once had a critical step of 0.4 of the smallest one of a pair. The lumped mass is the right one: the
        nodes of a surface that touch at once move together, and the added mass does not resist a common translation.
        """
        self._touch = touch_dt(solver, self._touch)
        return self._touch[1]

    # ---------------------------------------------------------------------------------------
    def _setup_bodies(self, solver):
        r"""Rigid bodies with nodes in scaled elements (after the rigid-body setup)"""
        bodies = []
        for r in solver.model.rigid:
            if bool(self.scaled_nodes[r.nodes].any()):
                bodies.append(r)
        self._bodies = bodies
        nb = len(bodies)
        owner = torch.full((self.nn,), -1, dtype=torch.long, device=self.dev)
        for k, r in enumerate(bodies):
            owner[r.nodes] = k
        self._owner = owner
        self._bnodes = owner >= 0
        self._bidx = torch.nonzero(self._bnodes).flatten()
        self._bown = owner[self._bidx]
        self._nb = nb

    def _body_state(self, solver):
        r"""Mass, inertia tensor, angular velocity, offsets of the body nodes from the master"""
        x = solver.X0 + solver.u
        nb = self._nb
        M = torch.tensor([float(r.M) for r in self._bodies], dtype=self.dtype, device=self.dev)
        Ig = torch.stack([r.R @ (r.Jp[:, None] * r.R.T) for r in self._bodies])
        w = torch.stack([r.w for r in self._bodies])
        masters = torch.tensor([int(r.master) for r in self._bodies], device=self.dev)
        r_ = x[self._bidx] - x[masters][self._bown]
        presc = solver.presc[masters]                     # (nb, 6)
        return M, Ig, w, masters, r_, presc, nb

    def _expand(self, q, r_):
        r"""Nodal accelerations of the body nodes from body accelerations q (nb, 6)"""
        A, al = q[self._bown, :3], q[self._bown, 3:]
        return A + _cross(al, r_)

    def _reduce(self, y, r_):
        r"""Resultant force and moment about the master (nb, 6) of nodal vectors y at the body
        nodes"""
        yb = y[self._bidx]
        out = torch.zeros(self._nb, 6, dtype=self.dtype, device=self.dev)
        index_add(out[:, :3], self._bown, yb)
        index_add(out[:, 3:], self._bown, _cross(r_, yb))
        return out

    # ---------------------------------------------------------------------------------------
    def accelerations(self, solver, fnet, mnet, dt, acc=None):
        r"""Accelerations of the scaled mass for the net forces at the end of the increment

        Updates the added masses (current element time steps), solves for the accelerations (see
        Notes of :class:`AMS`) and keeps `\Delta\mathbf M \mathbf a` for :meth:`coupling_force`
        and :meth:`reactions`.

        Parameters
        ----------
        solver : CrashSolver
            Current state (positions at ``n + 1``, half-step velocities, ``presc``, ``mass``,
            ``Ir``), the rigid bodies of the model. Not changed, except ``solver.Ir`` (rotary
            inertias raised by the update of the added masses).
        fnet, mnet : (nn, 3) tensors
            Net forces ``fext + fcont - fint`` and moments (not changed).
        dt : float
            Increment that ends at the time of the accelerations, in the time unit of the
            model.
        acc : (nn, 6) tensor, optional
            Accelerations of the prescribed dofs at that time (only the prescribed entries are
            read). Default ``None``: ``solver._presc_accel(solver.t + dt, dt)``. The solver
            passes zeros at ``t = 0``.

        Returns
        -------
        a, wd : (nn, 3) tensors
            Translational accelerations (solved for the nodes of scaled elements, lumped
            elsewhere; the prescribed dofs and the rigid-body nodes are overwritten afterwards
            by the solver and the rigid bodies, with the same values) and angular
            accelerations `m / I` with the scaled rotary inertias.
        """
        start = self._bodies is None
        if start:
            self._setup_bodies(solver)
        self._update(solver, book=not start)
        dev, dt_ = self.dev, self.dtype
        if acc is None:
            acc = solver._presc_accel(solver.t + dt, dt) if bool(solver.presc.any()) else \
                torch.zeros(self.nn, 6, dtype=dt_, device=dev)
        fnet0, damp = fnet, []
        mass = solver.mass[:, None]
        if not start:
            for h in solver.model.walls:
                if hasattr(h, 'scaled_mass_force'):
                    fd, cd = h.scaled_mass_force(solver, fnet0, dt)
                    ok = ~solver.presc[:, :3] & ~self._rigid_nodes[:, None]
                    fd, cd = fd * ok, cd * ok
                    damp.append((h, fd, cd))
                    fnet, mass = fnet + fd, mass + 0.5 * dt * cd
        msafe = torch.where(solver.mass > 0, solver.mass, torch.ones_like(solver.mass))
        Isafe = torch.where(solver.Ir > 0, solver.Ir, torch.ones_like(solver.Ir))
        wd = mnet / Isafe[:, None] * solver.rot[:, None]
        a_l = fnet / msafe[:, None] if not damp else fnet / torch.where(solver.mass[:, None] > 0, mass, torch.ones_like(fnet))
        insys = self.in_sys
        # free nodal unknowns: system nodes, not prescribed, not in a coupled rigid body
        free = insys[:, None] & ~solver.presc[:, :3] & ~self._bnodes[:, None]
        # known accelerations: prescribed dofs and the centripetal part of the body nodes
        a_known = torch.where(solver.presc[:, :3] & insys[:, None], acc[:, :3],
                              torch.zeros_like(fnet))
        nb = self._nb
        if nb:
            M, Ig, w, masters, r_, bpresc, _ = self._body_state(solver)
            wn = w[self._bown]
            a_known[self._bidx] = _cross(wn, _cross(wn, r_))
            bfree = ~bpresc                                       # (nb, 6)
            # body accelerations prescribed through the master
            qk = torch.zeros(nb, 6, dtype=dt_, device=dev)
            if bool(bpresc.any()):
                qk = torch.where(bpresc, acc[masters], qk)
            a_known[self._bidx] = a_known[self._bidx] + self._expand(qk, r_)
            # body force and moment about the master, gyroscopic term
            Fb = self._reduce(fnet, r_)
            mo = (mnet * solver.rot[:, None])
            index_add(Fb[:, 3:], self._bown, mo[self._bidx])
            Fb[:, 3:] -= _cross(w, torch.einsum('bij,bj->bi', Ig, w))
            Iginv = torch.linalg.inv(Ig)

        def op(x, q):
            r"""Scaled mass on the unknowns (free entries of x (nn, 3), body q (nb, 6))"""
            xf = x * free
            if nb:
                xf = xf.clone()
                xf[self._bidx] = self._expand(q * bfree, r_)
            dmx = self.dm_matvec(xf)
            y = (mass * xf + dmx) * free
            if nb:
                z = self._reduce(dmx, r_)
                qf = q * bfree
                z[:, :3] += M[:, None] * qf[:, :3]
                z[:, 3:] += torch.einsum('bij,bj->bi', Ig, qf[:, 3:])
                return y, z * bfree
            return y, None

        # right-hand side
        dmk = self.dm_matvec(a_known)
        b = (fnet - mass * a_known - dmk) * free
        diag = torch.where(self.diag > 0, self.diag, torch.ones_like(self.diag))[:, None]
        if damp:
            diag = diag + (mass - solver.mass[:, None])
        if nb:
            bq = (Fb - self._reduce(dmk, r_)
                  - torch.cat((M[:, None] * qk[:, :3],
                               torch.einsum('bij,bj->bi', Ig, qk[:, 3:])), 1)) * bfree

            def prec(r, rq):
                zq = torch.cat((rq[:, :3] / M[:, None],
                                torch.einsum('bij,bj->bi', Iginv, rq[:, 3:])), 1) * bfree
                return r / diag * free, zq
        else:
            bq = None

            def prec(r, rq):
                return r / diag * free, None

        def dot(x1, q1, x2, q2):
            s = (x1 * x2).sum()
            if nb:
                s = s + (q1 * q2).sum()
            return s

        x, q = prec(b, bq)
        y, z = op(x, q)
        r = b - y
        rq = bq - z if nb else None
        rr = dot(r, rq, r, rq)
        res0 = float(rr)
        self.res0 = res0
        it = 0
        nmax = max(min(self.niter, int(free.sum()) + 6 * nb), 2)
        if res0 >= self.res_floor and res0 > 0.:
            tol = self.tol * res0
            zr, zq = prec(r, rq)
            p, pq = zr, zq
            g = dot(r, rq, zr, zq)
            while True:
                it += 1
                y, z = op(p, pq)
                alpha = g / dot(p, pq, y, z)
                x = x + alpha * p
                r = r - alpha * y
                if nb:
                    q = q + alpha * pq
                    rq = rq - alpha * z
                rr = float(dot(r, rq, r, rq))
                if it >= nmax or rr <= tol:
                    break
                zr, zq = prec(r, rq)
                g1 = dot(r, rq, zr, zq)
                beta = g1 / g
                g = g1
                p = zr + beta * p
                if nb:
                    pq = zq + beta * pq
            self.converged = rr <= tol
        else:
            rr = res0
            self.converged = True
        self.iters = it
        self.iters_total += it
        self.res = float(rr)
        # assemble the accelerations
        a = torch.where(free, x, a_l)
        a = torch.where(solver.presc[:, :3] & insys[:, None], a_known, a)
        if nb:
            a[self._bidx] = self._expand(q * bfree + qk, r_) + _cross(wn, _cross(wn, r_))
        # added-mass force of these accelerations (coupling_force, reactions)
        self.dma = self.dm_matvec(torch.where(insys[:, None], a, torch.zeros_like(a)))
        self.q = q * bfree + qk if nb else None
        for h, fd, cd in damp:
            h.scaled_mass_work(solver, fd - 0.5 * dt * cd * a, dt)
        return a, wd

    def _solve(self, solver, b, P, kappa=None):
        r"""Nodal vector `x` in the range of the projector ``P`` with `P (M + \Lambda) x = P b` (conjugate gradients, as :meth:`accelerations`)"""
        op = lambda x: P(solver.mass[:, None] * x + self.dm_matvec(x, kappa))
        diag = torch.where(self.diag > 0, self.diag, torch.ones_like(self.diag))[:, None]
        prec = lambda r: P(r / diag)
        low = 1e-28 * float((b * b).sum())                    # round-off of the terms that the projector cancels
        b = P(b)
        x = prec(b)
        r = b - op(x)
        rr = float((r * r).sum())
        stop = max(self.tol * rr, low)
        z = p = prec(r)
        g = (r * z).sum()
        for _ in range(max(min(self.niter, 3 * self.nn), 2)):
            if rr <= stop:
                break
            y = op(p)
            alpha = g / (p * y).sum()
            x, r = x + alpha * p, r - alpha * y
            rr = float((r * r).sum())
            z = prec(r)
            g1 = (r * z).sum()
            p, g = z + g1 / g * p, g1
            self.iters_total += 1
        return x

    def impulse(self, solver, f):
        r"""Change of the nodal velocities by impulses at free nodes, `\hat{\mathbf M}\,\Delta\mathbf v = \mathbf J`

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        f : (nn, 3) tensor
            Impulses, mass times velocity in the units of the model.

        Returns
        -------
        (nn, 3) tensor
            Zero at prescribed components and at nodes of rigid bodies.
        """
        ok = (~solver.presc[:, :3] & ~self._rigid_nodes[:, None]).to(self.dtype)
        return self._solve(solver, f, lambda x: x * ok)

    def wall_impulse(self, solver, idx, con, v, vnew, n, vw, slide, fric, dt):
        r"""Rigid wall on the scaled mass: velocities after the impact and the impulses of the wall

        Parameters
        ----------
        solver : CrashSolver
            ``v`` of the nodes that the wall does not know is changed in place.
        idx : (k,) tensor
            Secondary nodes of the wall.
        con : (k,) bool tensor
            Nodes in contact.
        v, vnew : (k, 3) tensors
            Velocities before the impact and those that the wall prescribes (its normal component; all of it with ``slide = 1``).
        n : (3,) or (k, 3) tensor
            Normals of the wall.
        vw : (3,) tensor
            Velocity of the wall.
        slide : int
            0 sliding, 1 tied, 2 friction, as :class:`~crashproof.explicit.rwall.RigidWallPlane`.
        fric : float
            Friction coefficient.
        dt : float
            Increment, in the time unit of the model.

        Returns
        -------
        vnew, imp : (k, 3) tensors
            Velocities after the impact and impulses of the nodes on the wall.

        Notes
        -----
        `\hat{\mathbf M}\,\Delta\mathbf v = \mathbf J` with impulses only at the nodes in contact, whose normal velocity is given. The
        kinetic energy of the scaled mass then changes by `\tfrac12 \mathbf J\cdot(\mathbf v^- + \mathbf v^+)`, which is not positive
        for a fixed wall. A node that the wall would have to pull only because of the added mass is released, and the equations are solved again. With friction,
        the nodes first stick; those whose tangential impulse exceeds `\mu |J_n|` slide with that impulse.
        The elements at the nodes of rigid bodies are left out (the body does not feel the impulse in the same increment), and
        nodes of the wall that belong to a rigid body keep the rule of the lumped mass.
        """
        zero = torch.zeros(self.nn, 3, dtype=self.dtype, device=self.dev)
        nk = n.expand(len(idx), 3)
        lumped = con & self._rigid_nodes[idx]
        kappa = self.kappa
        if bool(self._rigid_nodes.any()):
            kappa = [k * ~self._rigid_nodes[c].any(1) for k, c in zip(self.kappa, self.conn)]
        free = (~solver.presc[:, :3] & ~self._rigid_nodes[:, None]).to(self.dtype)
        on = con & ~lumped
        stick = on if slide else torch.zeros_like(on)
        jt = torch.zeros_like(v)                              # given tangential impulses of the sliding nodes
        want = (vnew - v) if slide != 2 else ((vnew - v) * nk).sum(1, keepdim=True) * nk
        back = want
        vt = v - vw - ((v - vw) * nk).sum(1, keepdim=True) * nk
        if slide == 2:
            back = want - vt
        dv, J = zero, jt
        push = (want * nk).sum(1) >= 0.                     # a curved wall also stops nodes that leave it
        for _ in range(8):
            if not bool(on.any()):
                dv, J = zero, torch.zeros_like(v)
                break
            i = idx[on]
            eye = torch.eye(3, dtype=self.dtype, device=self.dev)
            N = torch.where(stick[on][:, None, None], eye, nk[on][:, :, None] * nk[on][:, None, :])
            F = free[i]
            # projector on the components that neither the wall nor a prescribed motion holds
            H = eye - N + 0. * eye
            Q = F[:, :, None] * H * F[:, None, :]
            w, V = torch.linalg.eigh(Q)
            keep = (w > 1. - 1e-9).to(self.dtype)
            Q = torch.einsum('kij,kj,klj->kil', V, keep, V)

            def P(x):
                y = x * free
                y[i] = torch.einsum('kij,kj->ki', Q, x[i])
                return y
            known = zero.clone()
            known[i] = torch.where(stick[on][:, None], back[on], want[on] if slide != 1 else back[on]) * F
            mv = lambda x: solver.mass[:, None] * x + self.dm_matvec(x, kappa)
            rhs = -mv(known)
            rhs[i] = rhs[i] + jt[on]
            dv = known + self._solve(solver, rhs, P, kappa)
            J = torch.zeros_like(v)
            J[on] = mv(dv)[i] * F
            jn = (J * nk).sum(1)
            pull = on & (jn < 0.) & push
            slip = torch.zeros_like(on)
            if slide == 2:
                t = J - jn[:, None] * nk
                tn = t.norm(dim=1)
                lim = fric * jn.clamp_min(0.)
                slip = stick & (tn > lim * (1. + 1e-12))
                d = torch.where(stick[:, None], t / tn.clamp_min(1e-300)[:, None], jt / jt.norm(dim=1).clamp_min(1e-300)[:, None])
                new = torch.where((on & (slip | ~stick))[:, None], lim[:, None] * d, torch.zeros_like(jt))
                moved = float((new - jt).norm()) > 1e-6 * max(float(jn.abs().sum()), 1e-300)
                jt = new
            else:
                moved = False
            if not bool(pull.any()) and not bool(slip.any()) and not moved:
                break
            on, stick = on & ~pull, stick & ~slip & ~pull
            jt = jt * on[:, None]
        if kappa is not self.kappa:                           # elements at rigid bodies: their added mass was not in the equations
            rest = self.dm_matvec(dv, [a - b for a, b in zip(self.kappa, kappa)])
            self.work += float((rest * (solver.v + 0.5 * dv - 0.5 * dt * solver.a)).sum())
        out = v + dv[idx]
        out[lumped] = vnew[lumped]
        J[lumped] = solver.mass[idx][lumped][:, None] * (vnew - v)[lumped]
        solver.v = solver.v + dv
        return out, -J

    def overwrite_work(self, solver, v0, dt):
        r"""Add to :attr:`work` the kinetic energy that the added mass gets when prescribed velocities replace ``v0`` (nn, 3)"""
        dv = solver.v - v0
        if bool((dv != 0.).any()):
            self.work += float((self.dm_matvec(dv) * (v0 + 0.5 * dv - 0.5 * dt * solver.a)).sum())

    def coupling_force(self):
        r"""Force of the added mass on the nodes, `-\Delta\mathbf M \mathbf a` (nn, 3)

        With the accelerations of the last :meth:`accelerations`. The solver keeps it in
        ``solver.fadd``; a rigid body adds it to the forces of its nodes, so that its update
        reproduces the accelerations of the solve. Zero at nodes outside the scaled elements;
        its sum over the nodes is zero.
        """
        return -self.dma

    def reactions(self, solver, a, fnet):
        r"""Reactions at the prescribed translations, `(\hat{\mathbf M}\mathbf a - \mathbf f)_i`

        Parameters
        ----------
        solver : CrashSolver
            ``presc``, ``mass``.
        a : (nn, 3) tensor
            Accelerations with the prescribed values at the prescribed dofs.
        fnet : (nn, 3) tensor
            Net forces ``fext + fcont - fint``.

        Returns
        -------
        (nn, 3) tensor
            `M_i a_i + (\Delta\mathbf M \mathbf a)_i - f_i` at the prescribed translational
            dofs, zero elsewhere (`\Delta\mathbf M \mathbf a` from the last
            :meth:`accelerations`).
        """
        r = solver.mass[:, None] * a + self.dma - fnet
        return torch.where(solver.presc[:, :3], r, torch.zeros_like(r))
