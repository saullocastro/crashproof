r"""
Central-difference solver of the general explicit model (:mod:`crashproof.explicit.solver`)
===========================================================================================

:class:`CrashSolver` integrates a :class:`crashproof.explicit.model.CrashModel` in time with central
differences, for translations and, at the nodes that have them, rotations. The element blocks,
the rigid bodies and the contacts plug in through these interfaces:

- ``block.setup(solver)``, ``block.masses() -> (m, Ir)``, ``block.stable_dt() -> (ne,)``,
  ``block.forces(solver, dt)`` (adds to ``solver.fint``, ``solver.mint``), ``block.eint``,
  ``block.ehg`` (cumulative energies per element);
- ``rigid.setup(solver)``, ``rigid.update_velocity(solver, dtavg, dt)`` (sets the velocities of its
  nodes from the master), ``rigid.update_acceleration(solver)`` (collects the forces of its nodes),
  ``rigid.kinetic_energy()``;
- ``contact.setup(solver)``, ``contact.forces(solver, dt)`` (adds to ``solver.fcont``,
  ``solver.mcont``), ``contact.energy``;
- ``model.ams`` (selective mass scaling, :class:`crashproof.explicit.ams.AMS`): ``setup(solver)``,
  ``next_dt(solver)``, ``accelerations(solver, fnet, mnet, dt, acc)`` in place of the
  lumped-mass division, ``coupling_force()`` (kept in ``solver.fadd``), ``reactions(solver, a,
  fnet)``, ``kinetic_energy_added(v)``.

The device-time mode (``CrashSolver(device_time=True)``, on by default on CUDA when supported)
uses in addition ``block.forces_dev(solver, dt)`` (``dt`` a device scalar), the contact phases
``contact.pre_dev(solver)``, ``need_rebuild_dev(flag)``, ``rebuild_dev(solver, dt)``,
``post_dev(solver, dt)`` and ``stable_dt_t()``, ``energy_t()`` (device scalars), and
``rigid.kinetic_energy_t()``, for follower loads ``start_dev(solver)`` and ``add_fext_dev(solver, amp)``, and for the hooks of
``model.walls`` ``device_hook = True``, ``start_dev(solver)``, ``update_velocity_dev``, ``update_acceleration_dev`` and ``work_t()``
(:mod:`crashproof.explicit.device_loads`); compiled implementations: :mod:`crashproof.explicit.fused_shell`,
:mod:`crashproof.explicit.fused_contact`, :mod:`crashproof.explicit.fused_rigid`,
:mod:`crashproof.explicit.fused_tied`. CUDA graphs of
the increment: :mod:`crashproof.explicit.step_graph`.
"""
import copy
import math

import numpy as np
import torch

from crashproof.explicit.determinism import set_deterministic
from crashproof.explicit.device_loads import DeviceLoads, hook_why_not, hostprop, load_why_not
from crashproof.explicit.finite import check_input, check_solver
from crashproof.explicit.fused_step import LAZY, LazyEnergies
from crashproof.explicit.joint_sum import start_joints
from crashproof.explicit.rbe import link_ties
from crashproof.explicit.section_shear import warn_shear_factor
from crashproof.explicit import shell_viscosity
from crashproof.explicit.short_increment import ShortIncrement, governing
from crashproof.explicit.step_bound import settle_bounds

_EKEYS = ('ALLWK', 'ALLIE', 'ALLHG', 'ALLKE', 'ALLCT', 'ALLDMD', 'ALLPD', 'ALLCD')
#: device-time mode: the increments between two host checks of the end time assume that the
#: time increment grows by less than this factor over them
DT_GROWTH = 4.


def dissipation_kind(material):
    r"""Kind of the energy a material dissipates: ``'damage'``, ``'creep'`` or ``'plastic'``

    A material class declares ``dissipation = 'damage'`` when its dissipated energy (``dener``,
    the ``edis`` of the elements) is damage only, as
    :class:`~crashproof.explicit.ply_damage.PlyDamage` and
    :class:`~crashproof.explicit.cohesive.BilinearTractionSeparation`; any other material counts
    as ``'plastic'`` (plastic work, foam crushing). A layered section is ``'damage'`` when all its
    dissipating ply materials are, otherwise ``'plastic'`` (a section that mixes both kinds is
    reported in ``ALLPD``); plies of a material that declares ``dissipation = 'none'`` (the
    elastic :class:`~crashproof.explicit.composite.OrthotropicPlaneStress`, ``dener`` = 0) do not
    decide the kind. ``dissipation = 'creep'`` (viscoelastic materials,
    :class:`~crashproof.explicit.hyperelastic.Viscoelastic`) counts in ``ALLCD``, as the energy
    Abaqus dissipates by viscoelasticity.

    Parameters
    ----------
    material : object
        Material or layered section of an element block; ``None`` counts as ``'plastic'``.

    Returns
    -------
    str
        ``'damage'``, ``'creep'`` or ``'plastic'``.
    """
    plies = getattr(material, 'plies', None)
    if plies is not None:
        kinds = set(dissipation_kind(p.material) for p in plies
                    if getattr(p.material, 'dissipation', None) != 'none')
        return 'damage' if kinds == {'damage'} else 'plastic'
    d = getattr(material, 'dissipation', 'plastic')
    return d if d in ('damage', 'creep') else 'plastic'


def _dissipated(blocks, kind, zero):
    r"""Sum of the ``edis`` of the blocks whose material dissipates energy of ``kind``

    The damage part ``edmd`` of the ``edis`` of a plastic material with ductile damage
    (:class:`~crashproof.explicit.ductile.DuctileDamage`) counts as ``'damage'``."""
    sel = []
    for b in blocks:
        if not hasattr(b, 'edis'):
            continue
        dm = getattr(b, 'edmd', None)
        if dissipation_kind(getattr(b, 'material', None)) == kind:
            sel.append(b.edis.sum() if dm is None or kind == 'damage' else b.edis.sum() - dm.sum())
        elif kind == 'damage' and dm is not None:
            sel.append(dm.sum())
    return sum(sel) if sel else zero


def _why_torch(block):
    r"""Why a block runs in torch, as the end of a message"""
    from types import SimpleNamespace
    from crashproof.explicit.fused_shell import fuse_model
    kept = []
    n = fuse_model(SimpleNamespace(blocks=[copy.copy(block)]), report=kept)
    return ' (fuse_model compiles it)' if n else ': %s' % kept[0][2] if kept and kept[0][2] else ''


def join_steps(d, x, add):
    r"""The step ``d`` of elements with a contact of the step ``x``, both floats or both tensors: with ``add`` that of the sum of their stiffnesses, else the smaller one"""
    if not add:
        return min(d, x) if isinstance(d, float) else torch.minimum(d, x)
    if isinstance(d, float):
        return d if x == math.inf else x if d == math.inf else d * x / math.hypot(d, x) if x > 0. else 0.
    one = torch.ones_like(d)
    fd, fx = torch.isfinite(d), torch.isfinite(x)
    y, z = torch.where(fd, d, one), torch.where(fx, x, one)
    return torch.where(fd & fx, y * z / torch.sqrt(y * y + z * z), torch.minimum(d, x))


class _DevEnergies(dict):
    r"""The energies of the device-time mode as a dict of floats; item assignment writes through"""

    def __init__(self, solver, vals):
        super().__init__(vals)
        self._s = solver

    def __setitem__(self, k, v):
        super().__setitem__(k, v)
        Et = self._s.__dict__['_E_t']
        Et[k] = torch.as_tensor(float(v), dtype=self._s.dtype, device=self._s.dev)
        self._s.__dict__['_E_cache'] = (-1, None)


def dt_copies(solver, block):
    r"""Tensors that hold the last time steps of the elements of a block: that of the solver, and that of a compiled block, which gives it
    again at the next increment. They are one tensor, except with CUDA graphs, in which every tensor has one name"""
    x, y = solver._dt_last[block], getattr(solver.model.blocks[block], 'dte', None)
    return [x] if y is x or not isinstance(y, torch.Tensor) or y.shape != x.shape else [x, y]


def write_deleted(solver, block, kill, copies):
    r"""Write the time steps of deleted elements into tensors of a block

    Parameters
    ----------
    solver : CrashSolver
        The solver that evaluates the block (of a design in a batch: the batch).
    block : int
        Number of the block in ``solver.model.blocks``.
    kill : (ne,) bool tensor
        The deleted elements.
    copies : list of (ne,) tensors
        The tensors, changed in place (:func:`dt_copies`).

    Notes
    -----
    The value is what the block gives for a deleted element at its next evaluation: ``dt_of_deleted(solver)`` of the block, infinite for a
    block without this method. A compiled block does not evaluate its steps again before the next increment but gives the tensor
    written here, a torch block evaluates them; with another value the two would take different increments after a deletion.
    """
    b = solver.model.blocks[block]
    y = b.dt_of_deleted(solver) if hasattr(b, 'dt_of_deleted') else None
    for x in copies:
        x.masked_fill_(kill, math.inf) if y is None else x.copy_(torch.where(kill, y.to(x.dtype), x))


class CrashSolver:
    r"""Central-difference integration of a :class:`~crashproof.explicit.model.CrashModel`

    Parameters
    ----------
    model : CrashModel
        The model; its blocks, rigid bodies and contacts are set up on ``device``.
    device : str or torch.device
        ``'cpu'``, ``'cuda'`` or ``'cuda:1'``. A device with a number becomes the current CUDA device
        of the process, on which the compiled kernels start.
    dtype : torch.dtype
        Floating-point type. Default ``torch.float64``, which the compiled parts and ``Shell3`` need; the other shells can lose a run in
        ``float32``.
    device_time : bool or None
        Device-time mode: the time, the increment and the energies stay on the device and the
        increment runs without host synchronisation (see Notes). Default ``None``: on for CUDA
        when the model supports it (:meth:`device_time_support`) and gains by it
        (:meth:`device_time_pays`), off on the CPU. ``True``
        forces it (raises if not supported; on the CPU for tests), ``False`` turns it off.
    cuda_graph : bool or None
        Replay the device-time increment from CUDA graphs
        (:class:`~crashproof.explicit.step_graph.StepGraph`; needs the device-time mode on
        CUDA). Default ``None``: off.

    Attributes
    ----------
    u, v, a : (nn, 3) tensors
        Displacements (time ``n``), half-step velocities (``n - 1/2``) and accelerations (``n``).
    w, wdot : (nn, 3) tensors
        Half-step angular velocities and angular accelerations, global axes (zero at nodes
        without rotations).
    th : (nn, 3) tensor
        Sum of ``w dt``: the rotation vector for small rotations, used by prescribed rotations
        and for output only (the elements use the angular velocities).
    fint, mint, fcont, mcont, fext, mext : (nn, 3) tensors
        Internal, contact and external forces and moments at time ``n``.
    fadd : (nn, 3) tensor
        Force of the added mass of selective mass scaling on the nodes, `-\Delta M a`
        (``model.ams.coupling_force()``; zero without it). Not part of the net force of the
        nodes, whose accelerations come from the scaled mass; the rigid bodies add it to the
        forces of their nodes.
    rf, rm : (nn, 3) tensors
        Reactions at the prescribed degrees of freedom (with selective mass scaling
        `(\hat M a - f)`, ``model.ams.reactions``).
    mass, Ir : (nn,) tensors
        Lumped mass and lumped isotropic rotary inertia (after mass scaling).
    dt : float
        Time increment: ``model.dt_factor`` times the smallest element time step (and, with
        ``model.dt_nodal``, nodal time step).
    dt_const : float or None
        Constant increment of conventional mass scaling (``model.dt_min_target``), from which the damping computes
        :attr:`dt` in every increment.
    nodal_dt : NodalTimeStep or None
        The nodal time step of OpenRadioss with contact interfaces
        (:class:`crashproof.explicit.nodal_dt.NodalTimeStep`), when ``model.dt_nodal`` is set
        (not with selective or conventional mass scaling); ``nodal_dt.dt_node`` and
        ``nodal_dt.node`` give the smallest nodal time step of the last increment and its node.
    E : dict
        Energies: ALLWK (external work incl. reactions), ALLIE (internal, incl. hourglass),
        ALLHG (hourglass), ALLKE (kinetic, with the full-step velocity of time ``n``; with
        selective mass scaling including the kinetic energy of the added mass,
        ``model.ams.kinetic_energy_added``), ALLCT (contact), ALLDMD (energy dissipated by damage,
        as the Abaqus ALLDMD: the ``edis`` of the blocks with a damage material such as
        :class:`~crashproof.explicit.ply_damage.PlyDamage` or cohesive elements) and ALLPD
        (plastic dissipation, as the Abaqus ALLPD: the ``edis`` of the other blocks); see
        :func:`dissipation_kind`; ALLCD (energy dissipated by viscoelasticity, as the Abaqus
        ALLCD: the ``edis`` of the blocks with a ``'creep'`` material). All three are part of
        ALLIE.

    Notes
    -----
    **Start.** The initial accelerations `a^0`, `\dot\omega^0` come from the loads at
    ``t = 0`` and, when there are initial velocities, from the internal forces of a cycle 0
    with a zero increment (``block.forces(solver, 1e-300)``), as the cycle 0 of OpenRadioss:
    the strain increments vanish and only the viscous forces of the initial velocities remain
    (QEPH hourglass and membrane damping, the quadratic hourglass viscosity of the
    Belytschko-Tsay shell, bulk viscosity). Contacts are not evaluated at ``t = 0``, unless a hook
    of ``model.walls`` needs it (attribute ``needs_cycle0``: pretension sections, the hand-over of
    a preloaded state); :func:`~crashproof.explicit.initial_state.initial_accelerations` then
    repeats the start with the internal and the contact forces. The accelerations use the lumped mass or the scaled mass (``model.ams``); the prescribed dofs
    start with zero acceleration. The first half step is `v^{1/2} = v^0 + \tfrac12 \Delta t\,
    a^0`.

    **Device-time mode** (``device_time``). The increment computes the same quantities in the
    same order and floating-point operations as the default mode, but the time ``t``, the
    increment ``dt``, the previous increment ``dt_prev``, the external work and the energies are
    device scalars: the element and contact time steps, the nodal time step and the end-time
    truncation are evaluated on the device and passed to the compiled kernels through device
    memory (``forces_dev`` of the blocks and contacts, :class:`~crashproof.explicit.fused_rigid.
    FusedRigidBody`). Reading ``t``, ``dt``, ``dt_prev`` or ``E`` returns floats (one
    synchronisation). The host does not know ``t`` in between: it checks it every few
    increments, after ``(T - t) / (DT_GROWTH dt) - 1`` increments that end before ``T`` unless the
    increment grows more than ``DT_GROWTH`` times, and every increment near ``T``; an increment
    that would start at ``T`` raises ``RuntimeError`` at the next check. Requires: compiled
    element blocks (shells, solids), compiled TYPE7, TYPE24, TYPE25 and edge-to-edge contacts active over the whole run or switched by a sensor
    (:class:`~crashproof.explicit.sensors.GatedContact`), compiled rigid bodies and
    tied interfaces (:class:`~crashproof.explicit.fused_tied.FusedTiedType2`) and couplings
    (:class:`~crashproof.explicit.fused_rbe3.FusedRBE3`), hooks in ``model.walls`` with an evaluation on the
    device (rigid walls, damping, pretension: :func:`~crashproof.explicit.device_loads.hook_why_not`), and no selective mass scaling.
    Concentrated loads, follower pressure, gravity and prescribed motions need amplitudes that can be evaluated on the device:
    all kinds of :class:`~crashproof.explicit.model.Amplitude`, also switched by a sensor
    (:mod:`crashproof.explicit.device_loads`). Sensors and stop criteria are evaluated on the device; the host looks at them
    when it is time to (:class:`~crashproof.explicit.sensors.DeviceMonitors`). ``nodal_dt.dt_node`` and ``nodal_dt.node`` are not updated in this mode.

    **Compiled nodal loops** (``compiled_step``). On the CPU a model with compiled parts also moves its nodes with compiled loops
    (:mod:`crashproof.explicit.fused_step`): the same motion bit for bit, and energies that are evaluated when they are read. ``False`` keeps torch.
    """

    #: nodal loops compiled (fused_step.py): True or False, None: decided at the first increment. On the class: for all solvers
    compiled_step = None
    t = hostprop('_t', 'Time (float; a device scalar in the device-time mode)')
    dt = hostprop('_dt', 'Time increment of the next (current) increment, before the end-time truncation. A value assigned with '
                  'conventional mass scaling is also the new constant increment, :attr:`dt_const`')
    dt_const = hostprop('_dtc', 'Constant increment of conventional mass scaling, not reduced for damping; ``None`` without '
                        '``model.dt_min_target``', kind=lambda x: None if x is None else float(x))
    _store_dt = dt.fset                         # :attr:`dt` alone, not the constant increment

    @dt.setter
    def dt(self, value):
        self._store_dt(value)
        if self.__dict__.get('_dtc') is not None:
            self.dt_const = value
    dt_prev = hostprop('_dtp', 'Increment of the last increment')

    @property
    def E(self):
        r"""Energies (dict of floats; in the device-time mode read from the device, one
        synchronisation per increment)"""
        Et = self.__dict__.get('_E_t')
        if Et is None:
            return self.__dict__['_E']
        inc, vals = self.__dict__.get('_E_cache', (-1, None))
        if inc != self.inc or vals is None:
            x = torch.stack([torch.as_tensor(Et[k], dtype=self.dtype, device=self.dev) for k in _EKEYS] + self._contact_energies_t()).tolist()
            vals, self._ect = dict(zip(_EKEYS, x)), x[len(_EKEYS):]
            self.__dict__['_E_cache'] = (self.inc, vals)
        return _DevEnergies(self, vals)

    @E.setter
    def E(self, value):
        if self.__dict__.get('_E_t') is not None:
            for k, v in value.items():
                self.__dict__['_E_t'][k] = torch.as_tensor(float(v), dtype=self.dtype, device=self.dev)
            self.__dict__['_E_cache'] = (-1, None)
        else:
            self.__dict__['_E'] = value

    def __init__(self, model, device='cpu', dtype=torch.float64, device_time=None, cuda_graph=None):
        self._check_input(model)
        settle_bounds(model)
        self.model = model
        self.dev = torch.device(device)
        if self.dev.type == 'cuda' and self.dev.index is not None:
            torch.cuda.set_device(self.dev)            # the compiled kernels start on the current device
        self.dtype = dtype
        tt = lambda a: torch.as_tensor(np.asarray(a), dtype=dtype, device=self.dev)
        nn = model.nn
        self.nn = nn
        self.X0 = tt(model.X0)
        rot = np.zeros(nn, bool) if model.rot is None else np.asarray(model.rot, bool)
        self.rot = torch.as_tensor(rot, device=self.dev)
        z = lambda: torch.zeros(nn, 3, dtype=dtype, device=self.dev)
        self.u, self.v, self.a, self.w, self.wdot, self.th = z(), z(), z(), z(), z(), z()
        self.fint, self.mint, self.fcont, self.mcont, self.fext, self.mext = z(), z(), z(), z(), z(), z()
        self.rf, self.rm = z(), z()
        self.fadd = z()
        self.t, self.inc = 0., 0
        self.stop = False                       # set by monitors (sensors.py) to end run()
        self.ke_mask = torch.ones(nn, dtype=torch.bool, device=self.dev)
        # blocks, masses
        m = torch.zeros(nn, dtype=dtype, device=self.dev)
        Ir = torch.zeros(nn, dtype=dtype, device=self.dev)
        self.global_step = None                 # increment from the assembled solid blocks (model.dt_global)
        if getattr(model, 'dt_global', None) and (getattr(model, 'dt_nodal', None) or model.ams is not None or model.dt_min_target):
            raise ValueError('dt_global cannot be combined with dt_nodal or mass scaling to an increment')
        if self._sum_dt and (getattr(model, 'dt_nodal', None) or model.ams is not None):
            raise ValueError("dt_bound = 'element' cannot be combined with dt_nodal or selective mass scaling, which take the stiffness of the "
                             "elements from their standard steps")
        for b in model.blocks:
            b.setup(self)
        warn_shear_factor(model.blocks)
        dte = [b.stable_dt() for b in model.blocks]
        self._dt_block0 = [float(d.min()) for d in dte]
        self._dt_last = dict(enumerate(dte))    # element time steps of each block (last evaluation)
        if getattr(model, 'dt_global', None):
            from crashproof.explicit.global_step import GlobalStep
            self.global_step = GlobalStep(self, **model.dt_global)
        self.dt_elem = self._min_dt(min(self._dt_block0) if dte else np.inf)
        target = model.dt_min_target / model.dt_factor if model.dt_min_target else 0.
        fixed = set_deterministic(True)          # sums in a fixed order: equal runs start from equal masses on CUDA
        try:
            for b, d in zip(model.blocks, dte):
                scale = torch.clamp((target / d) ** 2, min=1.) if target else torch.ones_like(d)
                mb, ib = b.masses(scale)
                shell_viscosity.scale_mass(b, scale)
                m += mb
                Ir += ib
        finally:
            set_deterministic(fixed)
        self._share_masses(m, Ir)
        self.mass_unscaled = None
        if model.added_mass is not None:
            m += tt(model.added_mass)
        self.mass, self.Ir = m, Ir
        self.dt = model.dt_factor * (max(self.dt_elem, target) if target else self.dt_elem)
        self.dt_prev = self.dt
        self.dt_const = self.dt if target and model.ams is None else None
        if model.v0 is not None:
            self.v = tt(model.v0).clone()
        if model.w0 is not None:
            self.w = tt(model.w0).clone() * self.rot[:, None]
        # prescribed degrees of freedom
        self.presc = torch.zeros(nn, 6, dtype=torch.bool, device=self.dev)
        self._presc = []
        for p in model.prescribed:
            nodes = torch.as_tensor(np.asarray(p.nodes), dtype=torch.long, device=self.dev)
            dofs = list(p.dofs)
            val = torch.broadcast_to(tt(p.value), (len(nodes), len(dofs))).clone()
            self.presc[nodes[:, None], torch.as_tensor(dofs, device=self.dev)[None, :]] = True
            self._presc.append((nodes, dofs, p.kind, val, p.amplitude))
        if model.ams is not None:
            model.ams.setup(self)                  # may change self.dt (target time step)
        for w in model.walls:
            w.setup(self)
        link_ties(model)                           # ties on RBE2/RBE3 nodes before these elements
        for r in model.rigid:
            r.setup(self)
        self._surface = None                       # the contacts see the mid-surfaces of shells with an offset
        if getattr(model, 'contact_shift', None) is not None and model.contacts:
            from crashproof.explicit.offset_surface import OffsetSurface
            self._surface = OffsetSurface(self)
        for c in model.contacts:
            c.setup(self._surface or self)
        # nodal time step with contact interfaces (model.dt_nodal, OpenRadioss default control)
        self.nodal_dt = None
        if getattr(model, 'dt_nodal', None) and model.ams is None and not model.dt_min_target:
            from crashproof.explicit.nodal_dt import NodalTimeStep
            self.nodal_dt = NodalTimeStep(self)
            dte = [b.stable_dt() for i, b in enumerate(model.blocks) if i in self.nodal_dt.blocks]
            self.dt = model.dt_factor * min(self.dt_elem, self.nodal_dt(self, dte))
            self.dt_prev = self.dt
        self.__dict__['_E'] = dict(ALLWK=0., ALLIE=0., ALLHG=0., ALLKE=0., ALLCT=0., ALLDMD=0., ALLPD=0., ALLCD=0.)
        self._ect = ()                              # energies of the contacts at the last look at them, read with ALLCT
        self._wk = 0.
        # initial accelerations at t = 0 (undeformed, stress-free start): loads, and the forces
        # of the initial velocities (cycle 0, below)
        for ld in model.loads:
            if hasattr(ld, 'add_fext'):                # follower loads (/PLOAD): own evaluation
                if hasattr(ld, 'setup'):
                    ld.setup(self)                     # adds the load of t = 0 to fext
                else:
                    ld.add_fext(self, 0.)
                continue
            q = np.unique(np.asarray(ld.nodes), return_counts=True)
            if len(q[0]) and q[1].max() > 1:     # an indexed sum keeps one of the values
                raise ValueError('model.loads: a load on dof %d lists node(s) %s more than once; remove the repeats, or add their values'
                                 % (ld.dof, ', '.join(map(str, q[0][q[1] > 1][:10]))))
            nodes = torch.as_tensor(np.asarray(ld.nodes), dtype=torch.long, device=self.dev)
            tgt = self.fext if ld.dof < 3 else self.mext
            tgt[nodes, ld.dof % 3] += torch.as_tensor(np.asarray(ld.value), dtype=dtype,
                                                      device=self.dev) * ld.amplitude(0.)
        # cycle 0 (OpenRadioss, increment 0): the forces of the initial velocities; with zero
        # increment only their viscous terms are non-zero (hourglass and membrane damping of
        # QEPH, quadratic hourglass viscosity of Ishell 1/4, bulk viscosity of solids). The
        # contacts are not called: no contact force at t = 0.
        for x in (self.fint, self.mint, self.fcont, self.mcont):
            x.zero_()
        if self._any(bool(self.v.abs().max() > 0) or bool((self.w * self.rot[:, None]).abs().max() > 0)):
            for b in model.blocks:
                b.forces(self, 1e-300)
            self._share_forces()
        fnet = self.fext + self.fcont - self.fint
        mnet = self.mext + self.mcont - self.mint
        if model.ams is not None:
            # scaled mass; the prescribed dofs start at rest (zero accelerations)
            zero = torch.zeros(nn, 6, dtype=dtype, device=self.dev)
            a, wd = model.ams.accelerations(self, fnet, mnet, self.dt, zero)
            self.fadd = model.ams.coupling_force()
        else:
            msafe = torch.where(self.mass > 0, self.mass, torch.ones_like(self.mass))
            Isafe = torch.where(self.Ir > 0, self.Ir, torch.ones_like(self.Ir))
            a = fnet / msafe[:, None]
            wd = mnet / Isafe[:, None] * self.rot[:, None]
            for r in model.rigid:                  # forces of t = 0 that ties and RBE3 move to other nodes
                if hasattr(r, 'initial_acceleration'):
                    r.initial_acceleration(self, a, wd)
        self.a = a * (~self.presc[:, :3])
        self.wdot = wd * self.rot[:, None] * (~self.presc[:, 3:])
        self._E_ke()
        if any(getattr(w, 'needs_cycle0', False) for w in model.walls):
            # hooks that set an initial state or move forces between nodes (pretension sections,
            # hand-over of a preloaded state): initial accelerations from the internal forces,
            # through the hooks and rigid bodies (crashproof.explicit.initial_state)
            from crashproof.explicit.initial_state import initial_accelerations
            initial_accelerations(self)
            self.E['ALLIE'] = float(sum(b.eint.sum() for b in model.blocks)) if model.blocks else 0.
        ok, why = self.device_time_support()
        if device_time is None:
            device_time = ok and self.dev.type == 'cuda' and self.device_time_pays()
        elif device_time and not ok:
            raise ValueError('device-time mode not supported: %s' % why)
        self.device_time = bool(device_time)
        self._dev_ready = False
        if cuda_graph is None:
            cuda_graph = False
        if cuda_graph and not (self.device_time and self.dev.type == 'cuda'):
            raise ValueError('cuda_graph needs the device-time mode on CUDA')
        self.cuda_graph = bool(cuda_graph)
        self._short = ShortIncrement(self.dt)

    def device_time_support(self):
        r"""``(True, '')`` if the model supports the device-time mode, else ``(False, reason)``"""
        m = self.model
        if m.ams is not None:
            return False, 'selective mass scaling'
        if getattr(m, 'dt_global', None):
            return False, 'the increment from the assembled mesh (dt_global)'
        from crashproof.explicit.sensors import monitor_why_not
        bad = hook_why_not(m) or load_why_not(m) or monitor_why_not(m)
        if bad:
            return False, bad
        for b in m.blocks:
            if not hasattr(b, 'forces_dev'):
                return False, 'block %s is not compiled%s' % (type(b).__name__, _why_torch(b))
        for c in m.contacts:                                   # (GatedContact forwards the attributes of its contact)
            why = getattr(c, 'device_time', None)              # the reason of a contact that needs numbers on the host, compiled or not
            if why or not (hasattr(c, 'forces_dev') and hasattr(c, 'stable_dt_t')):
                return False, why or 'contact %s is not compiled' % type(c).__name__
            if not (c.tstart <= 0. and c.tstop >= m.T):
                return False, 'contact %s not active over the whole run' % type(c).__name__
        from crashproof.explicit.fused_rbe2 import FusedRBE2, why_not as rbe2_why_not
        from crashproof.explicit.fused_rbe3 import FusedRBE3
        from crashproof.explicit.rbe import RBE2
        from crashproof.explicit.fused_rigid import FusedRigidBody
        from crashproof.explicit.fused_tied import FusedTiedType2, why_not as tie_why_not
        for r in m.rigid:
            if isinstance(r, FusedTiedType2):
                continue
            if type(r).__name__ == 'TiedType2':
                return False, 'tied interface %s is not compiled%s' % (
                    r.name, ': ' + tie_why_not(r) if tie_why_not(r) else '')
            if isinstance(r, RBE2) and not isinstance(r, FusedRBE2):
                bad = rbe2_why_not(r, m)
                return False, 'rigid element %s is not compiled%s' % (r.name, ': ' + bad if bad else ' (fuse_rigid compiles it)')
            if not isinstance(r, (FusedRigidBody, FusedRBE2, FusedRBE3)):
                return False, 'rigid body %s is not compiled' % type(r).__name__
        return True, ''

    #: ties from which the default mode is taken for a model with contacts (:meth:`device_time_pays`)
    MANY_TIES = 3

    def device_time_pays(self):
        r"""Whether the device-time mode is taken without being asked, if it is supported: not with contacts and ``MANY_TIES`` or more tied interfaces

        The masses of the tied nodes (:func:`~crashproof.explicit.rigid.contact_masses`) are combined tie by tie at each use in the device-time mode, and kept
        in the other one. On an A100 a deck with nine ties took 22.9 ms per increment against 10.6 ms.
        """
        from crashproof.explicit.tied import TiedType2
        m = self.model
        return not m.contacts or sum(isinstance(r, TiedType2) for r in m.rigid) < self.MANY_TIES

    # ---------------------------------------------------------------------------------------
    # hooks of the domain decomposition (crashproof.explicit.distributed); one process: no effect
    def _check_input(self, model):
        r"""Refuse numbers that are not finite (a batch and a decomposed run have looked at the whole models before)"""
        check_input(model)

    def _share_masses(self, m, Ir):
        r"""Complete the nodal masses and inertias of the element blocks over the partitions, in place"""

    def _share_forces(self):
        r"""Complete ``fint`` and ``mint`` over the partitions, in place (after the element blocks)"""

    def _min_dt(self, d):
        r"""Smallest of the element time steps ``d`` of the partitions (float)"""
        return d

    def _min_dt_t(self, d):
        r""":meth:`_min_dt` of a device scalar (device-time mode)"""
        return d

    def _any(self, flag):
        r"""``True`` if ``flag`` is true in any partition"""
        return flag

    def _own(self, x):
        r"""Nodal quantity ``x`` (nn, 3) of a sum over the nodes, zero at the nodes that another
        partition counts"""
        return x

    # hooks of a batch in the device-time mode (crashproof.explicit.batch_models), where every design has its own increment
    def _nodal(self, x):
        r"""A quantity of the increment as a factor of the nodal arrays (batch: the value of the design of each node)"""
        return x

    def _dt_dev(self):
        r"""Time increment before the end-time truncation, device scalar"""
        return self.__dict__['_dt']

    def _t_dev(self):
        r"""Time at the start of the increment, device scalar"""
        return self.__dict__['_t']

    def _dtp_dev(self):
        r"""Last time increment, device scalar"""
        return self.__dict__['_dtp']

    def _E_dev(self):
        r"""Energies at the end of the increment (dict of device scalars)"""
        return self.__dict__['_E_t']

    def _limit_dt_dev(self, dt):
        r"""Time increment reduced by the hooks with ``limit_dt``, as in :meth:`next_dt`"""
        for w in self.model.walls:
            if hasattr(w, 'limit_dt'):
                dt = self.__dict__['_dt'] = w.limit_dt(self, dt)
        return dt

    def _device_loads(self):
        r"""Loads and prescribed motions of the device-time mode"""
        return DeviceLoads(self)

    def _count_contacts(self):
        r"""Increment counters of the contacts (part of ``pre_dev``), for an increment replayed from a CUDA graph"""
        for c in self.model.contacts:
            c.inc += 1

    # ---------------------------------------------------------------------------------------
    def _apply_prescribed(self, t0, dt):
        r"""Overwrite the half-step velocities of the prescribed dofs for the interval ``t0, t0 + dt``"""
        t1 = t0 + dt
        for nodes, dofs, kind, val, amp in self._presc:
            for j, d in enumerate(dofs):
                tgt = self.v if d < 3 else self.w
                k = d % 3
                if kind == 'fixed':
                    tgt[nodes, k] = 0.
                elif kind == 'velocity':
                    tgt[nodes, k] = val[:, j] * amp(t0 + 0.5 * dt)
                elif kind == 'displacement':
                    cur = self.u if d < 3 else self.th
                    tgt[nodes, k] = (val[:, j] * amp(t1) - cur[nodes, k]) / dt
                else:
                    raise ValueError(kind)

    def _presc_accel(self, t, dt):
        r"""Accelerations of the prescribed dofs at time ``t`` (finite differences of the amplitude)"""
        acc = torch.zeros(self.nn, 6, dtype=self.dtype, device=self.dev)
        for nodes, dofs, kind, val, amp in self._presc:
            for j, d in enumerate(dofs):
                if kind == 'velocity':
                    acc[nodes, d] = val[:, j] * (amp(t + 0.5 * dt) - amp(t - 0.5 * dt)) / dt
                elif kind == 'displacement':
                    acc[nodes, d] = val[:, j] * (amp(t + dt) - 2. * amp(t) + amp(t - dt)) / dt ** 2
        return acc

    def _E_ke(self, vbar=None, wbar=None):
        vbar = self.v if vbar is None else vbar
        wbar = self.w if wbar is None else wbar
        k = self.ke_mask
        ke = 0.5 * (self.mass[k, None] * vbar[k] ** 2).sum() + 0.5 * (self.Ir[k, None] * wbar[k] ** 2).sum()
        ke = float(ke) + sum(r.kinetic_energy() for r in self.model.rigid)
        if self.model.ams is not None:
            ke += self.model.ams.kinetic_energy_added(vbar)
        self.E['ALLKE'] = ke

    # ---------------------------------------------------------------------------------------
    def step(self, dt=None):
        r"""Advance the solution by one increment

        Parameters
        ----------
        dt : float, optional
            Increment, in s. Default ``None``: that of :meth:`next_dt`, shortened to end at ``model.T``. With contacts whose stiffness follows
            the increment (``follows_dt``) :meth:`next_dt` is evaluated for a given one too, unless the caller has done it: the stiffness
            belongs to the increment that the model would take, not to one that was cut.

        Raises
        ------
        RuntimeError
            If the increment of the model is zero or not a number before the end time; the message names the element, node or contact.

        Notes
        -----
        Central differences with half-step velocities, as in :meth:`crashproof.solver.Solver.step`:

        .. math::
            v^{n+1/2} = v^{n-1/2} + \tfrac12(\Delta t^{n} + \Delta t^{n-1})\, a^n, \qquad
            u^{n+1} = u^n + \Delta t^{n}\, v^{n+1/2}

        and the same for the angular velocities `\omega` with the angular accelerations
        `\dot\omega^n = (m_{ext} - m_{int} + m_{cont}) / I_r` (lumped isotropic rotary inertia,
        global axes). Prescribed dofs overwrite their half-step velocities; rigid bodies then set
        the velocities of their nodes from their master. Forces at ``n + 1``: element blocks
        (internal), contacts; accelerations from the lumped mass or, with selective mass
        scaling, from ``model.ams.accelerations``; then the rigid bodies collect the forces of
        their nodes (with ``fadd``) and the prescribed accelerations overwrite theirs.
        The kinetic energy is evaluated with the full-step velocity
        `v^{n+1} = v^{n+1/2} + \tfrac12 \Delta t\, a^{n+1}`, at the same time as the internal
        energy, which makes the energy balance second-order in the increment.
        """
        if not self.__dict__.get('_sensors_ok'):
            self._check_sensors()
        if self.device_time:
            return self._step_dev(dt)
        if dt is None:
            dt = self.next_dt()
            if dt < self._short.limit:
                self._short.report(self, dt)
            if not dt > 0. and self.t < self.model.T * (1 - 1e-12):          # the run would stand still without a word
                g = governing(self)
                raise RuntimeError('the time increment is %g at t = %.4g (increment %d), no step can be made. It is set by %s. %s'
                                   % (dt, self.t, self.inc, g['what'], g['advice']))
        elif self._dt_at != self.inc and any(getattr(c, 'follows_dt', False) for c in self._dt_contacts()[0]):
            self.next_dt()                         # their stiffness depends on the increment of the model, not on the given one
        if self.t + dt > self.model.T * (1 - 1e-12):
            dt = self.model.T - self.t
        if not dt > 0.:
            return
        dtavg = 0.5 * dt if self.inc == 0 else 0.5 * (dt + self.dt_prev)   # v^{1/2} = v^0 + dt/2 a^0
        ck = self._compiled_loops()                # the nodal loops compiled (fused_step.py), or None: torch
        # work of the velocity overwrite at prescribed dofs (the impulse of a step in a prescribed
        # velocity, which the finite-difference reaction misses; ~0 for smooth amplitudes)
        if ck is not None:
            self._wk += ck.start(self, dtavg, dt)
        else:
            self.v = self.v + dtavg * self.a
            self.w = (self.w + dtavg * self.wdot) * self.rot[:, None]
            vp, wp = self.v.clone(), self.w.clone()
            self._apply_prescribed(self.t, dt)
            pt, pr = self.presc[:, :3], self.presc[:, 3:]
            self._wk += float(self._own(0.5 * self.mass[:, None] * (self.v ** 2 - vp ** 2))[pt].sum()
                              + self._own(0.5 * self.Ir[:, None] * (self.w ** 2 - wp ** 2))[pr].sum())
        if self.model.ams is not None:
            self.model.ams.overwrite_work(self, vp, dt)
        for w in self.model.walls:
            w.update_velocity(self, dtavg, dt)
        for r in self.model.rigid:
            r.update_velocity(self, dtavg, dt)
        # forces at n + 1
        rf_old, rm_old = self.rf, self.rm
        f_old, m_old = self.fext, self.mext
        if ck is not None:
            ck.move(self, dt)
        else:
            du = dt * self.v
            self.u = self.u + du
            self.th = self.th + dt * self.w
            for x in (self.fint, self.mint, self.fcont, self.mcont):
                x.zero_()
            self.fext = torch.zeros_like(self.u)
            self.mext = torch.zeros_like(self.u)
        for ld in self.model.loads:
            if hasattr(ld, 'add_fext'):                # follower loads (/PLOAD) on the current geometry
                ld.add_fext(self, self.t + dt)
                continue
            if hasattr(ld, 'weigh'):                   # compiled gravity
                ld.weigh(self, ld.amplitude(self.t + dt))
                continue
            nodes = torch.as_tensor(np.asarray(ld.nodes), dtype=torch.long, device=self.dev)
            tgt = self.fext if ld.dof < 3 else self.mext
            tgt[nodes, ld.dof % 3] += torch.as_tensor(np.asarray(ld.value), dtype=self.dtype,
                                                      device=self.dev) * ld.amplitude(self.t + dt)
        for b in self.model.blocks:
            b.forces(self, dt)
        self._share_forces()
        if self._surface is not None:
            self._surface.advance(dt)
        for c in self.model.contacts:
            c.forces(self._surface or self, dt)
        if self._surface is not None:
            self._surface.collect()
        t1 = self.t + dt
        ams = self.model.ams
        if ck is None:
            fnet = self.fext + self.fcont - self.fint
            mnet = self.mext + self.mcont - self.mint
            acc = self._presc_accel(t1, dt)
        if ck is not None:
            a, wd = ck.accelerations(self)
        elif ams is not None:
            # selective mass scaling: solve the non-diagonal mass system for the accelerations
            a, wd = ams.accelerations(self, fnet, mnet, dt, acc)
            self.fadd = ams.coupling_force()
        else:
            msafe = torch.where(self.mass > 0, self.mass, torch.ones_like(self.mass))
            Isafe = torch.where(self.Ir > 0, self.Ir, torch.ones_like(self.Ir))
            a = fnet / msafe[:, None]
            wd = mnet / Isafe[:, None] * self.rot[:, None]
        for w in self.model.walls:
            w.update_acceleration(self, a, wd)
        for r in self.model.rigid:
            r.update_acceleration(self, a, wd)
        for w in self.model.walls:
            if hasattr(w, 'after_kinematics'):     # damping at the nodes of ties and RBE2/RBE3
                w.after_kinematics(self, a, wd)
        if ck is not None:
            ck.overwrite(self, a, wd, dt)
        else:
            a = torch.where(self.presc[:, :3], acc[:, :3], a)
            wd = torch.where(self.presc[:, 3:], acc[:, 3:], wd)
            if ams is not None:
                self.rf = ams.reactions(self, a, fnet)
            else:
                self.rf = torch.where(self.presc[:, :3], self.mass[:, None] * a - fnet, torch.zeros_like(a))
            self.rm = torch.where(self.presc[:, 3:], self.Ir[:, None] * wd - mnet, torch.zeros_like(wd))
        for r in self.model.rigid:
            if hasattr(r, 'reactions'):
                r.reactions(self)                  # reactions of a master with prescribed motion (whole body)
        self.a, self.wdot = a, wd
        # kinetic energy at n + 1 with the full-step velocity v^{n+1/2} + dt/2 a^{n+1}, and the work of the external forces
        if ck is not None:
            ke, wk = ck.sums(self, a, wd, dt, (rf_old, f_old), (rm_old, m_old))
            self.E['ALLKE'] = ke + sum(r.kinetic_energy() for r in self.model.rigid)
            self._wk += wk
        else:
            self._E_ke(self.v + 0.5 * dt * a, self.w + 0.5 * dt * wd)
            dth = dt * self.w
            self._wk += float(self._own(0.5 * (rf_old + self.rf + f_old + self.fext) * du).sum()
                                     + self._own(0.5 * (rm_old + self.rm + m_old + self.mext) * dth).sum())
        # external work: loads, reactions and rigid walls (OpenRadioss counts the wall work there)
        self.E['ALLWK'] = self._wk + float(sum(w.work for w in self.model.walls))
        if ams is not None:
            self.E['ALLWK'] += ams.work
        if ck is not None:
            self.E._stale.update(LAZY)            # evaluated when they are read
        else:
            for k, x in self._element_energies().items():
                self.E[k] = x
        self.dt_prev = dt
        self.t = t1
        self.inc += 1
        for x in self.model.monitors:              # sensors, stop criteria, output (sensors.py)
            x.after_step(self)
            self.stop |= bool(getattr(x, 'stop', False))

    @property
    def contact_energies(self):
        r"""Energy of each contact of the model (list of floats; empty where only their sum is known: a design of a batch, a gathered model)

        They are read together with :attr:`E`, in the device-time mode in the same synchronisation."""
        self.E['ALLCT']
        return list(self._ect)

    def _contact_energies_t(self):
        r"""Energies of the contacts as scalars on the device, for the synchronisation that reads the energies"""
        return [torch.as_tensor(c.energy_t(), dtype=self.dtype, device=self.dev) for c in self.model.contacts if hasattr(c, 'energy_t')]

    def _element_energies(self):
        r"""Energies that are sums over the elements and the contacts, at the end of the last increment"""
        B = self.model.blocks
        self._ect = [float(c.energy) for c in self.model.contacts]
        return {'ALLIE': float(sum(b.eint.sum() for b in B)) if B else 0.,
                'ALLHG': float(sum(getattr(b, 'ehg', torch.zeros(1)).sum() for b in B)) if B else 0.,
                'ALLCT': float(sum(self._ect)),
                'ALLDMD': float(_dissipated(B, 'damage', 0.)),
                'ALLPD': float(_dissipated(B, 'plastic', 0.)),
                'ALLCD': float(_dissipated(B, 'creep', 0.))}

    def _compiled_loops(self):
        r"""The compiled nodal loops (:class:`~crashproof.explicit.fused_step.CompiledStep`), or ``None``: torch"""
        if self.compiled_step is None:             # not yet decided
            from crashproof.explicit.fused_step import why_not
            self.compiled_step = why_not(self) is None
        if not self.compiled_step:
            return None
        ck = self.__dict__.get('_ck')
        if ck is None:
            from crashproof.explicit.fused_step import CompiledStep
            ck = self._ck = CompiledStep(self)
        if type(self.__dict__['_E']) is not LazyEnergies:
            self.__dict__['_E'] = LazyEnergies(self, self.__dict__['_E'])
        return ck

    def _check_sensors(self):
        r"""Refuse sensors that are used and never evaluated (:func:`~crashproof.explicit.sensors.check_sensors`), once"""
        from crashproof.explicit.sensors import check_sensors
        views = self.__dict__.get('views')
        for m in [getattr(self, 'global_model', self.model)] if views is None else [v.model for v in views]:
            check_sensors(m, self.__dict__.get('_items', ()))
        self._sensors_ok = True

    def next_dt(self):
        r"""Time increment of the next step

        ``model.dt_factor`` times the smallest of the element time steps (on the current geometry
        for blocks with a ``stable_dt_current(solver)`` method, else on the initial geometry) and
        the contact time steps (``contact.stable_dt()``, from the last increment), as OpenRadioss
        recomputes it every cycle; with ``model.dt_nodal`` also the nodal time step of
        OpenRadioss with contact interfaces (:class:`crashproof.explicit.nodal_dt.NodalTimeStep`,
        element and interface stiffness of the last increment; :attr:`nodal_dt`). With conventional mass scaling to a target
        (``model.dt_min_target``) it is the constant :attr:`dt_const`. With selective mass scaling
        it is ``model.ams.next_dt(self)`` (by default also limited by the contacts that can
        touch in the next increment). Objects of ``model.walls`` with a ``limit_dt(solver, dt)``
        method (e.g. /DAMP, which shortens the increment as OpenRadioss does) may reduce it last, in every
        increment from the value without them. Sets and returns :attr:`dt`.
        """
        dt = self._next_dt_raw()
        for w in self.model.walls:
            if hasattr(w, 'limit_dt'):
                dt = w.limit_dt(self, dt)
        self._store_dt(dt)
        self._dt_at = self.inc
        return dt

    #: increment for which :meth:`next_dt` was evaluated last
    _dt_at = -1

    def current_dt(self):
        r"""Evaluate the element time steps on the current geometry (before the safety factor), into ``_dt_last``

        Blocks with ``dt_of_others`` (fasteners, cohesive contacts, springs without mass) come last: their time steps depend on those
        of the elements at their nodes and on the parts of all other joints there (:mod:`crashproof.explicit.joint_sum`). The values
        depend on the geometry only, not on the earlier evaluations, and are the same with torch and compiled blocks (compiled shells write into the same tensor in every
        increment, torch blocks return a new one). The increment is not changed.
        """
        old = {} if self.__dict__.get('_graph') is None else dict(self._dt_last)
        start_joints(self)
        for i, b in self._dt_order():
            if not hasattr(b, 'stable_dt_current'):
                continue
            x = b.stable_dt_current(self)
            if x is not None:                                      # None: block of a design in a batch that has ended
                self._dt_last[i] = x
        for i, y in old.items():                                   # CUDA graphs write into the tensors that they know
            x = self._dt_last[i]
            if x is not y and x.shape == y.shape and x.dtype == y.dtype:
                self._dt_last[i] = y.copy_(x)

    def drop_dt(self, block, kill):
        r"""Time steps of deleted elements: infinite, or what the block gives for them (:func:`write_deleted`)

        Parameters
        ----------
        block : int
            Number of the block in ``model.blocks``.
        kill : (ne,) bool tensor
            The deleted elements.
        """
        write_deleted(self, block, kill, dt_copies(self, block))

    def _dt_order(self):
        r"""Numbers and blocks in the order in which their time steps are evaluated: blocks with ``dt_of_others`` last"""
        B = list(enumerate(self.model.blocks))
        return sorted(B, key=lambda q: bool(getattr(q[1], 'dt_of_others', False)))

    @property
    def short_increment(self):
        r"""``None``, or what set the increment when it fell below 1 % of the first one: a dict
        (:attr:`crashproof.explicit.short_increment.ShortIncrement.found`)"""
        return self._short.found

    def _dt_sources(self):
        r"""Last element time steps for :func:`~crashproof.explicit.short_increment.governing`: ``(number of the block, block, rows of the
        elements or None for all, time steps)``"""
        ams, f = self._dt_ams(), self.model.dt_factor
        if ams is not None:                                    # the steps with the added mass contain a safety factor
            ids = ams.scaled_ids(self.model.blocks)
            eff = {i: x / f for i, x in zip(ids, ams.dt_eff)}
        for i, b in enumerate(self.model.blocks):
            if ams is None:
                yield i, b, None, self._dt_last[i]
            else:
                yield i, b, None, eff[i] if i in eff else b.stable_dt_current(self) if hasattr(b, 'stable_dt_current') else b.stable_dt()

    def _dt_ams(self):
        r"""Selective mass scaling of the whole model, or ``None``"""
        return self.model.ams

    def _dt_contacts(self):
        r"""Contacts whose time steps limit the increment, and the nodal masses in their numbering"""
        return self.model.contacts, self.mass

    def _dt_agree(self, best):
        r"""The answer of all processes of a decomposed run"""
        return best

    def _join_dt(self, d, x):
        r"""The step ``d`` with a contact of the step ``x``, both floats or both tensors: the smaller one, or with a block that has
        ``dt_bound = 'element'`` that of the sum of the two stiffnesses (:func:`crashproof.explicit.step_bound.step`)"""
        return join_steps(d, x, self._sum_dt)

    @property
    def _sum_dt(self):
        r"""Whether contacts add their stiffness to that of the elements: a block of the model, in a decomposed run of the whole one, has
        ``dt_bound = 'element'``, or the increment comes from the assembled mesh"""
        m = getattr(self, 'global_model', None) or self.model
        return bool(getattr(m, 'dt_global', None)) or any(getattr(b, 'dt_bound', 'standard') == 'element' for b in m.blocks)

    def _next_dt_raw(self):
        if self.model.ams is not None:
            return self.model.ams.next_dt(self)
        if self.model.dt_min_target:
            return self.dt_const
        start_joints(self)
        d = np.inf
        nod, glob, rest, worst, soft = self.nodal_dt, self.global_step, math.inf, math.inf, math.inf
        dte = {}
        for i, b in self._dt_order():                              # joints last, as current_dt: they read the steps of the elements
            if hasattr(b, 'stable_dt_current'):
                x = b.stable_dt_current(self)
                self._dt_last[i] = x
                y = float(x.min())
            else:
                x = None
                y = self._dt_block0[i]
            d = min(d, y)
            if glob is not None:
                if i in glob.ids:
                    worst = min(worst, y)
                elif i in glob.massless:
                    soft = self._join_dt(soft, y)
                else:
                    rest = min(rest, y)
            if nod is not None and i in nod.blocks:
                dte[i] = b.stable_dt() if x is None else x
        dte = [dte[i] for i in sorted(dte)]
        d = self._min_dt(d)
        self.dt_elem = d
        if glob is not None:
            d = self._join_dt(min(rest, glob(self, [self._dt_last[i] for i in glob.ids], worst)), soft)
        if nod is not None:
            d = min(d, nod(self, dte))
        free, own = d, self.dt_elem
        add = glob is not None and any(getattr(b, 'dt_bound', 'standard') == 'element' for b in self.model.blocks)
        for c in self.model.contacts:
            if hasattr(c, 'stable_dt'):                         # the contacts of a decomposed run come as one object: one step each where their stiffnesses add up
                for x in c.stable_dts() if self._sum_dt and hasattr(c, 'stable_dts') else (c.stable_dt(),):
                    d = self._join_dt(d, float(x))
                    own = join_steps(own, float(x), add)
        if glob is not None:
            d = min(d, glob.touch(self, free))
            if soft == math.inf:                                # the increment without the option: the pairs in reach can ask for less
                d = max(d, own)
        self.dt = self.model.dt_factor * d
        return self.dt

    def run(self, T=None, every=None, callback=None):
        r"""Step to ``T``, or until a monitor sets :attr:`stop`

        Parameters
        ----------
        T : float, optional
            End time, in the time unit of the model. Default ``model.T``.
        every : int, optional
            Number of increments between two calls of ``callback``. Default ``None``: no calls.
        callback : callable, optional
            Called as ``callback(solver)`` at the end of every ``every``-th increment.

        Raises
        ------
        NotFiniteError
            The energies are not finite at the end (:mod:`crashproof.explicit.finite`), unless a monitor has stopped the run.
        """
        T = self.model.T if T is None else T
        if self.device_time:
            self._T_run = T
            try:
                while not self.stop:
                    if not self._dev_ready or self._free <= 0:
                        self._check_point()
                        if not self._t_host < T * (1 - 1e-12):
                            break
                    self.step()
                    if callback is not None and every and self.inc % every == 0:
                        callback(self)
                self._last_look()
                self._check_end()
            finally:
                self._T_run = None
            return
        while self.t < T * (1 - 1e-12) and not self.stop:
            self.step()
            if callback is not None and every and self.inc % every == 0:
                callback(self)
        self._check_end()

    def _check_end(self):
        r"""Refuse a result that is not finite at the end of :meth:`run`; a monitor that stopped the run has its own reason"""
        if not self.stop:
            check_solver(self)

    # ---------------------------------------------------------------------------------------
    # device-time mode
    def _to_device_time(self):
        r"""Move the time, increments, work and energies to device scalars (first increment of
        the device-time mode)"""
        D = self.__dict__
        sc = lambda x: torch.as_tensor(float(x), dtype=self.dtype, device=self.dev).clone()
        for name in ('_t', '_dt', '_dtp', '_dtc'):
            if D.get(name) is not None and not isinstance(D[name], torch.Tensor):
                D[name] = sc(D[name])
        if not isinstance(D.get('_wk'), torch.Tensor):
            D['_wk'] = sc(D['_wk'])
        if D.get('_E_t') is None:
            E = D.pop('_E')
            D['_E_t'] = {k: sc(E.get(k, 0.)) for k in _EKEYS}
            D['_E_cache'] = (-1, None)
        # flat indices of the prescribed dofs and of the nodes with kinetic energy (the order of
        # the boolean selections of the default mode, so the sums are the same)
        self._pt_idx = torch.nonzero(self.presc[:, :3].reshape(-1)).reshape(-1)
        self._pr_idx = torch.nonzero(self.presc[:, 3:].reshape(-1)).reshape(-1)
        self._ke_idx = torch.nonzero(self.ke_mask).reshape(-1)
        # loads and prescribed motions, evaluated from the device scalars of the time
        self._devloads = self._device_loads()
        for w in self.model.walls:
            w.start_dev(self)
        self._start_monitors()
        self._bad = torch.zeros((), dtype=torch.bool, device=self.dev)
        # the nodal state that the device-time phases update in place (fewer tensors for the
        # CUDA graphs to copy back): tensors of their own (the initial ones may share memory
        # with the arrays of the model or with each other)
        for name in ('v', 'w', 'u', 'th', 'rf', 'rm', 'fext', 'mext'):
            D[name] = D[name].clone()
        for name in ('_ph_du', '_rf_old', '_rm_old', '_f_old', '_m_old'):
            D[name] = torch.zeros_like(D['u'])
        self._free = 0
        self._t_host = float(D['_t'].min())
        if self.cuda_graph:
            from crashproof.explicit.step_graph import StepGraph
            self._graph = StepGraph(self)
        self._dev_ready = True

    def _to_host_time(self):
        r"""Numbers again in place of the device scalars of :meth:`_to_device_time`: a restart file of the device-time mode, read by a solver in
        the default mode"""
        D = self.__dict__
        for name in ('_t', '_dt', '_dtp', '_dtc', '_wk'):
            if isinstance(D.get(name), torch.Tensor):
                D[name] = float(D[name])
        Et = D.pop('_E_t', None)
        if Et is not None:
            D['_E'] = {k: float(x) for k, x in Et.items()}
        D.pop('_E_cache', None)

    def _start_monitors(self):
        r"""Put the sensors and stop criteria on the device (:class:`~crashproof.explicit.sensors.DeviceMonitors`)"""
        from crashproof.explicit.sensors import DeviceMonitors
        self._devmon = DeviceMonitors(self)

    def _last_look(self):
        r"""Judge the stop criteria at the end of :meth:`run`, if the host did not look after the last increment"""
        if self._dev_ready:
            self._devmon.last_look(self)
            self.stop |= any(x.stop for x in self._devmon.stops)

    def _check_point(self):
        r"""Host check of the device-time mode (one synchronisation): reads ``t`` and the last
        increment, raises for an increment that started at the end time or a rotation increment
        of a rigid body that did not converge, and sets the number of increments that may run
        before the next check"""
        if not self._dev_ready:
            self._to_device_time()
        D = self.__dict__
        g = D.get('_rigid_group')
        err = g.err.any() if g is not None and g.built else torch.zeros((), dtype=torch.bool, device=self.dev)
        # with the energies, so that they need no reading of their own at the end of the run
        E = [torch.as_tensor(D['_E_t'][k], dtype=self.dtype, device=self.dev) for k in _EKEYS] + self._contact_energies_t()
        t, dt, bad, e, *E = torch.stack([D['_t'], D['_dt'], self._bad.to(self.dtype), err.to(self.dtype)] + E).tolist()
        D['_E_cache'], self._ect = (self.inc, dict(zip(_EKEYS, E))), E[len(_EKEYS):]
        if bad:
            raise RuntimeError('device-time mode: an increment started at the end time (the time increment grew '
                               'more than DT_GROWTH = %g times between two host checks)' % DT_GROWTH)
        if e:
            g.check()
        self._t_host = t
        if self.inc and dt < self._short.limit and t < self.model.T * (1 - 1e-12):
            self._short.report(self, dt)
        Tr = self.__dict__.get('_T_run')
        Tm = self.model.T if Tr is None else min(Tr, self.model.T)
        if self.inc and dt > 0:                    # a short increment (after a restart in a peak of the stiffness) grows back to the mean one
            dt = max(dt, t / self.inc)
        n = math.floor((Tm - t) / (DT_GROWTH * dt)) - 1 if dt > 0 and math.isfinite(dt) else 0
        self._free = max(n, 0)
        return t

    def _dt_const_dev(self):
        r"""Constant increment of conventional mass scaling; a tensor of its own if a hook may reduce it (:meth:`_limit_dt_dev`)"""
        D = self.__dict__
        return D['_dtc'].clone() if self._limits() else D['_dt']

    def _limits(self):
        r"""Whether a hook may reduce the increment"""
        return any(hasattr(w, 'limit_dt') for w in self.model.walls)

    def _next_dt_dev(self):
        r"""Device version of :meth:`_next_dt_raw` (same minima, no synchronisation)"""
        if self.model.dt_min_target:
            return self._dt_const_dev()
        start_joints(self)
        nod = self.nodal_dt
        d = torch.full((), math.inf, dtype=self.dtype, device=self.dev)
        dte = {}
        for i, b in self._dt_order():
            if hasattr(b, 'stable_dt_current'):
                x = b.stable_dt_current(self)
                self._dt_last[i] = x
                d = torch.minimum(d, x.min())
            else:
                x = None
                d = torch.clamp(d, max=self._dt_block0[i])
            if nod is not None and i in nod.blocks:
                dte[i] = b.stable_dt() if x is None else x
        dte = [dte[i] for i in sorted(dte)]
        d = self._min_dt_t(d)
        self._dt_elem_t = d
        if nod is not None:
            d = torch.minimum(d, nod.min_t(self, dte))
        for c in self.model.contacts:
            d = self._join_dt(d, c.stable_dt_t())
        dt = self.model.dt_factor * d
        self.__dict__['_dt'] = dt
        return dt

    def _step_dev(self, dt=None):
        r""":meth:`step` in the device-time mode (same operations on device scalars), in the
        phases of :class:`~crashproof.explicit.step_graph.StepGraph`: :meth:`_dev_a1` (time
        increment, velocities, displacements, contact rebuild test), :meth:`_dev_a2` (element
        forces), the contact rebuilds (host), :meth:`_dev_b` (contact forces, accelerations,
        energies). With ``cuda_graph`` the phases are replayed from CUDA graphs."""
        if not self._dev_ready:
            self._to_device_time()
        checked = False
        if self._free <= 0:
            self._check_point()
            checked = self._free <= 0
        keep = None
        # the stiffness of a contact may depend on the increment of the model, not on the given one (:meth:`step`)
        given = dt if dt is not None and any(getattr(c, 'follows_dt', False) for c in self.model.contacts) else None
        if dt is not None and given is None:
            if self.model.dt_min_target:           # the next increments use the constant one again
                keep = self.__dict__['_dt'].clone()
            self._store_dt(float(dt))              # fills the device scalar in place
        g = self.__dict__.get('_graph')
        if not checked and dt is None and g is not None:
            self._free -= 1
            g.step()
        else:
            # eager; with graphs, the rebound state is copied back into the graphs' tensors
            run = (lambda f: f()) if g is None or not g.ready() else g.eager
            run(lambda: self._dev_dt(dt is None) if given is None else self._dev_dt(True, given))
            if checked:
                if not self._dev_advances():
                    if keep is not None:
                        self.__dict__['_dt'].copy_(keep)
                    if self._t_host < self.model.T * (1 - 1e-12):       # not the end: the state is not finite
                        self._last_look()
                        if not self.stop:
                            raise RuntimeError('device-time mode: time increment %g at t = %g' % (float(self._ph_dt), self._t_host))
                    return
            else:
                self._free -= 1
            run(self._dev_a1)
            ev = self._flags_async()
            run(self._dev_a2)
            self._dev_rebuild(self._flags_wait(ev))
            run(self._dev_b)
        if keep is not None:
            self.__dict__['_dt'].copy_(keep)
        self.inc += 1
        self.__dict__['_E_cache'] = (-1, None)
        self._after_dev()

    def _after_dev(self):
        r"""The monitors after an increment: those with a state on the device were evaluated by :meth:`_dev_b`, and the host looks at them
        when it is time to (:class:`~crashproof.explicit.sensors.DeviceMonitors`); the others are called"""
        mon = self._devmon
        if mon.look(self):
            self._contacts_switched()
        for x in self.model.monitors:
            if not any(x is q for q in mon.items):
                x.after_step(self)
            self.stop |= bool(getattr(x, 'stop', False))

    def _contacts_switched(self):
        r"""A sensor switched a contact: other operations from the next increment on, so the CUDA graphs are made again"""
        g = self.__dict__.get('_graph')
        if g is not None:
            g.reset(probe=True)

    def _dev_advances(self):
        r"""Whether the increment of :meth:`_dev_dt` is positive (one synchronisation, near the end time)"""
        return float(self._ph_dt) > 0.

    def _dev_dt(self, new_dt=True, given=None):
        r"""Device-time phase 0: the time increment (:meth:`_next_dt_dev`, end-time truncation); ``given``: another one for the motion, after the evaluation of that of
        the model"""
        D = self.__dict__
        T = self.model.T
        dt = self._limit_dt_dev(self._next_dt_dev()) if new_dt else D['_dt']
        if given is not None:
            dt = torch.full_like(dt, float(given))
        t = D['_t']
        dt = torch.where(t + dt > T * (1 - 1e-12), T - t, dt)
        self._ph_dt = dt
        self._bad = self._bad | (dt <= 0.)

    def _dev_a1(self):
        r"""Device-time phase 1: half-step velocities, prescribed dofs, rigid bodies,
        displacements, zeroed forces, contact rebuild tests (no synchronisation)"""
        D = self.__dict__
        dt, t = self._ph_dt, D['_t']
        dtavg = 0.5 * dt if self.inc == 0 else 0.5 * (dt + D['_dtp'])
        # in place (the same operations as v + dtavg a etc.), so that the CUDA graphs need not
        # copy the new state back into the tensors they read
        nod = self._nodal
        self.v.add_(nod(dtavg) * self.a)
        self.w.add_(nod(dtavg) * self.wdot).mul_(self.rot[:, None])
        vp, wp = self.v.clone(), self.w.clone()
        # prescribed dofs: flat indices, no host synchronisation (the indexed assignment of the
        # default mode copies the dof index to the device)
        self._devloads.evaluate(t, dt)
        self._devloads.velocities(self, dt)
        self._dev_work_presc(vp, wp)
        for w in self.model.walls:
            w.update_velocity_dev(self, dtavg, dt)
        for r in self.model.rigid:
            r.update_velocity(self, dtavg, dt)
        du = torch.mul(nod(dt), self.v, out=self._ph_du)
        self.u.add_(du)
        self.th.add_(nod(dt) * self.w)
        # the reactions and external forces of the start of the increment (for the work)
        self._rf_old.copy_(self.rf)
        self._rm_old.copy_(self.rm)
        self._f_old.copy_(self.fext)
        self._m_old.copy_(self.mext)
        for x in (self.fint, self.mint, self.fcont, self.mcont, self.fext, self.mext):
            x.zero_()
        self._devloads.forces(self)
        if self._surface is not None:
            self._surface.advance(dt)
        for c in self.model.contacts:
            c.pre_dev(self._surface or self)

    def _dev_work_presc(self, vp, wp):
        r"""Work of the overwrite of the prescribed velocities (``vp``, ``wp``: before it), as in :meth:`step`"""
        D, own = self.__dict__, self._own
        D['_wk'] = D['_wk'] + (own(0.5 * self.mass[:, None] * (self.v ** 2 - vp ** 2)).reshape(-1)[self._pt_idx].sum()
                               + own(0.5 * self.Ir[:, None] * (self.w ** 2 - wp ** 2)).reshape(-1)[self._pr_idx].sum())

    def _flags_async(self):
        r"""Start copying the rebuild flags of the contacts to the host (CUDA: pinned memory and
        an event, so that the element forces are queued before the host waits)"""
        cs = self.model.contacts
        if not cs or self.dev.type != 'cuda':
            return None
        f = torch.stack([c._rb_flag for c in cs])
        pin = self.__dict__.get('_pin')
        if pin is None or pin.numel() != len(cs):
            pin = torch.zeros(len(cs), dtype=torch.bool, pin_memory=True)
            self.__dict__['_pin'] = pin
        pin.copy_(f, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        return ev

    def _flags_wait(self, ev):
        r"""The rebuild flags started by :meth:`_flags_async` (host bools), or ``None``"""
        if ev is None:
            return None
        ev.synchronize()
        return self.__dict__['_pin'].tolist()

    def _dev_a2(self):
        r"""Device-time phase 2: element forces (no synchronisation)"""
        for b in self.model.blocks:
            b.forces_dev(self, self._ph_dt)
        self._share_forces()

    def _dev_deletions(self):
        r"""Take the elements that the increment has deleted out of the contacts, before their searches. The host asks once for all contacts, after the element
        forces: one synchronisation, and none without a contact whose elements can be deleted"""
        q = [(c, c.deletions_t()) for c in self.model.contacts if getattr(c, 'idel', 0) and hasattr(c, 'deletions_t')]
        q = [(c, f) for c, f in q if f is not None]
        if q:
            for (c, _), new in zip(q, torch.stack([f for _, f in q]).tolist()):
                if new:
                    c.deleted_dev(self._surface or self)

    def _dev_rebuild(self, flags=None):
        r"""Contact rebuilds (host): the schedule and the displacement flags of :meth:`_dev_a1`
        (``flags``: host values, else one synchronisation per interface not due by schedule)"""
        self._dev_deletions()
        for k, c in enumerate(self.model.contacts):
            if c.need_rebuild_dev(None if flags is None else flags[k]):
                c.rebuild_dev(self._surface or self, self._ph_dt)

    def _dev_b(self):
        r"""Device-time phase 3: contact forces, accelerations, reactions, energies (no
        synchronisation)"""
        D = self.__dict__
        dt = self._ph_dt
        for c in self.model.contacts:
            c.post_dev(self._surface or self, dt)
        if self._surface is not None:
            self._surface.collect()
        fnet = self.fext + self.fcont - self.fint
        mnet = self.mext + self.mcont - self.mint
        t1 = D['_t'] + dt
        acc = self._acc_presc = self._devloads.accelerations(dt)       # always the same tensor
        msafe = torch.where(self.mass > 0, self.mass, torch.ones_like(self.mass))
        Isafe = torch.where(self.Ir > 0, self.Ir, torch.ones_like(self.Ir))
        a = fnet / msafe[:, None]
        wd = mnet / Isafe[:, None] * self.rot[:, None]
        for w in self.model.walls:
            w.update_acceleration_dev(self, a, wd)
        for r in self.model.rigid:
            r.update_acceleration(self, a, wd)
        for w in self.model.walls:
            if hasattr(w, 'after_kinematics'):
                w.after_kinematics(self, a, wd)
        a = torch.where(self.presc[:, :3], acc[:, :3], a)
        wd = torch.where(self.presc[:, 3:], acc[:, 3:], wd)
        torch.where(self.presc[:, :3], self.mass[:, None] * a - fnet, torch.zeros_like(a), out=self.rf)
        torch.where(self.presc[:, 3:], self.Ir[:, None] * wd - mnet, torch.zeros_like(wd), out=self.rm)
        for r in self.model.rigid:
            if hasattr(r, 'reactions'):
                r.reactions(self)
        self.a, self.wdot = a, wd
        self._dev_energies(dt, t1)
        D['_dtp'] = dt
        D['_t'] = t1
        self._update_monitors()

    def _update_monitors(self):
        r"""Evaluate the sensors and stop criteria on the device, at the end of :meth:`_dev_b`"""
        self._devmon.update(self)

    def _dev_energies(self, dt, t1):
        r"""Energies and external work at the end ``t1`` of the increment (part of :meth:`_dev_b`)"""
        D = self.__dict__
        a, wd, du = self.a, self.wdot, self._ph_du
        # kinetic energy at n + 1 with the full-step velocity
        vbar, wbar = self.v + 0.5 * dt * a, self.w + 0.5 * dt * wd
        k = self._ke_idx
        ke = 0.5 * (self.mass[k, None] * vbar[k] ** 2).sum() + 0.5 * (self.Ir[k, None] * wbar[k] ** 2).sum()
        if self.model.rigid:
            ke = ke + sum(r.kinetic_energy_t() for r in self.model.rigid)
        Et = D['_E_t']
        Et['ALLKE'] = ke
        dth = dt * self.w
        own = self._own
        D['_wk'] = D['_wk'] + (own(0.5 * (self._rf_old + self.rf + self._f_old + self.fext) * du).sum()
                               + own(0.5 * (self._rm_old + self.rm + self._m_old + self.mext) * dth).sum())
        Et['ALLWK'] = D['_wk'] + sum((w.work_t() for w in self.model.walls), 0.)
        Et['ALLIE'] = sum(b.eint.sum() for b in self.model.blocks) if self.model.blocks else Et['ALLIE'] * 0.
        # from a zero of the type of the solver: blocks without hourglass energy (springs, tetrahedra) leave it as it is
        Et['ALLHG'] = sum((b.ehg.sum() for b in self.model.blocks if hasattr(b, 'ehg')), torch.zeros_like(Et['ALLHG']))
        Et['ALLCT'] = sum(c.energy_t() for c in self.model.contacts) if self.model.contacts else Et['ALLCT'] * 0.
        Et['ALLDMD'] = _dissipated(self.model.blocks, 'damage', Et['ALLDMD'] * 0.)
        Et['ALLPD'] = _dissipated(self.model.blocks, 'plastic', Et['ALLPD'] * 0.)
        Et['ALLCD'] = _dissipated(self.model.blocks, 'creep', Et['ALLCD'] * 0.)
