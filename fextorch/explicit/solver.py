r"""
Central-difference solver of the general explicit model (:mod:`fextorch.explicit.solver`)
=========================================================================================

:class:`CrashSolver` integrates a :class:`fextorch.explicit.model.CrashModel` in time with central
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
- ``model.ams`` (selective mass scaling, :class:`fextorch.explicit.ams.AMS`): ``setup(solver)``,
  ``next_dt(solver)``, ``accelerations(solver, fnet, mnet, dt, acc)`` in place of the
  lumped-mass division, ``coupling_force()`` (kept in ``solver.fadd``), ``reactions(solver, a,
  fnet)``, ``kinetic_energy_added(v)``.
"""
import numpy as np
import torch


class CrashSolver:
    r"""Central-difference integration of a :class:`~fextorch.explicit.model.CrashModel`

    Parameters
    ----------
    model : CrashModel
        The model; its blocks, rigid bodies and contacts are set up on ``device``.
    device : str or torch.device
        ``'cpu'`` or ``'cuda'``.
    dtype : torch.dtype
        Floating-point type (``torch.float64``).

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
    nodal_dt : NodalTimeStep or None
        The nodal time step of OpenRadioss with contact interfaces
        (:class:`fextorch.explicit.nodal_dt.NodalTimeStep`), when ``model.dt_nodal`` is set
        (not with selective or conventional mass scaling); ``nodal_dt.dt_node`` and
        ``nodal_dt.node`` give the smallest nodal time step of the last increment and its node.
    E : dict
        Energies: ALLWK (external work incl. reactions), ALLIE (internal, incl. hourglass),
        ALLHG (hourglass), ALLKE (kinetic, with the full-step velocity of time ``n``; with
        selective mass scaling including the kinetic energy of the added mass,
        ``model.ams.kinetic_energy_added``), ALLCT (contact).

    Notes
    -----
    **Start.** The initial accelerations `a^0`, `\dot\omega^0` come from the loads at
    ``t = 0`` and, when there are initial velocities, from the internal forces of a cycle 0
    with a zero increment (``block.forces(solver, 1e-300)``), as the cycle 0 of OpenRadioss:
    the strain increments vanish and only the viscous forces of the initial velocities remain
    (QEPH hourglass and membrane damping, the quadratic hourglass viscosity of the
    Belytschko-Tsay shell, bulk viscosity). Contacts are not evaluated at ``t = 0``. The
    accelerations use the lumped mass or the scaled mass (``model.ams``); the prescribed dofs
    start with zero acceleration. The first half step is `v^{1/2} = v^0 + \tfrac12 \Delta t\,
    a^0`.
    """

    def __init__(self, model, device='cpu', dtype=torch.float64):
        self.model = model
        self.dev = torch.device(device)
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
        for b in model.blocks:
            b.setup(self)
        dte = [b.stable_dt() for b in model.blocks]
        self._dt_block0 = [float(d.min()) for d in dte]
        self.dt_elem = min(self._dt_block0) if dte else np.inf
        target = model.dt_min_target / model.dt_factor if model.dt_min_target else 0.
        for b, d in zip(model.blocks, dte):
            scale = torch.clamp((target / d) ** 2, min=1.) if target else torch.ones_like(d)
            mb, ib = b.masses(scale)
            m += mb
            Ir += ib
        self.mass_unscaled = None
        if model.added_mass is not None:
            m += tt(model.added_mass)
        self.mass, self.Ir = m, Ir
        self.dt = model.dt_factor * (max(self.dt_elem, target) if target else self.dt_elem)
        self.dt_prev = self.dt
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
        for r in model.rigid:
            r.setup(self)
        for c in model.contacts:
            c.setup(self)
        # nodal time step with contact interfaces (model.dt_nodal, OpenRadioss default control)
        self.nodal_dt = None
        if getattr(model, 'dt_nodal', None) and model.ams is None and not model.dt_min_target:
            from fextorch.explicit.nodal_dt import NodalTimeStep
            self.nodal_dt = NodalTimeStep(self)
            dte = [b.stable_dt() for i, b in enumerate(model.blocks) if i in self.nodal_dt.blocks]
            self.dt = model.dt_factor * min(self.dt_elem, self.nodal_dt(self, dte))
            self.dt_prev = self.dt
        self.E = dict(ALLWK=0., ALLIE=0., ALLHG=0., ALLKE=0., ALLCT=0.)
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
        if bool(self.v.abs().max() > 0) or bool((self.w * self.rot[:, None]).abs().max() > 0):
            for b in model.blocks:
                b.forces(self, 1e-300)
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
        self.a = a * (~self.presc[:, :3])
        self.wdot = wd * self.rot[:, None] * (~self.presc[:, 3:])
        self._E_ke()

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
            Increment, in s. Default ``None``: :attr:`dt`, shortened to end at ``model.T``.

        Notes
        -----
        Central differences with half-step velocities, as in :meth:`fextorch.solver.Solver.step`:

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
        if dt is None:
            dt = self.next_dt()
        if self.t + dt > self.model.T * (1 - 1e-12):
            dt = self.model.T - self.t
        if not dt > 0.:
            return
        dtavg = 0.5 * dt if self.inc == 0 else 0.5 * (dt + self.dt_prev)   # v^{1/2} = v^0 + dt/2 a^0
        self.v = self.v + dtavg * self.a
        self.w = (self.w + dtavg * self.wdot) * self.rot[:, None]
        vp, wp = self.v.clone(), self.w.clone()
        self._apply_prescribed(self.t, dt)
        # work of the velocity overwrite at prescribed dofs (the impulse of a step in a prescribed
        # velocity, which the finite-difference reaction misses; ~0 for smooth amplitudes)
        pt, pr = self.presc[:, :3], self.presc[:, 3:]
        self._wk += float((0.5 * self.mass[:, None] * (self.v ** 2 - vp ** 2))[pt].sum()
                          + (0.5 * self.Ir[:, None] * (self.w ** 2 - wp ** 2))[pr].sum())
        for w in self.model.walls:
            w.update_velocity(self, dtavg, dt)
        for r in self.model.rigid:
            r.update_velocity(self, dtavg, dt)
        du = dt * self.v
        self.u = self.u + du
        self.th = self.th + dt * self.w
        # forces at n + 1
        rf_old, rm_old = self.rf, self.rm
        f_old, m_old = self.fext, self.mext
        for x in (self.fint, self.mint, self.fcont, self.mcont):
            x.zero_()
        self.fext = torch.zeros_like(self.u)
        self.mext = torch.zeros_like(self.u)
        for ld in self.model.loads:
            if hasattr(ld, 'add_fext'):                # follower loads (/PLOAD) on the current geometry
                ld.add_fext(self, self.t + dt)
                continue
            nodes = torch.as_tensor(np.asarray(ld.nodes), dtype=torch.long, device=self.dev)
            tgt = self.fext if ld.dof < 3 else self.mext
            tgt[nodes, ld.dof % 3] += torch.as_tensor(np.asarray(ld.value), dtype=self.dtype,
                                                      device=self.dev) * ld.amplitude(self.t + dt)
        for b in self.model.blocks:
            b.forces(self, dt)
        for c in self.model.contacts:
            c.forces(self, dt)
        fnet = self.fext + self.fcont - self.fint
        mnet = self.mext + self.mcont - self.mint
        t1 = self.t + dt
        acc = self._presc_accel(t1, dt)
        ams = self.model.ams
        if ams is not None:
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
        # kinetic energy at n + 1 with the full-step velocity v^{n+1/2} + dt/2 a^{n+1}
        self._E_ke(self.v + 0.5 * dt * a, self.w + 0.5 * dt * wd)
        # energies
        dth = dt * self.w
        self._wk += float((0.5 * (rf_old + self.rf + f_old + self.fext) * du).sum()
                                 + (0.5 * (rm_old + self.rm + m_old + self.mext) * dth).sum())
        # external work: loads, reactions and rigid walls (OpenRadioss counts the wall work there)
        self.E['ALLWK'] = self._wk + float(sum(w.work for w in self.model.walls))
        self.E['ALLIE'] = float(sum(b.eint.sum() for b in self.model.blocks)) if self.model.blocks else 0.
        self.E['ALLHG'] = float(sum(getattr(b, 'ehg', torch.zeros(1)).sum() for b in self.model.blocks)) \
            if self.model.blocks else 0.
        self.E['ALLCT'] = float(sum(c.energy for c in self.model.contacts)) if self.model.contacts else 0.
        self.dt_prev = dt
        self.t = t1
        self.inc += 1
        for x in self.model.monitors:              # sensors, stop criteria, output (sensors.py)
            x.after_step(self)
            self.stop |= bool(getattr(x, 'stop', False))

    def next_dt(self):
        r"""Time increment of the next step

        ``model.dt_factor`` times the smallest of the element time steps (on the current geometry
        for blocks with a ``stable_dt_current(solver)`` method, else on the initial geometry) and
        the contact time steps (``contact.stable_dt()``, from the last increment), as OpenRadioss
        recomputes it every cycle; with ``model.dt_nodal`` also the nodal time step of
        OpenRadioss with contact interfaces (:class:`fextorch.explicit.nodal_dt.NodalTimeStep`,
        element and interface stiffness of the last increment; :attr:`nodal_dt`). With conventional mass scaling to a target
        (``model.dt_min_target``) the increment stays at :attr:`dt`. With selective mass scaling
        it is ``model.ams.next_dt(self)`` (by default without the contact time steps, as
        OpenRadioss under ``/DT/AMS``). Objects of ``model.walls`` with a ``limit_dt(solver, dt)``
        method (e.g. /DAMP, which shortens the increment as OpenRadioss does) may reduce it last.
        Sets and returns :attr:`dt`.
        """
        dt = self._next_dt_raw()
        for w in self.model.walls:
            if hasattr(w, 'limit_dt'):
                dt = w.limit_dt(self, dt)
        self.dt = dt
        return dt

    def _next_dt_raw(self):
        if self.model.ams is not None:
            return self.model.ams.next_dt(self)
        if self.model.dt_min_target:
            return self.dt
        d = np.inf
        nod = self.nodal_dt
        dte = []
        for i, (b, d0) in enumerate(zip(self.model.blocks, self._dt_block0)):
            if hasattr(b, 'stable_dt_current'):
                x = b.stable_dt_current(self)
                d = min(d, float(x.min()))
            else:
                x = None
                d = min(d, d0)
            if nod is not None and i in nod.blocks:
                dte.append(b.stable_dt() if x is None else x)
        self.dt_elem = d
        if nod is not None:
            d = min(d, nod(self, dte))
        for c in self.model.contacts:
            if hasattr(c, 'stable_dt'):
                d = min(d, float(c.stable_dt()))
        self.dt = self.model.dt_factor * d
        return self.dt

    def run(self, T=None, every=None, callback=None):
        r"""Step to ``T`` (default ``model.T``), calling ``callback(self)`` every ``every`` increments"""
        T = self.model.T if T is None else T
        while self.t < T * (1 - 1e-12) and not self.stop:
            self.step()
            if callback is not None and every and self.inc % every == 0:
                callback(self)
