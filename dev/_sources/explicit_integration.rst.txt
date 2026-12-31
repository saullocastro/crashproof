The explicit increment
======================

Both solvers integrate the semi-discrete equations of motion with central
differences. For a model with prescribed motions and no loads they read

.. math::
    :label: ov-motion

    \boldsymbol{M} \boldsymbol{a} = -\boldsymbol{f}_{int}(\boldsymbol{u})
    \quad \text{(free degrees of freedom)}, \qquad
    \boldsymbol{u} = \bar{\boldsymbol{u}}(t)
    \quad \text{(prescribed degrees of freedom)},

with a diagonal (lumped) mass matrix `\boldsymbol{M}` and the internal force
`\boldsymbol{f}_{int}` of the current stresses. The general solver adds the
external and the contact forces on the right-hand side, and the same equation
for the rotations with the lumped rotary inertia. The analysis is always
geometrically non-linear.

With a lumped mass every increment is explicit: no system of equations is
solved, and the cost is that of one evaluation of the forces. This chapter
gives the update, which is common to both solvers, then the order of one
increment and the choice of its size in the general solver, and last what is
particular to the coupon solver.


Central differences with half-step velocities
---------------------------------------------

With the increments `\Delta t_{n+1} = t_{n+1} - t_n` (``dt``) and
`\Delta t_n` (``dt_prev``), one increment of the free degrees of freedom
reads

.. math::
    :label: ei-cd

    \boldsymbol{v}_{n+1/2} &= \boldsymbol{v}_{n-1/2}
        + \frac{\Delta t_{n+1} + \Delta t_n}{2} \, \boldsymbol{a}_n \\
    \Delta \boldsymbol{u} &= \Delta t_{n+1} \boldsymbol{v}_{n+1/2}, \qquad
    \boldsymbol{u}_{n+1} = \boldsymbol{u}_n + \Delta \boldsymbol{u} \\
    \boldsymbol{a}_{n+1} &= -\boldsymbol{M}^{-1}
        \boldsymbol{f}_{int}(\boldsymbol{u}_{n+1})

In the coupon solver there are no other forces. The internal force
`\boldsymbol{f}_{int}` is computed from the stresses updated with the displacement increment `\Delta \boldsymbol{u}` (``du``),
see :doc:`c3d8_element` and :doc:`kinematics_frames`. Its first increment
starts from rest, `\boldsymbol{v}_{-1/2} = \boldsymbol{a}_0 = \boldsymbol{0}`,
with `\Delta t_0 = 0`. It keeps `\Delta t` fixed during the
analysis, except for the last increment, which is shortened to end at the
step time ``T``.

The mass matrix is the row-sum lumped mass: the mass of node `a` is

.. math::
    :label: ei-mass

    m_a = \sum_e \sum_{g=1}^{8} N_a(\boldsymbol{\xi}_g) \,
          \rho_e^s \, \det \boldsymbol{J}_{0,g},

where `\boldsymbol{\xi}_g` are the eight Gauss points of unit weight,
`\det \boldsymbol{J}_{0,g}` the Jacobian determinant of the reference
configuration and `\rho_e^s` the density of the element after mass scaling.
A node without mass raises an error when the solver is built.

The general solver lumps the mass of each block with the rule of the element
(``masses()``) and adds a lumped isotropic rotary inertia at the nodes with
rotations.


One increment of the general solver
-----------------------------------

:meth:`~crashproof.explicit.solver.CrashSolver.step` advances the solution by
one increment `\Delta t^n`. The objects of the model enter at fixed places,
always in the same order, so that every feature is a hook and the loop
itself does not change when a feature is added:

1. **Velocities.** `v^{n+1/2} = v^{n-1/2} + \tfrac12(\Delta t^n +
   \Delta t^{n-1}) a^n`, and the same for the angular velocities at the
   nodes with rotations.
2. **Prescribed motions** overwrite the half-step velocities of their
   degrees of freedom; the work of the overwrite (the impulse of a jump in a
   prescribed velocity) is added to the external work.
3. **Walls** (``model.walls``: rigid walls and damping) act on the
   half-step velocities of their secondary nodes, before the rigid bodies,
   as in OpenRadioss.
4. **Rigid bodies and constraints** (``model.rigid``) set the velocities of
   their dependent nodes from their master.
5. **Displacements** `u^{n+1} = u^n + \Delta t^n v^{n+1/2}`.
6. **Forces at** `t^{n+1}`: external loads (concentrated loads with their
   amplitude, follower loads on the current geometry), then the internal
   forces and moments of every element block (``block.forces``), then the
   contact forces (``contact.forces``).
7. **Accelerations** from the net force `f_{ext} + f_{cont} - f_{int}`:
   division by the lumped mass and rotary inertia, or the solution of the
   scaled mass system of selective mass scaling (``model.ams``).
8. **Walls and rigid bodies again**: the walls collect their reactions, the
   rigid bodies and constraints sum the forces of their nodes and integrate
   their master; the prescribed accelerations overwrite theirs.
9. **Reactions** at the prescribed degrees of freedom,
   `r = m a - f` (with selective mass scaling `\hat M a - f`).
10. **Energies** (:doc:`energies`), then the **monitors** (``after_step``); a monitor
    with ``stop`` set ends :meth:`~crashproof.explicit.solver.CrashSolver.run`.

The start differs from a plain increment in one point: the initial
accelerations come from the loads at `t = 0` and from the internal forces of
a cycle with a zero increment, in which the strain increments vanish and
only the viscous forces of the initial velocities remain (hourglass and
membrane damping, bulk viscosity), as the cycle 0 of OpenRadioss. The first
half step is `v^{1/2} = v^0 + \tfrac12 \Delta t\, a^0`, with `a^0` from the
equations of motion of the constrained model (Radioss Theory Manual, "Numerical
Starting Procedure"): the forces of `t = 0` on the nodes of rigid bodies and RBE2, on
tied nodes and on RBE3 reference nodes act on the nodes that carry them.

The loads and the prescribed motions are functions of
time through an :class:`~crashproof.explicit.model.Amplitude`: constant,
piecewise linear or smooth step.


Time increment of the general solver
------------------------------------

:meth:`~crashproof.explicit.solver.CrashSolver.next_dt` recomputes the
increment before every step, as OpenRadioss does: ``dt_factor`` times the
smallest of the element time steps and the contact time steps. The element
time step of a shell is its characteristic length over the plane-stress
wave speed, evaluated on the current geometry for the blocks that provide
``stable_dt_current``; the contact time step limits the increment where the
penalty stiffness of a node exceeds what its mass can carry. Four things
change this:

* the nodal time step (``dt_nodal='interface'``, below) may be smaller than
  that of the elements;
* conventional mass scaling to a target (``dt_min_target``) fixes the
  increment and adds mass to the elements that would need a smaller one;
* selective mass scaling sets the increment itself
  (``model.ams.next_dt``), by default also limited by the contacts
  that can touch in the next increment (:doc:`explicit_mass_scaling`);
* objects of ``model.walls`` with a ``limit_dt`` method may shorten it last
  (Rayleigh damping shortens the increment as OpenRadioss does). With conventional
  mass scaling they do so from the fixed increment,
  :attr:`~crashproof.explicit.solver.CrashSolver.dt_const`, in every step.

The increment is also shortened to end exactly at ``model.T``.
:doc:`explicit_mass_scaling` explains when to use which mass scaling.

**Nodal time step.** With a stiffness-based contact interface and no other
time-step option, OpenRadioss uses the smaller of the element time step and a
nodal time step `\min_i \sqrt{2 m_i / k_i}`, where `k_i` sums the stiffness of
the elements and of the contacts at the node. The model does the same with
``dt_nodal='interface'``
(:class:`~crashproof.explicit.nodal_dt.NodalTimeStep`), and the OpenRadioss
reader sets it for such decks. A rigid body is checked at its main node with
its whole mass, an RBE2 at its independent node. The stiffness of the secondary nodes
of a tie and of the reference node of an RBE3 goes to the nodes that carry their mass
(:class:`~crashproof.explicit.nodal_dt.KinematicNodes`; derived and checked by bisection of the largest stable
increment, not measured on OpenRadioss). The rule and what was measured on OpenRadioss to complete it
are in :mod:`crashproof.explicit.nodal_dt`. It is not used together with mass
scaling.

**Joints without mass.** Springs without mass, fasteners and cohesive contacts have no time step of their own. Theirs is
`2 / \sqrt{\lambda}` with `\lambda = \lambda^0 + \max_I \lambda_I`: the part of the joint and the largest value
`(2 / \Delta t_e)^2` of the elements at its nodes `I`. When a model has several blocks of joints (ties with rupture included; all springs
without mass count as one block), a node gets the sum of the parts of all blocks that act on it, because each of them uses the
whole mass of the node:

.. math::
    \Delta t = \min_I \frac{2}{\sqrt{\lambda^E_I + \sum_k \lambda^k_I}}, \qquad \lambda^E_I = \max_{e \ni I} (2 / \Delta t_e)^2 .

This is below the critical step for any number and mix of them (proof in :mod:`crashproof.explicit.joint_sum`). The sum is also used for
a single block of ties with rupture and for a single block of fasteners with nodes in more than one coupling. In a delamination model
with one cohesive interface between each two layers, an inner layer has two interfaces, whatever the number of layers. The increment is
then `\sqrt{(E + o) / (E + 2 o)}` of that with one interface, where `E` is the part of the shells and `o` that of an interface: 0.95 for
`o = 0.12 E`, 0.82 for `o = E` and at worst 0.71.

**Three-node shells.** The step of a :class:`~crashproof.explicit.shell3.Shell3` element is that of the initial geometry, and less when the
element is crushed: `\Delta t_e = \min(\Delta t_e^0, 2 r_{eq} / \omega_e)` with the frequency `\omega_e` of the element in its current shape
and thickness and with its constant mass
(:meth:`~crashproof.explicit.shell3.Shell3.stable_dt_current`). A triangle of usual shape keeps its first step until about 70 % of
its height, then the step falls as the square root of the height. A run with crushed triangles therefore needs more
increments, and the warning below names the element if it goes too far. Versions before 27 December 2026 kept the first step for the
whole run: a strip pressed to a tenth of its height became unstable without a message, and the QA tube ``crashtriangles`` had 16 %
less internal energy than with a small increment (16771 instead of 20000; now 20047, OpenRadioss 20025). The deletion by time step of the
reader and of ``set_dt_delete`` compares, as before, the step of an element of the current size (``stable_dt_of``). A deleted triangle keeps
its first step and so still limits the increment, unless one of the time-step options is set, which make its step infinite; the same holds for a deleted
:class:`~crashproof.explicit.spring.Spring13` with a mass, with the step of its current length. All other deleted elements have an infinite step.

**Numbers that are not finite.** A nan or an infinite number in the input is refused in the set-up, with the name of the array and the first
index, or the keyword, line and item of an Abaqus deck (:mod:`crashproof.explicit.finite`): one such load spreads through the forces, and the run may
still look healthy. Constants that are infinite on purpose are accepted, such as a failure strain or the force at which a tie breaks.
A run whose energies are no longer finite stops at its next output (a history row, a frame, a restart file, the end of the run) with
:class:`~crashproof.explicit.finite.NotFiniteError`, which names the time and the increment. Between two outputs nothing is looked at, so the cause lies in the interval before.

**When the increment falls towards zero.** A run whose increment becomes very short does not end. The solver warns once when the
increment is below 1 % of the first one, and names the element, joint, contact or node that sets it, its part and what
can be done (:mod:`crashproof.explicit.short_increment`; ``solver.short_increment``, and the event ``short_increment`` of
:doc:`explicit_agent_output`). Normal crash runs stay far above this limit:

.. list-table::
    :header-rows: 1

    * - Run (compiled blocks)
      - Increments
      - Smallest increment / first one
    * - Box beam, TYPE7 (OpenRadioss QA ``AMS/boxbeam`` without ``/AMS``)
      - 34665
      - 0.39
    * - Crash box ``crashsection/box1`` (QA)
      - 1102
      - 0.87
    * - Specimen with failure, ``SUBMODEL/update_v_100`` (QA)
      - 11452
      - 0.96
    * - Tube of 3-node shells, ``crashtriangles`` (QA)
      - 1860
      - 0.75
    * - Tube of 35k 4-node shells (``ShellQEPH``), axial crash
      - 15597
      - 0.52

The usual causes:

- an element is badly deformed: delete it (:class:`~crashproof.explicit.failure.TimeStepErosion`, or a failure criterion), scale its mass, or
  mesh more coarsely;
- a contact or a joint is stiff for the mass of its nodes: lower the stiffness, or add mass;
- stiffness damping: with `\xi = \beta / \Delta t` the increment is `\sqrt{1 + \xi^2} - \xi` times that without damping,
  0.45 at `\beta = 0.9 \Delta t`. This is a constant factor, not a fall.

The command ``python -m crashproof.explicit.short_increment NAME_0000.rad`` runs a deck and prints the increment and its cause.


Prescribed motion in the coupon solver
--------------------------------------

A prescribed degree of freedom follows
`\bar{u}(t) = A(t) \, \bar{u}_1`, with the value at amplitude one,
``presc_val`` (`\bar{u}_1`), and the amplitude `A(t)`. Instead of
integrating its acceleration, its half-step velocity is chosen so that the
displacement at the end of the increment is exact:

.. math::
    :label: ei-presc

    v_{n+1/2} = \frac{A(t_{n+1}) \, \bar{u}_1 - u_n}{\Delta t_{n+1}},
    \qquad u_{n+1} = A(t_{n+1}) \, \bar{u}_1 .

Its acceleration is the second derivative of the prescribed motion,
`\bar{a}_{n+1} = \ddot{A}(t_{n+1}) \, \bar{u}_1`, and its reaction is the
force needed to impose that motion on the node,

.. math::
    :label: ei-reaction

    r_{n+1} = f_{int, n+1} + m \, \bar{a}_{n+1} .

The reactions of the nodes of a group are summed in
:meth:`crashproof.solver.Solver.history`, e.g. the force of a grip, see
:doc:`boundary_conditions`. Including the inertial term `m \bar{a}`, and not
only `f_{int}`, matters early in the step, where the grip accelerates.


Smooth-step amplitude
---------------------

The coupon decks load the grips with the Abaqus ``SMOOTH STEP`` amplitude
from `(0, 0)` to `(T_A, 1)`, :func:`.smooth_step`: with `s = t / T_A`,

.. math::
    :label: ei-smooth

    A = s^3 (10 - 15 s + 6 s^2), \qquad
    \ddot{A} = \frac{60 s - 180 s^2 + 120 s^3}{T_A^2},
    \qquad 0 < s < 1,

and `A = 0` before, `A = 1` after. The amplitude has zero velocity and
zero acceleration at both ends, so the grip starts and stops without a jump
of the inertial forces. The amplitude time ``T_amp`` is read from the deck;
it defaults to the step time. The general solver has the same amplitude
(``Amplitude('smooth')``).


Stable increment of the coupon solver
-------------------------------------

Central differences are conditionally stable. The increment is taken from
the element bound of the stable increment on the reference geometry,
:meth:`crashproof.solver.Solver.stable_dt`:

.. math::
    :label: ei-dt

    \Delta t = \beta \left( \sqrt{1 + b_1^2} - b_1 \right)
    \min_e \frac{L_e^{FB}}{c_e^{max}}, \qquad
    c_e^{max} = \sqrt{\frac{M_e^{max}}{\rho_e^s}},

with the factor `\beta` (``dt_factor``, 0.9 by default), the linear bulk
viscosity parameter `b_1` (:doc:`bulk_viscosity`), whose damping lowers the
stability limit by the factor in brackets, the Flanagan-Belytschko length
`L_e^{FB}` of the element (:doc:`c3d8_element`), and the largest wave
modulus `M_e^{max}` of its material (``wave_modulus_max``): `\lambda + 2
\mu` for the isotropic materials, the largest diagonal stiffness for the
orthotropic material, and the largest eigenvalue of the undamaged stiffness
in Mandel form for ``ccf3d``, see :doc:`materials`. The increment is
computed once, when the solver is built, and kept for the whole analysis.

The increment need not equal that of Abaqus/Explicit: what has to agree is
the model, i.e. the mass, the stiffness, the bulk viscosity and the loading
rate. Abaqus estimates the wave speed of the user material with a modulus
far below the fibre-direction modulus of the layers
(:doc:`explicit_mass_scaling`), while the
solver bounds it with the largest one; on an open-hole coupon deck, Abaqus
ran with its global estimator at about 5.4e-8 s and the solver at 4.1e-8 s.
The coupons of :doc:`verification` ran with `\Delta t` between 2.27e-8 s
and 4.09e-8 s.


References
----------

* Flanagan, D. P., and Belytschko, T. (1981). A uniform strain hexahedron
  and quadrilateral with orthogonal hourglass control. *International
  Journal for Numerical Methods in Engineering*, 17(5), 679-706.
  https://doi.org/10.1002/nme.1620170504
