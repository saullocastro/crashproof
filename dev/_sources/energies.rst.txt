Energies
========

Both solvers accumulate whole-model energies with the names of
Abaqus/Explicit, so that the histories can be compared. The energy balance is
the first check of a run: its error shows an unstable increment or an inverted
element before the force history does. It does not show a contact that creates
energy; for that look at the sign of ``ALLCT`` (:doc:`contact`, "Contact that
gives out energy").


General solver
--------------

The energies are in ``solver.E`` of
:class:`~crashproof.explicit.solver.CrashSolver`:

* ``ALLWK``, the external work: the loads, the reactions of the prescribed
  degrees of freedom (trapezoidal rule on force times displacement
  increment), the work of the velocity overwrites, and the work of the
  rigid walls and of the damping objects, which OpenRadioss also books as
  external work;
* ``ALLIE``, the internal energy of all blocks, including the hourglass
  energy and the bulk-viscosity work;
* ``ALLHG``, the hourglass energy alone;
* ``ALLKE``, the kinetic energy of the nodes and the rigid bodies, with the
  full-step velocity `v^{n+1} = v^{n+1/2} + \tfrac12 \Delta t\, a^{n+1}`
  evaluated at the same time as the internal energy, which makes the
  balance second-order in the increment; with selective mass scaling it
  includes the kinetic energy of the added mass;
* ``ALLCT``, the contact energy: the work of the contact forces with the
  sign reversed (penalty, damping and friction together); the interfaces
  also keep the friction dissipation and the damping work separately;
* ``ALLPD``, ``ALLDMD`` and ``ALLCD``, the energy dissipated by plasticity,
  by damage and by viscoelasticity. All three are parts of ``ALLIE``. The
  material of a block decides where its dissipated energy goes
  (:func:`~crashproof.explicit.solver.dissipation_kind`); ductile damage splits
  it between ``ALLPD`` and ``ALLDMD`` (:doc:`failure`).

For a conservative model `ALLKE + ALLIE + ALLCT - ALLWK` stays at its
initial value, which is the initial kinetic energy. Its drift is the error of
the run.

**What the balance adds for vibration.** With central differences and a constant
increment the work of the trapezoidal rule and the kinetic energy at full
increments differ exactly by a term of the accelerations,

.. math::
    \Delta E_k = \Delta W + \tfrac18\,\Delta t^2\,\Delta\Big(\sum_n m_n\,|\boldsymbol a_n|^2\Big) ,

with the same term of the rotary inertias. It follows from
`v^{n+1} - v^n = \tfrac12\Delta t\,(a^n + a^{n+1})` and `v^{n+1} + v^n = 2 v^{n+1/2} + \tfrac12\Delta t\,(a^{n+1} - a^n)`. For a vibration with the frequency
`\omega` it is up to `(\omega\Delta t)^2/4` of its energy: nothing in smooth motion, most of it near
the stability limit. After a hard impact of a coarse mesh the balance can be 20 % off and
come back, although no energy is created (two sheets that collide, ``tests/test_contact_stack.py``). An error that goes away with
a smaller increment and does not grow is of this kind.

**Comparison with OpenRadioss.** Three conventions differ. OpenRadioss books
the hourglass energy outside its internal energy, the damping of a TYPE7
interface outside its contact energy, and the friction energy as the total
friction work. The time-history writer of the verification
(``verif/crash/run_rad.py``) converts accordingly.


Coupon solver
-------------

The energies are returned by :meth:`crashproof.solver.Solver.history`; the
fused solver keeps them per element and node on the device and sums them when
the history is requested (:meth:`.FusedSolver.sync`).

.. list-table::
    :header-rows: 1
    :widths: 12 88

    * - Name
      - Definition (increment `n \to n + 1`)
    * - ``ALLWK``
      - external work of the prescribed degrees of freedom, trapezoidal in
        the reactions: `\Delta W = \sum \frac{1}{2} (r_n + r_{n+1}) \,
        \Delta u`, :eq:`ei-reaction`
    * - ``ALLIE``
      - internal energy, the stress work in the material frame,
        `\Delta W_{int} = \sum_e \sum_g \frac{1}{2} (\boldsymbol{s}_n +
        \boldsymbol{s}_{n+1}) : \Delta \boldsymbol{e}_g \;
        \det \boldsymbol{J}^{mid}_g`, with the tensor shear components
        counted twice; it does not include the bulk viscosity
    * - ``ALLVD``
      - work of the bulk viscosity stress,
        `\Delta W_{vd} = \sum_e p^{bv}_e \, \Delta
        \bar{\varepsilon}_{vol, e} \, V^{mid}_e`, :eq:`bv-p`
    * - ``ALLKE``
      - kinetic energy of the half-step velocities,
        `\frac{1}{2} \sum m \, v_{n+1/2}^2`, with the scaled mass
    * - ``ALLPD``
      - plastic dissipation,
        `\sum_e \sum_g \mathrm{ener}_g \, \det \boldsymbol{J}_{0,g}`
        over the points of the plastic materials, with the cumulative
        dissipated energy per unit reference volume ``ener`` of each point
        (:doc:`materials`): `\sigma_y \bar{\varepsilon}^p` for the nylon
    * - ``ALLDMD``
      - damage dissipation, the same sum over the points of the damage
        materials: the dissipated energy SDV 19 of ``ccf3d``
    * - ``ALLSE``
      - recoverable (strain) energy, ``ALLIE`` - ``ALLPD`` - ``ALLDMD``

The kind of a material is its attribute ``dissipation`` (``'plastic'``, the
default, ``'damage'`` or ``'none'``), see
:meth:`crashproof.solver.Solver.dissipated`. The ``ccf3d`` stress is linear in
the total strain through its damage variables, so its dissipated energy is
damage, as for the plies of the general solver (lead decision D200).
Abaqus/Explicit books the inelastic energy of a VUMAT (``enerInelas``) in
``ALLPD`` whatever its nature: the Abaqus ``ALLPD`` of a deck with the
``ccf3d`` VUMAT compares with ``ALLPD + ALLDMD`` of this solver. Until
2026-12-23 the solver booked both in ``ALLPD`` (``ALLDMD`` did not exist):
the ``ALLPD`` column of the ``_fd.csv`` files and run folders written before
is the sum ``ALLPD + ALLDMD``, and ``ALLSE`` has the same value as before.

In the absence of other sources of energy the balance

.. math::
    :label: en-balance

    \mathrm{ALLWK} \approx \mathrm{ALLIE} + \mathrm{ALLVD} + \mathrm{ALLKE}

holds up to the error of the time integration. A large violation signals an
invalid state, e.g. ``ALLPD`` larger than ``ALLWK``, as with the inverted
points of :doc:`element_deletion`. In the coupon runs of
:doc:`verification` the final ``ALLKE`` was below 0.5 % of ``ALLWK``, in
Abaqus/Explicit and in the runs of this solver that reached the end of the
step.

The kinetic energy uses the scaled mass, so it includes the inertia added by
mass scaling, as in Abaqus/Explicit.
