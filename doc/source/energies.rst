Energies
========

The solver accumulates the whole-model energies of Abaqus/Explicit, with the
same names, so that the energy histories can be compared with the reference.
They are returned by :meth:`crashproof.solver.Solver.history`; the fused
solver keeps them per element and node on the device and sums them when the
history is requested (:meth:`.FusedSolver.sync`).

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
