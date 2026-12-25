Overview and workflow of an analysis
====================================

An analysis has four stages: a deck, a model, a solver that advances
increments, and outputs. This page follows them for the general solver and
points to the chapter on each one. The coupon solver has the same stages with
its own classes, see :doc:`coupon_solver`.

.. code-block:: text

    deck (.rad, .inp)  ->  CrashModel  ->  CrashSolver  ->  run folder, VTK, restart
    or arrays in Python    blocks,         increments       JSON + HDF5
                           constraints,
                           contacts


A first run
-----------

From an OpenRadioss deck::

    from crashproof.explicit.from_radioss import model_from_radioss, solver_from_radioss
    from crashproof.explicit.agent_output import AgentOutput

    model = model_from_radioss('BOX_0000.rad')      # engine deck BOX_0001.rad next to it
    solver = solver_from_radioss(model, device='cuda')
    out = AgentOutput(solver, 'runs/box', hist_dt=0.01, fields_dt=0.5)
    summary = out.run()

The Abaqus/Explicit counterpart is in :doc:`explicit_abaqus_decks`. The same
model can be written without a deck. A 10 mm square aluminium shell, clamped
on one edge and loaded at the opposite one, in mm, s, t, N and MPa::

    import numpy as np
    from crashproof.explicit.model import CrashModel, Prescribed, Load
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    from crashproof.explicit.shell4 import ShellQEPH
    from crashproof.explicit.solver import CrashSolver

    X = np.array([[0., 0., 0.], [10., 0., 0.], [10., 10., 0.], [0., 10., 0.]])
    shell = ShellQEPH([[0, 1, 2, 3]], 1., ElasticPlaneStress(70000., 0.33, 2.7e-9), N=5)
    model = CrashModel(X, rot=np.ones(4, bool), blocks=[shell],
                       prescribed=[Prescribed(np.array([0, 3]), range(6))],
                       loads=[Load(np.array([1, 2]), 2, 1.)], T=1e-4)
    solver = CrashSolver(model)
    solver.run()
    print(solver.u[1:3, 2], solver.E)


Deck
----

:func:`~crashproof.explicit.from_radioss.model_from_radioss` and
:func:`~crashproof.explicit.from_abaqus.model_from_abaqus` read a deck and
build the model. In their default strict mode they raise an error for a
keyword that would change the mechanics and is not reproduced, so a deck that
is read without error runs as described in :doc:`explicit_radioss_decks` and
:doc:`explicit_abaqus_decks`. The approximations are listed in
``model.radioss.notes`` and ``model.abaqus.report``: read them before the
results.


Model
-----

A :class:`~crashproof.explicit.model.CrashModel` is a plain container. What it
holds decides what takes part in an increment:

.. list-table::
    :header-rows: 1
    :widths: 26 48 26

    * - Attribute
      - Content
      - Chapter
    * - ``X0``, ``rot``
      - initial coordinates; mask of the nodes with rotations
      - :doc:`conventions`
    * - ``blocks``
      - element blocks, one object per group of elements of the same
        formulation and material; also the fasteners, the penalty joints, the
        cohesive contact and the ties with rupture
      - :doc:`explicit_elements`, :doc:`explicit_materials`
    * - ``rigid``
      - rigid bodies, RBE2, RBE3 and tied interfaces
      - :doc:`constraints`
    * - ``walls``
      - rigid walls; also damping, pretension sections and other hooks on the
        half-step velocities
      - :doc:`constraints`, :doc:`explicit_output_control`, :doc:`fasteners`
    * - ``contacts``
      - penalty contact interfaces
      - :doc:`contact`
    * - ``prescribed``, ``loads``, ``v0``, ``w0``, ``added_mass``
      - prescribed motions (:class:`~crashproof.explicit.model.Prescribed`),
        concentrated and follower loads
        (:class:`~crashproof.explicit.model.Load`,
        :class:`~crashproof.explicit.pressure.Pressure`), initial velocities,
        nodal masses
      - :doc:`explicit_integration`
    * - ``dt_factor``, ``dt_nodal``, ``dt_min_target``, ``ams``
      - safety factor, nodal time step, conventional and selective mass
        scaling
      - :doc:`explicit_integration`, :doc:`explicit_mass_scaling`
    * - ``monitors``
      - sensors, stop criteria and output, called after each increment
      - :doc:`explicit_output_control`
    * - ``T``
      - duration of the step
      -

An initial state (stresses, thickness, a preload from an implicit run) or a
geometric imperfection is applied to the model at this stage, see
:doc:`explicit_initial_state`. So is the switch to the compiled blocks,
:func:`~crashproof.explicit.fused_shell.fuse_model`, see
:doc:`implementation`.


Solver
------

:class:`~crashproof.explicit.solver.CrashSolver` moves the model to a device
(``'cpu'`` or ``'cuda'``), sets up every object, assembles the lumped masses
and rotary inertias and computes the initial accelerations. Its state is a
set of nodal tensors: displacements ``u``, half-step velocities ``v`` and
``w``, accelerations ``a`` and ``wdot``, and the internal, contact and
external forces and moments.
:meth:`~crashproof.explicit.solver.CrashSolver.step` advances one increment
and :meth:`~crashproof.explicit.solver.CrashSolver.run` steps to the end time
or until a monitor stops the run. The order of the operations is in
:doc:`explicit_integration`.

A solver sets up the objects of its model in place: build a new model for a
second run.


Outputs
-------

* The run folder of :class:`~crashproof.explicit.agent_output.AgentOutput`:
  manifest, status, events and summary in JSON, histories and fields in HDF5,
  with quality checks, see :doc:`explicit_agent_output`.
* VTK files for ParaView, section forces, sensors and restart files, see
  :doc:`explicit_output_control`.
* The energies ``solver.E`` and the nodal state on the solver, for scripts.


Is the result usable?
---------------------

Check in this order; ``summary.json`` has the first three:

1. the energy balance (:doc:`energies`): a drift of a few per cent needs an
   explanation;
2. the hourglass energy ``ALLHG`` against ``ALLIE``, for one-point elements;
3. the added mass and, in a quasi-static analysis, ``ALLKE`` against
   ``ALLIE``;
4. the approximations reported by the deck reader;
5. the influence of the mesh, and of the mass scaling if there is any.
