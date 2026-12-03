Output and control of a run
===========================

A crash analysis is controlled by what happens in it: a load is switched on
when an impactor arrives, the run stops when the impactor has stopped, the
crush force is measured through a cut. These objects are *monitors*: they
are called after every increment (``after_step(solver)``) and may stop the
run. They are kept in ``model.monitors`` or driven by
:class:`~fextorch.explicit.sensors.Controls`, which steps the solver, calls
the items in order, applies the increment limits of the damping objects and
stops when an item asks for it.


Section forces
--------------

A :class:`~fextorch.explicit.sections.Section` (``/SECT``) measures the
force and moment transmitted through a cut: the nodes on the cut and the
elements on one side of it are given, and the section force is the sum of
the internal forces of those elements at those nodes. Across a crushed tube
it is the crush force, free of the inertia of the impactor. The element
forces are recorded where the blocks add them to the solver
(:func:`~fextorch.explicit.sections.attach_sections`), so no block needs to
know about sections. The output is an impulse, as the ``/TH/SECTIO`` output
of OpenRadioss (:func:`~fextorch.explicit.sections.impulse`).


Sensors and stop criteria
-------------------------

Sensors (:mod:`fextorch.explicit.sensors`) watch a quantity and become
active when a criterion has held for a given time: time, nodal velocity,
distance between nodes, an energy, and logical combinations of other
sensors. Their state switches loads and prescribed motions
(:class:`~fextorch.explicit.sensors.SensorAmplitude`) and contacts
(:class:`~fextorch.explicit.sensors.GatedContact`), and can stop the run. A
sensor active at the end of increment `n` acts from the forces of `n + 1`.
:class:`~fextorch.explicit.sensors.StopCriteria` adds the criteria of a
``/STOP`` card (energy error, smallest increment, sensors), and
:class:`~fextorch.explicit.sensors.ArrestSensor` the stop at arrest of a
crush study: the impactor velocity along the impact direction reaches zero
and the run continues for a delay.


Damping and relaxation
----------------------

:mod:`fextorch.explicit.damping` takes energy out of the solution in the
three ways of OpenRadioss: Rayleigh damping `C = \alpha M + \beta K` on a
node group (:class:`~fextorch.explicit.damping.RayleighDamping`, ``/DAMP``),
dynamic relaxation with a damping of period `T`
(:class:`~fextorch.explicit.damping.DynamicRelaxation`, ``/DYREL``), and
kinetic relaxation, which sets all velocities to zero at every maximum of
the kinetic energy (:class:`~fextorch.explicit.damping.KineticRelaxation`,
``/KEREL``). They act on the accelerations before the walls, rigid bodies
and prescribed motions, through the wall hook of the solver
(:func:`~fextorch.explicit.damping.add_damping`). Their work is booked in
the external work, as OpenRadioss does, so the energy balance holds with
damping. Stiffness damping shortens the increment, and the solver applies
the shortening of OpenRadioss. Use them for a preload or a quasi-static step
before the dynamic event, not during it.


Restart
-------

:func:`~fextorch.explicit.restart.save_restart` writes the complete state of
a solver and its model, and of any further objects (sections, sensors,
output writers), to one file; :func:`~fextorch.explicit.restart.load_restart`
puts it into a solver built afresh from the same input. The state is
gathered without a list of names, from every tensor, array and number held
by the solver, the model and their objects, so a new feature is saved
without changes of the restart code. A continued run equals the
uninterrupted one bit for bit on the same device and build.
:class:`~fextorch.explicit.restart.RestartWriter` writes restart files at
intervals during a run.


VTK output
----------

:func:`~fextorch.explicit.vtk_out.write_vtu` writes the current state as a
VTK XML unstructured grid for ParaView: the deformed nodes with displacement,
velocity and rotation, and one cell per element with the block index, the
active flag (0 for eroded elements, to be filtered by threshold), the
thickness, the mean stress, the largest von Mises stress, the largest
equivalent plastic strain and the internal energy.
:class:`~fextorch.explicit.vtk_out.VTKWriter` writes a series with a
ParaView collection file. :func:`~fextorch.explicit.vtk_out.read_vtu` reads
the files back without VTK, for checks.


Time histories
--------------

The global energies are in ``solver.E`` (:class:`~fextorch.explicit.solver.CrashSolver`),
the rigid-body, wall and contact histories in the ``history()`` of those
objects. For a model built from an OpenRadioss deck the verification script
``verif/crash/run_rad.py`` writes time histories in the column layout of the
OpenRadioss ``th_to_csv`` tool for the ``/TH`` requests of the deck, so the
two codes can be compared column by column (:doc:`explicit_radioss_decks`).
