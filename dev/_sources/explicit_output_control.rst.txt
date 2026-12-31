Output and control of a run
===========================

A crash analysis is controlled by what happens in it: a load is switched on
when an impactor arrives, the run stops when the impactor has stopped, the
crush force is measured through a cut. These objects are *monitors*: they
are called after every increment (``after_step(solver)``) and may stop the
run. They are kept in ``model.monitors`` or driven by
:class:`~crashproof.explicit.sensors.Controls`, which steps the solver, calls
the items in order, applies the increment limits of the damping objects and
stops when an item asks for it.


Section forces
--------------

A :class:`~crashproof.explicit.sections.Section` (``/SECT``) measures the
force and moment transmitted through a cut: the nodes on the cut and the
elements on one side of it are given, and the section force is the sum of
the internal forces of those elements at those nodes. Across a crushed tube
it is the crush force, free of the inertia of the impactor. The element
forces are recorded where the torch blocks add them to the solver
(:func:`~crashproof.explicit.sections.attach_sections`), and read from the
element force rows of the compiled blocks, so no block needs to
know about sections. The output is an impulse, as the ``/TH/SECTIO`` output
of OpenRadioss (:func:`~crashproof.explicit.sections.impulse`).


Sensors and stop criteria
-------------------------

Sensors (:mod:`crashproof.explicit.sensors`) watch a quantity and become
active when a criterion has held for a given time: time, nodal velocity,
distance between nodes, an energy, and logical combinations of other
sensors. Their state switches loads and prescribed motions
(:class:`~crashproof.explicit.sensors.SensorAmplitude`) and contacts
(:class:`~crashproof.explicit.sensors.GatedContact`), and can stop the run. A
sensor active at the end of increment `n` acts from the forces of `n + 1`.
:class:`~crashproof.explicit.sensors.StopCriteria` adds the criteria of a
``/STOP`` card (energy error, smallest increment, sensors), and
:class:`~crashproof.explicit.sensors.ArrestSensor` the stop at arrest of a
crush study: the impactor velocity along the impact direction reaches zero
and the run continues for a delay.


Damping and relaxation
----------------------

:mod:`crashproof.explicit.damping` takes energy out of the solution in the
three ways of OpenRadioss: Rayleigh damping `C = \alpha M + \beta K` on a
node group (:class:`~crashproof.explicit.damping.RayleighDamping`, ``/DAMP``),
dynamic relaxation with a damping of period `T`
(:class:`~crashproof.explicit.damping.DynamicRelaxation`, ``/DYREL``), and
kinetic relaxation, which sets all velocities to zero at every maximum of
the kinetic energy (:class:`~crashproof.explicit.damping.KineticRelaxation`,
``/KEREL``). After a reset the solution starts from rest at the time of the
positions, so the first half-step velocity is `\tfrac12 \Delta t\, a`; a reset then
creates no energy up to the stability limit. They act on the accelerations before the walls, rigid bodies
and prescribed motions, through the wall hook of the solver
(:func:`~crashproof.explicit.damping.add_damping`). Their work is booked in
the external work, as OpenRadioss does, so the energy balance holds with
damping. A dof with prescribed motion gets no damping force: its motion is
given, and its reaction does not contain such a force. Stiffness damping shortens the increment, and the solver applies
the shortening of OpenRadioss. Use them for a preload or a quasi-static step
before the dynamic event, not during it.

At the nodes of kinematic ties and of ``RBE2`` and ``RBE3`` elements the damping
acts after these have moved their forces: the main or independent node has the
equation of motion `M \dot v = F - \alpha M v` with the mass `M` (and the
inertia) that includes the shares of the secondary or dependent nodes, and
those nodes follow. Damping only the secondary or dependent nodes of such a
connection has no effect. The Radioss manuals define the damping force per node
(`C_i = \alpha m_i + \beta k_i`) and the tie as a transfer of forces and masses
to the main nodes from which their accelerations are computed; they do not state
the order of the two. This one follows from the equations of motion, and runs of
OpenRadioss with ``/DAMP`` on a tied joint agree with it to 1e-6
(``verif/crash/connectors/tied/or_tied_damp.py``).


Restart
-------

:func:`~crashproof.explicit.restart.save_restart` writes the complete state of
a solver and its model, and of any further objects (sections, sensors,
output writers), to one file; :func:`~crashproof.explicit.restart.load_restart`
puts it into a solver built afresh from the same input. The state is
gathered without a list of names, from every tensor, array and number held
by the solver, the model and their objects, so a new feature is saved
without changes of the restart code. A continued run equals the
uninterrupted one bit for bit on the same device and build.
:class:`~crashproof.explicit.restart.RestartWriter` writes restart files at
intervals during a run. A state whose energies are not finite is not written: the run ends with an error, and the last good file stays.

The kernels of the compiled blocks and contacts keep the addresses of their
state, so :func:`~crashproof.explicit.restart.load_restart` copies the restored
values into the same memory, and rebuilds the candidate lists of the compiled
contact from the saved ones. Compiled runs continue bit for bit as well
(``tests/test_restart_compiled.py``). A file of a torch run can be continued
with compiled blocks and contacts, to round-off; a file with a compiled
contact, rigid body or tie needs these compiled in the new model.


VTK output
----------

:func:`~crashproof.explicit.vtk_out.write_vtu` writes the current state as a
VTK XML unstructured grid for ParaView: the deformed nodes with displacement,
velocity and rotation, and one cell per element with the block index, the
active flag (0 for eroded elements, to be filtered by threshold), the
thickness, the mean stress, the largest von Mises stress, the largest
equivalent plastic strain and the internal energy.
:class:`~crashproof.explicit.vtk_out.VTKWriter` writes a series with a
ParaView collection file. :func:`~crashproof.explicit.vtk_out.read_vtu` reads
the files back without VTK, for checks.


Time histories
--------------

The global energies are in ``solver.E`` (:class:`~crashproof.explicit.solver.CrashSolver`),
the rigid-body, wall and contact histories in the ``history()`` of those
objects. For a model built from an OpenRadioss deck the verification script
``verif/crash/run_rad.py`` writes time histories in the column layout of the
OpenRadioss ``th_to_csv`` tool for the ``/TH`` requests of the deck, so the
two codes can be compared column by column (:doc:`explicit_radioss_decks`).


Run folders
-----------

:class:`~crashproof.explicit.agent_output.AgentOutput` (a monitor) writes the
run folder of :mod:`crashproof.results`: manifest, status, events and summary
in JSON, histories and field frames in HDF5, with a schema, a reader and a
command line summary, for AI agents and scripts that drive and judge runs
(:doc:`explicit_agent_output`). ``run_rad.py --run-dir`` writes it for a deck,
with every ``th_to_csv`` column as a dataset.
