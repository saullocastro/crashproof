What runs compiled
==================

The torch blocks are the reference. Compiled versions (C++ with OpenMP on the
CPU, CUDA on the GPU) exist for the most used ones and give the same result to
round-off (:doc:`implementation`). This chapter lists what they cover, how they
were checked and what they cost. They are switched on per model, before the
solver is created::

    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_rigid import fuse_rigid
    from crashproof.explicit.fused_shell import fuse_model

    report = []
    fuse_model(model, report=report)     # shells, solids, cohesive and line elements
    fuse_contacts(model, report=report)  # Type7, Type24, Type25
    fuse_rigid(model, report=report)     # rigid bodies, RBE2, RBE3 and TYPE2 ties
    print('\n'.join(map(str, report)))   # what stays in torch, and why
    solver = CrashSolver(model, device='cuda')

What is not covered stays in torch, and the two kinds work in one model. The
following have no compiled version: quadratic beams, kinematic joints, ``Type11`` contacts, rigid walls, pressure loads and selective mass scaling. The compiled code is always
in double precision. :ref:`performance-compiled-inventory` has the same coverage as
tables of blocks and materials, next to the timings.


.. _compiled-contacts:

Compiled contacts
-----------------

:mod:`~crashproof.explicit.fused_contact` (``csrc/fex_contact.h``, ``csrc/fex_contact7.h``, CPU and CUDA from one
source) compiles the search, the pair forces and the nodal sums of three contacts.
:func:`~crashproof.explicit.fused_contact.fuse_contacts` switches them in place.

.. list-table::
    :header-rows: 1
    :widths: 14 50 36

    * - Contact
      - Compiled
      - Stays in torch
    * - :class:`~crashproof.explicit.contact.Type7`
      - all options: ``istf``, ``igap`` 0 to 3, both projections, friction with its filters (``iform`` 1 and 2), ``inacti``,
        damping, ``idel``, start and stop time, coupling with cohesive interfaces
      - --
    * - :class:`~crashproof.explicit.contact_extra.Type24`
      - all options, with edges and node groups
      - coupled with a cohesive interface
    * - :class:`~crashproof.explicit.contact.Type25`
      - all options
      - --

Subclasses of these types stay in torch too. ``report`` receives the reason of every contact that is not switched
(:func:`~crashproof.explicit.fused_contact.why_not`); with ``strict=True`` it is an error. All three run in the device-time mode, with
CUDA graphs, in a joined launch of a batch (:doc:`batching`) and in a decomposed run (:doc:`explicit_distributed`).

The compiled contacts search in the same increments as the torch ones and take the same pairs. The pair forces differ by
round-off, because torch takes the closest points with matrix products that add in another order. In the test cases the largest difference
over a run is below 1e-12 (relative). Two equal runs are equal bit for bit, for any number of threads: a loop over the
nodes adds the pair forces in a fixed order.

A tube of 1,152 shells with self-contact, compiled elements and rigid bodies, timed over 90 increments after the first folds touch
(``verif/crash/fused/time_contact7.py``, CPU of hpc12, four runs side by side; milliseconds per increment, in brackets the part of
the contact). The contacts have other gaps, so compare the columns, not the rows:

.. list-table::
    :header-rows: 1
    :widths: 36 16 16 16 16

    * - Contact
      - Torch, 1 thread
      - Compiled, 1 thread
      - Torch, 4 threads
      - Compiled, 4 threads
    * - TYPE7, every segment within the gap acts
      - 110.7 (103.1)
      - 9.5 (3.0)
      - 52.5 (48.5)
      - 4.9 (1.8)
    * - TYPE7 with friction, the closest segment acts
      - 75.0 (66.7)
      - 10.7 (3.3)
      - 33.2 (29.2)
      - 4.7 (1.3)
    * - TYPE24
      - 30.2 (22.9)
      - 8.4 (1.2)
      - 20.3 (16.8)
      - 3.8 (0.8)
    * - TYPE25
      - 29.9 (22.6)
      - 8.3 (1.1)
      - 17.5 (14.1)
      - 4.0 (0.7)

The same tubes on one slice of an A100 (MIG 1g.10gb, job 2385109, ``verif/crash/fused/contact7_gpu_2385109.txt``), whole increment in
milliseconds. The torch contact keeps the time increment on the host; the compiled one uses the device-time mode, the default on CUDA:

.. list-table::
    :header-rows: 1

    * - Contact
      - 288 shells: torch
      - compiled
      - with CUDA graphs
      - 1,152 shells: torch
      - compiled
      - with CUDA graphs
    * - TYPE7, every segment within the gap acts
      - 6.21
      - 1.66
      - 0.77
      - 8.34
      - 1.64
      - 0.89
    * - TYPE7 with friction, the closest segment acts
      - 5.26
      - 1.68
      - 0.69
      - 6.73
      - 1.67
      - 0.90
    * - TYPE24
      - 8.69
      - 1.88
      - 0.84
      - 8.69
      - 1.86
      - 0.90
    * - TYPE25
      - 6.87
      - 1.70
      - 0.73
      - 6.88
      - 1.68
      - 0.77

The increment is 3.1 to 5.1 times faster with the compiled contact, and 7.5 to 10.3 times with CUDA graphs. On the same slice two processes
give the state of one bit for bit, and the crash box with TYPE7 agrees with torch to 2e-11.

.. _compiled-device-time:

Device-time mode: what runs in it
---------------------------------

In the device-time mode the GPU finds the time increment itself and the host
does not wait for it (:doc:`implementation`). CUDA graphs need this mode. The
host then does not know the time, so everything that depends on the time is
evaluated on the device too.

.. list-table::
    :header-rows: 1
    :widths: 34 46 20

    * - Part of the model
      - In the device-time mode
      - Otherwise
    * - Element blocks, contacts, rigid bodies, ties
      - the compiled ones; contacts that act during the whole run, or that a sensor switches
      - default mode
    * - :class:`~crashproof.explicit.model.Load`, gravity (``/GRAV``)
      - all
      -
    * - :class:`~crashproof.explicit.model.Prescribed`
      - all: supports, velocities, displacements, and the same for rotations
      -
    * - :class:`~crashproof.explicit.pressure.Pressure`
      - all, with segments that leave with their elements
      -
    * - :class:`~crashproof.explicit.model.Amplitude`
      - constant, table, smooth step, and the smooth steps of Abaqus decks; each also switched by a sensor
      - another function: default mode
    * - Rigid walls: plane, cylinder, sphere, parallelogram
      - fixed and moving; sliding, tied, friction, and the filters of the plane
      -
    * - :class:`~crashproof.explicit.damping.RayleighDamping`, :class:`~crashproof.explicit.damping.DynamicRelaxation`,
        :class:`~crashproof.explicit.damping.KineticRelaxation`
      - all, with time windows and at compiled ties
      -
    * - :class:`~crashproof.explicit.pretension.PretensionSection`
      - cuts through solids, shells, beams, springs and fasteners; force, adjustment, lock
      -
    * - :class:`~crashproof.explicit.sensors.Sensor`, :class:`~crashproof.explicit.sensors.StopCriteria`
      - all of the module, also combined
      - a class of the user: evaluated by the host, which reads its quantities after every increment; if it switches a load or a contact:
        default mode
    * - Mass scaling
      - conventional (``dt_min_target``)
      - selective (``/AMS``): default mode
    * - Hand-over of a preloaded state
      - --
      - default mode

:meth:`~crashproof.explicit.solver.CrashSolver.device_time_support` names the first
part that keeps a model in the default mode. A class of its own for an
amplitude needs a method
:meth:`~crashproof.explicit.model.Amplitude.points` besides ``__call__``. A hook of its own in ``model.walls`` needs the methods named in
:func:`~crashproof.explicit.device_loads.hook_why_not`.

**Kinetic relaxation.** The sum of the kinetic energy, the test for its peak and the reset of the velocities are done on the device. The
times of the resets are kept in a device array of 65,536 entries; :attr:`~crashproof.explicit.damping.KineticRelaxation.resets` reads it.

**Sensors.** The state of a sensor is on the device and is evaluated after every increment. A load or a prescribed motion reads it there,
so its switch needs nothing from the host. Contacts and the end of the run are switched by the host, which has to look at the state:

* A sensor cannot become active earlier than its ``tmin`` plus ``tdelay`` after the present time, and a time sensor not before its times. The
  host looks again before the first of these times, on the assumption that the increment grows less than four times in between. A
  switch is never found later than in the default mode. If the increment did grow more, the next look finds that a sensor has changed too early, and the run ends
  with an error.
* A sensor without ``tmin`` and ``tdelay`` that switches a contact or stops the run, and the limits ``emax`` and ``dt_min`` of
  :class:`~crashproof.explicit.sensors.StopCriteria`, need a look after every increment: one wait of the host, as for the search of the contacts.
* Displacements that are not finite are found up to 64 increments later than in the default mode. The reason of the stop has the time at
  which they appeared.
* The events ``sensor`` of a run folder are written at the next check of the output (``device_check_every``), with the time and the increment of the
  activation.

With CUDA graphs, a switched contact changes the operations of the increment. The next increment then runs without graphs, and
the one after it captures them again.

**What a recorded increment must not do.** A graph repeats kernels on fixed addresses; Python does not run again. A number that the host reads
in a recorded phase would stay that of the recording, and a tensor of the state that is replaced by another one would go on with its old values.
So the increments that are recorded are watched (:mod:`crashproof.explicit.step_guard`). A read by the host stops the run with the name of the
operation and its line, and so does a tensor that a phase reads and replaces without being in the state of the graph. A tensor that the
host replaces between two increments makes the graphs again. The watch costs a walk through the state at each recording, and a comparison of
references per increment. It does not see tensors that only a compiled kernel takes. ``verif/crash/matrix/guard.py`` looks for these too, on the CPU and for every feature
of :doc:`what_runs`: it records the phases again during the run and compares the operations, their numbers, their tensors and the results
with the recording. It does not see what only the CUDA version of a kernel does. It found reads of an RBE2 in the nodal time step and in kinetic relaxation, and numbers of the host in the
forces at border points and in a contact that a sensor holds back; all of them are repaired, but the repairs have not run on a GPU.

**Selective mass scaling** stays in the default mode. Its accelerations come from conjugate-gradient iterations, whose number follows from the
residual: 4 to 11 per increment in the test model of 443 nodes, and up to 6 more or fewer from one increment to the next. The host reads the
residual in every iteration. A fixed number of iterations would need no read, but an increment that has not converged would be
found only later, when it can no longer be repeated.

**Agreement.** On the CPU, with the torch loops over the nodes (``compiled_step = False``; the compiled ones add ``ALLKE`` and ``ALLWK`` in
another order, a difference of 1e-16), the two modes give the same increments, motion,
reactions, stresses and energies bit for bit, with damping, shaped walls, pretension and sensors too (117 runs of
``verif/crash/fused/check_devhooks.py``). There are three exceptions of the
size of round-off. A smooth amplitude takes `\xi^3` from a product, where the
host uses the power function; the two can differ in the last bits. A plate that yields and
folds amplifies such a difference: to at most 1e-8 of the displacements in the test cases (24
shells, up to 500 increments), and to 4e-5 in a driven plate of 3,600 shells after 1,100
increments. A change of the prescribed velocity by one unit in the last place, in the default
mode alone, gives the same 4e-5. The masses in
contact with a *moving* plane, and the loaded area reported by a pressure, are added in
another order. The quantity watched by a sensor (``value``) can differ in its last bits. On CUDA the default mode divides by the
time increment as a number, which torch evaluates as a product with the
reciprocal. The two modes can therefore differ by round-off there with every
prescribed motion or wall.

**Times** per increment, ms, of a clamped plate of compiled shells (J2, 5 points) on one slice of an A100 (MIG 1g.10gb), default mode /
device time / CUDA graphs (job 2342674, ``verif/crash/fused/time_devloads.py``; fastest of five blocks of 200 increments, one series):

.. list-table::
    :header-rows: 1
    :widths: 34 22 22 22

    * - Load
      - 3,600 shells
      - 14,400 shells
      - 57,600 shells
    * - none (start velocity)
      - 1.13 / 0.86 / 0.38
      - 1.33 / 0.86 / 0.73
      - 2.81 / 2.43 / 2.32
    * - nodal forces
      - 1.28 / 1.03 / 0.40
      - 1.48 / 1.02 / 0.76
      - 2.96 / 2.47 / 2.35
    * - prescribed displacements
      - 1.19 / 1.17 / 0.43
      - 1.39 / 1.17 / 0.79
      - 2.87 / 2.53 / 2.38
    * - forces, moments and driven motions
      - 1.68 / 1.32 / 0.46
      - 1.82 / 1.32 / 0.82
      - 3.29 / 2.59 / 2.43
    * - follower pressure on all shells
      - 2.05 / 1.47 / 0.51
      - 2.31 / 1.47 / 0.95
      - 4.64 / 3.45 / 3.27
    * - wall with friction
      - 1.86 / 1.54 / 0.54
      - 2.08 / 1.54 / 0.96
      - 3.69 / 3.10 / 2.91
    * - moving wall
      - 2.03 / 1.67 / 0.56
      - 2.29 / 1.68 / 0.98
      - 3.85 / 3.13 / 2.92
    * - mass scaling, nodal forces
      - 1.24 / 0.98 / 0.39
      - 1.46 / 0.99 / 0.74
      - 2.92 / 2.45 / 2.31

With CUDA graphs the runs are 2.8 to 4.0 times faster than in the default mode with 3,600 shells, 1.8 to 2.4 times with 14,400 and 1.2 to 1.4
times with 57,600: what they save, the waiting of the host and the launches of the kernels, hardly grows with the model. A large plate that folds amplifies
round-off, and the modes were up to 1.5e-4 of the displacements apart; on the CPU a change of the coordinates by `10^{-15}` gives 1.2e-4 to 4.1e-4.

The same plate with nodal forces and one of the hooks (job 2385213, ``verif/crash/fused/time_devhooks_gpu_2385213.txt``):

.. list-table::
    :header-rows: 1
    :widths: 34 22 22 22

    * - Hook
      - 3,600 shells
      - 14,400 shells
      - 57,600 shells
    * - Rayleigh damping, `\alpha` and `\beta`
      - 1.72 / 1.55 / 0.54
      - 1.93 / 1.52 / 0.96
      - 3.60 / 3.12 / 2.92
    * - kinetic relaxation
      - 1.39 / 1.60 / 0.56
      - 1.64 / 1.57 / 0.98
      - 3.14 / 3.15 / 2.94
    * - sphere with friction
      - 1.90 / 1.59 / 0.56
      - 2.11 / 1.57 / 0.98
      - 3.79 / 3.17 / 2.96
    * - force switched by a velocity sensor
      - 1.28 / 1.43 / 0.47
      - 1.49 / 1.40 / 0.83
      - 2.97 / 2.60 / 2.44
    * - stop criteria ``emax``, ``dt_min``
      - 1.34 / 1.30 / 0.46
      - 1.55 / 1.28 / 0.82
      - 3.03 / 2.72 / 2.45

With CUDA graphs the runs are 2.5 to 3.4 times faster than in the default mode with 3,600 shells, 1.7 to 2.2 times with 14,400 and 1.1 to 1.3 times with 57,600.
Without graphs the gain is small, and a model of 3,600 shells is slower than in the default mode with kinetic relaxation (15 %) or a sensor (11 %),
whose operations on the device are launches of their own: use the graphs, or ``device_time=False``. The displacements of the modes are equal bit for bit, except with Rayleigh damping, where
the modes are up to 3e-5 of the displacements apart after 1,100 increments. The plate folds: on the CPU a change of the velocities by `2\cdot 10^{-15}` grows
to between 6e-7 and 2e-5 in the default mode alone, with or without damping.


.. _compiled-vector-loops:

Vector loops and nodal loops of the CPU
---------------------------------------

On the CPU six parts of the increment have loops of their own besides the kernels that are shared with CUDA. They need no switch.

- **Nodes** (:mod:`~crashproof.explicit.fused_step`, ``csrc/fex_step_cpu.cpp``). A model with compiled parts moves its nodes, applies the prescribed
  motions and adds the energies of the nodes in five compiled loops in place of some forty torch operations. The motion is the
  same bit for bit. ``ALLKE`` and ``ALLWK`` are added in fixed blocks of 1,024 nodes: they do not depend on the number of threads and
  differ from the torch sums by round-off. The energies of the elements and contacts are added when somebody reads them.
  ``solver.compiled_step = False`` keeps the torch operations.
- **Hexahedra** (``csrc/fex_solid_v.h``). :class:`~crashproof.explicit.hex8r.Hex8R` with every setting takes 2, 4 or 8 elements at a time. Its sums over the eight nodes become sums over seven modes (the node signs of the
  hexahedron), for which the gradients, the hourglass vectors and the forces have few terms. The mean gradients are the closed form of their
  integrals (Flanagan and Belytschko 1981), the exact values that the torch reference gets from 2 x 2 x 2 points. The rotation of the corotational update
  is iterated until a step moves it by less than 1e-9; the error is squared in each step, so it is then below round-off.
- **Tetrahedra and wedges** (``csrc/fex_solid_pt_v.h``). :class:`~crashproof.explicit.tetpenta.Tet4` with both pressures, :class:`~crashproof.explicit.tetpenta.Tet10M` and
  :class:`~crashproof.explicit.tetpenta.Penta6`. The gradient vectors of ``Tet10M`` stay in the two factors of its projection, so that the sums over the nodes run once for each of the four functions
  of the projection.
- **Solid-shells** (``csrc/fex_solid_tsh_v.h``). :class:`~crashproof.explicit.tshell.TShell8` with its points over the thickness.
- **Materials of the solids.** Elastic and J2 points with Johnson-Cook or tabulated hardening are vectors, also under failure criteria, whose own formulas run point by point. Foams, honeycombs, hyperelastic and
  viscoelastic points run one by one between the vector parts of the element. All solids write their time step with the forces. Times: :ref:`solid-speed`.
- **Increment from the assembled mesh** (``csrc/fex_global_step_v.h``). The products and the growth bound of :ref:`global-time-step`.
- **Points of shells** (``csrc/fex_shell_pts.h``). ``Shell4``, ``ShellQEPH`` and ``Shell3`` with Johnson-Cook J2 plasticity update the points of
  an element together, with the return of the compiled ``Shell4FI``. Their geometry and hourglass control stay as they are. ``Shell4`` hands over the points of eight
  consecutive elements at once: five points of one element would leave three of eight lanes empty. An element has the same bits whatever elements are beside it.
- **Damaged plies** (same file). The plies of a layered section with :class:`~crashproof.explicit.ply_damage.PlyDamage` (Hashin or Puck) go through
  their law together, bit for bit as one after the other. The law has some forty divisions, which take as long in a vector as one by one, so modes that have
  not started are left out. The other ply materials run one ply at a time.

- **Contacts** (:mod:`~crashproof.explicit.near_contact`). TYPE25, TYPE24 and the contact between edges look only at the pairs that can touch: :ref:`compiled-near-pairs`.
- **Shared capacity of the nodes** (``csrc/fex_contact_share.h``). The contact whose stiffness follows the increment
  (:mod:`~crashproof.explicit.increment_penalty`) evaluates its pairs in contact and their energy balance in two loops over these pairs. The loads are added at the nodes by one
  thread in the order of the pairs, so the number of threads changes no bit. The torch path is the reference and what CUDA runs. On the F-28 section with 500 pairs in contact the loops take 0.4 ms of an increment,
  the torch operations before them took 4.5 ms (8 threads).

The instruction set is chosen at run time, the best of AVX-512, AVX2 and the basic one of the processor; the attribute ``isa`` of a block shows and sets it. All give
the same bits, and the loops for one element (``isa = 'scalar'``, what CUDA compiles) the same to round-off (``tests/test_vector_loops.py``).

Part of the gain comes from the powers: ``pow`` of glibc 2.17 takes a multi-precision path for some arguments, those next to one among them, which the
scaling factor of a converged polar decomposition is. The vector functions of ``csrc/fex_simd.h`` have no such path, and the scalar loops of the solids and of
the coupon solver take a series there on the CPU. Times: :ref:`performance-cpu-abaqus`.


.. _compiled-near-pairs:

Contact pairs that can touch
----------------------------

The search of a contact keeps all pairs within the gap plus a margin, so that it need not run in every increment. Few of them touch: on the F-28 section of
:ref:`performance-cpu-abaqus` 200 to 400 nodes of 176,000 carry a contact force, and 14,000 to 23,000 pairs are candidates. On the CPU
the compiled :class:`~crashproof.explicit.contact.Type25`, :class:`~crashproof.explicit.contact_extra.Type24` and
:class:`~crashproof.explicit.edge_contact.EdgeContact` leave out what cannot change the result.

**Bound of the motion.** Let `\Delta_n` be the diagonal of the box that holds the displacement increments of all nodes of the contact in increment `n`. No two
nodes move further than `\Delta_n` relative to each other. A motion of all nodes together does not count. The *path* is `P = \sum_n \Delta_n` since the last search.

**Sleeping pairs.** The closest points of a pair are convex combinations of its nodes, so its distance `d` falls by `\Delta_n` per increment at most. A pair acts
only within its reach `r` (the gap; for a solid face also its depth). When a pair is found at `d > r` at the path `P_0`, it cannot act while
`P < P_0 + d - r`, and it is not looked at before. The evaluation of a pair that does not act changes nothing, so the forces and the history are the same bit for
bit. A node all of whose pairs sleep has no contact history, and it sleeps with them. With the jump law ``shift`` the gap of a node in contact may grow by an extension; when
the extension changes, the paths at which its pairs wake change by the same amount. A pair of edges can also begin with a passage in one increment,
so it wakes one `\Delta_n` earlier. A pair of edges with a side never sleeps, and when one hands its energy over, all pairs are evaluated in that increment, because the
receiver is the nearest pair whatever its distance.

**When to search.** The displacements since the search are measured only when the last measurement plus the path since then reaches half of the margin. The searches come
in the same increments as before.

**Search.** On the CPU the nodes and edges that are compared with the faces lie in the cells of a uniform grid, whose size is that of a mean face with its reach, and each
face looks at the cells that its own box, its own reach and the margin cover (``csrc/fex_contact_search.h``; TYPE7 too). On a GPU it is the other way round: the faces lie in cells as large as the
largest of them plus the largest reach, and each node looks at 27 cells and at a list of the faces that are too large. That is slow for one thread per core when a few faces are large or a few
solid faces deep. The F-28 section has 2,320 large faces of 152,161 and a deepest solid face of 25 mm, for a margin of 4 mm: 2,500 comparisons per node. The test of a pair and
the order of the list are the same, so the candidates are too. The search of the edges stays in torch.

Pairs whose node and face are both held by the same tie are left out inside this search, before the list is built (``set_tied``). On a GPU they are removed from the list afterwards.
The lists are the same.

**Sums.** Forces and stiffnesses are added at the nodes of the pairs that act, in the order of the torch sum, and the energies over these pairs and nodes in fixed blocks. So
nothing depends on the number of threads, and the energies differ from the torch sums by round-off.
Each thread adds for its own range of nodes, straight from the pairs that act. The lists that say which pairs belong to a node are therefore built only when a path that looks at all pairs
needs them, not after every search. :ref:`performance-threads` has the times.

Whoever changes the history of a contact, its gaps or the displacements between two increments (a hand-over, a restart, a script) wakes all pairs: every operation of torch gives
a tensor a new version, which the contact compares. A program that writes to this memory past torch has to call ``contact._kz.near_reset()``. Nodes within the depth of a solid face do
not sleep, so this contact gains less. With a stiffness that follows the increment (:mod:`~crashproof.explicit.increment_penalty`) the contact itself lowers the
stiffnesses of overloaded nodes between two evaluations. It writes only to nodes in contact, whose pairs are awake, so the others go on sleeping. The same holds for the pairs of edges that share the
capacity of their nodes with it (``EdgeContact(partner=)``): only those with a force are written. CUDA, the device-time mode (but not its pairs of edges), batches, decomposed runs, TYPE7 and ``solver.compiled_step = False`` look at all pairs.
``tests/test_contact_near.py`` compares both ways bit for bit on sheets, solids and chains of edges that fly through each other,
also with this stiffness, a changing increment and a restart.


Compiled shell blocks
---------------------

:class:`~crashproof.explicit.shell4.Shell4`,
:class:`~crashproof.explicit.shell4.ShellQEPH` and
:class:`~crashproof.explicit.shell3.Shell3` compile with
:class:`~crashproof.explicit.plane_stress.ElasticPlaneStress`, the J2 materials,
anisotropic sheet plasticity and layered sections. A homogeneous section has at most 10 points through the
thickness.

The compiled shell blocks (:mod:`~crashproof.explicit.fused_shell`,
``csrc/fex_shell.h``, one thread per element on the CPU or the GPU) take
layered sections of
:class:`~crashproof.explicit.composite.OrthotropicPlaneStress`,
:class:`~crashproof.explicit.plane_stress.ElasticPlaneStress`,
:class:`~crashproof.explicit.composite.TsaiWuCompSh`,
:class:`~crashproof.explicit.ply_damage.PlyDamage` and
:class:`~crashproof.explicit.composite.CCF3DPlaneStress` plies (up to 32 points
through the thickness and four ply materials per section), with the
rotations into the ply axes, the transverse shear stiffness ``Gts``, the
Tsai-Wu return, tensile damage, the stress decay of failed points, the
progressive damage of PlyDamage (Hashin, or Puck in closed form; viscous
regularisation, ``dmax``, the dissipated energy ``ALLDMD``), the ccf3d
update of CCF3DPlaneStress (the thickness strain of `\sigma_{33} = 0`, the
three-dimensional core of ``csrc/ccf3d.cuh`` shared with the coupon solver:
fibre tension and kinking, the matrix bound and fracture-plane search, crack
band, viscosity, the deletion flag) and the deletion rules of the section
(``Ioff``, ``P_thick_fail``; progressive or immediate removal).
:func:`~crashproof.explicit.fused_shell.fuse_model` switches such blocks to
the compiled ones; the results equal those of the torch blocks to round-off
(``verif/crash/fused/check_composite.py``, ``check_plydamage.py``,
``check_ccf3d.py``; for ccf3d plies two state variables that plane stress
leaves to the sign of a round-off quantity, `d_3` and the fracture-plane
angle, may differ without effect on the stress). The ply materials of a
block are kept in a buffer in device memory (about 27 kB, read through a
pointer), so the kernel arguments stay at 1.5 kB of the 4 kB limit. Puck
plies with ``method='search'`` and subclasses of the ply materials stay in
torch; :func:`~crashproof.explicit.fused_shell.why_not` and the ``report``
of ``fuse_model`` give the reason.

Shells with forming-limit failure also compile: a
:class:`~crashproof.explicit.failure.FailureMaterial` around
:class:`~crashproof.explicit.plane_stress.J2JohnsonCookPlaneStress` with one
to four :class:`~crashproof.explicit.failure.FLDFailure` criteria (any curve,
``Ifail_sh`` 1, 2, 3, ``Istrain`` 0 and 1, ``P_thick_fail`` by weight or
count, progressive removal) runs in a separate instance of the shell kernel
with the total strain, the principal strains and the curve of each
criterion evaluated as in torch (``verif/crash/fused/check_cases.py
--variants``, the ``+fld`` cases: plates of QEPH and Belytschko-Tsay shells
torn by the forming limit, equal to torch to round-off with the same
elements deleted at the same increments).

All other failure models of J2 shells run in a second, general instance of
the kernel (``csrc/fex_shell_fm.h``):

* the points: :class:`~crashproof.explicit.plane_stress.J2JohnsonCookPlaneStress`
  with or without adiabatic heating (``thermal``), and
  :class:`~crashproof.explicit.tabulated.TabulatedJ2PlaneStress` (up to 16
  rate curves, both returns, ``iplas`` 0 and 1, tension failure strains),
  each alone or in a FailureMaterial;
* one to six criteria in any order: Johnson-Cook (with ``d5``), tabulated
  (``/FAIL/TAB1`` with element-size factor and fading), biquad,
  Cockcroft-Latham, FLD, and one
  :class:`~crashproof.explicit.ductile.DuctileDamage` (one to three
  mechanisms, evolution, viscosity, ``dmax``, ``delete``), with the split of the
  dissipated energy into ``ALLPD`` and ``ALLDMD`` and the heating by its plastic part;
* the element length of the criterion (time step or `\sqrt{A}`, first or current
  increment), the ``P_thickfail`` rules by weight and by count, progressive or
  immediate removal.

The criteria are the functions of the compiled solids (``csrc/fex_solid.h``),
which take the plane stress as the three-dimensional stress `(\sigma_{11},
\sigma_{22}, 0, \sigma_{12}, 0, 0)`; the triaxiality, the Cockcroft-Latham
criterion (largest in-plane principal stress) and the elastic energy have
their plane-stress form. The settings are in the device buffer of the block,
so the kernel arguments do not grow. Checked against torch by
``verif/crash/fused/check_shell_fail.py`` and ``tests/test_fused_shell_fail.py``.
A FailureMaterial on layered sections, two DuctileDamage criteria and more than six criteria
stay in torch with the reason.

Anisotropic sheet plasticity
(:class:`~crashproof.explicit.anisotropic.AnisotropicPlaneStress`, see :doc:`metals`: Hill,
Barlat 1989 and Yld2000-2d, every hardening, strain-rate definition, return map
and the plastic-strain dependent modulus), alone or in a FailureMaterial, runs in an instance of
its own (``csrc/fex_shell_an.h``). The return equations are those of the torch class; the
derivatives of the yield functions are in closed form and the iterations end at the same relative
tolerance (`10^{-12}`).

The three-node block :class:`~crashproof.explicit.shell3.Shell3` compiles with all the materials
above (``csrc/fex_shell_tri.h``: its own kinematics, the same integration through the thickness),
so a mesh of quadrilaterals and triangles is compiled as a whole. Only its time step on the
damaged moduli (``set_dt_delete(damaged=True)``) stays in torch. Both are checked against torch by
``verif/crash/fused/check_shell3_aniso.py`` and ``tests/test_fused_shell3.py``.

.. _compiled-shell4fi:

The fully integrated shell :class:`~crashproof.explicit.shell4fi.Shell4FI` (``S4`` of Abaqus decks) has a kernel of its own,
``csrc/fex_shell_fi.h`` (with ``kinematics='s4'`` the strains and forces of ``csrc/fex_shell_fi_s4.h``), for the elastic and the J2 materials (Johnson-Cook, tabulated, heated, alone or in a FailureMaterial) with 1
to 15 points through the thickness. Layered sections and anisotropic sheets on it stay in torch with the reason. On the CPU each thread
works on 2, 4 or 8 elements at a time, as the vector registers of the processor allow; the choice is made at run time and changes
no bit of the result. Time per element, increment and thread, in microseconds, 5 points through the thickness, Johnson-Cook
plasticity with a strain-rate factor (150,000 elements, Xeon Gold 5218 with AVX-512, a node
that others used too; ``verif/crash/fused/time_shell4fi.py``):

.. list-table::
    :header-rows: 1
    :widths: 44 14 14 14 14

    * - Threads
      - 1
      - 2
      - 4
      - 8
    * - ``Shell4FI``, no element flows
      - 1.10
      - 1.13
      - 1.19
      - 1.26
    * - ``Shell4FI``, a tenth of the elements flows
      - 1.37
      - 1.39
      - 1.44
      - 1.50
    * - ``Shell4FI``, all flow
      - 3.63
      - 3.55
      - 3.48
      - 3.66
    * - ``ShellQEPH``, no element flows
      - 3.32
      - 3.38
      - 3.64
      - 3.65
    * - ``ShellQEPH``, a tenth
      - 3.65
      - 4.23
      - 4.76
      - 6.50
    * - ``ShellQEPH``, all
      - 6.39
      - 6.47
      - 7.08
      - 7.28
    * - ``Shell4``, no element flows
      - 2.22
      - 2.31
      - 2.33
      - 2.46
    * - ``Shell4``, all
      - 5.13
      - 5.26
      - 5.49
      - 5.91
    * - ``Shell4FI`` in torch, no element flows
      - 32.1
      -
      -
      - 44.9
    * - ``Shell4FI`` in torch, all
      - 158
      -
      -
      - 193

The four Gauss points cost less here than the single one of ``ShellQEPH``, because that kernel takes one element at a time. What
limits the speed now: in elastic elements about half the time is kinematics and forces, the rest reading and writing the
stresses and state variables of the 20 points and one power per point; in flowing elements the iterations of the return, each with a
logarithm, an exponential, a square root and several divisions that wait for each other. Elements that flow together are
often neighbours, so the threads take alternating groups of elements. With AVX2 the times are 1.34 and
4.95 (no element flows, all flow; 4 threads), with SSE2 1.78 and 7.41. A hardening curve takes 1.18 and 3.18 (``ShellQEPH``: 1.36 and 2.16).
Heated materials and failure criteria are updated point by point, without the vector registers.
Checked against torch by ``verif/crash/fused/check_shell4fi.py`` and ``tests/test_fused_shell4fi.py``.
:ref:`performance-compiled-inventory` lists what is compiled.


.. _explicit-compiled-solids:

Compiled solid blocks
---------------------

:mod:`~crashproof.explicit.fused_solid` gives compiled versions (C++ with
OpenMP on the CPU, CUDA on the GPU, one thread per element) of
:class:`~crashproof.explicit.hex8r.Hex8R`,
:class:`~crashproof.explicit.foam.Hex8RAxes`,
:class:`~crashproof.explicit.tshell.TShell8`,
:class:`~crashproof.explicit.tetpenta.Tet4` (element and average nodal
pressure), :class:`~crashproof.explicit.tetpenta.Tet10M`,
:class:`~crashproof.explicit.tetpenta.Penta6` and
:class:`~crashproof.explicit.cohesive.Cohesive8`, as
:mod:`~crashproof.explicit.fused_shell` does for the shells. The compiled
blocks (``FusedHex8R``, ``FusedHex8RAxes``, ``FusedTShell8``, ``FusedTet4``, ``FusedTet10M``,
``FusedC3D10M``, ``FusedPenta6``, ``FusedCohesive8``)
are subclasses of the torch blocks with the same parameters and state
attributes; only ``forces`` (and the time step on the current geometry) run in
the extension, so the solver, the output and the restart files see the same
blocks. Each element writes its nodal forces into its own rows of a work
array; a second loop adds them node by node in the order of the torch
``index_add_``, without atomic operations, so a run is reproducible on the
GPU as well. With every block, contact and rigid body compiled, the solver
can run in its device-time mode (:ref:`compiled-device-time`).

``fuse_model(model)`` (:func:`crashproof.explicit.fused_shell.fuse_model`)
switches the eligible shell and solid blocks in place before the solver is
created (``solids=False`` keeps the solids in torch); ``report=[]`` receives
one line per block that stays in torch, with the reason. Covered: all
options of the six blocks; the materials
:class:`~crashproof.explicit.hex8r.ElasticSolid`,
:class:`~crashproof.explicit.solid_materials.J2JohnsonCookSolid` and
:class:`~crashproof.explicit.tabulated.TabulatedJ2Solid` (Johnson-Cook or
tabulated hardening up to 16 curves, both pressure laws and return mappings,
all strain-rate options, failure strain and erosion), the Johnson-Cook solid
with adiabatic heating and thermal softening (``thermal``), and a
:class:`~crashproof.explicit.failure.FailureMaterial` around these J2 solids
with one :class:`~crashproof.explicit.ductile.DuctileDamage` criterion (the
Abaqus ductile, shear and Johnson-Cook initiation, up to three mechanisms,
displacement or energy evolution, linear or exponential, maximum or
multiplicative combination, maximum degradation, viscosity, deletion, the
``ALLDMD`` split and heating by the plastic part) or with the OpenRadioss criteria of :mod:`~crashproof.explicit.failure`
(:class:`~crashproof.explicit.failure.JohnsonCookFailure`,
:class:`~crashproof.explicit.failure.TabulatedFailure`,
:class:`~crashproof.explicit.failure.BiquadFailure`,
:class:`~crashproof.explicit.failure.CockcroftLathamFailure`, all their solid
options), up to six criteria in any mix with at most one ``DuctileDamage``
(stress of failed points by the largest ``ifail_so``, product of the
softening scales, deletion by the criteria with ``ifail_so = 1``); the hyperelastic
materials (not on ``TShell8``) with the deformation gradient of the block
and the time step on the bulk tangent `K_t(J)` and the tracked shear
modulus:
:class:`~crashproof.explicit.hyperelastic.PolynomialHyperelastic` with any
`C_{ij}` and `D_i` (Neo-Hooke, Mooney-Rivlin, full and reduced polynomial,
Yeoh; up to 10 terms and 6 `D_i`),
:class:`~crashproof.explicit.hyperelastic.OgdenHyperelastic` (up to 10
pairs, both volumetric forms; the principal stretches by Jacobi rotations
in the kernel where torch calls ``eigh``) and
:class:`~crashproof.explicit.hyperelastic.ArrudaBoyceHyperelastic`, each
alone, with the finite-strain Prony series
(:class:`~crashproof.explicit.hyperelastic.Viscoelastic`, up to 10 terms,
both ``moduli`` and both ``dissipation_form``) or with the Mullins effect
(:class:`~crashproof.explicit.hyperelastic.Mullins`); the linear Prony
series on :class:`~crashproof.explicit.hex8r.ElasticSolid` (Radioss
``/MAT/LAW34``) on all the solid blocks, its stress tensors rotated with
the Jaumann update as in torch; the bilinear
traction-separation law with BK or power-law mixed mode, damage, deletion
and ``ALLDMD``. On ``Hex8R``, ``Hex8RAxes`` and ``Tet4`` (``pressure='element'``) also
:class:`~crashproof.explicit.foam.TabulatedFoam` and
:class:`~crashproof.explicit.foam.Honeycomb` with all their options and the material axes that
``Hex8RAxes`` binds, in instances of their own (``csrc/fex_solid_foam.h``;
``verif/crash/fused/check_foam.py``). The average nodal pressure of ``Tet4`` runs in three passes
(elements up to the material pressure; the volume-weighted pressure summed
at each node in a fixed order; the elements with the averaged pressure), so
it is reproducible as well. Not covered (the block stays in torch):
``FLDFailure`` on solids (a shell criterion; on the compiled shells it is
covered), FailureMaterials with two
``DuctileDamage`` criteria or more than six criteria, foams and honeycombs on
``TShell8``, ``Tet10M``, ``Penta6`` and ``Tet4`` with the nodal pressure, hyperelastic materials
beyond the term limits above, a FailureMaterial on a hyperelastic material or a foam,
and materials or hardening laws with attributes the compiled
path does not know (options added after it).

The kernels are line-by-line ports of the torch blocks. Single elements
agree with the torch blocks to 1e-14 over whole runs, and one increment from
the same state to 1e-15 to 1e-11. The largest one-increment differences are
those of the ``'radioss'`` pressure of the J2 solids, `K(e^{-\varepsilon_v}
- 1)`, which loses digits at small volumetric strains (a one-ulp difference
of ``exp`` grows by `1/\varepsilon_v`; with ``pressure = 'hypo'`` the
difference is 6e-15). The histories of models that yield, soften or crack
differ more, at the level of two torch runs whose coordinates differ by
1e-15 (the table in :doc:`explicit_verification`). The hyperelastic blocks
were the extreme case while their time step used the secant bulk modulus of
the last increment, `\hat K = \Delta\sigma_m / \Delta\varepsilon_v`: two torch
runs differed by up to 0.45 in the time step of a 27-element ``Tet10M``
block. With the closed-form bulk tangent `K_t(J)` (:doc:`hyperelastic`)
torch against torch with a 1e-15 perturbation is 4e-14 to 1e-11 for single
elements and blocks and 9e-7 / 4e-5 for the two rubber cantilevers (time step,
from the tracked shear modulus), and the compiled blocks agree with torch to
4e-14 to 2e-11 (cantilevers 1e-7, 6e-7). Times per increment on a
MIG slice of an A100 (1g.10gb), bonded plates of J2 hexahedra with a
cohesive interface, reproducible sums on: 18,000 elements 22.7 ms (torch),
1.65 ms (compiled), 1.20 ms (compiled, device-time mode); 50,000 elements
53.7, 3.10 and 2.70 ms (``verif/crash/fused/check_solid.py --timing``).
On four CPU threads (hpc12) the same models take 96.8 and 38.6 ms (18,000
elements) and 205 and 97.6 ms (50,000 elements), torch and compiled
(speed-ups 2.5 and 2.1). Per block on one CPU thread the compiled
``Tet4`` (nodal pressure), ``Tet10M`` and ``Penta6`` are 7 to 10 times faster
than torch and ``Hex8R`` about 2 times; on an A100 MIG slice 11 to 28 times
(``verif/crash/fused/time_more.py``, the table in
:doc:`explicit_verification`).

Re-timed after the state arrays per point grew from 4 to 40 and then 120
entries (``MAXSVS``, for the failure criteria and the Prony series), with the
same tree built with ``MAXSVS = 4`` as reference: the bonded plates take
1.78 / 1.31 ms (compiled / device time, 18,000 elements) and 3.36 / 2.97 ms
(50,000) on the A100 slice against 1.77 / 1.30 and 3.33 / 2.95 ms with 4
entries (within 1 %), and on one CPU thread 110 and 299 ms against 113 and
301 ms; the larger arrays cost nothing measurable (logs
``gpu_more2_2204855.txt``, ``plate_cpu_1075025.txt``).

A mixed model of a whole increment (``verif/crash/fused/time_mixed.py``: a
J2 Hex8R base block, a J2 Shell4 tube tied to it, a shell cap tied to the
tube with rotational coupling, an elastic Hex8R impactor in TYPE25 contact
with the shells, plastic flow and contact during the timed increments) takes
on the A100 slice, 14,700 elements: 49.4 ms (torch), 5.75 ms (compiled
blocks and contact, torch ties), 2.93 ms (all compiled), 2.36 ms (device
time), 1.67 ms (CUDA graphs), a speed-up of 30; 84,400 elements: 116, 9.4,
6.4, 5.8 and 5.6 ms over increments 150 to 350. All times, by model, device
and mode, are in :doc:`performance`. The graphs are captured once, in the
second increment, and again only when a contact buffer has to grow. They copy
the state they rebind back after each replay with one batched copy per data
type; the device-time phases update the nodal state in place, and so does
:class:`~crashproof.explicit.fused_contact.FusedType25` with its contact
force, displacement and stiffness of the last increment, so few tensors
are rebound. The compiled tie
(:class:`~crashproof.explicit.fused_tied.FusedTiedType2`) halves the time of
the compiled model with torch ties and makes the device-time mode possible.

.. _compiled-rbe2:

**Rigid elements (RBE2).** :func:`~crashproof.explicit.fused_rigid.fuse_rigid` switches them to :class:`~crashproof.explicit.fused_rbe2.FusedRBE2`
(``csrc/fex_rbe2.h``, in the rigid-body extension): force sums, accelerations and kinetic energy of all elements in one call. An element that shares its
independent node with another one stays in torch, and the report says so. The default mode, the device-time mode and the CUDA graphs call the same kernels.
30 elements of 200 nodes on a plate of 170 000 S4 shells (``verif/crash/connectors/seats/bench_rbe2.py``, CPU) take 1.4 ms per increment on one thread and
0.6 ms on four, 34.1 ms in torch on either: the increment falls from 159 to 119 ms and from 70 to 35 ms.

.. _compiled-gravity:

**Gravity and largest increment of a deck.** :func:`~crashproof.explicit.fused_shell.fuse_model` switches the gravity of ``/GRAV`` and ``*DLOAD, GRAV`` to
:class:`~crashproof.explicit.fused_gravity.FusedGravity` and :class:`~crashproof.explicit.fused_gravity.FusedElementGravity` (``csrc/fex_gravity.h``), one loop over the nodes with
weight: 0.3 ms per increment for 170 000 nodes on one thread, 2.0 ms in torch, which makes its tensors anew. On four threads both take 0.6 to 0.7 ms. The largest increment
of a deck (:class:`~crashproof.explicit.fused_gravity.FusedFixedStep`) has no loop; its switch only lets a model with it run in the device-time mode.

The tests of both parts also pass on a GPU. Two runs of one model there differ in the last bits, with and without recorded increments (``cuda_graph``), because the GPU adds the masses at the nodes in no fixed
order; with :func:`~crashproof.explicit.determinism.set_deterministic` they have the same bits.

.. _compiled-tie-penalty:

**Nodes tied twice.** The springs that hold the second and further ties of a node, and the nodes that close a chain of ties (:class:`~crashproof.explicit.tie_groups.TiePenalty`,
:doc:`constraints`), run as :class:`~crashproof.explicit.fused_tie_penalty.FusedTiePenalty` (``csrc/fex_tie_penalty.h``, in the rigid-body extension);
:func:`~crashproof.explicit.fused_shell.fuse_model` switches them. A loop over the springs turns the offsets and finds the forces, a loop over the nodes adds them in a fixed order without atomic operations. Forces and time steps
equal those of torch to 1e-13, and the forces bit for bit on the CPU as long as nothing rotates. So decks of built-up structures run in the device-time mode: ``verif/crash/fuselage_drop/small_drop.py`` writes one with nine ties, nodes tied twice, a closed
chain, general contact with friction and edges, weight and point masses. There the device-time mode has the bits of the default mode on the CPU, and a recorded increment agrees with it to 1e-10. The tests of the CUDA kernels pass.

.. _compiled-general-contact:

**General contact of Abaqus decks in the device-time mode.** The stiffness of its pairs follows the increment (``istf=8``, :doc:`contact`), and it has pairs of edges. On the CPU both parts read the increment
from its device scalar and run the loops of the default mode: the same bits, also with deleted elements and after a restart in the other mode. A GPU does not know at the start of a graph how many pairs touch.
There the stiffness is shared by operations over all nodes of the contact, in which a pair without contact has the weight zero (:meth:`~crashproof.explicit.increment_penalty.IncrementPenalty.follow_dev`), and the lists of the
pairs of edges lie in tensors with room to spare, with their number on the device; so the CUDA graphs outlive a search. An increment that is recorded and repeated on the CPU with these operations agrees with the
default mode to 1e-10 or better where the motion itself does not enlarge round-off.

What stays on the host is the search, as for the other contacts, and what follows a deletion: the nodes of a deleted facet go back from its border points, the edges are classified anew, and the pairs are searched
in the same increment. An increment without a search has two synchronisations: the flags of the searches, read while the elements work, and after the elements one flag for the deletions of all contacts. The second
one exists only if the blocks behind a contact have a deletion flag. ``verif/crash/fused/count_sync.py`` counts them by phase. Batches of designs and decomposed runs refuse both parts in the device-time mode by name.
These CUDA paths have been compiled with clang, but not run on a GPU.

**Deletions.** A contact takes the nodes, edges and faces of deleted elements out, and looked for them in every increment. It now compares the deletion flags of the blocks first
(:class:`~crashproof.explicit.deletion.DeletionWatch`) and looks only after a change, in the default mode and in the device-time mode of one process; batches and decomposed runs in device time still look in every increment.

.. _compiled-couplings:

**Couplings (RBE3).** :func:`~crashproof.explicit.fused_rigid.fuse_rigid` also switches the interpolation elements to
:class:`~crashproof.explicit.fused_rbe3.FusedRBE3` (``csrc/fex_rbe3.h``, in the rigid-body extension). All couplings that follow each other in
``model.rigid`` are one call: matrices and forces per coupling, accelerations per independent node, fit per coupling. Couplings may share
nodes. The torch class multiplies 6x6 matrices for each node; the loops write the 3x3 blocks out. The results agree to round-off, since the
sums run in another order. No update needs the host, so that models with couplings run in the device-time mode.

.. list-table:: 30 seats on a plate of 170 000 S4 shells, CPU, ms per increment (``verif/crash/connectors/seats/bench.py``)
    :header-rows: 1

    * - Part
      - torch, 1 thread
      - compiled, 1 thread
      - torch, 4 threads
      - compiled, 4 threads
    * - Couplings
      - 348.8
      - 1.4
      - 155.3
      - 0.49
    * - Time step of the connectors
      - 37.3
      - 1.2
      - 14.5
      - 0.47
    * - Forces of the connectors
      - 1.3
      - 0.03
      - 1.2
      - 0.05
    * - Shells
      - 114.5
      - 115.1
      - 32.4
      - 29.8
    * - Share of the seats in the increment
      - 71 %
      - 1.9 %
      - 82 %
      - 2.8 %

A seat is a mass of 100 kg on a connector whose first node is held by a coupling of 200 to 400 shell nodes.


.. _explicit-compiled-lines:

Compiled line blocks
--------------------

:mod:`~crashproof.explicit.fused_line` (``csrc/fex_line.h``, CPU and CUDA from one source) compiles the
elements between two nodes, and the joints of the next section. :func:`~crashproof.explicit.fused_shell.fuse_model` switches them with the
shells and solids; ``lines=False`` leaves them in torch.

.. list-table::
    :header-rows: 1
    :widths: 24 38 38

    * - Block
      - Compiled
      - Stays in torch
    * - ``Beam``
      - every section and shear stiffness option (TYPE3 and Abaqus B31), both ``shear_axes``, plasticity, strain
        rate, Johnson-Cook failure, ``twist_axial``; released ends of elastic beams with ``shear_axes='chord'``
      - released ends with plasticity, ``twist_axial`` or ``shear_axes='section'`` (``*RELEASE`` on Abaqus ``B31``)
    * - ``FibreBeam``
      - all options without released ends
      - released ends
    * - ``Truss``
      - all options
      - --
    * - ``Spring4``, ``Spring13``
      - all laws, with and without mass
      - --
    * - ``QuadraticBeam``, ``KJoint2``
      - --
      - always

The bulk viscosity (:ref:`line-bulk-viscosity`) is compiled for the first three.

The released ends left in torch are those that need an iteration over the element (Broyden's method,
:meth:`Beam.set_release <crashproof.explicit.beam.Beam.set_release>`). ``why_not`` and the ``report`` of
``fuse_model`` give the reason for each block.

**One block in torch costs more than its own time.** The device-time mode and CUDA graphs need every
block compiled, so 34 spot welds in torch kept a whole tube out of them. Compiled welds remove that limit.

**Agreement.** ``tests/test_fused_line.py`` compares whole runs of 43 option sets with torch, in every state
of the solver and of the block. The largest difference is 1e-8 of the largest entry, and most cases are
below 1e-9. Laws with a strain-rate term but no filter amplify round-off: two torch runs of the case
``t_rate`` that start `10^{-14}` apart differ by 5e-4 in the velocities after 300 increments, as much as the
compiled run does. These cases are compared after 60 increments. The result does not depend on the number
of threads, and a restarted run equals the uninterrupted one bit for bit.

**Times** per increment on four CPU threads (hpc12, node shared with other jobs), of the whole solver
and, in brackets, of the line block alone (``verif/crash/fused/time_lines.py``). The device-time
column keeps the time increment as a tensor, here also on the CPU.

.. list-table:: Frame of 10,080 beams or springs, or 11,244 trusses
    :header-rows: 1
    :widths: 36 22 22 20

    * - Line block
      - torch, ms
      - compiled, ms
      - device time, ms
    * - ``Beam``, elastic
      - 18.6 (15.0)
      - 5.1 (1.2)
      - 4.4
    * - ``Beam``, plastic
      - 22.9 (19.1)
      - 5.7 (1.5)
      - 5.0
    * - ``Beam``, shear factors of ``B31``
      - 21.8 (17.9)
      - 5.5 (1.3)
      - 4.5
    * - ``Beam``, elastic, 10 % with hinges
      - 23.3 (19.4)
      - 5.2 (1.4)
      - 4.7
    * - ``FibreBeam``, plastic, 9 points
      - 35.5 (31.5)
      - 9.6 (6.1)
      - 9.0
    * - ``Truss``, plastic
      - 12.7 (11.0)
      - 3.0 (1.4)
      - 2.9
    * - ``Truss``, elastic
      - 3.7 (2.0)
      - 2.0 (0.3)
      - 1.9
    * - ``Spring13``
      - 18.3 (14.4)
      - 4.9 (1.0)
      - 4.3
    * - ``Spring4``
      - 3.5 (1.9)
      - 2.0 (0.3)
      - 1.8

.. list-table:: Tube of 9,000 compiled shells with compiled contact and spot welds
    :header-rows: 1
    :widths: 36 22 22 20

    * - Welds
      - torch, ms
      - compiled, ms
      - device time, ms
    * - none
      - 13.2
      - 12.2
      - 11.3
    * - 34 ``Beam``
      - 16.6 (3.1)
      - 11.2 (0.05)
      - 11.4
    * - 198 ``Beam``
      - 16.5 (3.5)
      - 12.3 (0.2)
      - 11.7
    * - 34 ``FibreBeam``
      - 17.6 (3.9)
      - 12.7 (0.05)
      - 12.4
    * - 198 ``FibreBeam``
      - 18.3 (4.7)
      - 12.4 (0.1)
      - 12.7
    * - 34 ``Spring13``
      - 15.8 (2.6)
      - 12.9 (0.05)
      - 12.1
    * - 198 ``Spring13``
      - 16.6 (3.1)
      - 13.6 (0.1)
      - 12.3

Without welds the first two columns are the same model, so their difference is the scatter of the timing.
The torch blocks cost 2.6 to 3.9 ms per increment even with 34 elements. The compiled
block costs 0.05 ms for 34 welds.

**On the GPU** (one MIG slice 1g.10gb of an A100, whole solver, one run each,
``verif/crash/fused/lines_gpu_2316583.txt``) all 200 tests of ``tests/test_fused_line.py`` pass, those in
device-time mode and with CUDA graphs included.

.. list-table:: Frame of 10,080 beams or springs, or 11,244 trusses, on a MIG slice
    :header-rows: 1
    :widths: 32 17 17 17 17

    * - Line block
      - torch, ms
      - compiled, ms
      - device time, ms
      - CUDA graphs, ms
    * - ``Beam``, elastic
      - 4.98
      - 1.10
      - 0.83
      - 0.43
    * - ``Beam``, plastic
      - 5.46
      - 1.10
      - 0.83
      - 0.43
    * - ``Beam``, shear factors of ``B31``
      - 5.19
      - 1.09
      - 0.83
      - 0.43
    * - ``FibreBeam``, plastic, 9 points
      - 13.96
      - 1.21
      - 0.83
      - 0.58
    * - ``Truss``, plastic
      - 10.19
      - 1.01
      - 0.82
      - 0.28
    * - ``Spring13``
      - 4.71
      - 1.07
      - 0.81
      - 0.45

.. list-table:: Tube of 9,000 compiled shells with compiled contact and spot welds, on a MIG slice
    :header-rows: 1
    :widths: 32 17 17 17 17

    * - Welds
      - torch, ms
      - compiled, ms
      - device time, ms
      - CUDA graphs, ms
    * - 34 ``Beam``
      - 4.99
      - 2.21
      - 1.66
      - 1.11
    * - 198 ``Beam``
      - 5.04
      - 2.20
      - 1.66
      - 1.11
    * - 34 ``FibreBeam``
      - 5.76
      - 2.23
      - 1.67
      - 1.15
    * - 198 ``FibreBeam``
      - 5.87
      - 2.23
      - 1.67
      - 1.13
    * - 34 ``Spring13``
      - 5.32
      - 2.19
      - 1.67
      - 1.10
    * - 198 ``Spring13``
      - 5.46
      - 2.20
      - 1.65
      - 1.10

In the tube 34 and 198 welds take the same time. Compiling them saves 2.8 to 3.6 ms per increment; the device-time
mode and CUDA graphs, which one torch block would rule out, save another 1.1 ms.

.. _explicit-compiled-joints:

Compiled joints
---------------

One spot weld or fastener in torch keeps the whole model out of the device-time mode and of CUDA graphs.
A cohesive interface between two layers does the same.
:mod:`~crashproof.explicit.fused_joint` (``csrc/fex_joint.h``, ``csrc/fex_cohcon.h``, ``csrc/fex_connector.h``) compiles the joints between surfaces;
:func:`~crashproof.explicit.fused_shell.fuse_model` switches them with the line blocks.

.. list-table::
    :header-rows: 1
    :widths: 30 35 35

    * - Joint
      - Compiled
      - Stays in torch
    * - ``TiedType2Rupture`` (``/INTER/TYPE2``, ``Spotflag`` 20-22)
      - all options: both criteria, stress and rate curves, filter, ``isym``
      - --
    * - ``Fasteners`` (``*FASTENER``)
      - all options of ``FastenerLaw``, several layers, pretension of a :class:`~crashproof.explicit.pretension.FastenerCut`
      - a subclass of ``FastenerLaw``
    * - ``Connectors`` (``CONN3D2`` outside ``*FASTENER``)
      - all rotational parts, damping, the time step for every kind of end
      - --
    * - ``Spring4``, ``Spring13`` without mass (``SPRINGA``, ``DASHPOTA``)
      - all laws
      - --
    * - ``CohesiveContact`` (``*COHESIVE BEHAVIOR``)
      - all options: every ``offset``, ``frame_terms``, ``combine_dt``; the coupled ``Type7``, given or automatic
      - another law than ``BilinearTractionSeparation``; a coupled ``Type24`` or ``Type25``

**Time step of the connectors.** Four passes (``csrc/fex_conn_dt.h``): the compliance of the reference node of each coupling that carries a
connector, the bounds of each connector, their sums at the nodes that carry them, and, after the elements, the steps from the largest sum.
The bound is that of :class:`~crashproof.explicit.connector.Connectors`. The bounds of the elements at the nodes of the joints are taken in the same extension.

**Loops.** A tie is one loop over the secondary nodes. A fastener takes two: over its couplings (rotation, centre and inertia of
each cloud of nodes), then over the connectors, which distribute their force and moment to the clouds. Each joint writes its
nodal forces into rows of its own, and a last loop over the nodes adds them in the order of the torch block. A cohesive interface
is one loop over its pairs, and its node loop also renews the flag that says whether a node is still bonded.

**Time step.** A joint without mass gets its time step from the masses of its nodes. Fasteners and springs add the largest bound
:math:`(2/\Delta t_e)^2` of the other elements at them. The torch blocks search these elements in every increment, on the host. The
compiled ones list them once (:class:`~crashproof.explicit.fused_joint.NodeBounds`); the bounds are the same bit for bit.
A cohesive interface adds the row sums of its own stiffness, from the closed-form gradient of the separation: torch
differentiates it automatically, which takes most of its time.

**Rupture** is decided in the kernel, in the increment of the criterion: the host is not asked, and the joint carries no force from
that increment on. The compiled ``Type7`` reads the bonded flags in the same increment. It skips the pairs that are bonded and gives a
released node its penetration offset (:class:`~crashproof.explicit.contact.Type7`), so that the contact starts without force.

**Agreement** (``tests/test_fused_joint.py``, 26 cases, CPU). One increment from the same state gives the forces, states and
time steps of the torch blocks to 1e-12 of the largest entry. Dashpots agree to 1e-11, because their force
:math:`C\,\Delta x/\Delta t` has the round-off of a length over a small elongation. In runs of 300 increments the same joints break in the
same increments, and the largest difference is below 1e-8. The device-time mode, a recorded increment that is repeated, a restart half way,
another number of threads and a batch of designs reproduce the default mode bit for bit; so do 2 and 3 processes
(``links``, ``bars``, ``layers`` and ``pretension`` of ``verif/crash/distributed/check_distributed.py``).

**Times** of the forces and time steps of the joints alone, in microseconds per joint and increment
(``verif/crash/fused/time_joints.py``; hpc12, node shared with other jobs, median of 20 calls, 12 for the cohesive interface):

.. list-table::
    :header-rows: 1
    :widths: 40 15 15 15 15

    * - Joint
      - torch, 1 thread
      - compiled, 1 thread
      - torch, 4 threads
      - compiled, 4 threads
    * - ``TiedType2Rupture``, 3687 ties
      - 1.68
      - 0.26
      - 1.36
      - 0.07
    * - ``Fasteners``, 1102 connectors
      - 20.9
      - 3.5
      - 16.6
      - 2.0
    * - ``Spring4`` without mass, 6145
      - 1.23
      - 0.57
      - 1.35
      - 0.60
    * - ``Spring13`` and ``Spring4`` without mass, 6145
      - 2.51
      - 0.91
      - 3.04
      - 0.84
    * - ``CohesiveContact``, ``offset`` ``'filtered'``, 7381 pairs
      - 28.3
      - 2.2
      - 14.8
      - 1.0
    * - ``CohesiveContact``, ``'normals'``, 7381 pairs
      - 95.2
      - 11.9
      - 43.2
      - 3.6

The time step of the springs without mass remains in torch operations, so they gain least.

On one slice of an A100 (MIG 1g.10gb, job 2393778, ``verif/crash/fused/time_joints_gpu_2393778.txt``): the joints alone as above, and a whole increment of
the model with them in milliseconds, with the joints in torch, and compiled in the device-time mode without and with CUDA graphs:

.. list-table::
    :header-rows: 1
    :widths: 35 13 13 13 13 13

    * - Joint
      - joints, torch
      - joints, compiled
      - model, torch
      - model, device time
      - model, graphs
    * - ``TiedType2Rupture``, 3687 ties
      - 0.35
      - 0.016
      - 2.68
      - 1.01
      - 0.76
    * - ``Fasteners``, 1102 connectors
      - 4.58
      - 0.320
      - 6.68
      - 1.25
      - 1.03
    * - ``Spring4`` without mass, 6145
      - 0.79
      - 0.317
      - 6.26
      - 3.19
      - 1.32
    * - ``Spring13`` and ``Spring4`` without mass, 6145
      - 1.53
      - 0.523
      - --
      - --
      - --
    * - ``CohesiveContact``, ``'filtered'``, 7381 pairs
      - 1.22
      - 0.112
      - 10.40
      - 1.70
      - 1.50
    * - ``CohesiveContact``, ``'normals'``, 7381 pairs
      - 4.72
      - 0.425
      - 36.49
      - 4.01
      - 3.82
    * - ``CohesiveContact`` with the contact of the layers, 7381 pairs
      - --
      - --
      - 42.27
      - 2.28
      - 1.98

A model whose joints ran in torch takes 3.5 to 21 times less time per increment with graphs. Part of this is the mode itself, which joints in torch
did not allow.
