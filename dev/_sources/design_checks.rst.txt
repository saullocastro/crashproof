.. _design-checks:

Design checks: strength, quasi-static runs, natural frequencies
===============================================================

An explicit run answers a design question in three steps:

1. **Natural frequencies.** :func:`~crashproof.explicit.modes.lowest_modes` gives the period of the
   lowest mode, and from it the loading time.
2. **Quasi-static assessment.** :class:`~crashproof.explicit.quasi_static.QuasiStatic` says whether the
   run can be read as a static analysis, which criterion fails and what to change.
3. **Strength assessment.** :class:`~crashproof.explicit.failure_index.StrengthAssessment` gives the
   smallest reserve factor of every element, with the critical ply, point, mode and time.

The last two are options of :class:`~crashproof.explicit.agent_output.AgentOutput`; the results are in the
run folder (:doc:`explicit_agent_output`):

.. code-block:: python

    from crashproof.explicit.agent_output import AgentOutput
    from crashproof.explicit.failure_index import Rule, StrengthAssessment

    laminate = Rule('puck', dict(XT=2200., XC=1200., YT=60., YC=150., SL=80.), parts=[1])
    frame = Rule('von_mises', {'yield': 280., 'ultimate': 350.}, parts=[2])
    out = AgentOutput(solver, 'runs/panel', quasi_static=True,
                      strength=StrengthAssessment([laminate, frame], required_rf=1.5))
    summary = out.run()
    summary['quasi_static']['verdict']      # 'quasi-static' or 'not quasi-static'
    summary['strength']['parts'][0]         # the worst part: RF, element, ply, mode, time

``python -m crashproof.results runs/panel`` prints the same results, and ``checks_passed`` of the
summary includes them. :doc:`notebooks/ex_design_checks` is a complete example.


Strength assessment
-------------------

.. _design-checks-rf:

Reserve factor
~~~~~~~~~~~~~~

The **reserve factor** `RF` is the factor on the load at which a criterion is met, when all the stresses
grow in proportion. The **margin of safety** is `MS = RF - 1`. A part passes with `RF \ge 1`, or with
`RF \ge` ``required_rf`` when the required factor covers the safety factors of the design.

The reserve factor is not the inverse of the failure index. The Tsai-Wu index has linear and quadratic
terms in the stress,

.. math::
    F(\lambda\boldsymbol\sigma) = a\lambda^2 + b\lambda, \qquad
    RF = \frac{-b + \sqrt{b^2 + 4a}}{2a},

and `1/F` is another number: it is too high for `F < 1` and too low for `F > 1`. All the criteria here
are evaluated as a stress exposure `f`, homogeneous of degree one in the stress, so that `RF = 1/f` exactly.

.. list-table:: Criteria
    :header-rows: 1
    :widths: 18 42 40

    * - Name
      - Strengths
      - Modes
    * - ``'max_stress'``
      - ``XT``, ``XC``, ``YT``, ``YC``, ``SL``
      - ``ft``, ``fc`` (fibre tension, compression), ``mt``, ``mc`` (matrix), ``s`` (shear)
    * - ``'max_strain'``
      - the same names, allowable strains
      - the same
    * - ``'tsai_wu'``
      - as ``'max_stress'``, ``f12`` (default -0.5)
      - the same; the criterion has one surface, the mode is that of the largest stress ratio
    * - ``'hashin'``
      - as ``'max_stress'``, ``ST``
      - ``ft``, ``fc``, ``mt``, ``mc`` (:class:`~crashproof.explicit.ply_damage.HashinCriterion`)
    * - ``'puck'``
      - as ``'max_stress'``, inclinations
      - ``ft``, ``fc``, mode A as ``mt``, modes B and C as ``mc``
        (:class:`~crashproof.explicit.ply_damage.PuckCriterion`)
    * - ``'von_mises'``
      - ``yield``, ``ultimate`` (one or both)
      - ``yield``, ``ultimate``

A :class:`~crashproof.explicit.failure_index.Rule` joins a criterion, its strengths and the parts that it
checks. Without strengths it takes those of the material: the criterion of a
:class:`~crashproof.explicit.ply_damage.PlyDamage` ply, the yield stresses of
:class:`~crashproof.explicit.composite.TsaiWuCompSh`, the yield stress of a J2 metal. ``strength=True`` applies
these to all the materials that have them. Blocks and plies without a check are listed in
``not_assessed``.

Which stress is used
~~~~~~~~~~~~~~~~~~~~

* **The stress of an explicit run.** It contains the vibrations of the model. For a static design
  check, look at the quasi-static verdict first.
* **The stress at the integration points.** A one-point shell has the stress of the centre of the
  element, a layered shell that of the middle of each sub-layer. The value at a clamped edge or at a ply
  surface is larger; refine the mesh there, or give the plies more points.
* **The effective stress of a damaged material.** The nominal stress of a damaged ply drops and would
  report a growing reserve. For :class:`~crashproof.explicit.ply_damage.PlyDamage` and for a
  :class:`~crashproof.explicit.failure.FailureMaterial` with softening the criteria take the undamaged
  stress. For other damage models the nominal stress is used, and a note in the summary says so.
* **Proportional growth.** The factor is one on the load as long as the response is linear. After
  yielding, buckling or a change of contact it only describes the local stress state. For
  ``'von_mises'`` with an ultimate stress the stress of a yielded point stays near the flow stress: judge
  yielded parts by their plastic strain.

Transverse shear stresses and the stresses between plies are not checked. Resultant beams
(:class:`~crashproof.explicit.beam.Beam`), springs and cohesive elements have no stress tensor and are listed
in ``not_assessed``.

Envelope and output
~~~~~~~~~~~~~~~~~~~

The criteria are evaluated at the history interval, or at the interval ``every`` (increments) or ``dt`` (time) of
the assessment, and at the start and the end of the run. The smallest factor of each element is kept with its ply (0 at the bottom), point, mode and
time. A peak between two evaluations is missed: choose an interval well below the period of the
vibrations that matter.

.. list-table::
    :header-rows: 1
    :widths: 34 66

    * - Where
      - What
    * - ``fields.h5``: ``element/RF``, ``RF_ply``, ``RF_point``, ``RF_ip``, ``RF_mode``, ``RF_time``
      - envelope up to the time of the frame; ``RF`` at most 1000, ``nan`` where nothing is checked;
        ``RF_mode`` is an index in ``strength.labels`` of the summary
    * - ``summary.json``: ``strength``
      - ``min_rf``, ``required_rf``, ``passed`` and one row per block, the worst first
    * - ``summary.json``: check ``reserve_factor``
      - fails (severity error) below ``required_rf``, and also when an element was eroded or had a stress
        that is not finite

**Cost.** One evaluation of 10 000 layered shells with 8 plies (80 000 points) takes 10 ms with Hashin,
13 ms with Puck and 24 ms with five criteria, against 7.5 ms for one increment of the compiled solver (4
threads): 1.4, 1.7 and 3.3 increments. With 200 history rows in a run of 20 000 increments that is 1.4 % to
3.3 %. Metal shells cost 0.2 increments. All tensors stay on the device of the solver.

On one slice of an A100 (MIG 1g.10gb; job 2329042, one series, not repeated) an evaluation costs about as much as an increment:

.. list-table:: One evaluation on a GPU, layered shells with 8 plies, time increment on the host
    :header-rows: 1

    * - Shells
      - Increment
      - Hashin
      - Puck
    * - 4 900
      - 1.6 ms
      - 1.0 ms
      - 1.3 ms
    * - 10 000
      - 2.0 ms
      - 1.6 ms
      - 1.9 ms
    * - 48 400
      - 5.6 ms
      - 8.3 ms
      - 9.7 ms

The envelopes agree with those of the CPU to 1e-7, also with the time increment on the device and with CUDA graphs
(``tests/test_design_checks_device.py``).


Quasi-static assessment
-----------------------

``quasi_static=True`` records the histories ``QS_KE``, ``QS_applied``, ``QS_reaction`` and ``QS_resultant`` and
gives one verdict. The criteria and default limits (:func:`~crashproof.explicit.quasi_static.assess`):

.. list-table::
    :header-rows: 1
    :widths: 18 40 12 30

    * - Criterion
      - Quantity
      - Limit
      - Source of the limit
    * - ``kinetic_ratio``
      - largest kinetic / internal energy after the first 20 % of the loading time, without rigid bodies
      - 5 %
      - 5 % to 10 % during most of the process, [ABQ]_ section 13.4
    * - ``loading_time``
      - loading time / period of the lowest mode
      - 10
      - [ABQ]_ section 13.2.2
    * - ``load_curve``
      - expected vibration of the lowest mode / static response, from the load curve
      - 5 %
      - choice of this package
    * - ``force_balance``
      - rms of the sum of all external forces and reactions / rms of the applied force
      - 5 %
      - choice of this package
    * - ``added_mass``
      - mass added by mass scaling
      - 5 %
      - the check ``added_mass`` of the run folder

Other limits are arguments, ``QuasiStatic(kinetic_ratio=0.1)``; ``None`` switches a criterion off. The period
comes from :func:`~crashproof.explicit.modes.lowest_modes` at the start of the run for models up to
``max_nodes`` (20 000), or is given: ``QuasiStatic(period=2e-3)``. A design in a batch (:doc:`batching`) needs it given. Without a period the loading time and the load
curve are not assessed and the verdict rests on the other criteria.

The recommendation gives a factor on the loading time, a smooth amplitude, or less mass scaling. The factor
follows from the scaling laws (kinetic energy `\propto 1/T^2`, inertia forces of a vibration `\propto 1/T`) with
10 % margin. When all criteria pass with room to spare, ``faster_factor`` says how much shorter the loading could be.

**Smooth amplitude.** ``Amplitude(kind='smooth', T=...)`` starts and ends without a jump of velocity or
acceleration. It excites less vibration than a linear ramp only from about two periods of the lowest mode on:

.. list-table:: Vibration of an undamped mode / static response
    :header-rows: 1

    * - Loading time / period
      - 1
      - 2
      - 3
      - 5
      - 10
    * - linear ramp, `1/(2\pi n)`
      - 15.9 %
      - 8.0 %
      - 5.3 %
      - 3.2 %
      - 1.6 %
    * - smooth
      - 46.2 %
      - 6.6 %
      - 2.7 %
      - 0.8 %
      - 0.2 %

**Three rates.** A cantilever strip under a linear ramp of `n` periods, against its static tip deflection
`FL^3/(3EI)` with the factor `1 - 1/(4 \cdot 8^2)` of 8 one-point elements (``tests/test_quasi_static.py``). At
these values of `n` a single mode is at its largest deviation at the end of the ramp:

.. list-table::
    :header-rows: 1

    * - `n`
      - deflection / static
      - kinetic ratio
      - force balance
      - load curve
      - verdict
    * - 0.75
      - 1.209
      - 267 %
      - 38 %
      - 21 %
      - not quasi-static: 15 times slower, smooth amplitude
    * - 3.25
      - 0.954
      - 10.3 %
      - 8.5 %
      - 4.9 %
      - not quasi-static: 3.4 times slower, smooth amplitude
    * - 12.25
      - 0.989
      - 1.6 %
      - 2.2 %
      - 1.3 %
      - quasi-static

**Limits.** The criteria are necessary, not sufficient: when a result matters, compare two loading rates.
A material that depends on the strain rate has the stress of the rate of the run, also when the inertia is
negligible; a note names it. Snap-through and collapse accelerate the structure whatever the loading time: the
verdict is then "not quasi-static" for a run that may be a correct dynamic collapse. Moments are not in the
force balance.


Natural frequencies
-------------------

.. code-block:: python

    from crashproof.explicit.modes import lowest_modes

    m = lowest_modes(solver, 6)
    m.frequency, m.period, m.mass_fraction, m.notes

The function solves `\boldsymbol K\boldsymbol\phi = \omega^2\boldsymbol M\boldsymbol\phi` for the model at its current state: the
lumped masses of the solver, mass scaling included, and the tangent stiffness with the geometric stiffness of the
current stresses. It can be called before the run or between two increments; the run afterwards is bitwise the same.

**How.** The stiffness comes from central differences of the internal forces of the element blocks, so every element
and material works without its own stiffness routine. Nodes without a common neighbour are perturbed together; 56
products give the matrix of any mesh of quadrilaterals. The lowest modes then follow from shift-invert Lanczos
iterations.

.. list-table:: Accuracy: computed / exact frequency, ShellQEPH
    :header-rows: 1
    :widths: 60 40

    * - Case
      - Ratio
    * - cantilever strip, first bending mode, 40 elements along the length
      - 0.9995
    * - simply supported square plate, modes 1, 2 and 4, 10 x 10 elements
      - 0.985, 0.976, 0.942
    * - the same, 20 x 20 elements
      - 0.996, 0.993, 0.984
    * - free strip, first bending mode, 20 elements
      - 0.987

The error is that of the elements and of the lumped masses. On the plate it falls with the
square of the element size. The strips also contain the shear deformation and rotary inertia that the Euler-Bernoulli
reference leaves out.

.. list-table:: Cost, plate of ShellQEPH elements, compiled blocks, 4 threads, 3 modes
    :header-rows: 1

    * - Nodes
      - Force evaluations
      - Time
      - Equal to increments
    * - 961
      - 113
      - 0.3 s
      - 220
    * - 5 041
      - 113
      - 2.2 s
      - 740
    * - 19 881
      - 113
      - 11 s
      - 1 500
    * - 48 841
      - 113
      - 39 s
      - 2 700

On the GPU slice above, three modes took 2.6 s for 10 000 shells and 22 s for 48 400. The eigenvalue solution itself runs on the
CPU. The first call in the process, for 4 900 shells, took 26 s; the cause was not examined.

The iteration without a matrix was tried first (Lanczos on the products): the first mode of a plate of 40 x 40 elements
needs 2341 products at a side of 100 thicknesses and 20971 at 400 thicknesses, against 56 for the matrix.

**What is included.** Prescribed degrees of freedom are held, driven ones too. Rigid bodies, RBE2 and TYPE2 ties are
respected. RBE3, joints, pretension sections, fasteners, cohesive contact and distributed runs are refused with an error.
Contacts, rigid walls, damping, follower pressures and selective mass scaling are left out, and ``notes`` names them: a structure held
by contact alone has lower computed frequencies than the real one.

**What to look at.** ``n_negative > 0``: the state is unstable (buckled). ``n_zero > 6``: mechanisms, loose parts, or the
hourglass modes of a viscous hourglass control. ``rotation_fraction`` near 1: a local vibration of nodal rotations;
``structural()`` gives the first mode without them.


.. [ABQ] Dassault Systemes, Getting Started with Abaqus/CAE, version 2016, chapter 13, Quasi-static analysis with
   Abaqus/Explicit.
