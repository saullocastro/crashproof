.. _design-studies:

Design studies
==============

A design study runs one parametric model for a set of designs and compares
their responses: the thickness and the width of a crush tube, for example,
against its mean crush force and its mass. :mod:`crashproof.study` makes the
designs, runs them, keeps every run in a folder of its own, and collects the
responses in one table. A program or an agent starts and reads a study with
one command, ``python -m crashproof.study``.

A complete example, with the comparison to a closed form, is
:doc:`notebooks/tut_design_study`.


Defining a study
----------------

A study needs a model that depends on named parameters, the ranges of the
parameters, a set of designs and the responses. It is a JSON file with the
arguments of :class:`~crashproof.study.driver.Study`, or that call in Python:

.. code-block:: json

    {
      "builder": "tube.py:build",
      "parameters": {"t": {"low": 1.2, "high": 2.0, "unit": "mm"},
                     "width": {"low": 60.0, "high": 90.0, "unit": "mm"}},
      "designs": {"kind": "lhs", "n": 12, "seed": 1},
      "constants": {"length": 120.0},
      "crush": {"force": "force", "displacement": "shortening"},
      "responses": {"tip": {"history": "tip", "stat": "final"}},
      "run": {"compiled": true, "hist_dt": 2e-5, "units": ["t", "mm", "s"]}
    }

**Model.** Either

* a *builder*, a Python function that takes the parameters by name and
  returns a new :class:`~crashproof.explicit.model.CrashModel`, or a
  :class:`~crashproof.study.driver.Case` with the model, its probes and numbers
  such as the mass of the absorber alone; or
* a *deck* of Abaqus or OpenRadioss in which numbers are replaced by
  ``{name}``. In an OpenRadioss deck the placeholder, with its braces and the
  spaces inside them, must have the width of the field, so that the columns
  stay in place: ``{t                 }`` for 20 characters
  (:mod:`crashproof.study.deck`). The probes are named in the entry ``run``.

**Designs.** All combinations of levels (``factorial``), a Latin hypercube
sample (``lhs``: McKay et al., 1979, the best of 200 samples by the maximin
criterion of Johnson et al., 1990; the seed is stored), a CSV or JSON table, or
the list itself (:mod:`crashproof.study.designs`).

**Responses.** The entry ``crush`` names the histories of force and
shortening. From them come, with the crush distance :math:`\delta` and the
force :math:`P`,

.. math::
    :label: study-crush

    E_a = \int_0^{\delta_{max}} P \, \mathrm{d}\delta, \qquad
    P_m = \frac{E_a}{\delta_{max}}, \qquad
    \mathrm{SEA} = \frac{E_a}{m}, \qquad
    \mathrm{CFE} = \frac{P_m}{P_{max}}

the absorbed energy, the mean crush force, the specific energy absorption and
the crush force efficiency. The peak force :math:`P_{max}` is the largest value
of the history without a filter, so it contains the first impact and depends on
the output interval. Other responses are a statistic of any history, an
entry of ``summary.json``, a number from the builder, or a function of the run
folder (:mod:`crashproof.study.responses`).


The study folder
----------------

.. list-table::
    :header-rows: 1
    :widths: 24 76

    * - File
      - Contents
    * - ``status.json``
      - state, number of designs per state, failures with their reasons,
        warnings; small, for polling
    * - ``results.json``
      - one row per design: parameters, state, quality checks, responses, wall
        time, run folder; units
    * - ``study.h5``
      - the same table as columns
    * - ``study.json``, ``designs.json``
      - the definition with ranges, seed and code version; the designs with the
        hash of their inputs
    * - ``runs/<number>-<hash>/``
      - the run folder of the design (:doc:`explicit_agent_output`), with
        ``design.json``

**Failed designs.** A design that cannot be built, raises, gives a result that is
not finite, or exceeds ``time_limit`` is recorded as ``failed`` with its
reason, and the study goes on. It is not run again unless ``--retry-failed`` is given.

**Restart.** The same command continues a study: finished designs are left
alone, and designs that were killed are run again. A design is recognised by
the hash of its inputs: parameters, constants, run options, and the content
of the builder file or the decks. When any of them changes, the design gets a
new run folder, so the table never mixes results of old and new inputs. Modules that the
builder imports are not found by themselves; name them in ``inputs``. The
version of crashproof is not in the hash. It is stored with every design, and
the status warns when a table mixes versions. A changed response needs no new run: it
is computed again from the stored histories.

**Quality checks.** The designs whose run failed a check of the run folder
(energy balance, hourglass energy, added mass) stay in the table, marked, and
are left out of the evaluations below unless ``--all`` is given.


Running
-------

.. code-block:: bash

    python -m crashproof.study run tube.json                          # one after the other
    python -m crashproof.study run tube.json --processes 8 --threads 2
    python -m crashproof.study run tube.json --batch 6                # solved together
    python -m crashproof.study script tube.json --scheduler slurm --threads 4 --walltime 02:00:00
    python -m crashproof.study status tube_study --json

* ``--processes`` starts worker processes on the node, each with its number of
  threads. A worker that dies costs the design that it was running.
* ``script`` writes the job script of an array for Torque (``pbs``), PBS
  Professional (``pbspro``) or Slurm; it does not submit it. Each task takes
  every ``n``-th design.
* ``--batch`` solves several designs as one model (:doc:`batching`);
  ``design.json`` lists the designs of the batch and its mode. Designs that
  cannot share a batch are run alone. The run option ``batch_mode`` selects the
  mode. With ``"device"`` every design has its own time increment and end time
  (:ref:`batch-device-time`); designs that this mode does not support are
  solved by a batch in the mode ``"default"``, and ``design.json`` gives the reason.
  ``"graph"`` adds CUDA graphs, the fastest choice on a GPU. With ``"default"`` the designs
  share the smallest time increment, so the results differ slightly from those of
  single runs. Without the option, ``"device"`` is used on a GPU when all designs
  support it, and ``"default"`` otherwise.

On a CPU, processes with one thread each are the first choice for small
models; :doc:`batching` has the measurements. Start one ``run`` per study at a time, or
the tasks of one array: two ``run`` commands do not share out the designs.


Evaluating
----------

.. code-block:: bash

    python -m crashproof.study table tube_study --columns t,width,mean_force
    python -m crashproof.study best tube_study --by specific_energy_absorption --max --where "peak_force <= 1e5"
    python -m crashproof.study effects tube_study --response mean_force
    python -m crashproof.study surface tube_study --response mean_force --at t=1.5,width=70
    python -m crashproof.study pareto tube_study --min peak_force --max specific_energy_absorption

Every command takes ``--json``. The exit code is 0, 1 when a design has failed or
none fulfils the constraints, and 2 for an error in the input.

**Main effects.** The change of the response from the smallest to the largest value of
one parameter, from the least-squares plane through all designs
(:func:`~crashproof.study.analysis.main_effects`). On a two-level factorial it is the
difference of the level means. A low :math:`R^2` says that curvature or
interactions matter.

**Response surface.** A polynomial in the parameters :math:`z_i`, scaled to
:math:`[-1, 1]`,

.. math::
    :label: study-surface

    \hat y = \beta_0 + \sum_i \beta_i z_i + \sum_{i<j} \beta_{ij} z_i z_j
    + \sum_i \beta_{ii} z_i^2

by least squares (Box and Wilson, 1951). Its error is the one at a design that was left out of the
fit (Allen, 1974), with the diagonal :math:`H_{ii}` of the hat matrix:

.. math::
    :label: study-loo

    \mathrm{RMSE}_{cv} = \Big( \frac{1}{n} \sum_i
    \Big( \frac{y_i - \hat y_i}{1 - H_{ii}} \Big)^2 \Big)^{1/2}

By default the constant, linear, interaction and quadratic polynomials are tried
and the one with the smallest error is kept, which makes this error a little
optimistic. If the constant wins, the designs show no trend
(:func:`~crashproof.study.analysis.fit_surface`).

**Pareto front.** The designs that no other design beats in all the
responses that are compared (:func:`~crashproof.study.analysis.pareto_front`).

The surfaces interpolate a few designs of a model that may bifurcate: a tube can change
its folding mode between two designs, which no polynomial shows. Run the
model again at the design that is chosen.


References
----------

Allen, D. M., 1974. The relationship between variable selection and data
augmentation and a method for prediction. Technometrics 16(1), 125-127.

Box, G. E. P. and Wilson, K. B., 1951. On the experimental attainment of
optimum conditions. Journal of the Royal Statistical Society, Series B 13(1),
1-45.

Johnson, M. E., Moore, L. M. and Ylvisaker, D., 1990. Minimax and maximin
distance designs. Journal of Statistical Planning and Inference 26(2), 131-148.

McKay, M. D., Beckman, R. J. and Conover, W. J., 1979. A comparison of three
methods for selecting values of input variables in the analysis of output from
a computer code. Technometrics 21(2), 239-245.
