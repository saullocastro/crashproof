Repository structure
====================

The repository holds the Python package, the compiled code, the tests,
the verification scripts and this documentation.

Overall layout
--------------

.. code-block:: text

    crashproof/
    ├── README.md
    ├── CHANGELOG.md             # changes that matter to users, by release
    ├── requirements_doc.txt     # packages of this documentation, with their versions
    ├── .github/workflows/       # auto_doc.yml: build of this documentation on GitHub
    ├── crashproof/              # Python package
    │   ├── radioss.py           #   reader of OpenRadioss starter and engine decks
    │   ├── abaqus.py            #   parser of Abaqus input decks
    │   ├── ext_build.py         #   build and cache of the compiled extensions
    │   ├── results/             #   run folders: JSON and HDF5 writer, schema, metrics, command line
    │   ├── study/               #   design studies: designs, execution, tables, evaluation
    │   ├── explicit/            #   general explicit solver
    │   │   ├── model.py         #     CrashModel, prescribed motions, loads
    │   │   ├── solver.py        #     CrashSolver: the increment and its hooks (nodal_dt, ams)
    │   │   ├── shell4.py ...    #     elements (shell3, shell4fi, tshell, hex8r, tetpenta,
    │   │   │                    #     cohesive, beam, fibre_beam, quadratic_beam, beam_sections, truss, spring,
    │   │   │                    #     joints)
    │   │   ├── plane_stress.py ...  # materials (solid_materials, tabulated, anisotropic,
    │   │   │                    #     hyperelastic, foam, composite, ply_damage, failure, ductile)
    │   │   ├── rigid.py ...     #     constraints and walls (rbe, tied, tied_rupture, fastener,
    │   │   │                    #     pretension, rwall, rwall_shapes)
    │   │   ├── contact.py ...   #     contact and loads (contact_extra, cohesive_contact, pressure)
    │   │   ├── fused_shell.py ...   # compiled versions (fused_solid, fused_line, fused_contact,
    │   │   │                    #     fused_rigid, fused_tied) and CUDA graphs (step_graph)
    │   │   ├── distributed.py   #     several GPUs; determinism.py: reproducible sums
    │   │   ├── initial_state.py ... # initial state, control and output (handover, imperfection,
    │   │   │                    #     sections, sensors, damping, restart, vtk_out, agent_output)
    │   │   └── from_radioss.py, from_abaqus.py  # CrashModel from a deck (abaqus_beams)
    │   ├── solver.py            #   coupon solver: Model and the torch reference Solver
    │   ├── deck.py, build.py    #     its deck reader and model builder
    │   ├── hex8.py              #     C3D8 shape functions, gradients, lengths, 3x3 helpers
    │   ├── fused.py, batch.py   #     compiled increment; several models in one
    │   ├── coupon_output.py     #     its run folders
    │   └── materials/           #     its materials (basic, ccf3d, ccf3d_mat)
    ├── csrc/                    # compiled code (C++ for host and device)
    │   ├── fex_core.h           #   increment of the coupon solver
    │   ├── ccf3d.cuh            #   ccf3d material point (C++ port of the Fortran)
    │   ├── fex_shell.h, fex_solid.h ...     # element blocks (fex_shell_fm.h, _tri.h, _an.h, _fi.h,
    │   │                        #     fex_solid_pt.h, _foam.h; fex_simd.h: vector lanes)
    │   ├── fex_contact.h, fex_rigid.h, fex_tied.h  # contact, rigid bodies, ties
    │   ├── fex_*_cpu.cpp, fex_*_loops*.cpp  # CPU bindings and loops
    │   ├── fex_*_cuda.cpp, fex_*_k*.cu      # CUDA bindings and kernels
    │   └── test/                #   host and nvcc builds of ccf3d.cuh for the tests
    ├── tests/                   # pytest unit tests, data in tests/data; test_doc_levels.py checks
    │                            #   the docstrings
    ├── tools/doc_audit.py       # audit of the documentation levels 1 and 2
    ├── tools/docs_versions.py   # root files of the versioned documentation site
    ├── verif/                   # verification and benchmark scripts, job scripts
    │   └── crash/               #   verification of the general explicit solver
    ├── notebooks/               # worked examples (ex_*) and tutorials (tut_*) with stored outputs,
    │                            #   inputs and references in notebooks/data
    └── doc/                     # Sphinx documentation
        ├── Makefile
        └── source/              #   pages (.rst, or .md in MyST Markdown) and conf.py;
                                 #   source/notebooks is a symbolic link to notebooks/

Key components
--------------

**General explicit solver**

* **Model and solver** - :mod:`crashproof.explicit.model` and
  :mod:`crashproof.explicit.solver`, see :doc:`overview` and
  :doc:`explicit_integration`.
* **Elements, materials, constraints and contact** - one module per family; the
  table of :doc:`features` gives the class of each feature.
* **Decks** - :mod:`crashproof.radioss` with
  :mod:`crashproof.explicit.from_radioss`, and :mod:`crashproof.abaqus` with
  :mod:`crashproof.explicit.from_abaqus`: a reader of the keyword language and a
  builder of the model, see :doc:`explicit_radioss_decks` and
  :doc:`explicit_abaqus_decks`.
* **Compiled code** - the ``fused_*`` modules, see :doc:`implementation` and
  :doc:`compiled_blocks`.
* **Output** - :mod:`crashproof.explicit.agent_output` and
  :mod:`crashproof.results`, see :doc:`explicit_agent_output`.
* **Many designs** - :mod:`crashproof.study`, see :doc:`design_studies`, and
  :mod:`crashproof.explicit.batch_models`, see :doc:`batching`.

**Coupon solver**

* **Deck and model** - :mod:`crashproof.deck` reads the deck,
  :mod:`crashproof.build` builds the :class:`.Model`, see :doc:`overview` and
  :doc:`boundary_conditions`.
* **Element** - :mod:`crashproof.hex8`, the C3D8 tables and the batched
  geometric routines, see :doc:`c3d8_element`.
* **Solvers** - :mod:`crashproof.solver` holds the :class:`.Model` and the
  torch reference :class:`crashproof.solver.Solver`; :mod:`crashproof.fused`
  the :class:`.FusedSolver`, which shares the set-up of the reference and
  replaces its increment by the compiled routine of ``csrc/``, see
  :doc:`implementation`.
* **Materials** - :mod:`crashproof.materials.basic`,
  :mod:`crashproof.materials.ccf3d` and :mod:`crashproof.materials.ccf3d_mat`,
  see :doc:`materials`. The Fortran user material that ``ccf3d`` reproduces
  belongs to the project that uses this solver; it is not part of this
  repository.

**Shared**

* **Worked examples** - the notebooks in ``notebooks/``, listed with their references
  in :doc:`worked_examples`. MyST-NB renders them into this site with their stored
  outputs, through the symbolic link ``doc/source/notebooks``.
* **Documentation site** - Sphinx with ``conf.py`` in ``doc/source/``, see
  :doc:`contributing_docs`. ``.github/workflows/auto_doc.yml`` builds it on every
  push to ``main`` (folder ``dev/``) and on every release tag (folder ``X.Y.Z/``) into the
  ``gh-pages`` branch, which keeps every version, and publishes it on GitHub Pages;
  ``tools/docs_versions.py`` writes the version switcher list and the start page.
* **Changelog** - ``CHANGELOG.md`` lists what changed for users;
  before a release its section "Unreleased" gets the version and the date.
* **Documentation audit** - ``tools/doc_audit.py`` compares the docstrings and the
  comments of ``csrc/`` with the rules of :doc:`documentation_levels`;
  ``tests/test_doc_levels.py`` applies its hard rules.
* **Compiled code** - the sources in ``csrc/`` are written once for the host
  and the device and compiled by :mod:`crashproof.ext_build`. Each extension has
  a binding, ``fex_*_cpu.cpp`` or ``fex_*_cuda.cpp``, and kernel units without
  torch headers, ``fex_*_loops*.cpp`` or ``fex_*_k*.cu``; those of the coupon
  solver are named ``fex_cpu*``, ``fex_cuda*``. See :doc:`implementation` and
  :doc:`gpu_notes`.
* **Tests** - ``tests/test_*.py``, run with pytest on the CPU; tests that need a
  GPU or an optional package are skipped where it is missing.
* **Verification scripts** - ``verif/crash/`` has one folder per feature of the
  general solver, see :doc:`explicit_verification`. ``verif/`` itself holds the
  scripts of the coupon solver: runs of decks and coupons, checks of the
  ``ccf3d`` ports, and timings, see :doc:`verification`. The results are written
  outside the repository.


Where to start
--------------

1. Read :doc:`overview` for the workflow from a deck to the outputs, and
   :doc:`features` for what is available.
2. Read the theory chapters in the order of one increment, starting with
   :doc:`explicit_integration`.
3. Run the tests: ``python -m pytest -q tests``.
4. Build this documentation as described in :doc:`contributing_docs`.
