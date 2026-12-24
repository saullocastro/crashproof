Repository structure
====================

The repository holds the Python package, the compiled increment, the tests,
the verification scripts and this documentation.

Overall layout
--------------

.. code-block:: text

    crashproof/
    ├── README.md
    ├── requirements_doc.txt     # packages of this documentation
    ├── crashproof/                # Python package
    │   ├── deck.py              #   reader of Abaqus input decks
    │   ├── build.py             #   Model from a deck (materials, couplings, step)
    │   ├── hex8.py              #   C3D8 shape functions, gradients, lengths, 3x3 helpers
    │   ├── solver.py            #   Model and the torch reference Solver
    │   ├── fused.py             #   FusedSolver: build and call of the compiled increment
    │   ├── batch.py             #   concatenation of several models into one
    │   ├── radioss.py           #   reader of OpenRadioss starter and engine decks
    │   ├── materials/
    │   │   ├── basic.py         #   isotropic, orthotropic, J2 perfectly plastic
    │   │   ├── ccf3d.py         #   ccf3d material point (torch port of the Fortran)
    │   │   └── ccf3d_mat.py     #   ccf3d as a solver material (VUMAT conventions)
    │   └── explicit/            #   general explicit solver (shells, contact, crash)
    │       ├── model.py         #     CrashModel, prescribed motions, loads
    │       ├── solver.py        #     CrashSolver: the increment and its hooks
    │       ├── shell4.py ...    #     element blocks (shell4, shell3, shell4fi, tshell,
    │       │                    #     hex8r, tetpenta, cohesive, beam, fibre_beam, truss, spring, joints)
    │       ├── plane_stress.py  #     point materials (also solid_materials, tabulated,
    │       │                    #     failure, anisotropic, composite, foam)
    │       ├── rigid.py ...     #     constraints, walls, contact (rbe, tied, rwall,
    │       │                    #     rwall_shapes, contact, contact_extra, pressure)
    │       ├── ams.py           #     selective mass scaling
    │       ├── sensors.py ...   #     control and output (sections, damping, restart,
    │       │                    #     vtk_out, initial_state, imperfection)
    │       └── from_radioss.py  #     CrashModel from an OpenRadioss deck
    ├── csrc/                    # compiled increment (C++ for host and device)
    │   ├── fex_core.h           #   element, node predictor and node force routines
    │   ├── ccf3d.cuh            #   ccf3d material point (C++ port of the Fortran)
    │   ├── fex_bind_common.h    #   packing of the torch tensors into flat arrays
    │   ├── fex_torch.h          #   torch headers of the bindings
    │   ├── fex_cpu.cpp          #   CPU binding (loops in fex_cpu_loops.cpp)
    │   ├── fex_cuda.cpp         #   CUDA binding (kernels in fex_cuda_k*.cu)
    │   └── test/                #   host and nvcc builds of ccf3d.cuh for the tests
    ├── tests/                   # pytest unit tests, data in tests/data
    ├── verif/                   # verification and benchmark scripts, job scripts
    │   └── crash/               #   verification of the general explicit solver
    └── doc/                     # Sphinx documentation

Key components
--------------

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
* **Compiled increment** - ``csrc/fex_core.h`` is written once for the
  host and the device and compiled by :mod:`crashproof.ext_build` for the CPU
  (``fex_cpu.cpp``, ``fex_cpu_loops.cpp``) and for CUDA (``fex_cuda.cpp``, ``fex_cuda_k*.cu``), see
  :doc:`implementation` and :doc:`gpu_notes`. The extensions of the general
  explicit solver have a binding ``fex_*_cpu.cpp`` / ``fex_*_cuda.cpp`` and kernel
  units without torch headers, ``fex_*_loops*.cpp`` / ``fex_*_k*.cu``.
* **Tests** - ``tests/test_*.py``, run with pytest on the CPU: the element
  routines, the ccf3d ports against the Fortran on recorded strain paths, and
  the deletion of inverted elements in both solvers.
* **Verification scripts** - ``verif/`` runs decks and coupons
  (``run_deck.py``, ``run_se.py``, ``run_coupon.py``), compares the fused
  and torch increments (``fused_check.py``), checks the ccf3d ports
  (``ccf3d_port_check.py``, ``ccf3d_cuh_check.py``, ``vumat_replay.f``),
  converts the Abaqus element mass-scaling factors (``emsf_to_npz.py``),
  times the solvers (``bench_coupon.py``, ``bench_fused.py``) and submits
  the GPU jobs (``*.slurm``). Their results are written outside the
  repository, see :doc:`verification`.

* **General explicit solver** - :mod:`crashproof.radioss` and the modules of
  ``crashproof/explicit/``, see :doc:`explicit_overview`; their verification
  scripts are in ``verif/crash/``, see :doc:`explicit_verification`.

Where to start
--------------

1. Read :doc:`overview` for the workflow from a deck to the outputs.
2. Read the theory chapters in the order of one increment, starting with
   :doc:`explicit_integration`.
3. Run the tests: ``python -m pytest -q tests``.
4. Build this documentation from ``doc/`` with
   ``python -m sphinx -b html source build/html``, after installing the
   packages of ``requirements_doc.txt``.
