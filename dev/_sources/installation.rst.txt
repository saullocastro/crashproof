Installation
============

Requirements
------------

* Python 3 with ``numpy`` and ``torch`` (2.4 was used);
* ``h5py`` for the HDF5 files of the run folders;
* for the compiled blocks: a C++17 compiler with OpenMP and ``ninja``, and
  ``nvcc`` for CUDA (12.1 was used);
* ``structfea`` only for the buckling modes of
  :mod:`crashproof.explicit.imperfection`;
* the packages of ``requirements_doc.txt`` for this documentation.

There is no installer. Put the root of the repository on ``PYTHONPATH``::

    git clone <repository> crashproof
    export PYTHONPATH=$PWD/crashproof:$PYTHONPATH


Building the compiled extensions
--------------------------------

The extensions are compiled on first use. On a cluster, build them before the
run, with all the cores of the job::

    python -m crashproof.ext_build --all        # or --cpu, --cuda, or module names

They are cached in ``~/.cache/crashproof_build`` or ``$FEX_BUILD_DIR``.
:doc:`implementation` describes the cache and :doc:`gpu_notes` the choice of
the GPU architecture.


Environment variables
---------------------

.. list-table::
    :header-rows: 1
    :widths: 32 68

    * - Variable
      - Effect
    * - ``FEX_BUILD_DIR``
      - folder of the compiled extensions
    * - ``FEX_DETERMINISTIC``
      - ``1``: reproducible sums in the torch blocks on CUDA, see
        :mod:`crashproof.explicit.determinism`
    * - ``FEX_NOFMAD``
      - set: builds the CUDA modules without fused multiply-adds
    * - ``TORCH_CUDA_ARCH_LIST``
      - GPU architecture of the CUDA modules, ``8.0`` by default
    * - ``FEX_GRAPH_DEBUG``
      - set: synchronises after each phase of the CUDA graphs and names the
        phase that fails


Tests and documentation
-----------------------

::

    python -m pytest -q tests
    python -m sphinx -b html doc/source doc/build/html

The CUDA tests are skipped without a GPU, and the tests that need decks from
outside the repository are skipped without them.
