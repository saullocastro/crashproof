r"""
Design studies (:mod:`crashproof.study`)
========================================

A parametric model run for a set of designs, with tables of the results and the tools to choose a design:

- :mod:`~crashproof.study.driver`: :class:`Study`, the folder of a study, its tables and its status;
- :mod:`~crashproof.study.designs`: full factorials, Latin hypercubes, tables;
- :mod:`~crashproof.study.responses`: peak and mean crush force, absorbed energy and other numbers of a run;
- :mod:`~crashproof.study.analysis`: main effects, response surfaces, Pareto fronts;
- :mod:`~crashproof.study.deck`: Abaqus and OpenRadioss decks with named placeholders;
- :mod:`~crashproof.study.execute`: several processes, job arrays;
- :mod:`~crashproof.study.cli`: ``python -m crashproof.study``.

Example::

    from crashproof.study import Study

    st = Study('studies/tube', builder='tube.py:build', parameters={'t': (1.5, 3.0), 'width': (50., 80.)},
               designs={'kind': 'lhs', 'n': 12, 'seed': 1}, crush={'force': 'F', 'displacement': 'U'})
    st.run(processes=4)
    st.best('specific_energy_absorption', maximize=True, where=['peak_force <= 1e5'])

The theory and the layout of the folder are in :doc:`/design_studies`.
"""
from .analysis import ResponseSurface, fit_surface, main_effects, pareto_front  # noqa: F401
from .designs import full_factorial, latin_hypercube, read_table  # noqa: F401
from .driver import Case, Study  # noqa: F401
from .responses import crush_metrics  # noqa: F401

__all__ = ['Study', 'Case', 'full_factorial', 'latin_hypercube', 'read_table', 'crush_metrics', 'main_effects', 'fit_surface',
           'ResponseSurface', 'pareto_front']
