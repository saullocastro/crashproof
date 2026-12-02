r"""
=====================================================================
Explicit finite element solver for coupons (:mod:`fextorch`)
=====================================================================

.. currentmodule:: fextorch

Explicit dynamics of meshes of 8-node hexahedra in fp64 on CPU or CUDA,
written to reproduce Abaqus/Explicit analyses of composite coupons with the
ccf3d VUMAT. Units are those of the decks: mm, N, s, tonne/mm^3, MPa.

Modules:

:mod:`fextorch.deck`
    reader of Abaqus input decks;
:mod:`fextorch.build`
    solver model from a deck;
:mod:`fextorch.batch`
    several models in one;
:mod:`fextorch.hex8`
    shape functions, gradients, polar rotation and lengths of the hexahedron;
:mod:`fextorch.solver`
    the model and the torch solver (reference implementation);
:mod:`fextorch.fused`
    the same increment compiled for CPU (OpenMP) and CUDA;
:mod:`fextorch.materials`
    material updates.
"""
