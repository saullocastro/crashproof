r"""
=====================================================================
Explicit finite element solver for coupons (:mod:`crashproof`)
=====================================================================

.. currentmodule:: crashproof

Explicit dynamics of meshes of 8-node hexahedra in fp64 on CPU or CUDA,
written to reproduce Abaqus/Explicit analyses of composite coupons with the
ccf3d VUMAT. Units are those of the decks: mm, N, s, tonne/mm^3, MPa.

Modules:

:mod:`crashproof.deck`
    reader of Abaqus input decks;
:mod:`crashproof.build`
    solver model from a deck;
:mod:`crashproof.batch`
    several models in one;
:mod:`crashproof.hex8`
    shape functions, gradients, polar rotation and lengths of the hexahedron;
:mod:`crashproof.solver`
    the model and the torch solver (reference implementation);
:mod:`crashproof.fused`
    the same increment compiled for CPU (OpenMP) and CUDA;
:mod:`crashproof.materials`
    material updates.
"""

__version__ = '0.1.0.dev0'
