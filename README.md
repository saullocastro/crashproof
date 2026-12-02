# fextorch

Explicit-dynamics finite elements in PyTorch (fp64, CPU or CUDA) for the progressive compressive
failure of 3D-printed continuous-fibre coupons. Reproduces the Abaqus/Explicit + VUMAT reference
model of the graph-NN study (~/2026_paper_Humberto_graph_NN, DECISIONS D108, D109):
C3D8 (2x2x2, mean dilatation), lumped mass with fixed mass scaling, central differences, bulk
viscosity, corotational strain increments, ccf3d fibre-layer damage and J2 nylon, element deletion.

Run python with ~/bin/pyfex on hpc12 (conda env `fex`, torch 2.4.0 CPU) and the env `gt` on
DelftBlue (torch 2.4.0 cu121).

Layout:
- fextorch/materials/  vectorised stress updates, one function per material, state (n_ip, n_sdv)
- fextorch/            mesh/deck reader, element kernels, solver, output
- tests/               pytest unit tests (CPU)
- verif/               verification scripts against Abaqus (results go to the project runs/)
