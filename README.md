# CrashProof: explicit finite element solver for crash and crush, on GPU and CPU

The Python package is `crashproof`, named after the CrashProof Lab. It integrates finite element
models in time with central differences, in fp64, on NVIDIA GPUs (CUDA) and on CPUs (OpenMP), with
the same results to round-off.

It has two solvers:

- the **general explicit solver** (`crashproof.explicit`) for structures under impact, crash and
  crush: shells, solids, cohesive elements, beams, trusses and springs, metals, elastomers, foams and composites
  with failure, rigid bodies, constraints, rigid walls and penalty contact. It reads OpenRadioss and
  Abaqus/Explicit decks;
- the **coupon solver** (`crashproof.solver`, `crashproof.fused`) for meshes of 8-node hexahedra with
  the ccf3d VUMAT. It reproduces Abaqus/Explicit analyses of the compression of 3D-printed
  continuous-fibre composite coupons, and reads their decks.

Units are those of the deck, in any consistent set. The table of all features, with the keyword, the
class and the test of each, is the page "Features at a glance" of the documentation
(`doc/source/features.rst`).

## Features

### General explicit solver (`crashproof/explicit/`, `crashproof/radioss.py`, `crashproof/abaqus.py`)

- Central differences for translations and rotations (6-dof nodes), increment recomputed every cycle
  from the element and contact time steps; every feature enters through a hook of the increment
  (element blocks, kinematic constraints, walls, contacts, loads, monitors, mass scaling); energies
  ALLWK, ALLIE, ALLHG, ALLKE, ALLCT with a second-order energy balance, and the dissipated parts
  ALLPD, ALLDMD, ALLCD.
- Shells: Belytschko-Lin-Tsay 4-node shell with the OpenRadioss `Ishell` 1/4 hourglass control, QEPH
  (`Ishell 24`, physical stabilisation of Zeng and Combescure), fully integrated QBAT (as `Ishell 12`, built by hand or from Abaqus `S4`),
  C0 triangle (`Ish3n` 1/2); N points through the thickness, thickness change, erosion; layered
  composite sections.
- Solid-shell (`Isolid 15`, assumed strain), one-point hexahedron with viscous, stiffness or physical
  (HEPH) hourglass control or those of Abaqus C3D8R, tetrahedra with 4 and 10 nodes (also C3D10M of Abaqus), wedge, 8-node cohesive element (bilinear
  mixed-mode law), corotational resultant and integrated (fibre) beams, trusses, axial and beam-type
  springs, penalty joints.
- Materials: J2 Johnson-Cook (shells and solids, rate term), tabulated J2 (`PLAS_TAB`), failure
  criteria (Johnson-Cook, tabulated, biquadratic, Cockcroft-Latham, FLD) and erosion by time step,
  Hill 1948, Barlat 1989 and Yld2000-2d, orthotropic and Tsai-Wu plies, ccf3d in plane stress,
  progressive ply damage (Hashin, Puck), ductile damage with evolution, hyperelasticity (polynomial,
  Ogden, Arruda-Boyce) with Prony series or Mullins effect, tabulated foam and honeycomb.
- Rigid bodies (energy-momentum rotation update), RBE2/RBE3, tied interfaces (TYPE2, also with
  rupture), mesh-independent fasteners, bolt pretension, cohesive contact, planar,
  cylindrical, spherical and finite rigid walls, penalty contact TYPE7, TYPE11, TYPE24, TYPE25
  (self-contact, edge-to-edge, friction) with a deterministic sort-based search, follower pressure.
- Conventional mass scaling and selective mass scaling (`/AMS`, matrix-free preconditioned CG).
- Initial stresses, strains and thicknesses (`/INISHE`, `/INIBRI`, `/INISTA`), geometric
  imperfections from linear buckling modes (with structfea), measured fields and triggers.
- Section forces, sensors and stop criteria (incl. stop at arrest), Rayleigh damping and relaxation,
  bit-for-bit restart (torch and compiled), VTK output, run folders in JSON and HDF5 with quality
  checks for scripts and AI agents (`crashproof/results/`).
- Design studies: parametric models, factorial and Latin hypercube designs, several processes, job arrays or
  batches, tables, effects, response surfaces and Pareto fronts (`python -m crashproof.study`).
- Two implementations: torch (the reference) and compiled C++/CUDA versions of the most used shells,
  solids, cohesive elements, contact, rigid bodies and ties (`fuse_model`, `fuse_contacts`,
  `fuse_rigid`).
- Domain decomposition over several processes, one CPU or GPU each (`explicit/distributed.py`,
  `torch.distributed`), for solid, shell and beam blocks with rigid bodies, rigid walls, contacts and ties;
  one GPU is faster for every model that fits in its memory.
- OpenRadioss starter and engine deck reader and model builder (`model_from_radioss`), with the
  OpenRadioss algorithmic conventions available as options for one-to-one comparisons, and an
  Abaqus/Explicit deck reader (`model_from_abaqus`). Both refuse what they cannot reproduce.

### Coupon solver (`crashproof/solver.py`, `crashproof/fused.py`)

- C3D8 element with 2x2x2 Gauss points and mean dilatation (volumetric part from the element mean).
- Row-sum lumped mass; fixed mass scaling with element factors read from Abaqus or computed from a
  target increment with the Flanagan-Belytschko element length.
- Central differences with half-step velocities; prescribed displacements with a smooth-step
  amplitude; reactions `fint + m a`.
- Linear and quadratic bulk viscosity (`b1`, `b2`) on the current element length.
- Kinematic couplings of grip surfaces to reference points with fixed rotations, reduced to
  prescribed displacements of the surface nodes.
- Corotational strain increments in the material frame: Green-Naghdi (polar decomposition, for the
  VUMAT and orthotropic materials) or Jaumann through the Hughes-Winget increment (isotropic
  materials).
- Materials: ccf3d fibre-layer damage (torch port and C++ port of the VUMAT routine), J2 perfect
  plasticity, isotropic and orthotropic elasticity.
- Element deletion when a point's deletion flag (SDV 31) is 0, as Abaqus/Explicit does with C3D8 and
  a VUMAT, and when a point inverts (`det J <= jdel det J0`, an addition not in the Abaqus model).
- Energies ALLWK, ALLIE, ALLPD, ALLVD, ALLKE, ALLSE.
- Two implementations of the increment: `crashproof/solver.py` (vectorised torch, the reference) and
  `csrc/fex_core.h` (one C++ source compiled for CPU/OpenMP and CUDA: three kernels per increment,
  one thread per element, deterministic node gather, many increments per host call), wrapped by
  `crashproof/fused.py`. Several coupons can be run as one system of disjoint meshes
  (`crashproof/batch.py`).

## Verification summary

| Check | Result |
|---|---|
| ccf3d torch port vs the gfortran VUMAT routine, 28 paths | stress within 5.3e-16 |
| ccf3d C++ port vs the gfortran VUMAT routine, 28 paths | bit-identical |
| Fused increment vs torch solver, CPU and GPU | displacement 1e-15, stress 1e-14 |
| Mass scaling vs Abaqus mass-scaling factors | added mass equal to Abaqus (+319.40 % coupon, +658.83 % block) |
| Single element, ccf3d simple shear to `d6 = 0.999`, vs Abaqus/Explicit | end force within 2e-5 |
| Single element, nylon J2 simple shear, vs Abaqus/Explicit | shear force within 2e-4 |
| Block of 256 elements (nylon J2 and orthotropic) vs Abaqus/Explicit | force within 0.14 % through yield |
| Notched strip, 4608 elements, vs Abaqus/Explicit | peak force 383.0 vs 381.0 N (+0.53 %); post-peak mean force 189.0 (fused), 189.6 (torch) vs 189.3 N |

Full coupons with the Abaqus mass-scaling factors and the deletion of inverted elements, fused CUDA
solver on an A100 80GB (f_UNC on a MIG slice of one seventh) against Abaqus/Explicit on 8 threads:

| Coupon | Abaqus/Explicit | crashproof (A100) | Peak force | Plateau | Stiffness | ALLPD |
|---|---|---|---|---|---|---|
| f_UNC | 23,174 s | 1594 s (MIG slice) | +0.98 % | +4.6 % | -0.03 % | +13 % |
| f_OHC | 20,406 s | 856 s | -0.50 % | -0.54 % | -0.01 % | +2.7 % |
| f_NC | 29,429 s | 919 s | +0.30 % | +1.71 % | -0.01 % | +9.0 % |

f_UNC follows a different path from Abaqus after the peak (end force within 0.4 %). Speed on p_OHC_U
(45,780 elements, before damage): 0.96 ms per increment; in batches of 16 coupons, 0.74 ms per
increment per coupon.

General explicit solver, time histories against OpenRadioss latest-20260615 reruns (largest
difference over the history relative to the largest OpenRadioss value) and Abaqus/Explicit:

| Check | Result |
|---|---|
| 4-node shells `Ishell` 1/4, 24, 12; triangles; single elements and plates | 1e-7 to 2e-4 (QBAT plastic up to 4e-3) |
| QEPH square tube, 384 shells, 10 mm crush | internal energy 2.0e-5; peak force 89,260.5 vs 89,258.3 N |
| One-point hexahedron, QA cantilever H101; Abaqus C3D8R single element | 3e-4; 2e-4 |
| Solid-shell vs Abaqus SC8R; cohesive vs Abaqus COH3D8 and OpenRadioss LAW117 | 3e-4 to 1e-2; 5e-8 to 3e-7 |
| Beams, springs, ties | 4e-7 to 5e-6, 1e-7 to 2.4e-5, 1e-6 to 5e-5 |
| Materials: Johnson-Cook, PLAS_TAB + FAIL, Hill, Tsai-Wu plies, foam | 1e-7 to 6e-3; Yld2000-2d +1.1 to +1.8 % |
| Rigid bodies, rigid walls, RBE2/RBE3 | 2e-4 to 4e-4, 1e-7, 1e-4 (energy up to 4e-3) |
| QA decks box1_42 (140 shells, rigid impactor, wall), CRA2AV4 (768 shells, TYPE7, walls) | 1e-5 to 1e-4; internal energy 8.6e-4 |
| QA deck AMS/boxbeam without AMS (897 shells, TYPE7) | internal energy within 0.2 % up to 0.4 ms |
| Restart, torch and compiled | bit for bit |

The shell drilling stiffness (`Idrill = 1`) is modelled on QEPH shells with the published formulation of
Zhu and Zacharia (1996). Not reproduced: the HSEPH stabilisation factors, which the OpenRadioss
manuals do not give.

## Installation

Requirements: Python 3, numpy, torch (2.4 tested), and for the fused solver a C++17 compiler, ninja
and, for CUDA, nvcc. There is no installer: put the repository root on `PYTHONPATH`. The fused
extensions are compiled on first use and cached in `~/.cache/crashproof_build` (`FEX_BUILD_DIR`), or beforehand
with `python -m crashproof.ext_build --all` (`--cpu`, `--cuda`, or module names); the CUDA
build targets compute capability 8.0 (A100).

## Usage

General solver, from an OpenRadioss deck (`BOX_0001.rad` next to it) to a run folder:

```python
from crashproof.explicit.from_radioss import model_from_radioss, solver_from_radioss
from crashproof.explicit.agent_output import AgentOutput

model = model_from_radioss('BOX_0000.rad')
solver = solver_from_radioss(model, device='cuda')
summary = AgentOutput(solver, 'runs/box', hist_dt=0.01, fields_dt=0.5).run()
```

Coupon solver:

```python
import numpy as np
from crashproof.build import model_from_deck
from crashproof.fused import FusedSolver
from crashproof.materials.ccf3d_mat import CCF3D

m = model_from_deck('coupon.inp', user_factory=lambda md: CCF3D(md))
s = FusedSolver(m, device='cuda')          # or crashproof.solver.Solver(m) for the torch reference
for t in np.linspace(0., m.T, 101)[1:]:
    s.advance_to(t)
    h = s.history()                         # time, RF_<group>, U_<group>, ALLWK, ALLIE, ...
```

`verif/run_coupon.py` is the complete driver used for the coupons (history and field output,
Abaqus mass-scaling factors, batches).

## Repository layout

- `crashproof/`, coupon solver: deck reader (`deck.py`), model builder (`build.py`), batching (`batch.py`), hexahedron
  kernels (`hex8.py`), torch solver (`solver.py`), fused solver (`fused.py`).
- `crashproof/materials/`: material updates vectorised over points (`basic.py`, `ccf3d.py`,
  `ccf3d_mat.py`).
- `csrc/`: the compiled code: the coupon increment (`fex_core.h`), the blocks, contact, rigid bodies and
  ties of the general solver, the CPU and CUDA bindings, the C++ ccf3d (`ccf3d.cuh`) and its
  standalone tests (`test/`).
- `crashproof/radioss.py`, `crashproof/abaqus.py`, `crashproof/explicit/`: the deck readers and the general explicit
  solver (model, solver, element blocks, materials, constraints, contact, mass scaling, controls,
  output, deck builder).
- `tests/`: pytest tests (CPU).
- `verif/`: verification and benchmark scripts against Abaqus, and in `verif/crash/` against
  OpenRadioss (results are kept outside the repository).
- `notebooks/`: worked examples with stored outputs (inputs and references in `notebooks/data`).
- `tools/doc_audit.py`: audit of the docstrings and comments, applied by `tests/test_doc_levels.py`.
- `doc/`: Sphinx documentation.

## Documentation

The documentation has four levels:

1. functional: the docstrings (numpydoc) and comments, and this README;
2. theory: the `Notes` and `References` sections of the docstrings (C++: the `Notes:` and
   `References:` comment blocks), with the equations in the notation of the code and the sources;
3. theory in a larger context: the Sphinx pages in `doc/source/` (user guide, theory, analyses and
   solvers, verification), built with `make -C doc html` (requirements in `requirements_doc.txt`);
4. worked examples: Jupyter notebooks in `notebooks/` with stored outputs, short examples (`ex_*`) and
   tutorials (`tut_*`), rendered under "Worked examples" in the Sphinx site.

## Development environment

- hpc12: run Python with `~/bin/pyfex` (conda env `fex`, torch 2.4.0 CPU, g++ 12, ninja); the login
  node has one core and no GPU, so tests and small runs only:
  `~/bin/pyfex -m pytest -q tests`.
- DelftBlue: a virtual environment on `/scratch` with torch 2.4.0 for CUDA 12.1 and ninja; GPU runs
  on the `gpu-a100` partition (full A100 80GB) or `gpu-a100-small` (MIG slices, 4 h limit, short
  queue). The login node has no GPU: with `TORCH_CUDA_ARCH_LIST=8.0` (set by default in
  `crashproof/fused.py`) the CUDA module built there is reused on the A100 nodes.

## License

3-clause BSD, see `LICENSE`. A few input decks from the OpenRadioss QA suite keep their own
license (CC BY-NC 4.0); `THIRD_PARTY.md` lists them, with a note on trademarks.

## Acknowledgements

The development and verification of this solver are part of the project "GPU explicit finite elements
and graph-transformer surrogates for the compressive failure of 3D-printed continuous-fibre composites"
(project number EINF-21871) of the research programme Computing Time on National Computer Facilities,
which is (partly) financed by the Dutch Research Council (NWO). This work used the Dutch national
e-infrastructure with the support of the SURF Cooperative using grant no. EINF-21871.

Publications that use results computed on Snellius under this grant must include both sentences: the
SURF sentence is the wording required in the grant letter; the NWO sentence follows NWO's standard
formula.
