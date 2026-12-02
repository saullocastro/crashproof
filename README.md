# fextorch

Explicit finite element dynamics of meshes of 8-node hexahedra, in fp64 on CPU or CUDA, written to
reproduce Abaqus/Explicit analyses of 3D-printed continuous-fibre composite coupons with the ccf3d
VUMAT (progressive compressive failure). It reads the Abaqus deck of a coupon and runs the same model;
on one A100 GPU a coupon takes minutes instead of hours.

The package name is provisional. Units are those of the decks: mm, N, s, tonne/mm^3, MPa.

## Features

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
- Two implementations of the increment: `fextorch/solver.py` (vectorised torch, the reference) and
  `csrc/fex_core.h` (one C++ source compiled for CPU/OpenMP and CUDA: three kernels per increment,
  one thread per element, deterministic node gather, many increments per host call), wrapped by
  `fextorch/fused.py`. Several coupons can be run as one system of disjoint meshes
  (`fextorch/batch.py`).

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
| Notched strip, 4608 elements, vs Abaqus/Explicit | peak force 383.0 vs 381.0 N (+0.53 %) |

Full coupons with the Abaqus mass-scaling factors, fused CUDA solver on one A100 80GB against
Abaqus/Explicit on 8 threads:

| Coupon | Abaqus/Explicit | fextorch (A100) | Peak force | Plateau | Stiffness |
|---|---|---|---|---|---|
| f_UNC | 23,174 s | 483 s | +0.17 % | +4.6 % | |
| f_OHC | 20,406 s | 851 s | -0.50 % | -0.54 % | -0.01 % |
| f_NC | 29,429 s | 912 s | +0.30 % | +1.71 % | -0.01 % |

f_UNC follows a different path from Abaqus after the peak. Speed on p_OHC_U (45,780
elements, before damage): 0.96 ms per increment; in batches of 16 coupons, 0.74 ms per increment per
coupon.

## Installation

Requirements: Python 3, numpy, torch (2.4 tested), and for the fused solver a C++17 compiler, ninja
and, for CUDA, nvcc. There is no installer: put the repository root on `PYTHONPATH`. The fused
extensions are compiled on first use and cached in `~/.cache/fex_build` (`FEX_BUILD_DIR`); the CUDA
build targets compute capability 8.0 (A100).

## Usage

```python
import numpy as np
from fextorch.build import model_from_deck
from fextorch.fused import FusedSolver
from fextorch.materials.ccf3d_mat import CCF3D

m = model_from_deck('coupon.inp', user_factory=lambda md: CCF3D(md))
s = FusedSolver(m, device='cuda')          # or fextorch.solver.Solver(m) for the torch reference
for t in np.linspace(0., m.T, 101)[1:]:
    s.advance_to(t)
    h = s.history()                         # time, RF_<group>, U_<group>, ALLWK, ALLIE, ...
```

`verif/run_coupon.py` is the complete driver used for the coupons (history and field output,
Abaqus mass-scaling factors, batches).

## Repository layout

- `fextorch/`: deck reader (`deck.py`), model builder (`build.py`), batching (`batch.py`), hexahedron
  kernels (`hex8.py`), torch solver (`solver.py`), fused solver (`fused.py`).
- `fextorch/materials/`: material updates vectorised over points (`basic.py`, `ccf3d.py`,
  `ccf3d_mat.py`).
- `csrc/`: the fused increment (`fex_core.h`), its CPU and CUDA bindings, the C++ ccf3d
  (`ccf3d.cuh`) and its standalone tests (`test/`).
- `tests/`: pytest tests (CPU).
- `verif/`: verification and benchmark scripts against Abaqus (results are kept outside the
  repository).
- `doc/`: Sphinx documentation.

## Documentation

The documentation has four levels:

1. functional: the docstrings (numpydoc) and comments, and this README;
2. theory: the `Notes` and `References` sections of the docstrings (C++: the `Notes:` and
   `References:` comment blocks), with the equations in the notation of the code and the sources;
3. theory in a larger context: the Sphinx pages in `doc/source/`, built with `make -C doc html`
   (requirements in `requirements_doc.txt`);
4. worked examples: Jupyter notebooks in `notebooks/` with stored outputs, rendered under "Worked
   examples" in the Sphinx site.

## Development environment

- hpc12: run Python with `~/bin/pyfex` (conda env `fex`, torch 2.4.0 CPU, g++ 12, ninja); the login
  node has one core and no GPU, so tests and small runs only:
  `~/bin/pyfex -m pytest -q tests`.
- DelftBlue: a virtual environment on `/scratch` with torch 2.4.0 for CUDA 12.1 and ninja; GPU runs
  on the `gpu-a100` partition (full A100 80GB) or `gpu-a100-small` (MIG slices, 4 h limit, short
  queue). The login node has no GPU: with `TORCH_CUDA_ARCH_LIST=8.0` (set by default in
  `fextorch/fused.py`) the CUDA module built there is reused on the A100 nodes.
