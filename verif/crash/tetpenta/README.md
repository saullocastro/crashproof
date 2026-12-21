# Tetrahedra and wedges (`crashproof.explicit.tetpenta`)

Verification of `Tet4`, `Tet10M` and `Penta6` (units mm, t, s, N, MPa).

| script | what | where it runs |
|---|---|---|
| `tests/test_tetpenta.py` | gradients = volume derivatives, patch test on distorted meshes (Jaumann and corotational), large rigid rotation, zero-energy modes (only the 6 rigid ones), positive masses, time-step bound <= exact, energy in free vibration, Tet4 nodal pressure, erosion, external faces, degenerated bricks, failure with 4 points | pytest |
| `tests/test_from_radioss_tetpenta.py` | `/TETRA4`, `/TETRA10`, `/PENTA6`, degenerated `/BRICK`, unsupported flags | pytest |
| `abaqus_tetpenta.py write/compare` + `run_abaqus.sub` | single elements (stretch + shear, elastic and J2) and cantilevers (Abaqus/Explicit and Standard) against C3D4, C3D10M, C3D6 | Abaqus 2023, queue guest, 1 core |
| `abaqus_tetpenta.py convergence` | static tip deflection vs Timoshenko, n = 1, 2, 4, 8 elements through the depth | PBS |
| `or_tetpenta.py write/compare` + `run_or.sub` | cantilever with `/TETRA4` (`Itetra4` 1000 and 3) and `/TETRA10` in OpenRadioss and in crashproof (`run_rad.py`) | PBS, 1 core |
| `impact.py` | rigid steel ball (R 8 mm, 10 m/s) on an aluminium block meshed with each element, elastic and J2: energy balance, rebound, penetration, contact duration vs Hertz | PBS |

## The `/TETRA10` card (found by probing OpenRadioss, not from its source)

The keyword configuration file (`hm_cfg/radioss2025/ELEM/tetra10.cfg`, public) gives two lines:
the element identifier alone on the first, the ten node identifiers in 10-character fields on
the second. A card with eleven fields on one line gives "node 0" errors; seven plus four fields
are accepted but read as a degenerated four-node tetrahedron.

The order of the six mid-edge nodes was found in two steps (decks in
`~/work/runs_cp_tetpenta/or_probe`, scripts `perm*.py`):

1. Starter: one element per permutation of the six mid-edge nodes (720) of a unit
   tetrahedron with straight edges; the starter's sub-volume check ("BADLY SHAPED
   10-NODE TETRA ELEMENT") passes 89 of them.
2. Engine: for those 89, the quadratic velocity field `v_i = a_i x_i^2` (a = 10, 7, 4) is
   imposed on all nodes for 2e-6 s; only the right order reproduces the exact internal
   energy of the quadratic field. Ratio to the exact value: 0.992 for the identity order, the
   next best 1.13.

Result: corners 1-4, then the mid-edge nodes of the edges 1-2, 2-3, 3-1, 1-4, 2-4, 3-4: the
Abaqus C3D10 order. Missing (zero) nodes give a degenerated element in OpenRadioss; the reader
raises for them.

## Other findings

* OpenRadioss `/PENTA6` is only the thick shell (`Isolid 15`, `/PROP/TSHELL`); solid wedges
  are degenerated `/BRICK`. The reader runs `/PENTA6` + TSHELL as `Penta6` with an issue.
* Abaqus/Explicit runs C3D6 as C3D6R (one point, hourglass control); Abaqus/Standard C3D6 is
  fully integrated. `Penta6` uses six points + mean dilatation (the two-point axis rule has a
  spurious axial torsion mode).
* `Tet10M` is the composite tetrahedron of Thoutireddy et al. (2002), not C3D10M.

## Results

See `summary_*.txt` copied here after the runs and the verification table in
`doc/source/explicit_verification.rst`.
