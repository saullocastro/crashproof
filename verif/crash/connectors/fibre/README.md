# Trusses, integrated beams and the rate term of resultant beams

Black-box comparisons with OpenRadioss (latest-20260615) and Abaqus/Explicit 2023.

- `ordecks.py`: decks of single `/BEAM` (`TYPE3`, `TYPE18`) and `/TRUSS` elements, tip velocities imposed;
  `python ordecks.py <dir>` writes and runs them; `orread.py` reads the time histories.
- `compare.py <dir> PLA TRU RATE RAT2 USR CUR`: section forces against OpenRadioss, `results/openradioss_*.txt`.
- `points.py`: integration points against those printed by the starter.
- `abqdecks.py <file.inp>`, `compare_abq.py <inp> <hist.csv>`: `B31`, `PIPE31`, `T3D2` and a pipe cantilever,
  `results/abaqus_plas.txt` (each line: largest difference of the forces and of the moments).
- `abqrel.py`: frame with `*RELEASE` against Abaqus/Standard, adiabatic beams and truss against Abaqus/Explicit;
  `twist_error.py`: twist of an I and an L, error against the angle; `results/abaqus_release_heat_twist.txt`.
- `compare.py <dir> RELE RELP THM`: released ends (elements 1-7 `TYPE3`, 8-14 `TYPE18`; codes 000 010, 010 000, 001 000, 011 011,
  100 000, 000 111, none) and the temperature term (elements 1-6 `TYPE3`, 7-12 `TYPE18`; pairs with heating, at constant
  temperature, without the term: OpenRadioss gives the same forces), `results/openradioss_release_heat.txt`.
- `abqdecks32.py <dir>`, `compare_abq32.py <inp> <hist.csv>`: `B32`, elastic (`m32`: the column number of a bar is five motions
  x three nodes x three bars), plastic single elements (`p32`) and structures (`c32`), `results/abaqus_b32.txt`. In `LSECBZ` the
  Abaqus element buckles sideways at 1 ms; before that the moments agree to 1 % to 2 %.
- `abqaxes.py`: axes of the shear forces of `B31`: 21 elements in combined motion, both options of `shear_axes`,
  `results/abaqus_section_axes.txt`.
- `abqinertia.py`: rotary inertia of `B32` and `B31` about each axis, time step, and frequencies of cantilevers with the exact and
  the isotropic inertia, `results/abaqus_inertia.txt`.
- `beamfail.py`: `/FAIL/JOHNSON` on `TYPE3` and `TYPE18` (decks `TRI`, `D1`, `RATE`: elements in blocks of six motions, `TYPE3`,
  rectangle, rectangle with `FAILIP = 4` in `TRI` or `EPS_p_max` in `D1`, I), `results/openradioss_failure.txt`; deck `TWIST`: OpenRadioss has no
  axial strain of twist; `*SHEAR FAILURE` and `*DAMAGE INITIATION` on `B31` and `B32`, `results/abaqus_failure.txt`.
- `besh.py`: QA deck of shells, beams and trusses, internal energy 1.729e5 against 1.738e5.

Reading `results/openradioss_*.txt` (largest difference over the history / largest value):

- PLA 1-20: five sections, each in tension, bending, torsion and combined motion. The combined motion differs
  (0.4 to 0.7 in the moments): OpenRadioss adds the shear strain of twist and of transverse shear with opposite signs. With the
  sign flipped here, all combined cases agree to 1 % to 2.5 %. Torsion of rectangles (3, 7): 17 %, plastic torque.
- RATE, RAT2: `TYPE18` elements (1-9; 1-16) with a rate term do not follow the material law in OpenRadioss; the
  `TYPE3` elements agree to 1e-7 to 1.5e-3, axial force 2e-5 to 2e-4 (OpenRadioss divides the change of length by the length at the
  end of the increment, crashproof takes the logarithm), with `VP = 1` to 2 % to 8 % (13-15; 21-24), combined failure and saturation cases apart.
- TRU 4, 5 and CUR 11-16: failure. OpenRadioss fades the force over some tens of cycles, crashproof removes it at once.
