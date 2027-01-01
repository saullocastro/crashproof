# Drop test of a fuselage section of a Flying-V with seats

A section of the fuselage (170 000 shells `S4` and `S3`, Johnson-Cook, ties surface to surface, general contact with friction) falls at 7.925 m/s on a flat
ground. 30 seats of 100 kg stand on it: point masses on connectors of 370 N/mm, on distributing couplings to the seat rails. Step 0.15 s. Units mm, kg, s, mN (stress kPa, energy
microjoule). The decks are not in this repository. The design is that of the dataset [10.5281/zenodo.18183555](https://doi.org/10.5281/zenodo.18183555) (CC BY 4.0).

| file | content |
|---|---|
| `run_drop.py` | the run: histories of the deck under their names in `curves.json`, status lines, restart |
| `read_odb.py` | the same form from an `.odb` (`abaqus python`) |
| `compare.py` | both side by side; `--sta` compares the energies with a status file |

    export PYTHONPATH=/path/to/crashproof
    python -m crashproof.ext_build --all
    python verif/crash/flying_v/run_drop.py DECK.inp OUT --threads 8               # the same command again continues after a stop
    python verif/crash/flying_v/run_drop.py DECK.inp OUT --device cuda
    python verif/crash/flying_v/run_drop.py DECK.inp OUT --threads 8 --until 0.02  # a part of it
    python verif/crash/flying_v/run_drop.py DECK.inp PROFILE --profile 40          # times of the parts of an increment
    abaqus python verif/crash/flying_v/read_odb.py JOB.odb abaqus.json
    python verif/crash/flying_v/compare.py OUT/curves.json abaqus.json
    python verif/crash/flying_v/compare.py OUT/curves.json --sta JOB.sta

`--tie-mass` and `--coupling-mass` (both 1 by default) repeat mass that Abaqus/Explicit adds at the main nodes of ties and at the nodes of several couplings
(`model_from_abaqus`, `tie_added_mass` and `coupling_added_mass`); with 0 the model keeps its own mass. A file of `*OUTPUT, HISTORY` requests gives the names: node sets of
one node (`A3`, `V3`, `U3`), `CFT1` to `CFT3` of a surface, energies of the model and of element sets.

What differs in the books: Abaqus has the viscous part of the contact in `ALLVD`, crashproof in `ALLCT`, so compare the sum. `ALLAE` is zero here, because the element for `S4` has no
hourglass control. Abaqus does not count the mass that it adds at ties in `ALLKE`; crashproof does.

Times, CPU with 8 threads on a shared node, first 150 increments of 1.27e-6 s: 267 ms per increment, of which couplings 190 (30 `RBE3` in Python), shells 41, contact 8, ties 3, time step 2, the rest 23.
`--device-time` and `--graph` keep the increment on the device and refuse a deck with a part that needs the host: at present every deck with general contact, whose stiffness follows the increment.

These times are from before the couplings were compiled (`fused_rbe3`). The whole step has 118 000 increments: about 9 hours at that speed. Set-up 2 to 4 minutes, most of it in the contact. Abaqus/Explicit takes 80 ms for increments of 1.40e-6 s with 8 threads. Not run on CUDA yet.
