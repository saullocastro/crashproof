# Features against ways to run

Finds combinations that give wrong results without a message: every part had tests, some combinations had none (shared beams in the
device-time mode of decomposed runs, `fa1f3f8`).

- `models.py`: small assemblies (100 to 300 elements, 100 to 500 increments, fixed seeds). A row is one level of each factor (shell,
  its material, solid, its material, line element, joint, tie, contact, load, wall, damping, deletion, sensor, time step, output). The
  parts share nodes, so the features act on common forces, masses, time steps and rotations.
- `inventory.py`: the classes that the code defines and the level that holds each of them; what the code refuses and why; writes
  `doc/source/what_runs.rst`.
- `matrix.py`: the pairwise covering design (`cover`), the runs (`run`, `singles`, `free`), the smallest rows that still differ
  (`shrink`) and the summary (`report`).
- `ways.py`: one row in all ways: torch and compiled, default and device-time mode, recorded increment (on a GPU: CUDA graphs), batches
  with a common and with own increments, 2 and 3 processes, restart half way.
- `guard.py`: one row, or all, with a recorded increment that is recorded again during the run and compared (on the CPU): reads by the host,
  stale numbers and tensors, other operations, single precision. A tensor or number that is stale shows here, also where the result hides it.
- `rows.json`: all rows. Every pair of levels occurs together in every way that runs both of them. `rows_test.json`: the rows of
  `tests/test_matrix.py`.
- `refused_pairs.json`: pairs that the solver refuses in every way, with the reason (`pairs`).
- `gpu_matrix.slurm`: the set on a GPU.

A result is `bit` (equal bit for bit), `round` (below 1e-8), `chaos` (larger, but a torch run with coordinates disturbed by 1e-14 to
1e-12 differs as much: growth of round-off, or a switch that round-off decides), `refused` (with the reason), `DIFF` or `ERROR`
(also a refusal after the first increment). A row with selective mass scaling is also `DIFF` when its energy balance
is wrong by more than 10 % (`BALANCE` in `ways.py`, with the two exceptions). With `--sens` each level of each row is left out once; a level that changes nothing tests
nothing. In a batch each design has its own disturbed runs:
what round-off does to one says nothing about the other. One source of `chaos` with the contacts `increment` and `increment-apart` is a node over the ridge between two segments: both are at the same distance,
round-off selects one, and the stiffness of the pair follows the highest frequency of all nodes of that face, also of those without weight.

`free` rows have no supports and constant forces. Central differences then satisfy closed forms to round-off, whatever is inside: the
momentum at the half step is `P0 + F t`, the first moment of the masses moves by `P0 t + F t^2 / 2`, the external work is `F u`.
They show an error that all ways have in common. With a tie or an RBE3 the masses are those that the constraint has moved to the
main nodes, with an RBE2 all of them at its independent node. With selective mass scaling the row solves to round-off, because the residual
of the solve is a resultant, and the work of the growing added mass is taken from `ALLWK`. The row with gravity compares the momentum with the weight of all masses that the solver holds, less those of the elements left
out.

What the reader of Abaqus decks attaches is made by hand as the reader does it: `gravity` (a load of elements), `tie-chain` and
`tie-twice` (`group_ties`: a patch tied to a tied patch, and to a second surface as well), `tie-penalty` (the same springs alone), `general`
(one contact of all shells that leaves the tied pairs out), `edges` (the same with an `EdgeContact` of all edges), `increment` (as `edges`, with the stiffness that follows the increment and a tie pinned at the face of its main shell), `increment-apart` (the same without a `partner`: nodes and borders share the capacity each among themselves) and `sets` (energies of element sets).

A hand-over (`handover.state_from_solver`) is not a way of the matrix: `tests/test_matrix.py` checks what it refuses. After a restart
the outputs (sections, strength, histories) start again and are not compared.

    python matrix.py pairs --out DIR; python matrix.py cover --out DIR; python matrix.py run --out DIR --jobs 30
    python matrix.py pick --out DIR; python matrix.py shrink --out DIR

For a new level, make `refused_pairs.json` again and keep the rows that exist: `--rows FILE` adds only the rows for the missing pairs, at the end
of the file (here DIR holds the new `refused_pairs.json`, NEW the added rows):

    python matrix.py pairs --out DIR; python matrix.py cover --out DIR --rows rows.json
    python matrix.py run --out DIR --rows NEW; python matrix.py pick --out DIR --rows rows_test.json; python inventory.py table
