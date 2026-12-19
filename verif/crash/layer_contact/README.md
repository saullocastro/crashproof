# Layer contact after delamination (coupled Type7 + CohesiveContact)

Diagnosis of the +4-5 % energy balance of the impact demonstrator with layer contact
(`verif/crash/cohesive_contact/impact_demo.py ... 1`), and the cost of the reproducible sums.

- `probe.py`: demo build, balance with ALLCT, contact residual `energy - eelastic` per contact,
  released nodes inside the gap and their largest penetration at release. Logs in `logs/`:

| run (1.6 ms) | balance incl. ALLCT | contact residual itf0 / itf1 (mJ) |
|---|---|---|
| h 4, no release offset | +0.09 % | -1.6 / -52.8 |
| h 4, release offset (max p at release 0.03/0.05 mm) | -0.05 % | -1.3 / -18.3 |
| h 4, release offset, projection 'closest' | +0.04 % | +0.01 / +0.04 |
| h 2.667, no offset | +0.13 % | -14.5 / -23.2 (1.54 ms) |
| h 2, no offset | +0.12 % | -155 / -16.6 |
| h 2, release offset | +0.10 % | -1.2 / -6.3 |
| h 2, release offset, 'closest' | +0.08 % | +0.08 / -23.7 |
| h 1.6, no offset | +0.16 % | -465 / -30.3 |

  The residual is energy the contact gave back without storing it; the demo omitted ALLCT, so
  it appeared as +4-5 % (h 1.6). Cause: a pair is released where the bonded geometry (offset
  arms) puts its node, up to 0.05-0.15 mm inside the contact gap; the contact started there
  with a finite force. Fix: release offset in `Type7._release_offset`.
- `stack_impact.py`: two-layer plate hit by a sphere (exploration; the cohesive-only run with
  fast releases has a -1 % balance, 0.02 % with an unbreakable interface: pre-existing).
- `det_cost.py`, `det_cost_gpu.slurm`: cost of `set_deterministic` on CUDA (`logs/det_cost_gpu_2056942.txt`).
