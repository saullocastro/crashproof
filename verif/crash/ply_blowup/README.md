# PlyDamage blow-up of the impact demonstrator with layer contact (2026-12)

Model: `verif/crash/cohesive_contact/impact_demo.py` (h 1.6, Type7 layer contact, default dt), which went to NaN
at 2.065 ms (ply dissipation 1.5e3 -> 1e5 mJ). Tools: `probe.py` (restarts, per-increment top elements,
full state of watched elements), `plot_elem.py`.

## Cause
- Only h 1.6 blows up (h 4, 2.667, 2 run to 4 ms: `results/h*_drillcur.json`). Reproduced bitwise
  from t = 0 (`results/h16_drillcur.csv`, NaN at 2.0826 ms). From 1.93 ms the top ply sets the dt (7.9e-8 ->
  3.3e-9 s just before the event).
- First element: top ply (block 2) element 1315, d_mc = 1, d_mt = 0.77 (no transverse and no shear stiffness,
  fibres intact), flattened across the fibres: 1.62 x 0.19 mm at 2.060 ms, A 2.56 -> 0.003 mm2, inverted at
  2.06467 ms (`results/elem1315_drillcur.png`, `.csv`).
- Its drilling energy (the Abaqus-type penalty, `drilling=1.`) fell from -0.5 to -60 mJ by the inversion and to
  -230 mJ after it; membrane + bending energy stayed at +7 mJ, hourglass +0.6 mJ. The penalty was updated in
  rate form with k on the current area: k falls ~1000x and the spring gives back k0/k1 times what it stored.
  Element fault (drilling penalty), not a stability limit (the undamaged dt on the current geometry is
  conservative: damaged ratio r = 0.68-0.95) and not a material fault (d never decreases; stresses bounded until
  the inversion). Its nodes are on released cohesive pairs (D = 1 before 2.060 ms) and carry no contact force
  from 2.060 ms to the inversion.
- Fix: `Shell4.drill_geometry = 'initial'` (k on A0, t0), default since efa0cc8; test
  `test_drilling_closed_cycle_with_crushing`.

## Remedies from the 1.9 ms restart (written with the old drilling), to 2.6 ms

| run | drilling k | options | passes 2.065 ms | increments 1.9-2.6 ms | deleted | ALLDMD (mJ) | balance |
|---|---|---|---|---|---|---|---|
| r_dinit | initial | none | yes | 15,497 | 0 | 4953 | +0.51 % |
| r_dtdam | current | dt_damaged | yes | 14,940 | 0 | 5013 | +0.44 % |
| r_dtdel | current | set_dt_delete(ratio=0.1) | yes | 17,878 | 5 (top ply) | 4918 | +0.44 % |
| r_doff | none | drilling = 0 | yes | 10,516 | 0 | 4846 | +0.30 % (ALLHG 2377) |
