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

## Demo with all defaults after the fix (efa0cc8), from t = 0
- `impact_demo.py 1.6 10e-3 cpu default _ct_onepoint 1 sections=onepoint` (layer contact, default dt, no dt
  option, the demo's former sections with 1-point outer plies; results `impact_h1.6_cpu_ct_onepoint.*`, named
  `_ct_drill0` before 2026-12-21; all runs and probes of this folder use these sections): no blow-up;
  impactor v = 0 at 1.86 ms, stops free at 4.50 ms with +1363 mm/s (1857 mJ, 21 % of 9 J); balance with ALLCT
  within +0.51 % (end +0.44 %); released 2657 / 1779 mm2; ALLDMD ply 1621, interfaces 1925 / 979 mJ; contact
  residual -1.0 / -26.6 mJ; 61,400 increments, 6.3 h on 4 CPU cores.
- `probe.py` to 10 ms without the stop criterion (`results/p10_default.*`): no blow-up, balance -0.12 % at 10 ms,
  130,224 increments; ALLHG 2446 mJ.
- The old run with `dt_damaged` and the old drilling (`impact_h1.6_cpu_ct_dtdam.*`) rebounded at +771 mm/s
  with ALLDMD ply 1944 mJ, released 2747 / 2138 mm2; probably part of the energy the old
  drilling created in crushed elements went into ply damage (not measured). No reference decides between the two.

## Hourglass energy (2026-12, `verif/crash/hourglass`)
The ALLHG of these runs (21 % of ALLIE at 2.6 ms, 34 % at 10 ms) is the viscous rotational hourglass of the
1-point outer plies (no bending stiffness), plus, at h 1.6, the elastic membrane hourglass of crushed top-ply
elements. With two Gauss points per ply, the demo's default sections since 2026-12-21
(`impact_demo.py 1.6 10e-3 cpu default _ct_gauss2 1`), ALLHG/ALLIE is 2.1 % and the impactor rebounds at
+2210 mm/s (released 2734 / 1065 mm2, ply ALLDMD 914 mJ, 4.3 h; `../cohesive_contact/results/impact_h1.6_cpu_ct_gauss2.*`).
