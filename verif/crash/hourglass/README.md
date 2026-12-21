# Hourglass energy of the stacked-shell impact demonstrator (2026-12)

Model: `verif/crash/cohesive_contact/impact_demo.py` ([0/90]s as three Shell4 layers 0 | 90 90 | 0 of
PlyDamage plies, two cohesive interfaces with automatic layer contact, 9 J impactor). With the demo's former
sections (`npt` 1, 2, 1: the 1 mm outer plies have ONE point through the thickness) ALLHG/ALLIE was
21 % at 2.6 ms and 34 % at 10 ms (h 1.6, `../ply_blowup/results/p10_default.*`). Since 2026-12-21 the demo uses two Gauss points per ply
by default (`sections=onepoint` for the former ones).

Tools: `hg_probe.py` (demo + crash recipe `set_dt_delete(ratio=0.1)`; splits the hourglass work of each
ply per element into membrane / out-of-plane elastic and viscous and the viscous rotational part, and into
intact / partly / fully damaged / deleted elements; element maps), `plot_hg.py` (figure).
Results: `results/*.json` (one per run, 2.6 ms), `results/hg_study.png`.

## Where the hourglass energy goes (2.6 ms)
- **Cause 1, all meshes: the 1-point outer plies.** A section with all points on the mid-surface has
  M = 0: the curvature modes of the nodal rotations have no stiffness, the transverse shear holds only the
  element-mean rotation, and Shell4's rotational hourglass control is viscous only. The cohesive arms
  (`offset='filtered'`) turn with the linear part of these rotations and load them with moments. The
  viscous rotational hourglass of the two outer plies is 63 % (h 1.6), 76 % (h 2), 68 % (h 2.667) of
  ALLHG. The ALLHG of the outer plies is in intact elements (bottom ply 93 %, top ply 91 % at h 2.667;
  at h 1.6 the top ply 52 %, see cause 2), spread over the delaminated zone (50 % of a ply's ALLHG in
  ~250 of 900 elements, h 2.667), not in a few crushed elements.
- **Cause 2, h 1.6 only (top-ply crushing under the impactor, 2.0-2.6 ms): virgin hourglass stiffness
  of damaged elements.** Between 2.0 and 2.3 ms the top ply gains 580 mJ of ALLHG, 390 mJ of it elastic
  membrane hourglass of fully damaged elements (d_mc = 1, fibres intact): the hourglass stiffness
  `hm E t / 8` uses the undamaged section modulus (A11 = 136 GPa) also across the fibres, where the ply has
  lost its stiffness, so the hourglass mode carries the crushing. Part of it is given back by 2.6 ms
  (top-ply elastic membrane hourglass 524 -> 290 mJ) and ends in the rotational mechanism (297 -> 645 mJ).
- Out-of-plane (z) hourglass: < 10 % of ALLHG. Deleted elements: none with `set_dt_delete(0.1)` by 2.6 ms
  at any mesh; a deleted element keeps its hourglass energy in ALLHG/ALLIE and gives no force
  (`tests/test_shell4.py::test_hourglass_energy_kept_after_deletion`).

## Candidate causes, one at a time (h 2.667 unless noted; v = impactor velocity at 2.6 ms)
| run | ALLHG/ALLIE | ALLHG | rot. visc. outer plies | F_peak (N) | v (mm/s) | released (mm2) | ply ALLDMD 0/90/0 (mJ) | balance |
|---|---|---|---|---|---|---|---|---|
| h 1.6, npt 1,2,1 (demo) | 21.4 % | 1529 | 959 | 5839 | +1139 | 2642 / 1672 | 63 / 237 / 1314 | +0.45 % |
| h 2, npt 1,2,1 | 12.2 % | 712 | 539 | 5906 | +1743 | 2404 / 596 | 72 / 295 / 182 | +0.27 % |
| npt 1,2,1 (demo) | 14.8 % | 893 | 611 | 5763 | +1644 | 2517 / 519 | 74 / 329 / 172 | +0.02 % |
| npt 2,2,2 | 3.9 % | 242 | 92 | 5522 | +1598 | 2695 / 633 | 70 / 320 / 623 | +0.13 % |
| npt 3,2,3 | 3.1 % | 177 | 62 | 5435 | +1754 | 2517 / 519 | 69 / 269 / 545 | +0.10 % |
| npt 3,3,3 | 3.6 % | 228 | 84 | 5511 | +1581 | 2496 / 548 | 86 / 1033 / 576 | +0.15 % |
| npt 2,2,2 Gauss | 3.3 % | 194 | 70 | 5768 | +1712 | 2624 / 683 | 77 / 321 / 679 | +0.11 % |
| hm 0.001 | 12.5 % | 731 | 557 | 5861 | +1680 | 2261 / 505 | 78 / 300 / 193 | +0.30 % |
| hf 0.001 | 14.1 % | 825 | 603 | 5732 | +1693 | 2212 / 484 | 66 / 343 / 191 | +0.30 % |
| hf 0.05 | 15.8 % | 916 | 512 | 5708 | +1722 | 2382 / 420 | 60 / 369 / 177 | +0.27 % |
| hr 0.001 | 7.4 % | 441 | 117 | 5707 | +1593 | 2503 / 725 | 81 / 369 / 269 | +0.21 % |
| ShellQEPH | 1.4 % | 58 | - | 7682 | +2174 | 7 / 135 | 53 / 218 / 124 | -0.02 % |
| set_hg_damaged | 32.0 % | 2562 | 1026 | 5774 | +470 | 2489 / 1380 | 77 / 396 / 1079 | +0.57 % |
| Gauss 2,2,2 + set_hg_damaged | 17.5 % | 1446 | 403 | 5631 | +590 | 2532 / 946 | 85 / 335 / 2044 | +0.23 % |

F_peak is the largest wall force at the records (every 50 increments). Sensitivity of the hourglass
coefficients: hm and hf hardly matter; hr 0.001 halves ALLHG but leaves the mechanism (energy moves to the
membrane and out-of-plane viscous parts). `set_hg_damaged` (elastic membrane hourglass forces scaled by
C11/C11_0, C22/C22_0 of the damaged section; commit 5bc9a55, reverted in 0c91cf6, rerun the two rows
at 5bc9a55 with `--hgdmg`) makes it worse: crushed top-ply elements collapse in the hourglass modes. ShellQEPH (1 point in the outer plies too) has little ALLHG but a
different response (released 7 / 135 mm2, faster rebound); not a like-for-like remedy. Two or more points per
ply remove cause 1 (3-4 %). The ply dissipation depends on the points: with one point the bending stresses at
the ply surfaces are not sampled (top ply 172 -> 545-679 mJ at h 2.667).

## Recommendation for stacked-shell crash decks
Give every shell layer at least two points through the thickness; preferred: two Gauss points per ply,
`LayeredSection([Ply(t, angle, mat, npt=2)], rule='gauss')` (exact elastic bending of the ply, the
cheapest choice), with the rest of the crash recipe unchanged (defaults + `set_dt_delete(ratio=0.1)`).
Shell4 warns at setup for a section without bending stiffness. Keep the undamaged hourglass stiffness.

10 ms demo, h 1.6, Gauss 2,2,2, the demo's default sections since 2026-12-21 (`impact_demo.py 1.6 10e-3 cpu
default _ct_gauss2 1`, like the D191 run otherwise: layer contact, no dt option;
`../cohesive_contact/results/impact_h1.6_cpu_ct_gauss2.*`); D191 run: `sections=onepoint`, results
`impact_h1.6_cpu_ct_onepoint.*` (named `_ct_drill0` before); midpoint 3,2,3: `npt=3,2,3 rule=midpoint`,
`impact_h1.6_cpu_npt323.*`. `hg_probe.py` keeps the 1-point sections as its default (`--npt 1,2,1`, midpoint):

| | npt 1,2,1 (D191, `_ct_onepoint`) | Gauss 2,2,2 (default) | midpoint 3,2,3 |
|---|---|---|---|
| ALLHG / ALLIE at the stop | 2141 / 6957 mJ = 31 % (p10 run at 4.5 ms; 34 % at 10 ms) | 86 / 4087 mJ = 2.1 % | 38 / 3545 mJ = 1.1 % |
| balance (with ALLCT) | within +0.51 % | +0.09 % | +0.07 % |
| impactor v = 0 / free | 1.86 / 4.50 ms | 1.70 / 3.54 ms | 1.75 / 3.59 ms |
| rebound speed | +1363 mm/s (21 % of 9 J) | +2210 mm/s (54 % of 9 J) | +2333 mm/s (60 %) |
| released area itf 0 / 1 | 2657 / 1779 mm2 | 2734 / 1065 mm2 | 2652 / 712 mm2 |
| ALLDMD plies / interfaces | 1621 / 1925 + 979 mJ | 914 / 2488 + 589 mJ | 673 / 2420 + 420 mJ |
| impactor force peak (sampled) | - | 5647 N | 5561 N |
| increments, wall time (4 cores) | 61,400, 6.3 h | 44,400, 4.3 h | 45,100, 5.1 h |

The two sections with bending stiffness agree on ALLHG, rebound and the interface 0 delamination; the
interface 1 delamination and the ply damage depend on the points (1065 vs 712 mm2, 914 vs 673 mJ).
The 2.4 J that the 1-point plies dissipated in the viscous rotational hourglass now goes back to the
impactor: the response is more elastic. No test or reference decides the rebound; the result with the
hourglass share below 5 % is the one to trust by the usual criterion.
