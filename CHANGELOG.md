# Changelog

Changes that matter to users of crashproof. The form follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). There is no numbered release yet; the first one will
take the section "Unreleased".

## [Unreleased]

### Contact stiffness and deletion of shells in Abaqus decks

- **New pairs of the general contact of Abaqus decks begin with their shared stiffness**, as in Abaqus/Explicit 2021 (`first_touch='shared'` of `Type25` and `EdgeContact`). They began with that of a pair alone, 2.6 times too much for two plates that fall flat on each other.
  Averaged over the place of the touch in the increment, overlapping plates leave with -21 and -713 mm/s, in Abaqus -25 and -715, before -76 and -793. **Results of all Abaqus decks with general contact change.** The look at the new pairs takes 7 % of an increment in a model of 20 000 shells with 12 800 free borders (CPU).
- **The contact stiffness of Abaqus decks follows `*BULK VISCOSITY`** (`viscous_penalty=True`). It was that of the default 0.06, 12.7 % too stiff for shells that set the increment in decks with 0. **Results of Abaqus decks with another linear bulk viscosity than 0.06 change.**
- **Shells of Abaqus decks with ductile damage are deleted when one place in their plane has at most one section point left**, the rule that the Abaqus manual gives (`DuctileDamage(one_left=True)`). All points had to fail, and the one on the mid-surface held bent shells much
  longer: a leaning row tore after 3.0 microseconds, now 1.4, in Abaqus 1.4. **Results of Abaqus decks with ductile damage in homogeneous shells change.** Composite sections keep their rule.
- **Repaired: general contact of Abaqus decks with the jump law of TYPE25** (`jump_shift = False`, `--jumps blend` of `run_drop.py`). A new run stopped with an error. A run continued from a restart file of the default law went on without a message, and
  shared the stiffness of the pairs with the normals and weights of the file: pairs that touched after the restart were too stiff (six times the strain energy in a small plate on plate). **Results of such continued runs change**; all others keep every bit.
- On a GPU the contacts keep the masses of tied nodes between increments in the default mode, as on the CPU; they were combined anew at every use.
- Radioss decks and models made by hand keep every bit. The CPU and CUDA extensions of the contact (`contact_cuda`, `edge_cuda`) have to be built anew.

### General contact in device time

- **Decks with nodes tied twice or in closed chains of ties run in the device-time mode** and with `cuda_graph`: the springs at the second tie (`TiePenalty`) are compiled (`crashproof.explicit.fused_tie_penalty`, switched by `fuse_model`). Results of
  compiled models with such nodes change by round-off. The extension of the rigid bodies (`rigid_cpu`, `rigid_cuda`) has to be built anew.
- **Abaqus decks with general contact run in the device-time mode** (`device_time=True`, `--device-time` of the drop drivers): `Type25(istf=8)` and `EdgeContact`, compiled, in one process. On the CPU with the bits of the default mode, with erosion and after a restart in
  the other mode. Models with these contacts and at most two ties now take the device-time mode on CUDA without being asked; with more ties they stay in the default mode (`CrashSolver.device_time_pays`), which is faster for them so far. Batches and decomposed runs refuse them in this mode by name. The CUDA kernels of the edges (`edge_cuda`) have to be built anew.
- **Contacts look for deleted elements only after a deletion**, in every mode but the device time of batches and decomposed runs. Same bits.
- **Repaired: ties with a face distance in CUDA graphs** (`cuda_graph=True`, ties of Abaqus decks with a compiled contact): when the lists of the contact grew, the arms of the ties stopped to turn without a message. **Results of such runs change.**

- **Repaired: CUDA graphs near the end of a run** (`cuda_graph=True`). When the graphs had to be made anew in one of the last increments before the host checks each of them (a sensor that switches a contact there), or in a run of some ten increments, the
  increments after it took their own length for that of the one before. It matters where the length changes, as in the shortened last increment: velocities there were off by 0.3 %, accelerations by 2 %, angular ones by 19 % in a small model. **Results of such runs change.**
- **Recorded increments are watched** (`cuda_graph=True`, `crashproof.explicit.step_guard`): a number that the host reads, or a tensor that is replaced outside the state of the graph, stops the run with its name and line in place of a CUDA error or a wrong result.
  `verif/crash/matrix/guard.py` looks for such faults in every feature on the CPU.
- **Repaired for device time and CUDA graphs**: `RBE2` with the nodal time step and with kinetic relaxation (numbers read on the host), forces at the border points of the general contact, and general contact held back by a sensor (numbers of the host in a recorded
  increment). Without graphs the results are the same to the bit. Not yet run on a GPU.

### Notes for users of earlier versions of `main`

- **C3D8R of Abaqus decks has the hourglass controls of Abaqus/Explicit 2021** (`RELAX STIFFNESS`, the default, `STIFFNESS` and `ENHANCED`; `crashproof.explicit.c3d8r_hourglass`). They follow the plastic flow and give no energy back that they did not take.
  **Results of all Abaqus decks with C3D8R change**: the internal energy of a crushed thick tube is 19136 J, in Abaqus 19069, before 17322. `Hex8R` has the values `hourglass='abaqus'`, `'abaqus_stiffness'` and `'enhanced'`; Radioss decks and models made by hand keep
  every bit. The CUDA kernel `solid_cuda` has to be built anew.
- **`Tet10M` in a batch (`BatchSolver`) keeps the closer bound of its increment when a design has beams or other blocks that the batch evaluates on their own.** It fell back to the standard step: shorter increments, and with mass scaling another added
  mass than in a single run (three times the mass in a small model). **Results of such batches change.**
- **C3D10M of Abaqus decks is an element of its own, `crashproof.explicit.c3d10m.C3D10M`**: four quarters with one point each and a free internal node, as observed in Abaqus/Explicit 2021. It was the composite tetrahedron `Tet10M`, 27 to 54 % too stiff in folding walls.
  **Results of all Abaqus decks with C3D10M change**: the internal energy of a crushed thick tube is 12039 J, in Abaqus 12021, before 13365. The model has one more node per element, after those of the deck. `set_global_step` does not take the element.
  `Tet10M` stays for Radioss decks and models made by hand and keeps every bit.
- **`OFFSET` of `*SHELL SECTION` in Abaqus decks is read** (-0.5 to 0.5, `SPOS`, `SNEG`; S4, S4R, S3R; homogeneous and `COMPOSITE`), with contact: `offset` of `Shell4`, `Shell4FI` and `Shell3`, `crashproof.explicit.offset_surface`.
  It was an error. Ran with `strict=False` the nodes were taken as the mid-surface: **results of such runs change**; all other models keep every bit.
- **S4R of Abaqus decks has the hourglass control, the transverse shear and the rotary inertia of Abaqus/Explicit 2021.** The control against the hourglass patterns in the plane and of the rotations relaxes and damps them, and is softer while the
  material flows; the old one left the pattern of the rotations nearly undamped (98 % of its energy after a hit, in Abaqus 0.02 %, now 0.04 %). A warped element that rotates no longer gathers hourglass energy. **Results of all Abaqus decks with S4R
  change**: a plate that lands obliquely slides 0.95 mm (1.12 to 1.14 before, 0.96 to 1.00 in Abaqus), the hourglass and drill energy of a crushed tube is within 1 % of Abaqus (-22 to -1 % before). S4RS, Radioss decks and models made by hand keep
  every bit. `Shell4` has the parameters `hourglass` and `rotary`. The CUDA kernel `shell_cuda` has to be built anew.
- **Friction of the general contact of Abaqus decks follows Abaqus/Explicit 2021.** A pair sticks with its normal stiffness (it was twice as stiff), slips at the friction coefficient times the elastic normal force (the damping of the normal
  direction counted too), and its elastic slip is damped like the normal direction (it was not). **Results of all Abaqus decks with general contact and friction change**: a plate that lands obliquely gets 350 mm/s back sideways, in Abaqus 341,
  before 249. Contact pairs (`*CONTACT PAIR`), Radioss decks and models made by hand keep every bit. The CUDA kernels (`contact_cuda`, `edge_cuda`) have to be built anew.
- **`DENSITY` of `*SHELL SECTION` in Abaqus decks is read**: a mass per area in addition to that of the material. It was ignored with a warning. **Results of decks with it change** (mass, rotary inertia, increment, contact stiffness, gravity).
  Shells of a `*RIGID BODY` get it too, and the mass of their plies (`COMPOSITE`), which was lost without a message: **results of decks with plies in a rigid body change.** Parameters of sections in rigid bodies, and `ORIENTATION` of isotropic shells,
  were left out silently and are named now; those of rigid bodies that change mass or contact (`OFFSET`, `NODAL THICKNESS`, `SHELL THICKNESS`, `SYMMETRIC`) are errors. `TYPE=ISOTROPIC` of `*MASS` is accepted.
- **Free borders of shells in the general contact of Abaqus decks end where the shell ends**, as in Abaqus/Explicit: a border is a round bar half a thickness inside the shell (`EdgeContact(border='inside')`), and a node beside a facet touches this bar.
  Leaning borders no longer touch up to 0.2 `t` early (0.4 `t` if both lean), and plates that overlap by less than half a thickness pass each other. The contact thickness of a facet is capped at 0.6 times the largest height of its triangles (before the smallest),
  triangles are capped too, and a node between two thicknesses takes the smaller one (`Type25(node_thickness='min')`). **Results of all Abaqus decks with general contact of shells change.** Radioss decks and models made by hand keep every bit. The CPU and CUDA extensions of the contact have to be built anew.
- **`*NONSTRUCTURAL MASS` of Abaqus decks is read** for shells and solids: `TOTAL MASS` (in proportion to mass or volume), `MASS PER VOLUME` and `MASS PER AREA`. It was an unsupported keyword, left out with a warning with `strict=False`.
  **Results of decks with it change**; the other forms are refused by name.
- **The largest increment of `*DYNAMIC, EXPLICIT` (fourth entry of its data line) is an upper bound of the increment**, as in Abaqus. The reader ignored it without a message. **Results of Abaqus decks change where this entry is below the stable increment.**
- **Chained ties run with the nodal time step** (`dt_nodal='interface'`, `crashproof.explicit.nodal_dt`). The stiffness of all ties was moved to the main nodes at once, so some of it stayed at nodes without a mass, the increment was zero and the
  run did nothing. It now moves tie by tie, with the offsets of the whole chain. Models without a chain keep every bit.
- **An increment of zero, or one that is not a number, stops the run with a message** that names the element, node or contact. `step()` returned without a step, for ever.
- **`Thick` of `/PART` in Radioss decks is the virtual thickness of the Reference Guide: it counts for the gap of the interfaces only.** The reader gave it to the elements, with their mass and stiffness (a small model weighed 64 in place of 197 kg).
  Mass, section and contact stiffness now follow the property (or the element card). On beams, trusses and springs, where it was ignored without a message, it takes the place of `sqrt(S)` in the gap. **Results of Radioss decks with `Thick` on a `/PART` change**; all others keep every bit.
- **A spring without mass (`SPRINGA`, `DASHPOTA`) on the reference node of a coupling (`RBE3`, `*COUPLING` + `*DISTRIBUTING`) limits the increment.** The node has no mass and was taken for a support, so the increment could be far above the
  critical one (45 times in a test) and the energy grew without limit. The nodes of the coupling carry the spring now, as for connectors. **The increment of models with such springs becomes shorter**; other models keep every bit.
- **Couplings (`RBE3`) are compiled by `fuse_rigid`**, all of a model in one call, and models with couplings run in the device-time mode, on a GPU by default. Results change in round-off. The time step of the connectors is compiled too.
  30 seats on couplings of some hundred nodes take 2 to 3 % (71 to 82 % before) of an increment of 170 000 shells on the CPU. The CUDA kernels have to be built anew.
- Rigid couplings (`RBE2`, `*COUPLING` + `*KINEMATIC`, `*MPC` `BEAM`) read the nodes of their own element only. Each of them added up positions, forces and velocities of all nodes of the model, several times per
  increment; 30 elements of 200 nodes on 170 000 shells took two thirds of an increment with one thread. The results keep every bit. The first search of a self-contact takes less memory (a GPU with 10 GB ran out of it on a deck with
  188 000 nodes).
- **Ties `TYPE=SURFACE TO SURFACE` without `POSITION TOLERANCE` take the default of Abaqus**, a tenth of the mean diagonal of the main faces from face to face, and the average over the secondary faces. They were read as node to surface with
  the search distance of Radioss: of the 22 ties of a published fuselage deck that hold nodes, 19 held none, with nothing but a line in the report. **Results of decks with such ties change.**
- **The increment of `Tet10M` (C3D10M) comes from the closer bound of the element by default** (`dt_bound = 'auto'`, `crashproof.explicit.step_bound.settle_bounds`): 1.8 times as long. **Results of models with these elements change by the increment**;
  the error of the time integration grows with its square: in a freely vibrating elastic bar the displacements are 0.4 % off instead of 0.13 %, in a crushed tube nothing changes in four digits;
  with contacts their stiffness is added to that of the elements, for all blocks of the model. The standard step stays with other materials than elastic and Johnson-Cook, the nodal time step, selective mass scaling, blocks without mass and ties
  by penalty. `set_step_bound(model, 'standard')` gives the old increments. A decomposed run in device time with contacts needs that call.
- **`set_global_step` with bodies that nearly touch at the start**: the first touch came in an increment that did not know the contact and gave up to 1 % of energy; the pairs are now searched before. The increment is no longer shorter than without the option.
- Batches take `dt_bound = 'element'` together with contacts.
- **TYPE25 no longer creates energy when a sheet has contact on both sides.** The nodes of a sheet between two others took the side of one neighbour to the other and were pushed through it; three stacked sheets reached 20 times their
  kinetic energy, at any increment, while the energy balance looked right. **Results of models with the default law change where a node changes between two sheets, or two walls of a fold, that have no common node**: Radioss decks and models made by hand,
  with TYPE25 and TYPE24. Contact on one side of each sheet keeps every bit. Abaqus decks do not change: their law (`crossing='passage'`) never had the fault. The CUDA kernels have to be built anew.
- **Shells that `*RIGID BODY` holds take part in the general contact of Abaqus decks**, with the thickness of their section. They were left out without a message, and parts fell through a rigid ground of S4 or S4R; rigid
  elements (R3D4) and rigid solids were there. **Results of decks with such bodies and general contact change.**
- **A `*CONTACT PAIR` on a surface that is rigid as a whole has the contact stiffness of the other side.** It had none and only damped, so a part lost its energy there and did not come back. **Results of such decks change**; if neither
  side has a deformable element, the reader stops.
- **Ties of Abaqus decks take the thickness of the main shell face by face**, for the tolerance and for the pin of `NO ROTATION`, in place of the median of the surface. **Results change where the shells of one main surface have
  different thicknesses.** `TiedType2(dsearch=, face=)` also take one number for each main segment.
- **The tolerance of these ties takes the thickness of the secondary shells node by node**, in place of the largest of the surface: thin parts of it were tied from too far away, without a message. **Results change where the shells of one
  secondary surface have different thicknesses**: fewer nodes are tied, see the number in the report. New argument `surface_average(secondary_thickness=)`.
- **The contact stiffness of Abaqus decks no longer depends on `SCALE FACTOR`** (`model.dt_factor`), as in Abaqus. It grew with the inverse square of the factor, and below a `SCALE FACTOR` of about 0.4 pairs in contact cut the increment
  again and again, to less than 1 %, and could create energy (4 % in one test). **Results of decks with general contact and a `SCALE FACTOR` other than 1 change**; the default is the same to the bit.
- **Ties without rotations in a chain, node to surface**: the inertia of the pin's arm was lost at nodes on which another tie hangs, up to 40 % of the inertia of the node.
- **Averaged ties without rotations, solids on shells**: the offset now turns with the shell, as in Abaqus. It stayed fixed in space.
- **Ties `TYPE=SURFACE TO SURFACE` of Abaqus decks now average the main surface over the secondary faces**, as Abaqus/Explicit 2021 (`TiedType2(average=)`, `crashproof.explicit.tie_groups.surface_average`), and without rotations they are pinned at the
  reference surface of the main shell. They were read as node to surface, and the thin clips of a small crush model took 11 % more plastic work than in Abaqus, now 3.6 %. **Results of all Abaqus decks with such ties change.** Abaqus adds mass to the main nodes of these ties;
  crashproof keeps the mass of the model, `model_from_abaqus(tie_added_mass=True)` repeats it. The compiled ties are the same kernel on CPU and CUDA; CUDA has to be built anew.
- **Vibration modes with ties without rotations** (`crashproof.explicit.modes`) count the part of the offset that turns with the tied node, and leave its rotation free. The lowest frequency of two plates changes by 0.3 % with ties node to surface.
- **`*TIE` without `TYPE` is node to surface**, the default of Abaqus/Explicit; the reader took that of Abaqus/Standard. **`POSITION TOLERANCE` counts from face to face** unless `NO THICKNESS` is given, so more nodes can be tied than before: look at the
  number in the report. `CONSTRAINT RATIO` with `NO ROTATION` moves the pin and is now an error, not a harmless parameter.
- **S4 shells of Abaqus decks have the strains of the S4 of Abaqus/Explicit** (`Shell4FI(kinematics='s4')`, `crashproof.explicit.s4_kinematics`): enhanced strains of in-plane bending, curvature from the rotations alone, transverse shear from
  directors at the sides, material axes of the polar decomposition. The plastic work of a folding column is within 0.2 % of Abaqus in nine variants (0.9 to 4.2 % too high before), the strain energy of a folding tube and channel within 0.1 % (1.3 to 2.6 % before). **Results of all Abaqus decks with S4 change.** The default of `Shell4FI` stays.
- **S3 and S3R of Abaqus decks give a third of their mass to each node**, as Abaqus/Explicit (`Shell3(lumping='equal')`; before in proportion to the angles). **Results of all Abaqus decks with triangles change**; the default of `Shell3` stays.
- **The pair stiffness of the general contact of Abaqus decks follows a law measured on single contact pairs of Abaqus/Explicit 2021** (`crashproof.explicit.increment_penalty`, for `Type25(istf=8)` and `EdgeContact(increment_penalty=True)`).
  It counts the Poisson ratio, the shape of the elements, the place on the face and all pairs that share a node; the former formula fitted squares with a Poisson ratio of zero. Where the stiffness of a pair changes, its
  energy stays exactly. Borders without a `partner` now share the capacity of their nodes among themselves. **Results of all Abaqus decks with general contact change**: a plate leaves a fine target with 1487 mm/s (2304 before, Abaqus 1347,
  no contact damping); a small crush model changes by less than the scatter between equal runs. The time increment does not change. Radioss decks and models made by hand keep their rules.
- **`POISSON=0` of `*SHELL SECTION` in Abaqus decks keeps the thickness of the shells**, as in Abaqus. It was reported as ignored; a folding column took 3.7 % too much plastic work, now 0.9 %. A number other than zero
  and `ELASTIC` are reported as approximated, and the thickness follows the material, as before.
- **The S4 of Abaqus decks now has the transverse shear and the rotary inertia of Abaqus/Explicit** (`Shell4FI(shear_field='centre', rotary='scaled')`). Energies of single elements agree within 0.4 % and free vibrations within 0.1 % (6 to 11 % too fast before). **Results of
  all Abaqus decks with S4 change**; a folding tube by less than 0.2 %, the plastic work of a folding column by +0.8 % (now 1.1 % above Abaqus). To get the old element set `block.shear_field, block.rotary = 'assumed', 'area'` before the solver is made. Radioss decks and models made by hand do not change.
- **Border nodes of Abaqus decks touch with a point half a thickness inside the shell**, as in Abaqus/Explicit (`Type25(istf=8, border='inside')`, `crashproof.explicit.border_points`), and share the capacity of their nodes with the borders (`EdgeContact(partner=)`). **Results of all Abaqus decks with
  general contact of shells change.** All other models keep the ball around the node.
- **`*CONTACT DAMPING, DEFINITION=CRITICAL DAMPING FRACTION` is read** for the global property of the general contact. It was reported as not reproduced, and 0.03 was used even where the deck gives zero.
- **Two edges that just meet at the end of an increment are found with torch and compiled alike.** Round-off decided whether they had passed each other.
- **Ties without rotations of Abaqus decks are now pinned at the face of the main shell**, as Abaqus/Explicit does (`TiedType2(face=)`). They were pinned at the secondary node, and a thin
  clip that folds beside its tie took a third less plastic work than in Abaqus. **Results of all Abaqus decks with `*TIE, NO ROTATION` between shells change.** Default of the class: as before.
- **The general contact of Abaqus decks now has the stiffness and damping of Abaqus/Explicit 2021**, which follow the increment and the nodal masses
  (`Type25(istf=8)`, `EdgeContact(increment_penalty=True)`, `crashproof.explicit.increment_penalty`). A light plate on a stiff ground no longer gains energy at the first touch.
  **Results of all Abaqus decks with general contact change.** The device-time mode refuses this contact. Radioss decks and models made by hand keep `E t`.
- **An `EnergySensor` of the whole model switches in the same increment with any number of processes again.** Since the compiled nodal loops one process added `ALLKE` in another order
  than several processes repeat (difference in the last bit). The sensor now adds the energies itself in one fixed order, the same with torch, compiled loops, batches and any number of threads. `solver.E` is unchanged, and models without such a sensor pay nothing.
- **Beams and trusses of Abaqus decks now have the linear bulk viscosity of Abaqus/Explicit** (`crashproof.explicit.line_viscosity`): a viscous axial force and bending moments;
  shear and torsion get nothing. Coefficient of `*BULK VISCOSITY`, 0.06 without it; the factor of `*SECTION CONTROLS` counts for T3D2 only, as in Abaqus. **Results of all Abaqus decks with B31, PIPE31, B32 or T3D2 change**: vibration dies
  out, the increment is 6 % shorter where such an element governs it (8 to 10 % for an L section), and `ALLIE` contains the viscous energy (`block.evd`). `set_line_viscosity(model, 0.)` before the solver is made gives the old
  model. Radioss decks and models made by hand do not change; `set_line_viscosity(model)` switches it on.
- **The triangles S3, S3R and S3RS of Abaqus decks now have the drill penalty of Abaqus**, as S4 and S4R have it: `Shell3(drilling=)`, default 0. **Results of Abaqus decks with triangles change where they fold**: a
  folding tube of S3R has 1034 J strain energy, Abaqus 1016 J; without the penalty it was about a fifth lower. The factor and `DRILL STIFFNESS` of `*SECTION CONTROLS` are read for triangles too. Its energy is in
  `block.edrill` and part of `ALLIE`. Radioss decks and models made by hand do not change.
- **Shells of Abaqus decks no longer have the membrane damping `dn` of Radioss.** `Shell4FI` (S4) had its default 0.001 and `ShellQEPH` (`s4='qeph'`) its defaults `dn` = `dm` = 0.015 beside the bulk viscosity, a damping that Abaqus does not have.
  **Results of Abaqus decks with S4 shells change, but little**: folding shells by less than the scatter between equal runs (0.1 J of 2612 J in a folding tube), a clip that vibrates freely has the same energy left. With
  `*BULK VISCOSITY` 0 membrane vibration now stays, as in Abaqus. To get the old values set `block.dn = 0.001` (for `ShellQEPH` `block.dn = block.dm = 0.015`) before the solver is made. Radioss decks and models made by hand keep their `dn`.
- **Shells of Abaqus decks now have the linear bulk viscosity of Abaqus/Explicit**, in the membrane and in bending (`crashproof.explicit.shell_viscosity`; coefficient of
  `*BULK VISCOSITY`, 0.06 without it, times the factor of `*SECTION CONTROLS`). Vibration after an impact dies out as in Abaqus. **Results of all Abaqus decks with shells change**, their
  increment becomes 6 % shorter, and `ALLIE` contains the viscous energy (`block.evd`), which Abaqus lists apart as `ALLVD`. To get the old model, call
  `set_shell_viscosity(model, 0.)` before the solver is made and before the blocks are compiled. Radioss decks and models made by hand do not change; `set_shell_viscosity(model)` switches it on.
- **`*BULK VISCOSITY` with an entry left out**: the entry is now zero, as the manual says, not the default (a line `0.06` alone gave solids the quadratic term 1.2).
  The factors of `*SECTION CONTROLS` for the bulk viscosity are now used, for solids too. Results of such decks change.
- **A contact on a node at the end of a chain of ties stopped the run without a message.** The contact masses of tied nodes were found in the wrong order
  when the main nodes are tied themselves, and were zero; the first contact of such a node made the increment zero, and `step()` then does nothing. The masses are now
  found from the end of the chain that has them, with a lower bound where a chain needs one. Models without chains of ties do not change.
- **The S4 shells of Abaqus decks now have the drill penalty of Abaqus.** The reader gave it to `Shell4` and `ShellQEPH`, but not to `Shell4FI`, its default for S4 shells. A folding tube had
  12 to 20 % less strain energy than in Abaqus/Explicit; now it is within 3 %. **Results of all Abaqus decks with S4 shells change, most where shells fold.** `Shell4FI(drilling=1.,
  drill_model='nodal')` gives it to other models; `drilling` keeps its old meaning without `drill_model`. The factor of `*SECTION CONTROLS` is read; `DRILL STIFFNESS=ON` or `OFF` stopped the reader before.
- **Deleted elements no longer take part in the general contact of Abaqus decks.** Their faces went on pushing. Now faces and edges leave with their element, no new border appears, and the
  nodes stay unless the deck has `NODAL EROSION=YES`, as in Abaqus/Explicit. **Results of Abaqus decks with failure change.** New options with the old behaviour as default: `Type25(node_erosion=)`, `EdgeContact(new_borders=)`.
- **`EdgeContact`: two free borders push three times as stiffly** where the time step limits the stiffness (`stfac_mdt`, now one number or two), so impacts of borders last as long as in Abaqus/Explicit. Where edges meet at
  a node, their pairs share the limit. Results with contact edge to edge change.
- **Longer increments as an option** (`crashproof.explicit.step_bound.set_step_bound`, `dt_bound = 'element'`, off by default): the time step of `Hex8R`, `Tet4`, `Tet10M`, `Penta6` and layered
  shells from the largest frequency of each element with its viscosity and hourglass control, about 1.2 times longer for `Tet4` and 1.9 times for `Tet10M`. Contacts then add to the
  stiffness of the elements.
- **S4R and hexahedra faster on the CPU**: `Shell4` with Johnson-Cook plasticity updates the points of eight elements together, the same results bit for bit, and `Hex8R` with
  the corotational update (that of Abaqus decks) ends the iteration of its rotation when it has converged, the same results to round-off. On one thread flowing S4R are 14 % faster, elastic hexahedra 13 to 18 %, flowing ones 7 to 10 %. `doc/source/performance.rst` compares all cases with
  Abaqus/Explicit again.
- **`Tet4` and `Tet10M` in vector loops on the CPU**, elastic and Johnson-Cook J2, same results to round-off: 2.6 and 4.8 times faster per element with AVX-512.
- **Faster on the CPU, same results to round-off**: compiled loops over the nodes, vector loops for `Hex8R` and for the points of `Shell4`, `ShellQEPH` and
  `Shell3` with Johnson-Cook plasticity or, for the first two, `PlyDamage` plies. Nothing has to be switched on; `solver.compiled_step = False` and `block.isa = 'scalar'` go back. `solver.E` still
  reads as a dict of floats, but the energies of elements and contacts are added when they are read, so a caller who changes `block.eint` between two increments sees
  the changed sum. Solids with
  a corotational update and the coupon solver no longer meet a slow path of `pow` (`Tet4` 10 times, coupons 1.8 times faster; `precision='mixed'` is no longer faster than `fp64` on the CPU). A comparison with Abaqus/Explicit on the same cores is in `doc/source/performance.rst`.
- **The device-time mode refuses `Type25(istf=8)` without an edge contact too.** Compiled, it was accepted, on CUDA without being asked, and ran with the stiffness of the set-up instead of the one that follows
  the increment. Abaqus decks have an edge contact unless `contact_edges=False`, and with it the mode was refused as documented.
- **Decomposed runs with `dt_bound = 'element'` and two contacts took a longer increment than one process.** The stiffnesses of all contacts add up in this step; several processes counted only the stiffest contact. One contact, and
  the standard step, were right.
- **The stiffness law of the general contact of Abaqus decks runs in compiled loops on the CPU**: 0.4 in place of 4.5 ms of an increment of 39 ms on the F-28 section in the crush, equal to round-off and
  the same bits for any number of threads. On CUDA it takes 164 torch operations and one transfer to the host per increment in place of 260 and four.
- **Decomposed runs on the CPU could hang at their end**, mostly when the processes share cores: destroying the gloo process group in `distributed.spawn` could
  wait for ever for a thread of gloo that waited for the interpreter lock. The processes now leave that thread time to finish.
- **More gain with threads for shells with contact and ties on the CPU, same bits**: a contact no longer lists its candidate pairs for each node after a search, and leaves tied pairs out inside the search (150 instead of 435 ms for 150,000 shells
  in a crush); loops over prescribed dofs and ties of 48 nodes or more run on all threads; the threads share the elements of `Shell4FI` more equally. On 8 threads an increment of a crush takes 12.9 instead of 14.4 ms (30,000 shells) and 61.8 instead of 66.3 (150,000); a sheet without contact stays within 2 %. Times on 1 to 8 threads, and what limits them: section "Gain with the number of threads" of the page on performance.
- **Contacts and ties are much faster on the CPU, same results**: on the F-28 fuselage section an increment takes 31 instead of 57 ms with 8 threads (Abaqus/Explicit 43 in single, 66 in double precision), on two sheets in contact 6 instead of 26 ms (10 and 13).
  TYPE25, TYPE24 and the contact between edges look only at the pairs that can touch, the search of TYPE25, TYPE24 and
  TYPE7 starts from the faces, and the ties are compiled throughout. Motion, forces and history are the same bit for bit; reported energies and tie forces differ by round-off and no longer depend on the number of
  threads. A program that writes to the arrays of a contact past torch must call `contact._kz.near_reset()`. GPU, batches and decomposed runs look at all pairs as before.
- **`TimeStepErosion` with compiled blocks: the increment after a deletion of triangles was too long, and springs were deleted that torch leaves.**
  Deleted `Shell3` elements keep their first time step (since 27 December 2026, commit 330be50), but with compiled blocks they had
  an infinite one in the first increment after the deletion, so this increment was longer than with torch blocks when the
  deleted triangles governed it (24 % in the case found, after which some forces and velocities differed by more than half). The same
  happened with springs with a mass and six directions (`Spring13`), in all versions with compiled springs. Such runs were stable, as the increment kept the
  limit of the elements left. Compiled `Spring4` blocks with a mass were deleted when their step was below the limit; torch blocks leave
  them alone, because their step is constant, and now the compiled ones do too. **Results change for runs with compiled blocks (CPU, GPU, batches) that use
  `TimeStepErosion` in a model with `Shell3` without a time-step option, or with `Spring4` or `Spring13` with a mass.** Runs with torch blocks,
  runs without `TimeStepErosion` (the readers of decks do not make one) and the deletion by `set_dt_delete` do not change.
- **New page: a fuselage drop test of 300 ms against Abaqus/Explicit**, with the scatter by round-off, the differences above it and their causes as far as tested
  (`doc/source/fuselage_drop.rst`, `verif/crash/fuselage_drop/drop_5fr.py`). Known from it: without the bulk viscosity
  of shells (see above) thin sheets vibrate longer after an impact than in Abaqus; and a first touch on a stiff surface can create energy when all elements of the model are large (`tests/test_contact_first_touch.py`): limit the increment then.
- **General contact of Abaqus decks no longer creates energy when shells fold**: it now uses the laws `penetration_jump='shift'` and the new
  `crossing='passage'` of `Type25`. Results of Abaqus decks with general contact change. The default laws of `Type25`, and with them Radioss decks, stay
  as they were. To get the old laws, set `contact.jump_shift = False` and `contact.crossing = 'normal'` before the solver is made.
- **`Type25(penetration_jump='shift')` gave out the elastic energy of initial penetrations in the first increments** and created a little energy
  when the normal of a pair turned. The first is repaired; the penetration now follows from the energy balance of the increment, so pairs in contact keep the energy to
  round-off. Results with `'shift'` change.
- **The general contact of Abaqus decks now has contact edge to edge** (new class `EdgeContact`, torch and compiled): free borders of the shells, beams and trusses, and folds
  if `*SURFACE PROPERTY ASSIGNMENT, PROPERTY=FEATURE EDGE CRITERIA` asks for them. Sheets that cross with their edges no longer pass through each other.
  **Results of Abaqus decks with general contact change where edges meet**, `model.contacts` has one contact more, and such decks do not run in the device-time mode of the
  solver on a GPU (they run in its default mode). `model_from_abaqus(..., contact_edges=False)` gives the old model. Radioss decks and `Type25` do not change.
- **New: `ContactAudit`** splits the energy that a TYPE25 contact creates by cause and by pairs of parts and lists the largest events.
- **`*TIE, NO ROTATION` of Abaqus decks: the offset of the tied nodes now turns with the main surface**, as in Abaqus/Explicit. Before, it stayed fixed in space, so
  tied sheets that turn were strained, and the moment of the offset was lost. Results of such decks change.
- **Abaqus decks with chained ties or nodes tied twice now run**; the solver refused them before. Tied nodes and segments have no contact with each other any more.
- **Contact thickness of thick shells in Abaqus general contact**: 0.6 times the smallest height of the triangles of a facet, not 0.3 times its shorter diagonal. The two are
  equal for squares; other facets get a little less.
- **`*INITIAL CONDITIONS, TYPE=ROTATING VELOCITY` with the axis on the second line**, the documented form, stopped the reader; it is read now.
- **New for Abaqus decks**: `*DLOAD` `GRAV`, `*CONTACT OUTPUT` `CFT`, `*ENERGY OUTPUT` of element sets, `s4='qeph'` and `'shell4'`, and a script for
  fuselage drop tests, `verif/crash/fuselage_drop/run_drop.py`. `Type25(rebuild_every=0)` searches by distance only.
- **Gravity with selective mass scaling or a pretension now runs.** `AMS()` without `blocks` counted the load `*DLOAD, GRAV` or `/GRAV` as an element block
  and stopped with a `TypeError`; a pretension section attached after an `ElementGravity` stopped the set-up with an error of array shapes.
- **Output requests of Abaqus decks in decomposed runs**: `agent_output_from_abaqus` takes a `DistributedSolver` too, with the energies of element
  sets. `CFT` is refused there, with the reason.
- **The increment after a deletion by `TimeStepErosion` was too short with CUDA graphs** when a deleted element had set it: the graphs still used the
  time step of the deleted element once. The runs were stable, but not those without graphs (0.4 % in one increment of the case found).
- **Layered shells about as thick as long got a time step that was too long.** The step was that of the membrane waves, but in a sandwich the bending
  and shear modes of such an element are faster: a strip with aluminium faces and foam core, twice as thick as its elements are long, diverged. The set-up now
  reduces the step of these elements to their stability limit, for every `shear_factor`. Results of models with such elements change; thin elements keep their step.
- **New warning at the set-up for layered shells whose `shear_factor` does not fit the section**, above all sandwiches: the default 5/6 of the mean
  shear moduli is far too stiff with a soft core. Results do not change; `shear_factor='section'` gives the right stiffness.
- **Composite shell sections of Abaqus decks (S3R, S4, S4R) take the transverse shear stiffness from the plies**, as Abaqus does, and
  results of such decks change: little for solid laminates, much for sandwiches. `*TRANSVERSE SHEAR STIFFNESS` is read; it was refused before.
- **CUDA graphs with `TimeStepErosion` could destroy results in memory** (versions f6b12c4 and 0a3f1d3 of 26 December 2026) with fasteners,
  springs without mass or cohesive contacts. The deletion bound arrays of these joints to new tensors in every increment, and the graphs went
  on writing into the freed memory. In the case found, the envelope of `StrengthAssessment` was wrong; other results in such a run cannot
  be trusted either. Runs without graphs were right. The graphs now hold their tensors and notice such a change, also when a monitor of
  the user makes it.
- **The time increment fell towards zero in models with two kinds of joints without mass at common nodes** (springs without mass together with
  fasteners or cohesive contacts). Each joint added the time step that the other one had in the increment before, so the increment became
  shorter in every increment, without end. Such models now keep their increment (in a small model 5.4e-7 s instead of 5e-9 s after 1000
  increments) and their results change. A joint now also counts at all nodes on which it acts when other joints read its time step.
  Models with one kind of joint do not change.
- **The time increment was too long in models with several blocks of the same type of joint at common nodes** (two blocks of `Fasteners`: 1.41
  times the critical increment; three shell layers with two `CohesiveContact` blocks: unstable), and with `TiedType2Rupture` next to
  other joints, which did not count it. The time step now adds the parts of all blocks of joints at each node, which is proven to be stable for
  any number and mix of `Fasteners`, `CohesiveContact`, `TiedType2Rupture` and springs without mass (`crashproof.explicit.joint_sum`).
  **Models with several such blocks get another increment and their results change**, for example delamination models with
  one cohesive interface per ply: at most 0.71 times the increment of one interface, for any number of layers. In models with different
  types the increment can also grow. Models with one block of cohesive contact, of springs or of fasteners without common nodes do not
  change, bit for bit.
- **The time increment was too long with a single block of `TiedType2Rupture`, and with fasteners whose clouds of nodes overlap.** The ties
  did not count the shells at their nodes nor each other (1.45 times the critical increment; unstable between shells at the default factor
  and the stiffness of the reader, without a message); two fasteners with the same cloud gave 1.35 times, four 1.91 times. They use the
  same sum now. **Models with `/INTER/TYPE2` with rupture (`Spotflag` 20 to 22) or with overlapping fasteners can get a shorter increment, and their results change.**
- **New warning at the set-up when a rigid body with `icog` 1 or 2 moves a main node that elements outside the body use.** The node goes to
  the centre of mass and distorts these elements; the results of such a model are wrong and it can become unstable. Give the body a
  main node of its own, or use `icog = 3`. Nothing else changes.
- **`Shell3` kept its first time step although its triangles were crushed**, unless a time-step option was set: a strip pressed to a tenth
  of its height became unstable without a message, and the QA tube `crashtriangles` had 16 % less internal energy than with a small
  increment. The step of a triangle now falls when its shape makes it stiffer, and never exceeds the first one.
  **Runs with triangles pressed below about 70 % of their height get another increment and their results change** if these
  triangles govern it (`crashtriangles`: 1860 increments instead of 1543, internal energy 20047, OpenRadioss 20025); 32 other decks with triangles give the same results bit for
  bit. `TimeStepErosion` now also deletes triangles.
- **New warning when the increment falls below 1 % of the first one.** It names the element, joint, contact or node that sets the increment, its
  part and what can be done; also in `solver.short_increment`, in the run folder (event `short_increment`, `summary.json`) and for
  each design of a batch. In the device-time mode the host sees it at its next regular look.
- **Selective mass scaling (`AMS`, `/DT/AMS`) with contacts gave wrong motions.** The first touch lasted an increment that was too long: a
  plate that fell flat on another at 8 times the element time step left with 20 times its velocity, while the energy balance looked right
  (`ALLCT` negative). `contact_dt` is now `True` by default, also for decks with `/DT/AMS`, and shortens the increment before pairs
  touch. **Such decks need more increments**, up to as many as without `/AMS` while a contact of full stiffness is in reach.
  `contact_dt=False` keeps the increments of before and warns when a contact needs a shorter one.
- **The default tolerance of `AMS` is 1e-5**, before 1e-3 as in OpenRadioss, also for decks that leave it out. The displacement errors
  of small impact models fall from up to 5 % to below 0.2 %, for 40 % to 55 % more iterations. A tolerance in the deck is used as given.
- **Selective mass scaling with rigid walls gave wrong motions.** A wall stopped the nodes without their added mass and could raise the
  energy. The impulse now acts on the scaled mass, for walls of all shapes. In a small impact model the internal energy changed from
  6.5 to 1.6 times that of the run without mass scaling.
- **Selective mass scaling with nodal damping, deletion or growing mass had a wrong `ALLWK`.** The work now belongs to the scaled mass, and
  `ALLWK` includes the kinetic energy that added mass gains or loses when it changes. `RayleighDamping` and `DynamicRelaxation` are now in the
  equations of the scaled mass, which changes the damped vibrations a little.
- **Nodal damping booked work at nodes of rigid bodies**, where its force acts on nothing, also without mass scaling. `ALLWK` and the energy
  error change (6 % in a small model); the motion does not.
- **Joints before the elements in `model.blocks`** (springs without mass, fasteners, cohesive contacts; torch blocks only) used the time
  steps of the elements of one increment earlier. The increments of such models change slightly; with the joints last nothing changes.
- **`TShell8` warns at set-up** when elements are too thick for the default `length='radioss'` (square elements thicker than about 0.65 of
  their side with the factor 0.9). The default is unchanged.
- **Numbers that go on in device time keep double precision.** The work of a wall, a pressure or a damping of a restart file, and the start and end times of sensors, were rounded to single precision (6e-8 of their value) when a run entered the
  device-time mode. A restart file of the default mode is now continued in the mode of the new solver; before, it switched the device-time mode off without a message.
- **Restart files keep the envelope of `StrengthAssessment`.** Before, a continued run started a new one without a message; now it warns
  when the rules differ or the file is older.
- **Surfaces of 3-node shells built in Python gave wrong results.** Contacts, ties, rupture ties, fasteners, cohesive contacts, pressures
  and shell edges read the `conn` of a `Shell3` block (three nodes per row) four numbers at a time. With a number of triangles divisible
  by four, the segments then joined unrelated nodes, without a message; other numbers raised an error. Triangles now repeat their third
  node. Surfaces with four nodes per row, as the readers of decks make them, were right.
- **Sensors outside `model.monitors` are refused.** A gated contact, a load or a stop criterion whose sensor nobody evaluated never
  acted in the default mode, without a message.
- **`TimeStepErosion` deleted other elements in a batch and with compiled fasteners.** In a `BatchSolver` it judged the geometry before
  the increment, so elements went one increment late; with compiled blocks, joints read the time steps of elements deleted in the same call.
  All limits are now evaluated on the current geometry before the first deletion.
- **Contact behind a cohesive contact deleted by `TimeStepErosion`:** with torch blocks the penalty contact stayed off at the deleted pairs
  and the surfaces passed through each other. The compiled block was right.
- **`ALLCT` of a `GatedContact` stayed 0** in the default mode when an imported state or a pretension had reset the energies of the contact,
  and the energy error was wrong by it (also the one that `StopCriteria` reads). Forces were right.
- **Strength in a batch:** the time in the envelope was that of another increment in the device-time mode, and plies with a reference
  vector raised an error.
- **The work of nodal damping left out added masses.** `RayleighDamping`, `DynamicRelaxation` and `KineticRelaxation` kept the masses of
  the set-up. With a moving rigid wall or `NodalContactMassScaling`, `ALLWK` and the energy error were wrong (7 % to 22 % in small
  models), and `KineticRelaxation` looked for the peak of a kinetic energy without these masses. The damped accelerations were right.
- **`TimeStepErosion` of massless springs, fasteners and cohesive contacts** used the element time steps of one increment earlier with
  torch blocks, but those of the current geometry with compiled shells, so joints went at another increment (4.6 % other stresses in a small
  model). In a batch with conventional mass scaling the values differed as well. All ways now use the current geometry; with torch
  blocks a joint may go one increment earlier than before.
- **A restart in the device-time mode at a moment with a very short increment** could step beyond the end time and stop with an error.
- **`ALLKE` at `t = 0`** (first row of the histories) of a rigid body with an initial stress or a pretension was that of half an increment
  later with torch blocks.
- **Errors corrected:** field output with a `TiedType2Rupture`, restart files of decomposed runs with joints, selective mass scaling with a
  cohesive contact that has a penalty contact, a rigid wall with an `RBE2` in the model, `Shell4FI` with an anisotropic material in a
  decomposed run, `TimeStepErosion` in a batch with blocks that have a constant time step (`Hex8R`, `Shell3`).
- **`handover.state_from_solver` writes the velocities of the current time**, not those of half an increment earlier. The run that started from the
  state lost half an increment of acceleration; states at rest are not affected.
- **The hand-over left out the stresses of the physical stabilisation of `ShellQEPH`** (`elements/shell/stabilisation`, new). A loaded part of these shells
  did not start in equilibrium: in a bent sandwich plate the internal forces at the start were wrong by more than half.
- **`handover.state_from_solver` refuses a state that its file cannot hold**: forces of springs, fasteners, joints and cohesive interfaces, solids
  other than `Hex8R`, deleted elements, damage, and the deformation of hyperelastic solids and foams. They were left out without a message.
  `missing='skip'` leaves them out with a warning; a restart file holds the whole state.
- **Refused with a reason now:** `StrengthAssessment.setup` and `QuasiStatic.setup` on a decomposed run (they judged one partition), and
  selective mass scaling with a `TiedType2` (it was an `AttributeError`). `fuse_contacts` also compiles the contact inside a `GatedContact`.

- **Restart files of QEPH shells.** Files written before commit 931cd0e load without an error, but the run
  continues with wrong shear hourglass stresses, because four of the stored values have a new meaning. Start such a run
  again from the beginning, or finish it with the version that wrote the file.
- **Tsai-Wu shells (`/MAT/LAW25`) with damage and load reversal give other results.** The damage strain now follows the strain
  into compression, as in OpenRadioss; before, it stopped at zero. In one test membrane the internal energy changed from
  359 to 386. Plies without damage or without reversal are not affected.
- **`B31` and `PIPE31` of Abaqus decks give other results in combined motion.**
  - The shear forces and moments act on the axes of the section (`shear_axes='section'`), as in Abaqus. The end forces are
    now within about 1 % of Abaqus/Explicit, before 2 % to 10 %. Beams built in Python keep `shear_axes='chord'`.
  - `*BEAM GENERAL SECTION` includes the axial strain of large twist (`twist_axial='average'`), and `*BEAM SECTION` uses its mean over
    the section instead of the value at each point.
  - A general section with a product of inertia `I12` is an elastic `FibreBeam`, no longer a `Beam` on the principal axes, which coupled
    the two shear forces.
- **Restart files of models with these beams**, written before the change of the axes, load without an error. The run continues with the new
  axes, but without the tilt of the sections up to the restart, a difference of the order of the shear strain. For results
  that can be compared, start again from the beginning.
- **`Beam`, `FibreBeam` and `QuadraticBeam` give slightly other results.** Undamped frames gained energy in large rotations, which is
  corrected (see Fixed). Single elements change by up to 2e-4 of the largest force; vibrating or tumbling frames change by more. A restart file of
  an earlier version can be read.
- **`/FAIL/JOHNSON` removes beams** (`/BEAM` with `LAW2`). It was an error of the reader before.

- **TYPE7 contacts with `igap=3` and a mesh-size fraction, but without a secondary surface**, are refused. There is no mesh size to scale; before, the
  limit was left out without a message, as with `igap=2`.
- **A run in the device-time mode whose time increment becomes zero or not a number** ends with an error. Before, it did not end.

### Fixed
- **A restart file no longer changes the mode of the solver that reads it.** A file of a run in the device-time mode put a solver in the default mode into the device-time mode, and the other way round. Files of compiled
  RBE2 and RBE3 can be continued in torch.
- **`Tet4` and `Tet10M` on the CPU gave wrong forces, stresses or NaN when crashproof was built with g++ 9 to 11** and ran on a processor with AVX-512 (corotational stress update, nodal pressure and
  others; seen with 9.3, 10.2, 11.2 and 11.5, not with 12.4). The compiler made errors when it vectorized loops that are written with vectors already; this is now off for the solids, and g++ before version 10 compiles them with
  `-O2`. The speed does not change with g++ 10 and later. Other elements were not concerned. The modules are built again on first use; `tests/test_vector_loops.py` shows whether a compiler is right.
- **The report of the Abaqus reader names the gap of a `*CONTACT PAIR`**: the smallest gap of `Type7` and, where the main surface has rigid faces, the gap there. It said "gap from the shell thicknesses", but a plate of 1 mm touches a rigid
  ground of 10 mm elements 0.5 mm early. Results do not change.
- **`Shell3` in a solver with `dtype=torch.float32`** is refused in the set-up, with what is supported. With tabulated hardening it stopped in the first increment with an error of torch.
- **A run whose energies are not finite ends with an error** (`NotFiniteError`, with time and increment) at the next history row, frame or restart file, or at its end. It went on to the end time and was reported as finished. The run folder has the state
  `failed` and all rows; the last good restart file stays, `save_restart` refuses such a state. In a batch only the design concerned fails, all processes of a decomposed run stop. `StopCriteria` ends a run as before, with its reason.
- **Input that is not finite is refused in the set-up**, with the name of the array and the first index (`crashproof.explicit.finite`): coordinates, initial velocities, masses, loads, amplitudes, motions, thicknesses, constants of materials,
  contacts and hooks; in Abaqus decks with the keyword, its line and the item. A nan in one load gave a run that reached its end after a few increments, or looked healthy. Limits that are infinite on purpose (no failure strain, a tie that does not
  break) stay allowed.
- **The contact search in torch** (set-up of `Type25` and `Type24`, every search of `EdgeContact`) took more than 100 GB when one node was far away or one segment or edge very large. The few large ones are now in a list beside the grid. The pairs
  and their order are the same.
- **A deleted solid that was pressed flat made the forces of its nodes NaN**, and with them the whole model (`Hex8R`, `Tet4`, `Tet10M`, `Penta6`, `TShell8`; in the torch, CPU and CUDA versions). An eroded element goes on moving
  with its nodes; when it had no volume left, the rotation of its axes could not be found and zero stress times NaN was added to nodes that living elements share. Deleted elements now keep the unit rotation. Results of runs that did not
  end in NaN keep every bit, and the step costs the same.
- **A removed truss or beam whose two nodes met made their forces NaN**, and with them the whole model (`Truss`, `Beam`, `FibreBeam`; torch, CPU and CUDA versions): both nodes pressed on one wall, for example. Such an element now keeps
  its last length and direction. All other results keep every bit.
- **Layered shells of more than some two million elements**: the position of a point in the arrays of stresses and states was computed with 32 bits (`Shell4`, `ShellQEPH`, `Shell3`; CUDA, and on the CPU all plies but those of
  `PlyDamage`). With 32 points of 27 states it was wrong from element 2 485 513 on, with 16 points from twice as many; nothing checked it. Smaller blocks are not concerned.
- **Johnson-Cook hardening with the exponent zero** (`JohnsonCookHardening(n=0)`, flow stress a + b) began to flow at a in the vector loops of the shells on the CPU, and in the compiled `Shell4FI`. A sheet of `ShellQEPH` differed by 4 %
  of its largest nodal force from the torch block. Other exponents are not concerned; decks of Radioss read n = 0 as 1.
- **The page of the fuselage drop test is written anew from runs with the repaired ties and contact law** (`doc/source/fuselage_drop.rst`): two runs of 300 ms in crashproof, on a GPU and on a CPU, beside Abaqus in double and single precision.
  Crush, peak force and the vibration after the impact agree now; the plastic work is 1.8 % too low, 15 times the scatter between equal runs, and the cause is not known. `drop_5fr.py` compares the means of two pairs of equal runs.
  The ground force is compared at its first plateau (7 % higher) and at the minimum before its peak (98 against 139 kN, 29 % lower), by a rule without a chosen time, and the largest difference of the curves is named (42 kN at 61 ms). The page compared
  it at 48 and 58 ms (+13 %, -13 %) and missed the largest difference.
- **What two small models cut out of the fuselage deck say** (`verif/crash/fuselage_drop/strut.py`, section "One strut and one frame bay" of the page): the energy that Abaqus creates in the drop is that of the mass it adds at ties surface to surface
  (6.6 kg, on the clips as much as they weigh), and this mass explains why the clips take 3 % less plastic work here from the start. A single strut folds as in Abaqus; why the struts of the drop fold earlier is still open.
  `run_drop.py --tie-mass 1` runs a deck with that mass.
- **`set_step_bound` failed with an `AttributeError` for a solid whose material has a failure model** (`FailureMaterial`). The wrapped material now decides, as the documentation says.
- **Decomposed runs with the contact stiffness that follows the increment (`istf=8`, `increment_penalty`: every Abaqus deck with general contact) were wrong.** A process knew only
  its own elements and pairs: the frequency of the elements counted as zero, which made the contact up to three times too stiff, and pairs of other processes at a node were not counted in
  its load. Both now come from all processes, and the result is that of one process. Runs in one process and other contacts do not change.
- **Contact stiffness that follows the increment (`Type25(istf=7)`, `istf=8`, `EdgeContact(increment_penalty=True)`) with increments given by the caller.** `solver.step(dt)` did not evaluate the
  increment of the model, so these contacts kept the stiffness of the first one. **Wrong before**: runs that call `step(dt)` with their own increments, with a time step that changes (nodal time step, shells on
  the current geometry); up to 16 % in the displacements of a small model. `run()`, `step()` and `step(solver.next_dt())` were right. In a batch with a common increment, `istf=7` took the
  increment of the batch in place of that of the design (0.5 % there), and `istf=8` that of a design without its `RayleighDamping` (increment 7 % too long); `view.dt_own` now has the damping in it.
  The stiffness of the other contacts does not depend on the increment; their results do not change.
- With the reproducible sums switched on (`FEX_DETERMINISTIC=1`, off by default) a `Section` through blocks in torch stopped a run on a GPU with an
  error.
- With conventional mass scaling (`dt_min_target`) and `RayleighDamping` the time increment shrank in every increment, without end. The damping now
  reduces the constant increment, `solver.dt_const`, once per increment. Such runs need fewer increments and their results change; without damping
  nothing changes. A restart file of an earlier version continues with the right increment.
- A `Spring4` or `Spring13` with damping on a node that the start of the run moves (the master of a rigid body) gave velocities of 1e300 in torch;
  the compiled springs were right.
- A `CohesiveContact` listed before the fasteners or shells of a model stopped the set-up with an error.
- **Wrong results without a message** in decomposed runs in the device-time mode with beams, trusses or springs whose nodes several processes
  share: their time steps were left out, and their forces were evaluated with a wrong increment. In one test 97 of 131 arrays were wrong. Runs in one
  process and decomposed runs in the default mode were right.
- Probes of the work, the number of nodes in contact or the mass in contact of a rigid wall read 0 in the output of a decomposed run.
- TYPE7 with `igap=3` and `percent_mesh_size` 0 had gaps that are not numbers. It now takes the default 0.4 of the Radioss Reference Guide.
- The energy of undamped elastic beam frames in large rotations grew: by 37 % in 3000 increments in one test lattice with the settings of `B31`
  decks. The curvature increments are now taken on the axes in the middle of the increment, and the axial strain is exactly `ln(L/L0)`; before,
  a bar in vibration also built up a compressive force that the energy balance did not show.
- `Beam(rotary_inertia='section')`, an option of Python models that no reader uses, was unstable at its own time step. The step now follows
  from the deformation modes of the element with this inertia, and is smaller. The default inertia and its time step are unchanged.
- Run folders and VTK files failed for decks with gravity (`/GRAV`) or a cap of the time increment (`/DTIX`, or the one of an Abaqus deck).
- A batch of designs with gravity (`/GRAV`) stopped with an error when it was built.
- A `Load` that lists a node twice is refused. Only one of its values acted before.
- Two equal runs on a GPU start from equal nodal masses. Before, the last bits could differ from run to run.

### Added

- **RBE2 (kinematic couplings) and the gravity of decks have compiled versions**, and the largest increment of a deck runs in the device-time mode (`fused_rbe2`, `fused_gravity`; `fuse_rigid` and
  `fuse_model` switch them). 30 RBE2 of 200 nodes: 34.1 to 1.4 ms per increment on one thread. The module `rigid_cuda` has to be built anew; it has not run on a GPU.
- `verif/crash/fuselage_drop/run_drop.py` and `flying_v/run_drop.py` take `--device-time` and `--graph`, which refuse a model with a part in torch by its name. Decks with general contact are still refused (`istf=8`).
- **Drop test of a fuselage section with seats** (`verif/crash/flying_v`): driver with restart, histories with the names of the Abaqus deck, reader of the .odb and comparison. For its decks the reader takes `AXIAL` connectors with both nodes at
  one place, node names `INSTANCE.NUMBER` in `*ELEMENT` of the assembly, `TEMPERATURE` of `*SHELL SECTION` (ignored) and materials that no section uses.
- **Connector sections with the same type, constants and axes are one block**: 30 seats cost 160 ms per increment less.
- **`model_from_abaqus(coupling_added_mass=True)`**: the mass that Abaqus/Explicit adds to nodes of several distributing couplings, 0.3266 of their own for each after the first (observed).
- **Closed chains of ties** (skin to spar, spar to frame, frame to skin) are opened by penalties at the last tie of the deck that takes part, with a line in the report. They were refused.
- **Abaqus connectors outside `*FASTENER`**: `CONN3D2` with `CARTESIAN`, `CARDAN`, `ROTATION` (or the first with one of the others), linear elasticity and damping, also with both
  nodes at one place, as a new block `crashproof.explicit.connector.Connectors` (torch and compiled). Other connection types are refused by name. `*DLOAD, GRAV` takes point masses in its element set.
- **An increment from the assembled mesh of the solids** (`crashproof.explicit.global_step.set_global_step`), off by default: a Lanczos iteration finds the largest frequency of the elastic stiffness, bulk viscosity and
  hourglass control of all `Hex8R`, `Tet4`, `Tet10M` and `Penta6` with elastic or Johnson-Cook J2 points about every 200 increments, a bound of its growth follows the mesh in between, and contacts in reach and blocks without mass
  add their stiffness. The increment is 1.6 times as long on a mesh of equal cubes and 1.8 times on tetrahedra, for the same energies. Not with mass scaling, batches or decomposed runs; not run on CUDA yet.
- **Every solid runs in vector loops on the CPU**: `Hex8R` with all settings (`gradient='centre'`, the Radioss Isolid 1, 2 and 24, foam and honeycomb), `Penta6` and `TShell8`, and tabulated hardening, failure criteria, foams, hyperelastic and
  viscoelastic points, which took one element at a time before. An increment takes 2 to 7 times less time for these (`Tet4` with foam 1.2 times). `Hex8R` and `Tet4` that were vectors already gain 1.2 to 1.4 times, `Tet10M` up to 1.15. Results are the same to round-off, and to the bit on each instruction set.
  `verif/crash/solid_speed/features.py` measures each combination.
- Models without rotations no longer carry them through the compiled loops of the nodes.
- **A warning for a contact that gives out energy** (`crashproof.explicit.contact_audit.ContactWork`): the energy balance hides this fault. Every history row of `AgentOutput` compares the energy of each contact with that of the model; below -5 %
  there is one warning for each contact, with name, time and size, and the event `contact_energy`. No additional reading from the device. `contact_work_limit` changes the limit, 0 switches it off. `solver.contact_energies` has the energies.
- `energies.rst` explains why the balance can be wrong by 20 % after a hard impact although no energy is created: vibration near the highest frequency of the mesh.
- **Times beside OpenRadioss on the CPU** (page "CPU against OpenRadioss", `verif/crash/cpu_openradioss`): solids, tetrahedra, laminate, shells, contact and ties with the same decks, on 8 processors and on one, with a check
  that both codes compute the same.
- **A drop deck of Abaqus/Explicit as a deck of OpenRadioss**: `verif/crash/fuselage_drop/or_drop.py` writes nodes, shells, ties, contact, gravity and start velocity of the
  model that crashproof reads from the `.inp`, for runs of both programs side by side, and collects the curves of the runs. Its head lists what the two programs do not share.
- **The fully integrated shell `Shell4FI` (`S4` of Abaqus decks) runs compiled** with elastic and J2 materials, alone or with failure criteria, and 1 to 15
  points through the thickness: 30 to 50 times faster than in torch on a CPU, and with Johnson-Cook plasticity faster than `ShellQEPH`. `fuse_model` switches it by
  default. Layered sections and anisotropic sheets on this shell stay in torch. The CUDA kernel equals torch in its 69 tests on an A100.
- `shear_factor='section'` in `Shell4`, `ShellQEPH`, `Shell4FI` and `Shell3`: transverse shear stiffness of a layered section from its plies, in two
  directions, with a time step that stays stable when a bending or shear mode of a thick sandwich governs.
- Layered shells with `ElasticPlaneStress` plies (foam cores) run compiled, about ten times faster than before.
- **Worked example** `notebooks/ex_sandwich_fasteners.ipynb`: natural frequencies and strength of a bolted sandwich panel.
- **Natural frequencies of models with joints.** `lowest_modes` now takes springs, spring joints, fasteners, ties with rupture, cohesive contacts,
  RBE3 and locked pretension sections. The messages for what stays refused say why and what to do.
- **Delamination and core shear in the strength assessment.** `Rule('interlaminar', dict(S13=, S23=))` checks every interface of a layered shell
  and the interior of its plies, `Rule('core_shear', dict(S=), material=foam)` the core of a sandwich. The distribution of the
  transverse shear through the section comes from equilibrium (`crashproof.explicit.interlaminar.TransverseShear`, Rolfes and Rohwer 1997).
  Solid and cohesive elements also get a through-thickness tensile stress (`ZT`). The strengths are input: without them `not_assessed` of the
  summary now has an entry for each laminate. New keys in the summary: `interface`, `zeta`, and `check` in `not_assessed`; new field
  `element/RF_interface`. A note names sandwich sections whose shells are too stiff in transverse shear and the `shear_factor` that corrects it.
General explicit solver (`crashproof.explicit`)

- Explicit integration with six degrees of freedom per node, energy balance, conventional and selective mass scaling
  (`/AMS`), damping, sensors, stop criteria and bit-for-bit restart.
- Shells (Belytschko-Lin-Tsay, QEPH, fully integrated, triangles, layered composites), solids and solid-shells, tetrahedra, wedges, cohesive
  elements, beams, trusses, springs and joints.
- Beams: resultant (`Beam`), integrated over the section (`FibreBeam`) and three-node (`QuadraticBeam`, Abaqus `B32`), all with released ends,
  Johnson-Cook failure, hand-over of a preloaded state and decomposed runs.
- Metals, elastomers, foams, honeycomb and composites with failure and damage.
- Device-time mode and CUDA graphs for models with nodal loads, gravity, follower pressure, prescribed velocities and displacements, rigid
  walls of all shapes, damping and relaxation, bolt pretension, sensors, stop criteria and conventional mass scaling
  (`crashproof.explicit.device_loads`). The host looks at a sensor only when it may switch a contact or end the run. Batches of designs take
  them too, except pretension. On CUDA such models now use the device-time mode by default,
  so their results change by round-off; `CrashSolver(device_time=False)` gives the earlier mode.
- Rigid bodies, RBE2 and RBE3, tied interfaces, fasteners, bolt pretension, rigid walls, and penalty contact with friction (TYPE7, TYPE11, TYPE24,
  TYPE25, cohesive contact).
- Start from residual stresses, geometric imperfections or the state of an implicit run.
- Readers of OpenRadioss and Abaqus/Explicit decks, which refuse what they cannot reproduce and list every approximation.
- A torch reference and compiled versions for CPU and CUDA of the most used parts, with the same results to round-off. Line elements
  included; `fuse_model(model, lines=False)` keeps those in torch.
- Spot welds and fasteners have compiled versions (CPU and CUDA): `TiedType2Rupture`, `Fasteners`, also with pretension, and springs and
  dashpots without mass. `fuse_model(model)` switches them, so that models with them can use the device-time mode and CUDA graphs; their
  results change by round-off.
- `CohesiveContact` has a compiled version too (CPU and CUDA), with the `Type7` between the released layers, given or automatic. On the CPU it
  takes 6 to 14 times less time than in torch. In decomposed runs this contact is now divided among the processes, and the device-time
  mode takes such models.
- TYPE7 and TYPE24 contacts have compiled versions (CPU and CUDA). `fuse_contacts(model)` now switches them as well as TYPE25, so results of
  such models change by round-off, and on CUDA they use the device-time mode by default. `fuse_contacts(model, report=[...])` lists the
  contacts that stay in torch, and why.
- Decomposed runs on several processes or GPUs, for models that do not fit in the memory of one.
- Run folders in JSON and HDF5 with quality checks, and VTK files.
- Design checks: reserve factors with their envelope over time (maximum stress, maximum strain, Tsai-Wu, Hashin, Puck, von Mises;
  `AgentOutput(strength=...)`), a verdict on whether a run is quasi-static (`AgentOutput(quasi_static=True)`), and the lowest natural
  frequencies at the current state (`crashproof.explicit.modes.lowest_modes`). Not for decomposed runs; the frequencies not in batches.
- Design studies, `python -m crashproof.study`: designs, runs in several processes or job arrays, tables, effects, response surfaces and Pareto
  fronts.
- TYPE7 contact warns at the start when nodes already penetrate without a treatment (`inacti` 0), and when the gap is larger than the elements,
  as in the self-contact of shells thicker than their edges, where the run may diverge.
- `BatchSolver`: several general models in one run with a common time increment and a run folder per design. It pays off for small
  models on a GPU; on a CPU separate processes are faster.
- `BatchSolver(device_time=True)`: every design has its own time increment, end time and safety factor, as in a run of its own, and the compiled
  contacts of the designs are evaluated together. `cuda_graph=True` adds CUDA graphs. For compiled models without hooks on the host;
  this mode is the default on CUDA when all designs support it (`device_time=False`: one increment for all, as before). Design studies choose with
  the run option `batch_mode`. With graphs, 16 small designs on an A100 slice take 3.5 to 12 times less time per design than one alone.

Coupon solver (`crashproof.solver`, `crashproof.fused`)

- C3D8 elements with fibre-layer damage and several coupons in one run, compared with Abaqus/Explicit.

Documentation

- Manual, theory notes, verification tables and worked examples; the site keeps the pages of every release.

### Known limits

- `PlyDamage`: matrix tension that starts by the Poisson effect alone (no transverse strain, no shear) does not soften with its fracture energy ([composites](doc/source/composites.rst)).
- Shells tied on solids: the offset of the shell nodes turns with the solid only in ties surface to surface without rotations.
- Contact friction acts at both surfaces, a gap apart, without the couple: the angular momentum is not kept exactly.
- `TYPE25` with its default law and four or more sheets in contact at once, with their nodes in line, can still gain energy at the time step of the elements ([contact](doc/source/contact.rst)); the nodal step or `penetration_jump='shift', crossing='passage'` prevent it.
- A batch has no restart files, and its device-time mode refuses models with TYPE11 contact, which is not compiled.
- Decomposition saves memory, not time: one GPU is faster for every model that fits on it.
- `ROTARY INERTIA` of Abaqus beams: a node has one inertia for all axes, which lowers bending frequencies of short thick beams by up to 5 %.
- Released ends of `B31` and `PIPE31` of Abaqus decks (`*RELEASE`) run in torch, also in a compiled model.
- The torque of open sections at large twist differs from Abaqus; model them with shells where it matters.
