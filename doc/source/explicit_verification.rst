Verification of the general solver
==================================

Every block, material, constraint and contact was verified when it was
added, in three ways: against closed-form or classical solutions where they
exist, against OpenRadioss on decks run by both codes, and against
Abaqus/Explicit for the elements that Abaqus has. The scripts are in
``verif/crash/`` (one folder per feature, ``run_rad.py`` for decks and
``from_radioss_verif.py`` to rerun all of them) and the unit tests in
``tests/``; the run outputs are kept outside the repository.


How the comparisons are made
----------------------------

**OpenRadioss.** The reference is the OpenRadioss release
``latest-20260615``, run on one thread by the verification scripts, on our
own decks and on decks of the public QA tests. The QA tests themselves check
only one line of global energies at the last cycle, with tolerances of
6.6e-4 and, for contact tests, 10-21 %; the comparisons here use the whole
time histories (``/TH``) instead: energies, rigid-body and interface forces,
section forces, nodal displacements and element stresses. Unless stated
otherwise a number is the largest difference over the time history divided
by the largest absolute value of the OpenRadioss history, taken over the
quantities compared (quantities that stay at round-off level in both codes
are left out); a range covers several cases. Decks that use a
convention of :ref:`explicit-conventions` are run with it.

**Abaqus/Explicit.** Single elements and small models with the same mesh,
material and loading, compared on the time histories of forces,
displacements and energies.

**Closed form.** Patch tests, rigid-body motions, energy and momentum
conservation, analytic solutions and the classical benchmarks.


Shell elements
--------------

.. list-table::
    :header-rows: 1
    :widths: 22 48 30

    * - Element
      - Case
      - Agreement
    * - :class:`~crashproof.explicit.shell4.Shell4` (``Ishell`` 1, 4)
      - single elements: membrane, bending, twist, hourglass modes, rigid
        rotation
      - 1e-7 to 4e-6 (OpenRadioss)
    * -
      - clamped plates
      - 5e-7 (OpenRadioss)
    * -
      - plastic plate (J2 Johnson-Cook), with the OpenRadioss conventions
      - 1e-4 (OpenRadioss)
    * - :class:`~crashproof.explicit.shell4.ShellQEPH` (``Ishell 24``)
      - single elements, elastic; plastic
      - 2e-7 to 7e-6; 2e-6 to 2e-4 (OpenRadioss)
    * -
      - plastic plate, with the OpenRadioss conventions
      - 2.4e-5 (OpenRadioss; 1.1e-2 with the solver's own variants)
    * -
      - square tube, 42.43 mm, 384 shells, 10 mm of crush without contact
      - internal energy 2.0e-5, external work 1.6e-5; peak force 89,260.5
        against 89,258.3 N, mean force 44,244.0 against 44,243.6 N
        (OpenRadioss); the same tube with ``Ishell 1``: 3.6e-6
    * - :class:`~crashproof.explicit.shell3.Shell3` (``Ish3n`` 1, 2)
      - small models
      - 1e-7 to 7e-6 (OpenRadioss)
    * -
      - QA deck ``COQUES3N/ct3a`` (40 triangles, Johnson-Cook)
      - 4e-6 (OpenRadioss)
    * - :class:`~crashproof.explicit.shell4fi.Shell4FI` (``Ishell 12``)
      - six rigid modes, no hourglass modes, patch tests
      - exact (tests)
    * -
      - MacNeal-Harder benchmarks
      - 0.90 to 1.00 of the reference solutions
    * -
      - single elements, elastic; J2 Johnson-Cook
      - 3e-7 to 9e-7; 5e-7 to 4e-3 (OpenRadioss)
    * -
      - tubes, peak force
      - 3e-5 to 3e-4 (OpenRadioss)
    * - layered sections in all shells
      - laminates against classical lamination theory, distorted meshes;
        QEPH laminate in bending
      - 1e-10; 1e-5
    * -
      - ``/MAT/COMPSH`` plies through the 4-node shell
      - 2e-7 to 9e-7 (OpenRadioss)
    * - compiled shell blocks with layered sections
        (:mod:`~crashproof.explicit.fused_shell`)
      - orthotropic and Tsai-Wu (``COMPSH``) plies, QEPH and ``Ishell`` 1/4:
        single elements and plates through damage, plastic-work failure and
        erosion by every ``Ioff`` rule and ``P_thick_fail``
        (``verif/crash/fused/check_composite.py``, about 170 cases)
      - 3e-13 CPU, 2e-13 CUDA (torch blocks)
    * -
      - ``SANDWTHICK2`` deck; crash tube of 30,744 ``SH_COMP`` shells (TYPE25
        contact, rigid impactor), 1500 increments
        (``check_composite_decks.py``); one increment of the layered blocks
        from the same state along a run of a weak-ply version that damages
        and erodes 2,730 shells (``--onestep``)
      - 2e-13; 1e-11 CPU (on CUDA 2e-12 after 1000 increments, the level of
        two torch runs, whose scatter additions are not ordered); 1e-15 CPU
        and CUDA
    * - compiled shell blocks with PlyDamage plies
        (:mod:`~crashproof.explicit.fused_shell`)
      - single elements of ``verif/crash/composite_damage`` per mode (Hashin
        ft, fc, mt, mc, shear; Puck modes A, B, C), load-unload-reload to full
        damage, viscosity per mode, ``dmax``, tensor shear, QEPH, immediate and
        progressive deletion, histories in lockstep
        (``verif/crash/fused/check_plydamage.py``, 21 cases)
      - 3e-13 CPU, 4e-13 CUDA (torch blocks)
    * -
      - [0/45/-45/90]s double-notched laminate, 504 shells, to fibre failure
        (20,545 increments): one increment of the block from the same state
        every 50 increments (``--onestep 50``); full histories
      - stresses, state, forces 2e-15 CPU; histories 2e-10 Hashin, 1e-8
        Puck (round-off grown through the damage thresholds)
    * -
      - composite crash tube of 30,744 shells with PlyDamage plies (weak
        plies, random initial velocities; ``tube_plydamage.py``), 300-400
        increments with damage: histories; one increment of the layered blocks
        every 5 increments
      - histories 2e-11 CPU, 5e-11 CUDA (ALLDMD equal to 6 digits); one
        increment 8e-16 CPU
    * - compiled shell blocks with CCF3DPlaneStress plies
        (:mod:`~crashproof.explicit.fused_shell`)
      - single elements of ``verif/crash/composite_damage`` per mode (ft, fc,
        mt, mc, shear) to full damage and deletion, viscosity, ``dmax``,
        characteristic length, QEPH, laminate with orthotropic plies; 8
        sections (CCF3D alone, ``P_thick_fail``, ply count, length, viscosity,
        sandwich, two materials, CCF3D with PlyDamage, Tsai-Wu and orthotropic
        plies) on the shell cases of ``check_composite.py`` and impulse plates
        to damage and erosion (``verif/crash/fused/check_ccf3d.py``, 13 + 249
        cases)
      - singles 4e-14 CPU; shell cases 1.5e-13 CPU; state variables 7
        (:math:`d_3`) and 16 (fracture-plane angle) excluded: they follow the
        sign of round-off under :math:`\sigma_{33} = 0`, without effect on
        the stress
    * -
      - [0/45/-45/90]s double-notched laminate to fibre failure (21,010
        increments, 46 deleted; with orthotropic 90-degree plies and
        viscosity 20,567 increments, 8 deleted): histories; one increment of
        the blocks from the same state every 50 increments (``--onestep 50``)
      - histories u 5e-9, energies 1e-8, damage 1e-6, same deleted elements
        (round-off grown through the damage thresholds; mixed laminate
        6.5e-12); one increment: stresses, state, forces 1e-14, internal
        moments 1.5e-10 (relative to their largest value)
    * - compiled shell blocks with FLD failure
        (:class:`~crashproof.explicit.failure.FLDFailure` in a
        :class:`~crashproof.explicit.failure.FailureMaterial` on J2 points)
      - plate impulse of QEPH and Belytschko-Tsay shells torn by the forming
        limit: ``Ifail_sh`` 1, 2, 3, ``P_thick_fail`` by count, two criteria
        (engineering abscissae), ``charlen_current``, rate term ``vp = 2``,
        drilling (``check_cases.py --variants``, the ten ``+fld`` cases,
        whole runs in lockstep)
      - 7.8e-15 CPU (all 16 elements deleted at the same increments where
        the limit is reached); CUDA (A100 slice): three cases against torch on
        the GPU within 1e-11 (``test_fld_cuda``), same deletions
    * -
      - composite crash tube of 30,744 shells with CCF3D plies (weak plies,
        random initial velocities; ``tube_ccf3d.py``), 300 increments with
        damage to d6 0.78: histories; one increment of the layered blocks
        every 25 increments
      - histories 2.4e-11 CPU, 5.2e-11 CUDA; one increment 7e-16 CPU and
        CUDA
    * -
      - time per increment of the CCF3D tube, torch against the compiled
        layered blocks and the full compiled model (``tube_ccf3d.py --mode
        time --blocks``; deck strengths / weak plies with damage)
      - CPU 1 thread: layered-block forces 804 -> 63.5 ms / 2,793 -> 618 ms,
        increment 4,432 -> 113 ms / 4,562 -> 187 ms (full model); A100 MIG
        1g.10gb: forces 53.2 -> 2.96 ms / 70.5 -> 6.13 ms, increment 265 ->
        5.19 ms / 279 -> 6.46 ms; PlyDamage tube unchanged by the ply buffer
        (5.04 ms before, 5.07-5.09 ms after) (logs ``tube_ccf3d_cpu_1074842.txt``,
        ``gpu_more_2203026.txt``)
    * -
      - unchanged results of the layered blocks that compiled before (ply data
        moved from the kernel arguments to a device buffer):
        ``bitwise_shell.py``, all ``check_composite``, ``check_plydamage`` and
        shell cases, old (31cd578) against new build
      - bitwise equal CPU (241 cases, 6,177 arrays)
    * - compiled shell blocks with tabulated, heated and failing J2 materials
        (:mod:`~crashproof.explicit.fused_shell`, *General failure*)
      - 39 materials on a QEPH and a Belytschko-Tsay plate
        (``verif/crash/fused/check_shell_fail.py``, 78 cases, up to 300
        increments): TabulatedJ2PlaneStress (one and three rates, both return
        maps, ``iplas`` 0, tension failure), Johnson-Cook with adiabatic
        heating, FailureMaterial with every criterion of
        :mod:`crashproof.explicit.failure` alone and combined (``ifail_sh``,
        thickness fraction and count, size functions, fading, current length),
        DuctileDamage (three initiations, displacement and energy evolution,
        both combinations, viscosity, ``dmax``, no deletion), and up to six
        criteria on one material
      - CPU, whole runs against torch (``fused/shell_fail_cpu_1075591.txt``):
        same deleted elements, 4.3e-11 in the worst case (a stress of
        ``q_ftab3_band``; its resultants 8e-15), most cases 1e-15 to 1e-14;
        one increment from the same state 4.8e-15 (torch against torch with a
        1e-15 perturbation 3e-15 to 7e-15); plastic and damage energies
        (``edis``, ``edmd``) included. CUDA (A100 slice), every second case
        against torch on the GPU (``fused/shell_fail_cuda_2218346.txt``):
        same deleted elements, 6.7e-11 in the same worst case, all others
        3e-13 or less
    * -
      - tensile strip with a hole, 3,920 QEPH shells, Johnson-Cook hardening
        with DuctileDamage, 100 increments in lockstep
        (``fused/shell_fail_coupon_sens_1075616.txt``)
      - one increment from the same state 1e-15 (moments 5e-14); over the run
        round-off grows, also in torch: displacements 9.0e-9 compiled, 3.9e-9
        torch against torch with a 1e-15 perturbation. Not caused by the
        damage: a material without damage does the same; tabulated hardening
        stays at 6e-16. The cause is the explicit rate term
        (:doc:`metals`)
    * - compiled ``Shell3`` with every compiled material, and compiled
        anisotropic sheet plasticity on ``ShellQEPH``, ``Shell4`` and ``Shell3``
        (:mod:`~crashproof.explicit.fused_shell`)
      - the pulled plate of ``check_shell_fail.py``, 116 cases, up to 300
        increments (``verif/crash/fused/check_shell3_aniso.py``): triangles
        with elastic, Johnson-Cook, tabulated and heated J2, all failure
        criteria, ductile damage and layered sections (orthotropic,
        Tsai-Wu, PlyDamage, ccf3d), ``ish3n``, ``lumping``, one point, Simpson's
        rule and time-step deletion; Hill, Barlat 1989 and Yld2000-2d with
        every hardening, strain-rate definition and return, softening,
        a variable modulus, alone and with four FailureMaterials; meshes of
        ShellQEPH and Shell3
      - CPU against torch (``fused/shell3_aniso_cpu_run_1075643.txt``): same
        deleted elements, 3.1e-13 in the worst case; one increment from the
        same state 7.3e-15 (torch against torch with a 1e-15 perturbation up
        to 1e-14).
        CUDA (A100 slice), every second case, 150 increments, against torch
        on the GPU (``fused/shell3_aniso_cuda_2219370.txt``): same deleted
        elements, 1.9e-13 or less
    * -
      - strip with a hole, ShellQEPH, Yld2000-2d (``time_shell_fail.py``), 80
        increments in lockstep
      - one increment from the same state 1e-15 (stresses and hourglass
        stresses); over the run the displacements separate from torch by 4e-9
        (1,400 shells) and 6e-6 (3,920), torch against torch with a 1e-15
        perturbation 3e-10 (1,400): round-off that reaches the hourglass
        control of ShellQEPH, whose reduction in the plastic range switches
        on and off; with Barlat 1989 the strip stays at 5e-16
    * - compiled ``Shell4FI`` (:class:`~crashproof.explicit.fused_shell.FusedShell4FI`)
      - the pulled plate of ``check_shell_fail.py``, 64 cases, 300 increments (``verif/crash/fused/check_shell4fi.py``):
        elastic, Johnson-Cook, tabulated and heated J2, tension failure, all failure criteria, ductile damage; 1, 3, 4, 5, 11 and
        15 points, Simpson's rule, every option of the block, time-step deletion
      - CPU against torch: same deleted elements, 1.3e-12 in the worst case, displacements 5e-14 or less. CUDA (A100): the 69 tests
        of ``test_fused_shell4fi.py`` pass
    * -
      - square tube crushed by 19 mm between its ends, 640 elements, 3,000 increments, plastic strain up to 0.92 (``check_shell4fi.py
        --tube 3000``)
      - one increment from the same state 3.5e-15 or less (every 250 increments). Over the run the displacements separate from
        torch by 9e-12 before the first fold and 2e-5 after it, the internal energy by 2e-6; two compiled runs whose
        start differs by 1e-15 separate by 1e-11, 4e-5 and 1e-6: the folding amplifies round-off
    * -
      - blocks of 1 to 21 elements with SSE2, AVX2 and AVX-512 and 1, 3 and 4 threads; every element alone; increment as a tensor;
        restart (``tests/test_fused_shell4fi.py``)
      - the same bits
    * - compiled loops over the nodes (:mod:`~crashproof.explicit.fused_step`)
      - plate of ``Shell4`` with supports, prescribed velocities and displacements, forces and moments: 120 increments of 64 elements, 8 of 4,900, with
        1, 3 and 4 threads; restart (``tests/test_fused_step.py``)
      - motion, reactions and time increments of torch bit for bit; ``ALLKE`` and ``ALLWK`` within 1e-13 of the energies, equal for any number of
        threads; element energies equal
    * - contact pairs that can touch (:mod:`~crashproof.explicit.near_contact`; TYPE25, TYPE24, edges)
      - 147 free squares and 60 chains or strips that fly through each other, 500 and 600 increments, with friction, both jump laws, both crossing rules, solid
        faces, hand-overs between edges, a history changed from outside; the models of ``tests/test_fused_contact.py``; 1 and 3 threads (``tests/test_contact_near.py``)
      - motion, forces, stiffnesses and history of all pairs bit for bit; energies within 1e-11, equal for any number of threads. With the bound of the motion cut
        to a fifth, 23 of the 28 comparisons fail
    * - shared capacity of the nodes in compiled loops (``csrc/fex_contact_share.h``)
      - strips of shells with nodes and borders, sheets, chains of edges: every sharing of 400 increments in torch and compiled; 1 and 3 threads; restarts between the first two increments of a
        pair in torch, compiled and from torch to compiled, and in two processes (``tests/test_contact_near.py``)
      - stiffnesses and penetrations within 1e-13, the same pairs; equal bits for any number of threads and after a restart
    * - search of the contact pairs on the CPU (``csrc/fex_contact_search.h``)
      - all models of ``tests/test_fused_contact.py`` and ``tests/test_fused_contact7.py`` (TYPE25, TYPE24, TYPE7) at two times and three margins; 300 faces from 0.03 to 30 in size,
        solid and shell (``tests/test_contact_near.py``)
      - the lists of the grid search of the GPU, pair for pair
    * - gain with threads (:ref:`performance-threads`): sums of the contact without lists, tied pairs left out in the search, prescribed dofs and small ties on several threads
      - four tubes with sections, ties and contact, 7,360 shells, 150 increments on 1 and 3 threads; the search with and without the ties; 15,000 prescribed dofs against a loop over them
        (``tests/test_thread_scaling.py``); the models of the benchmark before and after, on 1 to 8 threads (``verif/crash/cpu_threads/bench.py``)
      - the same bits
    * - vector loops of ``Hex8R`` and of the points of ``Shell4``, ``ShellQEPH``, ``Shell3``; damaged plies
      - distorted blocks that flow, 60 increments, five settings of ``Hex8R``, three hardening laws with 3 and 9 points, 13 plies with Hashin and Puck damage through all modes; each instruction set and the
        loop for one element, and 25 ``Shell4`` in three orders, some of them deleted (``tests/test_vector_loops.py``); against torch ``test_fused_solid.py``, ``test_fused_shell.py``, ``test_fused_shell3.py``
      - the same bits for SSE2, AVX2 and AVX-512, and for a ``Shell4`` whatever elements are beside it; plies: also those of the scalar loop; else 1e-10 or less from the loop for one element after 60 increments; 1e-12 or less from torch in the cases
        of one element
    * - elements without extent, and indices of large blocks
      - deleted solids pressed to a plane, a line or a point, and a run in which a layer erodes and is pressed flat (``tests/test_flat_deleted_elements.py``); removed trusses, beams and springs whose
        nodes meet (``tests/test_removed_line_elements.py``); points of layered shells with element numbers up to 2e7 (``tests/test_large_shell_blocks.py``)
      - no force from the deleted element, all states finite, the neighbours as without it; the same bits as for element 0
    * - compiled foams and honeycombs on ``Hex8R``, ``Hex8RAxes`` and ``Tet4``
        (:mod:`~crashproof.explicit.fused_solid`)
      - 38 cases (``verif/crash/fused/check_foam.py``): a distorted element and
        blocks of 36 bricks or 216 tetrahedra pressed, sheared and released;
        TabulatedFoam with ``iflag`` 0 to 4, unloading and rate curves, rate
        filter, both strain measures, the stiffening branch; Honeycomb with
        each abscissa of the curves, curves on two directions only, failure
        strains, small strain and the axes of every kind
      - CPU against torch (``fused/foam_cpu_run.txt``): same deleted elements,
        1.3e-12 or less over the run; one increment 1.4e-14 or less.
        CUDA (A100 slice, ``fused/foam_cuda_2219370.txt``) 7.1e-14 or less
        in 150 increments
    * - time-step deletion of the four-node shells
        (:func:`~crashproof.explicit.shell4.set_dt_delete`), torch and
        compiled
      - aluminium plate impulse, QEPH and Belytschko-Tsay, 150 increments,
        threshold between the initial and the smallest element time step
        (``tests/test_dt_delete.py``): deleted elements, increment never below
        the threshold, histories
      - same deleted elements; u, dt, states < 1e-12 CPU
    * - per-element time-step deletion (``set_dt_delete(per_element=True)``),
        torch and compiled; ``Shell3`` and ``Shell4FI`` deletion
      - plate impulse QEPH and Belytschko-Tsay, ratio between the smallest
        and the initial element time step; a crushed element whose width
        closes (``tests/test_dt_damaged.py``)
      - threshold `r\Delta t^0_e` to 1e-15; same deleted elements, u, dt
        < 1e-12 CPU; the closing elements are deleted
    * - time step on the damaged moduli
        (:func:`~crashproof.explicit.shell4.set_dt_damaged`), torch and
        compiled
      - ratio against a NumPy evaluation; single crushed elements (Shell4,
        ShellQEPH, Shell4FI, Shell3), 3,000 increments; PlyDamage single
        elements and laminate of ``check_plydamage.py``; element-alone
        stable increment from the measured tangent stiffness, 5 layups, 4
        damage states, 3 aspect ratios (``dt_damaged_eigen.py``)
      - ratio to 1e-10; no energy growth; compiled = torch < 1e-12 (single
        elements), laminate u 1.5e-9, energies 8e-8, damage 2.4e-7
        (round-off grown through the damage thresholds; one failure flag
        flips an increment apart), same deleted elements; option / exact limit at
        most 1.00 Shell4, 0.88 ShellQEPH, 0.87 Shell4FI
    * - TYPE25 ``penetration_jump='shift'`` (energy-conserving jumps), torch
        and compiled
      - square shell bouncing on a plate while it slides across a thickness
        step (jump and drop, ``tests/test_contact_jump_shift.py``); compiled
        = torch on crumpled sheets and a folding strip
        (``test_fused_contact.py`` ``*_shift``, ``check_cuda.py``)
      - ALLCT = stored energy to 5e-3 of the peak at every increment, initial
        kinetic energy given back (the default law: error > 0.1 of the peak);
        compiled = torch < 1e-12 CPU, 2.7e-12 CUDA
    * - TYPE25 with ``istf=8`` and the jump law of TYPE25 (``jump_shift = False`` on the contact of a deck), torch and compiled
      - plate that falls on a ground, from the start and continued from a restart file of the law ``'shift'`` while in contact (``tests/test_contact_first_touch.py``)
      - normal and weights kept for the sharing of the stiffness are those of the increment, compiled = torch < 1e-12
    * - TYPE25 with shells that start inside each other's thickness, both laws for jumps, torch and compiled
      - web in the thickness of a plate, moving together, without and with a small random motion
        (``tests/test_contact_jump_shift.py``)
      - no force without relative motion; with it the energy given out stays below the kinetic energy of the random motion (``'shift'``
        gave out 1.2e8 there until 2026-12)
    * - TYPE25 ``crossing='passage'`` (nodes at folds), torch and compiled, and
        :class:`~crashproof.explicit.contact_audit.ContactAudit`
      - node that passes the fold line of two plates (60, 120, 150 degrees) within the gap, outside of both; node that does pass a
        mid-surface (``tests/test_contact_crossing.py``)
      - kinetic energy kept to 1e-3 (default rule: changes of 4 to 6 % and a penetration of twice the gap at 120 and 150 degrees);
        pushed back with its velocity to 5e-3; compiled = torch < 1e-11; sum of the audit = contact energy to 1e-9
    * - TYPE25 and TYPE24 with contact on both sides of a sheet, torch and compiled
      - node between two plates less than two gaps apart, both normals of the upper one; three and four sheets of 6 x 4 shells that collide, nodes in line
        and moved; node behind its last mesh (``tests/test_contact_stack.py``); the same with 24 x 16 shells (``verif/crash/contact_stack/laws.py``)
      - kinetic energy at most 1.03 and 1.15 of the start (default law until 2026-12: above 5, contact energy below -10); pushed back with its velocity to
        5e-3; compiled = torch < 1e-10; two sheets, sheets that touch one after the other, and a tube crushed by three quarters: bit for bit as before
    * - :class:`~crashproof.explicit.contact_audit.ContactWork`, the warning for a contact that gives out energy
      - four sheets with an increment that is too long and one that is not; energies of two contacts, with and without device time (``tests/test_contact_stack.py``)
      - one warning and one event with name, time and size; none; equal to the energies of the contacts
    * - drill penalty of :class:`~crashproof.explicit.shell4fi.Shell4FI` (``drill_model='nodal'``), torch and compiled
      - one element with one drill rotation, six shapes; folding tube and channel, both against Abaqus S4 (``tests/test_shell4fi.py``,
        ``verif/crash/shell4/drill_fold.py``)
      - moment per radian to 6 digits; strain energy within 0.1 % before contact and at the end (+1.3 and +2.6 % with ``kinematics='qbat'``, without the penalty -20 % and -12 %)
    * - drill penalty of :class:`~crashproof.explicit.shell3.Shell3` (``drilling``), torch and compiled
      - single S3, S3R and S3RS with drill rotations, five shapes and three thicknesses; folding tube of S3R (``tests/test_shell3.py``,
        ``verif/crash/shell3/drill_abaqus.py``, ``verif/crash/shell4/drill_fold.py``)
      - nodal moments 4e-7 (17 % after a stretch of 30 %); strain energy at 1.8 ms +1.8 %; time step of the element unchanged
    * - deleted elements in the general contact of Abaqus decks (``node_erosion``, ``new_borders``)
      - six scenes against Abaqus (``tests/test_edge_contact.py``)
      - velocities after the impact within 4 %, plates that pass do so in both; one rebound from an intact plate 8 % faster (12 % with the contact point at the border node and the former S4)
    * - contact points of border nodes inside the shell (``border='inside'``), torch and compiled
      - about 40 borders against Abaqus/Explicit 2021 (``verif/crash/contact_border/probe.py``), seven pairs of overlapping plates (``overlap.py``; ``tests/test_border_points.py``)
      - weights within 1e-3 (1e-2 at a slit of 350 degrees) where one node touches; compiled = torch < 1e-13; restart equal in every bit
    * - stiffness of a pair in its first increment, and with the bulk viscosity (``first_touch='shared'``, ``viscous_penalty``); torch, compiled, device time on the CPU
      - Abaqus/Explicit 2021: 32 pairs of overlapping plates whose gaps differ by parts of the way of one increment, plates of 11 sizes with bulk viscosity 0, 0.06 and 0.12, 21 cases in which the plate sets the increment (:ref:`numbers <phase-abaqus>`; ``tests/test_first_increment.py``)
      - stiffness within 2e-5; mean speeds within 10 of 5000 mm/s, before 78; compiled = torch < 1e-12, device time = default mode. CUDA has not run
    * - free borders as bars inside the shell (``EdgeContact(border='inside')``), a node beside a facet, contact thickness of facets and nodes; torch and compiled
      - 18 pairs of plates that meet with their borders and ten sheets on a plate, four with small elements, in Abaqus/Explicit 2021 (``verif/crash/contact_border/borders.py``, :ref:`numbers <borders-abaqus>`; ``tests/test_border_points.py``)
      - first force within 0.01 mm in height and 0.03 mm in place; speeds within 75 mm/s of 5000 (one scene 141); the same pairs pass; momentum 1e-11, no contact gives out more than 4e-4 of the energy; sheets that slide off a border: energy balance 1e-4; compiled = torch < 1e-13. CUDA has not run
    * - transverse shear and rotary inertia of S4 (``shear_field='centre'``, ``rotary='scaled'``), torch and compiled
      - nine deformations and 13 shapes of one element, an elastic and a plastic column (``tests/test_shell4fi_abaqus.py``, ``verif/crash/shell_s4``)
      - energy within 0.4 %, inertia 2e-5, half periods 0.1 %; plastic work of the column 1.1 % too high (0.3 % before): the strains, next row
    * - strains, axes and transverse shear of S4 (``kinematics='s4'``), torch and compiled; a third of the mass of S3R at each node
      - 64 given motions of one element (stretch, shear, bending, twist, spin, 0.3 strain, cycles, skew, warped), 46 plane shapes of the in-plane mode, 17 of the shear mode, 20 motions of 2 x 2 patches with a skew and a warped element, ten elements with the motion of the folding column, nine variants of the column, five triangles, all
        against Abaqus/Explicit 2021 (``tests/test_s4_kinematics.py``, ``tests/test_shell4fi_abaqus.py``, ``verif/crash/shell_s4``)
      - in-plane operator 3e-6; patches: forces 1.7 %, stresses 1.5 % in twist, below 0.5 % else (20 and 33 % before); plastic strain of the ten elements below 0.1 % (0.4 to 2.9 % before); plastic work of the column -0.02 %, of its variants 0.0 to -0.2 % (+0.9 to +4.2 % before); thirds 1e-5; compiled = torch < 1e-10. CUDA has not run
    * - bending waves and increment of sheets of S3R (``Shell3`` of the Abaqus reader)
      - 15 free strips of triangles, `L/t` from 1 to 33, short waves, against Abaqus/Explicit 2021 with the same increments (``verif/crash/shell3/waves.py``)
      - displacements within 0.1 to 1.2 % of the peak, 1.8 to 3.0 % for waves along the short side of cells of 1:3. With the rotary inertia of Abaqus 0.1 to 1.7 %, but worse in thick regular sheets, and the same increment: not adopted. Element increment 4 to 26 % above that of Abaqus before the factor 0.9
    * - contact stiffness from the increment (``istf=8``, ``increment_penalty``), torch and compiled
      - falling plates with twelve moduli against Abaqus/Explicit 2021 (``tests/test_increment_penalty.py``, ``verif/crash/contact_force``); light plate on a stiff ground
        with the increment of the solver (``tests/test_contact_first_touch.py``)
      - stiffness within 1e-5; no energy created (with `E t`: 66 times the energy of the impact)
    * - the same stiffness of single pairs: Poisson ratio, shape, place on the face, several nodes at a face, nodes on faces both ways, borders; torch and compiled
      - nodal contact forces of 86 scenes in Abaqus/Explicit 2021, stored in ``pairs.json`` (``tests/test_increment_penalty.py``, ``verif/crash/contact_force/pairs.py``)
      - sum of the forces within 3e-3 (borders 2 %); single nodes that fall within 5 %, those of the target 5 %, because the force is spread over the face in another way
    * - the same stiffness with ``SCALE FACTOR``
      - 60 of these scenes in Abaqus/Explicit 2021 with 1 and 0.3; a plate that a pressure holds on another one (``tests/test_increment_penalty.py``)
      - Abaqus: the same force over penetration; crashproof: the same stiffness, and the increment stays (before the repair below 1 % of the first one)
    * - friction of the same contact (stiffness, limit, damping, loss of contact), nodes on faces and borders, torch and compiled
      - shear forces of prescribed motions in Abaqus/Explicit 2021, stored in ``observed.json``; eight plates that land at 3 m/s with 0.37 m/s sideways (``tests/test_friction_general_contact.py``, ``verif/crash/friction``)
      - forces within 3e-7 (slip that turns, with damping: 1 %); sideways velocity after the impact -350 mm/s, Abaqus -341 (-249 before). A plate of S4R with a mass on a coupling slid 1.08 to 1.15 mm in 22 ms, Abaqus 0.95 to 1.00 (1.11 to
        1.17 before), the same plate of S4 0.92 to 0.95, Abaqus 0.93; the rest came from the hourglass control of S4R (next row). CUDA has not run
    * - hourglass control, transverse shear and rotary inertia of S4R (:ref:`s4r-hourglass`)
      - Abaqus/Explicit 2021: single elements in every hourglass pattern (6 shapes, 3 thicknesses, 4 materials), during plastic flow (40 cases), spinning with and without warpage; free vibration of elements, a strip and a plate after a hit; the plate
        with a mass on a coupling; a crushed square tube (``verif/crash/shell_s4r``, ``verif/crash/connectors/two_node/plate_deck.py``, ``verif/crash/shell4/drill_fold.py``, ``tests/test_s4r_hourglass.py``)
      - forces of the patterns within 1e-3 (crop circle of a trapezium 2.5 %), factor in flow within 3e-3 in shear and in bending with hardening, 0.034 in a stretch with hardening, 0.025 in bending without; energy left after the hit, as a share, Abaqus / before / now: in-plane
        pattern 0.0003 / 0.162 / 0.0005, rotations 0.0002 / 0.984 / 0.0004, strip 0.732 / 0.738 / 0.730, plate 0.357 / 0.375 / 0.348; slide of the plate 0.96 to 1.00 / 1.12 to 1.14 / 0.95 to 0.96 mm; tube, six times up to
        18 mm: internal energy -0.8 to +0.6 % before, +0.2 to +0.5 % now, artificial energy -22 to -1.4 % before, -1.0 to +0.3 % now, work -1.2 to +0.5 % before, 0.0 to +0.1 % now. CUDA has not run
    * - rebound of a plate from an elastic, a held and a fine target with this stiffness
      - speed after the contact against Abaqus/Explicit 2021 (``verif/crash/contact_border/rebound.py``, scenes S, H, R, M)
      - without damping and bulk viscosity +6.8, +7.1, +0.9 and +11 % (with the former formula +19, +19, +0.1 and +106 %); with 3 % damping +6.6, +6.6, +0.1 and +5.6 % (+11, +11, -0.5 and +4.8 %). The rest is not explained
    * - the same stiffness, and ``istf=7``, of a design in a batch
      - two designs with nodal time steps that differ and change, one case with damping, against runs of their own with the increments of the batch (``tests/test_increment_penalty.py``)
      - displacements within 1e-8 (4e-4 to 2e-2 before the repair)
    * - the same stiffness in a decomposed run
      - rows of ``verif/crash/matrix`` in two and three processes against one process
      - below 1e-8 (contact up to three times too stiff before the repair)
    * - pin of ties without rotations at the face of the main shell (``face``), torch and compiled
      - four clips that fold beside their tie against Abaqus/Explicit 2021 (``tests/test_increment_penalty.py``, ``verif/crash/contact_force``)
      - plastic work within 3 % (pin at the secondary node: 35 % too low, or 34 % too high with little offset); energy balance 5e-4; compiled = torch < 1e-9
    * - contact masses of massless tied secondary nodes
        (:func:`~crashproof.explicit.rigid.contact_masses`)
      - Shell4 skin tied (TiedType2) to a Hex8R block with massless skin
        nodes, hit by a Hex8R impactor (TYPE25 and TYPE7 torch, TYPE25
        compiled), against the same model with the skin merged into the
        block (``tests/test_contact_masses_tied.py``)
      - time steps equal to 1e-12, impactor displacements and ALLIE, ALLCT,
        ALLHG 1e-9; without the rule the contact time step drops below
        1e-3 of the initial one
    * -
      - the same impact with TYPE24; massless tied nodes between the main nodes, one of them
        released (``test_contact_mass_of_nodes_between_the_main_nodes``)
      - TYPE24: tolerances of the row above; contact mass x acceleration of the node under a
        unit force = 1 to 1e-12; released node: its own mass
    * - energy balance of the hard TYPE25 impact of the same model (merged skin)
      - trapezoidal work of the contact forces and of the impactor's nodal forces
        against ``ALLCT`` and its internal energy
        (``test_bulk_viscosity_energy_trapezoid``)
      - ``ALLCT`` = contact work to 1e-9; with the end-of-increment bulk viscosity work
        the one-element impactor books 0.046 mJ for 0.039 mJ done by its forces and
        ALLIE + ALLKE + ALLCT exceeds the initial kinetic energy by 3.4 %; with
        ``bv_energy='trapezoid'`` booked = done and the balance is 1.1 %, 0.36 % at half
        the time step (until 2026-12 +27 % and 0.7 %: TYPE25 also pushed skin nodes
        beside the solid face of the impactor)
    * - thirteen models of the CPU comparison against OpenRadioss (:doc:`performance_openradioss`)
      - 6,000 to 48,000 elements: shells, hexahedra, tetrahedra, laminate, ``TYPE7``, ``TYPE25``, ``TYPE2``; same deck
        (``verif/crash/cpu_openradioss/bench.py``)
      - energies and the displacement of one node: table of that page
    * - contact masses of rigid and tied nodes on CUDA, CUDA graphs
      - masses on CUDA against CPU; rigid-impactor and tied impacts on CUDA
        (torch TYPE25 and TYPE7, compiled TYPE25); rigid impact in device
        time with CUDA graphs and reproducible sums
        (``tests/test_contact_masses_cuda.py``)
      - masses CUDA = CPU to 1e-15; time steps and displacements CUDA =
        CPU within 1e-9 (tolerance of the tests; rigid-plate Type7 impact
        over its first 70 increments: it then loses its lateral symmetry,
        a 1e-15 perturbation on the CPU grows by 2.6 per increment); device
        time on CPU = host time to 1e-12
    * - general contact of Abaqus decks in device time (``istf=8``, ``EdgeContact``)
      - shells that fall on each other, with and without deletions, default mode against device time; the operations of CUDA recorded and repeated on
        the CPU; restart between the modes (``tests/test_device_contact.py``); the rows of the matrix of features with these contacts that run in device time (``verif/crash/matrix``)
      - bitwise equal on the CPU, the recorded increment within 1e-10; of 60 rows 19 bitwise, 40 to round-off of other parts, one unstable (it enlarges any disturbance); not run on a GPU
    * - recorded increment of all features (:mod:`~crashproof.explicit.step_guard`)
      - each phase recorded again during the run and compared with the recording: reads of the host, operations, numbers, tensors, results; faults that are put in
        (``verif/crash/matrix/guard.py``, ``tests/test_step_guard.py``)
      - 486 of 695 rows run in device time, the others are refused; no fault left. Found before: reads of ``RBE2``, numbers of the host at border points and in a contact held back by a sensor; not run on a GPU
    * - CUDA graphs with in-place device-time state
        (:mod:`~crashproof.explicit.step_graph`)
      - mixed model (``time_mixed.py``) on the CPU: positions, velocities,
        rotations, accelerations and energies of 120 increments, host and
        device time, before and after the in-place update
        (``bitwise_devtime.py``); on CUDA the graphs against the device time
      - bitwise equal on the CPU; graphs = device time in ALLIE to all 13
        printed digits (14,700 and 84,400 elements)
    * - TYPE25 nodal arrays (``stifn``, ``f_prev``, ``u_prev``) updated in place
        (:class:`~crashproof.explicit.fused_contact.FusedType25`)
      - all TYPE25 cases of ``tests/test_fused_contact.py``, crash tube, tied
        joints and impact, mixed model; states every 20 increments, before
        and after the change, and without and with CUDA graphs
        (``bitwise_build.py``, groups ``contact rigid tied graph``)
      - bitwise equal: 7,648 arrays on the CPU, 9,094 on CUDA; graphs = device
        time in all 1,508 arrays; one capture per run
    * - compiled TYPE7 and TYPE24 (:class:`~crashproof.explicit.fused_contact.FusedType7`,
        :class:`~crashproof.explicit.fused_contact.FusedType24`)
      - 26 cases of TYPE7 and 12 of TYPE24 against torch over whole runs: all stiffness and gap options, both projections,
        friction with its filters, initial penetrations, damping, deletion, start and stop time, nodal and contact time step
        (``tests/test_fused_contact7.py``); the closed forms of ``tests/test_contact.py`` with the compiled class; restart;
        device-time mode; crushing tubes in a batch (``tests/test_batch_device.py``)
      - at most 1e-12 (relative) against torch; equal runs, runs with other thread numbers, the device-time mode, and
        designs of a batch against their own runs: bit for bit (CPU). The same tests on a slice of an A100, with and without CUDA
        graphs, pass; there two processes give the state of one, and TYPE25, ties and rigid bodies that of the version before,
        bit for bit (``fused/contact7_gpu_2385109.txt``)
    * - the same on verification decks (``verif/crash/fused/check_contact_decks.py``)
      - ``INT_7/friction`` (two variants), ``int24_block``, and the crash box ``boxbeam`` with two TYPE7
      - the differences from OpenRadioss are those of the torch contacts to all digits printed; compiled against torch at most
        1e-13 on the ``INT_7`` decks, bit for bit on ``int24_block``, and 1.2e-11 on the first 0.3 ms of the crash box
        (contact energy; the internal and kinetic energy 1.4e-13). Over its 8 ms both take 34,665 increments, with an internal energy
        within 5.8e-3 and an external work within 5.0e-3 of OpenRadioss
    * - the same on the QA deck ``CRA2AV4`` (768 shells, TYPE7, 22,695 increments)
      - the forces of both contacts at the states of the torch run in every increment; whole runs of both; as a measure of the
        sensitivity, two more torch runs whose initial coordinates differ in the last bit
      - forces at equal states: at most 1.8e-14 (relative), with the same pairs. Whole runs: the displacements differ by 3.8e-5 at the
        end. The torch runs with the last bit changed differ by 4e-2 and 6e-2, so this model enlarges round-off strongly
    * - reproducible scatter sums on CUDA
        (:func:`~crashproof.explicit.determinism.set_deterministic`)
      - two identical runs of the plate impulse (torch shells) and of the
        composite tube (compiled, 86,000 increments) on an A100 MIG
        (``tests/test_determinism.py``, ``repro_probe.py``)
      - bitwise equal histories (without the option the nodal masses differ
        at set-up); CPU unchanged; no cost per increment on the tube
    * - compiled tied interface
        (:class:`~crashproof.explicit.fused_tied.FusedTiedType2`)
      - compiled and torch tie in lockstep: free shell lap joint
        (``Spotflag`` 0 with rotational coupling, 4), main nodes in
        prescribed rigid rotation (quadrilateral and triangle), static pull
        with prescribed main nodes, tied-skin impact with compiled blocks and
        TYPE25 in the device-time mode, Abaqus ``*TIE`` and OpenRadioss
        ``/INTER/TYPE2`` decks (``tests/test_fused_tied.py``,
        ``check_tied.py``); CUDA with reproducible sums, device time and CUDA
        graphs
      - whole histories of ``u, v, w, a, wdot``, masses, inertias and
        reactions 0 (bitwise) to 4.1e-13 CPU, 2e-14 to 7.5e-14 CUDA (lap
        joints); interface force and impulses 3e-14; logs
        ``tied_cpu_1074955.txt``, ``gpu_more2_2204326.txt``
    * - time per increment of a mixed model
      - Hex8R base block (J2), Shell4 tube tied to it, shell cap tied to the
        tube with rotational coupling, elastic Hex8R impactor with TYPE25
        (``time_mixed.py``)
      - see :doc:`compiled_blocks` (compiled solids) and the report table
    * - reproducible sums in the cohesive contact (``'filtered'``, ``'normals'``)
      - two bonded plates pulled apart to release; cost per increment with
        torch blocks (``det_cost.py``, A100 MIG)
      - CPU on = off bitwise, two CUDA runs bitwise equal, CUDA = CPU to 1e-9;
        +12 %/+5 % (Type7 plates 3,200/9,800 shells), +28 %/+36 % (cohesive
        plates), +1.4 % torch tube, 0 % compiled tube: option stays off
    * - PlyDamage ``failure = 'fibre+matrix'``, compiled
      - single elements mt (Hashin), mc (Puck mode C), notched laminate
        (``check_plydamage.py`` ``*_fm``): deleted at full matrix damage
      - 3.5e-14, 1.6e-14, 7e-12 CUDA (deleted 1/1, 1/1, 8/8)
    * - composite crash tube with PlyDamage plies (deck strengths, Hashin),
        time-step collapse (``verif/crash/plydt``)
      - default: a row of shells with 6 of 8 plies failed in fibre
        compression and the 90 plies at `d_{mc} = 1` is flattened (L_c 1 %);
        dt 1.2e-4 to 1e-6 ms at 0.29-0.33 ms. Abaqus/Explicit (S4R, built-in
        Hashin, defaults; ``abaqus_tube.py``): no collapse (dt >= 3.6e-5 ms),
        373 shells deleted, 2 ms in 38 min on one core
      - to 2 ms on an A100 MIG (full device model): ``dmax = 0.99`` 106
        deleted, 263 J absorbed; ``failure = 'fibre+matrix'`` 931, 112 J;
        time-step deletion ratio 0.1 440, 226 J (Abaqus 373, 221 J); mean
        force 9.5 kN (Abaqus 9.3 kN); 132-509 s wall, 5.7-6.5 ms/increment;
        energy error < 1e-4


Solid, cohesive and line elements
---------------------------------

.. list-table::
    :header-rows: 1
    :widths: 22 48 30

    * - Element
      - Case
      - Agreement
    * - :class:`~crashproof.explicit.hex8r.Hex8R`
      - QA cantilever ``SOLIDES/.../flexion/H101`` (``Isolid 1``, 110
        hexahedra)
      - 3e-4 (OpenRadioss; internal energy 4.3e-5)
    * -
      - the same with ``Isolid 24`` (HEPH)
      - 0.1-0.3 % (OpenRadioss)
    * -
      - single element, Jaumann update
      - 2e-4 (Abaqus C3D8R)
    * -
      - cantilever
      - 1e-3 (Abaqus C3D8R, ``'physical'`` against enhanced hourglass control, two
        elements through the depth)
    * -
      - hourglass controls of Abaqus decks (:ref:`c3d8r-hourglass`): the elastic
        cantilever with one and two elements through the depth, tip over the whole
        history (``verif/crash/hex8r``)
      - Abaqus C3D8R: ``ENHANCED`` 2e-4 and 2e-5 (``'physical'`` 9e-2 with one
        element), ``STIFFNESS`` 2e-5, ``RELAX STIFFNESS`` 2e-3 with two elements
        (with one the end to 2e-3 and the way to it to 9e-2: the relaxation goes
        with the number of increments)
    * -
      - single elements with prescribed motion, elastic and in flow, and folding
        strips (``verif/crash/solid_element``)
      - forces after large plastic strain 3e-4 to 1.4e-3 (Abaqus C3D8R); internal energy
        of folding strips, Johnson-Cook: four elements over the thickness 3e-3, two
        -2 to +1 %, one -12 to +3 % (``RELAX STIFFNESS`` with the increments of
        Abaqus; with its own, longer ones +11 and +30 %). Two runs of Abaqus with
        nodes moved by 0.01 mm differ by up to 0.4, 5 and 8 %
    * -
      - crushed thick-walled tube of bricks, 60 %, self-contact
        (``verif/crash/global_step/crush.py``)
      - internal energy +0.35 % (Abaqus C3D8R; before the controls of Abaqus -9.2 %);
        half scale +2.1 % (-22 %); two runs of Abaqus with nodes moved
        by 0.01 mm differ by 0.4 %
    * - :class:`~crashproof.explicit.c3d10m.C3D10M`
      - single elements with prescribed motion, straight and curved, elastic and in flow
      - stiffness 1e-3; forces in large plastic strain 1e-2 (Abaqus C3D10M)
    * -
      - folding strips, one and two elements over the thickness, Johnson-Cook
      - internal energy 1e-3 (Abaqus C3D10M; Tet10M +47 and +27 %); elastic, equal to 1e-3 up
        to half of the way, -22 % at the end
    * -
      - crushed thick-walled tube, self-contact (``verif/crash/global_step/crush.py``)
      - internal energy 1.5e-3, half scale 2e-3 (Tet10M +11 and +27 %)
    * - :class:`~crashproof.explicit.tshell.TShell8`
      - thin limit (`L/t` 10 to 1000), thick limit
      - no locking; equal to :class:`~crashproof.explicit.hex8r.Hex8R`
    * -
      - cantilevers; twisted strip
      - 3e-4 to 6e-3; 1e-2 (Abaqus SC8R)
    * -
      - membrane, bending, twist, plastic membrane single elements
      - 3e-7 to 1e-3 (OpenRadioss)
    * -
      - clamped plates
      - 0.21 (OpenRadioss; stabilisation factors not reproduced, see
        :ref:`explicit-not-supported`)
    * -
      - plastic hinge of the Johnson-Cook strip (tip pushed 15 mm, N = 5) and
        clamped aluminium plate at 30 m/s (N = 3), ``hg_plastic`` 'elastic'
        and 'tangent' (``verif/crash/tshell/or_tshell.py`` ``al_hinge``,
        ``al_plate``)
      - plastic work +1.1 / -1.1 % (hinge) and -4.7 / -3.6 % (plate) of
        OpenRadioss; displacements 1.6e-2 (hinge, both) and 0.67 / 0.66 (plate,
        governed by the stabilisation as the elastic plates); the earlier
        ``al_bend`` strip stays elastic and is unchanged
    * - :class:`~crashproof.explicit.tetpenta.Tet4`,
        :class:`~crashproof.explicit.tetpenta.Tet10M`,
        :class:`~crashproof.explicit.tetpenta.Penta6`
      - patch test on distorted meshes, rigid rotation, zero-energy modes,
        energy in free vibration (``tests/test_tetpenta.py``)
      - uniform stress to round-off; six zero modes; energy 5e-3
    * -
      - single element, stretch and shear, Jaumann
        (``verif/crash/tetpenta``)
      - 9.7e-5, 7.4e-5, 1.5e-4 (Abaqus C3D4, C3D10M, C3D6); J2 7.6e-5,
        PEEQ 4e-5 (C3D10M)
    * -
      - cantilever 100 x 10 x 10, static tip deflection, ``n`` = 2, 4
        elements through the depth
      - Tet4 equal to C3D4 to 1e-5 (Abaqus/Standard; Abaqus/Explicit tip
        history 3.3e-6 with ``n = 2``);
        Tet10M 0.922, 0.974 of beam theory (C3D10M 0.991, 0.992);
        Penta6 0.764, 0.915 (C3D6 0.853, 0.948; C3D6R of Abaqus/Explicit
        1.089, 1.007); explicit runs equal to the static values
    * -
      - the same cantilever, ``/TETRA4`` with ``Itetra4`` 1000 and 3
      - tip history 3.3e-5 and 1.8e-5 (OpenRadioss)
    * -
      - the same cantilever, ``/TETRA10`` (quadratic tetrahedron in
        OpenRadioss, Tet10M here)
      - tip deflection 0.938 of OpenRadioss (expected: the composite
        element is stiffer in coarse bending, as against C3D10M)
    * -
      - mesh convergence of the static tip deflection, ``n`` = 1 to 8
      - n = 8: Tet4 0.88 (nodal pressure 0.91), Tet10M 0.988, Penta6 0.970
        of Timoshenko, monotone
    * -
      - rigid ball (10 m/s) on a block, Type25 contact, elastic and J2
      - energy balance 5e-4 or better, residual contact energy below 4e-4 of the impact energy (5e-3
        before nodes beside a face were left out); penetration < 2 % of the element size;
        restitution 0.97-0.98 elastic
    * - :class:`~crashproof.explicit.cohesive.Cohesive8`
      - single elements in all modes
      - 1e-13 (closed form); 2-3e-7 (OpenRadioss ``LAW117``); 5-7e-8
        (Abaqus COH3D8)
    * -
      - double cantilever beam
      - mean force -0.14 % against linear elastic fracture mechanics
    * - compiled line blocks (:mod:`~crashproof.explicit.fused_line`):
        Truss, Beam, FibreBeam, Spring4, Spring13
      - lattices of 111 elements with random velocities, 43 option sets (section and shear options, both
        ``shear_axes``, hardening and rate definitions, heating, failure, released ends, spring laws), 200 increments, or 60 where a rate
        term without filter or a change of stiffness amplifies round-off; device-time mode, restart, sections,
        thread count; an Abaqus deck of 21 ``B31`` in combined motion (``tests/test_fused_line.py``)
      - < 1e-8 of the largest entry of every state (torch blocks), CPU; restart and thread count bitwise;
        the same tests on a MIG slice (``fused/lines_gpu_2316583.txt``) for 36 of the sets, without
        ``shear_axes='section'``
    * - compiled joints (:mod:`~crashproof.explicit.fused_joint`): TiedType2Rupture, Fasteners, their pretension, springs without mass, and
        CohesiveContact with its layer contact
      - two sheets torn apart or pressed together, 26 option sets with rupture, two with a contact, a rigid body and damping; device-time mode, restart,
        batches, sections, thread count (``tests/test_fused_joint.py``)
      - one increment < 1e-12 (dashpots 1e-11), runs < 1e-8 of the largest entry (torch blocks), CPU; the others bitwise.
        The same tests pass on a slice of an A100, with and without CUDA graphs, and two processes there give the state of one bit for bit
        (job 2393778)
    * - damping, shaped rigid walls, pretension, sensors and stop criteria with the time on the device
        (:ref:`compiled-device-time`)
      - 117 complete runs of plates, blocks, rigid bodies, a crushed tube, an impact with ties and element deletion, and a bolted joint, against the
        default mode; restart half way in both modes; three designs in a batch against their own runs; two processes against one;
        the recorded increment repeated on the CPU (``tests/test_device_hooks.py``, ``verif/crash/fused/check_devhooks.py``)
      - every state, reset, lock and switching time and reason of a stop bit for bit on the CPU; energies of a batch to 1e-12.
        The same tests pass on a slice of an A100, with and without CUDA graphs: the modes agree there to 1e-6 (divisions by the time increment
        round otherwise), graphs and batches with the own runs bit for bit, sums over the pairs of a contact to 1e-12
    * - compiled solid blocks (:mod:`~crashproof.explicit.fused_solid`):
        Hex8R, TShell8, Tet4, Tet10M, Penta6, Cohesive8
      - single elements per material (elastic, J2 Johnson-Cook with every
        pressure, viscoplastic and update option, tabulated J2 with one and
        three rates, erosion) and per hourglass, stress-update, bulk-viscosity
        and length option; Cohesive8 in modes I, II and mixed (QUADS, BK,
        power) to full damage with unloading, then deletion; 3000 increments
        (``verif/crash/fused/check_solid.py``, about 70 cases)
      - 3e-14 CPU and CUDA (torch blocks); deletion increment identical
    * -
      - ``bv_energy='trapezoid'`` in Hex8R, TShell8, Tet4, Tet10M and Penta6, torch and
        compiled: blocks compressed from rest by a velocity step, internal energy against the
        trapezoidal work of the nodal forces (``tests/test_bv_energy.py``); 14 cases ``*_bvt``
        of ``check_solid.py``; ``'end'`` against the previous kernel (``bitwise_solid.py``)
      - difference to the work < 5 % of that with ``'end'``, same motion; compiled = torch
        < 1e-12 CPU and CUDA; ``'end'`` bitwise unchanged (10,330 arrays CPU, 294 CUDA)
    * -
      - multi-element models per element type (cantilevers of Hex8R, TShell8
        and Tet4, elastic and plastic; DCB of hexahedra and Cohesive8;
        bonded plates of 1,152 elements that crack), whole histories; one
        increment from the same state every 50 increments (``--onestep``)
      - elastic 1e-14; plastic and cracking models 3e-12 to 4e-6 CPU, 3e-12
        to 4e-9 CUDA, the level of two torch runs with a 1e-15 perturbation
    * -
      - TShell8 ``hg_plastic`` 'tangent' / 'elastic' and ``hg_min`` in the kernel
        (``ts1_jc_hgel``, ``ts1_jc_N3_hgmin``, ``ts1_tab3_N5_centre``); Hex8R current
        time step in the kernel (``HexBlock::dt``; ``tests/test_fused_solid.py``,
        ``verif/crash/fused/time_hex_dt.py``, one plastic block)
      - 7e-16 to 3e-15 CPU, 2e-15 CUDA; time step of the same state 1.3e-15 CPU,
        7e-16 CUDA, histories 5e-16; increment 90.9 -> 67.0 ms (CPU, 6,400
        elements, 1 thread), 3.22 -> 1.22 ms and 12.4 -> 3.83 ms (A100 MIG
        1g.10gb, 14,400 and 57,600 elements)
        (``--sens``); one increment 2e-16 to 2e-14 CPU and 3e-15 to 3e-14
        CUDA since ``pressure = 'radioss'`` is evaluated with ``expm1``
        (before 7e-12 CPU, 3e-13 CUDA from :math:`K(e^{-\varepsilon_v}-1)`
        by two exp implementations)
    * -
      - Hex8R plastic hourglass scaling (``hg_plastic='tangent'``) with the
        stiffness and physical forms, both stress updates, and the time step on
        the current geometry: single elements and cantilevers
      - whole histories 4e-13 CPU, 3e-14 CUDA; one increment 7e-15 CPU, 9e-15
        CUDA
    * -
      - Tet4 with the average nodal pressure (three passes), Tet10M and
        Penta6 compiled: single elements and 3x3x3 blocks per material and
        option (elastic, J2 Johnson-Cook with each pressure and update,
        tabulated, erosion; Tet10M and Penta6 point and mean frames) and
        cantilevers; one increment from the same state every 50 increments
      - whole histories: Tet4 nodal 3e-13, Tet10M 1e-13, Penta6 2e-14 CPU,
        all below 3e-13 CUDA; one increment 2e-15 to 3e-14 CPU and CUDA,
        torch against torch with a 1e-15 perturbation 4e-15 to 2e-14
    * -
      - Johnson-Cook solids with adiabatic heating and thermal softening, and
        FailureMaterial with DuctileDamage (ductile, shear and Johnson-Cook
        initiation, up to three mechanisms, displacement and energy evolution,
        linear and exponential, maximum and multiplicative, maximum
        degradation, viscosity, with and without deletion, length from volume, time step or
        area, first point or all points) on Hex8R, TShell8, Tet4, Tet10M and
        Penta6 (about 60 cases; ``h1_duc``, ``*_jcth``, ``*_duc*``,
        ``*_shear_energy``, ``*_jcd_multi``)
      - whole histories to deletion 1e-15 to 3e-13 CPU and CUDA, the same
        deletion increment; ``ALLDMD`` and the heating agree to 1e-14
    * -
      - Neo-Hooke and Mooney-Rivlin (:class:`~crashproof.explicit.hyperelastic.PolynomialHyperelastic`,
        one :math:`D_1`) compiled on Hex8R (mean F from the volume
        derivatives or the centre Jacobian, corotational frame), Tet4 (both
        pressures), Tet10M and Penta6; rubber at 10 m/s, 19 cases
      - time step on the bulk tangent :math:`K_t(J)` (before: the secant
        :math:`\Delta\sigma_m/\Delta\varepsilon_v`, which differed by 0.4 between
        compiled and torch and 0.45 between two torch runs in the Tet10M block).
        CPU, whole runs, 19 cases (``fused/hyperdt_cpu_1074825.txt``): compiled
        against torch 4e-14 to 2e-11, cantilevers 1.1e-7 (cant_nh, before 1.5e-3)
        and 5.7e-7 (tcant_mr, before 4.3e-5); torch against torch with a 1e-15
        perturbation 4e-14 to 1.1e-11, cantilevers 8.7e-7 and 4.4e-5 (before
        1.3e-4, 2.5e-2); one increment 8e-13 to 2e-9. CUDA not rerun.
        The 4.4e-5 of tcant_mr is in the time step only: its displacements differ
        by 1.3e-11 after 2950 increments; the time step tracks the secant shear
        modulus :math:`\hat\mu` of the increment, a ratio of differences that
        amplifies round-off; with the shear part from :math:`\mu_0` the time
        steps agree to 6e-12 (``tests/test_hyper_dt_sensitivity.py``); kept, as
        :math:`\hat\mu` keeps the time step conservative when the rubber stiffens
    * -
      - OpenRadioss failure criteria compiled in a FailureMaterial on J2
        solids (``verif/crash/fused/check_fail.py``, 115 cases):
        JohnsonCookFailure (rate term, ``ifail_so`` 1, 2, 3, ``epsf_min``,
        ``d5`` with heating), TabulatedFailure (one curve with ``dn = 2``;
        three rates with size function, band limits, fading), BiquadFailure
        (``sflag`` 1 and 2, ``mflag``, size function, softening),
        CockcroftLathamFailure (``c0`` of both signs, ``alpha``), and up to
        five criteria together with a DuctileDamage (softening of three,
        mixed ``ifail_so``, thermal); Hex8R (both updates, physical
        hourglass), TShell8 (lengths from volume, time step and area,
        ``npts``), Tet4 (both pressures), Tet10M (point, mean, ``npts``),
        Penta6, cantilevers
      - CPU, whole runs against torch (``fused/fail_cpu_1075045.txt``): 112
        cases 3e-16 to 1.1e-13 with the same deletion increments and counts;
        three ill-conditioned blocks (points failed with ``ifail_so`` 2 or 3
        keep only a pressure, no deletion) 7.8e-13, 1.3e-12 and 6.6e-2, the
        same as torch against torch with a 1e-15 perturbation (7.8e-13,
        7.8e-13, 5.5e-2; ``fused/fail_sens_cpu_1075045.txt``). One increment
        from the same state (``fused/fail_onestep_cpu_1075045.txt``) 4e-16 to
        1.9e-14, torch against perturbed torch 4e-16 to 6.5e-15. Previously
        compiled cases bitwise unchanged (``bitwise_solid.py``, 198 cases,
        4088 arrays). CUDA (A100 slice): the 12 cases of
        ``tests/test_fused_fail.py -k cuda`` pass (job 2218287)
    * -
      - the other hyperelastic materials compiled
        (``verif/crash/fused/check_hyper.py``, 84 cases): polynomial
        (full N = 2 with two :math:`D_i`, Yeoh with three, reduced N = 6,
        incompressible default), Ogden (N = 3 with negative
        :math:`\alpha`, ``volumetric='log'``, two :math:`D_i`), Arruda-Boyce;
        finite-strain Prony series on each (instantaneous / long-term moduli,
        ``'balance'`` / ``'rate'`` dissipation, 1 to 10 terms) and Mullins on
        each, stretched and brought back; Hex8R (both updates and gradients,
        stiffness and physical hourglass), Tet4 (both pressures), Tet10M,
        Penta6 (point and mean), cantilevers
      - CPU, whole runs against torch (``fused/hyper_cpu_1074927.txt``):
        single elements and blocks 5e-14 to 2.5e-11, the largest in the
        tracked shear modulus of the time step (displacements, stresses and
        energies below 2e-12), torch against torch with a 1e-15 perturbation
        6e-14 to 2.9e-10; cantilevers 3.7e-10 to 1.8e-4 (time step), torch
        against torch 7e-10 to 2.2e-4. One increment from the same state
        (``fused/hyper_onestep_cpu_1074946.txt``): stresses and forces 2e-14
        (single elements) to 1e-13 (blocks), tracked modulus up to 2.6e-11,
        all within the response of torch to a round-off perturbation.
        Ogden: the eigen-decomposition by Jacobi rotations (``eigh`` in
        torch) changes nothing beyond round-off. CUDA: tests written
        (``tests/test_fused_hyper.py -k cuda``), not run here
    * -
      - linear Prony series on ElasticSolid (Radioss ``/MAT/LAW34``)
        compiled on Hex8R (both updates), TShell8, Tet4 (both pressures),
        Tet10M, Penta6 and cantilevers; tensor state rotated with the Jaumann
        update
      - whole runs 1e-15 to 6e-14 (torch against torch 4e-15 to 3.4e-14);
        one increment 4e-16 to 1.4e-14
    * -
      - time per increment, torch against compiled, box clamped at the bottom
        hit at 200 m/s (rubber 10 m/s), reproducible sums
        (``verif/crash/fused/time_more.py``)
      - CPU 1 thread: Tet4 nodal 62.7 -> 8.8 ms (12,288 elements), Tet10M
        143 -> 14.4 ms (3,000), Penta6 208 -> 27.8 ms (8,000), Hex8R thermal
        109 -> 56.8 ms and ductile 113 -> 55.1 ms (6,912), Tet4 ductile 70.4
        -> 9.3 ms, Hex8R Neo-Hooke 104 -> 50.6 ms, Tet4 Mooney-Rivlin 49.1
        -> 9.5 ms; A100 MIG 1g.10gb: Tet4 nodal 10.2 -> 0.85 ms, Tet10M
        11.5 -> 0.93 ms, Penta6 15.9 -> 1.35 ms, Hex8R thermal 13.0 -> 0.85
        ms and ductile 14.6 -> 0.87 ms, Tet4 ductile 11.5 -> 0.87 ms, Hex8R
        Neo-Hooke 13.9 -> 0.85 ms, Tet4 Mooney-Rivlin 9.4 -> 0.86 ms; eight
        times as many elements: speed-ups 13 to 28 (logs
        ``more_cpu_1074795.txt``, ``more_gpu_2198885.txt``)
    * -
      - compiled Hex8R on the CPU after profiling (callgrind: half of the
        instructions in the slow path of glibc 2.17 ``pow`` for bases near 1
        in the polar rotation, a third in the gradients): polar iteration
        stopped at a bitwise fixed point or 2-cycle, shape derivatives from a
        table (``profile_hex.py``, ``bitwise_solid.py``)
      - bitwise equal to the build before (198 cases, 4,088 arrays); CPU 1
        thread, 6,912 elements, compiled increment 56.5 -> 51.2 ms (JC), 57.0
        -> 51.6 ms (thermal), 61.3 -> 51.8 ms (ductile), 57.8 -> 52.3 ms
        (Neo-Hooke); torch 134 to 147 ms (log ``hex_wall_1074835.txt``)
    * -
      - CUDA module of the compiled solids split into torch-free kernel units
        (build time, :doc:`gpu_notes`); Mullins with ``m = 0`` (cases
        ``h1_mnh0``, ``h1c_mnh0``)
      - CPU: solid, hyperelastic, failure and shell cases bitwise unchanged
        (638 cases, 16,477 arrays; the Mullins guard only changes ``m = 0``, which gave
        NaN before). CUDA against the single-unit module, 397 cases of 200
        increments (``bitwise_solid.py --device cuda``): hexahedra,
        pentahedra, thick shells and cohesive bitwise; 55 tetrahedron cases
        at round-off (displacements 6.5e-12 relative)
    * -
      - compiled modules split into torch-free units, all built by
        :mod:`crashproof.ext_build` (build time, :doc:`implementation`,
        :doc:`gpu_notes`)
      - CPU, against the single-unit modules: solids, hyperelastic and failure
        cases, shells (``bitwise_solid.py``, ``bitwise_shell.py``), contact, rigid
        bodies, ties and the base increment in the three precisions
        (``bitwise_build.py``): 21,975 arrays, all bitwise equal. CUDA, shells
        (6,177), contact, rigid bodies and ties (4,776 arrays): bitwise equal;
        base increment in the three precisions, every element kernel (2,700
        arrays): bitwise equal
    * - :class:`~crashproof.explicit.beam.Beam`
      - beam cases, elastic and plastic
      - 4e-7 to 5e-6 (OpenRadioss)
    * -
      - strain-rate term, 12 single elements in tension, bending, torsion and shear
        (``verif/crash/connectors/fibre``)
      - 4e-7 to 2e-4 of the largest force (OpenRadioss, which divides the change of length by the length at the end); 2 % to 8 %
        with ``VP = 1``
    * - :class:`~crashproof.explicit.beam.Beam`, :class:`~crashproof.explicit.fibre_beam.FibreBeam`,
        :class:`~crashproof.explicit.quadratic_beam.QuadraticBeam`, long undamped runs
      - ``tests/test_beam_energy.py``, torch and compiled: bending vibration of an element that spins about its axis; axial force after 2000
        increments of vibration against `E A \ln(L/L_0)`; kinetic and elastic energy of a tumbling lattice, 3000 increments
      - constant amplitude (2 %), OpenRadioss 2e-4 (``whirl`` in ``verif/crash/connectors/beam``); round-off; below 1 %
    * -
      - ``ALLPD`` of a plastic element stretched and bent: ``ALLIE`` less the elastic energy of the
        resultants (``tests/test_beam.py``)
      - within 1e-3
    * -
      - time step with ``rotary_inertia='section'``: a free element at 0.98 and 1.02 of the step, five sections and two
        lengths (``tests/test_beam.py``); energy of a frame at ``dt_factor`` 0.9 (``tests/test_fused_line.py``)
      - no growth at 0.98, unstable at 1.02; energy bounded, elastic and plastic
    * - :class:`~crashproof.explicit.fibre_beam.FibreBeam`
      - closed forms (``tests/test_fibre_beam.py``): exact elastic stiffness of a
        Timoshenko beam, tip load, plastic moments of a rectangle and a pipe, Euler load,
        rigid rotation, time-step limit
      - see the tests for the tolerances
    * -
      - ``/PROP/TYPE18``: integration points and section constants of the predefined sections;
        plastic single elements in tension, bending, torsion and combined
      - points 1e-5, elastic stiffness 4e-4; single motions 0.4 % to 1.2 % of the largest
        force and 0.5 % to 1.7 % of the largest moment, except torsion of rectangles 17 %
        (plastic torque); shear with torsion differs (:doc:`explicit_radioss_decks`)
    * -
      - ``B31``, ``PIPE31`` with ``*BEAM SECTION``: constants and shear centres; plastic single
        elements; plastic pipe cantilever (Abaqus/Explicit 2023)
      - constants 1e-5; axial 1.1e-3, bending 1.5e-3 to 7e-3, torsion of the pipe 2e-3;
        combined 3 % to 5 %; twist of open sections (I, L) by 0.3 rad in 50 mm: axial force 0.05 %, torque
        6 % and 22 %, end bending 21 % and 34 % (:doc:`beams_springs`); cantilever:
        root moment within 6 % from 0.4 ms on (dynamic), 2 % and internal energy 2.3 % at the end
    * - :class:`~crashproof.explicit.beam.Beam`, finite twist and general sections
      - closed form of a twisted bar (``tests/test_beam.py``); ``*BEAM GENERAL SECTION`` in combined motion, and with a
        product of inertia bent about one axis (Abaqus/Explicit 2023)
      - 1e-5; forces 0.3 %, moments 1.5 %; 6e-4
    * - :class:`~crashproof.explicit.beam.Beam`, :class:`~crashproof.explicit.fibre_beam.FibreBeam`,
        ``shear_axes='section'``
      - ``B31`` in seven combined motions, general sections and a plastic rectangle (Abaqus/Explicit 2023,
        ``verif/crash/connectors/fibre/abqaxes.py``); balance of forces and moments, energy, rigid rotation
        (``tests/test_beam_section_axes.py``)
      - forces 0.01 % to 1 %, 2.4 % at 3 % of axial strain (0.9 % to 19 % with ``'chord'``); bending moments 0.8 %;
        torque 5 %, because Abaqus leaves out the torque of the shears (:doc:`beams_springs`); balance 1e-12
    * - :class:`~crashproof.explicit.quadratic_beam.QuadraticBeam`
      - closed forms (``tests/test_quadratic_beam.py``): tip load, quarter-circle arch of three curved elements, rigid
        rotation, plastic moment, time-step limit, restart
      - 0.5 %, 1 %; others see the tests
    * -
      - ``B32`` (Abaqus/Explicit 2023): reactions of single elastic elements to the motion of each node; plastic single
        elements of RECT, PIPE and L; cantilever and curved arch
      - 5e-5 to 8e-3; rectangle and pipe 0.05 % (tension) to 4 % (bending, combined), axial force of the twisted
        rectangle 13 %; L: as ``B31`` in torsion, and in bending until it buckles sideways in Abaqus; internal
        energy of the structures 0.03 %, plastic work 0.07 %
    * -
      - rotary inertia of ``B32`` about each axis, time step and vibration of cantilevers (Abaqus/Explicit 2023,
        ``verif/crash/connectors/fibre/abqinertia.py``)
      - torsion exact; first bending frequency 0 % to -0.8 % (100 mm), 0 % to -4.5 % (40 mm)
    * -
      - released ends and hand-over (``tests/test_quadratic_beam.py``, ``tests/test_handover_line.py``): propped cantilever with
        the end released and fixed; bar turning on a hinge; plastic elements; plastic state in a new model
      - deflections and reactions 0.5 %; moment at the hinge zero to the tolerance of the solver; at rest as the two-node beams
    * - :class:`~crashproof.explicit.beam.Beam`, :class:`~crashproof.explicit.fibre_beam.FibreBeam`,
        :class:`~crashproof.explicit.quadratic_beam.QuadraticBeam`, failure
      - ``/FAIL/JOHNSON`` on ``TYPE3`` and ``TYPE18`` (OpenRadioss), 48 elements in six motions
      - time of failure 0.1 % in single motions (one bending case 0.5 %, torsion of rectangles 18 %), 1 % to 5 % combined
    * -
      - ``*SHEAR FAILURE``, ``*DAMAGE INITIATION`` (``DUCTILE``, ``JOHNSON COOK``) on ``B31`` and ``B32``, failure strain 0.05
        (Abaqus/Explicit 2023)
      - same points fail, within the output interval of 0.05 ms
    * - :class:`~crashproof.explicit.beam.Beam`, :class:`~crashproof.explicit.fibre_beam.FibreBeam`,
        released ends
      - closed forms (``tests/test_beam_release.py``): propped cantilever with the end released and fixed,
        portal frame with hinged girder; bar turning on a hinge; plastic element
      - deflections and reactions 1e-3; moment at the hinge zero to round-off
    * -
      - portal frame in space with ``*RELEASE``, deflection 5 mm in 300 mm (Abaqus/Standard 2023, static)
      - displacements 0.5 %, forces 0.1 %, moments 0.3 %
    * -
      - single elements of ``TYPE3`` and ``TYPE18`` with rotation codes (OpenRadioss)
      - released in torsion or in bending at both ends: 3e-7 elastic, 0.8 % plastic; bending released at
        one end differs in short elements (:doc:`beams_springs`)
    * - :class:`~crashproof.explicit.fibre_beam.FibreBeam`,
        :class:`~crashproof.explicit.truss.Truss`, adiabatic heating
      - adiabatic heat balance in tension; pipe in tension, bending and torsion and truss
        (Abaqus/Explicit 2023, ``ADIABATIC``)
      - 2e-3; temperature rise 0.2 %, end loads 0.5 % (transverse force of the bent pipe 1.3 %), ``ALLPD`` 0.1 %
    * - :class:`~crashproof.explicit.truss.Truss`
      - tension, compression, rate term, against both programs
      - elastic 5e-4 to 7e-4, plastic 0.2 % at the end, 1.4 % to 2.2 % at yield
        (OpenRadioss); 2e-3 (Abaqus)
    * - shells, beams and trusses together
      - QA deck ``LOI2/BESH/input_44`` (``PLAS_JOHNS`` with rate term) to 1 ms
      - internal energy 1.729e5 against 1.738e5 (-0.5 %)
    * - :class:`~crashproof.explicit.spring.Spring4`,
        :class:`~crashproof.explicit.spring.Spring13`
      - spring cases, damped and hardening laws
      - 1e-7 to 2.4e-5 (OpenRadioss)
    * -
      - massless springs and dashpots (``mass=0``; ``*SPRING``/``*DASHPOT`` SPRINGA and
        DASHPOTA read from an Abaqus deck): linear, nonlinear and damped oscillators
        against Abaqus/Explicit 2023 (``verif/crash/springs``); time-step bound against
        the exact limit of an oscillator and a dashpot (``tests/test_spring_massless.py``);
        massless ``Spring13`` (mass and inertia 0): torsional oscillator, translational
        and rotational bounds
      - displacements 1e-7 to 9e-7, ALLKE 6e-7, ALLIE + ALLVD 6e-7; velocities
        (half-step) 2e-4 to 6e-3; bound exact to 1e-12; torsion amplitude within the
        central-difference bound, phase 1e-2 at 0.05 of the step


Materials
---------

.. list-table::
    :header-rows: 1
    :widths: 30 40 30

    * - Material
      - Case
      - Agreement
    * - J2 Johnson-Cook, shells and solids
      - single elements, ``Iplas`` 0 and 1, rate term
      - about 1e-4 (OpenRadioss); internal energy 2.5e-5 to 2.3e-4 through
        the deck builder
    * - ``/MAT/PLAS_TAB`` with ``/FAIL``
      - single elements to failure
      - 5e-5 to 1.1e-3 with failure at the same cycle (OpenRadioss); with a
        size-dependent ``TAB1`` failure 24 cycles early
    * -
      - QA deck ``RUPTURE/FAIL_TAB/ELEM_SAMP``
      - failure times within 0.6 µs (OpenRadioss)
    * - Hill 1948
      - single shells
      - 1e-4 to 1e-3 (OpenRadioss)
    * - Yld2000-2d
      - coefficient fit; single shells
      - 1e-7 (OpenRadioss starter); +1.1 to +1.8 % (OpenRadioss, whose
        return uses three cutting-plane iterations)
    * - ``/MAT/COMPSH`` (Tsai-Wu)
      - single elements
      - 1e-7 to 1e-6 (OpenRadioss)
    * - :class:`~crashproof.explicit.ply_damage.PlyDamage`, Hashin
      - single S4R/Shell4 elements to full damage with unload-reload (fibre
        and matrix tension and compression, shear, viscous regularisation),
        Abaqus/Explicit built-in Hashin (``verif/crash/composite_damage``)
      - stresses 0.1-0.6 %, forces 0.7-1.7 % (thickness update of S4R);
        dissipated energy 0.99-1.01 `G\,A` (Abaqus 0.99-1.02); same damage
        and deletion state
    * -
      - 90-degree strip, two element sizes (0.5, 0.25 mm), weak column
      - dissipation 0.8032 and 0.8033 for `G W t` = 0.800 (Abaqus
        0.77 and 0.74: both lose energy to the finite strain of the band, 26
        and 47 %)
    * -
      - [0/45/-45/90]s double-edge-notched laminate (Abaqus S4R)
      - force within 1-1.5 % up to the onset of fibre failure (2049 and 2063
        N at 0.100 and 0.104 mm); the dynamic failure that follows differs
        (Abaqus bulk viscosity)
    * - :class:`~crashproof.explicit.ply_damage.PuckCriterion`
      - closed-form modes A, B, C against the action-plane search;
        `\sigma_2`-`\tau_{21}` (E-glass/LY556) and
        `\sigma_1`-`\sigma_2` (E-glass/MY750) envelopes; mode C fracture
        angle; damage after Puck initiation in single shells
      - exposure 1e-15, angle 2e-5 degrees; `\cos\theta_{fp}` 3e-16;
        dissipated energy 0.99-1.01 `G\,A`
    * - :class:`~crashproof.explicit.ductile.DuctileDamage` (Abaqus ductile,
        shear and Johnson-Cook initiation)
      - single C3D8R/Hex8R elements to deletion against Abaqus/Explicit
        (``verif/crash/ductile``): tension with displacement and energy laws,
        linear and exponential, two element sizes; rate-dependent table;
        simple shear (shear, shear + ductile); compression; Johnson-Cook
        initiation; single S4R/Shell4 in tension
      - force 0.02-0.8 %; initiation displacement 1e-4; deletion displacement
        within one history interval (0.03-0.4 %); ALLPD and ALLDMD 1e-4 to
        1e-3; damage initiation criterion at the end 1e-4
    * -
      - quarter of a notched sheet (S4R/Shell4), element sizes 0.5 and 0.25 mm,
        ductile initiation + energy law
      - failure displacement 0.502/0.499 and 0.434/0.429 mm (Abaqus/crashproof);
        ALLPD and ALLDMD within 0.3 and 0.2 %
    * -
      - notched solid bar (C3D8R/Hex8R), element sizes 0.5 and 0.25 mm,
        ductile initiation + energy law; Hex8R ``'physical'`` with the plastic
        scaling of the hourglass stiffness (``hg_plastic='tangent'``,
        ``hg_min=0.03``, the defaults since 2026-12)
      - force -0.1 to -0.5 % up to the peak (before: +2.5 to +4.6 % with the
        elastic stabilisation), peak 1447/1451 and 1418/1419 N; failure
        displacement (Abaqus/crashproof) 0.638/0.635 mm at 0.5 mm (before 1.4)
        and 0.601/0.585 mm at 0.25 mm (before 1.06); ALLPD 766/775 and
        712/718; ALLDMD 11.8/7.4 and 7.0/5.1 (lower in crashproof: the same 20
        ligament elements fail at the same PEEQ in both, no other element is
        damaged; each books its damage energy while it dilates in the last
        stage of its softening, and Hex8R elements dilate less before `D = 1`
        than C3D8R, V/V0 1.02-1.045 against 1.04-1.05, an element-kinematics
        difference of 1.5 % of ALLIE; the booking `Y\,dD` matches Abaqus in a
        uniaxial-strain element dominated by the hydrostatic part, ALLDMD
        -0.8 %, ``verif/crash/ductile/notch_elements.py``,
        ``runs/notch_c_elements.txt``, ``runs/triax_single.txt``). The
        unnotched bar 0.01 %. Sensitivity to ``hg_min`` on the 0.5 mm mesh:
        failure at 0.574, 0.595, 0.635, 0.739 and 0.974 mm for 0, 0.01, 0.03,
        0.1 and 0.3
    * - Johnson-Cook thermal softening with adiabatic heating
      - single C3D8R/Hex8R elements, with and without Johnson-Cook damage
        initiation (`d_5`); Taylor bar 0.5 and 0.25 mm (Hex8R with the plastic
        hourglass scaling and the time step on the current geometry, the
        defaults since 2026-12)
      - temperature 1e-4, force 0.03-2.6 % after the start-up oscillation;
        Taylor bar 0.5 mm: top displacement -5.387 against -5.388, foot
        1.240 against 1.201 (3 %), impact-face PEEQ 1.405 against 1.371, ALLPD
        0.1 %; 0.25 mm: top -5.395 against -5.394, foot 1.244 against 1.229
        (1.3 %), PEEQ 1.483 against 1.468, ALLPD 0.1 %, mean temperature
        332.02/332.02 K. Before: 0.5 mm top 6 %, foot 30 %, PEEQ 0.61; 0.25 mm unstable
        (crushed elements kept the initial time step)
    * - ``/MAT/LAW70`` foam
      - single bricks; crushed blocks
      - 2e-6 to 6e-3 (OpenRadioss); within 2-4 %
    * - ``/MAT/LAW28`` honeycomb
      - single bricks
      - 9e-4 to 2.5e-3 (OpenRadioss, same erosion step)
    * - Hyperelastic solids (neo-Hooke, Mooney-Rivlin, polynomial N = 2,
        Yeoh, Ogden N = 3, Arruda-Boyce), Hex8R, decks read by the reader
        (``verif/crash/hyperelastic``)
      - single C3D8R/Hex8R: uniaxial tension (stretch 2) and compression
        (0.5), equibiaxial (1.5), simple shear (1), hydrostatic (J = 0.729),
        free faces where the load allows, against Abaqus/Explicit 2023
      - stress and displacement histories 6e-7 to 4e-6 (all 30 cases);
        ALLSE equal to 1e-5
    * - Prony viscoelasticity, linear (``*ELASTIC`` + ``*VISCOELASTIC``)
      - single element, relaxation (shear + bulk, 2 terms), the same with
        the default ``MODULI``, cyclic (4 cycles)
      - stress 7e-6 to 2.5e-4, ALLCD 1e-5 to 2e-4 (Abaqus ALLCD is the
        viscoelastic dissipation); default ``MODULI`` = long-term confirmed
    * - Prony viscoelasticity at finite strain (Mooney-Rivlin, Ogden +
        2 terms)
      - relaxation after a finite stretch/shear ramp (long-term and
        instantaneous moduli); cyclic uniaxial stretch 0.6-1.4 (free faces);
        cyclic finite stretch and shear (rotating axes)
      - stress 1.2e-5, 1e-3; 2.5e-3 (residual element ringing); 3.7e-4.
        Abaqus reports ALLCD = 0 and keeps the viscous dissipation in ALLSE;
        ALLSE(Abaqus) = ALLSE + ALLCD here to 4e-4. The mixed transport
        used first was 19 % off in the cyclic case (see
        :class:`~crashproof.explicit.hyperelastic.Viscoelastic`)
    * - ``/MAT/LAW42`` (Ogden, 3 terms, :math:`\nu = 0.495`, ``Iform`` 1 and 2,
        with and without 2 Prony terms) read by
        :func:`~crashproof.explicit.from_radioss.model_from_radioss`, against
        OpenRadioss 20260615 (``verif/crash/hyperelastic/or_law42.py``)
      - one brick: uniaxial tension to 2, compression to 0.6, simple shear to 1,
        dilatation, uniaxial strain to 1.1; whole deck run by crashproof
        (stresses and node displacements at the OpenRadioss output times), and
        the material driven by the OpenRadioss deformation gradient
      - starter listing = reader (mu_0, K, G_i, tau_i). Elastic: dilatation
        9e-6, uniaxial strain 2e-5 / 1.8e-4, uniaxial stress 1e-3 to 3e-3
        (displacements 4e-4 to 9e-4), simple shear principal stresses 6e-3
        (components 3 %: the OpenRadioss output frame turns 0.6 degrees less).
        Prony (finite-strain form undocumented, ours Simo's): uniaxial 1.2 %,
        shear principal stresses 4.8 % at gamma 0.8 (0.4 % at 0.13)
    * - Mullins effect (Ogden-Roxburgh) on Mooney-Rivlin and Ogden
      - load 0.6, unload 0.2, reload 1, unload (smooth steps), uniaxial with
        free faces to stretch 2; finite stretch and shear
      - stress 5.5e-4 and 2.3e-5; ALLDMD (Abaqus books the damage energy
        `\phi(\eta)` there) 3e-4
    * - Rubber pad 40 x 40 x 10 mm (quarter, 2 mm C3D8R, ENHANCED / physical
        hourglass) struck by a rigid plate at 3 m/s, general contact
      - Yeoh: plate force (0.2 ms filter), largest deflection, rebound
        velocity, separation time, ALLIE; Mooney-Rivlin + Prony: the same and
        ALLCD
      - Yeoh: force 566 / 594 N (4.8 %), deflection 2.322 / 2.312 mm
        (0.4 %), rebound 2920 / 2939 mm/s (0.65 %), separation 2.42 / 2.38 ms,
        ALLIE 518.8 / 517.8 mJ; remaining differences: hourglass energy
        (ALLAE 4 % of ALLIE at the peak, ALLHG 3 %) and the contact
        formulations. Mooney-Rivlin + Prony (K0/mu0 = 500): force 610 / 636 N
        (4.3 %), deflection 1.901 / 1.903 mm, rebound 2423 / 2437 mm/s
        (0.56 %), separation 1.90 / 1.94 ms, ALLIE 550.0 / 548.5 mJ, ALLIE at
        the end 185.8 / 178.3 mJ, of which ALLCD 167 mJ here (Abaqus: in
        ALLSE)


Constraints, walls, loads and contact
-------------------------------------

.. list-table::
    :header-rows: 1
    :widths: 30 40 30

    * - Feature
      - Case
      - Agreement
    * - :class:`~crashproof.explicit.rigid.RigidBody`
      - free flight; spin about the intermediate axis (ODE solutions and
        OpenRadioss)
      - 2.3e-4; 3.8e-4 (OpenRadioss)
    * -
      - QA deck ``KIN_CONSTRAINTS/RBODY/ROTA`` (imposed rotation)
      - 1.8e-2: the slave stays at radius 1.000 in this solver, at 0.980
        after 10 s in OpenRadioss, whose update is not exactly rigid
    * - RBE2, RBE3, joints
      - bending and translation through RBE2 and RBE3; a pendulum on a joint
      - displacements, rotations and reactions 2e-6 to 1.3e-4, internal
        energy up to 3.8e-3; pendulum angle 1.6e-6 (OpenRadioss)
    * - ties onto the nodes of RBE2 and RBE3
      - force (3, -2, 5) and moment on a tied node off the segment, which is on RBE2 dependent nodes, or on the
        reference or independent nodes of one or two RBE3; both orders, torch and compiled tie
        (``tests/test_rbe.py``)
      - reactions of a clamped RBE2 and force and moment sums of the free bodies 1e-10 to 1e-12; free
        RBE2: ``F t^2 / 2M`` to 1e-9 with the tied mass; the two orders bitwise equal
    * - TYPE2 tied interface
      - ties and spot welds
      - 1e-6 to 5e-5 (OpenRadioss); an offset lap joint 1.5e-3
    * - ties with common main nodes
      - four nodes above a strip of three segments with rotations, tied by one tie or by two or four
        that share main nodes, forces and moments on the tied nodes, torch and compiled; free and
        clamped strip (``tests/test_tied.py``)
      - motion equal to that of the single tie to 1e-11; force and moment balance to 1e-12 (before
        2026-12-24 the last tie overwrote the angular accelerations: 0.45 of a moment of 0.60 was left)
    * -
      - lap joint and edge joint tied by TYPE2 with ``/DAMP``: mass damping of all dofs or of the
        rotations, stiffness damping, all nodes or the secondary nodes only
        (``connectors/tied/or_tied_damp.py``)
      - displacements, spins, reactions, kinetic and internal energy 4e-7 to 6e-6 (OpenRadioss; spins
        up to 0.16 before). Edge joint, mass damping, at the end: kinetic + internal energy
        0.706873e-3 in both codes, ``ALLWK`` 0.706872e-3, OpenRadioss 0.717175e-3 (``ALLWK`` was
        0.29e-3 when the driven dofs were damped)
    * - damping at dofs with prescribed motion
      - node held at a constant velocity with a free second dof; spring pulled by a damped driven node; mass,
        stiffness damping, dynamic relaxation (``tests/test_damping.py``)
      - no damping work at the held dof, that of the free dof to 1e-12 (-1.61 before 2026-12-24); energy
        balance of the spring: error falls with the increment
    * - tabulated plasticity with one of ``Eps_f``, ``Eps_t``, ``Eps_m`` alone
      - one point, each return mapping (``tests/test_tabulated.py``); pulled plate of Shell3, ShellQEPH
        and Shell4, compiled against torch (``tests/test_fused_shell3.py``)
      - stress and plastic strain equal in every bit to those without tension failure; failure at
        ``Eps_f`` (before 2026-12-24 the flow stress was NaN and the point elastic; with ``Eps_m`` alone it
        was zero); compiled against torch 1e-9 over the run, same deleted elements
    * - Barlat 1989 and Yld2000-2d with no flow stress left (tension softening beyond ``eps_m``)
      - one point under 40 random strain increments (``tests/test_anisotropic.py``); the pulled plate, compiled
        against torch (``*_soft0`` in ``tests/test_fused_shell3.py``)
      - zero stress, thickness strain and dissipation exact; plastic strain 0.91 to 1.00 of the
        associated one; the plate runs through and agrees with the compiled block to 1e-9 (before 2026-12-24
        torch stopped with a singular matrix)
    * - PlyDamage: a mode that starts at zero stress; ``dmax = 1`` with viscosity
      - pulled plate of [0/45/-45/90] plies on Shell3, ShellQEPH and Shell4 (``tests/test_fused_shell3.py``)
      - compiled against torch 1e-9 over the run (4 to 130 % before 2026-12-24); torch and compiled, CPU and
        CUDA, fail the same points
    * - CUDA graphs with Shell3, anisotropic shells, foams and honeycombs
      - 22 models with fixed supports and a start velocity, 300 increments, 13 of them with deleted elements
        (``tests/test_fused_graph.py``)
      - device time against the default increment 1e-9 (CPU); on CUDA (A100 slice) captured once and replayed,
        equal to the eager increment in every bit of the solver and block states
    * - loads, driven motions, pressure, gravity, planar walls and mass scaling with the time on the device
      - 221 models of shells, solids, beams, rigid bodies, a crash tube and an impact with contact and deletion; constant,
        table, jump and smooth amplitudes; restart inside an amplitude; decomposed runs
        (``tests/test_device_loads.py``, ``verif/crash/fused/check_devloads.py``, ``tests/test_distributed.py``)
      - every state, reaction and energy equal to the default mode in every bit on the CPU, with the cube of the smooth
        step evaluated in the same way; an increment recorded once and repeated to the end gives the same run
    * - round-off with Johnson-Cook rate hardening
      - strip with a hole, 3,920 shells, velocities perturbed by 1e-15, over `C`, filter and increment
        (``verif/crash/rate_stability/perturbed_strip.py``, :doc:`metals`)
      - displacements after 0.0185 ms: 4e-6 to 8e-6; 9e-8 and 2e-12 with a half and a quarter of the increment;
        1e-15 for `C \le 0.003` or with a filter of 200 kHz or lower
    * - damping at ties, RBE2 and RBE3
      - six point masses, translating or spinning, or under a varying force on a tied, reference or
        independent node; mass, stiffness and both damping terms, dynamic relaxation; torch and
        compiled ties (``tests/test_damping.py``)
      - velocities, spins and damping work equal to those without the constraint to 1e-12; momentum
        equal to that of one free node with the whole mass to 1e-11; CUDA against CPU 1e-10 (before 2026-12-24 the spin of
        the main nodes of a tie and the whole motion of an RBE2 were not damped)
    * - loads of ``t = 0`` on tied nodes and RBE3 reference nodes
      - constant force on a free body, directly and through a tie
        (``tests/test_tied.py``, ``tests/test_rbe.py``)
      - momentum ``F t`` and ``u = F t^2 / 2M`` to 1e-11 (before 2026-12-24 the first half step
        left these forces out)
    * - virtual thickness ``Thick`` of ``/PART``
      - deck with a plate of 1.5 mm and ``Thick`` 0.5: shells, their gap in ``/INTER/TYPE7``, ``TYPE25`` and ``/LINE/SURF``
        (``tests/test_radioss_part_thick.py``)
      - nodal masses, thickness and contact stiffness equal to the bit to those without it, gap from 0.5; meaning after the Reference
        Guide, ``/PART``, not compared with a run of OpenRadioss
    * - chained ties in the nodal time step
      - three plates tied by hand in a chain, stiff springs on the upper one, five kinds of ties
        (``tests/test_nodal_dt.py``)
      - all stiffness arrives at nodes with a mass, to 1e-12; the largest stable increment is 1.09 to 2.5 times the rule, by bisection (before: increment zero)
    * - largest increment of ``*DYNAMIC, EXPLICIT``
      - seven strips and a bar, fourth entry 3e-7 s, with ``SCALE FACTOR`` 1 and 0.5; Abaqus/Explicit 2021
        (``tests/test_abaqus_mass_increment.py``)
      - 5000 increments of 3e-7 s in both programs; with the factor 0.5 the bound is not scaled (Abaqus takes 2.969e-7 s, half its stable increment)
    * - ``DENSITY`` of ``*SHELL SECTION``
      - single elements (S4R, S4, S3R; three shapes), a falling element, three strips that vibrate (S4, S4R, S4R with two plies), elements with
        ``*NONSTRUCTURAL MASS`` on top and in rigid bodies; Abaqus/Explicit 2021 (``verif/crash/section_mass``, ``tests/test_abaqus_section_mass.py``)
      - Abaqus gives the element with ``DENSITY`` and the one with the density `\rho + q/t` equal node masses, rotary inertias, increments and contact histories, to all digits written;
        masses of the models equal to six digits; tip deflection within 1.4e-3 (S4), 7.1e-3 (S4R) and 4.8e-3 (plies) of its largest value
    * - ``*NONSTRUCTURAL MASS``
      - six cantilevers (S4, S4R, S3R, C3D8R) with the three units, both distributions and two definitions on one set, from an initial velocity;
        Abaqus/Explicit 2021 (``tests/test_abaqus_mass_increment.py`` checks the masses)
      - total mass 1.97176e-5 t in both; tip deflection of the S4 within 1e-4 of its largest value, S3R 0.6 %, S4R 1.5 to 3.9 %, where the same
        strips without the mass differ by 3.2 to 4.2 %. The single layer of C3D8R in bending differs by as much with as without it, so it checks the mass only
    * - ``DENSITY``, plies and ``*NONSTRUCTURAL MASS`` together
      - 40 single shells (S4R, S4, S3R; homogeneous, two metals, plies of a lamina), every form of the mass and two definitions on one set;
        Abaqus/Explicit 2021 (``verif/crash/section_mass/both.py``, ``tests/test_abaqus_section_mass.py``)
      - mass of each element within 4e-7, the digits written
    * - chained ties
      - secondary node tied to a segment whose nodes are tied themselves, both orders of the ties,
        torch and compiled; Abaqus ``*TIE`` and OpenRadioss ``/INTER/TYPE2`` decks; free edge as no
        false alarm (``tests/test_tied.py``, ``tests/test_radioss_type2.py``)
      - refused when the solver is built, naming the nodes of the deck (before: the force of the
        second tie was lost)
    * - ties on rigid bodies
      - node tied to a segment of a rigid body, or itself a node of the body, both orders, torch and
        compiled; the penalty tie :class:`~crashproof.explicit.tied_rupture.TiedType2Rupture` on a
        free rigid plate (``tests/test_tied.py``)
      - kinematic ties refused when the solver is built, naming the nodes and the body (before: the
        body did not get the force of the tie); penalty tie: plate and node move with
        `F / (M + m)` to 5e-3
    * -
      - the same joints read by :func:`~crashproof.explicit.from_radioss.model_from_radioss`
        (``Spotflag`` 0, 4, ``dsearch``; ``or_tied_compare.py --reader``)
      - displacements 3e-7 to 8e-7, reactions 1e-6 to 3e-6, external work up to 2.4e-5;
        kinetic energy 5e-4 with ``Spotflag`` 4 (OpenRadioss)
    * - TYPE2 with rupture (:class:`~crashproof.explicit.tied_rupture.TiedType2Rupture`)
      - lap joint of ``or_tied_compare.py`` with ``Spotflag`` 21 against OpenRadioss: limits
        0.1 GPa (``Rupt`` 2 and 1) and 0.02 GPa, ``Max_T_Dist`` 0.3 mm, decks read by the reader
        (``verif/crash/connectors/tied/or_type2_rupture.py``); single ties
        (``tests/test_tied_rupture2.py``)
      - force plateau (OpenRadioss = `\sigma_{max} A` = 6.000 / 1.200 kN): -2.5 % / -8.7 %;
        slip at the plateau 0.114/0.109 and 0.184/0.182 mm; 0.02 GPa: rupture at 0.341/0.346 ms,
        slip 0.308/0.302 mm; 0.1 GPa: rupture 0.414/0.446 ms (OpenRadioss slips to 0.37 mm,
        beyond its ``Max_T_Dist``, not explained: the Reference Guide defines T_Dist only as
        the tangential relative displacement, with no filter (``Ifiltr`` 0) or offset, and
        OpenRadioss breaks 0.03 ms later, the extra slip at the plateau rate);
        stiffness of the tie not documented;
        tie energy = work of its forces to 1e-12; energy balance 4.8 / 2.2 % with the shells'
        ``hg_energy='radioss'``, 0.3 / 0.2 % with ``'trapezoid'`` (same motion). With
        ``hg_visc_energy='trapezoid'`` too, the drift after the rupture stops: ``r21`` at 1 ms 0.12 %
        (0.27 % with ``'end'``); the largest error, 0.34 % (0.39 %), is the jump at the rupture, 0.07 %
        with half the time step
    * -
      - tie rupture (:class:`~crashproof.explicit.tied.TieRupture`): no-rupture run unchanged,
        release in lap shear, interaction criterion (``tests/test_tied_rupture.py``)
      - bitwise identical without rupture; energy balance 2 % at dt factor 0.3
    * -
      - nodal time step (``dt_nodal='interface'``) with a tie, an RBE2 and an RBE3 against sums over
        the nodes; free tied plates for 400 increments at that step (``tests/test_nodal_dt.py``).
        The rule follows from the mass distribution; it was not compared with OpenRadioss
      - 1e-10; energy within 0.4 % of the initial kinetic energy (0.24 %, second order)
    * -
      - time step of springs without mass and fasteners or cohesive contacts at common nodes against the largest frequency of the
        assembled system, in both orders of the blocks; 40 increments at rest (``tests/test_short_increment.py``)
      - not above the critical step, not below a fifth of it; constant to 1e-12
    * - input that is not finite
      - nan and both infinities in 17 places of a model (coordinates, velocities, masses, loads, amplitudes, motions, thickness, laws, contact, damping)
        and 6 of an Abaqus deck; infinite limits (``tests/test_finite_input.py``)
      - refused in the set-up with the array and the first index, or keyword, line and item; the limits are accepted
    * - energies that are not finite
      - load that grows beyond all numbers half way: torch, compiled, device-time mode, batch of three, two processes; history, frame, restart file, end of
        the run (``tests/test_finite_energies.py``)
      - error with time and increment at the next output; rows and the last good restart file stay; the other designs of the batch finish; both
        processes stop; no further reading of the energies from the device
    * -
      - time step of crushed three-node shells: strip pressed to a tenth of its height in torch, compiled and device-time blocks, the step
        against its definition (``tests/test_shell3.py``); QA tube ``crashtriangles`` with 1, 0.4 and 0.15 times the increment
      - stable (before: unstable); internal energy 20047, 20014, 19999 (before: 16771, 20013, 19999; OpenRadioss 20025)
    * -
      - several blocks of joints without mass (fasteners, cohesive contacts, ties with rupture, springs): all pairs of types between two
        plates and stacks of 3 to 5 layers against the largest frequency of the assembled system; runs of shell layers at 0.9 of
        the step in torch, compiled and device-time blocks, batches and two processes (``tests/test_joint_sum.py``)
      - not above the critical step, not below 0.4 of it (0.3 for a mix of nine blocks); kinetic energy below twice the first one; the same
        increments in all ways
    * -
      - largest stable increment by bisection over that rule (the smaller of the nodal and the element time
        step): two shell plates decoupled and joined by a tie, an RBE2 or an RBE3, free or with a stiff contact
        (100 times `E` per unit length) on the joined nodes, offsets up to 0.6 of the element size
      - free: 1.08 decoupled, 2.00 tie, 2.07 RBE2, 1.09 RBE3. Stiff contact: 1.00 decoupled, 1.16 and 1.04 tie
        (offset 0.2 and 0.6), 1.05 RBE2, 1.39 and 1.33 RBE3. All above the safety factor 0.9. Without the
        moments of the offsets, as before: 0.94 and 0.65 tie, 0.75 RBE2, 0.65 and 0.24 RBE3
    * - point fasteners (:class:`~crashproof.explicit.fastener.Fasteners`)
      - single CONN3D2 connector with damage against Abaqus/Explicit 2023 (linear, exponential,
        energy and mixed-mode evolution; ``verif/crash/fastener/compare_law.py``); coupling
        weights, rigid motion, distribution resultant, time step against the exact eigenvalue
        (``tests/test_fastener.py``)
      - peak force +0.2 %, failure displacement exact, ALLDMD +1.5 % (output sampling);
        rigid motion 1e-12
    * - TYPE25 memory (chunked projections, ``contact.CHUNK``)
      - 30,744-shell crash tube, torch TYPE25 on the CPU, 20 increments, chunked against one
        block (``verif/crash/contact/type25_memory.py``, ``tests/test_contact_chunk.py``)
      - ``u`` and energies bitwise equal; peak RSS 2.76 -> 1.22 GB; same time per increment
    * -
      - rotational connector damage: single CONN3D2 ``CARTESIAN, ROTATION`` against
        Abaqus/Explicit 2023, 8 cases (moment initiation on component 4, 6 and a 4-5
        potential; linear, exponential, energy softening on the rotation; translational
        initiation with a bending moment; default and listed ``AFFECTED COMPONENTS``), decks
        read by the reader (``verif/crash/fastener/compare_rot.py``, ``tests/test_fastener_rot.py``)
      - forces and moments within 7e-4 of the peak, ALLDMD −0.1 % in all cases; unaffected
        components stay elastic as in Abaqus (moment 500 N mm kept after tensile failure)
    * -
      - S4R lap shear and cross tension, one spot weld, matching 2.5 mm and non-matching 3.3/2.9 mm meshes; top-hat beam
        with 20 welds in three-point bending, against Abaqus/Explicit ``*FASTENER``
        (``verif/crash/fastener``, decks read by ``model_from_abaqus``)
      - lap shear: peak force −0.1 %, failure displacement exact, energy to failure
        −0.3 %; cross tension: reaction before failure 0.1 %, connector peak force 0.1 %,
        energy to failure 0.0 %; mesh A vs B within 1.3 % as in Abaqus. Hat: first failure at
        the same displacement, last +0.8 %, peak reaction +4.7 %, energy −3.1 % (Shell4 vs S4R
        in the plastic hat walls)
    * - compiled rigid elements, gravity and largest increment (:class:`~crashproof.explicit.fused_rbe2.FusedRBE2`, :mod:`crashproof.explicit.fused_gravity`)
      - two RBE2 with a mass on each, under three gravities, one of a part of the elements: all and some components, a skew, held and driven independent
        nodes, damping, a tie, an RBE3 between them, start velocities with a largest increment that acts, against the torch classes (``tests/test_fused_rbe2_gravity.py``)
      - 60 increments: motion, reactions and energies within 1e-10 of the largest value; default and device-time mode and an increment recorded and
        repeated bit for bit on the CPU (with damping 1e-10 between the first two), 1 and 3 threads too; restart files between torch, compiled and both modes. Not run on CUDA
    * - compiled springs of nodes tied twice (:class:`~crashproof.explicit.fused_tie_penalty.FusedTiePenalty`)
      - 300 random springs to segments and to surface averages with rows of different length, against the torch block; a small drop test with nine ties, a closed chain,
        general contact with friction and edges, weight and point masses (``verif/crash/fuselage_drop/small_drop.py``, ``tests/test_fused_tie_penalty.py``)
      - forces, moments, energies and time steps within 1e-13 of the largest value, 1 and 4 threads bit for bit; the drop test with springs in torch, recorded and
        repeated, and continued from a restart file of the other kind within 1e-10, default and device-time mode bit for bit on the CPU. Not run on CUDA
    * - compiled couplings (:class:`~crashproof.explicit.fused_rbe3.FusedRBE3`)
      - two couplings that share nodes, with skewed weights, reference nodes with and without mass and rotary inertia, free rotations, prescribed
        independent nodes, damping, a tie on both kinds of nodes, an RBE2 between them, against the torch class; default and device-time mode on the CPU
        (``tests/test_fused_rbe3.py``)
      - 60 increments: motion, reactions, energies, `A` and the forces within 1e-10 of the largest value; device-time mode within 1e-12; 1 and 3
        threads and a restart bit for bit. Not run on CUDA
    * - time step of connectors and springs on couplings
      - compiled bound against torch for ends on couplings, an RBE2, a rigid body, point masses and prescribed nodes; ``Spring4`` and ``Spring13``
        without mass on a coupling against the closed form, alone, side by side with a dashpot and with a connector (``tests/test_connector_step.py``)
      - bounds within 1e-9 over 80 increments; increment of the spring within 1e-3 below the critical one, where it was 45 times the critical one
        before and the energy grew without limit
    * - drop test of a fuselage section, 170 000 ``S4`` shells, 30 seats on connectors and distributing couplings (``verif/crash/flying_v``)
      - the first 3.4 ms after the contact with the ground, against Abaqus/Explicit 2021 in double precision on the same deck: energies, contact impulse, velocities of seats, their bases and
        nodes of the floor (rms over the time, in parts of the largest change); the lists of tied nodes
      - internal energy 0.2 %, of frames, skin and floor beams 0.3 %; impulse 2 to 3 %; seats 0.04 %, floor 0.7 %, bases 2.0 % (9.5 % without ``coupling_added_mass``); five of six lists the same, one
        with 10 nodes of 670 too many
    * - connectors between two nodes (:class:`~crashproof.explicit.connector.Connectors`)
      - ``CARTESIAN``, ``CARDAN``, ``ROTATION``, damping, oblique axes, turning first node, nodes at one place and apart, against
        Abaqus/Explicit 2021 (21 two-node cases, ``verif/crash/connectors/two_node``) and closed formulas (``tests/test_connector.py``)
      - increment 2.5e-5 s: elastic cases within 1.4e-5 of the peak displacement and 7e-6 of the peak angular velocity; damped cases within
        1e-3, falling with the increment; energy balance 2e-7; compiled equal to torch to 1e-15
    * -
      - 100 kg on a connector on a distributing coupling of an 8 mm plate that falls on a rigid ground at 3 m/s, against Abaqus/Explicit 2021
        (S4R, general contact; same directory)
      - vertical acceleration of the mass: peak +0.1 %, rms difference 0.5 % of the peak; kinetic energy 0.3 %, internal energy 1.2 %, external work 0.08 %; the
        sideways motion differs by 7 % because the plate slides 0.16 mm farther on the ground. Balance 8e-4 in both codes
    * - bolt pretension (:class:`~crashproof.explicit.pretension.PretensionSection`)
      - beam, solid (surface cut) and fastener sections: preload, lock, adjust mode,
        locked section carrying added load, energy balance ``ALLIE = ALLWK``
        (``tests/test_pretension.py``)
      - preload 1e-6 to 2e-3 (solid: stress 100.2 / 100 MPa); adjustment ``FL/EA`` 5e-4;
        energy balance 1e-3
    * -
      - OpenRadioss ``/PRELOAD/AXIAL`` (beam) and ``/PRELOAD`` (Hex8 bolt cut by a
        ``/SECT``), P = 10 kN, decks of ``verif/crash/pretension/or_decks.py`` read by
        :func:`~crashproof.explicit.from_radioss.model_from_radioss`, against OpenRadioss
      - preload after the ramp: beam 10000 / 9998 N (OpenRadioss mean, oscillating
        9925-10053, undamped); solid 9999 / 9705-9772 N (OpenRadioss force taken as the
        time derivative of the section output, see the notes); here the bolt is at rest
        (kinetic energy 1e-8 of the strain energy)
    * - hand-over of a preloaded state (:mod:`~crashproof.explicit.handover`)
      - beam and solid bolts: preload run, state file (``.h5``, ``.npz``), new model
        started from it (``tests/test_pretension.py``)
      - at rest: kinetic energy < 1e-9 of the strain energy, preload drift 1e-9 (beam),
        2e-5 (solid)
    * -
      - fibre beam and truss bolts; cantilever bent, twisted and stretched to 3 % plastic strain; truss with
        plasticity, gap and strain limit; section forces of a ``beam`` group on fibre beams of four sections
        (``tests/test_handover_line.py``)
      - at rest and drift as above; lengths and masses before the preload 1e-12; stresses of the points 1e-9;
        after a reversed load the end forces of the run without hand-over to 1e-3; section forces 1e-10
    * -
      - ``Beam`` cantilever bent, twisted and stretched into the plastic range, state file (``.h5``, ``.npz``),
        then loaded further; the same with a restart file written half way, while an element is being removed
        (``tests/test_handover_line.py``)
      - hand-over: state, length and mass bit for bit, at rest as above, further load to 1e-9 (forces and plastic
        strain); restart: bit for bit
    * -
      - bolted lap joint (S4R plates, B31 bolt coupled to washers, three friction pairs
        mu = 0.2), P = 10 kN then 1 mm pull, against Abaqus/Standard (``*PRE-TENSION
        SECTION``) and Abaqus/Explicit ``*IMPORT`` of that state (``verif/crash/pretension``,
        ``results/summary.txt``)
      - preload 10000 N in all cases; adjustment 0.0113 / 0.0070 mm (penalty contact
        compliance). Slip load 3929 / 3937 N (2 mu P: plate-plate and washer path, each mu P),
        force-displacement RMS difference 0.05 of the slip load (before the stick/slip friction
        of contact pairs: 2020 N, the viscous friction could not hold the washer path).
        Hand-over of the Standard state, locked: the bolt drops to 6216 N (Abaqus/Explicit
        ``*IMPORT``: 3900 N), the contact penetration is not in the state, slip 2454 N =
        0.39 x bolt force (Abaqus ``*IMPORT`` 1536 N, also 0.39); with a 1 ms force-controlled
        settle 9979 N during slip, slip 3935 N. crashproof state written and restarted: KE
        3e-6 mJ at t = 0 (1e-7 of IE), bolt drift 5e-6 (before the contacts entered the
        initial accelerations: 0.9 mJ, 9200-11280 N)
    * - hand-over file version 2 (contact state, :mod:`~crashproof.explicit.handover`)
      - format round trip (``.h5``, ``.npz``, version 1 still read, shape/sign checks); two
        beams pressed on a two-segment plate (Type7, OpenRadioss projection and closest point
        with friction), state imported into models with 0.1, 1 and 10 times the penalty;
        offset dropped on opening (``tests/test_handover_v2.py``)
      - contact forces of the file at t = 0 to 1e-10; at rest (KE < 1e-9 of the strain
        energy), beam forces 1e-6, energy balance from t = 0 1e-6 (initial contact energy
        in ``ALLCT``); without the contact data (v1) the forces are off by more than 10 %
    * -
      - bolted lap joint: Abaqus/Standard state with ``COPEN``/``CNORMF`` per secondary node
        (``extract_abq.py``) imported without settle step, pulled 1 mm; against
        Abaqus/Standard (``CFNM`` history of the three pairs), the v1 file with and without the
        1 ms settle, and the round trip crashproof -> file -> crashproof
        (``verif/crash/pretension``, ``results/summary.txt``)
      - t = 0: washer and plate-plate normal forces 9999.0 / 9999.6 / 9999.0 N = Abaqus to
        1e-12 (v1: 2418 / 2253 / 2418 N), bolt 9999.7 N, KE 2e-7 mJ (v1: 0.51 mJ), offsets
        0.12-0.13 % of the gap. Pull: plate-plate force at u = 0.1 / 0.3 / 1 mm 9873 / 9848
        / 9842 N (Abaqus 9706 / 9731 / 9772; v1 + settle 9903 / 9840 / 9737), slip 3962 N
        (Abaqus 3937, +0.6 %; v1 + settle 3935), force-displacement RMS 0.052 of the slip
        load (v1 + settle 0.051). Energy balance from t = 0 5e-4 of IE (a 1e-2 mJ relaxation
        of the S4R stresses in the first 10 us; crashproof state: 1.4e-5). Round trip: the
        offsets vanish (2e-11 of the gap), the restart from the file stays at rest as with v1
        (KE 3e-6 mJ), the pull from the file = the continuous run (slip 3928.8 / 3928.6 N)
    * - hand-over through a TYPE25 contact, torch and compiled
        (:mod:`~crashproof.explicit.handover`)
      - two hexahedral blocks with non-matching meshes pressed together, solid faces and shell
        faces; state imported with and without contact data into 0.1, 1 and 5 times the penalty;
        one-sided file; opening and closing; nodes beside a solid face; sudden load
        (``tests/test_handover_type25.py``)
      - with contact data: nodal contact forces at t = 0 to 1e-8 F, at rest afterwards (KE < 5e-7 of
        IE, from the import of the element stresses), energy balance 1e-6; opening and closing:
        balance within 2 % at 0.2 of the element time step (error proportional to the step squared).
        Without contact data and the same penalty: forces to 1e-4 F; another penalty: off by more
        than 30 %. Compiled = torch to 1e-11 over 10 increments (then round-off decides ties of the
        pair selection: forces to 1e-3 F), on the CPU and on CUDA. Sudden load, 0.45 of the step:
        balance within 0.4 % of the work, with every jump law
    * - friction state in a hand-over (``force_t``), TYPE7 and TYPE25
      - pressed blocks sheared below and up to the friction limit, brought to rest and imported with 1
        and 5 times the penalty, torch and compiled (``tests/test_handover_friction.py``); bolted lap
        with the ``CSHEARF`` of Abaqus/Standard (``verif/crash/pretension``)
      - nodal contact forces at t = 0 to 2e-6 of the clamping force, then at rest (KE below 0.5 % of
        that without ``force_t``), shear force kept to 0.2 %. Lap: the friction of the preload is 11
        to 23 N of 10 kN, the slip load does not change (3978.0 N ``one_sided``, 3976.0 N TYPE7)
    * - TYPE25 hand-over with a stiffer penalty, long run
      - the sheared blocks with 5 times the penalty over 3e-5 s, torch and compiled
        (``tests/test_handover_friction.py``); eigenvalues of the finite-difference tangent of
        the start
      - KE falls from 1.6e-7 to 0.8e-7 mJ (before: grew to 4e-3 mJ, because the pairs loaded with the full and
        unloaded with the reduced stiffness); asymmetry of the tangent 2.7e-2 -> 7e-5, growth rate 6.7e4
        1/s -> 0. TYPE7 does not grow
    * - contact data in a hand-over to TYPE24
      - pressed and sheared blocks, symmetric and node group against a surface, solid and shell faces, 1 to 5
        times the penalty, state of a TYPE24 or a TYPE25 (``tests/test_handover_type24.py``)
      - nodal contact forces at t = 0 to 2e-6 of the clamping force, then at rest (KE below 1e-6 of the
        strain energy)
    * - broad phase of the torch contacts with a far node, a very large segment, a very long edge
      - 11 scenes in fp64 and fp32 against all pairs, size of the largest tensor (``tests/test_box_candidates.py``)
      - the same pairs in the same order; at most 200 entries per point (before: all pairs)
    * - repeated secondary nodes (TYPE7)
      - list with and without copies (``tests/test_contact.py``)
      - bitwise equal after the removal
    * - TYPE25 and TYPE24 on solid faces: which nodes are in contact
        (:func:`~crashproof.explicit.contact.in_front`)
      - nodes at, below and beside the border of a flat strip; concave (10 to 90 degrees) and
        convex edges; 400 random nodes, five angles, with triangles, compiled against torch
        (``tests/test_contact_beside.py``)
      - force = stiffness x depth in front of the face, none beside it; no gap below a concave
        edge; 1e-10. TYPE24 also keeps the remembered face of a node deeper than half the element size
    * - TYPE25 with one pass (``one_sided=True``)
      - pressed blocks against the first pass of the contact with two passes
        (``tests/test_handover_type25.py``); bolted lap (``handover_t25_one``)
      - bitwise (solid faces), 1e-10 (shells). Lap, mean pull force over u = 0.3 to 1 mm: 3978.0 N at
        a bolt force of 10051 N (TYPE7 3976.0 N, 10047 N; two passes 4046 N, 10220 N); slip load as in
        the row above 3963.6 N (TYPE7 3962.1 N, two passes 4033.3 N)
    * -
      - bolted lap joint with its three contact pairs as TYPE25 (``verif/crash/pretension``,
        ``handover_t25_v1`` / ``_v2``), Abaqus/Standard state, no settle step
      - v2: normal forces at t = 0 9999.0 / 9999.6 / 9999.0 N = Abaqus, KE 1.9e-7 mJ (as Type7),
        energy balance 5e-4 of IE; pull: plate-plate force 10029 / 10041 / 10065 N at u = 0.1 / 0.3
        / 1 mm (Abaqus 9706 / 9731 / 9772, Type7 9873 / 9848 / 9842), slip 4033 N (Abaqus 3937, +2.5
        %; Type7 3962), force-displacement RMS 0.056 of the slip load. v1: 4834 / 4504 / 4834 N at t
        = 0 (twice Type7: two passes), slip 3092 N. The late slip comes from the second pass, which
        the one-sided file leaves at touch without force (:doc:`explicit_initial_state`): mean force
        over u = 0.3 to 1 mm 4046 N, with that pass switched off 3978 N, Type7 3977 N; friction
        force / normal force = 0.2 in all of them. CUDA (compiled, A100 MIG) = CPU to 2e-3 N over
        the pull
    * - time-step erosion (:class:`~crashproof.explicit.failure.TimeStepErosion`) with compiled elements
      - Hex8R, Shell4 and ShellQEPH blocks on the CPU and on CUDA against torch
        (``tests/test_restart_compiled.py``)
      - same elements deleted, no force or energy in them afterwards, time step of the elements left;
        displacements 1e-10 (CPU), 1e-9 (CUDA)
    * - increment after a deletion by :class:`~crashproof.explicit.failure.TimeStepErosion`
      - every shell, solid, line and joint, a third of the elements deleted, compiled against torch and a batch against the single
        run (``tests/test_matrix.py``)
      - same elements left, time steps and increments 1e-9 (compiled), 1e-12 (batch); CPU only
    * - viscous hourglass work of the shells (``hg_visc_energy``)
      - Shell4 and ShellQEPH, torch and compiled: one element with a constant hourglass velocity and
        a free one (``tests/test_hg_visc_energy.py``); bolted lap
      - with ``'trapezoid'`` the booked energy is the work of the nodal forces (free element: 3e-7 of the
        kinetic energy; ``'end'``: 6e-8 to 4.5e-2), same motion. Bolted lap: same balance with both
        (4e-6 of the work), the viscous hourglass work is negligible there
    * - cohesive contact (:class:`~crashproof.explicit.cohesive_contact.CohesiveContact`)
      - single pair, patch, rotation and bending tests (``tests/test_cohesive_contact.py``):
        tractions of the law, exact gradient (finite differences), rigid motion, no slip in
        bending of the bonded pair, ``G_c`` per area, time-step bounds against eigenvalues
      - 1e-12 to 2e-3
    * -
      - DCB, ENF and SLB on two Shell4 strips (h = 3 mm, 0.5 and 1 mm meshes) against
        Cohesive8 and LEFM (``verif/crash/cohesive_contact/strips.py``)
      - peak / LEFM: DCB 0.90, 0.96 (Cohesive8 0.89, 0.90); ENF 0.91, 0.91; SLB 0.95, 0.97
        (Cohesive8 0.91, 0.92). ALLDMD within 2 % (DCB, SLB) and 4 % (ENF) of Cohesive8;
        dissipated energy per released area ``G_c`` within 2 %
    * -
      - DCB and ENF, h = 1.5 mm, against Abaqus/Explicit 2023 (S4R, surface-based cohesive
        behavior in general contact; ``compare_abaqus.py``)
      - ALLDMD -3 % (DCB), -16 % (ENF; Cohesive8 -14 %); ENF peak -2 %; DCB peak -28 %
        (Abaqus 25 % above LEFM, crashproof 10 % below); pre-peak force -15 % / -7 %
    * -
      - offset ``'filtered'`` (arms on smoothed shell rotations): same strips and Abaqus
        comparison (the removed offset ``'averaged'`` was checked the same way; historical)
      - ``'filtered'``: peak / LEFM DCB 0.95, 0.90; ENF 0.92, 0.91; SLB 0.94, 0.93; ``G_c``
        per area within 1.6 %; Abaqus ALLDMD -4 % (DCB), -16 % (ENF), ENF peak -2 %
    * -
      - transverse-shear error of ``'normals'`` in the impact demonstrator
        (``shear_diag.py``): separation against Mindlin arms
      - difference equal to the shells' own `(t/2)\gamma` terms to 3 digits; above the
        shear onset over the whole plate by 0.3 ms
    * -
      - impact demonstrator [0/90]s, 9 J, 1.6 mm mesh, 10 ms (``impact_demo.py``)
      - ``'filtered'`` (default): released 77 and 1298 mm2 under the impactor
        (``'rotations'`` 90 and 1280), energy balance -0.8 %; ``'normals'``: interfaces
        damaged everywhere
    * -
      - layer contact (TYPE7 coupled to the interface): stacked plates
        (``tests/test_layer_contact.py``) and the impact demonstrator to 1.6 ms,
        h = 4, 2.667, 2, 1.6 mm (``verif/crash/layer_contact/probe.py``)
      - bonded stack bitwise equal to the interface alone; release in shear under
        compression: balance < 0.2 %, contact work = stored energy within 1 %;
        demonstrator h = 2: contact residual -1.2 / -6.3 mJ with the release
        offset (-155 / -17 without; h = 1.6 without: -465 / -30, the reported
        +4-5 % balance that left out ALLCT)
    * -
      - impact demonstrator with layer contact, 1.6 mm mesh, ``'auto'``, plies with
        ``dt_damaged`` (``impact_demo.py 1.6 10e-3 cpu default _ct_dtdam 1 dtdam``)
      - rebound (v = 0 at 1.85 ms, impactor leaves at +771 mm/s at 6.6 ms; none without
        layer contact); released 2747 / 2138 mm2 (77 / 1298 without); balance with ALLCT
        +0.25 %; without ``dt_damaged`` a PlyDamage element diverged at 2.07 ms (cause: the
        drilling penalty on the current area, fixed 2026-12, next row)
    * -
      - impact demonstrator with layer contact, 1.6 mm mesh, all solver defaults (drilling on
        the initial geometry, no dt option) and the former sections, 1-point outer plies
        (``impact_demo.py 1.6 10e-3 cpu default _ct_onepoint 1 sections=onepoint``, results
        ``impact_h1.6_cpu_ct_onepoint.*``; ``verif/crash/ply_blowup/probe.py`` to 10 ms)
      - no divergence; rebound (v = 0 at 1.86 ms, impactor free at 4.5 ms with +1363 mm/s);
        released 2657 / 1779 mm2; balance with ALLCT within +0.51 % (to 10 ms: -0.12 %);
        ALLHG/ALLIE 31 % at 4.5 ms (34 % at 10 ms), see the hourglass row
    * -
      - impact demonstrator (two interfaces) with the time step that adds both interfaces, since 2026-12-27; compiled blocks, h = 4 mm to
        3 ms and h = 2.667 mm to 1.3 ms against the step before. The other rows of the demonstrator were made with the step before
      - 15 % and 31 % more increments; impactor velocity +2277 (before +2226) and -1041 mm/s (-1025), released 1712 / 368 mm2
        (1808 / 384) and 2140 / 363 (2155 / 384), energy balance within 0.1 %
    * - automatic layer contact (``CohesiveContact(layer_contact='auto')``, default)
      - stacked shell plates, release in shear under compression
        (``tests/test_layer_contact.py``); switches (off, contacts given, no
        thicknesses, solids)
      - bitwise equal to the TYPE7 built by hand; no contact when it does not apply
    * - drilling penalty on the initial geometry (``Shell4.drill_geometry =
        'initial'``, default since 2026-12), torch and compiled
      - closed drilling cycle through a geometry squashed to 2 % of its height
        (``test_drilling_closed_cycle_with_crushing``); compiled = torch
        (``test_fused_shell.py`` ``*+drill_init``, ``*+drill_cur``); impact
        demonstrator with layer contact from the 1.9 ms restart
        (``verif/crash/ply_blowup``); Hashin strips and notched laminate rerun
      - cycle ends at 0 (round-off; ``'current'``: stored 6.1e-3, ends at -5.0e-3 with a
        residual moment); compiled = torch < 1e-12; demonstrator passes 2.065 ms (element
        1315, d_mc = 1, flattened to 0.003 mm2: drilling energy -60 mJ with ``'current'``);
        strips unchanged to 1e-6, laminate force to fibre-failure onset unchanged (2047 N at
        0.100 mm, Abaqus 2042), peak 2158 -> 2176 N (Abaqus 2256), ALLDMD +0.09 %
    * - hourglass energy of stacked shells (``verif/crash/hourglass``)
      - split of ALLHG per
        ply, mode and damage state in the impact demonstrator, h = 1.6, 2, 2.667 mm to
        2.6 ms; points per ply, hourglass coefficients, ShellQEPH; warning for sections
        without bending stiffness; deleted element keeps its ALLHG
        (``test_bending_free_section_warns``, ``test_hourglass_energy_kept_after_deletion``)
      - 1-point outer plies: ALLHG/ALLIE 21 / 12 / 15 % (h 1.6 / 2 / 2.667), 63-76 % of it
        the viscous rotational hourglass of the outer plies; 2-3 points per ply: 3.1-3.9 %
        (h 2.667); hm, hf: 12-16 %; hr 0.001: 7 %; damaged-stiffness hourglass (rejected):
        32 %. Demo h 1.6 with its default sections since 2026-12-21, two Gauss points per
        ply (``impact_demo.py 1.6 10e-3 cpu default _ct_gauss2 1``, results
        ``impact_h1.6_cpu_ct_gauss2.*``): ALLHG/ALLIE 2.1 % (1-point outer plies 31 % at
        the stop), balance +0.09 %, impactor free at 3.5 ms with +2210 mm/s (+1363),
        released 2734 / 1065 mm2 (2657 / 1779), ply ALLDMD 914 mJ (1621), 4.3 h (6.3 h)
    * - planar rigid wall
      - wall deck
      - 7 digits (OpenRadioss)
    * - cylindrical, spherical, finite planar walls
      -
      - about 1e-7 (OpenRadioss)
    * - contact with a rigid body whose nodes carry no mass
        (:func:`~crashproof.explicit.rigid.contact_masses`)
      - rigid plate (mass on the master or on the card) on an elastic block,
        TYPE7 and TYPE25; compiled TYPE25; Abaqus cap with the mass on the
        reference node (``tests/test_rigid_contact_dt.py``)
      - time step stays at the element step (before: 0 with TYPE25, 6e-18
        with TYPE7); energy balance 3e-3; compiled = torch
    * - follower pressure ``/PLOAD``
      - inflated cylinder; plates
      - 2-3 % (closed form); 4e-7 to 1e-4 (OpenRadioss)
    * - TYPE7
      - QA deck ``INTERF/INT_7/friction`` (3 shells, friction 0.2)
      - kinetic energy 3.2e-2, external work 9.6e-3 (OpenRadioss)
    * -
      - QA deck ``AMS/boxbeam`` without ``/AMS`` (897 shells, two TYPE7)
      - internal energy at 0.1, 0.2, 0.3, 0.4 ms: 1.151e4 against 1.153e4,
        2.397e4 against 2.398e4, 2.882e4 against 2.881e4, 3.189e4 against
        3.187e4 (OpenRadioss)
    * - TYPE11, TYPE24
      - edge-to-edge and general contact cases
      - 4e-4 to 3e-3 (OpenRadioss); TYPE24 books the friction as
        dissipation where OpenRadioss reports the friction work
    * - selective mass scaling
      - clamped QEPH plate under ``/AMS``; shell resultants
      - about 1e-3; 7e-3 and 2e-3 (OpenRadioss)

The boxbeam deck shows why the conventions matter: with the closest-point
projection of the contact, the internal energy at 0.3 ms was 3.625e4
against 2.881e4. The flat impactor of the deck pushes the top edge nodes
sideways in OpenRadioss, by about 1e-3 of the normal force, through the
blended projection of its TYPE7; the walls then fold outward in OpenRadioss
and inward in a closest-point contact, a different crush mode. With the
blended projection both codes fold the same way.


Whole decks, output and control
-------------------------------

.. list-table::
    :header-rows: 1
    :widths: 30 40 30

    * - Deck or feature
      - Case
      - Agreement
    * - QA deck ``CRASH/crashsection/box1_42``
      - 140 shells, Johnson-Cook with rate, rigid impactor, rigid wall,
        added mass; through the deck builder
      - 1e-5 to 1e-4 (OpenRadioss); its section force 8.7e-5
    * - QA deck ``onefile_rad`` (CRA2AV4)
      - 768 shells, TYPE7, rigid body, four rigid walls, 20 ms in 22,672
        increments (OpenRadioss: 22,695)
      - internal energy 8.6e-4, kinetic energy 7.7e-5 (OpenRadioss)
    * - ``/DAMP``
      - damped plate, with the shortened increment
      - 7e-5 (OpenRadioss)
    * - initial state
      - continuation of a pre-stressed plate (``/INISHE``, ``Ishell 1``)
      - internal energy 2e-7, kinetic energy 4e-6, plastic work 7e-3
        (OpenRadioss)
    * - imperfections
      - buckling of a simply supported plate
      - -0.2 % against the classical solution
    * - restart
      - run interrupted and continued
      - bit for bit
    * - restart and hand-over with compiled blocks
      - 26 cases (Shell4, ShellQEPH, layered sections, Hex8R, TShell8, Tet4, Tet10M, Penta6,
        Cohesive8, TYPE25, rigid bodies, ties; default and device-time mode): compiled run
        continued from a file against the uninterrupted compiled run; a torch file continued
        compiled; ``ALLIE`` after a hand-over, compiled against torch
        (``tests/test_restart_compiled.py``)
      - every entry of the state bit for bit on the CPU; torch file 1e-9; ``ALLIE`` 1e-9 (before:
        the compiled solids went on from the unrestored state, ``ALLIE`` 4 % low)
    * - energy balance
      - spring-mass system; impulse of a step in a prescribed velocity
      - energy balance second order in the increment; the work of the
        impulse included (tests)
    * - conventions that the OpenRadioss manuals leave open
      - small runs of the OpenRadioss binary (``verif/crash/conventions``): parameters of ``Iflag = 1``
        of ``/MAT/PLAS_JOHNS`` printed by the starter; nodal masses of ``/ADMAS`` types 3 and 4; which
        nodes a plane and a parallelogram wall catch, and the velocity it gives them (free, tied, with
        friction, moving with a finite mass); columns of ``/SHELL`` and ``/SH3N`` cards in decks and state
        files; local axes of ``/PROP/KJOINT2``; in-plane axes of distorted shells without and with
        ``/SHFRA/V4``
      - 10 digits; 3e-7; 40 of 40 nodes for both walls, 41 of 41 with the options (velocities 4e-7);
        same thickness; 9e-8; 7e-5 degrees


.. _explicit-verification-output:

Abaqus decks read by the reader
-------------------------------

:doc:`explicit_abaqus_decks`: the same ``.inp`` run by Abaqus/Explicit 2023
(one core, double precision) and read by
:func:`~crashproof.explicit.from_abaqus.model_from_abaqus` into the general
solver (CPU, double precision). Script and decks:
``verif/crash/abaqus_reader`` (``decks.py`` writes the decks,
``compare.py run``/``table`` runs and compares them; results in
``runs/results.json`` and ``runs/table.md``); the follow-up cases (Simpson
rule, rigid bodies with massless nodes, tetrahedra and wedges) in
``verif/crash/abaqus_followup`` (same scripts). A number is the largest
difference over the history divided by the largest absolute Abaqus value.

.. list-table::
    :header-rows: 1
    :widths: 24 46 30

    * - Case
      - Quantities
      - Agreement
    * - ``se_s4r``: one S4R, tabular J2, prescribed stretch and shear
      - reaction forces; ALLIE, ALLWK, ALLPD
      - 7e-3 to 4e-2; 2e-4 to 2e-3
    * - ``se_c3d8r``: one C3D8R, Johnson-Cook with ``*RATE DEPENDENT``,
        ENHANCED hourglass
      - reaction forces; ALLIE, ALLWK; ALLPD
      - 2e-4 to 3e-3; 3e-4; 7e-3
    * - ``se_noamp``: ``*BOUNDARY`` without amplitude
      - top displacement held, as Abaqus does
      - equal (0)
    * - ``impact_steel``: rigid cap (``*RIGID BODY``, instance translated
        and turned) on a Johnson-Cook plate, general contact with friction
      - impactor displacement, velocity; ALLIE, ALLKE; ALLPD
      - Simpson rule (``thickness_rule='simpson'``, as Abaqus; cap mass on
        its reference node): 3.8e-3, 8.4e-3; 8.3e-3, 7.2e-3; 2.4e-2 (end
        694 and 706 mJ); with 9 points 2.4e-3, 7.2e-3; 8.9e-3, 6.9e-3;
        2.3e-2. With the trapezoidal weights (``thickness_rule='trapezoid'``)
        1.1e-2, 1.9e-2; 1.8e-2, 2.0e-2; 0.13 (782 mJ), the same as with the
        former mass spreading of the reader
    * - ``plate_hashin``: [0/90/90/0] composite plate, Hashin with energy
        evolution, struck by a rigid cap
      - impactor displacement, velocity; ALLIE, ALLKE; ALLDMD (end 258
        and 267 mJ)
      - 4.7e-2, 5.3e-2 (rebound velocity 0.9 % higher); 4.8e-2, 5.4e-2;
        0.23 (3.3 % at the end): the damage energy rises from 29 to 222 mJ
        in 50 us, and the rise comes 2 to 8 us later than in Abaqus. With 5/6
        in place of the transverse shear stiffness of the plies 5.9e-2, 5.5e-2;
        6.0e-2, 6.7e-2; 9.9e-2 (1.7 % at the end)
    * - ``mixed_tet``: three steel columns (C3D4, C3D10M, C3D6; 96, 96, 32
        elements, tabular J2), each struck by a rigid plate whose mass is
        all on its reference node, general contact
        (``verif/crash/abaqus_followup``)
      - plate displacement and velocity, top-centre displacement of each
        column; ALLIE, ALLKE; ALLPD (end 13185 and 13350 mJ)
      - C3D4 / Tet4 2.3e-2, 2.6e-2, 3.7e-2; C3D10M / Tet10M (now
        :class:`~crashproof.explicit.c3d10m.C3D10M`, 3.0e-2) 2.5e-2,
        1.5e-2, 1.9e-2; C3D6 / Penta6 2.5e-2, 2.4e-2, 4.2e-2 (peak plate
        displacement 1.8, 1.1, 2.1 %; rebound velocity +4.0, -4.7, +5.3 %);
        1.6e-2, 1.1e-2; 1.4e-2
    * - ``dcb_coh``: double cantilever beam, C3D8R arms, COH3D8 (QUADS, BK)
      - tip force (peak 18.21 and 18.26 N); ALLIE, ALLDMD; deleted cohesive
        elements
      - 0.17 over the history (oscillations after the peak shifted in time),
        peak 3e-3; 6e-3, 1e-2; 104 and 104
    * - ``mode1`` (COH3D8 mode-I element of the cohesive verification)
      - reaction force; ALLIE, ALLDMD
      - 1.8e-2 (peak 4e-3); 5e-5, 5e-3
    * - ``cant2_enhanced`` (C3D8R cantilever of the hexahedron verification)
      - tip displacements; ALLIE, ALLWK
      - 1.0e-3 to 1.8e-3; 1.0e-3
    * - ``cant10_enhanced`` (SC8R cantilever of the thick-shell verification)
      - load-point displacement; ALLIE, ALLWK
      - 3.1e-4; 3.9e-4, 4.2e-4
    * - ``ft`` (one S4R, Hashin fibre tension of the ply-damage verification)
      - reaction force (peak 216.1 and 217.5); ALLIE, ALLWK; ALLDMD
      - 2.0e-2; 4.6e-3, 4.5e-3; 1.1e-2

The general contact of Abaqus/Explicit scales the contact thickness of the
shells back to 0.3 times the facet diagonal on these 1 mm meshes (factor
0.42426 in the status files); without that cap the impactor touched the
plate 0.25 mm early and the impact histories differed by 12-35 %.

The decks of the coupon solver (:func:`crashproof.build.model_from_deck`,
``reader='input'``) give the same model through the new parser as through
the coupon reader: nodes, connectivity, materials, orientations, prescribed
nodes and values, groups, step time and amplitude, bulk viscosity and mass
scaling all equal, and 20 increments of the coupon solver bit for bit equal,
on the two single-element decks of ``tests/data`` and three full coupon
decks (12,925 to 53,559 nodes; ``coupon_readers.py``).


Run folders for AI agents
-------------------------

Checks of :doc:`explicit_agent_output` (``tests/test_results.py``; scripts in
``verif/crash/output/``, results in ``verif/crash/output/results/``):

.. list-table::
    :header-rows: 1
    :widths: 30 40 30

    * - Check
      - Case
      - Result
    * - ``history.h5`` against the ``th_to_csv`` CSV of ``run_rad.py``
      - QA deck ``box1_42`` (rigid impactor, rigid wall with lagged columns):
        357 columns x 101 rows; ``AL_MEMBRANE``: 143 x 200
      - equal to the CSV to its last digit (36,057 and 28,600 values, 0
        differences); titles kept
    * - ``history.h5`` and ``fields.h5`` of ``run_coupon.py``
      - single hexahedron, nylon, 41 rows, 5 frames
      - ``_fd.csv`` to its last digit (``%.8g``); frames equal to the npz
        after the same float32 cast
    * - round trip
      - shell strip: every history row against the solver state of its
        increment, last frame against the solver arrays, float32 frames
      - bit for bit; float32 rounding error recorded, at most 2^-24
    * - summary metrics
      - recomputed with numpy from ``history.h5``
      - equal (peak, time of peak, final, energy balance, ratios, checks)
    * - robustness
      - status rewritten 1500 times under a concurrent reader; exception and
        Ctrl-C during a run; h5py missing; stale status; restart with the
        output attached
      - no partial read; ``error.json`` and a ``failed``/``killed`` summary;
        clear ImportError, JSON-only folder; state ``stale``; restart loads
        and continues bit for bit
    * - cost per increment (CPU, 4 threads,
        ``agent_output_overhead.py``)
      - QA ``CRA2AV4`` (768 shells, TYPE7, 4 walls, 25.3 ms/inc); reduced
        crash tube (120 shells, 45.5 ms/inc)
      - history at ``/TFILE``: 0.18 % and 0.17 %; a row every increment:
        0.55 % and 0.35 %; status rewritten every increment (bound, not a
        use): 2.5 % and 1.5 % (time inside the output; A/B block pairs agree
        within their 0.5-1.7 % scatter)

.. _explicit-verification-design-checks:

Design checks
-------------

Checks of :doc:`design_checks` (``tests/test_failure_index.py``, ``tests/test_quasi_static.py``,
``tests/test_modes.py``):

.. list-table::
    :header-rows: 1
    :widths: 30 40 30

    * - Check
      - Case
      - Result
    * - reserve factor of Tsai-Wu
      - 400 random plane stresses against the root of the polynomial by bisection
      - equal to 1e-10
    * - all criteria on the failure surface
      - stress times its reserve factor, 400 stresses, 8 criteria
      - exposure 1 to 1e-9
    * - laminate [0/45/-45/90]
      - membrane strain and curvature, three shells, four criteria, against lamination theory
      - reserve factor to 1e-3 (finite strain 2e-4); same ply and mode
    * - damaged ply
      - transverse tension to three times the initiation strain, torch and compiled
      - 1/3 within 2 %, although the nominal stress has dropped
    * - transverse shear through a section
      - parabola, sandwich `V/d`, equilibrium of unsymmetric layups; exact solution of Pagano (1969), 7 sections, spans 10 and 50
      - round-off; error at the interfaces up to 4.3 % and 0.2 % (``tests/test_interlaminar.py``)
    * - transverse shear stiffness of the section
      - sandwich strips in three-point bending and free vibration, core with two moduli, four shells, against the beam with shear;
        element frequencies against the matrix from the forces (``tests/test_section_shear.py``, ``verif/crash/section_shear``)
      - deflection 0.2 %, frequency 0.05 %; time step within the stability limit of each element
    * - interlaminar and core shear in shells
      - given shear strain, four shells, three orientations, torch and compiled, device time, batch; strip under a sine load
      - reserve factor to 1e-4, the same interface; strip within 6 % of the exact solution
    * - natural frequencies
      - cantilever strip, simply supported plate, axial stress up to beyond the Euler load, tip mass on a
        rigid body and on an RBE2, tied strips, resultant beams
      - 0.05 % to 0.5 % on 20 to 40 elements, second order in the element size on the plate; negative eigenvalue
        beyond the Euler load
    * - frequencies with joints
      - shells with springs, fasteners, ties with rupture, cohesive contact, one kind and several, torch and compiled, against the matrix
        assembled one degree of freedom at a time; two masses and a joint, RBE3 with an arm, closed pretension section
        (``tests/test_modes_joints.py``)
      - six frequencies to 1e-5; closed forms to 1e-6
    * - axial chain of hexahedra
      - exact frequencies of the lumped chain
      - equal to 1e-6
    * - state after the modes
      - plies with damage, yielding metal, torch and compiled, solids: the run continued afterwards
      - bit for bit equal to the run without
    * - vibration of a load curve
      - ramp, step, smooth and table against closed forms and Runge-Kutta
      - 1e-10; 2 %
    * - three loading rates
      - cantilever, 0.75, 3.25 and 12.25 periods, against the static deflection
      - +21 %, -4.6 %, -1.1 %; only the last one is judged quasi-static
    * - force balance
      - resultant of all external forces against the sum of mass times acceleration; block on a rigid wall
      - 1e-10 of the load; wall reaction within 5 %

.. _explicit-distributed-verification:

Domain decomposition
--------------------

:doc:`explicit_distributed` against one process of the same solver
(``verif/crash/distributed/check_distributed.py``, ``tests/test_distributed.py``;
CPU, ``gloo``, one thread per process). Compared: ten nodal fields every 50
increments, all element states at the end, the time increments.

.. list-table::
    :header-rows: 1
    :widths: 44 28 28

    * - Case (elements; interface nodes with 2 and 4 processes)
      - Compiled blocks
      - Torch blocks
    * - hexahedral base, Shell4 wall and ShellQEPH flange with common nodes, loads, prescribed motions, plastic flow, element deletion (300; 111 and 145)
      - bit for bit
      - at most 7e-14
    * - the same without loads, device-time mode (300; 111 and 145)
      - bit for bit
      - not run
    * - the same with two rigid bodies (centre of mass; moving master), a fixed and a moving plane wall with friction and a sphere (300; 111 and 145); also the state of the bodies and the wall impulses
      - bit for bit
      - at most 2e-11
    * - the same with conventional mass scaling (300; 111 and 145)
      - bit for bit
      - not run
    * - layered PlyDamage plate (Shell4), damage, time-step deletion with a ratio (256; 17 and 33)
      - bit for bit
      - bit for bit
    * - Shell3, Shell4FI and Shell4 sheets, plastic (144; 10 and 22)
      - bit for bit
      - at most 6e-15
    * - TShell8, Penta6 and Tet4 boxes, plastic (324; 30 and 63)
      - bit for bit
      - at most 4e-15
    * - Tet10M box, plastic (216; 35 and 157)
      - bit for bit
      - not run
    * - the first model with two TYPE2 ties (one breaking), RBE2, RBE3, a rigid body and a penalty tie (360; 50 and 104)
      - bit for bit
      - at most 6e-12
    * - plate and sheets in contact, deletion: TYPE7, TYPE11, TYPE24 with a tied stiffener, and TYPE25 with edges, a rigid body and the nodal time step (199 to 217; 33 and 72, TYPE24 81)
      - bit for bit (torch contacts; TYPE25 also compiled)
      - at most 1e-11
    * - sheets with a cohesive interface, its layer contact and cohesive elements that fail (263; 31 and 48)
      - bit for bit
      - at most 4e-13
    * - sheets joined by springs with and without mass, beams and fasteners (129; 10 and 30)
      - bit for bit
      - at most 1e-12
    * - the same sheets with springs, beams and fasteners, with trusses and integrated beams, and with pretension: compiled, device-time mode,
        2 and 3 processes; restart in this mode with 2
      - bit for bit
      - not covered
    * - the TYPE25 model, alone and with a second interface, a tied stiffener and a rigid body with fixed rotations, device-time mode (199 and 217; 33 and 72, 38 and 81); restart in this mode with 2 processes
      - bit for bit
      - not covered
    * - the first model with rigid bodies, planes and a sphere, and with damping; the TYPE25 model with ties and damping or kinetic
        relaxation; a joint with pretension of a bolt and two beams and damping: device-time mode, 2 and 4 processes; restart in this mode with 2
      - bit for bit
      - not covered
    * - the TYPE7 and TYPE24 models and the sheets with a cohesive interface and its layer contact, with compiled contacts, default and
        device-time mode, 2 and 3 processes; restart with 2
      - bit for bit
      - not covered
    * - sheets joined by trusses (with a gap, plastic, to failure) and integrated beams (pipe, I and rectangle, to failure) (132; 10 and 30)
      - bit for bit
      - at most 9e-13
    * - ShellQEPH plates with the ties, RBE2 and RBE3 above, a stiff cohesive contact at tied nodes and the nodal time step, compared in every increment; its smallest value is at a node that carries tied nodes (360; 50 and 104)
      - bit for bit
      - at most 3e-11
    * - the contact model with ten sensors of all types that switch the contacts, a load and a prescribed motion (199; 33 and 72)
      - bit for bit, switching times included
      - at most 6e-14
    * - the model with ties and the first model, with Rayleigh damping and dynamic relaxation; kinetic relaxation (360 and 300; 50 to 145)
      - bit for bit
      - at most 7e-12
    * - follower pressure on faces that are deleted with their elements, in the contact model and the first model (199 and 300; 33 to 145)
      - bit for bit
      - at most 5e-13
    * - selective mass scaling: the first model with a rigid body; two of three blocks of the TYPE25 model with the contact time step (300 and 199; 33 to 145)
      - bit for bit, number of iterations included
      - at most 2e-11
    * - pretension of a solid bar, beams and fasteners, locked during the run (141; 10 and 34)
      - bit for bit
      - at most 3e-11
    * - Tet4 with nodal pressure, two blocks (648; 31 and 91)
      - bit for bit
      - at most 4e-14
    * - Shell3, anisotropic shells and all their failure models (116 patches); foams and honeycombs on Hex8R, Hex8RAxes and Tet4 (9 boxes)
      - bit for bit (4 processes also on a processor with AVX-512)
      - at most 4e-14 (2 honeycomb boxes)
    * - base, tube and cap with two ties and an impactor in TYPE25 contact (14,700; 122 and 467)
      - bit for bit
      - not run
    * - crash tube below, all 34,976 shells, three rigid bodies, TYPE25, nodal time step; 700 increments, contact with the impactor from increment 430 (292 and 420)
      - bit for bit
      - not run

The model energies agree to 3e-15 with the compiled blocks. Two processes that write restart
files half way and continue with new solvers also give one uninterrupted process
bit for bit (20 compiled cases, among them the ties, contacts, cohesive layers, connectors, sensors, mass scaling, pretension
and the device-time mode). Torch blocks differ because torch evaluates
some element expressions as one matrix product over the whole block, whose
rounding depends on the position of the element. The run folder of 2 and 4
processes has the fields, probes, time steps and deletion counts of one process
bit for bit, and its energies to round-off.

On CUDA (two A100 with ``nccl``; also two processes on one MIG slice with ``gloo``
through the host) the compiled cases with two processes are equal to one GPU bit for bit
as well; torch blocks: at most 8e-14, and 5e-11 with rigid bodies and walls. Tet10M is
included since its nodal masses are summed in a fixed order
(``verif/crash/distributed/tet10m_masses_cuda.py``; at most 2e-14 before). Tet10M with
this order and the bodies and walls were run on the MIG slice only.

The cases with ties, contacts, cohesive layers and connectors, ``mixed_model`` and the crash tube were run
on CUDA with two processes on one MIG slice (``gloo``) against one process: bit for bit, compiled blocks. The TYPE25 case, the
ties and ``mixed_model`` were also run on two MIG slices, one per process: bit for bit. They were not yet run on two full GPUs with ``nccl``.
The cases with sensors, damping, relaxation, follower pressure, selective mass scaling, pretension and Tet4 nodal pressure
(compiled blocks) were run on two MIG slices of one A100, one per process: bit for bit against one slice.
The compiled TYPE25 adds its pair forces with fused multiply-adds there; the exchanged terms are therefore
added by the same kernel (with plain torch operations the difference was up to 4e-11).

The device-time mode with contacts, ties and rigid bodies was run on two MIG slices of one A100 (``gloo``): bit for bit
against one slice with the time step on the host. The decomposed solver with CUDA graphs was run with ``nccl`` in one
process on one slice, also after a restart: bit for bit for the first model, the TYPE25 cases, ``mixed_model`` and the crash tube.
The reductions are then in the graphs, but no messages between two processes.

Runs in one process are unchanged by the hooks added to the solver: 0 of the
arrays saved by ``bitwise_build.py`` (7,648: contact, rigid bodies, ties, mixed model),
``bitwise_solid.py`` and ``bitwise_shell.py`` differ from the version before in any
bit (CPU).

Contact edge to edge against Abaqus
-----------------------------------

The bodies of ``verif/crash/edge_contact`` can meet only with their edges. Abaqus/Explicit 2021 in double precision against ``edge_compare.py``;
mean vertical displacement in mm at the end, lower body / upper body. The last column is the run without edges.

.. list-table::
    :header-rows: 1
    :widths: 40 20 20 20

    * - Case
      - Abaqus
      - crashproof
      - no edges
    * - two plates on edge, crossed
      - -8.10 / -1.90
      - -8.12 / -1.83
      - 0 / -9.96
    * - folds of 90 degrees, ridge on ridge, from 40 degrees
      - -7.95 / -2.05
      - -7.76 / -2.20
      - 0 / -9.96
    * - free edge on a fold of 45 degrees, from 40 degrees
      - -5.26 / 0.51
      - -5.16 / 0.37
      - -1.14 / -7.66
    * - two open channels on their free edges
      - -9.74 / -5.26
      - -10.06 / -4.95
      - -0.64 / -14.37
    * - two square tubes on their corners, from 45 degrees
      - -12.48 / -2.52
      - -12.86 / -2.14
      - -7.69 / -7.31
    * - crossed beams
      - -8.45 / -1.55
      - -8.53 / -1.42
      - 0 / -9.95
    * - beam on the free edge of a plate
      - -3.60 / 1.47
      - -3.64 / 1.62
      - 0 / -9.95

With a softer limit of the pair stiffness, 0.1 in place of 0.3 (``stfac_mdt``), the open channels rebound faster: -11.64 / -3.37 mm, because the
impact then takes 0.1 ms and not 0.04 ms. In Abaqus the damping of the contact, the bulk viscosity and the drill penalty change this case by less than 0.3 mm. The energy balance of the
decks is within 2 % of the energy of the fall, the same as without edges. Momentum is kept to 3e-16. Known answers without Abaqus are in ``tests/test_edge_contact.py``: a line pushed by a constant force slides over the ends of
five edges with the penetration `F/k` within 0.1 % and the friction work `\mu F s`; equal bodies exchange their velocities.

Folding profiles (``decks.folding``: a square tube and an open channel 50 x 50 x 120 mm, t = 1.2 mm, elements of 4 mm, crushed by 60 mm at 10 m/s):
edges hardly matter there. With the default no pair of edges meets and the run equals the one without edges. With folds from 45 degrees the
strain energy at the end changes by +0.03 % (Abaqus +0.1 %) and the energy balance stays within 3e-5 of the strain energy in all three runs. The
strain energy itself is 2.6 % above that of Abaqus at the end. It was 12 % below, and 20 % below before any contact, as long as the S4 shells of the reader had no
drill penalty (:ref:`numbers <shell4fi-drill>`). With elements of 6 and 10 mm no edges meet at all.

A border that slides over a border at 45 degrees (``slide45``, scene S) ends at -0.50 / -0.70 mm and -863 / -153 mm/s, in Abaqus at -0.50 / -0.70 mm and -862 / -153 mm/s. With the contact points at the border nodes
(``border='node'`` in both contacts) it is -0.89 / -0.31 mm: the nodes touch while the borders are still half a thickness apart. The same on a fold (scene F): -0.55 / -0.11 mm in both programs, -0.40 / -0.39 mm with ``'node'``.

.. _phase-abaqus:

The place of the touch within the increment
-------------------------------------------

``verif/crash/contact_border/phase.py``: speed of the falling part after the contact, mm/s, mean and standard deviation over starts that differ by parts of the way of one increment, Abaqus/Explicit 2021. "Former" began every pair with the
stiffness of a pair alone, and had one stiffness for all bulk viscosities.

.. list-table::
    :header-rows: 1
    :widths: 40 20 20 20

    * - Scene
      - Abaqus
      - crashproof
      - former
    * - equal plates, one on the other, 16 starts
      - -25, 64
      - -21, 50
      - -76, 99
    * - plates that overlap by half, 16 starts
      - -715, 25
      - -713, 32
      - -793, 58
    * - upright sheet, border made by a deletion, 4 heights
      - 1819, 53
      - 1876, 12
      -
    * - the same, leaning by 45 degrees
      - -1352, 51
      - -1359, 48
      -

The mean is the measure: one single start says little. Pairs of single borders (deck ``edges`` of ``borders.py``) agree within 4 mm/s of 5000, or 26 where two strips cross, if both programs take the same increment. The increment of crashproof is
4 % shorter than that of Abaqus in this deck, its pairs are stiffer for it, and the speeds are up to 79 mm/s too high; the former, too high stiffness had covered a part of this. Borders that lie exactly over each other and are parallel have up to
1.5 times the stiffness of Abaqus (80 mm/s in ``L90``). This is open.

In the last two the deleted row is soft. With the stiff one of ``borders.py`` (``CUT``, ``CUTLEAN``) the sheet gets an impulse while the row tears, in three to ten increments and before any contact, and turns. That impulse depends on the increment, in
Abaqus too: with a fifth of the increment the speeds of ``CUT`` and ``CUTLEAN`` go from -835 to -277 and from 3119 to 4375 mm/s there, in crashproof to -1261 and 2753: the two programs do not agree on it. These two scenes say nothing about the border.

.. _borders-abaqus:

Borders of shells against Abaqus
--------------------------------

``verif/crash/contact_border/borders.py``, sheets of 1 mm, 5 m/s, Abaqus/Explicit 2021. Two plates that meet with their borders alone, without damping: height at the first force (of the mid-surfaces, mm), and speed of the falling plate
after the contact (mm/s); "former" has the points of the nodes inside the shell and the borders at the nodes.

.. list-table::
    :header-rows: 1
    :widths: 40 20 20 20

    * - Scene
      - Abaqus
      - crashproof
      - former
    * - both upright, crosswise
      - 0.002 / -93
      - 0.000 / -74
      - 0.000 / -95
    * - one leans by 45 degrees
      - 0.149 / -559
      - 0.143 / -544
      - 0.353 / -667
    * - both lean by 45 degrees
      - no contact
      - no contact
      - 0.707 / -1156
    * - both lean by 80 degrees
      - 0.830 / -1609
      - 0.825 / -1616
      - 0.984 / -1882
    * - corner 0.4 mm over a border
      - no contact
      - no contact
      - 1.000 / -3077
    * - corner 0.6 mm over a border
      - 0.795 / -3481
      - 0.793 / -3490
      - 1.000 / -3020
    * - corner 1.3 mm over a border
      - 1.002 / -2875
      - 1.000 / -2875
      - 1.000 / -2845
    * - corner 0.3 mm over a corner
      - no contact
      - no contact
      - 1.000 / -3577
    * - flat strips, crosswise
      - 1.002 / -135
      - 1.000 / 6
      - 1.000 / 10

Borders on a plate of 5 mm elements (damping 0.03, friction 0.2): mean displacement of the sheet after 0.6 ms, mm (sliding off: 1.2 ms, no damping, friction 0.1; small elements: 0.3 ms), and lowest height of its border over the mid-surface of the plate:

.. list-table::
    :header-rows: 1
    :widths: 40 30 30

    * - Scene
      - Abaqus
      - crashproof
    * - lands with its whole border
      - 0.456, lowest 0.487
      - 0.460, lowest 0.487
    * - lands with one corner
      - 0.879, lowest 0.262
      - 0.866, lowest 0.262
    * - lands leaning by 45 degrees
      - -0.830, lowest 0.639
      - -0.826, lowest 0.638
    * - slides upright, 20 m/s along the plate
      - 0.354, lowest 0.494
      - 0.300, lowest 0.494
    * - slides leaning by 45 degrees
      - -0.452, lowest 0.643
      - -0.448, lowest 0.643
    * - lands with a border made by a deletion
      - -2.700, lowest 0.985
      - -2.541, lowest 0.989
    * - the same, leaning by 45 degrees
      - -1.982, lowest 0.766
      - -1.255, lowest 0.723
    * - slides off the border of the plate: flat, with parallel borders
      - 0.671
      - 0.678
    * - flat, turned by 30 degrees
      - 0.648
      - 0.656
    * - on its own border, leaning
      - -0.218
      - -0.214
    * - elements as large as the thickness
      - 0.692, lowest 0.497
      - 0.691, lowest 0.497
    * - triangles as large as the thickness
      - 0.662, lowest 0.498
      - 0.634, lowest 0.498

A border made by a deletion touches at a height of 1 mm, an old one at 0.5 mm: Abaqus does not move the points of its nodes, and neither does crashproof. The speed at the end differs more (leaning: 5592 against 3169 mm/s in Abaqus, upright -548 against -795). It is mostly the impulse that the sheet gets while its row tears, before it touches, and that depends on the increment; with a soft row
the speeds after the contact agree (:ref:`numbers <phase-abaqus>`). The sheet that slides upright leaves slower than in Abaqus from eight starts as well (588 against 730 mm/s, 20 m/s along the plate); the cause is not known.

Rebound from an intact plate against Abaqus
-------------------------------------------

``verif/crash/contact_border/rebound.py`` takes the last scene of the next section apart: a plate of one element, 12 x 12 x 1 mm, falls with 5 m/s on a clamped plate of 20 x 20 mm. Speeds after the contact in mm/s, without contact damping and bulk viscosity, and with
the usual values of both (0.03 and 0.06). "Former" is the formula that was fitted on squares without Poisson effect and shared no capacity of the faces:

.. list-table::
    :header-rows: 1
    :widths: 30 14 14 14 14 14

    * - Target
      - Abaqus
      - crashproof
      - former
      - Abaqus, damped
      - crashproof, damped
    * - all nodes held
      - 4950
      - 4976
      - 4954
      - 4477
      - 4480
    * - 2 x 2 elements
      - 3461
      - 3699
      - 4132
      - 3024
      - 3234
    * - 2 x 2 elements, stretched by 1 %
      - 3481
      - 3715
      - 4141
      - 3044
      - 3247
    * - 4 x 4 elements
      - 1422
      - 1615
      - 2935
      - 1861
      - 2049

The free vibrations of target and plate agree within 0.1 %. The stiffness of the pairs does too: at equal penetrations in the scene with 2 x 2 elements the sum of the forces differs from Abaqus by 0.1 % and that of a single node by 2.5 % at most
(``verif/crash/contact_force/pairs.py`` has the general case). It explains most of the former difference but not all: the targets of 2 x 2 elements still give the plate 7 % more speed than in Abaqus, over eight moments of the first touch as well (3708 against
3456). An increment 10 or 20 % longer in the law changes nothing there, nor does another rule for the energy of a pair whose stiffness changes. The cause is not known. On the fine target the moment of the touch matters more than the
difference: over eight moments Abaqus gives 1359 to 1779 mm/s, crashproof 1409 to 1787, the means are 1556 and 1577.

When many nodes touch at once, models made by hand share their stiffness one increment late. Abaqus decks share it from the first touch (:ref:`numbers <phase-abaqus>`): seven pairs of overlapping plates (``overlap.py``) keep 98.6 % of the energy of the
fall, 97.1 % before; Abaqus loses nothing there.

Stacked plates against Abaqus
-----------------------------

``verif/crash/contact_stack/stack.py``: plates of 6 x 4 S4R shells, 5 mm, 1.6 mm steel, 0.1 mm apart, close in with 8 m/s between the first and the last, general contact without
friction, 0.3 ms. Abaqus/Explicit 2021 in double precision beside the reader of Abaqus decks. Energies over the kinetic energy at the start; the penalty energy is minus
``ALLPW`` in Abaqus, and ``ALLCT`` less the damping of the contact here (Abaqus books that in ``ALLVD``).

.. list-table::
    :header-rows: 1
    :widths: 24 19 19 19 19

    * - Plates, nodes
      - Kinetic energy at the end, Abaqus
      - crashproof
      - Least penalty energy, Abaqus
      - crashproof
    * - 2, in line
      - 0.673
      - 0.755
      - 0
      - -0.079
    * - 3, in line
      - 0.955
      - 0.749
      - -0.256
      - -0.020
    * - 4, in line
      - 0.958
      - 0.769
      - -0.169
      - -0.074
    * - 3, each moved by 1.3 and 0.7 mm
      - 0.867
      - 0.763
      - 0.000
      - -0.006
    * - 4, each moved by 1.3 and 0.7 mm
      - 0.844
      - 0.740
      - -0.012
      - -0.044

The total energy at the end is within 1.5 % of the start in all ten runs, and no stack gains kinetic energy in crashproof; in Abaqus three plates in line do, 8 %. In both programs the penalty forces give out some energy in
contacts of so few increments, in crashproof less than the damping of the contact takes, so that ``ALLCT`` never falls below zero. One run of a stack says little: with the gap changed by parts of the way of one increment (8 starts)
two plates keep 0.66 to 0.91 of the kinetic energy in Abaqus and 0.52 to 0.83 in crashproof, mean 0.755 and 0.658; three plates in line 0.869 and 0.764 (0.618 and 0.733 before pairs began with their shared stiffness). The remaining tenth is
not explained. With contact on both sides more energy stays in motion in Abaqus; for the plates in line
the energy that its contact gives out covers the difference, for the moved ones the reason is not known.

Contact of deleted elements against Abaqus
------------------------------------------

``verif/crash/edge_contact/erosion.py``: the weak elements of a target fail within 0.1 ms, then a plate arrives at 5 m/s. Mean displacement (mm) and velocity (mm/s) of
the plate after 1.6 ms; -8.00 and -5000 mean that it met nothing. The last column comes from the same scenes with the plates 3 mm higher, so it gives the velocity only.

.. list-table::
    :header-rows: 1
    :widths: 46 18 18 18

    * - Plate falls
      - Abaqus
      - crashproof
      - before (``idel=0``)
    * - on a deleted face
      - -8.00 / -5000
      - -8.00 / -5000
      - rebound, +4131
    * - on the free node between four deleted faces
      - -2.45 / -1034
      - -2.55 / -1101
      - rebound, +3336
    * - the same with ``NODAL EROSION=YES``
      - -8.00 / -5000
      - -8.00 / -5000
      - not read
    * - with its edge across a border that the deletion made
      - -8.00 / -5000
      - -8.00 / -5000
      - rebound, +4715
    * - with its edge on a fold (from 20 degrees) that lost one flank
      - 4.41 / 4577
      - 4.39 / 4561
      - not run
    * - with its edge on an intact border
      - 3.42 / 4546
      - 3.39 / 4524
      - not run
    * - on an intact plate
      - 3.20 / 3012
      - 3.54 / 3249
      - not run

Fuselage drop tests: small decks
--------------------------------

The run of the whole section, 300 ms, has its own page: :doc:`fuselage_drop`.

The decks of ``verif/crash/fuselage_drop`` have one feature each of the drop-test decks of the public F-28 data set (doi 10.5281/zenodo.7724227).
Abaqus/Explicit 2021 in double precision against ``compare.py``, largest difference over the run in parts of the largest value:

.. list-table::
    :header-rows: 1
    :widths: 22 48 30

    * - Case
      - Compared
      - Difference
    * - ``gravity``
      - free fall, displacement and velocity; deflection of a clamped plate, work
      - 4e-4; 1.4e-2
    * - ``tie_spin``
      - two plates 5 mm apart that turn as one body: velocity of the upper one; kinetic energies of the plates, constant in both
      - 1.4e-3; 2.2e-2 (rotary inertia of the nodes)
    * - ``tie_push_nodes``, ``tie_chain_nodes``
      - one tie and a chain of two, node to surface: velocities; work
      - 8e-4; 3e-6
    * - ``tie_push``, ``tie_chain``, ``tie_double``
      - the same surface to surface, and nodes tied twice: velocity against impulse over mass
      - crashproof 3e-4, 4e-4, 4e-3; Abaqus 3.1e-2, 0.26, 0.71
    * - ``thick``
      - fall of a plate 104.5 thick with elements of 40 x 38: path of its corners, with the first contact and the rebound
      - 3e-3

Closer bound of the time step (:ref:`closer-time-step`; ``tests/test_step_bound.py``), step over the critical step of the matrices taken from the forces of the block, with bulk
viscosity and hourglass control, `\nu` = 0, 0.3 and 0.49:

.. list-table::
    :header-rows: 1
    :widths: 40 40 20

    * - Check
      - Allowed
      - Found
    * - up to 60 distorted elements each of ``Hex8R`` (5 hourglass controls), ``Tet4``, ``Tet10M``, ``Penta6``
      - at most 1
      - yes
    * - the undistorted ones
      - above 0.97 (``Tet10M``, ``Penta6`` 0.93)
      - yes
    * - meshes of 8 to 48 elements with nodes moved at random
      - at most 1
      - yes
    * - 25 quasi-isotropic elements each of ``Shell3``, ``Shell4``, ``Shell4FI``
      - at most 1
      - yes

Increment from the assembled mesh (:ref:`global-time-step`; ``tests/test_global_step.py``), with bulk viscosity and hourglass control:

.. list-table::
    :header-rows: 1
    :widths: 46 24 30

    * - Check
      - Allowed
      - Found
    * - Increment over the critical one of the matrices taken from the forces: 20 meshes of 8 to 48 elements, equal cells and one thin layer
      - 0.9 to 1 (nodal pressure 0.75 to 1)
      - 0.91 to 0.99 (0.79); the worst element alone 0.52 to 0.84
    * - The same after displacements of 0.3, 1 and 3 % of the cells, without a new estimate
      - at most 1
      - yes
    * - Largest eigenvalue at every 7th increment of seven crushed blocks (plastic flow, elastic, erosion)
      - at most 1
      - 0.98 to 0.99
    * - Internal energy of these blocks against element steps; energy balance
      - 5e-3; 3e-3
      - 2.0e-3; 1.7e-3 (both with erosion, else 3e-4 and 1e-4), with 32 to 59 % fewer increments
    * - Cube on a block, contact: largest error of the energy, element steps and assembled mesh
      - twice that of element steps
      - 2.9e-2 and 3.4e-2, with 28 % fewer increments
    * - Two blocks joined by a stiff layer without mass, kinetic energy after 800 increments at 0.99 of the step
      - 1.5 of the first
      - 0.6

Shells with their nodes off the mid-surface (:ref:`shell-offset`; ``tests/test_shell_offset.py``, ``verif/crash/shell_offset``), Abaqus/Explicit 2021 in double precision, the same decks:

.. list-table::
    :header-rows: 1
    :widths: 34 66

    * - Case
      - Largest difference from Abaqus
    * - 240 single elements on given motions (S4R, S4, S3R; offsets 0, 0.25, 0.5, -0.5; elastic and plastic, with and without viscosity)
      - with an offset without viscosity: nodal forces within 1.2e-3 (S4R, S4) and 2.5e-3 (S3R), moments 1.3e-3; with viscosity and plastic flow the forces differ by up to 2 %. Without an offset they
        differ as much. Not in this: the moments of S3R in transverse shear, 17 % with and without an offset. The section forces and moments are about the surface of the nodes in both
    * - rotary inertia of free elements, side 12.5
      - below 2e-5 for `h \le L/4`; 10 % too small for `h = 0.48 L` at the offset 0.5, 18 % at 0.25; half of Abaqus or less for `h = L`. Increment and mass the same
    * - distance of the nodes at the first contact, 16 pairs
      - by geometry of the moved surfaces, 0.5 to 1.5 thicknesses, in Abaqus within 0.005 (one output interval)
    * - strip 100 x 20 x 2 pulled at its top face, S4R
      - force 0.4 % (peak), deflection of the middle 1.2 % and of the end 0.3 % (peak)
    * - the same strip of plies 0, 45, 90, 0, elastic
      - force 0.1 %, deflections 0.1 % (peak)
    * - clamped plate 200 x 200 x 3, 40 m/s on its middle, S4, plastic
      - deflection 0.1 % (peak), 1.9 % rms; without an offset 0.1 and 0.9 %
    * - angle 50 x 50 x 2, meshed on its outer faces, crushed by 32 mm in 4 ms, S4R (the folds did not touch: no contact force in the run)
      - force 0.7 % (peak), 0.4 % rms, absorbed energy 0.7 %; without an offset 0.5, 0.4 and 0.7 %
    * - ring of 100 mm with its nodes on the outer face, 10 m/s on a rigid ground, S4R, contact
      - displacement of the top 0.8 % (peak), mean rebound at 3 ms 3.2 %; without an offset 0.1 and 2.8 %

Linear bulk viscosity of the shells (:ref:`shell-bulk-viscosity`; ``tests/test_shell_viscosity.py``, ``verif/crash/shell_viscosity``), Abaqus/Explicit 2021 in double precision:

.. list-table::
    :header-rows: 1
    :widths: 30 40 30

    * - Check
      - Case
      - Result
    * - viscous power
      - 412 single S4, S4R, S3R and S3 at given rates: shapes, sizes, thickness, 19 Poisson's ratios, mass scaling, after a large stretch
      - bending 1e-5, membrane 5e-5, stretched 1e-3, unidirectional ply 0.8 %; in-plane bending of S4 that are no rectangles (6 cases) not reproduced
    * - stable increment of an element
      - EDT of the same elements
      - 3e-4
    * - free clip that vibrates 48 ms
      - ``small_crush.py ring`` and ``ringdeck``: energy left, viscous energy, over that of the start
      - 0.143 against 0.146; 0.857 against 0.839
    * - the same clip without viscosity in both codes
      - the Abaqus reader sets the membrane damping ``dn`` of the shells to 0 (:ref:`the damping dn <abaqus-dn>`)
      - 1.02 against 1.09 (0.41 with ``dn = 0.001``)
    * - column folded by 27 mm, no contact
      - ``column.py``: viscous energy, plastic work
      - 1.70 against 1.63 J; 1333 against 1329 J
    * - energy that central differences conserve
      - free elastic sheet, 300 equal increments, four shells
      - 1e-5
    * - stability
      - eigenvalues of the increment at 0.9 of the step, thickness 0.5 to 8, `b_1` up to 0.12
      - none above 1
    * - compiled against torch
      - four shells, elastic, plastic, elements that fail, layered; all vector widths; restart
      - 1e-9 or better; the same bits for each vector width and after a restart

Ties surface to surface and node to surface of Abaqus decks (:doc:`constraints`; ``tests/test_tie_average.py``, ``verif/crash/tie_average``), Abaqus/Explicit 2021 in double precision:

.. list-table::
    :header-rows: 1
    :widths: 30 40 30

    * - Check
      - Case
      - Result
    * - tied nodes and weights, surface to surface
      - 31 scenes: skewed, triangular and mixed meshes, borders, corners, holes, folds, inclined faces, tolerance
      - the same nodes; motion of the tied nodes 5e-7 (more than 5e-2 with the shape functions at the projection)
    * - tied nodes and weights, node to surface
      - 5 scenes
      - the same nodes; 1e-7, on distorted quadrilaterals 1.4e-2 (projection linear in pieces)
    * - mass and forces of the main nodes
      - 4 scenes, ``tie_added_mass=True``
      - 6e-7 and 2e-7; Abaqus adds 18 to 31 % of the mass of the secondary plate, crashproof nothing by default
    * - place of the pin, tied rotations
      - given rotations of both plates, both types
      - 1e-5 of the motion
    * - compiled against torch
      - one tie and a chain of two, free and tied rotations, with and without the added mass, 150 increments
      - 1e-10; momentum of the push 1e-9
    * - surfaces with shells of different thickness
      - both types, thick and thin parts on the main or on the secondary side
      - only the nodes whose faces are within the tolerance; the pin at the face of the shell that holds the node
    * - rigid rotation of a solid tied on a shell, ``NO ROTATION``
      - both types, free parts, 0.5 rad
      - the offset turns with the shell: within 0.02 mm of the rotation (0.4 mm before for surface to surface), strain energy below 5e-4 of the kinetic energy
    * - inertia of the arm in a chain
      - node to surface, ``NO ROTATION``
      - 1e-9
    * - stability with negative weights
      - three free elastic plates, 3000 increments at the full increment
      - energy without drift (1e-3)
    * - clips of a small crush model
      - :ref:`plastic work, four seeds <small-ties>`
      - 817 to 826 J (874 to 885 J before), Abaqus 779 to 802 J; the rest is not explained

Linear bulk viscosity of beams and trusses (:ref:`line-bulk-viscosity`; ``tests/test_line_viscosity.py``, ``verif/crash/line_viscosity``), Abaqus/Explicit 2021 in double precision:

.. list-table::
    :header-rows: 1
    :widths: 30 40 30

    * - Check
      - Case
      - Result
    * - viscous power
      - 138 single T3D2, B31, PIPE31 and B32, two or three coefficients each: ten sections, lengths, materials, mass scaling, a stretch of 30 %, read from their deck
      - 1.5e-4; rectangles 1.3 %; in a stretch beams 1.6 %, T3D2 6 %; plastic flow and PIPE31 not reproduced
    * - stable increment
      - EDT with and without the viscosity
      - `\sqrt{1 + b_1^2} - b_1` to 2e-3
    * - free frame that vibrates 20 ms
      - 40 B31, ``verif/crash/line_viscosity/frame.py``: energy left, viscous energy, over that of the start
      - 0.126 against 0.126; 0.874 against 0.874; from 2.5 ms on within 0.022
    * - decay of a wave
      - fourth longitudinal mode of a free bar of 80 elements, ten periods, ``Truss``, ``Beam``, ``FibreBeam``
      - `\exp(-b_1 L k \omega t)` within 2 %
    * - energy that central differences conserve
      - free elastic chains, 300 equal increments, seven kinds of block
      - 2e-5
    * - stability
      - eigenvalues of the increment at 0.9 of the step, length 0.8 to 1.3 of the initial one, `b_1` up to 0.24
      - none above 1; not checked: ``Beam`` with the inertia of Radioss at 1.3, whose step is too long there without viscosity too
    * - compiled against torch
      - 33 lattices: elastic, plastic, failing, released ends, offset sections; restart
      - 1e-8 or better; the same bits after a restart

A full-scale crash model
------------------------

The model that motivated the solver, a crash tube of 30,744 QEPH shells
with automatic TYPE25 self-contact (friction 0.25) and three rigid bodies,
1.41 mm elements, was run for the first 2 ms (15,131 increments) before the
OpenRadioss conventions, the cycle-0 forces and the selective mass scaling
were added, and without the drilling stiffness of the deck
(:ref:`explicit-not-supported`). It ran stably; against OpenRadioss the
internal energy differed by 4.9e-2, the kinetic energy by 4.8e-3, the
plastic work by 7.2e-2 and the contact energy by 0.11, and its increment
fell to about half that of OpenRadioss. This is a first run, not yet a
verification: the comparison of the tube with the reference database of
the crash study, with the current code, is the next step.
