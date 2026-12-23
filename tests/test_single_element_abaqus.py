r"""Single C3D8 element in simple shear against stored Abaqus/Explicit output.

The decks ``tests/data/se_ccf_shear.inp`` and ``tests/data/se_ny_shear.inp`` describe a 1 mm cube,
nodes 1-4 (z = 0) fixed, nodes 5-8 (z = 1) moved in x by ``gamma`` with a smooth step over the
step time 1e-4 s, all other dofs fixed: every node is prescribed, so the result depends only on
the strain increments, the frame and the material integration, not on the dynamics.

- ``se_ccf_shear``: the ccf3d VUMAT (coupon properties, 0 degree orientation), shear in the
  1-3 plane to gamma = 0.3, through damage to d6 = 0.999; Green-Naghdi frame.
- ``se_ny_shear``: nylon, Abaqus ``*Elastic`` (E = 1430 MPa, nu = 0.26) and ``*Plastic``
  (58.49 MPa, perfectly plastic), gamma = 1.0; Jaumann frame (the solver's default for the
  built-in isotropic materials).

Reference: Abaqus/Explicit 2023.HF7, double precision, 1 core, run on the same model written as a
flat deck (``runs/fextorch_verif/se`` of the project); the history output of every increment
(time; RF1 and RF3 of nodes 5-8) and the energies at the end of the step are stored in
``tests/data/<case>_abq_hist.csv`` and ``<case>_abq_energy.csv``. The solver is advanced with
the increments of the Abaqus run (the time column), so both apply the same strain increments.

Notes
-----
Tolerances (relative to the largest Abaqus value of the same quantity):

ccf3d. The torch port of the VUMAT equals the Fortran VUMAT to round-off (``test_ccf3d.py``),
so the difference left is that of the element kinematics and of the order of the floating-point
operations, amplified at the damage snap. Measured: end shear force 1.7e-8, end normal force
2.7e-8, history of the shear force 1.7e-7 and of the normal force 1.1e-6 (at the snap), energies ALLIE, ALLWK, ALLPD 3e-8. Asserted:
1e-6 at the end, 1e-5 over the history, 1e-6 for the energies. A change of the increment
sequence alone (the solver's own stable increment, 1440 increments instead of 545) changes the
end forces by 3e-4 and 3e-3, so these tolerances detect any difference in the strain increments
or in the frame.

Nylon. Abaqus integrates its built-in plasticity with its own algorithm, which the solver does
not reproduce to round-off; the difference grows with the plastic flow. Measured: end shear
force 2.1e-4, shear force history 7.0e-4, end normal force 5.0 % (the normal force of simple
shear is a second-order effect of the stress rate: 22 % with the Green-Naghdi frame), ALLIE
5.4e-6, ALLPD 2.2e-4, ALLWK 5.1e-4. Asserted: 3e-4, 1e-3, 6 %, 1e-5, 5e-4 and 1e-3.

Energies. Abaqus books the inelastic energy of the VUMAT in ``ALLPD``; the solver books the
ccf3d dissipation in ``ALLDMD`` (damage, lead decision D200) and the nylon plastic work in
``ALLPD``, so the Abaqus ``ALLPD`` is compared with the solver's ``ALLPD + ALLDMD``.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.build import model_from_deck  # noqa: E402
from crashproof.materials.ccf3d_mat import CCF3D  # noqa: E402
from crashproof.solver import Solver  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
TOP = (5, 6, 7, 8)

# case: (end shear, shear history, end normal, energy tolerances)
TOL = {'se_ccf_shear': (1e-6, 1e-5, 1e-6, dict(ALLIE=1e-6, ALLPD=1e-6, ALLWK=1e-6)),
       'se_ny_shear': (3e-4, 1e-3, 6e-2, dict(ALLIE=1e-5, ALLPD=5e-4, ALLWK=1e-3))}


def run(case):
    r"""Solver on ``tests/data/<case>.inp`` with the Abaqus increments: times, top-face force
    histories (shear RF1, normal RF3), Abaqus histories, final solver history and Abaqus
    energies."""
    h = np.genfromtxt(os.path.join(DATA, case + '_abq_hist.csv'), delimiter=',', names=True,
                      skip_header=1)
    en = np.genfromtxt(os.path.join(DATA, case + '_abq_energy.csv'), delimiter=',', names=True,
                       skip_header=1)
    m = model_from_deck(os.path.join(DATA, case + '.inp'), user_factory=CCF3D)
    s = Solver(m)
    top = np.concatenate([s.rgroups['N%d' % n].numpy() for n in TOP])
    F = [np.zeros(2)]
    for dt in np.diff(h['time']):
        s.step(dt)
        F.append(s.rf[top][:, [0, 2]].sum(0).numpy())
    F = np.array(F)
    Fa = np.stack([sum(h['RF%d_%d' % (c, n)] for n in TOP) for c in (1, 3)], 1)
    return F, Fa, s.history(), en


@pytest.mark.parametrize('case', ['se_ccf_shear', 'se_ny_shear'])
def test_single_element_vs_abaqus(case):
    r"""Top-face shear and normal forces and the energies of the single element agree with
    Abaqus/Explicit within the tolerances of the module Notes."""
    F, Fa, hist, en = run(case)
    t_end, t_hist, t_norm, t_en = TOL[case]
    sc = np.abs(Fa).max(0)
    assert abs(F[-1, 0] - Fa[-1, 0]) <= t_end * sc[0]
    assert np.abs(F[:, 0] - Fa[:, 0]).max() <= t_hist * sc[0]
    assert abs(F[-1, 1] - Fa[-1, 1]) <= t_norm * sc[1]
    # Abaqus books the inelastic energy of a VUMAT in ALLPD; the solver splits it into the plastic
    # ALLPD (nylon, J2) and the damage ALLDMD (ccf3d, D200), see crashproof.solver.Solver.dissipated
    hist = dict(hist, ALLPD=hist['ALLPD'] + hist['ALLDMD'])
    for k, tol in t_en.items():
        assert abs(hist[k] - float(en[k])) <= tol * abs(float(en[k])), k


def test_single_element_dissipation_split():
    r"""ccf3d dissipation is ALLDMD only, J2 (nylon) dissipation ALLPD only, and ALLSE = ALLIE -
    ALLPD - ALLDMD (coupon solver, lead decision D200)"""
    for case, kind, zero in (('se_ccf_shear', 'ALLDMD', 'ALLPD'), ('se_ny_shear', 'ALLPD', 'ALLDMD')):
        F, Fa, hist, en = run(case)
        assert hist[zero] == 0. and hist[kind] > 0.05 * hist['ALLIE'], case
        assert hist['ALLSE'] == hist['ALLIE'] - hist['ALLPD'] - hist['ALLDMD']
