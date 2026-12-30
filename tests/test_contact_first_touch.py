r"""Energy of a light plate that falls on a stiff ground, with the increment that the solver chooses

The contact time step counts from the increment after the first touch: the touch itself still has the increment of the elements, so a stiffness `E t` is too large for it. A 1.5 thick
aluminium plate with 40 mm elements has 6 microseconds; its nodes on a steel ground 50 thick need 1. With the stiffness of the
Radioss rules the nodes are thrown back with more energy than they had. The reader of Abaqus decks takes a stiffness that follows the increment (``istf=8``).
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'fuselage_drop'))
import decks  # noqa: E402


def lowest_contact_energy(folder, largest, law=None):
    r"""Lowest contact energy of the first millisecond over the energy of the impact; below zero: created"""
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.solver import CrashSolver
    L = ['*HEADING', 'plate on ground'] + decks.plate('ground', (0, 240), (0, 240), 0., (4, 4), 1)[0] + decks.plate('skin', (40, 200), (40, 200), 13.6, (4, 4), 101)[0]
    L += decks.section('ground', 50., 'steel') + decks.section('skin', 1.5) + decks.ALU + decks.STEEL
    L += ['*SURFACE INTERACTION, NAME=C1', '*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD', '*INITIAL CONDITIONS, TYPE=VELOCITY', 'skin, 3, -9140', '*BOUNDARY',
          'ground, 1, 6', '*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR', '*CONTACT PROPERTY ASSIGNMENT', ', , C1']
    path = os.path.join(str(folder), 'plate.inp')
    with open(path, 'w') as f:
        f.write('\n'.join(L + decks.step(0.001, ('skin',))) + '\n')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_abaqus(path)
    if law:
        law(m)
    fuse_model(m), fuse_contacts(m)
    s = CrashSolver(m)
    start, low = s.E['ALLKE'], 0.
    while s.t < m.T * (1 - 1e-9):
        s.step(min(s.next_dt(), largest))
        low = min(low, s.E['ALLCT'])
    return low / start


def test_no_energy_from_the_contact_with_a_small_increment(tmp_path):
    r"""Half a microsecond: the contact only takes energy"""
    assert lowest_contact_energy(tmp_path, 5e-7) > -1e-3


def test_no_energy_from_the_contact_with_the_increment_of_the_solver(tmp_path):
    r"""The same without a limit of the increment"""
    assert lowest_contact_energy(tmp_path, 1.) > -1e-3


def test_the_radioss_stiffness_creates_energy_at_the_first_touch(tmp_path):
    r"""Why the reader does not take it: `E t` in the increment of the elements"""
    def law(m):
        for c in m.contacts:
            if hasattr(c, 'increment_penalty'):
                c.increment_penalty = False
            else:
                c.istf = 1000
    assert lowest_contact_energy(tmp_path, 1., law) < -1.
