r"""Energy of a light plate that falls on a stiff ground, with the increment that the solver chooses

The contact time step counts from the increment after the first touch: the touch itself still has the increment of the elements, so a stiffness `E t` is too large for it. A 1.5 thick
aluminium plate with 40 mm elements has 6 microseconds; its nodes on a steel ground 50 thick need 1. With the stiffness of the
Radioss rules the nodes are thrown back with more energy than they had. The reader of Abaqus decks takes a stiffness that follows the increment (``istf=8``).
"""
import os
import sys
import warnings

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'fuselage_drop'))
import decks  # noqa: E402


def falling_plate(folder, law=None, compiled=True):
    r"""Solver of a 1.5 thick plate that falls on a ground 50 thick; ``law`` changes the model before"""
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
    fuse_model(m)
    if compiled:
        fuse_contacts(m)
    return CrashSolver(m)


def lowest_contact_energy(folder, largest, law=None):
    r"""Lowest contact energy of the first millisecond over the energy of the impact; below zero: created"""
    s = falling_plate(folder, law)
    start, low = s.E['ALLKE'], 0.
    while s.t < s.model.T * (1 - 1e-9):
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


def type25_laws(m):
    r"""The jump law and the crossing rule of TYPE25 in the contact of a deck, set before the solver is made (module from_abaqus, Notes)"""
    m.contacts[0].jump_shift, m.contacts[0].crossing = False, 'normal'


def test_kernels_refuse_a_pass_without_the_record_of_its_pairs(tmp_path):
    r"""The sharing and the look at new pairs read the normal and the weights of a pair (``last``) with every jump law: an empty array is an error, not a null pointer in the loops"""
    for law in (None, type25_laws):
        c = falling_plate(tmp_path, law).model.contacts[0]
        p = c.passes[0]
        assert c.istf == 8 and p.last.shape == (len(p.sec), 9)
        with pytest.raises(RuntimeError, match='last must be'):
            c._bind_pass(c._new_kernels(), p, p._ftensors[:-1] + [p.last[:0]], p._kflags)


@pytest.mark.parametrize('continued', [False, True])
def test_jump_law_of_type25_with_shared_stiffnesses(tmp_path, continued):
    r"""``jump_shift = False`` on the contact of a deck, from the start and from a restart file of a run with the law of the reader: the record of every pair in contact is that of this increment, the
    compiled contact equals torch. Once the record was missing (a memory fault) or stayed that of the restart file (a wrong stiffness without a message)."""
    from crashproof.explicit.restart import load_restart, save_restart
    runs = []
    for compiled in (True, False):
        if continued:
            a, touch, path = falling_plate(tmp_path, None, compiled), 0, str(tmp_path / ('%s.pt' % compiled))
            while touch < 3:                                # a few increments after the first touch
                a.step()
                touch += bool((a.model.contacts[0].passes[0].pold > 0).any())
            save_restart(a, path)
        runs.append(falling_plate(tmp_path, type25_laws, compiled))
        s, c = runs[-1], runs[-1].model.contacts[0]
        if continued:
            load_restart(s, path)
            type25_laws(s.model)
        assert all(len(p.last) == len(p.sec) for p in c.passes)
    s, t = runs
    p, q = (x.model.contacts[0].passes[0] for x in runs)
    seen = 0
    for _ in range(60):
        dt = s.next_dt()
        s.step(dt), t.step(dt)
        on = p.pold > 0
        seen += int(on.sum())
        assert bool((on == (q.pold > 0)).all())
        assert float((s.u - t.u).abs().max()) <= 1e-12 * float(t.u.abs().max())
        if bool(on.any()):                                  # the normal and the weights of the face; those of the node are not read for points inside a border
            assert float((p.last - q.last)[on][:, [0, 1, 2, 5, 6, 7, 8]].abs().max()) < 1e-9
        assert bool((p.last[on][:, 3:] == p.out[on][:, 3:9]).all())
    assert seen > 50
