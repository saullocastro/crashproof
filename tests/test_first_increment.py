r"""First increment of a pair of the general contact of Abaqus decks, its stiffness with the bulk viscosity, and the deletion of shells with one section point left"""
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', 'verif', 'crash', 'contact_border')]
import borders  # noqa: E402
import phase  # noqa: E402

from crashproof.explicit.ductile import DuctileDamage, DuctileInitiation, ductile_material  # noqa: E402
from crashproof.explicit.increment_penalty import viscous_factor  # noqa: E402

pytestmark = pytest.mark.filterwarnings('ignore')


def test_overlapping_plates_as_in_abaqus_at_every_place_of_the_touch():
    text, s = phase.phase()
    v = phase.speeds(borders.crash(text, s, 1e-6)[0], s)
    for n, (mean, scatter) in phase.OBSERVED.items():
        if n in v:
            assert np.mean(v[n]) == pytest.approx(mean, abs=20.) and np.std(v[n]) < scatter + 15., n


def test_border_of_a_deletion_as_in_abaqus():
    text, s = phase.cut()
    v = phase.speeds(borders.crash(text, s, 3e-6)[0], s)
    for n in ('CUT', 'CUTLEAN'):
        mean, scatter = phase.OBSERVED[n]
        assert np.mean(v[n]) == pytest.approx(mean, abs=2. * scatter), n


def plates(first='shared', compiled=False, **kw):
    r"""Two plates that fall flat on each other, after the increments 1 and 2 of the contact: sum of the stiffnesses"""
    s = borders.Scenes()
    X, Q = borders.grid((-6., 6.), (-6., 6.))
    s.part('T', X, Q)
    s.part('P', X, Q, shift=(.3, .4, 1.05), v=(0., 0., -5000.))
    k, out = [], []

    def law(m):
        for c in m.contacts:
            c.first_touch, c._penalty.at_touch = first, first == 'shared'
            forces = c.forces

            def watched(solver, dt, c=c, forces=forces):
                forces(solver, dt)
                p = c.passes[0]
                if hasattr(p, 'state') and len(p.state):
                    k.append(float(p.state[p.state[:, 1] > 0, 2].sum()))
                elif not hasattr(p, 'state'):
                    k.append(float(p.kold[p.pold > 0].sum()))
            c.forces = watched
    borders.crash(s.text(2e-5, 'FREQUENCY=1', **kw), s, law=law, compiled=compiled)
    return [q for q in k if q > 0]


def test_shared_from_the_first_increment():
    new, old = plates(), plates('alone')
    assert new[0] == pytest.approx(new[2], rel=1e-9) and new[1] == pytest.approx(new[3], rel=1e-9)      # nodes, borders, nodes, borders
    assert old[0] > 2. * old[2]


def test_viscous_factor():
    # force over penetration of equal plates in Abaqus/Explicit 2021 with b1 = 0 and 0.12 over that of the rule for 0.06
    assert viscous_factor(0.) == pytest.approx(1. / 1.12741, rel=2e-5) and viscous_factor(.12) == pytest.approx(1. / 0.88737, rel=2e-5)
    assert viscous_factor(.06) == 1.
    a, b = plates(viscosity='0., 0.'), plates(viscosity='0.06, 1.2')
    assert a[2] / b[2] == pytest.approx(viscous_factor(0.), rel=1e-6)


@pytest.mark.parametrize('scene', ('phase', 'off'))
def test_compiled_and_device_time(scene, tmp_path):
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.solver import CrashSolver
    path = tmp_path / 'a.inp'
    path.write_text(getattr(phase if scene == 'phase' else borders, scene)()[0])
    R = []
    for compiled, kw in ((False, {}), (True, {}), (True, dict(device_time=True))):
        m = model_from_abaqus(str(path))
        if compiled:
            fuse_model(m)
            fuse_contacts(m)
        c = CrashSolver(m, **kw)
        while c.t < 5.5e-5:
            c.step()
        assert float(c.model.contacts[0].eelastic) >= 0. and float(c.fcont.abs().max()) + float(c.v.abs().max()) > 0.
        R.append((c.u.clone(), c.v.clone()))
    for a, b in zip(*R[:2]):
        assert float((a - b).abs().max() / a.abs().max()) < 1e-11
    assert all(torch.equal(a, b) for a, b in zip(*R[1:]))


def test_one_section_point_left():
    from crashproof.explicit.plane_stress import JohnsonCookHardening, J2JohnsonCookPlaneStress
    m = J2JohnsonCookPlaneStress(2.1e5, .3, 7.8e-9, JohnsonCookHardening(a=300., b=200., n=.5))
    for one, need in ((False, 5), (True, 4)):
        fm = ductile_material(m, DuctileDamage([(DuctileInitiation([[.1, 0.]]), None)], one_left=one), npts=5)
        for n in range(6):
            sv = torch.zeros(5, len(fm.sv0()), dtype=torch.float64)
            sv[:n, fm.i_crit[0]] = 1.
            assert bool(fm.element_failed(sv)[0]) == (n >= need)
