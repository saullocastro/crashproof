r"""Deformable elements made rigid by ``*RIGID BODY`` take part in the contact of an Abaqus deck, with the thickness of their section"""
import warnings

import pytest
import torch

from crashproof.explicit.from_abaqus import AbaqusWarning, model_from_abaqus
from crashproof.explicit.fused_contact import fuse_contacts
from crashproof.explicit.fused_shell import fuse_model
from crashproof.explicit.solver import CrashSolver


def _deck(path, etype, contact):
    r"""A 1 mm plate that flies with 3 m/s, 1.5 mm between the reference surfaces, on a fixed rigid ground of 2 mm shells, bricks (top face at 0) or rigid elements"""
    q = lambda b, n, i, j: [b + i + d + (n + 1) * (j + g) for d, g in ((0, 0), (1, 0), (1, 1), (0, 1))]
    row = lambda *a: ', '.join('%g' % x for x in a)
    N = ['*Node, nset=NB'] + [row(1001 + i + 5 * j, 10. + 5. * i, 10. + 5. * j, 3.) for j in range(5) for i in range(5)] + ['*Node']
    E = ['*Element, type=S4, elset=B'] + [row(1001 + i + 4 * j, *q(1001, 4, i, j)) for j in range(4) for i in range(4)] + ['*Element, type=%s, elset=G' % etype]
    solid = etype.startswith('C3D')
    N += [row(1 + i + 5 * j + 25 * k, 10. * i, 10. * j, -5. * k) for k in range(1 + solid) for j in range(5) for i in range(5)] + ['900, 20., 20., 0.']
    E += [row(1 + i + 4 * j, *((q(26, 4, i, j) if solid else []) + q(1, 4, i, j))) for j in range(4) for i in range(4)]
    L = ['*Heading', 'x'] + N + E + ['*Shell Section, elset=B, material=AL', '1., 5']
    L += [] if etype == 'R3D4' else ['*Solid Section, elset=G, material=AL', '1.,'] if solid else ['*Shell Section, elset=G, material=AL', '2., 5']
    L += ['*Material, name=AL', '*Density', '2.78e-6,', '*Elastic', '73e6, 0.33', '*Rigid Body, ref node=900, elset=G',
          '*Element, type=MASS, elset=M', '9000, 900', '*Mass, elset=M', '1.,', '*Surface, name=SB', 'B, SNEG', '*Surface, name=SG', 'G, %s' % ('S2' if solid else 'SPOS'),
          '*Boundary', '900, ENCASTRE', '*Initial Conditions, type=VELOCITY', 'NB, 3, -3000.', '*Surface Interaction, name=I', '1.,']
    L += ['*Contact Pair, interaction=I', 'SB, SG'] if contact == 'pair' else []
    L += ['*Step, nlgeom=YES', '*Dynamic, Explicit', ', 2e-3']
    L += ['*Contact', '*Contact Inclusions, ALL EXTERIOR', '*Contact Property Assignment', ', , I'] if contact == 'general' else []
    with open(path, 'w') as f:
        f.write('\n'.join(L + ['*End Step']) + '\n')
    return str(path)


@pytest.mark.parametrize('contact', ['general', 'pair'])
@pytest.mark.parametrize('etype, gap', [('R3D4', 0.5), ('S4', 1.5), ('S4R', 1.5), ('C3D8R', 0.5)])
def test_plate_bounces_off_rigid_ground(tmp_path, etype, gap, contact):
    r"""The plate comes back, and its lowest point is half of both thicknesses above the ground within 0.1 mm (pairs: not below that)

    Before the repair it fell through a ground of shells that a rigid body holds in the general contact, and contact pairs on a rigid surface had no stiffness: they only damped."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', AbaqusWarning)
        m = model_from_abaqus(_deck(tmp_path / 'a.inp', etype, contact))
    fuse_model(m)
    fuse_contacts(m)
    s = CrashSolver(m)
    b, low = (s.X0[:, 2] == 3.).nonzero()[:, 0], 9.
    while s.t < 1.5e-3:
        s.step()
        low = min(low, float((s.X0 + s.u)[b, 2].min()))
    assert float((s.mass[b] * s.v[b, 2]).sum() / s.mass[b].sum()) > 1500.
    assert gap - 0.1 < low < gap + (0.1 if contact == 'general' else 0.6)        # TYPE7 has a smallest gap of its own


@pytest.mark.parametrize('etype, gap, text', [
    ('R3D4', 1., 'at least 1 (smallest gap of Type7); on the rigid faces of SG the gap is 1, the half thicknesses add up to only 0.5'),
    ('S4', 2., 'at least 2 (smallest gap of Type7); on the rigid faces of SG the gap is 2, the half thicknesses add up to only 1.5'),
    ('C3D8R', 1., 'at least 1 (smallest gap of Type7); on the rigid faces of SG the gap is 1, the half thicknesses add up to only 0.5')])
def test_report_names_the_gap_of_a_pair(tmp_path, etype, gap, text):
    r"""The report of the reader gives the gap at which the contact pair touches a rigid face, and it is that of the solver"""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', AbaqusWarning)
        m = model_from_abaqus(_deck(tmp_path / 'a.inp', etype, 'pair'))
    said = [r['message'] for r in m.abaqus.report if r['keyword'].upper().endswith('CONTACT PAIR')]
    assert len(said) == 1 and text in said[0]
    CrashSolver(m)
    c, = m.contacts
    p = c.passes[0]
    k = torch.arange(len(p.main))
    assert set(c._pair_gap(p, torch.zeros_like(k), k).tolist()) == {gap}
