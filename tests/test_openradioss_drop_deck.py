r"""The deck of OpenRadioss that ``verif/crash/fuselage_drop/or_drop.py`` writes, read back by crashproof: no run of OpenRadioss"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'fuselage_drop')
sys.path.insert(0, HERE)
import or_drop  # noqa: E402
import small_crush  # noqa: E402


@pytest.fixture(scope='module')
def written(tmp_path_factory):
    from crashproof.radioss import read_starter
    d = tmp_path_factory.mktemp('or_drop')
    inp = str(d / 'small.inp')
    with open(inp, 'w') as f:
        f.write('\n'.join(small_crush.deck()) + '\n')
    or_drop.main(['write', inp, str(d), '--shell', '12'])
    with open(str(d / 'model.json')) as f:
        return read_starter(str(d / 'DROP_0000.rad')), json.load(f), d


def test_masses_and_cards(written):
    r"""Thicknesses, densities and areas of the parts give the mass that the starter of OpenRadioss prints for this deck, 197.0428656 kg"""
    deck, model, _ = written
    mass = 0.
    for name, k in model['parts'].items():
        q = deck.shell['part'] == k
        x = deck.xyz[deck.node_index(deck.shell['nodes'][q])]
        part = deck.parts[k]
        prop, mat = deck.props[part['prop_ID']], deck.mats[part['mat_ID']]
        assert q.any() and prop['Ishell'] == 12 and prop['Idrill'] == 1 and prop['Thick'] == small_crush.THICKNESS[name.lower()]
        mass += 0.5 * np.linalg.norm(np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]), axis=1).sum() * prop['Thick'] * mat['rho_I']
    assert mass == pytest.approx(197.0428656, rel=1e-9)
    assert deck.parts[model['parts']['GROUND']]['Thick'] == pytest.approx(model['contact_thickness']['GROUND'])      # thinner for the contact only


def test_contact_card(written):
    r"""The edge flag is in its own column: next to it is the deletion flag"""
    c = written[0].interfaces[1]
    assert (c['surf_ID1'], c['surf_ID2'], c['Igap'], c['Idel'], c['Iedge']) == (1, 0, 1, 0, 1)


def test_ties_that_meet_are_dissolved():
    r"""No node is tied twice, and none that carries others is tied"""
    seg = lambda *n: np.array([n])
    ties = [('a', np.array([1, 2, 3]), np.repeat(seg(10, 11, 12, 13), 3, 0)), ('b', np.array([10, 20]), np.repeat(seg(30, 31, 32, 33), 2, 0)), ('c', np.array([3, 40]), np.repeat(seg(50, 51, 52, 53), 2, 0))]
    kinds, left = or_drop.tie_kinds(ties, 5)
    assert [(n, k, s.tolist()) for n, k, s, _ in kinds] == [('a', 5, [1, 2]), ('b', 5, [20]), ('c', 5, [3, 40])]      # 3 hangs on 'c', whose main nodes are free, not on 'a'
    assert left == {'a': 1, 'b': 1}
    secondary, main = np.concatenate([s for _, _, s, _ in kinds]), np.concatenate([g.ravel() for *_, g in kinds])
    assert len(np.unique(secondary)) == len(secondary) and not np.intersect1d(secondary, main).size
