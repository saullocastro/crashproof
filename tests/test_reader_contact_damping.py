r"""``*CONTACT DAMPING, DEFINITION=CRITICAL DAMPING FRACTION`` of the global property of a general contact"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'verif', 'crash', 'contact_border'))
import rebound  # noqa: E402


def _model(text, tmp_path):
    from crashproof.explicit.from_abaqus import model_from_abaqus
    p = tmp_path / 'a.inp'
    p.write_text(text)
    return model_from_abaqus(str(p))


@pytest.mark.parametrize('fraction', [0., 0.03, 0.1])
def test_fraction_of_the_deck(fraction, tmp_path):
    m = _model(rebound.deck(0., fraction)[0], tmp_path)
    assert [c.vis_s for c in m.contacts] == pytest.approx([fraction * 2. ** 0.5] * 2)
    assert 'fraction %g of the critical damping' % fraction in ' '.join(r['message'] for r in m.abaqus.report_all())


def test_default_and_other_definitions(tmp_path):
    r"""Without the keyword 0.03, the default of Abaqus; a damping coefficient is not reproduced and the report says it"""
    text = rebound.deck(0.)[0]
    key = '*CONTACT DAMPING, DEFINITION=CRITICAL DAMPING FRACTION\n0\n'
    assert key in text
    assert [c.vis_s for c in _model(text.replace(key, ''), tmp_path).contacts] == pytest.approx([0.03 * 2. ** 0.5] * 2)
    m = _model(text.replace(key, '*CONTACT DAMPING, DEFINITION=DAMPING COEFFICIENT\n1.\n'), tmp_path)
    assert [c.vis_s for c in m.contacts] == pytest.approx([0.03 * 2. ** 0.5] * 2)
    assert 'contact damping not reproduced' in ' '.join(r['message'] for r in m.abaqus.report_all())


def test_rebounds_and_vibrations_against_abaqus():
    r"""No damping of any kind: a plate leaves a held target with the speed of Abaqus (4950 mm/s); the half periods of the target and of the twist of a plate (us)"""
    text, watch = rebound.deck(0.)
    h, _ = rebound.crash(text, watch, compiled=True)
    assert rebound.numbers(h['R'], 'R')[0] == pytest.approx(4950.2, rel=0.01)
    for n, t in (('K', 6.974), ('Z', 6.968), ('W', 89.524)):
        assert rebound.numbers(h[n], n)[0] == pytest.approx(t, rel=0.002), n
