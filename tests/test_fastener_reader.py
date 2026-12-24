"""Abaqus reader: ``*FASTENER`` with connector sections and damage -> Fasteners/FastenerLaw.

Uses the verification decks of ``verif/crash/fastener/make_decks.py`` (written to a temporary
folder) and variants of their connector behaviour.
"""
import os
import sys
import warnings

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fastener'))
from crashproof.explicit.fastener import Fasteners  # noqa: E402
from crashproof.explicit.from_abaqus import model_from_abaqus  # noqa: E402
import make_decks  # noqa: E402


def write(tmp_path, text, name='d.inp'):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


def read(path, strict=True):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return model_from_abaqus(path, strict=strict)


def test_lap_deck_maps_fastener(tmp_path):
    r"""The fastener of the lap-shear deck with non-matching meshes is read with the stiffnesses,
    strengths, exponents and damage evolution written in the deck.

    The projected fastening points lie on the two plate surfaces, at `z` = 0 and 2 mm."""
    m = read(write(tmp_path, make_decks.lap('B')))
    fb = m.abaqus.fasteners['FAST']
    assert isinstance(fb, Fasteners) and fb in m.blocks
    L = fb.law
    assert (L.kn, L.ks, L.kr, L.kt) == (5e4, 5e4, 0., 0.)
    assert (L.fn_max, L.fs_max, L.a, L.b) == (3000., 6000., 2., 2.)
    assert (L.evolution, L.du_f) == ('linear', 0.3)
    assert np.allclose(fb.points, [[81.1, 19.3, 0.6]])
    assert fb.radius == 3. and fb.radius_influence == 5. and fb.weighting == 'uniform' and fb.sort
    assert not m.abaqus.errors()
    fb.build_geometry(m.X0)
    assert np.allclose(fb.xf[0], [[81.1, 19.3, 0.], [81.1, 19.3, 2.]])


def _variant(old, new, case='lap_A'):
    txt = make_decks.CASES[case]()
    assert old in txt
    return txt.replace(old, new)


def test_energy_exponential_uncoupled(tmp_path):
    r"""Variants of the connector damage are read with the values of the deck: evolution by energy,
    exponential softening, and initiation on the normal component only.

    The last one, without evolution, gives a brittle law with no shear limit and is reported as
    approximated."""
    txt = _variant('*CONNECTOR DAMAGE EVOLUTION, TYPE=MOTION, SOFTENING=LINEAR\n0.3\n*CONNECTOR POTENTIAL\n1\n2\n3\n',
                   '*CONNECTOR DAMAGE EVOLUTION, TYPE=ENERGY\n150.\n')
    L = read(write(tmp_path, txt)).abaqus.fasteners['FAST'].law
    assert (L.evolution, L.G) == ('energy', 150.)
    txt = _variant('*CONNECTOR DAMAGE EVOLUTION, TYPE=MOTION, SOFTENING=LINEAR\n0.3\n',
                   '*CONNECTOR DAMAGE EVOLUTION, TYPE=MOTION, SOFTENING=EXPONENTIAL\n0.4, 2.5\n')
    L = read(write(tmp_path, txt)).abaqus.fasteners['FAST'].law
    assert (L.evolution, L.du_f, L.alpha) == ('exponential', 0.4, 2.5)
    # uncoupled initiation on the normal component, no evolution: brittle (approximated)
    txt = make_decks.CASES['lap_A']()
    i0 = txt.index('*CONNECTOR DAMAGE INITIATION')
    i1 = txt.index('*COUPLING')
    txt = txt[:i0] + '*CONNECTOR DAMAGE INITIATION, COMPONENT=3\n, 2500.\n' + txt[i1:]
    m = read(write(tmp_path, txt))
    L = m.abaqus.fasteners['FAST'].law
    assert (L.fn_max, L.fs_max, L.evolution) == (2500., float('inf'), 'none')
    assert any(r['action'] == 'approximated' for r in m.abaqus.report if 'INITIATION' in r['keyword'])


def test_unsupported_connector_options_are_errors(tmp_path):
    r"""An unsupported connection type, connector plasticity and the attachment method EDGETOEDGE
    raise ``NotImplementedError`` with a message that names the option."""
    txt = _variant('CARTESIAN,', 'HINGE,')
    with pytest.raises(NotImplementedError, match='connection type'):
        read(write(tmp_path, txt))
    txt = _variant('*CONNECTOR DAMAGE INITIATION', '*CONNECTOR PLASTICITY, COMPONENT=1\n*CONNECTOR HARDENING\n100.\n'
                   '*CONNECTOR DAMAGE INITIATION')
    with pytest.raises(NotImplementedError, match='not supported in fastener connectors'):
        read(write(tmp_path, txt))
    txt = _variant(', PROPERTY=FP, RADIUS OF INFLUENCE=5', ', PROPERTY=FP, RADIUS OF INFLUENCE=5, ATTACHMENT METHOD=EDGETOEDGE')
    with pytest.raises(NotImplementedError, match='ATTACHMENT METHOD'):
        read(write(tmp_path, txt))


def test_default_radius_and_weighting(tmp_path):
    r"""Without a radius of influence the fastener takes the default, with a message in the report;
    cubic weighting and UNSORTED are passed on."""
    txt = _variant(', PROPERTY=FP, RADIUS OF INFLUENCE=5', ', PROPERTY=FP, WEIGHTING METHOD=CUBIC, UNSORTED')
    m = read(write(tmp_path, txt), strict=False)
    fb = m.abaqus.fasteners['FAST']
    assert fb.radius_influence is None and fb.weighting == 'cubic' and not fb.sort
    assert any('default radius of influence' in r['message'] for r in m.abaqus.report)
