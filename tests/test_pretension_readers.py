r"""Readers of bolt pretension: OpenRadioss /PRELOAD/AXIAL and /PRELOAD, Abaqus *PRE-TENSION SECTION"""
import os
import sys
import warnings

import numpy as np
import pytest

from crashproof.explicit.from_radioss import model_from_radioss
from crashproof.explicit.pretension import PretensionSection, ElementCut, SurfaceCut
from crashproof.explicit.solver import CrashSolver
from crashproof.radioss import RadiossWarning

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'pretension'))
import or_decks  # noqa: E402


def build(path, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RadiossWarning)
        return model_from_radioss(path, **kw)


def test_preload_axial_beam(tmp_path):
    r"""``/PRELOAD/AXIAL`` on a beam: element, ramp, lock time and note as in the deck

    The lock time is the last abscissa of the function, after the end of this run. The critically damped
    adjustment decays with `\tau = 7.7e-6` after the ramp: `e^{-19}` at the end, so the limit 1e-4 holds the
    remaining vibration of the bolt (measured 7e-6)."""
    st = or_decks.beam_deck(str(tmp_path), P=1e4, t_ramp=1e-4, T=2.5e-4)
    m = build(st)
    secs = m.radioss.preloads[1]
    assert len(secs) == 1
    sec = secs[0]
    assert isinstance(sec.cut, ElementCut) and sec.cut.elements.tolist() == [1]
    assert sec.t_lock == pytest.approx(2.5e-3)            # last abscissa of /FUNCT/1
    assert sec.amplitude(5e-5) == pytest.approx(0.5)
    assert any('PRELOAD/AXIAL/1' in n for n in m.radioss.notes)
    s = CrashSolver(m)
    s.run()
    assert sec.T[0].item() == pytest.approx(1e4, rel=1e-4)


def test_preload_section_solid(tmp_path):
    r"""``/PRELOAD`` on a ``/SECT`` of bricks: nine cut nodes, normal +z, lock at ``Tstop``

    The normal points away from the bricks of the section group. The damped
    adjustment decays with `\tau = 1.55e-5` (its rate `K / (2 \sqrt{k M})`) from the end of the ramp at 1e-4 to
    the lock at 2e-4: the force is the preload of 1e4 to `e^{-1e-4 / \tau} = 1.6e-3`."""
    st = or_decks.solid_deck(str(tmp_path), P=1e4, t0=0., t1=2e-4, T=2.5e-4)
    m = build(st)
    sec = m.radioss.preloads[1][0]
    assert isinstance(sec.cut, SurfaceCut)
    assert len(sec.cut.nodes) == 9
    assert np.allclose(sec.cut.n[0], [0., 0., -1.]) or np.allclose(sec.cut.n[0], [0., 0., 1.])
    # the underlying side are the bricks of the /SECT group (below the cut): normal +z
    assert np.allclose(sec.cut.n[0], [0., 0., 1.])
    assert sec.t_lock == pytest.approx(2e-4)
    s = CrashSolver(m)
    s.run()
    assert sec.T[0].item() == pytest.approx(1e4, rel=1.6e-3)


def test_preload_stress_type(tmp_path):
    r"""``/PRELOAD`` with ``Itype`` 2: the force is the stress times the area of the section (1e-12)"""
    st = or_decks.solid_deck(str(tmp_path), P=100., itype=2)
    m = build(st)
    sec = m.radioss.preloads[1][0]
    assert float(np.asarray(sec.force0)) == pytest.approx(100. * 100., rel=1e-12)   # 10 x 10 mm


def test_preload_sensor_reported(tmp_path):
    r"""A ``/PRELOAD/AXIAL`` with a sensor raises an error that names the sensor"""
    st = or_decks.beam_deck(str(tmp_path))
    txt = open(st).read().replace('        10         0          ', '        10         5          ')
    open(st, 'w').write(txt)
    with pytest.raises(Exception, match='sensor'):
        build(st)


def test_abaqus_pretension_refused(tmp_path):
    r"""``*PRE-TENSION SECTION`` in an Abaqus/Explicit deck is refused, as an Abaqus/Standard feature

    With ``strict=False`` the report points to the hand-over of a state and to
    ``PretensionSection``."""
    from crashproof.explicit.from_abaqus import model_from_abaqus
    deck = """*NODE
1, 0., 0., 0.
2, 1., 0., 0.
3, 1., 1., 0.
4, 0., 1., 0.
100, 0., 0., 0.
*ELEMENT, TYPE=S4R, ELSET=P
1, 1, 2, 3, 4
*SHELL SECTION, ELSET=P, MATERIAL=M
1.
*MATERIAL, NAME=M
*DENSITY
1e-9
*ELASTIC
1000., 0.3
*SURFACE, NAME=CUT
P, SPOS
*PRE-TENSION SECTION, SURFACE=CUT, NODE=100
*STEP
*DYNAMIC, EXPLICIT
, 1e-4
*END STEP
"""
    p = tmp_path / 'pt.inp'
    p.write_text(deck)
    with pytest.raises(NotImplementedError, match='Abaqus/Standard'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model_from_abaqus(str(p))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_abaqus(str(p), strict=False)
    msg = [e['message'] for e in m.abaqus.report if e['keyword'] == '*PRE-TENSION SECTION'][0]
    assert 'handover' in msg and 'PretensionSection' in msg


def test_abaqus_interaction_shared_by_pairs():
    r"""Three ``*CONTACT PAIR`` with the same ``INTERACTION=FRIC`` (the lap joint deck): each
    pair gets the friction (before the fix only the first one did, the others were
    frictionless)"""
    from crashproof.explicit.from_abaqus import model_from_abaqus
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_abaqus(os.path.join(ROOT, 'verif', 'crash', 'pretension', 'lap_xpl.inp'),
                              strict=False)
    assert len(m.contacts) == 3
    assert [c.fric for c in m.contacts] == [0.2, 0.2, 0.2]
