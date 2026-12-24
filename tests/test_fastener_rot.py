"""Damage of rotational connector components (FastenerLaw moment initiation, rotational motion,
affected components) against single-connector Abaqus/Explicit runs.

The decks of ``verif/crash/fastener/make_rot_decks.py`` go through the reader; the Abaqus
relative motions (``tests/data/fastener_rot_abaqus.csv``, every fourth history point of the
runs) drive :func:`crashproof.explicit.fastener.connector_update`; forces, moments and ALLDMD
are compared (``verif/crash/fastener/compare_rot.py``: 7e-4 of the peak, ALLDMD -0.1 %).
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fastener'))
import compare_rot  # noqa: E402
import make_rot_decks  # noqa: E402
from crashproof.explicit.fastener import FastenerLaw, connector_state, connector_update  # noqa: E402

DATA = os.path.join(ROOT, 'tests', 'data', 'fastener_rot_abaqus.csv')


def _ref(case):
    import csv
    rows = [r for r in csv.reader(open(DATA)) if r[0] == case]
    return np.array([[float(x) for x in r[2:]] for r in rows])


@pytest.mark.parametrize('case', compare_rot.CASES)
def test_against_abaqus(case, tmp_path):
    r"""Rotational connector damage against single-connector Abaqus/Explicit runs (stored
    histories).

    The law read from each deck is driven by the Abaqus relative motions. Forces and moments
    agree to 2e-3 of the peak and the final ALLDMD to 0.5 % (measured 7e-4 and 0.1 %). By
    default only the components of the initiation are damaged, so the coupled case keeps a
    moment of 500; the ``_all`` cases remove the connector and end without force."""
    make_rot_decks.write_decks(str(tmp_path))
    law, _ = compare_rot.law_of_deck(str(tmp_path / case / (case + '.inp')))
    H = _ref(case)
    FM, E = compare_rot.drive(law, H, sub=100)
    ref = H[:, 6:12]
    assert np.abs(FM - ref).max() < 2e-3 * np.abs(ref).max()
    assert E[-1] == pytest.approx(H[-1, 12], rel=5e-3)
    # default: only the components of the initiation are damaged (Abaqus)
    if case == 'tcoup':
        assert law.affected == (3,) and not law.removes and FM[-1, 3] == pytest.approx(500., rel=1e-3)
    if case.endswith('_all'):
        assert law.removes and np.abs(FM[-1]).max() == 0.


def test_partial_affected_keeps_connector():
    r"""Translational damage with the moments unaffected: at d = 1 the connector stays active,
    carries its elastic moment, and ALLDMD has the energy of the affected components only"""
    law = FastenerLaw(kn=1e4, ks=1e4, kr=1e4, kt=1e4, fn_max=1000., evolution='linear', du_f=0.2,
                      affected=(1, 2, 3), motion=(1, 2, 3))
    assert not law.removes
    st = connector_state(1)
    for x in np.linspace(0., 0.5, 2001)[1:]:
        u = torch.tensor([[0., 0., x]])
        phi = torch.tensor([[0.1 * x, 0., 0.]])
        f, m = connector_update(st, law, u, phi, 0.)
    assert bool(st.active[0]) and float(st.d[0]) == 1.
    assert float(f.abs().max()) == 0. and float(m[0, 0]) == pytest.approx(1e4 * 0.05)
    # G + 1/2 F0 u0 of the normal component (F0 = 1000, u0 = 0.1, du_f = 0.2)
    assert float(st.edis[0]) == pytest.approx(0.5 * 1000 * 0.1 + 0.5 * 1000 * 0.2, rel=2e-3)
    law_all = FastenerLaw(kn=1e4, ks=1e4, kr=1e4, kt=1e4, fn_max=1000., evolution='linear', du_f=0.2)
    assert law_all.removes and law_all.affected == (1, 2, 3, 4, 5, 6)


def test_moment_criterion():
    r"""Moment initiation criterion against hand values: ``(|Mr| / mr_max)^2 + (|Mt| / mt_max)^2``
    with the default exponents gives 25/9, 1 and 0 for the three states.

    A law with moment limits only can fail and has no limit on the normal force. A motion
    component outside 1-6 raises ``ValueError``."""
    law = FastenerLaw(kn=1., ks=1., kr=1., kt=1., mr_max=3., mt_max=2.)
    fe = torch.zeros(3, 3)
    me = torch.tensor([[3., 4., 0.], [0., 0., -2.], [0., 0., 0.]])
    c = law.criterion(fe, me)
    assert torch.allclose(c, torch.tensor([25. / 9., 1., 0.]))
    assert law.fails and math.isinf(law.fn_max)
    with pytest.raises(ValueError):
        FastenerLaw(kn=1., ks=1., motion=(7,))
