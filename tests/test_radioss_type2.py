r"""``/INTER/TYPE2`` in :func:`crashproof.explicit.from_radioss.model_from_radioss`: tied interface
mapped to :class:`~crashproof.explicit.tied.TiedType2`; the formulations and flags that are not
reproduced are reported."""
import os
import sys
import warnings

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'connectors', 'tied'))
otc = pytest.importorskip('or_tied_compare')
from crashproof.explicit.from_radioss import model_from_radioss, read_type2_card  # noqa: E402
from crashproof.explicit.tied import TiedType2  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


def _deck(tmp_path, case='lap', spotflag=None, extra=None, dsearch=None):
    c = otc.build(case)
    if spotflag is not None:
        c['spotflag'] = spotflag
    if dsearch is not None:
        c['dsearch'] = dsearch
    name = case.upper()
    otc.write_deck(str(tmp_path), name, c)
    p = os.path.join(str(tmp_path), name + '_0000.rad')
    if extra:
        txt = open(p).read().replace('/TH/INTER/1', '\n'.join(extra) + '\n/TH/INTER/1')
        open(p, 'w').write(txt)
    return p, c


def test_card_fields():
    r"""``read_type2_card`` gives the fields typed in the card columns, with a blank column in
    between."""
    c = read_type2_card(['tie', '%10d%10d%10d%10d%10d%10d%10d%10s%20s' % (3, 4, 2, 4, 0, 2, 1000, '', '1.5')])
    assert (c['grnd_IDs'], c['surf_IDm'], c['Ignore'], c['Spotflag'], c['Idel2']) == (3, 4, 2, 4, 1000)
    assert c['dsearch'] == 1.5 and c['title'] == 'tie' and c['extra'] == []


@pytest.mark.parametrize('case,sf', [('lap', 0), ('lap_sf4', 4), ('lap_ds', 0)])
def test_reader_builds_the_same_tie(tmp_path, case, sf):
    r"""The reader builds one ``TiedType2`` with the nodes, segments and options written to the
    deck.

    Secondary nodes and main segments are compared as sets with the case of ``or_tied_compare.py``.
    All secondary nodes are tied, and the displacements stay finite over 20 increments."""
    p, c = _deck(tmp_path, case)
    m = model_from_radioss(p)
    ties = [r for r in m.rigid if isinstance(r, TiedType2)]
    assert len(ties) == 1 and m.radioss.ties[1] is ties[0]
    t = ties[0]
    assert t.spotflag == sf and t.dsearch == c['dsearch']
    assert np.array_equal(np.sort(t.secondary), np.sort(c['sec']))
    # main segments: those of the deck (/SURF/SEG of the overlapped elements)
    rows = lambda a: sorted(tuple(sorted(r)) for r in np.asarray(a).tolist())
    assert rows(t.main) == rows(c['main'])
    s = CrashSolver(m)
    assert len(t.sec) == len(c['sec'])
    for _ in range(20):
        s.step()
    assert torch.isfinite(s.u).all()


# Spotflag 20-22 (rupture) are read since TiedType2Rupture: tests/test_tied_rupture2.py
@pytest.mark.parametrize('sf', [25, 1])
def test_unsupported_formulations_reported(tmp_path, sf):
    r"""``Spotflag`` 25 and 1 raise a ``NotImplementedError`` that names the flag.

    With ``strict=False`` they are listed as unsupported and the tie is built with ``Spotflag`` 0.
    """
    extra = None
    p, _ = _deck(tmp_path, 'lap', spotflag=sf, extra=extra)
    with pytest.raises(NotImplementedError, match='Spotflag %d' % sf):
        model_from_radioss(p)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_radioss(p, strict=False)
    assert any('Spotflag %d' % sf in u for u in m.radioss.unsupported)
    assert m.radioss.ties[1].rupture is None and m.radioss.ties[1].spotflag == 0


def test_flags_reported(tmp_path):
    r"""``Level = 1`` and ``Idel2 = 2`` are listed as unsupported with ``strict=False``."""
    p, _ = _deck(tmp_path, 'lap')
    txt = open(p).read()
    i = txt.index('/INTER/TYPE2/1')
    line = txt[i:].split('\n')[2]
    new = line[:40] + '%10d' % 1 + line[50:60] + '%10d' % 2 + line[70:]       # Level 1, Idel2 2
    open(p, 'w').write(txt.replace(line, new))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_radioss(p, strict=False)
    u = ' '.join(m.radioss.unsupported)
    assert 'Level 1' in u and 'Idel2 = 2' in u


def test_chained_ties_refused(tmp_path):
    r"""A second TYPE2 whose secondary node is a main node of the first: refused at the set-up, with the
    node numbers of the deck"""
    c = otc.build('lap')
    n = int(np.asarray(c['main'])[0][0])
    used = set(np.asarray(c['main']).ravel().tolist()) | set(np.asarray(c['sec']).ravel().tolist())
    seg = [q for q in np.asarray(c['conn']).tolist() if not used & set(q)][0]
    f = '%10d'
    extra = ['/GRNOD/NODE/7', 'g7', f % (n + 1), '/SURF/SEG/8', 'main2', f % 1 + ''.join(f % (k + 1) for k in seg),
             '/INTER/TYPE2/2', 'tie2', f % 7 + f % 8 + (f % 0) * 5 + ' ' * 10 + '%20.10g' % 1e3]
    p, _ = _deck(tmp_path, 'lap', extra=extra)
    m = model_from_radioss(p)
    assert sum(isinstance(r, TiedType2) for r in m.rigid) == 2
    with pytest.raises(ValueError, match=r'chained ties: .*the nodes \[%d\], which are secondary nodes' % (n + 1)):
        CrashSolver(m)
