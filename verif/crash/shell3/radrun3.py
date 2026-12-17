r"""OpenRadioss decks with three-node shells (``/SH3N``) for the verification of
:class:`crashproof.explicit.shell3.Shell3`.

Thin layer over the deck writer and runner of ``verif/crash/shell4/radrun.py``: the same deck
with ``/SH3N`` elements, the formulation flag ``Ish3n`` in ``/PROP/SHELL`` and ``/TH/SH3N``
element histories (same variables as ``/TH/SHEL``). Units kg, mm, ms.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'shell4'))

import radrun  # noqa: E402
from radrun import run, read_csv, _f20, _i10  # noqa: E402,F401


def write_deck(path, name, X, conn, mat, prop, **kw):
    r"""Write ``NAME_0000.rad`` and ``NAME_0001.rad`` for triangles ``conn`` (ne, 3)

    Parameters as :func:`radrun.write_deck`; ``prop`` takes ``ish3n`` (default 2) in place of
    ``ishell``.
    """
    p = dict(prop)
    p.setdefault('ishell', 0)
    radrun.write_deck(path, name, X, conn, mat, p, **kw)
    fn = os.path.join(path, name + '_0000.rad')
    with open(fn) as f:
        txt = f.read()
    old = (_i10(p['ishell']) + _i10(p.get('ismstr', 4)) + _i10(0) + _i10(p.get('idrill', 0))
           + _i10(0) + ' ' * 10 + _f20(0.) + '\n')
    new = (_i10(p['ishell']) + _i10(p.get('ismstr', 4)) + _i10(p.get('ish3n', 2))
           + _i10(p.get('idrill', 0)) + _i10(0) + ' ' * 10 + _f20(0.) + '\n')
    assert txt.count(old) == 1
    txt = txt.replace(old, new).replace('\n/SHELL/1\n', '\n/SH3N/1\n').replace('/TH/SHEL/', '/TH/SH3N/')
    with open(fn, 'w') as f:
        f.write(txt)
