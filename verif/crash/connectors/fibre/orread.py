r"""Histories of the decks of ``ordecks.py``: ``th(run dir, name)`` -> time, {element id: (nt, nvar)}

Variables of ``/TH/BEAM`` DEF: OFF, F1, F2, F3, M1, M2, M3, IE; ``/TH/TRUSS`` DEF: OFF, F, stress-like
columns as written by OpenRadioss."""
import csv
import os

import numpy as np


def th(root, name):
    with open(os.path.join(root, name, name + 'T01.csv')) as f:
        r = list(csv.reader(f))
    h = [' '.join(x.split()) for x in r[0]]
    a = np.array([[float(x) for x in row[:len(h)]] for row in r[1:]])
    el, part = {}, {}
    for i, x in enumerate(h):
        w = x.split()
        if w and w[0] == 't' and len(w) == 4:
            el.setdefault(int(w[1]), []).append(i)
        elif w and w[0][0] == 'p' and w[0][1:].isdigit() and len(w) == 2:
            part.setdefault(int(w[0][1:]), {})[w[1]] = a[:, i]
    return a[:, 0], {k: a[:, v] for k, v in el.items()}, part
