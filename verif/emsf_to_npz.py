r"""Convert the Abaqus per-element mass scaling (extract_ms.py csv) into the element order of
crashproof's model of the deck:  python verif/emsf_to_npz.py <deck.inp> <ms_elem.csv> <out.npz>"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.deck import AbaqusDeck  # noqa: E402

d = AbaqusDeck(sys.argv[1])
inst = sorted(set(k[0] for k in d.elem_key))
ne = len(d.elements)
EDT0, EMSF0 = np.full(ne, np.nan), np.full(ne, np.nan)
for r in csv.DictReader(open(sys.argv[2])):
    if r['frame'] != '0':
        continue
    lab = int(r['label'])
    e = d.elem_key[(inst[0], lab)]
    (EDT0 if r['var'] == 'EDT' else EMSF0)[e] = float(r['value'])
if np.isnan(EMSF0).any():
    raise ValueError('missing EMSF for %d elements' % np.isnan(EMSF0).sum())
np.savez(sys.argv[3], EMSF0=EMSF0, EDT0=EDT0)
print('written', sys.argv[3], 'EMSF range', EMSF0.min(), EMSF0.max())
