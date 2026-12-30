r"""Energy of the drill constraint in folding shells: Abaqus/Explicit S4, S4R and S3R against crashproof

The profiles of ``../edge_contact/edge_decks.py`` (a square tube and an open channel of steel, 50 x 50 x 120 mm, t = 1.2 mm) are folded along their axis
by 10 m/s. The scale factor of the drill stiffness is the eighth entry of ``*SECTION CONTROLS``. Before 2.0 ms no contact acts.

Units mm, kg, s: stresses in kPa, energies in microjoule.

Usage::

    python drill_fold.py write FOLDER                    # the decks
    abaqus job=NAME double=both interactive              # in the folder, for each of them
    abaqus python ../fuselage_drop/read_odb.py NAME.odb NAME.json
    python drill_fold.py FOLDER [NAME ...]               # runs crashproof and prints ALLIE and the drill energy (ALLAE) of both
"""
import json
import os
import re
import sys
import tempfile
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'edge_contact'))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))
import edge_decks as decks  # noqa: E402

CASES = {'s4': {}, 's4_drill0.3': dict(drill=0.3), 's4_drill0.001': dict(drill=1e-3), 's4r': dict(kind='S4R'), 's4_2mm': dict(size=2., crush=9.),
         's4_2mm_drill0.001': dict(size=2., crush=9., drill=1e-3), 's4_60mm': dict(crush=60.), 's3r': dict(kind='S3R'), 's3r_drill0.001': dict(kind='S3R', drill=1e-3)}


def deck(crush=18., size=4., drill=1., kind='S4'):
    r"""The deck: shortening ``crush``, element ``size``, scale factor ``drill`` of the drill stiffness, element ``kind``"""
    t = re.sub(r'\*NODE OUTPUT, NSET=\w+\nU, V\n', '', decks.folding(crush=crush, size=size)).replace('TYPE=S4,', 'TYPE=%s,' % kind)
    if kind == 'S3R':                                          # each square in two triangles, the diagonals in turn
        out, on, n = [], False, 100000
        for line in t.split('\n'):
            on = line.upper().startswith('*ELEMENT, TYPE=S3R') or on and not line.startswith('*')
            if not on or line.startswith('*') or not line.strip():
                out.append(line)
                continue
            e, a, b, c, d = map(int, line.split(','))
            for q in ((a, b, c), (a, c, d)) if e % 2 else ((a, b, d), (b, c, d)):
                n += 1
                out.append('%d, %d, %d, %d' % (n, *q))
        t = '\n'.join(out)
    if drill != 1.:
        t = t.replace('*SHELL SECTION,', '*SHELL SECTION, CONTROLS=CC,')
        t = t.replace('*MATERIAL, NAME=steel', '*SECTION CONTROLS, NAME=CC\n, , , , , , , %g\n*MATERIAL, NAME=steel' % drill, 1)
    return t


def run(text, n=12, compiled=True, **kw):
    r"""Run a deck (``kw`` of the reader); returns rows ``(t, ALLIE, drill energy, ALLWK, ALLKE)`` at ``n`` times"""
    from crashproof.explicit.from_abaqus import AbaqusWarning, model_from_abaqus
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.solver import CrashSolver
    with tempfile.TemporaryDirectory() as f, warnings.catch_warnings():
        warnings.simplefilter('ignore', AbaqusWarning)
        with open(os.path.join(f, 'job.inp'), 'w') as g:
            g.write(text)
        m = model_from_abaqus(os.path.join(f, 'job.inp'), **kw)
    if compiled:
        fuse_model(m)
        fuse_contacts(m)
    s, out = CrashSolver(m), []
    while s.t < m.T * (1 - 1e-12):
        s.step()
        if s.t >= m.T * (len(out) + 1) / n * (1 - 1e-9):
            e = s.E
            out.append((s.t, e['ALLIE'], float(sum(b.edrill.sum() for b in m.blocks if hasattr(b, 'edrill'))), e['ALLWK'], e['ALLKE']))
    return np.array(out)


def main(folder, names=()):
    for k in names or CASES:
        A = run(deck(**CASES[k]))
        p, E = os.path.join(folder, k + '.json'), None
        if os.path.exists(p):
            d, = json.load(open(p)).values()
            E, = [r for r in d.values() if 'ALLIE' in r]
        print('%s\n%10s %11s %11s %11s %11s %7s' % (k, 't', 'ALLIE', 'Abaqus', 'drill', 'ALLAE', 'ratio'))
        for r in A:
            q = [np.interp(r[0], *np.array(E[v]).T) for v in ('ALLIE', 'ALLAE')] if E else [np.nan] * 2
            print('%10.3g %11.4g %11.4g %11.4g %11.4g %7.3f' % (r[0], r[1], q[0], r[2], q[1], r[1] / q[0]))


if __name__ == '__main__':
    if sys.argv[1] == 'write':
        os.makedirs(sys.argv[2], exist_ok=True)
        for k, kw in CASES.items():
            with open(os.path.join(sys.argv[2], k + '.inp'), 'w') as g:
                g.write(deck(**kw))
    else:
        main(sys.argv[1], sys.argv[2:])
