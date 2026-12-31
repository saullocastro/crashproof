r"""Stacks of plates that hit each other with general contact: Abaqus/Explicit beside crashproof (reader of Abaqus decks)

Plates of S4R shells, 30 x 20 mm, 5 mm elements, 1.6 mm steel, 0.1 mm apart, close in on each other with 8 mm/ms between the first and
the last, without friction; 0.3 ms. A plate between two others has contact on both sides. ``aligned``: the nodes lie above each other;
``shifted``: each plate 1.3 and 0.7 mm beside the last one, so that nodes hit faces. Units mm, t, s, energies in mJ.

    python stack.py write FOLDER              # the decks
    abaqus job=stack3 double=both cpus=4 interactive      # in the folder, one after the other
    abaqus python stack.py odb FOLDER         # energies of the .odb files: abaqus.json
    python stack.py run FOLDER                # crashproof and the table
"""
import json
import os
import sys

CASES = {'stack2': (2, 0), 'stack3': (3, 0), 'stack4': (4, 0), 'stack3s': (3, 1), 'stack4s': (4, 1)}
NX, NY, H, T, GAP, V = 6, 4, 5., 1.6, 0.1, 8000.


def deck(n, shifted):
    r"""Text of the deck with ``n`` plates"""
    L, E = ['*HEADING', 'stack of %d plates' % n, '*NODE'], ['*ELEMENT, TYPE=S4R, ELSET=PLATES']
    m = (NX + 1) * (NY + 1)
    for s in range(n):
        for i in range(NX + 1):
            for j in range(NY + 1):
                L.append('%d, %.6f, %.6f, %.6f' % (s * m + i * (NY + 1) + j + 1, i * H + 1.3 * s * shifted, j * H + .7 * s * shifted, s * (T + GAP)))
        for i in range(NX):
            for j in range(NY):
                a = s * m + i * (NY + 1) + j + 1
                E.append('%d, %d, %d, %d, %d' % (s * NX * NY + i * NY + j + 1, a, a + NY + 1, a + NY + 2, a + 1))
    L += E
    for s in range(n):
        L += ['*NSET, NSET=P%d, GENERATE' % s, '%d, %d, 1' % (s * m + 1, (s + 1) * m)]
    L += ['*MATERIAL, NAME=STEEL', '*DENSITY', '7.85e-9,', '*ELASTIC', '210000., 0.3', '*PLASTIC', '300., 0.', '800., 1.',
          '*SHELL SECTION, ELSET=PLATES, MATERIAL=STEEL', '%g, 5' % T, '*INITIAL CONDITIONS, TYPE=VELOCITY']
    L += ['P%d, 3, %.6f' % (s, V / 2 - V * s / (n - 1.)) for s in range(n)]
    L += ['*STEP', '*DYNAMIC, EXPLICIT', ', 3.e-4', '*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR', '*OUTPUT, HISTORY, FREQUENCY=1', '*ENERGY OUTPUT',
          'ALLKE, ALLIE, ALLVD, ALLPW, ALLCW, ETOTAL', '*END STEP']
    return '\n'.join(L) + '\n'


def odb(folder):
    r"""Energy histories of the .odb files (Python of Abaqus)"""
    from odbAccess import openOdb
    out = {}
    for name in CASES:
        path = os.path.join(folder, name + '.odb')
        if os.path.exists(path):
            o = openOdb(path, readOnly=True)
            r = [q for q in list(o.steps.values())[0].historyRegions.values() if 'ALLKE' in q.historyOutputs.keys()][0]
            out[name] = dict((k, [list(map(float, p)) for p in r.historyOutputs[k].data]) for k in r.historyOutputs.keys())
            o.close()
    json.dump(out, open(os.path.join(folder, 'abaqus.json'), 'w'))


def crash(path):
    r"""Rows ``(t, ALLKE, ALLIE, ALLCT, ALLCT without damping)`` of a run through the reader, and the laws of its contacts

    Abaqus books the damping of the contact in ``ALLVD``; ``ALLPW`` is the work of the penalty forces alone."""
    import warnings
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.solver import CrashSolver
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_abaqus(path)
        s = CrashSolver(m)
    ke = float((0.5 * s.mass[:, None] * s.v ** 2).sum())
    rows, T1 = [(0., ke, 0., 0., 0.)], m.T
    while s.t < T1 * (1 - 1e-9):
        s.step()
        rows.append((s.t, s.E['ALLKE'], s.E['ALLIE'], s.E['ALLCT'], s.E['ALLCT'] - float(sum(c.edamp + c.efric for c in m.contacts))))
    laws = ['%s(%s)' % (type(c).__name__, ', '.join('%s=%s' % (k, getattr(c, k)) for k in ('istf', 'jump_shift', 'crossing', 'border') if hasattr(c, k)))
            for c in m.contacts]
    return rows, laws


def main(argv):
    what, folder = argv
    if what == 'write':
        os.makedirs(folder, exist_ok=True)
        for k, a in CASES.items():
            open(os.path.join(folder, k + '.inp'), 'w').write(deck(*a))
        return
    if what == 'odb':
        return odb(folder)
    f = os.path.join(folder, 'abaqus.json')
    A = json.load(open(f)) if os.path.exists(f) else {}
    print('energies over the kinetic energy at the start')
    print('%-8s %-10s %6s %8s %8s %10s %12s' % ('case', 'program', 'inc', 'max KE', 'end KE', 'end total', 'least PW'))
    for k in CASES:
        rows, laws = crash(os.path.join(folder, k + '.inp'))
        e0 = rows[0][1]
        print('%-8s %-10s %6d %8.3f %8.3f %10.3f %12.4f' % (k, 'crashproof', len(rows) - 1, max(r[1] for r in rows) / e0, rows[-1][1] / e0,
                                                           sum(rows[-1][1:4]) / e0, min(r[4] for r in rows) / e0))
        if k in A:
            h = A[k]
            col = lambda q: [p[1] for p in h[q]]
            ke, e0 = col('ALLKE'), col('ALLKE')[0]
            pw = [-x for x in col('ALLPW')]
            print('%-8s %-10s %6d %8.3f %8.3f %10.3f %12.4f   ALLCW %.3f ETOTAL %.3f' % (
                k, 'Abaqus', len(ke) - 1, max(ke) / e0, ke[-1] / e0, (ke[-1] + col('ALLIE')[-1] + col('ALLVD')[-1] + pw[-1]) / e0, min(pw) / e0,
                col('ALLCW')[-1] / e0, col('ETOTAL')[-1] / e0))
    print('\n'.join(laws))


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    main(sys.argv[1:])
