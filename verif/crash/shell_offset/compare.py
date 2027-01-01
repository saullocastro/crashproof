r"""Structures of offset shells in Abaqus/Explicit and in crashproof, from the same decks

``strip``: a strip pulled at its nodes on the top face bends; ``plies``: the same of four elastic plies 0, 45, 90, 0; ``plate``: a clamped plate with an impulse on its middle, S4; ``angle``: an L section
modelled at its outer faces, crushed along its axis with contact; ``ring``: a ring with its nodes on the outer face lands on a rigid ground.
``NAME0``: the same structure with its nodes on the mid-surface and no offset. Aluminium; mm, kg, s, mN.

Usage::  python compare.py write FOLDER;  abaqus job=NAME double=both interactive
         abaqus python ../connectors/two_node/read_odb.py NAME;  python compare.py run FOLDER NAME [cuda];  python compare.py table FOLDER
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', '..', '..')]
NAMES = [n + z for n in ('strip', 'plies', 'plate', 'angle', 'ring') for z in ('', '0')]
MATERIAL = ['*MATERIAL, NAME=M', '*DENSITY', '2.7e-6', '*ELASTIC', '7e7, 0.3', '*PLASTIC', '2e5, 0.', '2.6e5, 0.05', '3e5, 0.2', '3.5e5, 1.']


def grid(nu, nv, f):
    r"""Nodes and quadrilaterals of a mapped patch"""
    q = lambda i, j: 1 + i + (nu + 1) * j
    return [f(i, j) for j in range(nv + 1) for i in range(nu + 1)], [(q(i, j), q(i + 1, j), q(i + 1, j + 1), q(i, j + 1)) for j in range(nv) for i in range(nu)]


def model(name):
    r"""nodes, elements, type, thickness, end time, sets, lines of the model data and of the step, output {label: (set, variable)}"""
    o = 0. if name.endswith('0') else 0.5
    k = name.rstrip('0')
    if k in ('strip', 'plies'):
        t = 2.
        X, C = grid(20, 4, lambda i, j: (5. * i, 5. * j, o * t))
        sets = dict(FIX=[n + 1 for n, x in enumerate(X) if x[0] == 0.], PULL=[n + 1 for n, x in enumerate(X) if x[0] == 100.], MID=[11 + 42])
        return X, C, 'S4R', t, o, 2e-3, sets, ['*BOUNDARY', 'FIX, 1, 6', '*AMPLITUDE, NAME=A, DEFINITION=SMOOTH STEP', '0., 0., 2e-3, 1.'], \
            ['*BOUNDARY, AMPLITUDE=A', 'PULL, 1, 1, 0.25'], dict(force=('FIX', 'RF1'), deflection=('MID', 'U3'), tip=('PULL', 'U3'))
    if k == 'plate':
        t = 3.
        X, C = grid(20, 20, lambda i, j: (10. * i, 10. * j, o * t))
        edge = [n + 1 for n, x in enumerate(X) if x[0] in (0., 200.) or x[1] in (0., 200.)]
        mid = [n + 1 for n, x in enumerate(X) if max(abs(x[0] - 100.), abs(x[1] - 100.)) <= 41.]
        return X, C, 'S4', t, o, 2e-3, dict(FIX=edge, HIT=mid, MID=[1 + 10 + 21 * 10]), ['*BOUNDARY', 'FIX, 1, 6', '*INITIAL CONDITIONS, TYPE=VELOCITY', 'HIT, 3, 40000.'], [], \
            dict(deflection=('MID', 'U3'))
    if k == 'angle':
        t, b, nb, nz = 2., 50., 10, 40
        s = (0.5 - o) * t                                          # from the outer face to the nodes

        def f(i, j):
            a, z = b * (i - nb) / nb, 5. * j                       # along the legs; a wave of 0.2 mm as imperfection
            w = 0.2 * np.sin(np.pi * z / 50.) * abs(a) / b
            return (s + w, s - a * (1. - s / b), z) if a < 0. else (s + a * (1. - s / b), s + w, z)
        X, C = grid(2 * nb, nz, f)
        sets = dict(FIX=[n + 1 for n, x in enumerate(X) if x[2] == 0.], TOP=[n + 1 for n, x in enumerate(X) if x[2] == 200.])
        return X, C, 'S4R', t, o, 4e-3, sets, ['*BOUNDARY', 'FIX, 1, 6'], ['*BOUNDARY, TYPE=VELOCITY', 'TOP, 1, 2', 'TOP, 4, 6', 'TOP, 3, 3, -8000.'], \
            dict(force=('FIX', 'RF3'))
    t, R, nc = 2., 50., 48
    r = R - (0.5 - o) * t
    X, C = grid(nc, 4, lambda i, j: (r * np.sin(2. * np.pi * i / nc), 5. * j, R + 0.1 - r * np.cos(2. * np.pi * i / nc)))
    first = lambda n: n - nc if (n - 1) % (nc + 1) == nc else n
    C = [tuple(first(n) for n in c) for c in C]
    return X, [c[::-1] for c in C], 'S4R', t, o, 3e-3, dict(ALL=sorted({n for c in C for n in c}), TOP=[1 + nc // 2 + 2 * (nc + 1)]), \
        ['*INITIAL CONDITIONS, TYPE=VELOCITY', 'ALL, 3, -10000.'], [], dict(top=('TOP', 'U3'), mean=('ALL', 'U3'))


def normal_out(name):
    X, C = model(name)[:2]
    x = np.array(X)[np.array(C[0]) - 1]
    return np.cross(x[2] - x[0], x[3] - x[1])


def deck(name):
    X, C, et, t, o, T, sets, data, step, out = model(name)
    used = {n for c in C for n in c}
    L = ['*HEADING', name, '*NODE'] + ['%d, %.12g, %.12g, %.12g' % (n + 1, *x) for n, x in enumerate(X) if n + 1 in used]
    L += ['*ELEMENT, TYPE=%s, ELSET=P' % et] + ['%d, %d, %d, %d, %d' % (i + 1, *c) for i, c in enumerate(C)]
    for n, v in sets.items():
        L += ['*NSET, NSET=' + n] + [', '.join(map(str, v[i:i + 12])) for i in range(0, len(v), 12)]
    if name.startswith('ring'):
        L += ['*NODE, NSET=REF', '9999, 0., 0., -5.', '*NODE'] + ['%d, %g, %g, 0.' % (9001 + i, x, y) for i, (x, y) in enumerate([(-80, -30), (80, -30), (80, 50), (-80, 50)])]
        L += ['*ELEMENT, TYPE=R3D4, ELSET=G', '9000, 9001, 9002, 9003, 9004', '*RIGID BODY, REF NODE=9999, ELSET=G', '*ELEMENT, TYPE=MASS, ELSET=W', '9100, 9999', '*MASS, ELSET=W', '1.',
              '*BOUNDARY', '9999, 1, 6']
    L += ['*SHELL SECTION, ELSET=P, %sSECTION INTEGRATION=SIMPSON%s' % ('' if name.startswith('plies') else 'MATERIAL=M, ', ', OFFSET=SPOS' if o else ''), '%g, 5' % t] + MATERIAL + data
    if name.startswith('plies'):
        i = L.index('%g, 5' % t)
        L[i - 1:i + 1] = ['*ORIENTATION, NAME=OR', '1., 0., 0., 0., 1., 0.', '3, 0.', L[i - 1] + ', COMPOSITE, ORIENTATION=OR'] + ['0.5, 3, L, %d' % a for a in (0, 45, 90, 0)]
        L += ['*MATERIAL, NAME=L', '*DENSITY', '1.6e-6', '*ELASTIC, TYPE=LAMINA', '1.2e8, 9e6, 0.3, 5e6, 5e6, 3e6']
    L += ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', %g' % T] + step
    if name.startswith(('ring', 'angle')):
        L += ['*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR', '*CONTACT PROPERTY ASSIGNMENT', ', , FR']
        L[L.index('*STEP, NLGEOM=YES'):L.index('*STEP, NLGEOM=YES')] = ['*SURFACE INTERACTION, NAME=FR', '*FRICTION', '0.2']
    L += ['*OUTPUT, HISTORY, TIME INTERVAL=%g' % (T / 200.), '*ENERGY OUTPUT', 'ALLKE, ALLIE, ALLPD, ALLWK, ETOTAL']
    for s, v in out.values():
        L += ['*NODE OUTPUT, NSET=' + s, v]
    return '\n'.join(L + ['*END STEP', ''])


def run(folder, name, device='cpu'):
    import time
    import torch
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.solver import CrashSolver
    m = model_from_abaqus(os.path.join(folder, name + '.inp'))
    fuse_model(m), fuse_contacts(m)
    s, out, T = CrashSolver(m, device=device), model(name)[9], model(name)[5]
    rows, names, t0 = [], list(out), time.time()
    nodes = {k: torch.as_tensor(m.node_groups[v[0]], device=device) for k, v in out.items()}
    while s.t < T * (1. - 1e-9):
        s.step()
        if s.t >= len(rows) * T / 200.:
            q = [float((s.rf if v[1][:2] == 'RF' else s.u)[nodes[k], int(v[1][-1]) - 1].sum() / (1 if v[1][:2] == 'RF' else len(nodes[k]))) for k, v in out.items()]
            rows.append([s.t] + q + [s.E['ALLKE'], s.E['ALLIE'] - sum(float(b.evd.sum()) for b in m.blocks if hasattr(b, 'evd'))])     # Abaqus: viscosity not in ALLIE
    with open(os.path.join(folder, name + '_own.json'), 'w') as f:
        json.dump(dict(names=names + ['ALLKE', 'ALLIE'], rows=rows, inc=s.inc, seconds=time.time() - t0), f)
    print(name, s.inc, 'increments', '%.1f s' % (time.time() - t0), {k: float(s.E[k]) for k in ('ALLKE', 'ALLIE', 'ALLCT', 'ALLWK') if k in s.E})


def abaqus(folder, name):
    r"""Histories of Abaqus as (times, {name: values})"""
    with open(os.path.join(folder, name + '.json')) as f:
        q = json.load(f)
    out, res = model(name)[9], {}
    sets = model(name)[6]
    for k, (s, v) in out.items():
        h = [np.array(q['Node PART-1-1.%d|%s' % (n, v)]) for n in sets[s]]
        res[k] = sum(x[:, 1] for x in h) if v[:2] == 'RF' else np.mean([x[:, 1] for x in h], 0)
    for e in ('ALLKE', 'ALLIE', 'ETOTAL'):
        res[e] = np.array(next(v for k, v in q.items() if k.endswith('|' + e)))[:, 1]
    return h[0][:, 0], res


def table(folder):
    print('%-7s %-11s %12s %12s %8s | %12s %12s %8s | %s' % ('model', 'quantity', 'Abaqus end', 'crashproof', 'diff %', 'Abaqus top', 'crashproof', 'diff %', 'rms of the difference, % of the top'))
    for name in NAMES:
        if not all(os.path.exists(os.path.join(folder, name + e)) for e in ('.json', '_own.json')):
            continue
        t, A = abaqus(folder, name)
        with open(os.path.join(folder, name + '_own.json')) as f:
            q = json.load(f)
        r = np.array(q['rows'])
        for i, k in enumerate(q['names']):
            if k not in A or not np.abs(A[k]).max() > 1e-9:          # the strip without an offset does not bend
                continue
            a, c = A[k], np.interp(t, r[:, 0], r[:, i + 1])
            if k == 'force':                                   # means over 1/20 of the time
                w = np.ones(10) / 10.
                a, c = np.convolve(a, w, 'same'), np.convolve(c, w, 'same')
            ta, tc = a[np.abs(a).argmax()], c[np.abs(c).argmax()]
            print('%-7s %-11s %12.5g %12.5g %8.2f | %12.5g %12.5g %8.2f | %.2f' % (name, k, a[-1], c[-1], 100. * (c[-1] / a[-1] - 1.) if a[-1] else 0., ta, tc, 100. * (tc / ta - 1.),
                                                                                    100. * np.sqrt(np.mean((a - c) ** 2)) / abs(ta)))


if __name__ == '__main__':
    if sys.argv[1] == 'write':
        for n in NAMES:
            with open(os.path.join(sys.argv[2], n + '.inp'), 'w') as f:
                f.write(deck(n))
    elif sys.argv[1] == 'run':
        dev = sys.argv.pop() if sys.argv[-1] in ('cpu', 'cuda') else 'cpu'
        for n in sys.argv[3:] or NAMES:
            run(sys.argv[2], n, dev)
    else:
        table(sys.argv[2])
