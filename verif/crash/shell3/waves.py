r"""Bending waves and increment of sheets of S3R: Abaqus/Explicit against the Shell3 of the reader, with its rotary inertia and with that of Abaqus

The second one (``observed_law`` of ``../shell_s4/triangle.py``) is not an option of Shell3, it is set here only: see the notes of the class.

Free strips of right triangles get a transverse velocity `V\cos^2` over four cells in the middle, and the wave runs to the ends. All strips are in one job,
and crashproof takes the increments that Abaqus has (``DT``), so that only the elements differ. Units mm, kg, s. Usage::

    python waves.py write FOLDER                       # waves.inp
    abaqus job=waves double=both interactive           # in the folder
    abaqus python ../connectors/two_node/read_odb.py waves
    python waves.py compare FOLDER
"""
import json
import os
import sys

import numpy as np

T, V, NX, NY = 4e-4, 1000., 40, 2
#: cell along and across the strip, thickness, shear of the cells (x over y), random shift of the nodes over the smaller side
SCENES = dict(square=(10., 10., 1.), square_thick=(10., 10., 5.), across=(4., 12., 1.), across_thick=(4., 12., 3.), along=(12., 4., 1.), along_thick=(12., 4., 3.), fine=(3., 3., 3.),
              thin=(10., 10., .3), middle=(10., 10., 2.5), across_thin=(4., 12., .3), equal=(10., 8.66, 1., .5), flat=(12., 4., 1., -1.25), flat_across=(5., 12., 1., -.7), free=(8., 10., 1., 0., .2),
              free_thick=(8., 10., 3., 0., .2))
AT = (0, 3, 6, 10)


def deck(names=tuple(SCENES)):
    r"""Text of the input and {scene: (labels of the output nodes, labels of two elements in the middle)}"""
    N, E, S, I, O, look, n0, e0 = [], [], [], [], [], {}, 0, 0
    for q, s in enumerate(names):
        a, b, t, g, r = (SCENES[s] + (0., 0.))[:5]
        rng = np.random.RandomState(q)
        nid = lambda i, j: n0 + 1 + i * (NY + 1) + j
        E += ['*ELEMENT, TYPE=S3R, ELSET=P%d' % q]
        for i in range(NX + 1):
            for j in range(NY + 1):
                dx, dy = r * min(a, b) * rng.uniform(-1., 1., 2)
                N.append('%d, %.10g, %.10g, 0.' % (nid(i, j), i * a + g * b * j + dx, j * b + 60. * q + dy))
                if abs(i - NX // 2) < 2:
                    I.append('%d, 3, %.12g' % (nid(i, j), V * np.cos(np.pi * (i - NX // 2) / 4.) ** 2))
        for i in range(NX):
            for j in range(NY):
                c = nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)
                E += ['%d, %d, %d, %d' % (e0 + 1, c[0], c[1], c[2]), '%d, %d, %d, %d' % (e0 + 2, c[0], c[2], c[3])]
                e0 += 2
        S += ['*SHELL SECTION, ELSET=P%d, MATERIAL=steel' % q, '%g, 5' % t]
        look[s] = [nid(NX // 2 + k, 1) for k in AT], [e0 - NX * NY + 1, e0 - NX * NY + 2]
        O += ['*NODE OUTPUT, NSET=N%d' % q, 'U3', '*ELEMENT OUTPUT, ELSET=E%d' % q, 'EDT']
        S += ['*NSET, NSET=N%d' % q, ', '.join(map(str, look[s][0])), '*ELSET, ELSET=E%d' % q, ', '.join(map(str, look[s][1]))]
        n0 += (NX + 1) * (NY + 1)
    return '\n'.join(['*HEADING', 'waves in S3R', '*NODE'] + N + E + S + ['*MATERIAL, NAME=steel', '*DENSITY', '7.8e-6', '*ELASTIC', '210000000, 0.3', '*INITIAL CONDITIONS, TYPE=VELOCITY'] + I
                     + ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', %g' % T, '*OUTPUT, HISTORY, FREQUENCY=1', '*ENERGY OUTPUT', 'ALLKE'] + O + ['*END STEP', '']), look


def scaled(b):
    r"""``masses`` of the Shell3 ``b`` with the rotary inertia of Abaqus"""
    import torch

    def masses(scale):
        m, I = type(b).masses(b, scale)
        x, t = b.X0[b.c], b.thk
        L2 = torch.stack([((x[:, i] - x[:, i - 1]) ** 2).sum(1) for i in range(3)], 1).min(1).values
        g = b.A0 / 12. + t * t / 12. * (16. + (.75 * L2 / (t * t)) ** 4) ** .25
        q = (b.material.rho * t * b.A0 * scale * g / 3.)[:, None].expand(-1, 3)
        return m, torch.zeros_like(I).index_add_(0, b.c.flatten(), q.flatten())
    return masses


def crash(text, look, folder, rotary, times=None):
    r"""``(t, {scene: displacements of the output nodes}, {scene: increments of the two elements})``"""
    import warnings
    warnings.simplefilter('ignore')
    import torch
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.solver import CrashSolver
    path = os.path.join(folder, 'ours.inp')
    with open(path, 'w') as h:
        h.write(text)
    m = model_from_abaqus(path)
    if rotary == 'scaled':
        for b in m.blocks:
            b.masses = scaled(b)
    s = CrashSolver(m)
    dt = [b.stable_dt() for b in m.blocks]                                  # one block per thickness
    X = s.X0
    lab = {int(x[1]): i for i, x in enumerate(m.abaqus.input.node_ids)}
    D = {}
    for name, (n, _) in look.items():
        i = lab[n[0]]
        D[name] = max(float(d[(b.c == i).any(1)].min()) for b, d in zip(m.blocks, dt) if (b.c == i).any())
    ix = torch.tensor([lab[q] for n, _ in look.values() for q in n])
    R, k = [(0., np.zeros(len(ix)))], 0
    while s.t < T * (1. - 1e-9) if times is None else k < len(times) - 1:
        s.step() if times is None else s.step(float(times[k + 1] - times[k]))
        k += 1
        R.append((s.t, s.u[ix, 2].numpy().copy()))
    t, u = (np.array(q) for q in zip(*R))
    return t, {n: u[:, len(AT) * i:len(AT) * (i + 1)] for i, n in enumerate(look)}, D


def main():
    text, look = deck()
    f = sys.argv[2]
    if sys.argv[1] == 'write':
        with open(os.path.join(f, 'waves.inp'), 'w') as h:
            h.write(text)
        return
    with open(os.path.join(f, 'waves.json')) as h:
        d = json.load(h)
    H = {int(q.split('|')[0].split('.')[-1].split()[0]): np.array(v) for q, v in d.items() if q.endswith('|U3')}
    edt = {int(q.split('|')[0].split('.')[1].split()[0]): v for q, v in d.items() if q.endswith('|EDT')}
    times = H[look['square'][0][0]][:, 0]
    runs = {r: crash(text, look, f, r, times) for r in ('area', 'scaled')}
    print('%d increments of Abaqus, mean %.4g' % (len(times) - 1, times[-1] / (len(times) - 1)))
    print('scene, EDT, element increment of crashproof, rms error of the displacement over the peak at the cells %s (area | scaled)' % (AT,))
    for n in look:
        A = np.stack([H[q][:, 1] for q in look[n][0]], 1)
        e = [np.sqrt(((runs[r][1][n] - A) ** 2).mean(0)) / np.abs(A).max() for r in runs]
        print('%-13s %.4g  %.4g  ' % (n, min(edt[q][1][1] for q in look[n][1]), runs['area'][2][n]), e[0].round(4), '|', e[1].round(4))


if __name__ == '__main__':
    main()
