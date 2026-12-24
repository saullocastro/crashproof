r"""Deck of ``abqdecks.py`` in crashproof (``model_from_abaqus``) against Abaqus/Explicit 2023.

``python compare_abq.py <plas.inp> <plas_hist.csv>``: tip reactions of the single elements (largest
difference over the history after the yield transition, over the largest value), root section forces and
energies of the cantilever."""
import csv
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, *['..'] * 4)]
warnings.simplefilter('ignore')
from crashproof.explicit.from_abaqus import model_from_abaqus, solver_from_abaqus  # noqa: E402

m = model_from_abaqus(sys.argv[1], strict=False)
for e in m.abaqus.errors() if hasattr(m, 'abaqus') else ():
    print('ERROR', e)
inp = m.abaqus.input
s = solver_from_abaqus(m)
r = list(csv.reader(open(sys.argv[2])))
h, a = r[0], np.array(r[1:], float)
t = a[:, 0]
col = {}
for i, c in enumerate(h[1:], 1):
    w = c.split('|')
    col[w[0].split('.')[-1].split()[0] if 'Node' in w[0] or 'Element' in w[0] else 'A', w[0], w[1]] = a[:, i]
names = sorted(set(k[1] for k in col))
if '-n' in sys.argv:
    print(names[:4], names[-4:], sorted(set(k[2] for k in col)))
get = lambda reg, v: next((x for k, x in col.items() if k[2].strip() == v and k[1].replace(' ', '').endswith(reg)), None)
node = {l: k for (i, l), k in inp.node_index.items()}
blk = {}
for b in m.blocks:
    for r_, e in enumerate(b.elem_id):
        blk[int(e)] = (b, r_)
ne = max(e for e in blk if e < 100)
T, R, C = [], [], []
tip = [node[2 * e] for e in range(1, ne + 1)]
b0 = blk[101][0]
while s.t < min(t[-1], m.T) * (1 - 1e-6):
    s.step()
    T.append(s.t)
    R.append(np.c_[s.fint[tip].cpu().numpy(), s.mint[tip].cpu().numpy()])
    C.append(np.r_[b0.F[0].cpu().numpy(), b0.M[0].cpu().numpy(), s.fint[node[1011]].cpu().numpy()[2],
                   float(sum(b.eint.sum() for b in m.blocks)), float(s.kinetic_energy()) if hasattr(s, 'kinetic_energy') else 0.])
T, R, C = np.array(T), np.array(R), np.array(C)
print('cycles', len(T))
f = lambda v: ' '.join('%9.4g' % x for x in v)
for e in range(1, ne + 1):
    o = np.stack([get('%d' % (2 * e), 'RF%d' % k) if False else next(
        x for k2, x in col.items() if k2[2] == 'R%s%d' % ('F' if k < 4 else 'M', k if k < 4 else k - 3)
        and k2[1].split('.')[-1] == str(2 * e)) if (blk[e][0].__class__.__name__ != 'Truss' or k < 4) else 0. * t for k in range(1, 7)], 1)
    c = np.stack([np.interp(t, T, R[:, e - 1, k]) for k in range(6)], 1)
    w = t > 0.15 * t[-1]
    d = [np.abs((c - o)[w][:, g]).max() / max(np.abs(o[:, g]).max(), 1e-3) for g in ((0, 1, 2), (3, 4, 5))]
    print('%2d %-22s %8.1e %8.1e' % (e, blk[e][0].abaqus_label, *d), '| Abq', f(o[-1]), '\n' + ' ' * 43 + '| cp ', f(c[-1]))
q = {k2[2]: x for k2, x in col.items() if k2[1].startswith('Element') and k2[1].split('.')[1].split()[0] == '101'}
for k in range(0, len(t), 10):
    c = [np.interp(t[k], T, C[:, i]) for i in range(8)]
    print('%.2e' % t[k], 'Abq', f([q[v][k] for v in ('SF1', 'SF3', 'SF2', 'SM3', 'SM1', 'SM2')]), 'ALLIE %.4g' % next(
        x for k2, x in col.items() if k2[2] == 'ALLIE')[k], '| cp', f(c[:6]), 'E %.4g' % c[7])
