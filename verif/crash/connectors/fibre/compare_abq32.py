r"""Decks of ``abqdecks32.py`` in crashproof (``model_from_abaqus``) against Abaqus/Explicit 2023.

``python compare_abq32.py <deck.inp> <deck_hist.csv>``: internal forces and moments of the nodes of every element (single
elements) or of the end nodes (cantilever, arch) against the reactions RF, RM: largest difference over the history
after 15 % of the time, and at the end, over the largest value of the group (forces, moments); time steps; energies."""
import csv
import os
import re
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4))
warnings.simplefilter('ignore')


def abaqus_history(path):
    r"""``t, {(node, 'F1'): values}, {energy: values}`` of a history file"""
    r = list(csv.reader(open(path)))
    a = np.array(r[1:], float)
    R, E = {}, {}
    for j, c in enumerate(r[0]):
        m = re.search(r'Node [^|]*?\.?(\d+)\|R([FM])(\d)', c)
        if m:
            R[int(m.group(1)), m.group(2) + m.group(3)] = a[:, j]
        elif re.match(r'Assembly[^|]*\|ALL', c):
            E[c.split('|')[1]] = a[:, j]
    return a[:, 0], R, E


def main(deck, hist):
    from crashproof.explicit.from_abaqus import model_from_abaqus, solver_from_abaqus
    t, R, E = abaqus_history(hist)
    m = model_from_abaqus(deck, strict=False)
    for e in m.abaqus.errors() if hasattr(m, 'abaqus') else ():
        print('ERROR', e)
    s = solver_from_abaqus(m)
    node = {l: k for (_, l), k in m.abaqus.input.node_index.items()}
    dt0 = [float(b.stable_dt().min()) for b in m.blocks]
    T, H, W = [], [], []
    while s.t < min(t[-1], m.T) * (1 - 1e-6):
        s.step()
        T.append(s.t)
        H.append(np.c_[s.fint.cpu().numpy(), s.mint.cpu().numpy()])
        W.append([s.E['ALLIE'], s.E['ALLPD'], s.E['ALLKE']])
    T, H, W = np.array(T), np.array(H), np.array(W)
    w = t > 0.15 * t[-1]
    fixed = {n for n, _ in R}
    for b, dt in zip(m.blocks, dt0):
        c = np.asarray(b.conn)
        ends = [l for l, k in node.items() if k in set(c.ravel()) and l in fixed]
        if len(c) > 1:
            ends = [min(ends), max(ends)]
        d, top = [], 0.
        for g in ('F1', 'F2', 'F3'), ('M1', 'M2', 'M3'):
            o = np.array([[R[n, k] for k in g] for n in ends])
            j = [int(k[1]) - 1 + (3 if k[0] == 'M' else 0) for k in g]
            q = np.array([[np.interp(t, T, H[:, node[n], i]) for i in j] for n in ends])
            top = max(np.abs(o).max(), 0.1 * top)                 # moments at least 0.1 mm times the forces
            d += [np.abs(q - o)[:, :, w].max() / top, np.abs(q - o)[:, :, -1].max() / top]
        print('%-14s %-14s dt %.3e  forces %8.1e (end %8.1e)  moments %8.1e (end %8.1e)' % (
            b.abaqus_label, type(b).__name__, dt, *d))
    for k, i in (('ALLIE', 0), ('ALLPD', 1), ('ALLKE', 2)):
        if k in E:
            print(k, 'Abaqus %.5g crashproof %.5g at the end' % (E[k][-1], W[-1, i]))
    print('cycles', len(T))


if __name__ == '__main__':
    main(*sys.argv[1:3])
