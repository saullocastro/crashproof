r"""Runs the decks of edge_decks.py in crashproof and compares the bodies with Abaqus: ``python edge_compare.py FOLDER [abaqus.json] [CASE ...]``

Per body: mean velocity and displacement at the end, both solvers; per run: the momentum, the largest error of the energy balance and the
penetration of the bodies through each other.
"""
import json
import os
import sys
import tempfile
import warnings

import numpy as np
import torch

torch.set_num_threads(1)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edge_decks as decks  # noqa: E402


def run(text, compiled=False, law=None, **kw):
    r"""Run a deck; returns the solver and the history {body: (t, mean u, mean v)}, energies (t, KE, IE, contact, total)"""
    from crashproof.explicit.from_abaqus import AbaqusWarning, model_from_abaqus
    from crashproof.explicit.solver import CrashSolver
    with tempfile.TemporaryDirectory() as f, warnings.catch_warnings():
        warnings.simplefilter('ignore', AbaqusWarning)
        path = os.path.join(f, 'job.inp')
        with open(path, 'w') as g:
            g.write(text)
        m = model_from_abaqus(path, **kw)
    if law:
        law(m)
    if compiled:
        from crashproof.explicit.fused_contact import fuse_contacts
        from crashproof.explicit.fused_shell import fuse_model
        fuse_model(m)
        fuse_contacts(m)
    s = CrashSolver(m)
    names = [k for k in m.node_groups if k[-2:] in ('_A', '_B', '_C')]
    idx = {k: torch.as_tensor(np.asarray(m.node_groups[k])) for k in names}
    H, E, tn = {k: [] for k in names}, [], 0.
    P0 = (s.mass[:, None] * s.v).sum(0)
    while s.t < m.T * (1 - 1e-12):
        s.step()
        if s.t >= tn:
            tn += m.T / 200
            for k, i in idx.items():
                H[k].append([s.t] + s.u[i].mean(0).tolist() + s.v[i].mean(0).tolist())
            e = s.E
            E.append([s.t, e['ALLKE'], e['ALLIE'], e['ALLCT'], e['ALLKE'] + e['ALLIE'] + e['ALLCT'] - e['ALLWK']])
    s.momentum_error = float(((s.mass[:, None] * s.v).sum(0) - P0).norm() / max(float(P0.norm()), 1e-300))
    return s, {k: np.array(v) for k, v in H.items()}, np.array(E)


def abaqus_end(d, deck):
    r"""{body: (mean U3, mean V3)} at the end of an Abaqus run ``d`` of :func:`read_odb`"""
    out, name = {}, None
    lab = {}
    for ln in deck.splitlines():
        if ln.startswith('*NODE, NSET='):
            name = ln.split('=')[1]
        elif ln.startswith('*'):
            name = None
        elif name:
            lab.setdefault(name, []).append(ln.split(',')[0])
    for b, q in lab.items():
        r = [d[k] for k in d if k.split('.')[-1] in q and 'U3' in d[k]]
        out[b] = tuple(float(np.mean([x[c][-1][1] for x in r])) for c in ('U3', 'V3'))
    return out


def main(folder, ref=None, names=(), compiled=True):
    R = json.load(open(ref)) if ref else {}
    for k, f in decks.cases().items():
        if names and k not in names:
            continue
        text = f()
        (s0, H0, E0), (s1, H1, E1) = run(text, compiled, contact_edges=False), run(text, compiled)
        A = abaqus_end(R[k], text) if k in R else {}
        print('%s: balance of energy %.2g / %.2g of the kinetic energy without / with edges, momentum error %.1g, passages %d, lost %.2g' % (
            k, np.abs(E0[:, 4] / E0[0, 4] - 1).max(), np.abs(E1[:, 4] / E1[0, 4] - 1).max(), s1.momentum_error,
            sum(getattr(c, 'npassed', 0) for c in s1.model.contacts), sum(getattr(c, 'lost', 0.) for c in s1.model.contacts) / E1[0, 4]))
        print('  %-10s %20s %20s %20s' % ('u_z, v_z', 'without edges', 'with edges', 'Abaqus'))
        for b in H0:
            print('  %-10s %9.2f %10.0f %9.2f %10.0f' % (b, H0[b][-1, 3], H0[b][-1, 6], H1[b][-1, 3], H1[b][-1, 6]) +
                  (' %9.2f %10.0f' % A[b.upper()] if A else ''))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None, sys.argv[3:])
