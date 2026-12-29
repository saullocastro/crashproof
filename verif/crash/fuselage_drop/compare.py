r"""The small decks of ``decks.py`` in crashproof against the stored curves of Abaqus/Explicit 2021

    python compare.py [CASE ...]                  # table; exit status 1 if a case is out of its limit
    python compare.py --store ABQ.json            # abq_small.json from the output of read_odb.py

In the cases with a load, all plates get the impulse of the load over the mass of all. Abaqus does so with ties
node to surface; with ties surface to surface it moves them 3 % (``tie_push``) and 26 % (``tie_chain``) too slowly, and nodes tied
twice 70 %: there the closed form is the reference, not Abaqus.

``abq_small.json`` has 21 points of each curve: energies of the model and of the sets, mean U and V of the corner nodes.
"""
import json
import os
import sys
import tempfile
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(os.path.dirname(os.path.dirname(HERE)))]
import decks  # noqa: E402

REF = os.path.join(HERE, 'abq_small.json')


def store(path):
    r"""Reduce the histories of ``read_odb.py`` to ``abq_small.json``"""
    with open(path) as f:
        full = json.load(f)
    out = {}
    for case, regions in full.items():
        q, nodes = {}, {}
        for r, curves in regions.items():
            for k, v in curves.items():
                v = np.array(v)
                k = k.split()[0]
                if r.startswith('Assembly') or 'PIBATCH' in r:
                    q[k] = v
                elif r.startswith('ElementSet'):
                    q['%s_%s' % (k, r.split('.')[-1])] = v
                elif k in ('U1', 'U3', 'V1', 'V3'):
                    nodes.setdefault((int(r.split('.')[-1]) // 100, k), []).append(v)
        for (n, k), v in nodes.items():
            q['%s_%d' % (k, n)] = np.mean(v, 0)
        out[case] = {k: [[float('%.6g' % x) for x in row] for row in v[np.linspace(0, len(v) - 1, 21).round().astype(int)]]
                     for k, v in sorted(q.items())}
    with open(REF, 'w') as f:
        json.dump(out, f, sort_keys=True)


def run(case, compiled=False, **kw):
    r"""Curves of a case at the times of the reference: ``{name: (time, reference, here)}``, and the solver"""
    from crashproof.explicit.from_abaqus import SetEnergies, model_from_abaqus
    from crashproof.explicit.handover import model_node_ids
    from crashproof.explicit.solver import CrashSolver
    with open(REF) as f:
        ref = {k: np.array(v) for k, v in json.load(f)[case].items()}
    with tempfile.TemporaryDirectory() as d, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_abaqus(decks.write(d, case), **kw)
    if compiled:
        from crashproof.explicit.fused_contact import fuse_contacts
        from crashproof.explicit.fused_shell import fuse_model
        from crashproof.explicit.fused_tied import fuse_ties
        fuse_model(m), fuse_ties(m), fuse_contacts(m)
    s = CrashSolver(m)
    info = m.abaqus
    sets = {n: SetEnergies(s, e) for n, e, _ in info.output['set_energies']}
    corner, ids = {}, model_node_ids(m)
    for n, nodes in m.node_groups.items():
        if n.startswith('C') and len(nodes) == 4:
            corner[int(ids[nodes[0]]) // 100] = torch.as_tensor(np.asarray(nodes))
    t, rows = [], []

    def sample():
        q = {k: s.E[k] for k in ('ALLIE', 'ALLKE', 'ALLWK')}
        q['ETOTAL'] = q['ALLKE'] + q['ALLIE'] + s.E['ALLCT'] - q['ALLWK']
        for n, e in sets.items():
            q['ALLIE_' + n], q['ALLKE_' + n] = e.ALLIE(s), e.ALLKE(s)
        for c, i in corner.items():
            for k, x in (('U', s.u), ('V', s.v)):
                q['%s1_%d' % (k, c)], q['%s3_%d' % (k, c)] = float(x[i, 0].mean()), float(x[i, 2].mean())
        for n, i in info.output['contact_history']:
            q['CFT3'] = float(s.fcont[torch.as_tensor(i), 2].sum())
        t.append(s.t)
        rows.append(q)
    sample()
    while s.t < m.T * (1 - 1e-9):
        s.step()
        sample()
    return {k: (ref[k][:, 0], ref[k][:, 1], np.interp(ref[k][:, 0], t, [r[k] for r in rows])) for k in rows[0] if k in ref}, s


#: what is compared, and the largest difference in parts of the largest value of the reference
LIMITS = {
    'gravity': {'U3_0': 2e-3, 'V3_0': 2e-3, 'U3_1': 0.02, 'ALLWK': 0.02, 'ALLIE_HELD': 0.03},
    'tie_spin': {'ALLKE_LOW': 0.03, 'ALLKE_UP': 0.03, 'V3_2': 5e-3},
    'tie_spin_rot': {'ALLKE_LOW': 0.03, 'V3_2': 5e-3},
    'tie_push_nodes': {'V1_0': 2e-3, 'V1_2': 2e-3, 'U1_0': 2e-3, 'ALLWK': 2e-3},
    'tie_chain_nodes': {'V1_0': 2e-3, 'V1_2': 2e-3, 'V1_4': 2e-3, 'ALLWK': 2e-3},
    'tie_push': {}, 'tie_push_slave': {}, 'tie_chain': {}, 'tie_chain_slave': {}, 'tie_double': {},
    'thick': {'U3_1': 0.05},
}


def momentum(case, name):
    r"""Mean velocity that the impulse of the load gives the plates of ``tie_push*``, ``tie_chain*`` and ``tie_double``, mm/s: force times time of the
    ramp over mass; name: the loaded plate"""
    size = ((80, 60, 2.), (46, 38, 1.)) if case.startswith('tie_push') else ((80, 60, 1.8), (74, 50, 1.5), (46, 38, 1.8))
    F, T = ((5000., 0.002), (1000., 0.001))[not case.startswith('tie_push')]
    return F * {'low': 63, 'up': 42}[name] * (T - 0.00025) / (2.78e-6 * sum(a * b * t for a, b, t in size))


def main(argv):
    if argv[:1] == ['--store']:
        store(argv[1])
        return 0
    bad = 0
    for case in argv or list(LIMITS):
        tied = case.startswith('tie')         # rigid motions of plates: the compiled one-point shell gives the same and is quick
        q, s = run(case, compiled=tied, **(dict(s4='qeph') if tied else {}))
        print('%-13s %d increments, energy balance %.1e of the largest energy' % (case, s.inc, abs(
            s.E['ALLKE'] + s.E['ALLIE'] + s.E['ALLCT'] - s.E['ALLWK'] - (q['ALLKE'][2][0])) / max(s.E['ALLKE'], q['ALLKE'][2].max())))
        for k, (t, a, b) in q.items():
            top = np.abs(a).max()
            if top <= 1e-6 or (k not in LIMITS[case] and 'ALL' not in k):
                continue
            d = np.abs(a - b).max() / top
            lim = LIMITS[case].get(k)
            bad += lim is not None and d > lim
            print('    %-12s end %11.5g Abaqus %11.5g   largest difference %.1e%s' % (k, b[-1], a[-1], d, '' if lim is None else
                                                                                       '  limit %.0e%s' % (lim, '' if d <= lim else '  OUT')))
        if case.startswith(('tie_push', 'tie_chain', 'tie_double')):
            v = momentum(case, 'up' if case.endswith('slave') else 'low')
            here, abq = ([q['V1_%d' % c][i][-1] for c in (0, 2, 4) if 'V1_%d' % c in q] for i in (2, 1))
            bad += abs(here[0] / v - 1) > 2e-3
            print('    impulse over mass %.2f mm/s; here %s, Abaqus %s' % (v, *(' '.join('%.2f' % x for x in y) for y in (here, abq))))
    return int(bad > 0)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
