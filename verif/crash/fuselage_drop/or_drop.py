r"""A drop-test deck of Abaqus/Explicit as a deck of OpenRadioss, from the model as crashproof reads it

    python or_drop.py write DECK.inp OUT [--name DROP] [--shell 12|24] [--spot 5|1] [--istf 4|0] [--parts A,B] [--no-contact] [--no-ties] [--until T] [--history DT] [--factor F] [--plastic DT]
    python or_drop.py engine OUT --run N --until T                  # engine file of a run that continues the run N - 1
    python or_drop.py curves OUT [--json FILE] [--every DT]                     # curves of all runs from the csv files of th_to_csv, as json

``write`` makes ``NAME_0000.rad`` and ``NAME_0001.rad`` with the same nodes, shells, masses and loads as the solver of crashproof has. What the two codes do not share
(all keywords as in the Radioss Reference Guide, Altair, release 2025):

- *Shells*: ``Ishell = 12`` (four points in the plane, no hourglass control) stands beside :class:`~crashproof.explicit.shell4fi.Shell4FI`, ``Ishell = 24`` (one point, physical stabilisation)
  beside :class:`~crashproof.explicit.shell4.ShellQEPH`. Five points through the thickness, thickness change and iterative plasticity (``Ithick = 1``, ``Iplas = 1``), drill stiffness ``Idrill = 1``.
- *Bulk viscosity*: shells of Radioss have none; their own numerical damping ``dn`` stays at its default.
- *Ties* node to surface: a node follows the closest main segment, not an average of the main surface, and its rotation too (``Spotflag = 5``), although the deck says ``NO ROTATION``.
  ``Spotflag = 4`` transmits no rotations, but it is not compatible with the nodal time step that the engine takes with these interfaces: in the release of 2026-06-15 the
  mass of the model then grows with every increment. Chains of ties and nodes tied twice are
  dissolved (:func:`tie_kinds`); ``model.json`` counts the nodes left out.
- *Contact*: one ``/INTER/TYPE25`` of all shells with themselves, with the free borders edge to edge (``Iedge = 1``), and the gap from the thickness
  (``Igap = 1``). General contact takes thick shells thinner than they are; they get this thickness as the contact thickness of their ``/PART``. The damping is the default of the
  interface, the stiffness the smaller one of the two sides (``Istf = 4``). By default it is ``E t`` of the main side alone: the ground, 50 mm of steel, against the edge of a strut
  of 1.8 mm needs a step of 1.6e-7 s, and the whole drop kept this step from 84 ms on. ``--istf 0`` is this default.
- *Ground*: shells with all nodes held (``/BCS``).
"""
import argparse
import csv
import glob
import json
import os
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def f20(*x):
    return ''.join('%20s' % ('%.13g' % v) for v in x)


def i10(*i):
    return ''.join('%10d' % v for v in i)


def table(rows, fmt):
    """Lines of an array of numbers"""
    rows = np.asarray(rows)
    return [fmt % tuple(r) for r in rows.tolist()]


def group(gid, nodes):
    nodes = [int(n) for n in nodes]
    return ['/GRNOD/NODE/%d' % gid, 'nodes %d' % gid] + [i10(*nodes[k:k + 10]) for k in range(0, len(nodes), 10)]


def tie_kinds(ties, spot):
    r"""Ties ``[(name, secondary, segments)]`` without chains, ``[(name, Spotflag, secondary, segments)]``, and ``{name: nodes left out}``

    The starter refuses kinematic ties for a node that is a main node of another tie or tied twice. The penalty tie meant for these (``Spotflag = 25``) loses energy: 20 % of the
    internal energy in one frame bay, with 118 such nodes, and the whole drop became unstable at 20 ms. So there is none:

    * a node tied twice keeps the tie whose main nodes hang the least on others, else the first: a floor beam on a frame that is itself tied to the clip goes to the clip;
    * a node that still carries others is left free itself; its neighbours keep their tie."""
    top = 1 + max(max(int(np.max(s)), int(np.max(g))) for _, s, g in ties)
    held = np.zeros(top, bool)
    for _, s, _ in ties:
        held[s] = True
    best, owner = np.full(top, 99), np.full(top, -1)
    for k, (_, s, g) in enumerate(ties):
        n = held[g].sum(1)
        q = n < best[s]
        best[s[q]], owner[s[q]] = n[q], k
    main = np.zeros(top, bool)
    for k, (_, s, g) in enumerate(ties):
        main[g[owner[s] == k]] = True
    out, left = [], {}
    for k, (name, s, g) in enumerate(ties):
        q = (owner[s] == k) & ~main[s]
        if q.any():
            out.append((name, spot, s[q], g[q]))
        if not q.all():
            left[name] = int((~q).sum())
    return out, left


def starter(a, m):
    """Lines of the starter file, and a summary of the model"""
    info, X = m.abaqus, np.asarray(m.X0)
    blocks = {k.split(':')[0]: b for k, b in info.blocks.items()}
    if a.parts:
        blocks = {k: blocks[k.upper()] for k in a.parts.split(',')}
    used = np.unique(np.concatenate([b.conn.ravel() for b in blocks.values()]))
    ground = np.unique(blocks[a.ground].conn) if a.ground in blocks else np.zeros(0, int)
    falling = np.setdiff1d(used, ground)
    mats = {}
    for b in blocks.values():
        mats.setdefault(b.material.abaqus_name, (len(mats) + 1, b.material))
    L = ['#RADIOSS STARTER', '/BEGIN', a.name, i10(2025, 0)] + 2 * [''.join('%20s' % u for u in ('kg', 'mm', 's'))] + ['/TITLE', a.name]
    for name, (k, q) in mats.items():
        if getattr(q, 'h', None) is None:
            L += ['/MAT/LAW1/%d' % k, name, f20(q.rho), f20(q.E, q.nu)]
        else:
            h = q.h
            L += ['/MAT/PLAS_JOHNS/%d' % k, name, f20(q.rho), f20(q.E, q.nu) + i10(0, 0) + f20(0.), f20(h.a, h.b, h.n, 0., 0.), f20(0., 0.) + i10(0, 0) + f20(0., 0.), f20(0., 0., 0., 0.)]
    thin = {}                                                   # general contact takes thick shells thinner than they are: the thickness for the contact only
    for c in m.contacts:
        q = getattr(c, 'surf1', None)
        if q is not None:
            where = {tuple(e): t for e, t in zip(np.asarray(q.segs_np).tolist(), np.asarray(q.thick_np).tolist())}
            for name, b in blocks.items():
                t = np.array([where[tuple(e)] for e in b.conn.tolist() if tuple(e) in where])
                if len(t) and t.min() < 0.999 * float(np.max(b.t0)):
                    thin[name] = float(np.median(t))
    L += ['/NODE'] + ['%10d%20.12g%20.12g%20.12g' % (n + 1, x, y, z) for n, (x, y, z) in zip(used.tolist(), X[used].tolist())]
    parts, first = {}, 1
    for k, (name, b) in enumerate(blocks.items(), 1):
        t = float(np.unique(np.asarray(b.t0))[0])
        L += ['/PROP/SHELL/%d' % k, name, i10(a.shell, 0, 0, 1), f20(0., 0., 0., 0., 0.), i10(0 if getattr(b.material, 'h', None) is None else 5) + ' ' * 10 + f20(t, 0.) + ' ' * 10 + i10(1, 1, 0)]
        L += ['/PART/%d' % k, name, i10(k, mats[b.material.abaqus_name][0], 0) + f20(thin.get(name, 0.))]
        L += ['/SHELL/%d' % k] + ['%10d%10d%10d%10d%10d' % (first + j, *c) for j, c in enumerate((b.conn + 1).tolist())]
        first += len(b.conn)
        parts[name] = k
    L += group(1, falling + 1)
    if len(ground):
        L += group(2, ground + 1) + ['/BCS/1', 'ground', '   111 111' + i10(0, 2)]
    v = np.unique(np.asarray(m.v0)[falling], axis=0)
    if len(v) != 1:
        raise ValueError('more than one start velocity')
    L += ['/INIVEL/TRA/1', 'start', f20(*v[0]) + i10(1, 0), f20(0.) + i10(0)]
    L += ['/GRAV/1', 'gravity', i10(0) + '%10s' % 'Z' + i10(0, 0, 1) + ' ' * 10 + f20(1., -a.gravity)]
    ties = [] if a.no_ties else [(n, np.asarray(q['secondary']), np.asarray(q['main'])) for n, q in info.ties.items()]
    keep = np.isin(np.arange(len(X)), used)
    ties = [(n, s[q], g[q]) for n, s, g in ties for q in [keep[s] & keep[g].all(1)] if q.any()]
    kinds, left = tie_kinds(ties, a.spot) if ties else ([], {})
    summary = dict(parts=parts, contact_thickness=thin, ties=[], tied_nodes_left_out=left)
    for k, (name, spot, s, g) in enumerate(kinds, 10):
        L += group(k, np.sort(s) + 1)
        L += ['/SURF/SEG/%d' % k, name] + [i10(j, *c) for j, c in enumerate((np.unique(g, axis=0) + 1).tolist(), 1)]
        reach = 1.05 * max(np.linalg.norm(X[s] - X[g].mean(1), axis=1).max(), 1.)            # the closest segment is known to exist: only a bound of the search
        L += ['/INTER/TYPE2/%d' % k, name, i10(k, k, 1, spot, 0, 2, 0, 0) + f20(reach)]
        summary['ties'].append(dict(name=name, spotflag=spot, nodes=len(s)))
    if not a.no_contact:
        L += ['/SURF/PART/1', 'all shells'] + [i10(*list(parts.values())[k:k + 10]) for k in range(0, len(parts), 10)]
        L += ['/INTER/TYPE25/1', 'general contact', i10(1, 0, a.istf, 0, 1, 0, 0, 0, 1, 0), i10(0) + ' ' * 10 + f20(0., 0., 0., 0.), f20(0., 0.) + i10(0, 0) + f20(0., 0.), f20(0.) * 5, i10(0) + ' ' * 10 + i10(0, 0) + f20(0.), i10(0, 0) + f20(0.) + i10(0, 0) + f20(0.) + i10(0)]
        L += ['/TH/INTER/1', 'contact', '%-10s' * 6 % ('FNX', 'FNY', 'FNZ', 'CE_ELAST', 'CE_FRIC', 'CE_DAMP'), i10(1)]
    L += ['/TH/PART/1', 'parts', '%-10s' * 9 % ('IE', 'KE', 'ZMOM', 'MASS', 'HE', 'PW', 'ZCG', 'VZ', 'RKE')] + [i10(k) for k in parts.values()]
    return L + ['/END'], summary


def engine(name, run, until, history, factor=0.9, every=0, plastic=0., parith=None, monitor=False):
    r"""Lines of an engine file: run number ``run`` up to the time ``until``, element time step with ``factor``, restart files every ``every`` increments"""
    L = ['/RUN/%s/%d' % (name, run), f20(until), '/VERS/2025', '/TFILE/4', f20(history), '/DT', f20(factor, 0.), '/PRINT/-100']
    if every:
        L += ['/RFILE', i10(every)]
    if plastic:
        L += ['/ANIM/DT', f20(0., plastic), '/ANIM/ELEM/ENER', '/ANIM/ELEM/EPSP']
    if parith:
        L += ['/PARITH/%s' % parith]
    if monitor:
        L += ['/MON/ON']
    return L + ['/END']


def write_lines(path, lines):
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def write(a):
    from crashproof.explicit.from_abaqus import AbaqusWarning, model_from_abaqus
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', AbaqusWarning)
        m = model_from_abaqus(a.deck, s4='shell4fi' if a.shell == 12 else 'qeph')
    os.makedirs(a.out, exist_ok=True)
    lines, summary = starter(a, m)
    write_lines(os.path.join(a.out, a.name + '_0000.rad'), lines)
    write_lines(os.path.join(a.out, a.name + '_0001.rad'), engine(a.name, 1, a.until or m.T, a.history, a.factor, a.restart_every, a.plastic, a.parith, a.monitor))
    write_lines(os.path.join(a.out, 'model.json'), [json.dumps(dict(summary, name=a.name, shell=a.shell, factor=a.factor), indent=1)])
    print(json.dumps(summary))


def read_curves(out, name):
    """Curves of all runs in the folder ``out``: {column: values}"""
    files, head, rows = sorted(glob.glob(os.path.join(out, name + 'T[0-9][0-9].csv'))), None, []
    for fn in files:
        with open(fn) as f:
            r = [q for q in csv.reader(f) if q]
        head = [h.strip().strip('"') for h in r[0] if h.strip() and '(null)' not in h]
        q = np.array([[float(x) for x in row[:len(head)]] for row in r[1:]])
        if rows:
            rows = [p[p[:, 0] < q[0, 0]] for p in rows]
        rows.append(q)
    return head, np.concatenate(rows)


def curves(a):
    r"""Curves in a small json file: names ``energy X`` (model) and ``PART X``; columns that stay zero, momenta and rows closer than ``--every`` are left out"""
    with open(os.path.join(a.out, 'model.json')) as f:
        model = json.load(f)
    head, q = read_curves(a.out, model['name'])
    keep, last = [], -1.
    for i, t in enumerate(q[:, 0]):
        if t >= last + a.every * (1 - 1e-6) or i == len(q) - 1:
            keep.append(i)
            last = t
    contact = iter(('FNX', 'FNY', 'FNZ', 'CE_ELAST', 'CE_FRIC', 'CE_DAMP'))
    d = {}
    for k, h in enumerate(head):
        part = h.split()[0]
        name = 'time' if k == 0 else '%s %s' % (part, h.split()[-1]) if part in model['parts'] else 'contact ' + next(contact) if part == 'contact' else 'energy ' + h
        if 'MOM' not in name and 'MASS' not in name.split()[-1] and np.abs(q[:, k]).max() > 0:
            d[name] = [float('%.6g' % v) for v in q[keep, k]]
    with open(a.json or os.path.join(a.out, 'curves.json'), 'w') as f:
        json.dump(dict(program='OpenRadioss, release 2026-06-15', note=a.note, units='mm, kg, s: energies in microjoule, forces as impulses in mN s', model=model, curves=d), f)
        f.write('\n')
    print(len(keep), 'times to', q[-1, 0], 'of', len(d), 'curves')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='what', required=True)
    w, e, c = sub.add_parser('write'), sub.add_parser('engine'), sub.add_parser('curves')
    w.add_argument('deck')
    for q in (w, e, c):
        q.add_argument('out')
    for q in (w, e):
        q.add_argument('--until', type=float)
        q.add_argument('--history', type=float, default=5e-4)
        q.add_argument('--factor', type=float, default=0.9)
        q.add_argument('--restart-every', type=int, default=0)
        q.add_argument('--plastic', type=float, default=0.)
        q.add_argument('--parith')
        q.add_argument('--monitor', action='store_true')
    w.add_argument('--name', default='DROP')
    w.add_argument('--shell', type=int, default=12, choices=[12, 24])
    w.add_argument('--spot', type=int, default=5, choices=[1, 4, 5])
    w.add_argument('--istf', type=int, default=4, help='stiffness rule of the contact, 0: default of the program')
    w.add_argument('--parts')
    w.add_argument('--ground', default='GROUND')
    w.add_argument('--gravity', type=float, default=9810.)
    w.add_argument('--no-contact', action='store_true')
    w.add_argument('--no-ties', action='store_true')
    e.add_argument('--run', type=int, required=True)
    c.add_argument('--json')
    c.add_argument('--every', type=float, default=1e-3, help='least distance of two rows, s')
    c.add_argument('--note', default='', help='precision and processors, for the file')
    a = p.parse_args(argv)
    if a.what == 'write':
        write(a)
    elif a.what == 'engine':
        with open(os.path.join(a.out, 'model.json')) as f:
            name = json.load(f)['name']
        write_lines(os.path.join(a.out, '%s_%04d.rad' % (name, a.run)), engine(name, a.run, a.until, a.history, a.factor, a.restart_every, a.plastic, a.parith, a.monitor))
    else:
        curves(a)


if __name__ == '__main__':
    main()
