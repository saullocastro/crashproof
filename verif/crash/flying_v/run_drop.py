r"""Drop test of a fuselage section with seats, deck of Abaqus/Explicit, in crashproof: the histories of the deck in a ``.json``

    python run_drop.py DECK OUT [--threads N] [--device cpu|cuda] [--until T] [--shell shell4fi|qeph] [--tie-mass 0|1] [--coupling-mass 0|1] [--device-time] [--graph] [--profile N] [--fresh]

``OUT`` is a folder with ``curves.json``, written anew every ``--write`` seconds of the model, ``status.txt``, ``report.json`` of the reader and
two restart files in turn. A run that finds restart files continues from the newer one (``--fresh`` starts again) with another end time if wanted.

``curves.json`` has the names of the deck and of Abaqus, so that ``compare.py`` lays both side by side:

- ``nodes`` {node set of ``*NODE OUTPUT``: {``A3``, ``V3``, ``U3``: {time, value}}}, for sets of one node (seats, their bases, ``TOP_k``, ...);
- ``contact`` {surface: {``CFT1`` to ``CFT3``}}, the contact force on the surface of ``*CONTACT OUTPUT``;
- ``energies`` {``ALLKE``, ...} of the model and ``set_energies`` {element set: {``ALLIE``, ...}}.

Nodes and contact forces are written at the interval of the first history request, energies at that of ``*ENERGY OUTPUT``, in the units of the deck.
``ALLIE`` contains ``ALLAE`` and not ``ALLVD``, as in Abaqus. ``ALLCT`` is the energy of contact with friction: Abaqus splits it in ``ALLFD``,
``-ALLPW`` and ``-ALLCW``. ``ETOTAL = ALLKE + ALLIE + ALLVD + ALLCT - ALLWK``. ``ALLCN`` is the energy of the springs of the seats, a part of ``ALLIE``.

``--device-time`` keeps the time increment on the device, ``--graph`` also replays the increments from CUDA graphs (``--device cuda``). Both are strict: a
model with a part that stays in torch is an error that names it. The host then reads the time only when a history, a file or a status line may be due.
"""
import argparse
import glob
import importlib.util
import json
import os
import sys
import time

import numpy as np

_spec = importlib.util.spec_from_file_location('fuselage_run_drop', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'fuselage_drop', 'run_drop.py'))
_drop = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_drop)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('deck')
    p.add_argument('out')
    p.add_argument('--threads', type=int, default=int(os.environ.get('NP', 0)) or None)
    p.add_argument('--device', default='cpu')
    p.add_argument('--device-time', action='store_true', help='the time increment stays on the device; an error if a part of the model has no compiled version')
    p.add_argument('--graph', action='store_true', help='--device-time with CUDA graphs')
    p.add_argument('--until', type=float, help='end time; the step time of the deck by default')
    p.add_argument('--shell', default='shell4fi', choices=['shell4fi', 'qeph', 'shell4'], help='element for S4')
    p.add_argument('--tie-mass', type=int, default=1, choices=[0, 1], help='the mass that Abaqus adds to the main nodes of ties surface to surface')
    p.add_argument('--coupling-mass', type=int, default=1, choices=[0, 1], help='the mass that Abaqus adds to nodes of several distributing couplings')
    p.add_argument('--fresh', action='store_true', help='do not continue from restart files')
    p.add_argument('--restart-every', type=float, default=1800., help='seconds of clock time between two restart files')
    p.add_argument('--write', type=float, default=1e-3, help='model time between two writings of curves.json')
    p.add_argument('--status', type=int, default=100, help='increments between two status lines')
    p.add_argument('--profile', type=int, help='only this many increments, and a table of the times of the parts')
    a = p.parse_args(argv)
    # what the driver of the other drop test lets the user choose, at its defaults
    rest = _drop.arguments([a.deck, a.out])
    for k, v in vars(rest).items():
        if not hasattr(a, k):
            setattr(a, k, v)
    return a


def add(q, t, v):
    q.setdefault('time', []).append(float('%.8g' % t))
    q.setdefault('value', []).append(float('%.8g' % v))


class Curves:
    """The content of ``curves.json``, sampled from a solver"""

    def __init__(self, solver, deck):
        import torch
        from crashproof.explicit.connector import Connectors
        from crashproof.explicit.from_abaqus import SetEnergies
        info = solver.model.abaqus
        out = info.output
        self.s, self.sets = solver, {}
        wrong = [n for n, i, _ in out['node_history'] if len(i) != 1]
        if wrong:
            raise ValueError('*NODE OUTPUT of sets with several nodes: %s' % ', '.join(wrong))
        self.names = [(n, v) for n, _, vs in out['node_history'] for v in vs]
        bad = sorted({v for _, v in self.names if v[0] not in 'AVU' or v[1:] not in ('1', '2', '3')})
        if bad:
            raise ValueError('*NODE OUTPUT: %s not written' % bad)
        at = {n: int(i[0]) for n, i, _ in out['node_history']}
        self.pick = {k: [(j, at[n], int(v[1]) - 1) for j, (n, v) in enumerate(self.names) if v[0] == k] for k in 'AVU'}
        self.pick = {k: (np.array([q[0] for q in w]), torch.tensor([q[1] for q in w], device=solver.dev), torch.tensor([q[2] for q in w], device=solver.dev))
                     for k, w in self.pick.items() if w}
        self.surfaces = {n: torch.as_tensor(np.asarray(i), device=solver.dev) for n, i in out['contact_history']}
        self.shells = [b for b in solver.model.blocks if getattr(b, 'evd', None) is not None]
        self.springs = [b for b in solver.model.blocks if isinstance(b, Connectors)]
        self.sets = {n: (SetEnergies(solver, els), self._rows(els)) for n, els, _ in out['set_energies']}
        self.d = dict(deck=os.path.basename(deck), energies={}, contact={n: {} for n in self.surfaces}, set_energies={n: {} for n in self.sets},
                      nodes={n: {} for n in at})

    def _rows(self, els):
        """Shell blocks with the elements of a set, and the mask of these elements (None: all)"""
        import torch
        rows = []
        for b in self.shells:
            q = np.isin(np.asarray(b.abaqus_elements), els)
            if q.any():
                rows.append((b, None if q.all() else torch.as_tensor(q, device=self.s.dev)))
        return rows

    def energies(self):
        E = self.s.E
        vd = sum(float(b.evd.sum()) for b in self.shells)                 # the blocks have it in eint
        q = {'ALLKE': E['ALLKE'], 'ALLIE': E['ALLIE'] - vd, 'ALLVD': vd, 'ALLPD': E['ALLPD'], 'ALLAE': E['ALLHG'], 'ALLWK': E['ALLWK'], 'ALLCT': E['ALLCT']}
        q['ALLSE'] = q['ALLIE'] - q['ALLPD'] - q['ALLAE']
        q['ALLCN'] = sum(float(b.eint.sum()) for b in self.springs)
        q['ETOTAL'] = q['ALLKE'] + q['ALLIE'] + vd + q['ALLCT'] - q['ALLWK']
        return q

    def signals(self):
        import torch
        s = self.s
        v = np.zeros(len(self.names))
        x = [{'A': s.a, 'V': s.v, 'U': s.u}[k][i, c] for k, (_, i, c) in self.pick.items()]
        if x:
            v[np.concatenate([w[0] for w in self.pick.values()])] = torch.cat(x).cpu().numpy()          # one copy from the device
        for (n, k), y in zip(self.names, v):
            add(self.d['nodes'][n].setdefault(k, {}), s.t, y)
        for n, i in self.surfaces.items():
            f = s.fcont[i].sum(0).cpu().numpy()
            for c in range(3):
                add(self.d['contact'][n].setdefault('CFT%d' % (c + 1), {}), s.t, f[c])

    def sums(self):
        s = self.s
        for k, v in self.energies().items():
            add(self.d['energies'].setdefault(k, {}), s.t, v)
        for n, (e, rows) in self.sets.items():
            part = lambda name: sum(float((getattr(b, name) if f is None else getattr(b, name)[f]).sum()) for b, f in rows)
            q = {'ALLVD': part('evd'), 'ALLAE': part('ehg'), 'ALLPD': e.ALLPD(s), 'ALLKE': e.ALLKE(s)}
            q['ALLIE'] = e.ALLIE(s) - q['ALLVD']
            q['ALLSE'] = q['ALLIE'] - q['ALLPD'] - q['ALLAE']
            for k, v in q.items():
                add(self.d['set_energies'][n].setdefault(k, {}), s.t, v)

    def write(self, path):
        with open(path + '.new', 'w') as f:
            json.dump(self.d, f, sort_keys=True)
        os.replace(path + '.new', path)


def intervals(deck):
    """Intervals of the history requests: of the nodes, of the energies"""
    q, dt = {}, None
    with open(deck) as f:
        for row in f:
            if row[0] != '*' or row[1] == '*':
                continue
            k = row.upper().replace(' ', '')
            if k.startswith('*OUTPUT,HISTORY') and 'TIMEINTERVAL=' in k:
                dt = float(k.split('TIMEINTERVAL=')[1].split(',')[0])
            elif k.startswith('*OUTPUT'):
                dt = None
            elif dt and k.startswith('*NODEOUTPUT'):
                q.setdefault('nodes', dt)
            elif dt and k.startswith('*ENERGYOUTPUT'):
                q.setdefault('energies', dt)
    return q.get('nodes', 1e-4), q.get('energies', 1e-3)


class Every:
    """Times ``dt, 2 dt, ...``: true once at the first increment that reaches each"""

    def __init__(self, dt, t):
        self.dt, self.n = dt, int(t / dt + 1e-9) + 1

    @property
    def next(self):
        return self.n * self.dt

    def __call__(self, t):
        if t < self.n * self.dt * (1 - 1e-9):
            return False
        self.n = int(t / self.dt + 1e-9) + 1
        return True


def main(argv=None):
    a = arguments(argv)
    os.makedirs(a.out, exist_ok=True)
    import torch
    if a.threads:
        torch.set_num_threads(a.threads)
    from crashproof.explicit.restart import load_restart, save_restart
    t0 = time.time()
    s = _drop.build(a)
    c = Curves(s, a.deck)
    status = open(os.path.join(a.out, 'status.txt'), 'a')

    def say(line):
        print(line, flush=True)
        status.write(line + '\n')
        status.flush()
    say('set-up %.0f s, %d nodes, %s, %d threads, mass %.7g, first increment %.5g' % (
        time.time() - t0, s.nn, s.dev, torch.get_num_threads(), float(s.mass.sum()), s.dt))
    for n, (e, _) in c.sets.items():
        say('    %-14s mass %.6g' % (n, float(e.m.sum())))
    if a.profile:
        clock = _drop.Clock(s)
        t1 = time.perf_counter()
        for _ in range(a.profile):
            s.step()
        say(clock.table(time.perf_counter() - t1, a.profile))
        return 0
    path = os.path.join(a.out, 'curves.json')
    names = [os.path.join(a.out, 'restart_%d.pt' % i) for i in (0, 1)]
    old = sorted((f for f in glob.glob(os.path.join(a.out, 'restart_?.pt')) if f in names), key=os.path.getmtime)
    if old and not a.fresh:
        T = s.model.T
        load_restart(s, old[-1])
        s.model.T = T
        with open(old[-1] + '.json') as f:
            q = json.load(f)
        c.d, E0, turn = q['curves'], q['E0'], 1 - names.index(old[-1])
        say('continues from %s: increment %d, time %.6g' % (os.path.basename(old[-1]), s.inc, s.t))
    else:
        E0, turn = c.energies()['ETOTAL'], 0
        c.signals()
        c.sums()
    at_node, at_energy = (Every(x, s.t) for x in intervals(a.deck))
    at_write = Every(a.write, s.t)

    def restart():
        nonlocal turn
        save_restart(s, names[turn] + '.new')
        with open(names[turn] + '.json.new', 'w') as f:
            json.dump(dict(curves=c.d, E0=E0), f)
        for end in ('.json', ''):
            os.replace(names[turn] + end + '.new', names[turn] + end)
        turn = 1 - turn
    say('  increment         time    step     ALLKE       ALLIE       ALLPD       ALLAE       ALLCT      ETOTAL  change %  ms/inc   to go h')
    t_restart = t_line = time.time()
    inc_line = s.inc
    while s.t < s.model.T * (1 - 1e-12):
        _drop.advance(s, a.status, at_node.next, at_energy.next, at_write.next)
        if at_node(s.t):
            c.signals()
        if at_energy(s.t):
            c.sums()
        if at_write(s.t):
            c.write(path)
        if s.inc % a.status == 0:
            q, now = c.energies(), time.time()
            ms = 1e3 * (now - t_line) / (s.inc - inc_line)
            say('%11d %12.6g %7.3g %11.5g %11.5g %11.5g %11.5g %11.5g %11.5g %8.4f %7.1f %9.2f' % (
                s.inc, s.t, s.dt_prev, *(q[k] for k in ('ALLKE', 'ALLIE', 'ALLPD', 'ALLAE', 'ALLCT', 'ETOTAL')),
                100 * (q['ETOTAL'] - E0) / max(abs(E0), 1e-300), ms, (s.model.T - s.t) / s.dt_prev * ms / 3.6e6))
            t_line, inc_line = now, s.inc
            if not np.isfinite(q['ETOTAL']):
                say('energies are not finite: stopped')
                return 1
            if now - t_restart > a.restart_every:
                restart()
                t_restart = time.time()
    restart()
    c.write(path)
    say('end: increment %d, time %.6g, %.0f s' % (s.inc, s.t, time.time() - t0))
    return 0


if __name__ == '__main__':
    sys.exit(main())
