r"""A drop-test deck of Abaqus/Explicit in crashproof, with the curves of the run in a small ``.json``

    python run_drop.py DECK OUT [--shell shell4fi|qeph|shell4] [--drilling 1] [--viscosity 0] [--tie-mass 1] [--threads N] [--until T] [--device cpu|cuda] [--jumps blend|shift] [--crossing normal|passage] [--edges borders|none|ANGLE] [--exclusion surface|pair] [--audit] [--device-time] [--graph] [--profile N]

``OUT`` is a folder: ``curves.json``, written anew at every field output, ``status.txt``, ``report.json`` of the reader and two restart
files in turn. A run that finds restart files in ``OUT`` continues from the newer one (``--fresh`` starts again); the options that
make the model must then be the same, the end time may be another one.

``curves.json`` has the form of the post-processor of the Abaqus runs, so that one script compares both: ``energies`` {name: {time,
value}} of the model every ``--history`` seconds, ``set_energies`` {set: the same}, ``time`` of the field outputs every ``--fields``
seconds, ``motion`` {set: {all, left, right: {nodes, A, V, U}}}, means over the nodes along z (left: y < 0), ``peeq`` {set: [largest over all
points]}, ``force`` {contact, reaction} of the ground, positive upwards on the falling part. Units are those of the deck.

Names of the energies are those of Abaqus: ``ALLIE`` with the artificial energy ``ALLAE`` (here the hourglass energy) in it, ``ALLVD`` of the bulk viscosity, which is not in ``ALLIE``, ``ALLPW`` the
negative of the energy of the contact springs and dampers, ``ETOTAL = ALLKE + ALLIE - ALLWK - ALLPW``. One value has no counterpart in Abaqus:
``drift`` of the status line, the change of ``ETOTAL`` since the start in percent of ``ALLIE``.

The sets of ``--motion`` and ``--peeq`` are the shell sections of the deck by default, ``--ground`` is the part that is held.

``--device-time`` keeps the time increment on the device, ``--graph`` also replays the increments from CUDA graphs (``--device cuda``). Both are strict: a
model with a part that stays in torch is an error that names it. The host then reads the time only when a history, a file or a status line may be due.
"""
import argparse
import glob
import json
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('deck')
    p.add_argument('out')
    p.add_argument('--shell', default='qeph', choices=['shell4fi', 'qeph', 'shell4'])
    p.add_argument('--drilling', type=float, help='factor of the stiffness of the drilling rotation of all shells (1: as Shell4 for S4R); the value of the reader by default')
    p.add_argument('--viscosity', type=float, help='linear bulk viscosity of all shells, 0: none; that of the deck by default (*BULK VISCOSITY, 0.06)')
    p.add_argument('--tie-mass', type=int, default=0, choices=[0, 1], help='1: the mass that Abaqus adds to the main nodes of ties surface to surface (model_from_abaqus, tie_added_mass)')
    p.add_argument('--threads', type=int, default=int(os.environ.get('NP', 0)) or None)
    p.add_argument('--until', type=float, help='end time; the step time of the deck by default')
    p.add_argument('--device', default='cpu')
    p.add_argument('--device-time', action='store_true', help='the time increment stays on the device; an error if a part of the model has no compiled version')
    p.add_argument('--graph', action='store_true', help='--device-time with CUDA graphs')
    p.add_argument('--host-time', action='store_true', help='the time increment on the host; without this and --device-time the solver chooses')
    p.add_argument('--torch', action='store_true', help='no compiled kernels')
    p.add_argument('--fresh', action='store_true', help='do not continue from restart files')
    p.add_argument('--restart-every', type=float, default=1800., help='seconds of clock time between two restart files')
    p.add_argument('--history', type=float, default=5e-4)
    p.add_argument('--fields', type=float, default=1e-3)
    p.add_argument('--status', type=int, default=100, help='increments between two status lines')
    p.add_argument('--margin', type=float, default=4., help='margin of the contact search, length: a new search when two nodes may have come closer by it')
    p.add_argument('--jumps', default='shift', choices=['blend', 'shift'], help='penetration jumps of the contact: the law that keeps the energy, as the reader, or the default law of Type25')
    p.add_argument('--crossing', default='passage', choices=['normal', 'passage'], help='rule for nodes behind a mid-surface (Type25, crossing)')
    p.add_argument('--edges', default='borders', help='contact edge to edge: borders (free edges of shells, the default of Abaqus 2021), none, or an angle in degrees from which folds take part too')
    p.add_argument('--exclusion', default='surface', choices=['surface', 'pair'], help='segments near a node in the initial configuration that it ignores (Type25, exclusion)')
    p.add_argument('--audit', action='store_true', help='split the energy of the contact by cause and by parts (ContactAudit): audit.json, about 8 % slower')
    p.add_argument('--ground', default='GROUND')
    p.add_argument('--profile', type=int, help='only this many increments, and a table of the times of the parts')
    return p.parse_args(argv)


class Curves:
    """The content of ``curves.json``, sampled from a solver"""

    def __init__(self, solver, ground, deck):
        import torch
        from crashproof.explicit.from_abaqus import SetEnergies
        self.s, self.ground = solver, ground
        info = solver.model.abaqus
        self.sets = {k.split(':')[0]: b for k, b in info.blocks.items()}
        self.energy_sets = {n: SetEnergies(solver, b.abaqus_elements) for n, b in self.sets.items()}
        X, self.nodes = solver.X0, {}
        for n, b in self.sets.items():
            i = torch.as_tensor(np.unique(b.conn), device=solver.dev)
            y = X[i, 1]
            self.nodes[n] = {'all': i, 'left': i[y < -1e-6 * float(y.abs().max())], 'right': i[y > 1e-6 * float(y.abs().max())]}
        self.d = dict(odb=os.path.basename(deck), up='z', left='y-', centre=0., energies={}, set_energies={n: {} for n in self.sets}, time=[],
                      peeq={n: [] for n in self.sets}, force={k: {'time': [], 'value': []} for k in ('contact', 'reaction')}, missing=[],
                      motion={n: {g: dict(A=[], V=[], U=[], nodes=int(len(i))) for g, i in q.items()} for n, q in self.nodes.items()})
        if ground not in self.sets:
            self.d['missing'] = ['force of ' + ground]
            self.d['force'] = {}

    @staticmethod
    def _add(q, t, v):
        q.setdefault('time', []).append(float('%.8g' % t))
        q.setdefault('value', []).append(float('%.8g' % v))

    def energies(self):
        E = self.s.E
        vd = sum(float(b.evd.sum()) for b in self.s.model.blocks if getattr(b, 'evd', None) is not None)     # the blocks have it in eint
        q = {'ALLKE': E['ALLKE'], 'ALLIE': E['ALLIE'] - vd, 'ALLVD': vd, 'ALLPD': E['ALLPD'], 'ALLAE': E['ALLHG'], 'ALLWK': E['ALLWK'], 'ALLPW': -E['ALLCT']}
        q['ALLSE'] = q['ALLIE'] - q['ALLPD'] - q['ALLAE']
        q['ETOTAL'] = q['ALLKE'] + q['ALLIE'] + vd - q['ALLWK'] - q['ALLPW']
        return q

    def history(self):
        s, d = self.s, self.d
        for k, v in self.energies().items():
            self._add(d['energies'].setdefault(k, {}), s.t, v)
        if d['force']:
            self._add(d['force']['contact'], s.t, -float(s.fcont[self.nodes[self.ground]['all'], 2].sum()))

    def fields(self):
        from crashproof.explicit.vtk_out import _plastic_index
        s, d = self.s, self.d
        d['time'].append(float('%.8g' % s.t))
        for n, q in self.nodes.items():
            for g, i in q.items():
                for k, x in (('A', s.a), ('V', s.v), ('U', s.u)):
                    d['motion'][n][g][k].append(float('%.8g' % x[i, 2].mean()) if len(i) else None)
        for n, e in self.energy_sets.items():
            vd = float(self.sets[n].evd.sum())
            for k, v in (('ALLIE', e.ALLIE(s) - vd), ('ALLKE', e.ALLKE(s)), ('ALLPD', e.ALLPD(s)), ('ALLVD', vd)):
                self._add(d['set_energies'][n].setdefault(k, {}), s.t, v)
        for n, b in self.sets.items():
            k = _plastic_index(b.material)
            d['peeq'][n].append(0. if k is None else float('%.6g' % b.sv[..., k].max()))
        if d['force']:
            self._add(d['force']['reaction'], s.t, float(s.rf[self.nodes[self.ground]['all'], 2].sum()))

    def write(self, path):
        with open(path + '.new', 'w') as f:
            json.dump(self.d, f, sort_keys=True)
        os.replace(path + '.new', path)


class Clock:
    """Times of the parts of the increment: wraps the methods that the solver calls"""

    def __init__(self, solver):
        self.t, self.n = {}, {}
        m = solver.model
        for b in m.blocks:
            self.wrap(b, 'forces', 'shells' if hasattr(b, 'conn') and hasattr(b, 'abaqus_label') else 'penalty ties, gravity')
            if hasattr(b, 'forces_dev'):
                self.wrap(b, 'forces_dev', 'shells' if hasattr(b, 'conn') and hasattr(b, 'abaqus_label') else 'penalty ties, gravity')
            for k in ('stable_dt', 'stable_dt_current'):
                if hasattr(b, k):
                    self.wrap(b, k, 'time step')
        for r in m.rigid:
            for k in ('update_velocity', 'update_acceleration', 'reactions'):
                self.wrap(r, k, 'couplings' if 'RBE' in type(r).__name__ else 'ties')
        for c in m.contacts:
            self.wrap(c, 'forces', 'contact, with search')
            for k in ('pre_dev', 'rebuild_dev', 'post_dev'):
                if hasattr(c, k):
                    self.wrap(c, k, 'contact, with search')
            self.wrap(c, '_rebuild', '   search of candidates')
            for k in ('_need_rebuild', '_update_deleted', '_kernels', '_reduce', '_assemble_fused'):
                if hasattr(c, k):
                    self.wrap(c, k, '   ' + k)

    def wrap(self, o, name, key):
        f = getattr(o, name)

        def g(*a, **k):
            t = time.perf_counter()
            try:
                return f(*a, **k)
            finally:
                self.t[key] = self.t.get(key, 0.) + time.perf_counter() - t
                self.n[key] = self.n.get(key, 0) + 1
        setattr(o, name, g)

    def table(self, total, n):
        rest = total - sum(v for k, v in self.t.items() if not k.startswith(' '))
        L = ['%-28s %8.2f ms per increment, %6d calls' % (k, 1e3 * v / n, self.n[k]) for k, v in self.t.items()]
        return '\n'.join(L + ['%-28s %8.2f ms per increment' % ('rest', 1e3 * rest / n), '%-28s %8.2f ms per increment' % ('all', 1e3 * total / n)])


def build(a):
    """Model and solver of the deck"""
    from crashproof.explicit.from_abaqus import AbaqusWarning, model_from_abaqus
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_rigid import fuse_rigid
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.shell_viscosity import set_shell_viscosity
    from crashproof.explicit.solver import CrashSolver
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', AbaqusWarning)
        m = model_from_abaqus(a.deck, s4=a.shell, contact_edges=a.edges != 'none', tie_added_mass=bool(a.tie_mass), coupling_added_mass=bool(getattr(a, 'coupling_mass', 0)))
    if a.edges not in ('borders', 'none'):
        for c in m.contacts:
            if hasattr(c, 'angle'):
                c.angle = float(a.edges)
    m.abaqus.to_json(os.path.join(a.out, 'report.json'))
    if a.drilling is not None:                 # before the kernels are bound
        for b in m.abaqus.blocks.values():
            b.drilling = a.drilling
    if a.viscosity is not None:
        set_shell_viscosity(m, a.viscosity)
    if not a.torch:
        kept = []
        fuse_model(m, report=kept)
        fuse_rigid(m, report=kept)             # rigid bodies, couplings and ties
        fuse_contacts(m, report=kept)
        for q in kept:
            print('stays in torch:', *q[1:])
    device_time = a.device_time or a.graph
    if device_time and getattr(a, 'host_time', False):
        raise SystemExit('--host-time: not with --device-time or --graph')
    if device_time:
        if a.torch or getattr(a, 'audit', False):
            raise SystemExit('--device-time and --graph: not with %s' % ('--torch' if a.torch else '--audit, which reads the contact after every increment'))
        if kept:
            raise SystemExit('--device-time and --graph: %s' % '; '.join('%s stays in torch (%s)' % (q[1], q[2]) for q in kept))
    for c in m.contacts:                       # a search costs 20 increments: only when the nodes have moved
        c.rebuild_every, c.margin_user = 0, a.margin
        c.penetration_jump, c.jump_shift, c.crossing = True, a.jumps == 'shift', a.crossing
        c.exclusion = a.exclusion
    if a.until:
        m.T = a.until
    try:
        return CrashSolver(m, device=a.device, device_time=True if device_time else False if getattr(a, 'host_time', False) else None, cuda_graph=a.graph)
    except ValueError as e:
        if device_time and ('device-time' in str(e)):
            raise SystemExit('--device-time and --graph: %s' % e)
        raise


def advance(s, status, *times):
    """Increments until one of the ``times`` may have been reached or a status line is due: one, or in the device-time mode as many as surely fit before (an
    increment grows less than ``DT_GROWTH`` times in between, as the solver assumes), because every look at the time makes the host wait"""
    n = 1
    if s.device_time:
        from crashproof.explicit.solver import DT_GROWTH
        n = int((min(*times, s.model.T) - s.t) / (DT_GROWTH * s.dt_prev)) - 1 if s.inc else 1
        n = max(1, min(n, status - s.inc % status))
    for _ in range(n):
        s.step()


def audit(s, c):
    """Energy audits of the contacts, with the shell sections as parts (a node of two sections counts for the last one)"""
    from crashproof.explicit.contact_audit import ContactAudit
    part, names = np.zeros(s.nn, int), ['other'] + list(c.sets)
    for i, b in enumerate(c.sets.values()):
        part[np.unique(b.conn)] = i + 1
    return [ContactAudit(q, part, names) for q in s.model.contacts]


def write_audits(out, s, audits):
    """A line of the sums since the start of the audit per field output"""
    if audits:
        with open(os.path.join(out, 'audit.json'), 'a') as f:
            f.write(json.dumps(dict(time=s.t, inc=s.inc, contacts=[q.summary() for q in audits])) + '\n')


def main(argv=None):
    a = arguments(argv)
    os.makedirs(a.out, exist_ok=True)
    import torch
    if a.threads:
        torch.set_num_threads(a.threads)
    from crashproof.explicit.restart import load_restart, save_restart
    t0 = time.time()
    s = build(a)
    c = Curves(s, a.ground, a.deck)
    status = open(os.path.join(a.out, 'status.txt'), 'a')

    def say(line):
        print(line, flush=True)
        status.write(line + '\n')
        status.flush()
    say('set-up %.0f s, %d nodes, %d threads, mass %.6g, first increment %.5g' % (time.time() - t0, s.nn, torch.get_num_threads(), float(s.mass.sum()), s.dt))
    for n, b in c.sets.items():
        say('    %-14s %7d %-14s mass %.6g' % (n, b.ne, type(b).__name__, float(c.energy_sets[n].m.sum())))
    if a.profile:
        clock = Clock(s)
        t1 = time.perf_counter()
        for _ in range(a.profile):
            s.step()
        say(clock.table(time.perf_counter() - t1, a.profile))
        return 0
    path = os.path.join(a.out, 'curves.json')
    names = [os.path.join(a.out, 'restart_%d.pt' % i) for i in (0, 1)]
    audits = audit(s, c) if a.audit else []
    old = sorted((f for f in glob.glob(os.path.join(a.out, 'restart_?.pt')) if f in names), key=os.path.getmtime)
    if old and not a.fresh:
        T = s.model.T
        law = [(q, 'penetration_jump jump_shift crossing'.split(), q) for q in s.model.contacts] + \
            [(p, ['xcap', 'excl_pair'], None) for q in s.model.contacts for p in q.passes]
        law = [(o, {k: getattr(o, k) for k in names}, q) for o, names, q in law]
        load_restart(s, old[-1])
        s.model.T = T
        for o, values, q in law:                # the laws of this run, not those of the file
            changed = any(getattr(o, k) != v for k, v in values.items())
            o.__dict__.update(values)
            if changed and q is not None:
                say('contact law changed at the restart: %s' % values)
            if (changed or a.exclusion == 'pair') and q is not None:
                q.inc_build = -10 ** 9
        for q in s.model.contacts:              # the edges of this run, where they are not those of the file
            angle = float(a.edges) if a.edges not in ('borders', 'none') else None
            if hasattr(q, 'pair_memory') and q.angle != angle:
                say('edges changed at the restart: angle %s -> %s' % (q.angle, angle))
                q.angle = angle
                q._classify(s.X0 + s.u)
                q._contact_nodes()
                q.inc_build = -10 ** 9
        with open(old[-1] + '.json') as f:
            q = json.load(f)
        c.d = q['curves']
        E0, turn = q['E0'], 1 - names.index(old[-1])
        say('continues from %s: increment %d, time %.6g' % (os.path.basename(old[-1]), s.inc, s.t))
    else:
        E0, turn = c.energies()['ETOTAL'], 0
        c.history()
        c.fields()
    next_h = (int(s.t / a.history + 1e-9) + 1) * a.history
    next_f = (int(s.t / a.fields + 1e-9) + 1) * a.fields

    def restart():
        nonlocal turn
        save_restart(s, names[turn] + '.new')
        with open(names[turn] + '.json.new', 'w') as f:
            json.dump(dict(curves=c.d, E0=E0), f)
        for end in ('.json', ''):
            os.replace(names[turn] + end + '.new', names[turn] + end)
        turn = 1 - turn
    say('  increment         time    step     ALLKE       ALLIE       ALLPD       ALLAE       ALLPW      ETOTAL   drift %  ms/inc   to go h')
    t_restart = t_line = time.time()
    inc_line = s.inc
    ok = True
    while s.t < s.model.T * (1 - 1e-12):
        advance(s, a.status, next_h, next_f)
        if s.t >= next_h * (1 - 1e-9):
            c.history()
            next_h += a.history
        if s.t >= next_f * (1 - 1e-9):
            c.fields()
            c.write(path)
            write_audits(a.out, s, audits)
            next_f += a.fields
        if s.inc % a.status == 0:
            q, now = c.energies(), time.time()
            ms = 1e3 * (now - t_line) / (s.inc - inc_line)
            say('%11d %12.6g %7.3g %11.5g %11.5g %11.5g %11.5g %11.5g %11.5g %8.3f %7.1f %9.2f' % (
                s.inc, s.t, s.dt_prev, *(q[k] for k in ('ALLKE', 'ALLIE', 'ALLPD', 'ALLAE', 'ALLPW', 'ETOTAL')),
                100 * (q['ETOTAL'] - E0) / max(q['ALLIE'], 1e-300), ms, (s.model.T - s.t) / s.dt_prev * ms / 3.6e6))
            for e in s.model.contacts:
                if hasattr(e, 'npassed'):
                    say('            edges: %d pairs with force of %d, passages %d, energy %.4g, stored %.4g, damping %.4g, lost %.4g' % (
                        e.npairs, len(e.passes[0].cand[0]), e.npassed, e.energy, e.eelastic, e.edamp, e.lost))
            t_line, inc_line = now, s.inc
            if not np.isfinite(q['ETOTAL']):
                say('energies are not finite: stopped')
                ok = False
                break
            if now - t_restart > a.restart_every:
                restart()
                t_restart = time.time()
    if ok:
        restart()
        c.write(path)
        write_audits(a.out, s, audits)
        for q in audits:
            say(q.report())
        say('end: increment %d, time %.6g, %.0f s' % (s.inc, s.t, time.time() - t0))
    return int(not ok)


if __name__ == '__main__':
    sys.exit(main())
