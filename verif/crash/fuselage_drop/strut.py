r"""One strut of the fuselage drop test with its neighbours, cut out of the deck, in crashproof and Abaqus/Explicit

The strut of a frame, its floor beam from the inner long beam on, and the frame, clips, stiffeners and skin near its two ends, with their ties. Nodes on the
cuts are prescribed: those of the upper part stay, those around the foot of the strut move along the strut with 5 m/s after a smooth start. With ``model=bay``
it is one frame with the skin, stringers, long beams and heavy plates 200 mm to both sides, the half y > 0 below z = -400, which falls on the ground: symmetry at
y = 0 and at the cuts across x, no turn at the upper cut. The deck of the fuselage is not in the repository; this script needs it.

Usage::

    python strut.py deck FUSELAGE.inp DECK.inp [--set NAME=VALUE ...] [--seed K]
    python strut.py run DECK.inp OUT.json [--set NAME=VALUE ...] [--threads N]     # crashproof, with the options of run_drop.py
    python strut.py show A.json [B.json ...]                                       # energies side by side; files of ``run`` or of read_odb.py
    python strut.py store FOLDER                                                   # strut.json for the page from FOLDER/NAME_PROGRAM.json, NAME of CASES, PROGRAM of PROGRAMS

``run --set tie-mass=1`` gives the main nodes of ties surface to surface the mass that Abaqus/Explicit adds to them (``model_from_abaqus(tie_added_mass=True)``). ``probe=9140`` measures that mass: no contact,
elastic, all nodes that are not tied go from rest to 9.14 m/s together, and the sum of the energies falls by the kinetic energy that ``ALLKE`` does not have.

Notes
-----
``strut.json``: ``runs`` {case: {program: {start: time in ms at which the strut has taken 50 J of plastic work, plastic: that of the whole model at the end, plastic_26: at 26 ms, clips_10: that of the clips at 10 ms, strut: that of the strut at the
end, J}}}; ``mass`` {ties: [energy of the added mass in Abaqus, by the rule of crashproof], J at 9.14 m/s}; ``peak`` {slow (1 m/s), fast (5 m/s): [largest force along the strut in Abaqus, in
crashproof], kN}; ``whole``: the added mass of the fuselage by that rule and its energy, the clips (kg), and ``ALLCW`` of the two runs of Abaqus at the end, and ``early``: by how many ms the struts of
crashproof reach 500 and 1500 J of plastic work earlier in the drop (means of the pairs, outputs every 5 ms); ``constraint``: ``ALLCW`` of the probe with TIE4 and TIE5.
"""
import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(os.path.dirname(os.path.dirname(HERE)))]

PARTS = ('skin', 'stiffeners', 'clips', 'frames', 'floor_beams', 'struts', 'long_beams', 'dummies')
FRAME = 2
#: middle of the lower end of the strut and its direction upwards, (y, z)
FOOT, UP = np.array([1099., -1172.]), np.array([-0.4828, 0.8757])
DEFAULT = dict(speed='5000', until='0.012', reach='170', upper='-820', ties='deck', contact='all', long='0', material='', element='S4', points='5', poisson='', only='', history='1e-4',
               viscosity='0.06', mass='', ramp='3e-4', imperfection='0', scale='1', every='0', model='strut', width='200', drop='9140', gap='1', top='-400', probe='0')


def read(path):
    r"""Nodes, elements, element sets, thicknesses of the sections, ties and the rest of a deck as ``f28_ours_job.inp`` (sets by label, no parts)"""
    nodes, elements, sets, thick, ties, surfaces, mode = {}, {}, {}, {}, [], {}, None
    with open(path) as f:
        for line in f:
            if line.startswith('**'):
                continue
            if line.startswith('*'):
                k = [x.strip() for x in line[1:].split(',')]
                kw, mode = k[0].upper(), None
                o = {a.split('=')[0].strip().upper(): a.split('=')[1].strip().strip('"') for a in k[1:] if '=' in a}
                if kw in ('NODE', 'ELEMENT'):
                    mode = kw
                elif kw == 'ELSET':
                    mode, cur, run = kw, sets.setdefault(o['ELSET'], []), 'GENERATE' in line.upper()
                elif kw == 'SHELL SECTION':
                    mode, cur = kw, o['ELSET']
                elif kw == 'SURFACE':
                    mode, cur = kw, surfaces.setdefault(o['NAME'], [])
                elif kw == 'TIE':
                    mode, cur = kw, (o['NAME'], line.strip())
                elif kw == 'STEP':
                    break
                continue
            a = [x.strip() for x in line.split(',') if x.strip()]
            if mode == 'NODE':
                nodes[int(a[0])] = [float(x) for x in a[1:4]]
            elif mode == 'ELEMENT':
                elements[int(a[0])] = [int(x) for x in a[1:]]
            elif mode == 'ELSET':
                if run:
                    q = [int(x) for x in a]
                    cur.extend(range(q[0], q[1] + 1, q[2] if len(q) > 2 else 1))
                else:
                    for x in a:
                        cur.extend([int(x)] if x.isdigit() else sets[x])
            elif mode == 'SHELL SECTION':
                thick[cur] = float(a[0])
            elif mode == 'SURFACE':
                cur.append((a[0], a[1]))
            elif mode == 'TIE':
                ties.append((*cur, a[0], a[1]))
    return dict(nodes=nodes, elements=elements, sets=sets, thick=thick, ties=ties, surfaces=surfaces)


#: options of ``deck`` for the bays that fall to 57 ms: ``model=bay width=250 until=0.057``; ``single``: without TIE5, so that no node is tied twice
def cut(q, o):
    r"""Elements ``{part: [labels]}`` of the small model and the prescribed nodes ``{'hold': [...], 'move': [...]}``"""
    part = {e: p for p in PARTS for e in q['sets'][p]}
    mid = {e: np.mean([q['nodes'][n] for n in q['elements'][e]], 0) for e in part}
    x0 = 500. * FRAME
    keep = {p: [] for p in PARTS}
    for e, p in part.items():
        x, y, z = mid[e]
        near = np.hypot(*(np.array([y, z]) - FOOT)) < float(o['reach'])
        if y < 0 or abs(x - x0) > (float(o['long']) if p in ('long_beams', 'dummies') else 60.):
            continue
        ok = dict(struts=True, floor_beams=y > 450., long_beams=y > 450. and float(o['long']) > 0, dummies=float(o['long']) > 0).get(p, near or float(o['upper']) < z < -480.)
        if ok:
            keep[p].append(e)
    inside = {e for L in keep.values() for e in L}
    at = {}
    for e in part:
        for n in q['elements'][e]:
            at.setdefault(n, []).append(e)
    edge = {n for e in inside for n in q['elements'][e] if any(k not in inside for k in at[n])}
    second = {s for t in q['ties'] for s, _ in q['surfaces'][t[2]]}
    edge -= {n for s in second for e in q['sets'][s] if e in inside for n in q['elements'][e]}          # tied nodes follow their tie
    low = lambda n: np.hypot(q['nodes'][n][1] - FOOT[0], q['nodes'][n][2] - FOOT[1]) < float(o['reach']) + 40.
    return keep, dict(move=sorted(n for n in edge if low(n)), hold=sorted(n for n in edge if not low(n)))


def bay(q, o):
    r"""As ``cut`` for half a frame: the nodes of ``y0`` are in the plane of symmetry, those of ``x0`` on the cuts across the axis, those of ``top`` on the upper cut"""
    keep = {p: [] for p in PARTS + ('ground',)}
    for p, L in keep.items():
        for e in q['sets'][p]:
            x, y, z = np.mean([q['nodes'][n] for n in q['elements'][e]], 0)
            if abs(x - 500. * FRAME) < float(o['width']) and y > 0 and z < float(o['top']):
                L.append(e)
    inside = {e: p for p, L in keep.items() for e in L}
    X, at, held = q['nodes'], {}, dict(y0=set(), x0=set(), top=set())
    for e in (e for p in PARTS for e in q['sets'][p]):
        for n in q['elements'][e]:
            at.setdefault(n, []).append(e)
    second = {n for t in q['ties'] for s, _ in q['surfaces'][t[2]] for e in q['sets'][s] if e in inside for n in q['elements'][e]}
    for e, p in inside.items():
        for n in q['elements'][e] if p != 'ground' else ():
            if n in second or all(k in inside for k in at[n]):
                continue
            away = [np.mean([X[m] for m in q['elements'][k]], 0) for k in at[n] if k not in inside]
            if abs(X[n][1]) < 0.02:
                held['y0'].add(n)
            if any(abs(c[0] - 500. * FRAME) >= float(o['width']) for c in away):
                held['x0'].add(n)
            if any(c[2] >= float(o['top']) for c in away):
                held['top'].add(n)
    return keep, {k: sorted(v) for k, v in held.items()}


#: files of ``store``: name in the folder and the case. The bays are 500 mm wide; ``imperfection=0.01`` moves all nodes by random numbers of that standard deviation in mm, a seed alone by 1e-6 mm
CASES = dict(L0='deck', L4='deck_moved', L1='imperfect_1', L2='imperfect_2', L3='imperfect_3', Ln='node', D0='single', D1='single_imperfect', w250='bay', t1='bay_tie_1', t2='bay_tie_2', t3='bay_tie_3', tn='bay_node', cg='bay_ground',
             pp='bay_perfect', po='bay_poisson', el='bay_elastic', a0='strut', a1='strut_moved_1', a2='strut_moved_2', ai1='strut_imperfect_1', ai2='strut_imperfect_2', ai3='strut_imperfect_3', atn='strut_node', acn='strut_no_contact',
             ael='strut_elastic', app='strut_perfect', apo='strut_poisson', as4r='strut_s4r', asl='strut_slow', asl1='strut_slow_imperfect')
PROGRAMS = dict(abq='abaqus', cp='crashproof', m_cp='added_mass')


def numbers(q):
    r"""The numbers of a run in ``strut.json``"""
    t, x, w = q['time'], q['parts']['struts']['ALLPD'], q['whole']['ALLPD']
    out = dict(plastic=w[-1], strut=x[-1])
    if t[-1] > 25.9:
        out['clips_10'] = float(np.interp(10., t, q['parts']['clips']['ALLPD']))
    if max(x) > 50.:
        i = int(np.argmax(np.array(x) > 50.))
        out['start'] = float(np.interp(50., x[i - 1:i + 1], t[i - 1:i + 1]))
    if t[-1] > 25.9:
        out['plastic_26'] = float(np.interp(26., t, w))
    return {k: float('%.5g' % v) for k, v in out.items()}


def store(folder):
    r"""``strut.json`` from the runs in a folder; ``mass`` and ``whole`` stay as they are"""
    path = os.path.join(HERE, 'strut.json')
    q = {}
    if os.path.exists(path):
        with open(path) as f:
            q = json.load(f)
    q['runs'] = {}
    for n, case in CASES.items():
        for e, program in PROGRAMS.items():
            f = os.path.join(folder, n + ('' if e[:2] == 'm_' else '_') + e + '.json')
            if os.path.exists(f):
                q['runs'].setdefault(case, {})[program] = numbers(load(f))
    with open(path, 'w') as f:
        json.dump(q, f, indent=1, sort_keys=True)
        f.write('\n')


def lines(labels, n=12):
    return [', '.join(map(str, labels[i:i + n])) for i in range(0, len(labels), n)]


def deck(q, o, seed=None):
    r"""Lines of the deck of the small model"""
    drop = o['model'] == 'bay'
    keep, held = (bay if drop else cut)(q, o)
    inside = {e: p for p, L in keep.items() for e in L}
    used = sorted({n for e in inside for n in q['elements'][e]})
    X = {n: np.array(q['nodes'][n]) for n in used}
    if drop:                                                                        # the ground moves up to the gap
        for n in {n for e in keep['ground'] for n in q['elements'][e]}:
            X[n][2] += min(X[m][2] for e in keep['skin'] for m in q['elements'][e]) - 0.75 - 25. - float(o['gap']) - q['nodes'][n][2]
    rng = np.random.default_rng(seed)
    if seed is not None or float(o['imperfection']):                               # the struts alone, or in the drop all that falls
        for n in sorted({n for p, E in keep.items() for e in E for n in q['elements'][e] if p == 'struts' or drop and p != 'ground'}):
            X[n] = X[n] + rng.normal(size=3) * (float(o['imperfection']) or 1e-6)
    L = ['*HEADING', 'one strut with its neighbours', '*NODE, NSET=everything'] + ['%d, %.15g, %.15g, %.15g' % (n, *X[n]) for n in used]
    for p, E in keep.items():
        if E:
            L += ['*ELEMENT, TYPE=%s, ELSET=%s' % (o['element'], p)] + ['%d, ' % e + ', '.join(map(str, q['elements'][e])) for e in E]
            L += ['*SHELL SECTION, ELSET=%s, MATERIAL=%s%s' % (p, 'steel' if p in ('dummies', 'ground') else '"2024-T3"', ', POISSON=' + o['poisson'] if o['poisson'] else ''), '%g, %s' % (q['thick'][p], o['points'])]
    for n, s in held.items():
        L += not s and [] or ['*NSET, NSET=%s' % n] + lines(s)
    ties = [t for t in q['ties'] if o['ties'] != 'none' and (not o['only'] or t[0] in o['only'].split('+'))]
    for name, head, a, b in ties:
        S = []
        for side in (a, b):
            for k, (s, face) in enumerate(q['surfaces'][side]):
                E = [e for e in q['sets'][s] if e in inside]
                if E:
                    S.append((side, '%s_%d' % (side, k), face, E))
        if {s[0] for s in S} != {a, b}:
            continue
        for _, s, _, E in S:
            L += ['*ELSET, ELSET=%s' % s] + lines(E)
        for side in (a, b):
            L += ['*SURFACE, TYPE=ELEMENT, NAME=%s' % side] + ['%s, %s' % (s, face) for t, s, face, _ in S if t == side]
        L += [head.replace('SURFACE TO SURFACE', 'NODE TO SURFACE') if o['ties'] == 'node' or name in o['ties'].split('+') else head, '%s, %s' % (a, b)]
    law = {'': ['*PLASTIC, HARDENING=JOHNSON COOK', '420000, 683000, 0.73, 0., 0., 0.'], 'elastic': [], 'perfect': ['*PLASTIC', '420000, 0.']}[o['material']]
    L += ['*MATERIAL, NAME="2024-T3"', '*DENSITY', '%g' % (2.78e-6 * float(o['scale'])), '*ELASTIC', '73000000, 0.33'] + law
    if keep['dummies'] or drop:
        L += ['*MATERIAL, NAME=steel', '*DENSITY', '7.8e-06', '*ELASTIC', '210000000, 0.33']
    L += ['*SURFACE INTERACTION, NAME=C', '*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD', '*AMPLITUDE, NAME=R, DEFINITION=SMOOTH STEP', '0., 0., %s, 1., 1000., 1.' % o['ramp']]
    if o['contact'] == 'all':
        L += ['*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR', '*CONTACT PROPERTY ASSIGNMENT', ', , C']
    if o['contact'] == 'ground':
        L += ['*SURFACE, TYPE=ELEMENT, NAME=SKIN_LOW', 'skin, SNEG', 'skin, SPOS', '*CONTACT', '*CONTACT INCLUSIONS', 'GROUND_BOTH, SKIN_LOW', '*CONTACT PROPERTY ASSIGNMENT', ', , C']
    v = float(o['speed']) * UP
    held_by, load = ['*BOUNDARY', 'hold, 1, 6', 'move, 1, 1', 'move, 4, 6', '*BOUNDARY, TYPE=VELOCITY, AMPLITUDE=R', 'move, 2, 2, %.10g' % v[0], 'move, 3, 3, %.10g' % v[1]], []
    if drop:
        L += ['*NSET, NSET=ground'] + lines(sorted({n for e in keep['ground'] for n in q['elements'][e]})) + ['*NSET, NSET=falling'] + lines(sorted({n for e, p in inside.items() if p != 'ground' for n in q['elements'][e]}))
        L += ['*INITIAL CONDITIONS, TYPE=VELOCITY', 'falling, 3, -%s' % o['drop'], '*SURFACE, TYPE=ELEMENT, NAME=GROUND_BOTH', 'ground, SPOS', 'ground, SNEG']
        held_by = ['*BOUNDARY', 'ground, 1, 6', 'y0, 2, 2', 'y0, 4, 4', 'y0, 6, 6', 'x0, 1, 1', 'x0, 5, 6'] + (['top, 2, 2', 'top, 4, 6'] if held['top'] else [])
        load = ['*DLOAD', ', GRAV, 9810, 0, 0, -1']
        if float(o['probe']):                                                     # from rest to a uniform velocity: the work is that of the mass, that of the ties included
            tied = {n for t in ties for s, _ in q['surfaces'][t[2]] for e in q['sets'][s] if e in inside for n in q['elements'][e]}
            L += ['*NSET, NSET=lead'] + lines([n for n in used if n not in tied])
            i = L.index('*INITIAL CONDITIONS, TYPE=VELOCITY')
            del L[i:i + 2]
            held_by, load = ['*BOUNDARY', 'lead, 1, 2', 'lead, 4, 6', '*BOUNDARY, TYPE=VELOCITY, AMPLITUDE=R', 'lead, 3, 3, %g' % float(o['probe'])], []
    L += ['*STEP, NAME=S, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', %s' % o['until'], '*BULK VISCOSITY', '%s, 1.2' % o['viscosity']] + held_by + load
    L += ['*OUTPUT, HISTORY, TIME INTERVAL=%s' % o['history'], '*ENERGY OUTPUT', 'ALLIE, ALLKE, ALLAE, ALLWK, ALLVD, ALLPD, ALLSE', 'ALLCW, ALLPW, ETOTAL']
    if drop and o['contact'] != 'none':
        L += ['*CONTACT OUTPUT, SURFACE=GROUND_BOTH', 'CFT']
    for p, E in keep.items():
        if E:
            L += ['*ENERGY OUTPUT, ELSET=%s' % p, 'ALLIE, ALLKE, ALLPD']
    if float(o['every']):
        L += ['*OUTPUT, FIELD, TIME INTERVAL=%s' % o['every'], '*NODE OUTPUT', 'U', '*ELEMENT OUTPUT', 'PEEQ']
    return L + ['*END STEP']


def run(path, options, threads=None):
    r"""The deck in crashproof: ``{time (ms), whole: {ALL..}, parts: {part: {ALLPD, ALLKE, ALLIE}}}``, energies in J"""
    import tempfile
    import torch
    import run_drop
    from crashproof.explicit.vtk_out import _plastic_index
    from crashproof.explicit.from_abaqus import SetEnergies
    with open(path) as f:                                                          # samples as those of the deck, every 0.1 ms or more often
        q = f.read()
        step, every = (min([*start, *(float(x) for x in re.findall(r'\*OUTPUT, %s, TIME INTERVAL=(\S+)' % k, q))]) for k, start in (('HISTORY', [1e-4]), ('FIELD', [1e9])))
    if threads:
        torch.set_num_threads(threads)
    with tempfile.TemporaryDirectory() as d:
        a = run_drop.arguments([path, d, '--shell', 'shell4fi'] + [x for k, v in options.items() for x in ('--' + k, v)])
        s = run_drop.build(a)
    sets = {k.split(':')[0].lower(): b for k, b in s.model.abaqus.blocks.items()}
    E = {n: SetEnergies(s, b.abaqus_elements) for n, b in sets.items()}
    ground = torch.as_tensor(np.unique(sets['ground'].conn)) if 'ground' in sets else None
    q = dict(time=[], whole={}, parts={n: {} for n in E})

    def sample():
        vd = {n: float(b.evd.sum()) for n, b in sets.items()}
        w = {k: s.E[k] for k in ('ALLKE', 'ALLPD', 'ALLWK')}
        w.update(ALLIE=s.E['ALLIE'] - sum(vd.values()), ALLVD=sum(vd.values()), ALLPW=-s.E['ALLCT'])
        w['ETOTAL'] = w['ALLKE'] + w['ALLIE'] + w['ALLVD'] - w['ALLWK'] - w['ALLPW']
        q['time'].append(1e3 * s.t)
        if ground is not None:
            q.setdefault('force', []).append(-1e-6 * float(s.fcont[ground, 2].sum()))
        for k, x in w.items():
            q['whole'].setdefault(k, []).append(1e-6 * x)
        for n, e in E.items():
            for k, x in (('ALLPD', e.ALLPD(s)), ('ALLKE', e.ALLKE(s)), ('ALLIE', e.ALLIE(s) - vd[n])):
                q['parts'][n].setdefault(k, []).append(1e-6 * x)
    def field():
        return s.t, s.u.cpu().numpy().copy(), np.concatenate([b.sv[..., _plastic_index(b.material)].reshape(b.ne, -1).max(1).values.cpu().numpy() if _plastic_index(b.material) is not None else np.zeros(b.ne) for b in sets.values()])
    U = [field()] if every < 1e9 else []
    sample()
    while s.t < s.model.T * (1 - 1e-12):
        s.step()
        if s.t >= len(q['time']) * step * (1 - 1e-9):
            sample()
        if s.t >= len(U) * every * (1 - 1e-9):
            U.append(field())
    q['increments'] = s.inc
    if every < 1e9:
        d = read(path)
        nodes, elements = np.array(list(d['nodes'])), np.array(list(d['elements']))
        np.savez(os.path.splitext(path)[0] + '_cp.npz', t=np.array([u[0] for u in U]), label=nodes, U=np.array([u[1] for u in U], 'f4'),
                 el=elements[np.concatenate([np.asarray(b.abaqus_elements) for b in sets.values()])], P=np.array([u[2] for u in U], 'f4'))
    return q


def load(path):
    r"""A file of ``run``, or of ``read_odb.py`` brought to its form"""
    with open(path) as f:
        q = json.load(f)
    if 'whole' in q:
        return q
    r = next(iter(q.values()))
    whole = next(v for v in r.values() if 'ETOTAL' in v)
    out = dict(time=[1e3 * t for t, _ in whole['ALLKE']], whole={k: [1e-6 * x for _, x in v] for k, v in whole.items()}, parts={})
    for k, v in r.items():
        m = re.search(r'(\w+)$', k.strip())
        if 'ALLPD' in v and 'ETOTAL' not in v:
            out['parts'][m.group(1).lower()] = {a: [1e-6 * x for _, x in b] for a, b in v.items()}
    f = next((v for r_ in r.values() for k, v in r_.items() if k.startswith('CFT3')), None)
    if f:
        out['force'] = [-1e-6 * x for _, x in f]
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=['deck', 'run', 'show', 'store'])
    p.add_argument('files', nargs='+')
    p.add_argument('--set', nargs='+', default=[], metavar='NAME=VALUE')
    p.add_argument('--seed', type=int)
    p.add_argument('--threads', type=int)
    a = p.parse_args(argv)
    given = dict(x.split('=', 1) for x in a.set)
    if a.what == 'deck':
        if set(given) - set(DEFAULT):
            p.error('unknown: %s' % sorted(set(given) - set(DEFAULT)))
        with open(a.files[1], 'w') as f:
            f.write('\n'.join(deck(read(a.files[0]), dict(DEFAULT, **given), a.seed)) + '\n')
    elif a.what == 'store':
        store(a.files[0])
    elif a.what == 'run':
        q = run(a.files[0], given, a.threads)
        with open(a.files[1], 'w') as f:
            json.dump(q, f)
    else:
        Q = [load(f) for f in a.files]
        for part, k in [('struts', 'ALLPD'), ('floor_beams', 'ALLPD'), ('clips', 'ALLPD'), ('frames', 'ALLPD'), ('whole', 'ALLPD'), ('whole', 'ALLIE'), ('whole', 'ALLWK'), ('whole', 'ETOTAL')]:
            print(part, k)
            for f, q in zip(a.files, Q):
                y = (q['whole'] if part == 'whole' else q['parts'].get(part, {})).get(k)
                if y:
                    t = np.arange(1, 13) * q['time'][-1] / 12
                    print('  %-26s' % os.path.basename(f), *['%8.2f' % x for x in np.interp(t, q['time'], y)])
    return 0


if __name__ == '__main__':
    sys.exit(main())
