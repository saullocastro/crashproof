r"""Friction force of single pairs of the general contact of Abaqus/Explicit for a given motion, and the same in crashproof

One inner node of a shell (a cone of 3 x 3 nodes) is pressed on the face of a fixed shell or of a rigid facet. The motion of all its nodes is
prescribed: penetration `p(t)` and slip `x(t)`. So the contact force of every increment is a function of a known history: stiffness of sticking,
damping, limit, what is left after a loss of contact. A lone small element sets the increment. Units mm, kg, s, mN. Usage::

    python given_slip.py write FOLDER                                          # slip.inp
    abaqus job=slip double=both output_precision=full interactive              # in the folder
    abaqus python read_slip.py slip.odb slip.npz                               # the same two lines for pairs2
    python given_slip.py compare FOLDER
    python given_slip.py store FOLDER                                          # observed.json of this folder, for the tests

Shell and rigid ground give the same forces to all digits.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', 'contact_force')]
E, RHO, GAP, DT, STEPS, PITCH = 210e6, 7.8e-6, 1., 8e-7, 160, 100.
P0, Z0 = 0.02, 0.004          # penetration and first distance, mm


def _ramp(j, a, b):
    return np.clip((j - a) / (b - a), 0., 1.)


def motion(name):
    r"""Penetration and slip (x, y) of the steps 0 .. STEPS"""
    j = np.arange(STEPS + 1.)
    p = -Z0 + (P0 + Z0) * _ramp(j, 0, 20)
    x = 0.03 * (_ramp(j, 40, 70) - 2. * _ramp(j, 90, 130))                  # there, and back to the other side
    y = 0. * j
    w = np.where(j > 20, np.sin(2 * np.pi * (j - 20) / 23.), 0.)
    if name in ('wave', 'bounce', 'hold'):
        p = p + P0 * {'wave': .7}.get(name, 1.6) * w
        x = 0.0012 * np.maximum(j - 20., 0.)
    if name == 'hold':                                                      # slips only before the first loss of contact
        x = 0.01 * _ramp(j, 22, 30)
    if name == 'skew':
        y = 0.02 * _ramp(j, 55, 120)
    return p, x, y


#: property name -> friction coefficient, fraction of the critical damping
PROPS = dict(S0=(10., 0.), S3=(10., .03), C0=(.3, 0.), C3=(.3, .03))
SCENES = [(prop, ground, m) for prop in PROPS for ground in ('shell', 'rigid') for m in ('push', 'wave', 'bounce', 'hold', 'skew')]


def deck(scenes, one=None):
    r"""Deck and centre node of each scene; ``one``: a single global property of this name (crashproof reads damping only from there)"""
    q = np.arange(3)
    N, Q, S, A, B, C, mid = [], [], [], [], [], [], []
    nn = ne = 0
    for i, (prop, ground, m) in enumerate(scenes):
        at = np.array((PITCH * (i % 8), PITCH * (i // 8), 0.))
        g = np.array([(-10, -10, 0), (10, -10, 0), (10, 10, 0), (-10, 10, 0)]) + at
        N += ['%d, %.12g, %.12g, %.12g' % (nn + 1 + k, *x) for k, x in enumerate(g)]
        el = '%d, %s' % (ne + 1, ', '.join(str(nn + 1 + k) for k in range(4)))
        t = 1.
        if ground == 'shell':
            Q += ['*ELEMENT, TYPE=S4, ELSET=G%d' % i, el, '*SHELL SECTION, ELSET=G%d, MATERIAL=M' % i, '1., 5']
            B += ['%d, 1, 6' % (nn + 1 + k) for k in range(4)]
        else:
            t = .5
            N += ['%d, %.12g, %.12g, %.12g' % (nn + 5, *at)]
            Q += ['*ELEMENT, TYPE=R3D4, ELSET=G%d' % i, el, '*RIGID BODY, REF NODE=%d, ELSET=G%d' % (nn + 5, i), '*ELEMENT, TYPE=MASS, ELSET=GM%d' % i, '%d, %d' % (ne + 10, nn + 5),
                  '*MASS, ELSET=GM%d' % i, '1.', '*ELEMENT, TYPE=ROTARYI, ELSET=GI%d' % i, '%d, %d' % (ne + 11, nn + 5), '*ROTARY INERTIA, ELSET=GI%d' % i, '1e3, 1e3, 1e3']
            B += ['%d, 1, 6' % (nn + 5)]
        nn += 5
        X = np.array([((a - 1) * 5., (b - 1) * 5., 2. * ((a != 1) + (b != 1))) for b in q for a in q]) + at + (1.5, 2., t + Z0)
        N += ['*NSET, NSET=P%d' % i, '%d, ' % (nn + 5), '*NODE'] + ['%d, %.12g, %.12g, %.12g' % (nn + 1 + k, *x) for k, x in enumerate(X)]
        Q += ['*ELEMENT, TYPE=S4, ELSET=E%d' % i] + ['%d, %s' % (ne + 2 + k, ', '.join(str(nn + 1 + c) for c in (3 * b + a, 3 * b + a + 1, 3 * b + a + 4, 3 * b + a + 3)))
                                                     for k, (a, b) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1)))] + ['*SHELL SECTION, ELSET=E%d, MATERIAL=M' % i, '1., 5']
        C += ['*NSET, NSET=A%d, GENERATE' % i, '%d, %d' % (nn + 1, nn + 9)]
        mid.append(nn + 5)
        nn, ne = nn + 9, ne + 12
        S += ['*SURFACE, NAME=SE%d' % i, 'E%d, ' % i, '*SURFACE, NAME=SG%d' % i, 'G%d, SPOS' % i if ground == 'rigid' else 'G%d, ' % i]
    for m in sorted({s[2] for s in scenes}):
        p, x, y = motion(m)
        for c, v in (('Z', -Z0 - p), ('X', x), ('Y', y)):
            A += ['*AMPLITUDE, NAME=%s_%s, TIME=TOTAL TIME' % (m, c)] + ['%.12g, %.12g' % (k * DT, v[k]) for k in range(STEPS + 1)]
    BC = [l for i, s in enumerate(scenes) for d, c in ((1, 'X'), (2, 'Y'), (3, 'Z')) for l in ('*BOUNDARY, AMPLITUDE=%s_%s' % (s[2], c), 'A%d, %d, %d, 1.' % (i, d, d))]
    BC += ['*BOUNDARY'] + ['A%d, 4, 6' % i for i in range(len(scenes))]
    N += ['*NODE'] + ['%d, %g, %g, 0.' % (nn + 1 + k, x - 300., y) for k, (x, y) in enumerate(((0, 0), (4.5, 0), (4.5, 4.5), (0, 4.5)))]
    Q += ['*ELEMENT, TYPE=S4, ELSET=CLOCK', '%d, %s' % (ne + 1, ', '.join(str(nn + 1 + k) for k in range(4))), '*SHELL SECTION, ELSET=CLOCK, MATERIAL=M', '1., 5']
    I = []
    for n, (mu, xi) in PROPS.items():
        if one in (None, n):
            I += ['*SURFACE INTERACTION, NAME=' + n, '*FRICTION', '%g' % mu, '*CONTACT DAMPING, DEFINITION=CRITICAL DAMPING FRACTION', '%g' % xi]
    P = [' , , %s' % one] if one else ['SE%d, SG%d, %s' % (i, i, s[0]) for i, s in enumerate(scenes)]
    return '\n'.join(['*HEADING', 'friction of single pairs, given motion', '*NODE'] + N + C + Q + ['*MATERIAL, NAME=M', '*DENSITY', '%g' % RHO, '*ELASTIC', '%g, 0.3' % E] + S + I + A
                     + ['*BOUNDARY'] + B + ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', %.12g' % (STEPS * DT), '*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR', '*CONTACT PROPERTY ASSIGNMENT'] + P
                     + BC + ['*OUTPUT, FIELD, TIME INTERVAL=%g' % (.5 * DT), '*NODE OUTPUT', 'U, V', '*CONTACT OUTPUT', 'CFORCE', '*END STEP', '']), mid


def deck2(one=None):
    r"""The border of an upright plate across the border of another one, with each of PROPS. Returns the deck and the two nodes of each moving border"""
    j = np.arange(STEPS + 1.)
    p, x, _ = motion('push')
    AMP = dict(AZ=-Z0 - p, EX=x)
    N, Q, B, S, P, BC, look, n = ['*NODE'], [], [], [], [], [], [], 0
    props = [one] if one else list(PROPS)
    for i, prop in enumerate(props):
        at = np.array((0., PITCH * i, 0.))
        for k, (X, moves) in enumerate((([(-10, 0, -20), (10, 0, -20), (10, 0, 0), (-10, 0, 0)], False), ([(1.5, -4, Z0), (1.5, 6, Z0), (1.5, 6, 12 + Z0), (1.5, -4, 12 + Z0)], True))):
            e = 2 * i + k
            N += ['%d, %.12g, %.12g, %.12g' % (n + 1 + q, *y) for q, y in enumerate(np.array(X, float) + at)]
            Q += ['*ELEMENT, TYPE=S4, ELSET=E%d' % e, '%d, %s' % (e + 1, ', '.join(str(n + 1 + q) for q in range(4))), '*SHELL SECTION, ELSET=E%d, MATERIAL=M' % e, '1., 5']
            S += ['*SURFACE, NAME=SE%d' % e, 'E%d, ' % e]
            for q in range(n + 1, n + 5):
                B += ['%d, 2, 2' % q, '%d, 4, 6' % q] if moves else ['%d, 1, 6' % q]
                BC += [l for d, a in ((1, 'EX'), (3, 'AZ')) for l in ('*BOUNDARY, AMPLITUDE=' + a, '%d, %d, %d, 1.' % (q, d, d))] if moves else []
            n += 4
        look.append((prop, [n - 3, n - 2]))
        P.append('SE%d, SE%d, %s' % (2 * i + 1, 2 * i, prop))
    N += ['%d, %g, %g, 0.' % (n + 1 + k, x - 300., y) for k, (x, y) in enumerate(((0, 0), (4.5, 0), (4.5, 4.5), (0, 4.5)))]
    Q += ['*ELEMENT, TYPE=S4, ELSET=CLOCK', '%d, %s' % (2 * len(props) + 1, ', '.join(str(n + 1 + k) for k in range(4))), '*SHELL SECTION, ELSET=CLOCK, MATERIAL=M', '1., 5']
    A = [l for a, v in AMP.items() for l in ['*AMPLITUDE, NAME=' + a] + ['%.12g, %.12g' % (k * DT, v[k]) for k in range(STEPS + 1)]]
    I = [l for m in props for l in ('*SURFACE INTERACTION, NAME=' + m, '*FRICTION', '%g' % PROPS[m][0], '*CONTACT DAMPING, DEFINITION=CRITICAL DAMPING FRACTION', '%g' % PROPS[m][1])]
    return '\n'.join(['*HEADING', 'friction of borders'] + N + Q + ['*MATERIAL, NAME=M', '*DENSITY', '%g' % RHO, '*ELASTIC', '%g, 0.3' % E] + S + I + A + ['*BOUNDARY'] + B
                     + ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', %.12g' % (STEPS * DT), '*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR', '*CONTACT PROPERTY ASSIGNMENT'] + ([' , , %s' % one] if one else P)
                     + BC + ['*OUTPUT, FIELD, TIME INTERVAL=%g' % (.5 * DT), '*NODE OUTPUT', 'U, V', '*CONTACT OUTPUT', 'CFORCE', '*END STEP', '']), look


def crash(text, nodes, folder, name, compiled=True, device='cpu'):
    r"""``(t, p, x, f)`` of crashproof: penetration, slip (x, y) and contact force (3) at groups of nodes, added over the nodes of each group"""
    import warnings
    warnings.simplefilter('ignore')
    import torch
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.solver import CrashSolver
    path = os.path.join(folder, 'ours_%s.inp' % name)
    with open(path, 'w') as h:
        h.write(text)
    m = model_from_abaqus(path)
    if compiled:
        from crashproof.explicit.fused_contact import fuse_contacts
        from crashproof.explicit.fused_shell import fuse_model
        fuse_model(m)
        fuse_contacts(m)
    s = CrashSolver(m, device=device)
    lab = {int(x[1]): i for i, x in enumerate(m.abaqus.input.node_ids)}
    ix = torch.tensor([[lab[q] for q in g] for g in nodes], device=device)
    R = []
    while s.t < m.T * (1. - 1e-9):
        s.step()
        u = s.u[ix[:, 0]].cpu().numpy()
        R.append((s.t, -u[:, 2] - Z0, u[:, :2].copy(), s.fcont[ix].sum(1).cpu().numpy().copy()))
    return [np.array(q) for q in zip(*R)]


def rule(t, p, x, n, mu, k, c):
    r"""Shear force after the rule of crashproof.explicit.increment_penalty for the penetrations `p` and slips `x` of the frames `t`"""
    old, out = np.zeros(2), [np.zeros(2)]
    for j in range(1, len(t)):
        if p[j] <= 1e-12:
            old = 0. * old
            out.append(old)
            continue
        lim, fit = mu * k * p[j], lambda a: a * min(1., mu * k * p[j] / max(np.hypot(*a), 1e-300))
        a = fit(old)
        old = fit(old - k * (x[j] - x[j - 1]))
        out.append(old + c / k * (old - a) / (t[j] - t[j - 1]))
    return np.array(out)


def compare(folder, compiled=True):
    r"""Rows ``(scene, error of the rule on the motion of Abaqus, error of crashproof: normal and shear force)``, relative to the peaks of Abaqus, with its stiffness of the normal force"""
    rows = []
    for job, kind in (('slip', 'faces'), ('pairs2', 'borders')):
        D = np.load(os.path.join(folder, job + '.npz'))
        groups = [(s, [m]) for s, m in zip(SCENES, deck(SCENES)[1])] if kind == 'faces' else [((q, 'border', 'push'), g) for q, g in deck2()[1]]
        for prop in PROPS:
            mine = [(s, g) for s, g in groups if s[0] == prop]
            text, nodes = (deck([s for s, _ in mine], prop)[0], [[q] for q in deck([s for s, _ in mine], prop)[1]]) if kind == 'faces' else (deck2(prop)[0], [deck2(prop)[1][0][1]])
            T, P, X, F = crash(text, nodes, folder, prop, compiled)
            for i, (s, g) in enumerate(mine):
                k = [q - 1 for q in g]
                t, u, n, h = D['t'], D['u'][:, k[0]], D['n'][:, k].sum(1)[:, 2], D['s'][:, k].sum(1)[:, :2]
                p, (mu, xi) = -u[:, 2] - Z0, PROPS[prop]
                j = int(np.argmax((p > .9 * P0) & (np.abs(np.gradient(p)) < 1e-9))) if s[2] == 'push' else None
                if j:
                    K = n[j] / p[j]                           # the same for all scenes of a property
                    q = int(np.argmax(p > .5 * P0))
                    C = (n[q] - K * p[q]) / ((p[q] - p[q - 1]) / (t[q] - t[q - 1]))
                e = np.abs(rule(t, p, u[:, :2], n, mu, K, C) - h).max() / np.abs(h).max()
                at = lambda a: np.interp(t, T, a)
                # ours has other increments and a stiffness that differs by 2 %: forces over the peak of the normal force of each program times that of Abaqus
                f = [np.abs(at(F[:, i, d]) / np.abs(F[:, i, 2]).max() - w / np.abs(n).max()).max() * np.abs(n).max() / np.abs(v).max() for d, w, v in ((2, n, n), (0, h[:, 0], h))]
                rows.append((s, e, *f))
    return rows


def store(folder):
    r"""Frames of four scenes for the tests: time, penetration, slip, normal and shear force"""
    import json
    D, mid = np.load(os.path.join(folder, 'slip.npz')), deck(SCENES)[1]
    out = {}
    for prop, name in (('S3', 'wave'), ('C0', 'bounce'), ('C3', 'wave'), ('C3', 'bounce'), ('C3', 'push')):
        k = mid[SCENES.index((prop, 'shell', name))] - 1
        out[prop + ' ' + name] = dict(t=D['t'].tolist(), p=(-D['u'][:, k, 2] - Z0).tolist(), x=D['u'][:, k, 0].tolist(), n=D['n'][:, k, 2].tolist(), s=D['s'][:, k, 0].tolist())
    with open(os.path.join(HERE, 'observed.json'), 'w') as h:
        json.dump({a: {b: [float('%.9g' % q) for q in v] for b, v in d.items()} for a, d in out.items()}, h)


if __name__ == '__main__':
    what, folder = sys.argv[1:3]
    if what == 'write':
        for name, text in (('slip', deck(SCENES)[0]), ('pairs2', deck2()[0])):
            with open(os.path.join(folder, name + '.inp'), 'w') as h:
                h.write(text)
    elif what == 'store':
        store(folder)
    else:
        for s, e, fn, fs in compare(folder):
            print('%-3s %-7s %-7s rule %.1e  crashproof: normal %.3f shear %.3f' % (*s, e, fn, fs))
