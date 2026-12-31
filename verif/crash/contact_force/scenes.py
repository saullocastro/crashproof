r"""Force law of the general contact and pin of a tie without rotations, in Abaqus/Explicit 2021 and in crashproof

- ``penalty``: plates of one S4 element fall flat on held plates, twelve moduli. The deceleration of the nodes over their penetration is the stiffness.
- ``clip``: a clip, 0.5 thick, tied without rotations to a column that is free to turn, and pressed down at 9 m/s. ``C`` as in a fuselage, ``O`` with
  nearly no offset, ``R`` with tied rotations, ``Y`` with a column that cannot move sideways. No contact.

Units mm, kg, s. Usage::

    python scenes.py FOLDER                       # writes penalty.inp and clip.inp
    abaqus job=NAME double=both interactive       # in the folder, one after the other
    abaqus python ../fuselage_drop/read_odb.py NAME.odb NAME.json
    python scenes.py FOLDER compare               # runs crashproof and prints the tables
"""
import json
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', 'fuselage_drop'), os.path.join(HERE, '..', '..', '..')]
import decks  # noqa: E402
import small_crush  # noqa: E402

E0, RHO, SPEED, GAP = 210e6, 7.8e-6, 1000., 0.02
MODULI = (4., 2., 1.4, 1., .7, .5, .35, .25, .125, .0625, .02, .005)
#: stiffness over mass, 1e12/s^2, Abaqus/Explicit 2021, automatic increment DT, nu = 0.3
OBSERVED = (0.565588, 0.282794, 0.197956, 0.141397, 0.280140, 0.449997, 0.547702, 0.602673, 0.662434, 0.689183, 0.706330, 0.712193)
DT = 7.283e-7
#: the same with nu = 0 times the square of the increment 8.393e-7 s: three frequencies of the square element coincide, and Abaqus takes w2 7.56 % higher
OBSERVED_NU0 = (0.29999, 0.15000, 0.10500, 0.07500, 0.14859, 0.23868, 0.29051, 0.31967, 0.35136, 0.36556, 0.37465, 0.37776)
#: plastic work of the clips after 1 ms, J, Abaqus/Explicit 2021
CLIPS = dict(C=138.9, O=201.0, R=126.6, Y=422.3)


def penalty(T=6e-5, nu=0.3):
    r"""Lines of the deck of the falling plates, 100 apart; no damping"""
    L, S, V, B = ['*HEADING', 'penalty stiffness'], [], [], []
    for i, f in enumerate(MODULI):
        for n, a, z, e, k in (('g%d' % i, 20., 0., 1., 0), ('p%d' % i, 10., 1. + GAP, f, 4)):
            L += decks.plate(n, (100. * i - a / 2, 100. * i + a / 2), (-a / 2, a / 2), z, (1, 1), 10 * i + 1 + k)[0]
            S += decks.section(n, 1., n) + ['*MATERIAL, NAME=' + n, '*DENSITY', '%g' % RHO, '*ELASTIC', '%.10g, %g' % (e * E0, nu)]
        V.append('p%d, 3, %g' % (i, -SPEED))
        B.append('g%d, 1, 6' % i)
    L += S + ['*SURFACE INTERACTION, NAME=INT', '*CONTACT DAMPING, DEFINITION=CRITICAL DAMPING FRACTION', '0.', '*INITIAL CONDITIONS, TYPE=VELOCITY'] + V
    L += ['*BOUNDARY'] + B + ['*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR', '*CONTACT PROPERTY ASSIGNMENT', ' , , INT']
    L += ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', %g' % T, '*OUTPUT, HISTORY, FREQUENCY=1']
    return L + ['*NODE OUTPUT, NSET=p%d\nU3, A3' % i for i in range(len(MODULI))] + ['*END STEP']


def clip(T=1e-3):
    r"""Lines of the deck of the four clips, 300 apart"""
    L, B, V, sets = ['*HEADING', 'clips on columns'], [], [], []
    for k, name in enumerate(CLIPS):
        o, x = 1000 * k, 300. * k
        foot, web = small_crush.patch(o + 1, (x, 0, 0), (100, 0, 0), (0, -36, 0), (8, 3)), small_crush.patch(o + 101, (x, 0, 0), (100, 0, 0), (0, 0, 48), (8, 4))
        P, E = small_crush.merge(foot, web)
        col = small_crush.patch(o + 401, (x, .02 if name == 'O' else 1.15, 10.), (100, 0, 0), (0, 0, 50), (8, 4))
        for n, (p, e), t in (('clip' + name, (P, E), .5), ('col' + name, col, 1.8)):
            L += ['*NODE, NSET=' + n] + ['%d, %.10g, %.10g, %.10g' % (i, *q) for i, q in sorted(p.items())]
            L += ['*ELEMENT, TYPE=S4, ELSET=' + n] + ['%d, %d, %d, %d, %d' % (i, *c) for i, c in sorted(e.items())] + decks.section(n, t)
            sets.append(n)
        w = list(web[1])
        L += ['*ELSET, ELSET=web' + name] + [', '.join(map(str, w[i:i + 12])) for i in range(0, 32, 12)]
        L += ['*SURFACE, TYPE=ELEMENT, NAME=S' + name, 'web%s, %s' % (name, small_crush.side(web, w, np.array((0, 1., 0)))),
              '*SURFACE, TYPE=ELEMENT, NAME=M' + name, 'col%s, %s' % (name, small_crush.side(col, list(col[1]), np.array((0, -1., 0)))),
              '*TIE, NAME=T%s, POSITION TOLERANCE=1.4, ADJUST=NO, TYPE=NODE TO SURFACE%s' % (name, '' if name == 'R' else ', NO ROTATION'), 'S%s, M%s' % (name, name)]
        top = [i for i, q in col[0].items() if q[2] > 59.]
        B += ['%d, 1, 6' % i for i, q in P.items() if q[2] == 0.] + ['%d, %s' % (i, d) for i in top for d in ('1, 2', '4, 6')]
        B += ['col%s, 2, 2' % name] * (name == 'Y')
        V += ['%d, 3, 3, -9000.' % i for i in top]
    L += ['*MATERIAL, NAME="2024-T3"', '*DENSITY', '2.78e-06', '*ELASTIC', '73000000, 0.33', '*PLASTIC, HARDENING=JOHNSON COOK', '420000, 683000, 0.73, 0., 0., 0.']
    return [q + ', ALLPD' if q == 'ALLIE, ALLKE' else q for q in L + ['*BOUNDARY'] + B + decks.step(T, sets, ['*BOUNDARY, TYPE=VELOCITY'] + V, n=20)]


def model(folder, lines, name):
    r"""Write a deck and read it"""
    from crashproof.explicit.from_abaqus import model_from_abaqus
    path = os.path.join(str(folder), name + '.inp')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return model_from_abaqus(path)


def stiffness(folder, dt=DT, compiled=True):
    r"""Stiffness over mass, 1e12/s^2, of the twelve plates in crashproof, with the increment of the run in Abaqus"""
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.solver import CrashSolver
    m = model(folder, penalty(), 'penalty')
    for c in m.contacts:
        c.vis_s = 0.
    if compiled:
        fuse_contacts(m)
    s = CrashSolver(m)
    while s.t < 2.2e-5:                                              # touch at 2e-5, the softest plates leave after five increments
        s.next_dt()
        s.dt = dt
        s.step(dt)
    p = 8 * np.arange(len(MODULI)) + 4
    f, u = s.fcont[p, 2].cpu().numpy(), s.u[p, 2].cpu().numpy()
    return 1e-12 * f / (-u - GAP) / (RHO * 25.)


def clips(folder, compiled=True, faces=True):
    r"""Plastic work of the clips in J, displacements and error of the energy balance; ``faces=False``: the ties pinned at the secondary nodes"""
    from crashproof.explicit.from_abaqus import SetEnergies
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.fused_tied import fuse_ties
    from crashproof.explicit.solver import CrashSolver
    m = model(folder, clip(), 'clip')
    if not faces:
        for t in m.rigid:
            t.face = 0.
    fuse_model(m)
    if compiled:
        fuse_ties(m)
    s = CrashSolver(m)
    names = {n.split(':')[0].lower(): b for n, b in m.abaqus.blocks.items()}
    sets = {n: SetEnergies(s, names['clip' + n.lower()].abaqus_elements) for n in CLIPS}
    while s.t < m.T * (1. - 1e-9):
        s.step()
    return {n: 1e-6 * float(q.ALLPD(s)) for n, q in sets.items()}, s.u.cpu().numpy(), (s.E['ALLWK'] - s.E['ALLKE'] - s.E['ALLIE']) / s.E['ALLWK']


def main(folder, what='write'):
    if what == 'write':
        for name, lines in (('penalty', penalty()), ('clip', clip())):
            with open(os.path.join(folder, name + '.inp'), 'w') as f:
                f.write('\n'.join(lines) + '\n')
        return
    ref, obs = CLIPS, OBSERVED
    if os.path.exists(os.path.join(folder, 'clip.json')):
        with open(os.path.join(folder, 'clip.json')) as f:
            q = next(iter(json.load(f).values()))
        ref = {n: 1e-6 * next(v for k, v in q.items() if k.split('.')[-1].lower() == 'clip' + n.lower() and 'ALLPD' in v)['ALLPD'][-1][1] for n in CLIPS}
    print('modulus, k/m in 1e12/s^2: Abaqus, crashproof')
    for q in zip(MODULI, obs, stiffness(folder)):
        print('  %6g  %.5f  %.5f' % q)
    a, b = clips(folder)[0], clips(folder, faces=False)[0]
    print('plastic work of the clips, J: Abaqus, crashproof, crashproof with the pin at the secondary node')
    for n in CLIPS:
        print('  %s  %6.1f  %6.1f  %6.1f' % (n, ref[n], a[n], b[n]))


if __name__ == '__main__':
    main(*sys.argv[1:])
