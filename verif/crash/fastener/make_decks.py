"""Abaqus/Explicit decks of the fastener verification (run the same decks in crashproof
through crashproof.explicit.from_abaqus).

    python3 make_decks.py <out dir> [case ...]

Cases (units N, mm, t, s; steel sheets, S4R, J2 plasticity; one fastener property for all):

- ``lap_A``, ``lap_B``: single-weld lap shear, two 100 x 40 x 2 mm sheets overlapping by 40 mm,
  meshes A (2.5 mm, matching) and B (non-matching, ~3.3 / 2.9 mm); the weld is not on a node;
- ``ct_A``, ``ct_B``: cross tension, two 100 x 40 x 2 mm strips crossed at 90 degrees, the lower
  clamped at |x| >= 40, the upper pulled up at |y| >= 40; meshes A and B;
- ``hat``: top-hat beam (hat 40 x 40 with 20 mm flanges + closing plate, 300 mm, 1.2 mm), 2 x 10
  spot welds on the flanges, three-point bending by a prescribed punch zone (no contact).

The loaded edges are tied to a reference node by a kinematic coupling, whose reaction and
displacement are the history output, with the connector forces, damage and the energies.
"""
import os
import sys

import numpy as np

E, NU, RHO = 210000., 0.3, 7.85e-9
PLASTIC = [(600., 0.), (750., 0.05), (850., 0.15), (900., 0.4)]
# fastener: stiffness, damage initiation (coupled force criterion, beta = 2), linear softening
KN = KS = 5.0e4
FN, FS, DUF = 3000., 6000., 0.3
FN_HAT, FS_HAT = 2500., 2500.
RINFL = 5.0


class Mesh:
    def __init__(self):
        self.X, self.parts, self.sets = [], {}, {}

    def plate(self, name, xs, ys, z, axis='x'):
        """Rectangular grid of quads; xs, ys the node coordinates (in-plane axes x, y)"""
        n0 = len(self.X)
        for y in ys:
            for x in xs:
                self.X.append((x, y, z))
        nx = len(xs)
        el = [(n0 + j * nx + i, n0 + j * nx + i + 1, n0 + (j + 1) * nx + i + 1, n0 + (j + 1) * nx + i)
              for j in range(len(ys) - 1) for i in range(nx - 1)]
        self.parts[name] = el
        return np.arange(n0, len(self.X))

    def add_nodes(self, pts):
        n0 = len(self.X)
        self.X += [tuple(p) for p in pts]
        return np.arange(n0, len(self.X))

    def hat_profile(self, name, xs, ys_profile):
        """Extruded profile along x: ys_profile list of (y, z) points of the section"""
        n0 = len(self.X)
        for x in xs:
            for (y, z) in ys_profile:
                self.X.append((x, y, z))
        npr = len(ys_profile)
        el = [(n0 + i * npr + j, n0 + i * npr + j + 1, n0 + (i + 1) * npr + j + 1, n0 + (i + 1) * npr + j)
              for i in range(len(xs) - 1) for j in range(npr - 1)]
        self.parts[name] = el
        return np.arange(n0, len(self.X))


def _lines(vals, per=8):
    vals = [str(v) for v in vals]
    return '\n'.join(', '.join(vals[i:i + per]) for i in range(0, len(vals), per))


def deck(m, title, thk, welds, surfaces, fixed, ref_load, T, v, amp_t, fs=FS, fn=FN, extra=''):
    """welds: list of (x, y, z) positioning points (connector node 1, node 2 coincident)"""
    X = np.asarray(m.X)
    nn = len(X)
    out = ['*HEADING', title, '*NODE']
    out += ['%d, %.6f, %.6f, %.6f' % (i + 1, *X[i]) for i in range(nn)]
    rn = nn + 1                       # reference node of the loaded edge
    out.append('%d, %.6f, %.6f, %.6f' % (rn, *ref_load[1]))
    wn0 = nn + 2
    for k, p in enumerate(welds):
        out.append('%d, %.6f, %.6f, %.6f' % (wn0 + 2 * k, *p))
        out.append('%d, %.6f, %.6f, %.6f' % (wn0 + 2 * k + 1, *p))
    eid = 1
    for name, el in m.parts.items():
        out.append('*ELEMENT, TYPE=S4R, ELSET=%s' % name)
        for e in el:
            out.append('%d, %d, %d, %d, %d' % (eid, *(np.asarray(e) + 1)))
            eid += 1
    out.append('*ELEMENT, TYPE=CONN3D2, ELSET=FC')
    ce0 = eid
    for k in range(len(welds)):
        out.append('%d, %d, %d' % (eid, wn0 + 2 * k, wn0 + 2 * k + 1))
        eid += 1
    for name in m.parts:
        out += ['*SHELL SECTION, ELSET=%s, MATERIAL=STEEL' % name, '%g, 5' % thk]
    out += ['*MATERIAL, NAME=STEEL', '*DENSITY', '%g,' % RHO, '*ELASTIC', '%g, %g' % (E, NU), '*PLASTIC']
    out += ['%g, %g' % p for p in PLASTIC]
    for sname, parts in surfaces.items():
        out.append('*SURFACE, NAME=%s, TYPE=ELEMENT' % sname)
        out += ['%s, SPOS' % p for p in parts]
    for sname, nodes in m.sets.items():
        out += ['*NSET, NSET=%s' % sname, _lines(np.asarray(nodes) + 1)]
    out += ['*NSET, NSET=REF', '%d,' % rn]
    out += ['*FASTENER PROPERTY, NAME=FP', '3.0,']
    for k, (iname, surfs, idx) in enumerate(welds_groups(welds, surfaces)):
        out += ['*ELSET, ELSET=FC%d' % k, _lines([ce0 + i for i in idx])]
        out += ['*FASTENER, INTERACTION NAME=%s, ELSET=FC%d, PROPERTY=FP, RADIUS OF INFLUENCE=%g' % (iname, k, RINFL),
                '', ', '.join(surfs)]
    out += ['*CONNECTOR SECTION, ELSET=FC, BEHAVIOR=SW', 'CARTESIAN,', '*CONNECTOR BEHAVIOR, NAME=SW']
    for c, k in ((1, KS), (2, KS), (3, KN)):
        out += ['*CONNECTOR ELASTICITY, COMPONENT=%d' % c, '%g,' % k]
    out += ['*CONNECTOR DAMAGE INITIATION, CRITERION=FORCE', ', 1.0',
            '*CONNECTOR POTENTIAL, EXPONENT=2.0', '3, %g, , MACAULEY' % fn, '1, %g' % fs, '2, %g' % fs,
            '*CONNECTOR DAMAGE EVOLUTION, TYPE=MOTION, SOFTENING=LINEAR', '%g' % DUF,
            '*CONNECTOR POTENTIAL', '1', '2', '3']
    out += ['*COUPLING, CONSTRAINT NAME=LOAD, REF NODE=%d, SURFACE=LOADS' % rn, '*KINEMATIC']
    out += ['*SURFACE, NAME=LOADS, TYPE=NODE', '%s, 1.' % ref_load[0]]
    out += ['*AMPLITUDE, NAME=RAMP', '0., 0., %g, 1., %g, 1.' % (amp_t, T)]
    out += ['*BOUNDARY']
    for nset, dofs in fixed:
        out.append('%s, %d, %d' % (nset, dofs[0], dofs[1]))
    dirn = ref_load[2]
    out += ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', %g' % T, '*BOUNDARY, TYPE=VELOCITY, AMPLITUDE=RAMP']
    for d in range(1, 7):
        out.append('REF, %d, %d, %g' % (d, d, v if d == dirn else 0.))
    out += [extra.strip()] if extra.strip() else []
    out += ['*OUTPUT, HISTORY, TIME INTERVAL=%g' % (T / 400.), '*NODE OUTPUT, NSET=REF', 'U, RF',
            '*ELEMENT OUTPUT, ELSET=FC', 'CTF, CU, CDMG', '*ENERGY OUTPUT', 'ALLDMD, ALLIE, ALLKE, ALLWK, ALLPD, ALLSE',
            '*OUTPUT, FIELD, NUMBER INTERVAL=4', '*NODE OUTPUT', 'U', '*ELEMENT OUTPUT', 'PEEQ', '*END STEP']
    return '\n'.join(out) + '\n'


def welds_groups(welds, surfaces):
    names = list(surfaces)
    return [('FAST', names, list(range(len(welds))))]


def lap(mesh):
    m = Mesh()
    if mesh == 'A':
        xs1, ys1 = np.linspace(0, 100, 41), np.linspace(0, 40, 17)
        xs2, ys2 = np.linspace(60, 160, 41), np.linspace(0, 40, 17)
    else:
        xs1, ys1 = np.linspace(0, 100, 31), np.linspace(0, 40, 13)
        xs2, ys2 = np.linspace(60, 160, 35), np.linspace(0, 40, 14)
    t = 2.0
    n1 = m.plate('SH1', xs1, ys1, 0.)
    n2 = m.plate('SH2', xs2, ys2, t)
    X = np.asarray(m.X)
    m.sets['CLAMP'] = n1[np.isclose(X[n1, 0], 0.)]
    m.sets['GRIP'] = n2[np.isclose(X[n2, 0], 160.)]
    welds = [(81.1, 19.3, 0.3 * t)]
    return deck(m, 'fastener lap shear, mesh %s' % mesh, t, welds, {'S1': ['SH1'], 'S2': ['SH2']},
                [('CLAMP', (1, 6))], ('GRIP', (160., 20., t), 1), T=6e-3, v=500., amp_t=1e-3)


def cross(mesh):
    m = Mesh()
    if mesh == 'A':
        a, b = np.linspace(-50, 50, 41), np.linspace(-20, 20, 17)
        a2, b2 = a, b
    else:
        a, b = np.linspace(-50, 50, 35), np.linspace(-20, 20, 15)
        a2, b2 = np.linspace(-50, 50, 31), np.linspace(-20, 20, 13)
    t = 2.0
    n1 = m.plate('SH1', a, b, 0.)
    n0 = len(m.X)
    for y in a2:                       # strip 2 along y: x across, y along
        for x in b2:
            m.X.append((x, y, t))
    nx = len(b2)
    m.parts['SH2'] = [(n0 + j * nx + i, n0 + j * nx + i + 1, n0 + (j + 1) * nx + i + 1, n0 + (j + 1) * nx + i)
                      for j in range(len(a2) - 1) for i in range(nx - 1)]
    n2 = np.arange(n0, len(m.X))
    X = np.asarray(m.X)
    m.sets['CLAMP'] = n1[np.abs(X[n1, 0]) >= 40. - 1e-9]
    m.sets['GRIP'] = n2[np.abs(X[n2, 1]) >= 40. - 1e-9]
    welds = [(0.6, -0.4, 0.3 * t)]
    return deck(m, 'fastener cross tension, mesh %s' % mesh, t, welds, {'S1': ['SH1'], 'S2': ['SH2']},
                [('CLAMP', (1, 6))], ('GRIP', (0., 0., t), 3), T=8e-3, v=500., amp_t=1e-3)


def hat():
    m = Mesh()
    t = 1.2
    xs = np.linspace(0, 300, 61)
    # closing plate y in [-40, 40] at z = 0
    npl = m.plate('PLATE', xs, np.linspace(-40, 40, 17), 0.)
    zf, H = t, 40.
    prof = [(-40 + 5 * i, zf) for i in range(4)] + [(-20, zf + 5 * k) for k in range(8)] + \
           [(-20 + 5 * i, zf + H) for i in range(8)] + [(20, zf + H - 5 * k) for k in range(8)] + \
           [(20 + 5 * i, zf) for i in range(5)]
    nh = m.hat_profile('HAT', xs, prof)
    X = np.asarray(m.X)
    top = nh[np.isclose(X[nh, 2], zf + H) & (np.abs(X[nh, 0] - 150.) <= 10. + 1e-9)]
    m.sets['PUNCH'] = top
    m.sets['SUPL'] = npl[np.isclose(X[npl, 0], 15.)]
    m.sets['SUPR'] = npl[np.isclose(X[npl, 0], 285.)]
    welds = [(15. + 30. * k + 0.7, s * 29.3, 0.3 * t) for k in range(10) for s in (-1, 1)]
    return deck(m, 'fastener top-hat beam, three-point bending', t, welds, {'S1': ['PLATE'], 'S2': ['HAT']},
                [('SUPL', (1, 3)), ('SUPR', (2, 3))], ('PUNCH', (150., 0., zf + H), 3), T=20e-3, v=-1000.,
                amp_t=2e-3, fs=FS_HAT, fn=FN_HAT)


CASES = {'lap_A': lambda: lap('A'), 'lap_B': lambda: lap('B'), 'ct_A': lambda: cross('A'),
         'ct_B': lambda: cross('B'), 'hat': hat}

if __name__ == '__main__':
    out = sys.argv[1]
    for c in (sys.argv[2:] or CASES):
        os.makedirs(os.path.join(out, c), exist_ok=True)
        open(os.path.join(out, c, c + '.inp'), 'w').write(CASES[c]())
        print(c)
