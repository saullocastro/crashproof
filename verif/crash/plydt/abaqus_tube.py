r"""Abaqus/Explicit deck of the composite crash tube with the built-in Hashin damage.

Reads the composite tube starter deck (``ctube_0000.rad`` of
``verif/crash/fused/make_composite_tube.py``; units g, mm, ms, so N, MPa, mJ) and writes an
Abaqus input file with the same mesh, boundary conditions and impact as
``verif/crash/fused/tube_plydamage.py`` (deck strengths):

* tube parts 1, 2: S4R, ``*SHELL SECTION, COMPOSITE`` of the 8 plies of ``/PROP/SH_COMP``
  (one section point per ply, as the midpoint plies of crashproof), material 1-direction the
  projection of the global z axis (the ``/PROP/SH_COMP`` reference vector) on the shells;
* ply: ``*ELASTIC, TYPE=LAMINA`` of ``PLY`` of make_composite_tube.py,
  ``*DAMAGE INITIATION, CRITERION=HASHIN`` (alpha = 0, S_T = Y_C/2) and
  ``*DAMAGE EVOLUTION, TYPE=ENERGY`` with ``STRENGTH`` of tube_plydamage.py; Abaqus defaults
  for element deletion (``*SECTION CONTROLS`` only if ``--controls`` is given);
* impactor plate (part 3): rigid (``*RIGID BODY, ELSET``) with the /RBODY/2 added mass on its
  reference node, rotations and x, y fixed, initial velocity of /INIVEL;
* /RBODY/1 (bottom ring, fixed): the bottom nodes fixed (ENCASTRE); /RBODY/3 (top ring):
  ``*RIGID BODY, TIE NSET`` with the /BCS/4 symmetry conditions on its reference node;
  /BCS/3: YSYMM on the symmetry nodes;
* contact: general contact, all exterior, friction 0.25 (TYPE25 of the deck).

History output every ``--hist`` ms: energies (ALLKE, ALLIE, ALLDMD, ALLWK, ALLAE, ALLVD,
ALLFD, ETOTAL) and the stable increment DT; the reaction of the bottom nodes and the impactor
displacement, velocity and reaction. Field output (STATUS, DAMAGE*) ``--nfield`` times.

    python verif/crash/plydt/abaqus_tube.py ctube_0000.rad tube.inp [--tend 2.0] [--controls "..."]
"""
import argparse
import re

import numpy as np

PLY = dict(rho=1.55e-3, E11=120000., E22=8000., NU12=0.3, G12=4500., G23=3000., G31=4500.)
STRENGTH = dict(XT=2000., XC=1200., YT=50., YC=200., SL=80., Gc=(80., 60., 0.5, 1.5))


def parse(path):
    lines = open(path).read().splitlines()
    blocks, cur = [], None
    for ln in lines:
        if ln.startswith('/'):
            cur = [ln.strip(), []]
            blocks.append(cur)
        elif cur is not None and not ln.startswith('#'):
            cur[1].append(ln)
    return blocks


def ints(body):
    return [int(x) for ln in body for x in ln.split()]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('rad')
    ap.add_argument('inp')
    ap.add_argument('--tend', type=float, default=2.0)
    ap.add_argument('--hist', type=float, default=0.002)
    ap.add_argument('--nfield', type=int, default=20)
    ap.add_argument('--npt', type=int, default=1, help='section points per ply')
    ap.add_argument('--controls', default='', help='extra *SECTION CONTROLS parameters, e.g. '
                    '"max degradation=0.99" (default: none, Abaqus defaults)')
    ap.add_argument('--controls-data', default='', help='data lines of *SECTION CONTROLS (use \\n)')
    a = ap.parse_args(argv)
    B = parse(a.rad)
    nodes, shells, grnod, props, parts, rb = {}, {}, {}, {}, {}, {}
    for kw, body in B:
        k = kw.split('/')
        if kw == '/NODE':
            for ln in body:
                f = ln.split()
                nodes[int(f[0])] = [float(x) for x in f[1:4]]
        elif k[1] == 'SHELL' and len(k) > 2:
            shells[int(k[2])] = [[int(x) for x in ln.split()] for ln in body if ln.strip()]
        elif k[1] == 'GRNOD':
            grnod[int(k[3])] = ints(body[1:])
        elif k[1] == 'PROP':
            props[int(k[3])] = (k[2], body)
        elif k[1] == 'PART':
            parts[int(k[2])] = [int(x) for x in body[1].split()]
        elif k[1] == 'RBODY':
            f = body[1].split()
            rb[int(k[2])] = dict(ref=int(f[0]), mass=float(f[4]), grnod=int(f[5]))
    X = np.array([nodes[n] for n in sorted(nodes)])
    print('nodes %d, z %.3f..%.3f; shells per part %s' % (len(nodes), X[:, 2].min(), X[:, 2].max(),
                                                            {p: len(v) for p, v in shells.items()}))
    for g in (3, 7):
        z = np.array([nodes[n][2] for n in grnod[g]])
        print('grnod %d: %d nodes, z %.3f..%.3f' % (g, len(z), z.min(), z.max()))
    S = STRENGTH
    o = ['*HEADING', 'composite crash tube (ctube), Hashin plies, crashproof cp_ply_dtcollapse reference',
         '** units g, mm, ms: N, MPa, mJ', '*NODE']
    o += ['%d, %.10g, %.10g, %.10g' % (n, *nodes[n]) for n in sorted(nodes)]
    for p, els in shells.items():
        o.append('*ELEMENT, TYPE=S4R, ELSET=P%d' % p)
        o += ['%d, %d, %d, %d, %d' % tuple(e) for e in els]
    o.append('*ELSET, ELSET=TUBE')
    o.append('P1, P2')
    for g, ns in grnod.items():
        o.append('*NSET, NSET=G%d' % g)
        o += [', '.join(str(x) for x in ns[i:i + 12]) for i in range(0, len(ns), 12)]
    o += ['*ORIENTATION, NAME=ORI', '0., 0., 1., 1., 0., 0.', '3, 0.']
    ctl = ''
    if a.controls or a.controls_data:
        o.append('*SECTION CONTROLS, NAME=SC%s' % ((', ' + a.controls) if a.controls else ''))
        if a.controls_data:
            o += a.controls_data.split('\\n')
        ctl = ', CONTROLS=SC'
    for p in (1, 2):
        kind, body = props[parts[p][0]]
        data = [ln for ln in body[1:]]
        t = float(data[2].split()[2])
        ang = [float(x) for ln in data[4:] for x in ln.split()]
        o.append('*SHELL SECTION, ELSET=P%d, COMPOSITE, ORIENTATION=ORI%s' % (p, ctl))
        o += ['%.8g, %d, PLY, %g' % (t / len(ang), a.npt, x) for x in ang]
    # impactor plate: rigid, its own section for the mass
    kind, body = props[parts[3][0]]
    t3 = float(body[3].split()[2])
    o += ['*SHELL SECTION, ELSET=P3, MATERIAL=ALU', '%g, 5' % t3,
          '*MATERIAL, NAME=ALU', '*DENSITY', '0.0027', '*ELASTIC', '70000., 0.3',
          '*MATERIAL, NAME=PLY', '*DENSITY', '%g' % PLY['rho'], '*ELASTIC, TYPE=LAMINA',
          '%g, %g, %g, %g, %g, %g' % (PLY['E11'], PLY['E22'], PLY['NU12'], PLY['G12'], PLY['G31'], PLY['G23']),
          '*DAMAGE INITIATION, CRITERION=HASHIN, ALPHA=0',
          '%g, %g, %g, %g, %g, %g' % (S['XT'], S['XC'], S['YT'], S['YC'], S['SL'], 0.5 * S['YC']),
          '*DAMAGE EVOLUTION, TYPE=ENERGY, SOFTENING=LINEAR', '%g, %g, %g, %g' % S['Gc']]
    r2 = rb[2]
    o += ['*RIGID BODY, REF NODE=%d, ELSET=P3' % r2['ref'],
          '*ELEMENT, TYPE=MASS, ELSET=IMPMASS', '900001, %d' % r2['ref'],
          '*MASS, ELSET=IMPMASS', '%g' % r2['mass']]
    r3 = rb[3]
    o += ['*RIGID BODY, REF NODE=%d, TIE NSET=G%d' % (r3['ref'], r3['grnod'])]
    o += ['*NSET, NSET=IMPREF', str(r2['ref']), '*NSET, NSET=TOPREF', str(r3['ref'])]
    o += ['*BOUNDARY', 'G%d, ENCASTRE' % rb[1]['grnod'],
          'IMPREF, 1, 2', 'IMPREF, 4, 6',
          'G2, YSYMM', 'TOPREF, YSYMM',
          '*INITIAL CONDITIONS, TYPE=VELOCITY']
    vel = [b for b in B if b[0].startswith('/INIVEL')][0][1][1].split()
    vz, g4 = float(vel[2]), int(vel[3])
    o += ['IMPREF, 3, %g' % vz]   # the rigid impactor: its reference node
    o += ['*SURFACE INTERACTION, NAME=FRIC', '*FRICTION', '0.25',
          '*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', %g' % a.tend,
          '*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR', '*CONTACT PROPERTY ASSIGNMENT', ' , , FRIC',
          '*OUTPUT, HISTORY, TIME INTERVAL=%g' % a.hist,
          '*ENERGY OUTPUT', 'ALLKE, ALLIE, ALLSE, ALLDMD, ALLWK, ALLAE, ALLVD, ALLFD, ALLCD, ETOTAL',
          '*NODE OUTPUT, NSET=IMPREF', 'U3, V3, RF3',
          '*NODE OUTPUT, NSET=TOPREF', 'U3, V3',
          '*NODE OUTPUT, NSET=G%d' % rb[1]['grnod'], 'RF3',
          '*OUTPUT, FIELD, NUMBER INTERVALS=%d' % a.nfield,
          '*NODE OUTPUT', 'U',
          '*ELEMENT OUTPUT, ELSET=TUBE', 'STATUS, DAMAGEFT, DAMAGEFC, DAMAGEMT, DAMAGEMC, DAMAGESHR, EDT, ELEN',
          '*END STEP']
    open(a.inp, 'w').write('\n'.join(o) + '\n')
    print('wrote', a.inp)


if __name__ == '__main__':
    main()
