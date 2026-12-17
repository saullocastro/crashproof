r"""Abaqus/Explicit decks of the DCB and ENF strips of ``strips.py`` with cohesive surfaces.

Same mesh as ``strips.build`` (one S4R across the width, mid-surface nodes at z = -+h/2, the
shell thickness puts the two contact surfaces at z = 0), elastic arms (E = 70, nu = 0), the
bonded region x >= a0 in general contact (Abaqus/Explicit allows surface-based cohesive behaviour
only there, not in contact pairs), pure master-slave (secondary = bottom of the upper arm, main =
top of the lower arm, node to surface), with ``*Cohesive Behavior`` (K = 100),
``*Damage Initiation, criterion=QUADS`` and ``*Damage Evolution, type=ENERGY, mixed mode
behavior=BK, power=2`` (the law of ``strips.LAW``) assigned to the bonded surfaces and
frictionless contact elsewhere (the precrack). Same boundary conditions and smooth-step displacement over T = 10 ms.

    python3 verif/crash/cohesive_contact/abaqus_decks.py <outdir> [dx]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
E, NU, RHO, H0, b, LT = 70., 0., 2.7e-6, 3., 5., 100.
LAW = dict(EN=100., ES=100., TN=0.03, TS=0.04, GIC=0.5e-3, GIIC=1.0e-3, eta=2.)
A0 = dict(dcb=30., enf=35.)
DMAX = dict(dcb=6., enf=2.5)


def ids(lst):
    s = [str(i) for i in lst]
    return '\n'.join(', '.join(s[k:k + 16]) for k in range(0, len(s), 16))


def deck(case, dx=1.0, T=10., geom='mid', K=None, h=H0, TN=None, TS=None, dmax=None):
    nx = int(round(LT / dx))
    xs = np.linspace(0., LT, nx + 1)
    a0 = A0[case]
    nid = lambda arm, j, i: 1 + arm * 2 * (nx + 1) + j * (nx + 1) + i
    eid = lambda arm, i: 1 + arm * nx + i
    L = ['*Heading', '%s strip, S4R layers, cohesive surfaces' % case, '*Node']
    zz = ((0, 0.), (1, 0.)) if geom == 'offset' else ((0, -h / 2), (1, h / 2))
    for arm, z in zz:
        for j, y in enumerate((0., b)):
            for i, x in enumerate(xs):
                L.append('%d, %.10g, %.10g, %.10g' % (nid(arm, j, i), x, y, z))
    L.append('*Element, type=S4R, elset=ARMS')
    for arm in (0, 1):
        for i in range(nx):
            L.append('%d, %d, %d, %d, %d' % (eid(arm, i), nid(arm, 0, i), nid(arm, 0, i + 1),
                                             nid(arm, 1, i + 1), nid(arm, 1, i)))
    bond = [i for i in range(nx) if xs[i] >= a0 - 1e-9]
    pre = [i for i in range(nx) if xs[i] < a0 - 1e-9]
    L += ['*Elset, elset=LOWB', ids([eid(0, i) for i in bond]),
          '*Elset, elset=UPB', ids([eid(1, i) for i in bond]),
          '*Elset, elset=LOWP', ids([eid(0, i) for i in pre]),
          '*Elset, elset=UPP', ids([eid(1, i) for i in pre]),
          '*Nset, nset=ALLN, generate', '1, %d, 1' % (4 * (nx + 1)),
          '*Elset, elset=ARM0, generate', '1, %d, 1' % nx,
          '*Elset, elset=ARM1, generate', '%d, %d, 1' % (nx + 1, 2 * nx)]
    if geom == 'offset':
        L += ['*Shell Section, elset=ARM0, material=AL, offset=SPOS', '%g, 5' % h,
              '*Shell Section, elset=ARM1, material=AL, offset=SNEG', '%g, 5' % h]
    else:
        L += ['*Shell Section, elset=ARMS, material=AL', '%g, 5' % h]
    L += [
          '*Material, name=AL', '*Density', '%g,' % RHO, '*Elastic', '%g, %g' % (E, NU),
          '*Surface, type=ELEMENT, name=S_UPB', 'UPB, SNEG',
          '*Surface, type=ELEMENT, name=S_LOWB', 'LOWB, SPOS',
          '*Surface, type=ELEMENT, name=S_UPP', 'UPP, SNEG',
          '*Surface, type=ELEMENT, name=S_LOWP', 'LOWP, SPOS',
          '*Surface, type=ELEMENT, name=S_UP', 'UPB, SNEG', 'UPP, SNEG',
          '*Surface, type=ELEMENT, name=S_LOW', 'LOWB, SPOS', 'LOWP, SPOS',
          '*Surface Interaction, name=COH',
          '*Cohesive Behavior',
          '%g, %g, %g' % ((LAW['EN'], LAW['ES'], LAW['ES']) if K is None else (K, K, K)),
          '*Damage Initiation, criterion=QUADS',
          '%g, %g, %g' % (TN or LAW['TN'], TS or LAW['TS'], TS or LAW['TS']),
          '*Damage Evolution, type=ENERGY, softening=LINEAR, mixed mode behavior=BK, power=%g' % LAW['eta'],
          '%g, %g, %g' % (LAW['GIC'], LAW['GIIC'], LAW['GIIC']),
          '*Surface Interaction, name=FRL',
          '*Amplitude, name=RAMP, definition=SMOOTH STEP', '0., 0., %g, 1.' % T]
    if case == 'dcb':
        tipU = [nid(1, j, 0) for j in (0, 1)]
        tipL = [nid(0, j, 0) for j in (0, 1)]
        endN = [nid(a, j, nx) for a in (0, 1) for j in (0, 1)]
        L += ['*Nset, nset=TIPU', ids(tipU), '*Nset, nset=TIPL', ids(tipL), '*Nset, nset=ENDN', ids(endN)]
        bc = ['ALLN, 2, 2', 'ALLN, 4, 4', 'ALLN, 6, 6', 'ENDN, ENCASTRE']
        D = dmax or DMAX[case]
        disp = ['TIPU, 3, 3, %g' % (D / 2), 'TIPL, 3, 3, %g' % (-D / 2)]
        hist = ['*Node Output, nset=TIPU', 'RF3, U3', '*Node Output, nset=TIPL', 'RF3, U3']
    else:
        im = nx // 2
        L += ['*Nset, nset=LOADN', ids([nid(1, j, im) for j in (0, 1)]),
              '*Nset, nset=RIGHT', ids([nid(0, j, nx) for j in (0, 1)]),
              '*Nset, nset=LEFT', ids([nid(0, j, 0) for j in (0, 1)])]
        bc = ['ALLN, 2, 2', 'ALLN, 4, 4', 'ALLN, 6, 6', 'RIGHT, 1, 1', 'RIGHT, 3, 3', 'LEFT, 3, 3']
        disp = ['LOADN, 3, 3, %g' % (-(dmax or DMAX[case]))]
        hist = ['*Node Output, nset=LOADN', 'RF3, U3']
    L += ['*Boundary'] + bc
    if geom == 'clear':
        L += ['*Contact Initialization Data, name=CI, initial clearance=0., search above=%g' % (1.2 * h)]
    L += ['*Step, name=load, nlgeom=YES', '*Dynamic, Explicit', ', %g' % T,
          '*Contact', '*Contact Inclusions', 'S_UP, S_LOW']
    if geom == 'clear':
        # mid-surface nodes; contact surfaces on the mid-surfaces without thickness, the gap h
        # treated as closed (initial clearance 0) without moving the nodes
        L += ['*Surface Property Assignment, property=THICKNESS', 'S_UP, 1e-6', 'S_LOW, 1e-6',
              '*Contact Initialization Assignment', 'S_UP, S_LOW, CI']
    if geom == 'offset':
        # contact surfaces on the reference (interface) surfaces, no thickness
        L += ['*Surface Property Assignment, property=THICKNESS', 'S_UP, 1e-6', 'S_LOW, 1e-6',
              '*Surface Property Assignment, property=OFFSET FRACTION', 'S_UP, 0.', 'S_LOW, 0.']
    L += [
          '*Contact Property Assignment', ' , , FRL', 'S_UPB, S_LOWB, COH',
          '*Contact Formulation, type=PURE MASTER-SLAVE', 'S_UP, S_LOW, SLAVE']
    L += ['*Boundary, type=DISPLACEMENT, amplitude=RAMP'] + disp
    L += ['*Output, history, time interval=%g' % (T / 1000.)] + hist + [
        '*Energy Output', 'ALLIE, ALLSE, ALLDMD, ALLWK, ALLKE, ALLCD, ALLFD, ALLPD, ALLAE, ALLVD, ETOTAL',
        '*Output, field, number intervals=10', '*Node Output', 'U, RF',
        '*Element Output', 'S, SF',
        '*Contact Output', 'CSTRESS, CSDMG, CSQUADSCRT, CSMAXSCRT',
        '*End Step']
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    out = sys.argv[1]
    for name, case, kw in (('dcb_h15', 'dcb', dict(h=1.5, TN=0.005, TS=0.008, dmax=15.)),
                           ('enf_h15', 'enf', dict(h=1.5, TN=0.005, TS=0.008, dmax=6.)),
                           # stiff penalty, short run: does the cohesive stiffness enter the
                           # stable increment of Abaqus/Explicit? (read the .sta)
                           ('dcb_k1e4', 'dcb', dict(K=1e4, T=0.05, geom='offset'))):
        d = os.path.join(out, name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, name + '.inp'), 'w') as f:
            f.write(deck(case, 3.125 if 'h15' in name else 1.0, **kw))
