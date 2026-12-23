r"""Decks of the bolted lap joint (pretension verification, crashproof gap #10)

Two steel plates (S4R, t = 2 mm) overlap 20 x 20 mm; one bolt (B31, d = 8 mm, 4 elements)
between two square washers (S4R, 10 x 10 mm, t = 2 mm) joined to the bolt ends by kinematic
couplings. Friction 0.2 on the three interfaces (washer-A, A-B, B-washer). Plate A is clamped at
x = 0; plate B is pulled at x = 100. Units mm, N, t, s.

Writes
- lap_std.inp: Abaqus/Standard, step 1 *STATIC pretension 10 kN (*PRE-TENSION SECTION + *CLOAD),
  step 2 *BOUNDARY, FIXED on the pre-tension node and pull U1 = 1 mm (static).
- lap_imp.inp: Abaqus/Explicit, *IMPORT of the Standard state after step 1 and the same pull
  (smooth amplitude over T_PULL).
- lap_xpl.inp: Abaqus/Explicit deck of the same model without the pretension (read by
  crashproof.explicit.from_abaqus; the pretension is added through the API, see run_cp.py).
"""
import numpy as np

T_PULL = 4e-3
H = 2.5
P = 10000.
MU = 0.2


def grid(x0, x1, y0, y1, z, nid0, eid0, h=H):
    nx, ny = int(round((x1 - x0) / h)), int(round((y1 - y0) / h))
    xs, ys = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    nodes = {}
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            nodes[nid0 + j * (nx + 1) + i] = (x, y, z)
    els = {}
    for j in range(ny):
        for i in range(nx):
            n1 = nid0 + j * (nx + 1) + i
            els[eid0 + j * nx + i] = (n1, n1 + 1, n1 + nx + 2, n1 + nx + 1)
    return nodes, els


def model_lines():
    A_n, A_e = grid(0., 60., 0., 20., 1., 1, 1)
    B_n, B_e = grid(40., 100., 0., 20., -1., 1001, 1001)
    WT_n, WT_e = grid(45., 55., 5., 15., 3., 2001, 2001)
    WB_n, WB_e = grid(45., 55., 5., 15., -3., 3001, 3001)
    bolt_n = {4001 + k: (50., 10., -3. + 1.5 * k) for k in range(5)}
    bolt_e = {4001 + k: (4001 + k, 4002 + k) for k in range(4)}
    L = ['*NODE']
    for d in (A_n, B_n, WT_n, WB_n, bolt_n):
        L += ['%d, %.6f, %.6f, %.6f' % ((k,) + v) for k, v in sorted(d.items())]
    for name, els in (('PA', A_e), ('PB', B_e), ('WT', WT_e), ('WB', WB_e)):
        L.append('*ELEMENT, TYPE=S4R, ELSET=%s' % name)
        L += ['%d, %d, %d, %d, %d' % ((k,) + v) for k, v in sorted(els.items())]
    L.append('*ELEMENT, TYPE=B31, ELSET=BOLT')
    L += ['%d, %d, %d' % ((k,) + v) for k, v in sorted(bolt_e.items())]
    L.append('*ELSET, ELSET=BOLTCUT\n4002')
    L.append('*ELSET, ELSET=ALL\nPA, PB, WT, WB, BOLT')
    for name in ('PA', 'PB', 'WT', 'WB'):
        L.append('*SHELL SECTION, ELSET=%s, MATERIAL=STEEL\n2., 5' % name)
    L.append('*BEAM SECTION, ELSET=BOLT, MATERIAL=STEEL, SECTION=CIRC\n4.\n1., 0., 0.')
    L.append('*MATERIAL, NAME=STEEL\n*DENSITY\n7.85e-9\n*ELASTIC\n210000., 0.3')
    clamp = [k for k, v in A_n.items() if v[0] < 1e-9]
    pull = [k for k, v in B_n.items() if v[0] > 100. - 1e-9]
    L.append('*NSET, NSET=CLAMP\n' + ',\n'.join(str(k) for k in clamp))
    L.append('*NSET, NSET=PULL\n' + ',\n'.join(str(k) for k in pull))
    L.append('*NSET, NSET=WTN\n' + ',\n'.join(str(k) for k in WT_n))
    L.append('*NSET, NSET=WBN\n' + ',\n'.join(str(k) for k in WB_n))
    L.append('*NSET, NSET=BTOP\n4005\n*NSET, NSET=BBOT\n4001\n*NSET, NSET=BOLTN\n4001, 4002, 4003, 4004, 4005')
    # surfaces: washer top: SNEG faces down (S4R normal +z: SPOS is the top face)
    L.append('*SURFACE, NAME=S_WT\nWT, SNEG\n*SURFACE, NAME=S_AT\nPA, SPOS')
    L.append('*SURFACE, NAME=S_AB\nPA, SNEG\n*SURFACE, NAME=S_BT\nPB, SPOS')
    L.append('*SURFACE, NAME=S_BB\nPB, SNEG\n*SURFACE, NAME=S_WB\nWB, SPOS')
    L.append('*SURFACE, TYPE=NODE, NAME=N_WT\nWTN\n*SURFACE, TYPE=NODE, NAME=N_WB\nWBN')
    return L, clamp, pull


def couplings():
    return ['*COUPLING, CONSTRAINT NAME=CT, REF NODE=BTOP, SURFACE=N_WT\n*KINEMATIC',
            '*COUPLING, CONSTRAINT NAME=CB, REF NODE=BBOT, SURFACE=N_WB\n*KINEMATIC']


PAIRS = (('S_AT', 'S_WT'), ('S_BT', 'S_AB'), ('S_BB', 'S_WB'))   # (main, secondary)


def contact_std():
    L = ['*SURFACE INTERACTION, NAME=FRIC\n*FRICTION\n%g' % MU]
    for a, b in (('S_AT', 'S_WT'), ('S_BT', 'S_AB'), ('S_BB', 'S_WB')):
        L.append('*CONTACT PAIR, INTERACTION=FRIC, TYPE=SURFACE TO SURFACE\n%s, %s' % (b, a))
    return L


def write_std(path='lap_std.inp'):
    L, clamp, pull = model_lines()
    L = ['*HEADING\nbolted lap joint, Abaqus/Standard: pretension then pull'] + L
    L.append('*NODE\n9999, 50., 10., 0.\n*NSET, NSET=PTN\n9999')
    L.append('*PRE-TENSION SECTION, ELEMENT=4002, NODE=9999')
    L += couplings() + contact_std()
    L.append('*BOUNDARY\nCLAMP, ENCASTRE\nPULL, 1, 6')
    L.append('*RESTART, WRITE, FREQUENCY=1000')
    L.append('*STEP, NLGEOM=YES, INC=1000\n*STATIC, STABILIZE=2e-4\n0.1, 1., 1e-6, 0.1')
    L.append('*CLOAD\n9999, 1, %g' % P)
    out = ['*OUTPUT, FIELD, FREQUENCY=1000',
           '*NODE OUTPUT\nU, UR, RF',
           '*ELEMENT OUTPUT, ELSET=PA\n1, 2, 3, 4, 5\nS, SE',
           '*ELEMENT OUTPUT, ELSET=PB\n1, 2, 3, 4, 5\nS, SE',
           '*ELEMENT OUTPUT, ELSET=WT\n1, 2, 3, 4, 5\nS, SE',
           '*ELEMENT OUTPUT, ELSET=WB\n1, 2, 3, 4, 5\nS, SE',
           '*ELEMENT OUTPUT, ELSET=BOLT\nSF, SM',
           '*OUTPUT, HISTORY, FREQUENCY=1',
           '*NODE OUTPUT, NSET=PTN\nU1, TF1, RF1, CF1',
           '*NODE OUTPUT, NSET=PULL\nU1, RF1',
           '*ELEMENT OUTPUT, ELSET=BOLTCUT\nSF1',
           '*ENERGY OUTPUT\nALLIE, ALLSD, ALLFD, ALLWK']
    # contact state for the hand-over file version 2 (COPEN, CPRESS, CNORMF, CNAREA per
    # secondary node) and the total normal force of each pair through both steps
    out[1:1] = ['*CONTACT OUTPUT\nCSTRESS, CDISP, CFORCE, CNAREA']
    out += ['*CONTACT OUTPUT, SLAVE=%s, MASTER=%s\nCFNM' % (b, a) for a, b in PAIRS]
    L += out + ['*END STEP']
    L.append('*STEP, NLGEOM=YES, INC=2000\n*STATIC, STABILIZE=2e-4\n0.01, 1., 1e-7, 0.01')
    L.append('*BOUNDARY, FIXED\n9999, 1, 1\n*BOUNDARY\nPULL, 1, 1, 1.0')
    L += out + ['*END STEP']
    open(path, 'w').write('\n'.join(L) + '\n')


def write_xpl(path='lap_xpl.inp'):
    L, clamp, pull = model_lines()
    L = ['*HEADING\nbolted lap joint, Abaqus/Explicit deck without pretension (crashproof)'] + L
    L += couplings()
    L.append('*SURFACE INTERACTION, NAME=FRIC\n*FRICTION\n%g' % MU)
    L.append('*AMPLITUDE, NAME=RAMP, DEFINITION=SMOOTH STEP\n0., 0., %g, 1.' % T_PULL)
    L.append('*BOUNDARY\nCLAMP, ENCASTRE\nPULL, 2, 6')
    L.append('*STEP\n*DYNAMIC, EXPLICIT\n, %g' % T_PULL)
    L.append('*BOUNDARY, TYPE=DISPLACEMENT, AMPLITUDE=RAMP\nPULL, 1, 1, 1.0')
    for a, b in (('S_AT', 'S_WT'), ('S_BT', 'S_AB'), ('S_BB', 'S_WB')):
        L.append('*CONTACT PAIR, INTERACTION=FRIC, MECHANICAL CONSTRAINT=PENALTY\n%s, %s' % (b, a))
    L.append('*OUTPUT, HISTORY, TIME INTERVAL=%g\n*NODE OUTPUT, NSET=PULL\nU1, RF1\n*ENERGY OUTPUT\nALLKE, ALLIE, ALLWK, ALLFD' % (T_PULL / 200))
    L.append('*END STEP')
    open(path, 'w').write('\n'.join(L) + '\n')


def write_imp(path='lap_imp.inp'):
    L = ['*HEADING\nbolted lap joint, Abaqus/Explicit import of the Standard preload, then pull']
    L.append('*IMPORT, STEP=1, UPDATE=NO, STATE=YES\nALL')
    ml, clamp, pull = model_lines()
    # node sets and surfaces are not imported (User's Guide 9.2.2): define them again
    L += [x for x in ml if x.startswith(('*NSET', '*SURFACE'))]
    L += couplings()
    L.append('*SURFACE INTERACTION, NAME=FRIC\n*FRICTION\n%g' % MU)
    L.append('*AMPLITUDE, NAME=RAMP, DEFINITION=SMOOTH STEP\n0., 0., %g, 1.' % T_PULL)
    L.append('*BOUNDARY\nCLAMP, ENCASTRE\nPULL, 2, 6')
    L.append('*STEP\n*DYNAMIC, EXPLICIT\n, %g' % T_PULL)
    L.append('*BOUNDARY, TYPE=DISPLACEMENT, AMPLITUDE=RAMP\nPULL, 1, 1, 1.0')
    for a, b in (('S_AT', 'S_WT'), ('S_BT', 'S_AB'), ('S_BB', 'S_WB')):
        L.append('*CONTACT PAIR, INTERACTION=FRIC, MECHANICAL CONSTRAINT=PENALTY\n%s, %s' % (b, a))
    L.append('*OUTPUT, HISTORY, TIME INTERVAL=%g\n*NODE OUTPUT, NSET=PULL\nU1, RF1\n*ELEMENT OUTPUT, ELSET=BOLTCUT\nSF1\n*ENERGY OUTPUT\nALLKE, ALLIE, ALLWK, ALLFD' % (T_PULL / 400))
    L.append('*OUTPUT, FIELD, NUMBER INTERVAL=2\n*NODE OUTPUT\nU\n*ELEMENT OUTPUT, ELSET=BOLT\nSF')
    L.append('*END STEP')
    open(path, 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    write_std()
    write_xpl()
    write_imp()
