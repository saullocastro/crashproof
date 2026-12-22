r"""Abaqus/Explicit decks of the ductile-damage and adiabatic Johnson-Cook verification.

    python3 verif/crash/ductile/decks.py [outdir [case ...]]   # default ~/work/runs_cp_ductile/abaqus

Units mm, tonne, s, N, MPa, K. Every deck is read unchanged by ``model_from_abaqus`` and run by
``compare.py``. Cases (C3D8R unless noted):

single elements, uniaxial tension (z) of a cube of side L with symmetry planes x = y = z = 0
  ``t_dl1``, ``t_dl2``  ductile, displacement, linear (u_f = 0.05 mm), L = 1 and 2 mm
  ``t_de1``             ductile, displacement, exponential (u_f = 0.08 mm, alpha = 5)
  ``t_el1``, ``t_el2``  ductile, energy, linear (G_f = 10 N/mm), L = 1 and 2 mm
  ``t_ee1``             ductile, energy, exponential, MAX DEGRADATION = 0.95
  ``t_rate``            ductile with two strain-rate tables, energy linear
  ``t_long``            1 x 1 x 3 mm element (characteristic length), energy linear
  ``t_visc``            ``t_el1`` with viscous regularisation (2e-5 s)
  ``t_jc``              Johnson-Cook initiation (d1..d4), Johnson-Cook hardening, displacement
  ``sh_el1``            S4R, 5 points, in-plane tension, ductile + energy linear
single elements, other paths
  ``s_dl1``             simple shear (all nodes prescribed), shear criterion (k_s = 0.3),
                        displacement, linear
  ``s_both``            simple shear, shear + ductile criteria (maximum degradation)
  ``c_dl1``             uniaxial compression, ductile, displacement, linear
adiabatic Johnson-Cook
  ``a_jc``              compression at 1e4 /s, m = 1, eta = 0.9, no damage
  ``a_jcd``             tension at 1e4 /s, adiabatic, Johnson-Cook initiation with d5
  ``taylor``            square bar 5 x 5 x 25 mm (quarter), 200 m/s on a frictionless wall
  ``taylor_iso``        the same with m = 0 (heating computed, no thermal softening)
  ``taylor_f``          ``taylor`` with 0.25 mm elements
notched flat specimen (1/8 symmetry, 2 mm thick, 10 mm wide, Gaussian notch 1.5 mm deep)
  ``notch_c``, ``notch_f``  element size 0.5 and 0.25 mm, ductile + energy linear
  ``bar_c``                 the same without the notch (diagnosis of notch_c)
notched flat sheet (quarter model of S4R, 1 mm thick, the same notch)
  ``nsh_c``, ``nsh_f``      element size 0.5 and 0.25 mm, ductile + energy linear
"""
import os
import sys

import numpy as np

OUT = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '~/work/runs_cp_ductile/abaqus')

TAB_PLASTIC = """*Plastic
300., 0.
400., 0.1
460., 0.3
520., 1.0
"""
JC_PLASTIC = """*Plastic, hardening=JOHNSON COOK
300., 450., 0.35, 0., 1800., 293.
"""
JC_PLASTIC_T = """*Plastic, hardening=JOHNSON COOK
300., 450., 0.35, 1.0, 1800., 293.
"""
DUCTILE = """*Damage Initiation, criterion=DUCTILE
1.0, -0.4
0.6, 0.0
0.3, 0.3333
0.2, 0.7
"""
DUCTILE_RATE = """*Damage Initiation, criterion=DUCTILE
1.0, -0.4, 1.
0.6, 0.0, 1.
0.3, 0.3333, 1.
0.2, 0.7, 1.
1.2, -0.4, 1000.
0.8, 0.0, 1000.
0.45, 0.3333, 1000.
0.3, 0.7, 1000.
"""
SHEAR = """*Damage Initiation, criterion=SHEAR, ks=0.3
0.6, 1.5
0.4, 2.0
"""
JC_INIT = """*Damage Initiation, criterion=JOHNSON COOK
0.05, 0.8, -1.5, 0.02, 0., 1800., 293., 1.
"""
JC_INIT_T = """*Damage Initiation, criterion=JOHNSON COOK
0.05, 0.8, -1.5, 0.02, 2.0, 1800., 293., 1.
"""
EVOL = {
    'dl': "*Damage Evolution, type=DISPLACEMENT, softening=LINEAR\n0.05,\n",
    'de': "*Damage Evolution, type=DISPLACEMENT, softening=EXPONENTIAL\n0.08, 5.\n",
    'el': "*Damage Evolution, type=ENERGY, softening=LINEAR\n10.,\n",
    'ee': "*Damage Evolution, type=ENERGY, softening=EXPONENTIAL\n10.,\n",
}
THERMAL = """*Specific Heat
4.5e+08,
*Inelastic Heat Fraction
0.9,
"""


def material(plastic, damage='', thermal=False):
    return ('*Material, name=M\n*Density\n7.85e-09,\n*Elastic\n200000., 0.3\n' + plastic + damage
            + (THERMAL if thermal else ''))


def amp(T):
    return '*Amplitude, name=RAMP\n0., 0., %g, 1.\n' % T


def cube(L=(1., 1., 1.)):
    a, b, c = L
    X = [(0, 0, 0), (a, 0, 0), (a, b, 0), (0, b, 0), (0, 0, c), (a, 0, c), (a, b, c), (0, b, c)]
    return X


def write(case, text):
    d = os.path.join(OUT, case)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, case + '.inp'), 'w') as f:
        f.write(text)


def single(case, title, mat, load='tension', L=(1., 1., 1.), d=0.5, T=1e-3, controls='', adiabatic=False,
           elout='S, PEEQ, SDEG, STATUS, DMICRT', temp0=None, skew=0.):
    X = cube(L)
    if skew:        # trapezoid: the x = L nodes of the top face moved by skew in x
        X = [(x[0] + skew if (x[0] > 0. and x[2] > 0.) else x[0], x[1], x[2]) for x in X]
    s = ['*Heading\n** %s: %s\n' % (case, title)]
    s.append('*Section Controls, name=SC, hourglass=ENHANCED, element deletion=YES%s\n' % controls)
    s.append('*Node\n' + ''.join('%d, %g, %g, %g\n' % ((i + 1,) + x) for i, x in enumerate(X)))
    s.append('*Element, type=C3D8R, elset=E\n1, 1, 2, 3, 4, 5, 6, 7, 8\n')
    s.append('*Solid Section, elset=E, material=M, controls=SC\n,\n')
    s.append('*Nset, nset=ALL\n1, 2, 3, 4, 5, 6, 7, 8\n')
    s.append('*Nset, nset=X0\n1, 4, 5, 8\n*Nset, nset=Y0\n1, 2, 5, 6\n*Nset, nset=Z0\n1, 2, 3, 4\n')
    s.append('*Nset, nset=Z1\n5, 6, 7, 8\n')
    s.append(mat)
    s.append(amp(T))
    if temp0 is not None:
        s.append('*Initial Conditions, type=TEMPERATURE\nALL, %g\n' % temp0)
    s.append('*Step, name=load, nlgeom=YES\n*Dynamic, Explicit%s\n, %g\n'
             % (', adiabatic' if adiabatic else '', T))
    s.append('*Bulk Viscosity\n0.06, 1.2\n')
    if load == 'tension' or load == 'compression':
        s.append('*Boundary\nX0, 1, 1\nY0, 2, 2\nZ0, 3, 3\n')
        s.append('*Boundary, amplitude=RAMP\nZ1, 3, 3, %g\n' % (d if load == 'tension' else -d))
        hist = '*Node Output, nset=Z1\nRF3, U3\n'
    elif load == 'pstrain':
        s.append('*Boundary\nX0, 1, 1\nALL, 2, 2\nZ0, 3, 3\n')
        s.append('*Boundary, amplitude=RAMP\nZ1, 3, 3, %g\n' % d)
        hist = '*Node Output, nset=Z1\nRF3, U3\n'
    elif load == 'ustrain':
        # uniaxial strain: lateral faces held, high triaxiality (volumetric strain in the damage)
        s.append('*Boundary\nALL, 1, 2\nZ0, 3, 3\n')
        s.append('*Boundary, amplitude=RAMP\nZ1, 3, 3, %g\n' % d)
        hist = '*Node Output, nset=Z1\nRF3, U3\n'
    elif load == 'triax':
        # triaxial stretch: z by d, x and y by d/2 (every node prescribed)
        s.append('*Nset, nset=X1\n2, 3, 6, 7\n*Nset, nset=Y1\n3, 4, 7, 8\n')
        s.append('*Boundary\nX0, 1, 1\nY0, 2, 2\nZ0, 3, 3\n')
        s.append('*Boundary, amplitude=RAMP\nZ1, 3, 3, %g\nX1, 1, 1, %g\nY1, 2, 2, %g\n' % (d, d / 2, d / 2))
        hist = '*Node Output, nset=Z1\nRF3, U3\n'
    elif load == 'shear':
        # homogeneous simple shear: every node prescribed (no hourglass mode of the element)
        s.append('*Boundary\nZ0, 1, 3\nZ1, 2, 3\n')
        s.append('*Boundary, amplitude=RAMP\nZ1, 1, 1, %g\n' % d)
        hist = '*Node Output, nset=Z1\nRF1, U1, U3\n'
    s.append('*Output, field, number interval=20\n*Element Output, elset=E\n%s\n' % elout)
    s.append('*Output, history, time interval=%g\n' % (T / 400.))
    s.append(hist)
    s.append('*Element Output, elset=E\n%s\n' % elout)
    s.append('*Energy Output\nALLIE, ALLKE, ALLWK, ALLPD, ALLDMD, ALLSE, ALLVD\n*End Step\n')
    write(case, ''.join(s))


def shell_single(case, title, mat, d=0.5, T=1e-3):
    s = ['*Heading\n** %s: %s\n' % (case, title)]
    s.append('*Section Controls, name=SC, hourglass=ENHANCED, element deletion=YES\n')
    s.append('*Node\n1, 0, 0, 0\n2, 1, 0, 0\n3, 1, 1, 0\n4, 0, 1, 0\n')
    s.append('*Element, type=S4R, elset=E\n1, 1, 2, 3, 4\n')
    s.append('*Shell Section, elset=E, material=M, controls=SC\n0.5, 5\n')
    s.append('*Nset, nset=ALL\n1, 2, 3, 4\n*Nset, nset=X0\n1, 4\n*Nset, nset=Y0\n1, 2\n'
             '*Nset, nset=X1\n2, 3\n')
    s.append(mat)
    s.append(amp(T))
    s.append('*Step, name=load, nlgeom=YES\n*Dynamic, Explicit\n, %g\n' % T)
    s.append('*Boundary\nX0, 1, 1\nY0, 2, 2\nALL, 3, 6\n')
    s.append('*Boundary, amplitude=RAMP\nX1, 1, 1, %g\n' % d)
    s.append('*Output, field, number interval=20\n*Element Output, elset=E\nS, PEEQ, SDEG, STATUS, DMICRT\n')
    s.append('*Output, history, time interval=%g\n' % (T / 400.))
    s.append('*Node Output, nset=X1\nRF1, U1\n')
    s.append('*Element Output, elset=E\nS, PEEQ, SDEG, STATUS, DMICRT\n')
    s.append('*Energy Output\nALLIE, ALLKE, ALLWK, ALLPD, ALLDMD, ALLSE, ALLVD\n*End Step\n')
    write(case, ''.join(s))


def brick_mesh(xs, ys, zs, xmap=None):
    r"""Structured hexahedra on the grid xs x ys x zs; ``xmap(x, y)`` moves the x coordinates"""
    nx, ny, nz = len(xs), len(ys), len(zs)
    nid = np.arange(1, nx * ny * nz + 1).reshape(nz, ny, nx)
    X = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                x = xs[i] if xmap is None else xmap(xs[i], ys[j])
                X.append((x, ys[j], zs[k]))
    E = []
    for k in range(nz - 1):
        for j in range(ny - 1):
            for i in range(nx - 1):
                E.append((nid[k, j, i], nid[k, j, i + 1], nid[k, j + 1, i + 1], nid[k, j + 1, i],
                          nid[k + 1, j, i], nid[k + 1, j, i + 1], nid[k + 1, j + 1, i + 1],
                          nid[k + 1, j + 1, i]))
    return np.array(X), E, nid


def _sets(nid, names):
    out = []
    for name, sel in names:
        ids = np.sort(sel(nid).ravel())
        out.append('*Nset, nset=%s\n' % name)
        for a in range(0, len(ids), 12):
            out.append(', '.join(str(int(i)) for i in ids[a:a + 12]) + '\n')
    return ''.join(out)


def notch(case, h, T=2e-3, d=1.5, depth=1.5):
    W2, L2, t2, b = 5., 15., 1., 2.
    nx, ny, nz = int(round(W2 / h)), int(round(L2 / h)), int(round(t2 / h))
    xs, ys, zs = np.linspace(0, 1, nx + 1), np.linspace(0, L2, ny + 1), np.linspace(0, t2, nz + 1)
    X, E, nid = brick_mesh(xs, ys, zs, xmap=lambda u, y: u * (W2 - depth * np.exp(-(y / b) ** 2)))
    s = ['*Heading\n** %s: flat notched specimen, 1/8 model, h = %g mm\n' % (case, h)]
    s.append('*Section Controls, name=SC, hourglass=ENHANCED, element deletion=YES\n')
    s.append('*Node\n' + ''.join('%d, %.9g, %.9g, %.9g\n' % (i + 1, x[0], x[1], x[2])
                                 for i, x in enumerate(X)))
    s.append('*Element, type=C3D8R, elset=E\n' + ''.join(
        '%d, %s\n' % (i + 1, ', '.join(str(int(n)) for n in e)) for i, e in enumerate(E)))
    s.append('*Solid Section, elset=E, material=M, controls=SC\n,\n')
    s.append(_sets(nid, [('X0', lambda n: n[:, :, 0]), ('Y0', lambda n: n[:, 0, :]),
                         ('Z0', lambda n: n[0, :, :]), ('Y1', lambda n: n[:, -1, :])]))
    s.append(material(TAB_PLASTIC, DUCTILE + EVOL['el']))
    s.append('*Amplitude, name=RAMP, definition=SMOOTH STEP\n0., 0., %g, 1.\n' % T)
    s.append('*Step, name=load, nlgeom=YES\n*Dynamic, Explicit\n, %g\n*Bulk Viscosity\n0.06, 1.2\n' % T)
    s.append('*Boundary\nX0, 1, 1\nY0, 2, 2\nZ0, 3, 3\n*Boundary, amplitude=RAMP\nY1, 2, 2, %g\n' % d)
    s.append('*Output, field, number interval=10\n*Element Output, elset=E\nS, PEEQ, SDEG, STATUS, DMICRT\n')
    s.append('*Output, history, time interval=%g\n*Node Output, nset=Y1\nRF2, U2\n' % (T / 300.))
    s.append('*Energy Output\nALLIE, ALLKE, ALLWK, ALLPD, ALLDMD, ALLSE, ALLVD\n*End Step\n')
    write(case, ''.join(s))


def notch_shell(case, h, T=2e-3, d=1.5):
    r"""Flat notched sheet, quarter model of S4R (1 mm thick, 5 points), in-plane tension"""
    W2, L2, depth, b = 5., 15., 1.5, 2.
    nx, ny = int(round(W2 / h)), int(round(L2 / h))
    nid = np.arange(1, (nx + 1) * (ny + 1) + 1).reshape(ny + 1, nx + 1)
    X = []
    for j in range(ny + 1):
        y = L2 * j / ny
        for i in range(nx + 1):
            X.append((i / nx * (W2 - depth * np.exp(-(y / b) ** 2)), y))
    E = [(nid[j, i], nid[j, i + 1], nid[j + 1, i + 1], nid[j + 1, i])
         for j in range(ny) for i in range(nx)]
    s = ['*Heading\n** %s: flat notched sheet, quarter model of S4R, h = %g mm\n' % (case, h)]
    s.append('*Node\n' + ''.join('%d, %.9g, %.9g, 0.\n' % (k + 1, x, y) for k, (x, y) in enumerate(X)))
    s.append('*Element, type=S4R, elset=E\n' + ''.join(
        '%d, %s\n' % (k + 1, ', '.join(str(int(n)) for n in e)) for k, e in enumerate(E)))
    s.append('*Shell Section, elset=E, material=M\n1.0, 5\n')
    s.append(_sets(nid[None], [('ALL', lambda n: n), ('X0', lambda n: n[:, :, 0]),
                               ('Y0', lambda n: n[:, 0, :]), ('Y1', lambda n: n[:, -1, :])]))
    s.append(material(TAB_PLASTIC, DUCTILE + EVOL['el']))
    s.append('*Amplitude, name=RAMP, definition=SMOOTH STEP\n0., 0., %g, 1.\n' % T)
    s.append('*Step, name=load, nlgeom=YES\n*Dynamic, Explicit\n, %g\n' % T)
    s.append('*Boundary\nALL, 3, 5\nX0, 1, 1\nX0, 6, 6\nY0, 2, 2\nY0, 6, 6\n'
             '*Boundary, amplitude=RAMP\nY1, 2, 2, %g\n' % d)
    s.append('*Output, field, number interval=10\n*Element Output, elset=E\nS, PEEQ, SDEG, STATUS\n')
    s.append('*Output, history, time interval=%g\n*Node Output, nset=Y1\nRF2, U2\n' % (T / 300.))
    s.append('*Energy Output\nALLIE, ALLKE, ALLWK, ALLPD, ALLDMD, ALLSE, ALLVD\n*End Step\n')
    write(case, ''.join(s))


def taylor(case, h=0.5, v0=2.0e5, T=4e-5, softening=True):
    a2, Lb = 2.5, 25.
    n, nl = int(round(a2 / h)), int(round(Lb / h))
    X, E, nid = brick_mesh(np.linspace(0, a2, n + 1), np.linspace(0, a2, n + 1),
                           np.linspace(0, Lb, nl + 1))
    s = ['*Heading\n** %s: square Taylor bar, quarter, %g mm/s on a frictionless wall\n' % (case, v0)]
    s.append('*Section Controls, name=SC, hourglass=ENHANCED\n')
    s.append('*Node\n' + ''.join('%d, %.9g, %.9g, %.9g\n' % (i + 1, x[0], x[1], x[2])
                                 for i, x in enumerate(X)))
    s.append('*Element, type=C3D8R, elset=E\n' + ''.join(
        '%d, %s\n' % (i + 1, ', '.join(str(int(m)) for m in e)) for i, e in enumerate(E)))
    s.append('*Elset, elset=EBOT\n%d\n' % (1,))
    s.append('*Solid Section, elset=E, material=M, controls=SC\n,\n')
    s.append(_sets(nid, [('ALL', lambda m: m), ('X0', lambda m: m[:, :, 0]),
                         ('Y0', lambda m: m[:, 0, :]), ('Z0', lambda m: m[0, :, :]),
                         ('TOP', lambda m: m[-1, :, :]), ('CORNER', lambda m: m[:1, -1:, -1:])]))
    s.append(material(JC_PLASTIC_T if softening else JC_PLASTIC, thermal=True))
    s.append('*Initial Conditions, type=TEMPERATURE\nALL, 293.\n')
    s.append('*Initial Conditions, type=VELOCITY\nALL, 3, %g\n' % (-v0))
    s.append('*Step, name=impact, nlgeom=YES\n*Dynamic, Explicit, adiabatic\n, %g\n'
             '*Bulk Viscosity\n0.06, 1.2\n' % T)
    s.append('*Boundary\nX0, 1, 1\nY0, 2, 2\nZ0, 3, 3\n')
    s.append('*Output, field, number interval=4\n*Element Output, elset=E\nS, PEEQ, TEMP\n'
             '*Node Output\nU\n')
    s.append('*Output, history, time interval=%g\n*Node Output, nset=TOP\nU3\n'
             '*Node Output, nset=CORNER\nU1, U2\n*Node Output, nset=Z0\nRF3\n'
             '*Element Output, elset=EBOT\nPEEQ, TEMP\n' % (T / 200.))
    s.append('*Energy Output\nALLIE, ALLKE, ALLWK, ALLPD, ALLDMD, ALLSE, ALLVD\n*End Step\n')
    write(case, ''.join(s))


def main():
    D, E = DUCTILE, EVOL
    single('t_dl1', 'tension, ductile, displacement linear', material(TAB_PLASTIC, D + E['dl']))
    single('t_dl2', 'tension L = 2, ductile, displacement linear', material(TAB_PLASTIC, D + E['dl']),
           L=(2., 2., 2.), d=1.0)
    single('t_de1', 'tension, ductile, displacement exponential', material(TAB_PLASTIC, D + E['de']))
    single('t_el1', 'tension, ductile, energy linear', material(TAB_PLASTIC, D + E['el']))
    single('t_el2', 'tension L = 2, ductile, energy linear', material(TAB_PLASTIC, D + E['el']),
           L=(2., 2., 2.), d=1.0)
    single('t_ee1', 'tension, ductile, energy exponential, Dmax 0.95',
           material(TAB_PLASTIC, D + E['ee']), controls=', max degradation=0.95')
    single('t_rate', 'tension, rate-dependent ductile, energy linear',
           material(TAB_PLASTIC, DUCTILE_RATE + E['el']))
    single('t_long', 'tension of a 1 x 1 x 3 element, ductile, energy linear',
           material(TAB_PLASTIC, D + E['el']), L=(1., 1., 3.), d=1.5)
    single('t_visc', 'tension, ductile, energy linear, viscous regularisation 2e-5 s',
           material(TAB_PLASTIC, D + E['el'] + '*Damage Stabilization\n2e-5,\n'))
    single('p_ps', 'plane-strain tension, ductile, energy linear',
           material(TAB_PLASTIC, D + E['el']), load='pstrain')
    single('t_trap', 'tension of a trapezoidal element, no damage',
           material(TAB_PLASTIC, ''), skew=0.3)
    single('t_jc', 'tension, Johnson-Cook initiation, displacement linear',
           material(JC_PLASTIC, JC_INIT + E['dl']), d=5.0, T=1e-2)
    single('s_dl1', 'simple shear, shear criterion, displacement linear',
           material(TAB_PLASTIC, SHEAR + E['dl']), load='shear', d=1.5)
    single('s_both', 'simple shear, shear + ductile, displacement linear',
           material(TAB_PLASTIC, SHEAR + E['dl'] + D + E['el']), load='shear', d=1.5)
    single('c_dl1', 'uniaxial compression, ductile, displacement linear',
           material(TAB_PLASTIC, D + E['dl']), load='compression', d=0.7)
    single('a_jc', 'adiabatic Johnson-Cook, compression at 1e4/s',
           material(JC_PLASTIC_T, thermal=True), load='compression', d=0.6, T=6e-5,
           adiabatic=True, elout='S, PEEQ, TEMP', temp0=293.)
    single('a_jcd', 'adiabatic Johnson-Cook, tension at 1e4/s, JC initiation with d5',
           material(JC_PLASTIC_T, JC_INIT_T + E['dl'], thermal=True), d=4.0, T=4e-4,
           adiabatic=True, elout='S, PEEQ, SDEG, STATUS, DMICRT, TEMP', temp0=293.)
    single('u_el1', 'uniaxial strain, ductile, energy linear', material(TAB_PLASTIC, D + E['el']),
           load='ustrain', d=0.4)
    single('x_el1', 'triaxial stretch (1, 0.5, 0.5), ductile, energy linear',
           material(TAB_PLASTIC, D + E['el']), load='triax', d=0.5)
    shell_single('sh_el1', 'S4R tension, ductile, energy linear', material(TAB_PLASTIC, D + E['el']))
    taylor('taylor')
    taylor('taylor_iso', softening=False)
    taylor('taylor_f', h=0.25)
    notch('notch_c', 0.5)
    notch_shell('nsh_c', 0.5)
    notch('bar_c', 0.5, depth=0.)
    notch_shell('nsh_f', 0.25)
    notch('notch_f', 0.25)


if __name__ == '__main__':
    only = sys.argv[2:]
    if only:                              # decks.py OUTDIR case ...: write only these decks
        _write = write

        def write(case, text):            # noqa: F811
            if case in only:
                _write(case, text)
    main()
