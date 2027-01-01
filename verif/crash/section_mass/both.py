r"""`DENSITY` of `*SHELL SECTION` and `*NONSTRUCTURAL MASS` on the same elements: masses of single shells against Abaqus/Explicit 2021

Five groups of eight shells that stand alone (homogeneous, plies of two metals, plies of a lamina; S4R, S4, S3R; with and without `DENSITY`): the first
without `*NONSTRUCTURAL MASS`, the others each with one form of it. The last group has two definitions. All nodes move with 1000 mm/s, so `ALLKE` of an
element is its mass. Units mm, kg, s. Usage::

    python both.py write FOLDER                    # FOLDER/both.inp; there: abaqus job=both double=both interactive
    python both.py                                 # crashproof against the masses of Abaqus below
"""
import os
import sys
import tempfile
import warnings

HOM, PLIES, LAMINA = (', MATERIAL=M', '1.5, 5'), (', COMPOSITE', '0.5, 3, M, 0.\n1.0, 3, L, 0.'), (', COMPOSITE', '0.2, 3, C, 0.\n0.3, 3, C, 45.\n0.2, 3, C, 90.')
SECTIONS = (('S4R', HOM, 2e-5), ('S4R', PLIES, 2e-5), ('S4R', LAMINA, 2e-5), ('S4R', HOM, 0), ('S4R', PLIES, 0), ('S4', PLIES, 3e-5), ('S3R', PLIES, 3e-5), ('S4', LAMINA, 0))
GROUPS = (None, ('TOTAL MASS', 0.004), ('TOTAL MASS, DISTRIBUTION=VOLUME PROPORTIONAL', 0.004), ('MASS PER VOLUME', 3e-6), ('MASS PER AREA', 5e-6))
MATERIALS = """*MATERIAL, NAME=M\n*DENSITY\n7.8e-6\n*ELASTIC\n2.1e8, 0.3\n*MATERIAL, NAME=L\n*DENSITY\n2.7e-6\n*ELASTIC\n7.e7, 0.33
*MATERIAL, NAME=C\n*DENSITY\n1.6e-6\n*ELASTIC, TYPE=LAMINA\n1.3e8, 9.e6, 0.3, 5.e6, 5.e6, 3.e6"""
#: kg, Abaqus/Explicit 2021.HF9: twice ALLKE over the squared velocity; rows GROUPS, columns SECTIONS
ABAQUS = ((0.00317, 0.002926, 0.0025344, 0.001521, 0.000924, 0.00549, 0.002928, 0.0001904),
          (0.003814184, 0.0035206, 0.003049422, 0.001830087, 0.001111769, 0.006605638, 0.003523008, 0.0002290918),
          (0.003643186, 0.003446504, 0.002799384, 0.002136142, 0.001586461, 0.00619978, 0.003306548, 0.0005657944),
          (0.00362, 0.003421, 0.0027864, 0.002106, 0.001554, 0.006165, 0.003288, 0.0005474),
          (0.003992092, 0.0037733, 0.003391912, 0.002325544, 0.001717884, 0.00679782, 0.003625504, 0.001059746))


def deck():
    N, E, S, X, O = [], [], [], [], []
    for q, mass in enumerate(GROUPS):
        names = []
        for i, (kind, (section, data), density) in enumerate(SECTIONS):
            e, a = 100 * q + i + 1, 10. + i
            p = ((0, 0), (a, 0), (a, 10), (0, 10))[:3 if kind == 'S3R' else 4]
            names.append('E%d' % e)
            N += ['%d, %g, %g, 0.' % (10 * e + j, x + 30 * i, y + 30 * q) for j, (x, y) in enumerate(p)]
            E += ['*ELEMENT, TYPE=%s, ELSET=E%d' % (kind, e), ', '.join(str(k) for k in [e] + [10 * e + j for j in range(len(p))])]
            S += ['*SHELL SECTION, ELSET=E%d%s, ORIENTATION=O%s' % (e, section, ', DENSITY=%g' % density if density else ''), data]
            O += ['*ENERGY OUTPUT, ELSET=E%d' % e, 'ALLKE']
        if mass:
            X += ['*ELSET, ELSET=G%d' % q, ', '.join(names), '*NONSTRUCTURAL MASS, ELSET=G%d, UNITS=%s' % (q, mass[0]), '%g' % mass[1]]
    return '\n'.join(['*HEADING', 'masses', '*NODE, NSET=ALL'] + N + E + ['*ORIENTATION, NAME=O', '1., 0., 0., 0., 1., 0.'] + S + [MATERIALS] + X
                     + ['*NONSTRUCTURAL MASS, ELSET=G4, UNITS=TOTAL MASS', '0.002', '*INITIAL CONDITIONS, TYPE=VELOCITY', 'ALL, 1, 1000.', '*STEP, NLGEOM=YES',
                        '*DYNAMIC, EXPLICIT', ', 2e-5', '*OUTPUT, HISTORY, FREQUENCY=1'] + O + ['*END STEP', ''])


def masses():
    r"""The masses of crashproof, as ABAQUS: sums of the nodal masses of each element"""
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.solver import CrashSolver
    with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        path = os.path.join(folder, 'both.inp')
        with open(path, 'w') as f:
            f.write(deck())
        model = model_from_abaqus(path)
    s, inp = CrashSolver(model), model.abaqus.input
    one = lambda e: float(s.mass[list(inp.conn[int(inp.elset('E%d' % e, '')[0])])].sum())
    return [[one(100 * q + i + 1) for i in range(len(SECTIONS))] for q in range(len(GROUPS))]


if __name__ == '__main__':
    if len(sys.argv) > 2:
        with open(os.path.join(sys.argv[2], 'both.inp'), 'w') as f:
            f.write(deck())
    else:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
        d = [a / b - 1. for r, q in zip(masses(), ABAQUS) for a, b in zip(r, q)]
        print('%d elements, largest difference %.1e' % (len(d), max(map(abs, d))))
