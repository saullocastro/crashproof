r"""
Transverse shear of the recovery from equilibrium against the exact solution of a strip
========================================================================================

A strip of span `l`, simply supported, plane strain across it, under the pressure `q\sin(\pi x/l)` on the top: N. J. Pagano,
Exact solutions for composite laminates in cylindrical bending, Journal of Composite Materials 3 (1969) 398-411. The exact
solution is computed here with a state-space matrix per ply, which is the same boundary-value problem, solved another way.

``python pagano.py`` prints the tables of doc/source/design_checks.rst.
"""
import numpy as np
from scipy.linalg import expm

#: material of the paper: E_L/E_T = 25, G_LT/E_T = 0.5, G_TT/E_T = 0.2, Poisson's ratio 0.25
PAPER = dict(E1=25., E2=1., nu12=0.25, G12=0.5, G23=0.2, nu23=0.25)


def exact(plies, S, nz=41):
    r"""Shear stress of the exact solution

    Parameters
    ----------
    plies : list of (t, angle, dict)
        Plies from the bottom: thickness, 0 or 90 degrees, constants ``E1, E2, nu12, G12, G23, nu23`` of a transversely
        isotropic material.
    S : float
        Span divided by the thickness.
    nz : int
        Points per ply.

    Returns
    -------
    zeta, tau : (n nz,) ndarrays
        Position / thickness, and shear stress 13 at the support divided by the mean `Q/h`.

    Notes
    -----
    With `u = U\cos px`, `w = W\sin px`, `\tau_{13} = T\cos px`, `\sigma_{33} = R\sin px`, `p = \pi/l`, the vector `(U, W, T, R)` follows
    `U' = T/C_{55} - pW`, `W' = (R + pC_{13}U)/C_{33}`, `T' = -p\sigma_{11}`, `R' = pT`, with `\sigma_{11} = -pC_{11}U + C_{13}W'`.
    """
    h = sum(p[0] for p in plies)
    p = np.pi / (S * h)
    A = []
    for t, a, m in plies:
        n21 = m['nu12'] * m['E2'] / m['E1']
        c = np.zeros((3, 3))                             # compliance 1, 2, 3 of the ply
        c[0, 0], c[1, 1], c[2, 2] = 1 / m['E1'], 1 / m['E2'], 1 / m['E2']
        c[0, 1] = c[1, 0] = c[0, 2] = c[2, 0] = -n21 / m['E2']
        c[1, 2] = c[2, 1] = -m['nu23'] / m['E2']
        C, G = np.linalg.inv(c), m['G12']
        if a == 90:
            C, G = C[np.ix_([1, 0, 2], [1, 0, 2])], m['G23']
        C11, C13, C33 = C[0, 0], C[0, 2], C[2, 2]
        A.append(np.array([[0, -p, 1 / G, 0], [p * C13 / C33, 0, 0, 1 / C33],
                           [p * p * (C11 - C13 ** 2 / C33), 0, 0, -p * C13 / C33], [0, 0, p, 0]]))
    P = np.eye(4)
    for (t, _, _), M in zip(plies, A):
        P = expm(M * t) @ P
    y = np.concatenate((np.linalg.solve(P[2:, :2], [0., 1.]), [0., 0.]))        # unit pressure on the top
    z, tau, z0 = [], [], 0.
    for (t, _, _), M in zip(plies, A):
        for s in np.linspace(0., t, nz):
            z.append((z0 + s) / h - 0.5)
            tau.append((expm(M * s) @ y)[2])
        y, z0 = expm(M * t) @ y, z0 + t
    return np.array(z), np.array(tau) * h * p                  # Q = 1/p


def section(plies):
    r"""The same plies as a :class:`~crashproof.explicit.composite.LayeredSection`"""
    from crashproof.explicit.composite import LayeredSection, OrthotropicPlaneStress, Ply
    return LayeredSection([Ply(t, a, OrthotropicPlaneStress(m['E1'], m['E2'], m['nu12'], m['G12'], 1., G13=m['G12'], G23=m['G23']))
                           for t, a, m in plies])


def recovered(plies, zeta):
    r"""The recovery of the package at ``zeta``, divided by the mean `Q/h`"""
    from crashproof.explicit.interlaminar import TransverseShear
    s = TransverseShear(section(plies))
    return np.array([s.coefficients(z)[0, 0] for z in zeta])


FACE = dict(E1=70e3, E2=70e3, nu12=0.3, G12=70e3 / 2.6, G23=70e3 / 2.6, nu23=0.3)
FOAM = dict(E1=70., E2=70., nu12=0.3, G12=70. / 2.6, G23=70. / 2.6, nu23=0.3)
CASES = {'homogeneous': [(1., 0, FACE)], '[0/90/0]': [(1., a, PAPER) for a in (0, 90, 0)], '[0/90]': [(1., a, PAPER) for a in (0, 90)],
         '[0/90]s': [(1., a, PAPER) for a in (0, 90, 90, 0)], '[90/0/90]': [(1., a, PAPER) for a in (90, 0, 90)],
         'sandwich 1/20/1': [(1., 0, FACE), (20., 0, FOAM), (1., 0, FACE)], 'sandwich 1/20/2': [(1., 0, FACE), (20., 0, FOAM), (2., 0, FACE)]}


def table(spans=(4, 10, 20, 50, 100)):
    r"""Rows (case, S, exact maximum, recovered maximum, error of the maximum, largest error at the interfaces / exact maximum)"""
    out = []
    for k, plies in CASES.items():
        for S in spans:
            z, t = exact(plies, S)
            r = recovered(plies, z)
            i = np.arange(1, len(plies)) * 41
            e = np.abs(r[i] - t[i]).max() / t.max() if len(i) else np.nan
            out.append((k, S, t.max(), r.max(), r.max() / t.max() - 1., e))
    return out


if __name__ == '__main__':
    print('%-18s %5s %9s %9s %9s %9s' % ('section', 'l/h', 'exact', 'recovered', 'error', 'interface'))
    for q in table():
        print('%-18s %5g %9.4f %9.4f %8.2f%% %8.2f%%' % (q[0], q[1], q[2], q[3], 100 * q[4], 100 * q[5]))
