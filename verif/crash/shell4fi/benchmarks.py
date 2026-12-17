r"""Linear shell benchmarks of :class:`Shell4FI` (and :class:`Shell4`, :class:`ShellQEPH` for
comparison) from the stiffness implied by the internal forces.

The element stiffness is the derivative of the internal forces with respect to the nodal
velocities at the initial geometry and zero stress: ``(f(+h e_i) - f(-h e_i)) / (2 h)`` with
the increment ``h`` (the central difference removes the second-order rotation correction), for
all elements at once on a disconnected copy of the mesh. The global matrix is assembled with
six degrees of freedom per node and solved with scipy.

Benchmarks (references; ``MH``: MacNeal and Harder 1985, Table 3; ``BSL``: Belytschko,
Stolarski, Liu, Carpenter and Ong 1985):

- straight cantilever 6 x 0.2 x 0.1, E = 1e7, nu = 0.3, 6x1 regular, trapezoidal and
  parallelogram meshes, unit tip loads: extension 3.0e-5, in-plane shear 0.1081, out-of-plane
  shear 0.4321 (MH);
- twisted beam 12 x 1.1 x 0.32, E = 29e6, nu = 0.22, 90 degrees of twist, 12x2 and finer:
  tip displacement along a unit load along the tip width 5.424e-3 and normal to it 1.754e-3
  (MH);
- Scordelis-Lo roof R = 25, L = 50, 80 degrees, t = 0.25, E = 4.32e8, nu = 0, self weight 90
  per unit area, diaphragm ends: vertical displacement of the middle of the free edge 0.3024
  (BSL), N x N on a quarter;
- pinched cylinder R = 300, L = 600, t = 3, E = 3e6, nu = 0.3, rigid diaphragm ends, two
  opposite unit loads: radial displacement under the load 1.8248e-5 (BSL), N x N on an
  eighth;
- patch tests: constant membrane strain and constant curvature (with the rotations of the
  Kirchhoff slopes, no transverse shear) imposed on the four outer nodes of the distorted
  5-element patch of MacNeal and Harder 1985, Fig. 1.

Usage: ``python benchmarks.py`` prints the tables (stored in ``runs/benchmarks.log``).

Results (ratios to the references; Shell4FI, with the drilling stiffness 1e-3 G in brackets
where it matters): straight cantilever regular 6x1 extension 0.996, in-plane shear 0.904,
out-of-plane shear 0.980 (trapezoidal/parallelogram in-plane shear 0.053/0.067, the
distortion sensitivity of the bilinear membrane); twisted beam 12x2 / 24x4 / 48x8: 0.998 /
0.998 / 0.998 (load along the tip width), 0.984 / 0.995 / 0.998; Scordelis-Lo 4 / 8 / 16 / 32:
1.046 / 1.009 / 1.016 / 1.066 without drilling stiffness (a near-mechanism of the drilling
rotations of the five-dof element on the curved mesh, the same with ShellQEPH), (1.046 / 1.006 /
1.000 / 0.999) with it; pinched cylinder 4 / 8 / 16 / 32: 0.383 / 0.752 / 0.932 / 0.993; patch
tests 7e-16 (membrane), 1e-9 (bending). ShellQEPH gives the same values to 1 % (its one-point
quadrature with physical stabilisation approximates this element).

References
----------
- MacNeal, R. H. and Harder, R. L., A proposed standard set of problems to test finite element
  accuracy, Finite Elements in Analysis and Design, 1(1), 3-20, 1985.
  https://doi.org/10.1016/0168-874X(85)90003-4
- Belytschko, T., Stolarski, H., Liu, W. K., Carpenter, N. and Ong, J. S.-J., Stress projection
  for membrane and shear locking in shell finite elements, Computer Methods in Applied Mechanics
  and Engineering, 51(1-3), 221-258, 1985. https://doi.org/10.1016/0045-7825(85)90035-0
"""
import math
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))

from crashproof.explicit.plane_stress import ElasticPlaneStress  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ShellQEPH  # noqa: E402
from crashproof.explicit.shell4fi import Shell4FI  # noqa: E402


class _S:
    pass


def _solver(X):
    s = _S()
    s.dev, s.dtype = torch.device('cpu'), torch.float64
    s.X0 = torch.as_tensor(np.asarray(X, float))
    s.nn = len(X)
    z = lambda: torch.zeros_like(s.X0)
    s.u, s.v, s.w, s.fint, s.mint = z(), z(), z(), z(), z()
    return s


def element_stiffness(X, conn, make, h=1e-7):
    r"""Element stiffness matrices (ne, 24, 24), node-major dofs ``[ux, uy, uz, rx, ry, rz]``

    Parameters
    ----------
    X : (nn, 3) array
    conn : (ne, 4) int array
    make : callable ``make(conn) -> block``
    """
    conn = np.asarray(conn)
    ne = len(conn)
    Xd = np.asarray(X, float)[conn].reshape(-1, 3)
    cd = np.arange(4 * ne).reshape(ne, 4)
    K = np.zeros((ne, 24, 24))
    for i in range(24):
        f = []
        for sgn in (1., -1.):
            s = _solver(Xd)
            b = make(cd)
            b.setup(s)
            x = torch.zeros(ne, 4, 6, dtype=torch.float64)
            x[:, i // 6, i % 6] = sgn
            s.v = x[..., :3].reshape(-1, 3).clone()
            s.w = x[..., 3:].reshape(-1, 3).clone()
            b.forces(s, h)
            f.append(torch.cat((s.fint, s.mint), 1).reshape(ne, 24).numpy())
        K[:, :, i] = (f[0] - f[1]) / (2. * h)
    return K


def assemble(X, conn, make, reg=0.):
    r"""Global sparse stiffness (6 dofs per node); ``reg`` times the mean of the rotational
    diagonal is added to the rotational diagonal (drilling rotations of a flat or smooth mesh)"""
    conn = np.asarray(conn)
    Ke = element_stiffness(X, conn, make)
    dofs = (6 * conn[:, :, None] + np.arange(6)[None, None, :]).reshape(len(conn), 24)
    r = np.repeat(dofs, 24, axis=1).ravel()
    c = np.tile(dofs, (1, 24)).ravel()
    N = 6 * len(X)
    K = sp.coo_matrix((Ke.ravel(), (r, c)), shape=(N, N)).tocsr()
    if reg:
        d = K.diagonal()
        k = reg * np.mean(np.abs(d.reshape(-1, 6)[:, 3:]))
        rd = np.zeros(N)
        rd[3::6] = rd[4::6] = rd[5::6] = k
        K = K + sp.diags(rd)
    return K


def solve(K, fixed, f):
    r"""Solve ``K u = f`` with the dofs ``fixed`` (bool, N) at zero"""
    free = ~fixed
    u = np.zeros(K.shape[0])
    u[free] = spla.spsolve(K[free][:, free].tocsc(), f[free])
    return u


def makers(E, nu, t, which=('Shell4FI',), **kw):
    mat = ElasticPlaneStress(E, nu, 1.)
    out = {}
    for w in which:
        if w == 'Shell4FI':
            # dn = 0: the numerical damping is a viscous stress, not part of the stiffness
            out[w] = lambda c, kw=kw: Shell4FI(c, t, mat, **dict(dict(dn=0.), **kw))
        elif w == 'Shell4':
            out[w] = lambda c: Shell4(c, t, mat, ishell=4, hm=0.01, hf=0.01, hr=0.01)
        elif w == 'ShellQEPH':
            out[w] = lambda c: ShellQEPH(c, t, mat, dn=0., dm=0.)
    return out


def grid(nx, ny):
    nid = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
    conn = np.array([[nid[i, j], nid[i + 1, j], nid[i + 1, j + 1], nid[i, j + 1]]
                     for i in range(nx) for j in range(ny)])
    return nid, conn


# --------------------------------------------------------------------------------------------
def straight_cantilever(make, shape='regular', reg=1e-8):
    r"""MacNeal-Harder straight cantilever, 6x1; tip displacement along the unit load"""
    L, w, nx = 6., 0.2, 6
    nid, conn = grid(nx, 1)
    X = np.zeros(((nx + 1) * 2, 3))
    for i in range(nx + 1):
        d = 0. if i in (0, nx) or shape == 'regular' else (0.1 if shape == 'parallelogram' else (0.1 if i % 2 else -0.1))
        for j, y in enumerate((0., w)):
            X[nid[i, j]] = (L * i / nx + d * (2. * y / w - 1.), y, 0.)
    K = assemble(X, conn, make, reg)
    fixed = np.zeros(K.shape[0], bool)
    for n in nid[0]:
        fixed[6 * n:6 * n + 6] = True
    out = {}
    for comp, label in ((0, 'extension'), (1, 'in-plane shear'), (2, 'out-of-plane shear')):
        f = np.zeros(K.shape[0])
        f[6 * nid[-1] + comp] = 0.5
        u = solve(K, fixed, f)
        out[label] = u[6 * nid[-1] + comp].mean()
    return out


MH_STRAIGHT = {'extension': 3.0e-5, 'in-plane shear': 0.1081, 'out-of-plane shear': 0.4321}


def twisted_beam(make, nx=12, ny=2, reg=1e-8):
    r"""MacNeal-Harder twisted beam; tip displacements along unit loads along z (tip width)
    and y"""
    L, B = 12., 1.1
    s = np.linspace(0, L, nx + 1)
    eta = np.linspace(-B / 2, B / 2, ny + 1)
    S, Et = np.meshgrid(s, eta, indexing='ij')
    th = 0.5 * np.pi * S / L
    X = np.column_stack((S.ravel(), (Et * np.cos(th)).ravel(), (Et * np.sin(th)).ravel()))
    nid, conn = grid(nx, ny)
    K = assemble(X, conn, make, reg)
    fixed = np.zeros(K.shape[0], bool)
    for n in nid[0]:
        fixed[6 * n:6 * n + 6] = True
    wts = np.ones(ny + 1)
    wts[[0, -1]] = 0.5
    wts /= wts.sum()
    out = {}
    for comp, label in ((2, 'z'), (1, 'y')):
        f = np.zeros(K.shape[0])
        f[6 * nid[-1] + comp] = wts
        u = solve(K, fixed, f)
        out[label] = wts @ u[6 * nid[-1] + comp]
    return out


MH_TWISTED = {'z': 5.424e-3, 'y': 1.754e-3}


def scordelis_lo(make, n, reg=1e-8):
    r"""Scordelis-Lo roof, quarter model n x n; vertical displacement of the middle of the free
    edge (consistent nodal loads of the self weight)"""
    R, L, phi = 25., 50., 40. * math.pi / 180.
    nid, conn = grid(n, n)            # i along the axis (x, 0..L/2), j around (0..phi)
    X = np.zeros(((n + 1) ** 2, 3))
    for i in range(n + 1):
        for j in range(n + 1):
            a = phi * j / n
            X[nid[i, j]] = (0.5 * L * i / n, R * math.sin(a), R * math.cos(a))
    K = assemble(X, conn, make, reg)
    N = K.shape[0]
    f = np.zeros(N)
    # self weight 90 per unit area along -z, lumped by quarter areas
    for e in conn:
        x = X[e]
        A = 0.5 * np.linalg.norm(np.cross(x[2] - x[0], x[3] - x[1]))
        for a in e:
            f[6 * a + 2] -= 90. * A / 4.
    fixed = np.zeros(N, bool)
    for j in range(n + 1):
        a = nid[0, j]      # diaphragm at x = 0: uy = uz = 0 and the rotation about the axis
        fixed[6 * a + 1] = fixed[6 * a + 2] = fixed[6 * a + 3] = True
        b = nid[n, j]      # symmetry x = L/2: ux = 0, ry = rz = 0
        fixed[6 * b + 0] = fixed[6 * b + 4] = fixed[6 * b + 5] = True
    for i in range(n + 1):
        c = nid[i, 0]      # symmetry y = 0: uy = 0, rx = rz = 0
        fixed[6 * c + 1] = fixed[6 * c + 3] = fixed[6 * c + 5] = True
    u = solve(K, fixed, f)
    return -u[6 * nid[n, n] + 2]


def pinched_cylinder(make, n, reg=1e-8):
    r"""Pinched cylinder with rigid diaphragms, eighth model n x n; radial displacement under
    the load"""
    R, L = 300., 600.
    nid, conn = grid(n, n)          # i along the axis (x, 0..L/2), j around (0..90 deg)
    X = np.zeros(((n + 1) ** 2, 3))
    for i in range(n + 1):
        for j in range(n + 1):
            a = 0.5 * math.pi * j / n
            X[nid[i, j]] = (0.5 * L * i / n, R * math.sin(a), R * math.cos(a))
    K = assemble(X, conn, make, reg)
    N = K.shape[0]
    fixed = np.zeros(N, bool)
    for j in range(n + 1):
        a = nid[0, j]        # diaphragm at x = 0: uy = uz = 0, rotation about x = 0
        fixed[6 * a + 1] = fixed[6 * a + 2] = fixed[6 * a + 3] = True
        b = nid[n, j]        # symmetry x = L/2
        fixed[6 * b + 0] = fixed[6 * b + 4] = fixed[6 * b + 5] = True
    for i in range(n + 1):
        c = nid[i, 0]        # symmetry y = 0 (top line, load at its end)
        fixed[6 * c + 1] = fixed[6 * c + 3] = fixed[6 * c + 5] = True
        d = nid[i, n]        # symmetry z = 0
        fixed[6 * d + 2] = fixed[6 * d + 3] = fixed[6 * d + 4] = True
    f = np.zeros(N)
    f[6 * nid[n, 0] + 2] = -0.25          # quarter of the unit load on the eighth
    u = solve(K, fixed, f)
    return -u[6 * nid[n, 0] + 2]


# --------------------------------------------------------------------------------------------
PATCH_X = np.array([[0., 0., 0.], [0.24, 0., 0.], [0.24, 0.12, 0.], [0., 0.12, 0.],
                    [0.04, 0.02, 0.], [0.18, 0.03, 0.], [0.16, 0.08, 0.], [0.08, 0.08, 0.]])
PATCH_CONN = np.array([[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7], [4, 5, 6, 7]])


def patch(make, field, reg=1e-8):
    r"""Patch test of MacNeal and Harder (Fig. 1): the exact linear field ``field(x) -> (u (3),
    r (3))`` imposed on the four outer nodes; returns the largest error of the inner nodes"""
    X = PATCH_X
    K = assemble(X, PATCH_CONN, make, reg)
    N = K.shape[0]
    fixed = np.zeros(N, bool)
    ub = np.zeros(N)
    for a in range(4):
        fixed[6 * a:6 * a + 6] = True
        ub[6 * a:6 * a + 6] = np.concatenate(field(X[a]))
    free = ~fixed
    u = ub.copy()
    u[free] = spla.spsolve(K[free][:, free].tocsc(), -K[free][:, fixed] @ ub[fixed])
    ex = np.concatenate([np.concatenate(field(X[a])) for a in range(len(X))])
    m = np.zeros(N, bool)
    for a in range(4, 8):
        m[6 * a:6 * a + 5] = True        # drilling rotations excluded
    return float(np.max(np.abs(u[m] - ex[m])) / np.max(np.abs(ex[m])))


PATCH_FIELDS = {
    'membrane': lambda x: (np.array([1e-3 * (x[0] + x[1] / 2), 1e-3 * (x[1] + x[0] / 2), 0.]), np.zeros(3)),
    # w = (x^2 + xy + y^2)/2 * 1e-3, rotations rx = dw/dy, ry = -dw/dx (Kirchhoff, no shear)
    'bending': lambda x: (np.array([0., 0., 1e-3 * (x[0] ** 2 + x[0] * x[1] + x[1] ** 2) / 2]),
                          np.array([1e-3 * (x[0] / 2 + x[1]), -1e-3 * (x[0] + x[1] / 2), 0.])),
}


if __name__ == '__main__':
    np.set_printoptions(precision=4)
    W = ('Shell4FI', 'Shell4FI+drill', 'ShellQEPH', 'Shell4')

    def mk(E, nu, t):
        m = makers(E, nu, t, ('Shell4FI', 'Shell4', 'ShellQEPH'))
        m['Shell4FI+drill'] = makers(E, nu, t, ('Shell4FI',), drilling=1e-3)['Shell4FI']
        return {w: m[w] for w in W}
    for name, m in mk(1e7, 0.3, 0.1).items():
        for shape in ('regular', 'trapezoidal', 'parallelogram'):
            r = straight_cantilever(m, shape)
            print('straight %-15s %-13s' % (name, shape), ' '.join('%s %.4f' % (k, r[k] / MH_STRAIGHT[k]) for k in r))
    for name, m in mk(29e6, 0.22, 0.32).items():
        for nx, ny in ((12, 2), (24, 4), (48, 8)):
            r = twisted_beam(m, nx, ny)
            print('twisted %-15s %2dx%d' % (name, nx, ny), ' '.join('%s %.4f' % (k, r[k] / MH_TWISTED[k]) for k in r))
    for name, m in mk(4.32e8, 0., 0.25).items():
        print('scordelis-lo %-15s' % name, ' '.join('%d: %.4f' % (n, scordelis_lo(m, n) / 0.3024) for n in (4, 8, 16, 32)))
    for name, m in mk(3e6, 0.3, 3.).items():
        print('pinched %-15s' % name, ' '.join('%d: %.4f' % (n, pinched_cylinder(m, n) / 1.8248e-5) for n in (4, 8, 16, 32)))
    for name, m in makers(1e6, 0.25, 0.001, ('Shell4FI',)).items():
        for k, fld in PATCH_FIELDS.items():
            print('patch', name, k, '%.2e' % patch(m, fld, reg=1e-12))
