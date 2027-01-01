r"""Small assemblies for the matrix of features and ways to run.

A *row* is a dict ``{factor: level}``. :func:`build` makes the same :class:`~crashproof.explicit.model.CrashModel` from
it every time (fixed seeds), of 100 to 300 elements. The parts share nodes, so that the features act on common data:

* plate ``A`` (factors ``shell``, ``mat``), 40 x 20 mm, clamped at ``x = -20``;
* block ``C`` (``solid``, ``smat``) on the free edge of ``A``, with common nodes;
* plate ``B``, 6 mm above ``A``, joined to it by line elements (``line``) or fasteners;
* patch ``D`` below ``A``, joined to it by ``joint``, and patch ``F``, tied to ``A`` (``kin``);
* patch ``G`` below ``F``, tied to it (``tie-chain``) and to ``A`` as well (``tie-twice``), only with these levels of ``kin``;
* a projectile ``P``, thrown at ``B``, only with a ``contact``; with ``general`` a patch ``Q`` rides on it, tied closer than the
  thickness, and one contact holds all these shells and leaves the tied pairs out.

The key ``end`` shortens the run (a factor of :data:`T`). The key ``free`` (not a factor) takes the clamp away and adds constant forces, for the closed forms of :func:`ways.closed_form`.
``None`` leaves a factor out. :data:`FACTORS` lists the levels of each factor. Units: mm, t, s, MPa.
"""
import os
import sys
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from crashproof.explicit import anisotropic as an  # noqa: E402
from crashproof.explicit import composite as cp  # noqa: E402
from crashproof.explicit import damping as dp  # noqa: E402
from crashproof.explicit import ductile as du  # noqa: E402
from crashproof.explicit import failure as fl  # noqa: E402
from crashproof.explicit import foam as fo  # noqa: E402
from crashproof.explicit import hyperelastic as hy  # noqa: E402
from crashproof.explicit import plane_stress as ps  # noqa: E402
from crashproof.explicit import pretension as pt  # noqa: E402
from crashproof.explicit import rwall_shapes as rs  # noqa: E402
from crashproof.explicit import sensors as se  # noqa: E402
from crashproof.explicit import tabulated as tb  # noqa: E402
from crashproof.explicit.ams import AMS  # noqa: E402
from crashproof.explicit.beam import Beam  # noqa: E402
from crashproof.explicit.beam_sections import abaqus_section  # noqa: E402
from crashproof.explicit.c3d10m import C3D10M, add_internal_nodes  # noqa: E402
from crashproof.explicit.cohesive import BilinearTractionSeparation, Cohesive8  # noqa: E402
from crashproof.explicit.cohesive_contact import CohesiveContact  # noqa: E402
from crashproof.explicit.contact import Surface, Type7, Type25  # noqa: E402
from crashproof.explicit.contact_extra import Lines, Type11, Type24  # noqa: E402
from crashproof.explicit.fastener import FastenerLaw, Fasteners  # noqa: E402
from crashproof.explicit.fibre_beam import FibreBeam  # noqa: E402
from crashproof.explicit.from_abaqus import ElementGravity  # noqa: E402
from crashproof.explicit.from_radioss import NodalContactMassScaling  # noqa: E402
from crashproof.explicit.hex8r import ElasticSolid, Hex8R  # noqa: E402
from crashproof.explicit.joints import KJoint2  # noqa: E402
from crashproof.explicit.line_viscosity import set_line_viscosity  # noqa: E402
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed, quad_segments  # noqa: E402
from crashproof.explicit.ply_damage import HashinCriterion, PlyDamage, PuckCriterion  # noqa: E402
from crashproof.explicit.pressure import Pressure  # noqa: E402
from crashproof.explicit.quadratic_beam import QuadraticBeam  # noqa: E402
from crashproof.explicit.rbe import RBE2, RBE3  # noqa: E402
from crashproof.explicit.rigid import RigidBody, RigidPredictor  # noqa: E402
from crashproof.explicit.rwall import RigidWallPlane  # noqa: E402
from crashproof.explicit.sections import Section, attach_sections  # noqa: E402
from crashproof.explicit.shell3 import Shell3  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ShellQEPH, set_dt_damaged, set_dt_delete  # noqa: E402
from crashproof.explicit.shell4fi import Shell4FI  # noqa: E402
from crashproof.explicit.shell_viscosity import set_shell_viscosity  # noqa: E402
from crashproof.explicit.step_bound import set_step_bound  # noqa: E402
from crashproof.explicit.solid_materials import J2JohnsonCookSolid  # noqa: E402
from crashproof.explicit.spring import Spring4, Spring13, SpringLaw  # noqa: E402
from crashproof.explicit.tetpenta import Penta6, Tet4, Tet10M, box_mesh  # noqa: E402
from crashproof.explicit.tie_groups import TiedPairs, TiePenalty, group_ties, surface_pairs  # noqa: E402
from crashproof.explicit.tied import TiedType2, TieRupture  # noqa: E402
from crashproof.explicit.tied_rupture import TiedType2Rupture  # noqa: E402
from crashproof.explicit.truss import Truss  # noqa: E402
from crashproof.explicit.tshell import TShell8  # noqa: E402

E, NU, RHO = 210000., 0.3, 7.85e-9
NX, NY, H = 8, 4, 5.
#: end time of the runs, some 100 to 300 increments
T = 1e-4
#: mass of the card of the rigid bodies
CARD = 2e-6
#: acceleration of the level gravity: a force of some 600 N on the plate A
GRAVITY = -1e8
#: resultant of the constant forces of a free row, in N
FREE = (300., 500., 0.)
CURVE = (np.linspace(0., 1., 21), 250. + 400. * np.linspace(0., 1., 21) ** 0.4)
CURVE2 = (CURVE[0], 1.2 * CURVE[1])

jc = lambda a=250., b=400., n=0.4, **k: ps.JohnsonCookHardening(a, b, n, **k)
_j2 = lambda **k: ps.J2JohnsonCookPlaneStress(E, NU, RHO, jc(**k))
_ply = lambda crit, **k: PlyDamage(135000., 9000., 0.3, 5000., 1.6e-9, crit, (12., 10., 0.6, 1.2), failure='fibre+matrix', **k)
_lam = lambda m: cp.LayeredSection([cp.Ply(0.25, q, m) for q in (0., 45., -45., 90.)])
_aniso = lambda y, h, **k: an.AnisotropicPlaneStress(E, NU, RHO, y, h, **k)
_swift = lambda: an.SwiftHardening(500., 0.01, 0.2)
_fail = lambda *c, **k: fl.FailureMaterial(_j2(), list(c), npts=3, **k)
_ortho = lambda: cp.OrthotropicPlaneStress(135000., 9000., 0.3, 5000., 1.6e-9)
_CCF = [62000, 3500, 3500, 0.41, 0.41, 0.45, 1900, 1900, 1206.896552, 800, 420, 17.9, 66]


def _ccf():
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'fused'))
    import check_ccf3d
    return cp.CCF3DPlaneStress(check_ccf3d.PROPS_T, 1.8e-9)


#: materials of the plate A
SHELL_MATERIALS = {
    'elastic': lambda: ps.ElasticPlaneStress(E, NU, RHO),
    'j2': _j2,
    'j2-rate': lambda: _j2(c=0.02, eps_dot0=1., fcut=1e5),
    'j2-tab': lambda: tb.TabulatedJ2PlaneStress(E, NU, RHO, tb.TabulatedHardening([CURVE, CURVE2], rates=[0.1, 1e3])),
    'hill': lambda: _aniso(an.HillYield(1., 1.1, 0.9, 3.2), _swift()),
    'barlat89': lambda: _aniso(an.Barlat89Yield(1.1, 0.9, 1.05, 0.95, 6.), an.TableHardening([CURVE, CURVE2], rates=[0.1, 1e3])),
    'yld2000': lambda: _aniso(an.Yld2000Yield([0.95, 1.02, 0.98, 1.01, 1.0, 0.97, 1.03, 1.05], 8.),
                              an.SwiftVoceHardening(0.6, 480., 0.005, 0.25, 170., 100., 10.)),
    'laminate': lambda: _lam(_ortho()),
    'hashin': lambda: _lam(_ply(HashinCriterion(300., 200., 12., 40., 15.))),
    'puck': lambda: _lam(_ply(PuckCriterion(300., 200., 12., 40., 15.))),
    'tsaiwu': lambda: _lam(cp.TsaiWuCompSh(40000., 10000., 0.3, 4000., 1.8e-9, 4000., 3000., 200., 12., 150., 40., 15., 15., b=0.1, n=0.5)),
    'ccf3d': lambda: _lam(_ccf()),
    'jcfail': lambda: _fail(fl.JohnsonCookFailure(0.004, ifail_sh=1)),
    'tabfail': lambda: _fail(fl.TabulatedFailure([([-1., 0., 1.], [0.02, 0.006, 0.004])])),
    'biquad': lambda: _fail(fl.BiquadFailure(c3=0.006)),
    'cockcroft': lambda: _fail(fl.CockcroftLathamFailure(1.5)),
    'fld': lambda: _fail(fl.FLDFailure(([-0.2, 0., 0.2], [0.012, 0.004, 0.006]))),
}
_solid = lambda **k: J2JohnsonCookSolid(E, NU, RHO, jc(**k))
_poly = lambda: hy.PolynomialHyperelastic({(1, 0): 30., (0, 1): 8.}, [2e-3], 1.1e-9)
_duct = lambda: fl.FailureMaterial(_solid(), [du.DuctileDamage(
    [(du.DuctileInitiation([[0.02, -1., 0.], [0.01, 1., 0.]]), du.DamageEvolution('displacement', 0.3)),
     (du.ShearInitiation([[0.02, 1.7, 0.], [0.015, 2., 0.]], ks=0.1), du.DamageEvolution('energy', 30.)),
     (du.JohnsonCookInitiation(0.01, 0.02, -1.5), du.DamageEvolution('displacement', 0.2))])])
_X = np.linspace(0., 1., 11)
#: materials of the block C
SOLID_MATERIALS = {
    'elastic': lambda: ElasticSolid(E, NU, RHO),
    'j2': _solid,
    'j2-rate': lambda: _solid(c=0.02, eps_dot0=1., fcut=1e5),
    'j2-tab': lambda: tb.TabulatedJ2Solid(E, NU, RHO, tb.TabulatedHardening([CURVE, CURVE2], rates=[0.1, 1e3])),
    'foam': lambda: fo.TabulatedFoam(1e-9, 1000., 0., fo.CurveTable(_X, 1000. * _X + 2e3 * _X ** 3)),
    'polynomial': _poly,
    'ogden': lambda: hy.OgdenHyperelastic([40., 2.], [1.3, 5.], [2e-3], 1.1e-9),
    'arrudaboyce': lambda: hy.ArrudaBoyceHyperelastic(60., 3., 2e-3, 1.1e-9),
    'viscoelastic': lambda: hy.Viscoelastic(_poly(), [0.3, 0.2], [0.1, 0.], [2e-5, 1e-4]),
    'mullins': lambda: hy.Mullins(_poly(), 2., 0.05, 0.1),
    'ductile': _duct,
    'jcfail': lambda: fl.FailureMaterial(_solid(), [fl.JohnsonCookFailure(0.02, ifail_so=1)]),
}
#: options of the bricks of Abaqus decks
ABAQUS = dict(stress_update='jaumann', bulk_viscosity=(.06, 1.2), bv_form='abaqus')
#: elements of the block C
SOLIDS = {
    'hex': ('hex', Hex8R, {}), 'hex-physical': ('hex', Hex8R, dict(hourglass='physical')),
    'hex-abaqus': ('hex', Hex8R, dict(ABAQUS, hourglass='abaqus')), 'hex-enhanced': ('hex', Hex8R, dict(ABAQUS, hourglass='enhanced')), 'c3d10m': ('tet10', C3D10M, {}),
    'hex-axes': ('hex', fo.Hex8RAxes, {}), 'tshell': ('hex', TShell8, dict(N=3, length='fb')), 'tet4': ('tet4', Tet4, {}),
    'tet4-nodal': ('tet4', Tet4, dict(pressure='nodal')), 'tet10': ('tet10', Tet10M, {}), 'penta6': ('penta6', Penta6, {}),
    'cohesive8': ('hex', Hex8R, {}),
}
SHELLS = {'shell4': Shell4, 'shell4-ithick': lambda c, t, m, **k: Shell4(c, t, m, ithick=True, **k), 'qeph': ShellQEPH,
          'qeph-drill': lambda c, t, m, **k: ShellQEPH(c, t, m, idrill=1, **k), 'shell4fi': Shell4FI, 'shell3': Shell3}


def grid(nx, ny):
    g = lambda i, j: j * (nx + 1) + i
    return np.array([[g(i, j), g(i + 1, j), g(i + 1, j + 1), g(i, j + 1)] for j in range(ny) for i in range(nx)])


def plate(nx, ny, h, x0, angle=0.):
    X = np.array([[h * (i - nx / 2), h * (j - ny / 2), 0.] for j in range(ny + 1) for i in range(nx + 1)])
    c, s = np.cos(angle), np.sin(angle)
    return X @ np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]]) + np.asarray(x0, float)


def hexes(nx, ny, nz, size):
    g = lambda i, j, k: (k * (ny + 1) + j) * (nx + 1) + i
    X = np.array([[i / nx, j / ny, k / nz] for k in range(nz + 1) for j in range(ny + 1) for i in range(nx + 1)]) * size
    return X, np.array([[g(i, j, k), g(i + 1, j, k), g(i + 1, j + 1, k), g(i, j + 1, k), g(i, j, k + 1), g(i + 1, j, k + 1),
                         g(i + 1, j + 1, k + 1), g(i, j + 1, k + 1)] for k in range(nz) for j in range(ny) for i in range(nx)])


class Erosion:
    r""":class:`~crashproof.explicit.failure.TimeStepErosion` of all blocks as a monitor"""

    def __init__(self, tmin):
        self.tmin = tmin

    def after_step(self, solver):
        fl.TimeStepErosion(self.tmin, fscale=1.)(solver)


class Site:
    r"""The assembly under construction: nodes, blocks and the lists of the model"""

    def __init__(self):
        self.X, self.rot, self.v = np.zeros((0, 3)), np.zeros(0, bool), np.zeros((0, 3))
        self.blocks, self.rigid, self.contacts, self.walls = [], [], [], []
        self.loads, self.prescribed, self.monitors, self.mass = [], [], [], {}
        self.kw, self.after = {}, []
        self.links, self.tied = [], []                         # nodes and segments that ties join, and the blocks of the tied patches

    def nodes(self, X, rot, v=(0., 0., 0.)):
        n = len(self.X)
        self.X = np.vstack((self.X, X))
        self.rot = np.r_[self.rot, np.full(len(X), rot, bool)]
        self.v = np.vstack((self.v, np.broadcast_to(np.asarray(v, float), np.shape(X))))
        return np.arange(n, n + len(X))

    def shell(self, conn, t, mat, cls=Shell4, N=3):
        conn = np.concatenate((conn[:, [0, 1, 2]], conn[:, [0, 2, 3]])) if cls is Shell3 else conn
        b = cls(conn, t, mat, **({} if hasattr(mat, 'plies') else {'N': N}))
        self.blocks.append(b)
        return b


def _surface(b, name):
    return Surface(b.conn, 1., E, name, [(b, np.arange(b.ne), np.arange(b.ne))])


# ------------------------------------------------------------------------------------------------
def _base(s, r):
    rng = np.random.default_rng(11)
    XA = plate(NX, NY, H, (0., 0., 0.))
    inner = np.abs(XA[:, 0]) < 19.
    XA[inner, :2] += 0.04 * H * rng.uniform(-1, 1, (int(inner.sum()), 2))
    XA[inner, 2] += 0.02 * H * rng.uniform(-1, 1, int(inner.sum()))
    s.a = s.nodes(XA, True)
    s.A = s.shell(grid(NX, NY), 1., SHELL_MATERIALS[r.get('mat') or 'elastic'](), SHELLS[r.get('shell') or 'shell4'])
    XB = plate(NX, NY, H, (0., 0., 6.))
    XB[:, :2] += 0.04 * H * rng.uniform(-1, 1, (len(XB), 2))
    s.b = s.nodes(XB, True, (0., 0., 1.5e4))
    s.v[s.b, 2] = 1.5e4 * np.cos(XB[:, 0] / 8.)
    s.B = s.shell(grid(NX, NY) + s.b[0], 1.2, _j2(), Shell4)
    s.v[s.a, 2] = -4e4 * ((XA[:, 0] + 20.) / 40.) ** 2
    s.free = bool(r.get('free'))
    if s.free:
        s.loads += [Load(s.a[10:20], 1, FREE[1] / 10.), Load(s.b[5:10], 0, FREE[0] / 5.)]
    else:
        s.prescribed.append(Prescribed(s.a[::NX + 1], (0, 1, 2, 3, 4, 5)))
    s.C = None
    if r.get('solid'):
        kind, cls, kw = SOLIDS[r['solid']]
        size = np.array([10., NY * H, 5.])
        x, c = hexes(2, NY, 1, size) if kind == 'hex' else box_mesh(2, NY, 1, tuple(size), kind)[:2]
        x, c = np.asarray(x, float) + [20., -10., 0.], np.asarray(c)
        edge = s.a[NX::NX + 1]                                 # the free edge of A: common nodes
        d = np.linalg.norm(x[:, None] - s.X[edge][None], axis=2)
        same = d.min(1) < 1e-6
        idx = np.where(same, edge[d.argmin(1)], -1)
        idx[~same] = s.nodes(x[~same], False, (0., 0., -4e4))
        n = idx[~same]
        s.v[n, 1] = 8e3 * s.X[n, 2]                            # shears the block: up to 4e4 at its top
        mat = SOLID_MATERIALS[r.get('smat') or 'elastic']
        s.C = cls(idx[c], mat(), **kw)
        if cls is C3D10M:
            more, parents = add_internal_nodes([s.C], s.X)
            s.nodes(more[len(s.X):], False, s.v[parents].mean(1))
        s.c = np.unique(s.C.conn)
        s.blocks.append(s.C)
        s.cfree = np.setdiff1d(s.c, edge)
        if r['solid'] == 'cohesive8':
            x2 = x + [0., 0., 5.]
            top = s.nodes(x2, False, (3e4, 0., -2e4))
            s.blocks.append(Hex8R(top[c], mat()))
            nl = len(x) // 2
            q = c[:, 4:]                                       # top face of the lower layer
            s.blocks.append(Cohesive8(np.concatenate((idx[q], top[q - nl]), 1), BilinearTractionSeparation(1e5, 60., 60., 0.4, 0.6)))
    if r.get('contact'):
        XP = plate(4, 3, 4.3, (1., 0., 7.4), 0.3)
        s.p = s.nodes(XP, True, (1.5e4, 0., -1e5))
        s.P = s.shell(grid(4, 3) + s.p[0], 1., _j2(eps_max=0.05) if r.get('delete') == 'eps_max' else _j2(), Shell4)      # not QEPH: round-off decides its yielding at an impact


def _line(s, k):
    ia = s.a.reshape(NY + 1, NX + 1)
    pair = np.array([[ia[j, i], ia[j, i] + s.b[0]] for j in (1, 3) for i in (2, 4, 6)])
    m = len(pair)
    L = SpringLaw
    sec = lambda: abaqus_section('RECT', (1.5, 1.))
    if k == 'truss':
        b = Truss(pair, 2., E, NU, RHO, jc(300., 200., 0.5), eps_t=0.05)
    elif k == 'beam':
        b = Beam(pair, 2., 1., 1., 2., E, NU, RHO)
    elif k == 'beam-plastic':
        b = Beam(pair, 2., 1., 1., 2., E, NU, RHO, yield_a=300., hard_b=200., hard_n=0.5, eps_max=0.2)
    elif k == 'beam-released':
        rel = np.zeros((m, 2, 3), bool)
        rel[:, 1, 1:] = True
        b = Beam(pair, 2., 1., 1., 2., E, NU, RHO, release=rel)
    elif k == 'fibre':
        b = FibreBeam(pair, sec(), E, NU, RHO, jc(300., 200., 0.5))
    elif k == 'quadratic':
        mid = s.nodes(0.5 * (s.X[pair[:, 0]] + s.X[pair[:, 1]]), True, 0.5 * (s.v[pair[:, 0]] + s.v[pair[:, 1]]))
        b = QuadraticBeam(np.stack((pair[:, 0], mid, pair[:, 1]), 1), sec(), E, NU, RHO, jc(300., 200., 0.5))
    elif k in ('spring4', 'spring4-massless'):
        b = Spring4(pair, 0. if k.endswith('massless') else 1e-7, L(K=2000., C=0.01))
    elif k in ('spring13', 'spring13-massless'):
        q = k.endswith('massless')
        b = Spring13(pair, 0. if q else 1e-7, 0. if q else 1e-6, [L(K=2000., C=0.005)] * 3 + [L(K=5000.)] * 3)
    elif k == 'kjoint':
        b = [KJoint2(np.r_[p, s.nodes(s.X[p[:1]] + [0., 3., 0.], False)], 2, kn=2000., scf=1., cr=0.05) for p in pair[::2]]
        for x in b:                                            # the third node only gives the axis
            s.prescribed.append(Prescribed(x.conn.reshape(-1)[2:3], (0, 1, 2)))
    s.L = b
    s.blocks += b if isinstance(b, list) else [b]


def _segments(b):
    return quad_segments(b.conn)


def _joint(s, k):
    if k == 'fasteners':
        pts = np.array([[x, y, 3.] for x in (-12., 0., 12.) for y in (-4., 4.)])
        s.blocks.append(Fasteners(pts, [s.A.conn, s.B.conn], FastenerLaw(5e3, 3e3, fn_max=800., fs_max=500., du_f=0.5), radius=4.))
        return
    XD = plate(3, 2, 4., (-9., 0., -1.1), 0.1)
    d = s.nodes(XD, True, (0., 1e4, -2e4))
    D = s.shell(grid(3, 2) + d[0], 1., _j2(), Shell4)
    if k == 'tie-rupture':
        s.blocks.append(TiedType2Rupture(d, s.A.conn, ([0., 1.], [400., 400.]), ([0., 1.], [300., 300.]), 2e4, area=16., dn_max=0.4,
                                         dt_max=0.4, dsearch=3.))
    elif k == 'tie-penalty':
        n, g = surface_pairs(s.X, _segments(D), _segments(s.A), 1.5)
        s.blocks.append(TiePenalty(n, g, 2e4))
        s.links.append(('D', n, g))
        s.tied.append(D)
    else:
        s.blocks.append(CohesiveContact(D.conn, s.A.conn, BilinearTractionSeparation(1e4, 50., 60., 0.4, 0.6), t_main=1., t_sec=1.,
                                        dsearch=3., ignore=True))


def _kin(s, k):
    if k in ('tied', 'tied-rupture'):
        f = s.nodes(plate(3, 2, 4., (9., 0., -1.1), 0.1), True, (0., 0., -2e4))
        F = s.shell(grid(3, 2) + f[0], 1., _j2(), Shell4)
        t = TiedType2(f, s.A.conn, spotflag=5, dsearch=3., ignore=1, rupture=TieRupture(20., 20.) if k == 'tied-rupture' else None)
        s.rigid.append(t)
        if k == 'tied':                                        # the pairs of a tie that breaks stay in the contact
            s.links += group_ties([t], s.X)[2]
            s.tied.append(F)
        return
    if k in ('tie-chain', 'tie-twice'):                        # as the reader of Abaqus decks makes them
        f = s.nodes(plate(3, 2, 4., (9., 0., -1.1), 0.1), True, (0., 0., -2e4))
        g = s.nodes(plate(2, 2, 3., (9., 0., -2.2), 0.2), True, (0., 5e3, -2e4))
        F, G = (s.shell(grid(*n) + q[0], 1., _j2(), Shell4) for n, q in (((3, 2), f), ((2, 2), g)))
        kw = dict(spotflag=5, ignore=1)
        ties = [TiedType2(f, s.A.conn, dsearch=2., name='F', free_rotation=k == 'tie-twice', **kw),
                TiedType2(g, F.conn, dsearch=2., name='G', free_rotation=k == 'tie-chain', **kw)]
        if k == 'tie-twice':
            ties.append(TiedType2(g, s.A.conn, dsearch=3., name='G on A', **kw))
        ties, penalties, links = group_ties(ties, s.X, lambda t: 2e4)
        s.rigid += ties
        s.blocks += penalties
        s.links += links
        s.tied += [F, G]
        return
    edge = s.b[NX::NX + 1]                                     # an edge of B
    m = s.nodes(s.X[edge].mean(0)[None] + [4., 0., 1.], True, (0., 0., 1e4))
    s.mass[m[0]] = 2e-7
    if k == 'rigid':
        s.rigid.append(RigidBody(m[0], edge, mass=CARD, J=(1e-4, 2e-4, 3e-4, 0., 0., 0.)))
        s.loads.append(Load(m, 0, 200.))
    elif k == 'rigid-moved':
        s.rigid.append(RigidBody(m[0], edge, mass=CARD, J=(1e-4,) * 3 + (0.,) * 3, icog=3))
        s.prescribed.append(Prescribed(m, (2, 4), 'velocity', np.array([[-3e4, 1e3]]), Amplitude('table', [0., 2e-5], [0., 1.])))
    elif k == 'rbe2':
        s.rigid.append(RBE2(m[0], edge))
        s.loads.append(Load(m, 0, 200.))
    elif k == 'rbe3':
        s.rigid.append(RBE3(m[0], [(1., edge[::2], '111111'), (0.5, edge[1::2], '111000')]))
        s.loads.append(Load(m, 0, 200.))


def _contact(s, k):
    sB, sP = _surface(s.B, 'B'), _surface(s.P, 'P')
    s.v[s.b, 2] *= 0.3
    if k == 'type7':
        c = [Type7(s.p, sB, secondary_surface=sP, igap=1, fric=0.2, iform=2, idel=1, inacti=5)]
    elif k == 'type11':
        c = [Type11(*(Lines.from_shell_edges(q.segs_np, q.thick_np, E) for q in (sP, sB)), gap_min=1.1, fric=0.2, iform=2, inacti=1)]
    elif k == 'type24':
        c = [Type24(sB, sP, iedge=1, fric=0.2, idel=1)]
    elif k == 'type25':
        cat = lambda q: np.concatenate([getattr(x, q) for x in (sB, sP)])
        c = [Type25(Surface(cat('segs_np'), cat('thick_np'), cat('kseg_np'), 'all',
                            sB.elements + [(b, e, i + sB.ns) for b, e, i in sP.elements]), iedge=1, fric=0.2, idel=1)]
    elif k in ('general', 'edges', 'increment', 'increment-apart'):                                       # one contact of all shells, without the tied pairs
        q = s.nodes(plate(2, 2, 4., (1., 0., 8.1), 0.5), True, (1.5e4, 0., -1e5))
        Q = s.shell(grid(2, 2) + q[0], 1., _j2(), Shell4)
        t = TiedType2(q, s.P.conn, spotflag=5, dsearch=2., name='Q', free_rotation=True, face=0.5 if k.startswith('increment') else 0.)
        s.rigid.append(t)
        s.links += group_ties([t], s.X)[2]
        seg, al, n = [], [], 0
        for b in [s.A, s.B, s.P, Q] + s.tied:
            seg.append(_segments(b))
            al.append((b, np.arange(b.ne), np.arange(n, n + b.ne)))
            n += b.ne
        seg = np.concatenate(seg)
        inc = k.startswith('increment')                        # stiffness of both contacts from the increment, energy-keeping laws: the general contact of the reader
        c = [Type25(Surface(seg, 1., E, 'all shells', al), iedge=0 if inc else 1, fric=0.2, idel=1, **(dict(istf=8, penetration_jump='shift', crossing='passage', border='inside', node_thickness='min') if inc else {}))]
        c[0].tied_pairs = TiedPairs(s.links, seg)
        if k != 'general':                                       # as the reader makes it, with all folds so that more pairs act
            from crashproof.explicit.edge_contact import EdgeContact
            c[0].iedge = 0
            c[0].node_erosion = False                                     # deletions as the reader of Abaqus decks
            c.append(EdgeContact(c[0].surf1, angle=0., fric=0.2, new_borders=False, increment_penalty=inc, border='inside' if inc else 'node', partner=c[0].name if k == 'increment' else None))
            c[1].tied_pairs = c[0].tied_pairs
    s.contacts += c


def _load(s, k):
    ramp = Amplitude('table', [0., 3e-5, 8e-5], [0., 1., 0.5])
    row = s.a.reshape(NY + 1, NX + 1)[:, 5]
    al = [(s.A, np.arange(s.A.ne), np.arange(s.A.ne))]
    if k == 'force':
        s.loads += [Load(row, 2, np.linspace(100., 200., len(row)), ramp), Load(row, 4, 200., ramp)]
    elif k == 'force-smooth':
        s.loads.append(Load(row, 0, 300., Amplitude('smooth', T=8e-5)))
    elif k == 'pressure':
        s.loads.append(Pressure(s.A.conn, 10., ramp, elements=al, idel=1))
    elif k == 'velocity':
        s.prescribed.append(Prescribed(row, (1, 5), 'velocity', np.array([4e3, 200.]), ramp))
    elif k == 'displacement':
        s.prescribed.append(Prescribed(row, (1, 3), 'displacement', np.array([0.3, 0.02]), Amplitude('smooth', T=8e-5)))
    elif k == 'gravity':                                       # of a part of the elements, with the point masses
        al = [(s.B, np.arange(s.B.ne // 2))] + [(b, np.arange(b.ne)) for b in (s.A, s.C) if b is not None]

        def add(m):                                            # at the end: a moving wall brings a node of its own
            m.loads.append(ElementGravity(m.blocks, m.nn, 2, GRAVITY, Amplitude() if s.free else ramp, elements=al, added=m.added_mass))
            m.blocks.append(m.loads[-1])
        s.after.append(add)


def _wall(s, k):
    n = s.cfree if s.C is not None else s.a[(s.X[s.a, 0] > 10.)]
    if k == 'plane':
        s.walls.append(RigidWallPlane((25., 0., 1.), (25., 0., -0.6), nodes=n, slide=2, fric=0.2))
    elif k == 'plane-moving':
        m = s.nodes(np.array([[25., 0., -1.2]]), False)
        s.walls.append(RigidWallPlane((25., 0., 1.), nodes=n, node=int(m[0]), slide=2, fric=0.3, mass=2e-5, v0=(0., 0., 1e4)))
    elif k == 'sphere':
        s.walls.append(rs.RigidWallSphere(40., (25., 0., -20.6), nodes=n))
    elif k == 'cylinder':
        s.walls.append(rs.RigidWallCylinder((25., 1., -10.6), 20., (25., 0., -10.6), nodes=n, slide=2, fric=0.2))
    elif k == 'parallelogram':
        s.walls.append(rs.RigidWallParallelogram((40., -14., -0.6), (8., 14., -0.6), (8., -14., -0.6), nodes=n, slide=1))
    elif k == 'mass-scaling-contact':
        s.after.append(lambda m: m.walls.insert(0, NodalContactMassScaling(m.contacts, 8e-7, 0.9)))


def _hook(s, k):
    if k == 'rayleigh':
        s.after.append(lambda m: dp.add_damping(m, dp.RayleighDamping(alpha=(4e3, 4e3, 6e3, 1e3, 1e3, 1e3), beta=2e-8)))
    elif k == 'dynamic':
        s.after.append(lambda m: dp.add_damping(m, dp.DynamicRelaxation(2e-3, nodes=np.arange(m.nn // 3, m.nn), tstart=2e-5, tstop=8e-5)))
    elif k == 'kinetic':
        s.after.append(lambda m: dp.add_damping(m, dp.KineticRelaxation()))
    elif k == 'shell-viscosity':
        s.after.append(lambda m: (set_shell_viscosity(m, 0.06), set_line_viscosity(m, 0.06)))
    elif k == 'pretension-solid':
        n = s.c[np.abs(s.X[s.c, 0] - 25.) < 1e-6]
        s.after.append(lambda m: pt.add_pretension(m, pt.PretensionSection(pt.SurfaceCut(n, (1., 0., 0.)), 3e3, t_lock=4e-5, damping_ratio=0.2)))
    elif k == 'pretension-line':
        s.after.append(lambda m: pt.add_pretension(m, pt.PretensionSection(pt.ElementCut(s.L, [1, 3]), (150., 100.), t_lock=5e-5,
                                                                           damping_ratio=0.1)))


def _dt(s, k):
    if k == 'nodal':
        s.kw['dt_nodal'] = 'interface'
    elif k == 'mass-scaling':
        s.kw['dt_min_target'] = 8e-7
    elif k == 'element-bound':
        s.after.append(set_step_bound)
    elif k == 'ams':
        ok = [i for i, b in enumerate(s.blocks) if isinstance(b, (Shell4, Shell3, Hex8R))]
        # free: the residual of the solve is a resultant, sqrt(tol) of the largest impulse (Notes of AMS); round-off for the closed forms
        s.kw['ams'] = AMS(1.2e-6, tol=1e-26 if s.free else 1e-8, blocks=None if len(ok) == len(s.blocks) else ok, contact_dt=True)


def _sensor(s, k):
    ia, ib = int(s.a[NX // 2 + 2 * (NX + 1)]), int(s.b[NX // 2 + 2 * (NX + 1)])
    d = float(np.linalg.norm(s.X[ib] - s.X[ia]))
    if k == 'gate-contact':
        x = se.DistanceSensor(ia, ib, dmin=d - 0.05, dmax=d + 0.012, name='near')
        t = se.TimeSensor(1e-6, 5e-6)                              # on before the parts touch, off in the impact
        g = se.AndSensor(x, t)
        s.monitors += [x, t, g]
        s.contacts = [se.GatedContact(c, g) for c in s.contacts]
    elif k == 'gate-load':
        x = [se.EnergySensor([s.A], iemax=20., name='IE of A'), se.TimeSensor(2e-5, 9e-5), se.VelocitySensor(ib, 5e3, tdelay=3e-6)]
        x.append(se.TimeSensor(8e-5))
        x.append(se.NotSensor(x[3]))
        both = se.AndSensor(x[1], x[4])
        any_ = se.OrSensor(x[0], both)
        s.monitors += x + [both, any_]
        s.loads.append(Load(s.b[20:24], 2, 80., se.SensorAmplitude(Amplitude('table', [0., 2e-5], [0., 1.]), any_)))
    elif k == 'stop':
        x = se.ArrestSensor(ib, tdelay=1e-5, name='arrest')
        late = se.TimeSensor(7e-5)
        s.monitors += [x, late, se.StopCriteria(emax=0.9, dt_min=1e-12, sensors=[late])]


def _delete(s, k):
    if k == 'eps_max':
        s.B.material = _j2(eps_max=0.002)
        s.v[s.b, 2] *= 1.5
    elif k == 'dt-delete':
        s.after.append(lambda m: set_dt_delete(m, ratio=0.97, blocks=[m.blocks.index(s.B)]))
    elif k == 'dt-damaged':
        s.after.append(lambda m: set_dt_damaged(m, blocks=[m.blocks.index(s.A)]))
    elif k == 'dt-erosion':
        s.monitors.append(Erosion(8.2e-7))


def _output(s, k):
    if k == 'section':
        ia = s.a.reshape(NY + 1, NX + 1)
        el = np.nonzero(np.isin(s.A.conn, ia[:, 4]).any(1) & np.isin(s.A.conn, ia[:, 5]).any(1))[0]
        x = Section(ia[:, 4], [(s.A, el)])
        s.after.append(lambda m: attach_sections(m, [x]))
    else:                                                      # attached by ways.py after the set-up of the solver
        if k == 'sets':                                        # the request of a deck: a set with parts of two plates, and the block
            s.after.append(lambda m: _deck(s, m))
        s.after.append(lambda m: setattr(m, 'output', k))


def _deck(s, m):
    r"""What the reader of Abaqus decks notes for the energies of element sets"""
    n = 0
    for b in [s.A, s.B] + [s.C] * (s.C is not None):
        b.abaqus_elements = np.arange(n, n + b.ne)
        n += b.ne
    na = s.A.ne
    sets = [('PLATES', np.arange(na // 2, na + s.B.ne // 2))]
    if s.C is not None:
        sets.append(('BLOCK', s.C.abaqus_elements))
    m.abaqus = SimpleNamespace(output=dict(node_history=[('TIP', np.array([8, 17, 26]), ['U3'])], contact_history=[], set_energies=[
        (name, e, ['ALLIE', 'ALLKE', 'ALLPD']) for name, e in sets]))


#: functions of the factors, in the order in which they act
ADD = dict(line=_line, joint=_joint, kin=_kin, contact=_contact, load=_load, wall=_wall, hook=_hook, delete=_delete, sensor=_sensor, dt=_dt,
           output=_output)
#: levels of each factor; ``None`` (left out) is a level of all but the first
FACTORS = {
    'shell': tuple(SHELLS), 'mat': tuple(SHELL_MATERIALS), 'solid': (None,) + tuple(SOLIDS), 'smat': (None,) + tuple(SOLID_MATERIALS),
    'line': (None, 'truss', 'beam', 'beam-plastic', 'beam-released', 'fibre', 'quadratic', 'spring4', 'spring4-massless', 'spring13',
             'spring13-massless', 'kjoint'),
    'joint': (None, 'fasteners', 'tie-rupture', 'cohesive-contact', 'tie-penalty'),
    'kin': (None, 'tied', 'tied-rupture', 'rigid', 'rigid-moved', 'rbe2', 'rbe3', 'tie-chain', 'tie-twice'),
    'contact': (None, 'type7', 'type11', 'type24', 'type25', 'general', 'edges', 'increment', 'increment-apart'),
    'load': (None, 'force', 'force-smooth', 'pressure', 'velocity', 'displacement', 'gravity'),
    'wall': (None, 'plane', 'plane-moving', 'sphere', 'cylinder', 'parallelogram', 'mass-scaling-contact'),
    'hook': (None, 'rayleigh', 'dynamic', 'kinetic', 'pretension-solid', 'pretension-line', 'shell-viscosity'),
    'delete': (None, 'eps_max', 'dt-delete', 'dt-damaged', 'dt-erosion'),
    'sensor': (None, 'gate-contact', 'gate-load', 'stop'),
    'dt': (None, 'nodal', 'mass-scaling', 'ams', 'element-bound'),
    'output': (None, 'section', 'strength', 'agent', 'sets'),
}


def needs(r):
    r"""Reason why a row makes no sense (a level without the part that it acts on), or ``None``"""
    if bool(r.get('solid')) != bool(r.get('smat')):
        return 'solid and smat go together'
    if (r.get('solid') == 'hex-axes') and r['smat'] not in ('foam',):
        return 'Hex8RAxes: the axes of the honeycomb'
    if r.get('hook') == 'pretension-solid' and not r.get('solid'):
        return 'pretension of the block without a block'
    if r.get('hook') == 'pretension-line' and r.get('line') not in ('beam', 'beam-plastic', 'fibre', 'truss'):
        return 'pretension of a line element'
    if (r.get('sensor') == 'gate-contact' or r.get('wall') == 'mass-scaling-contact') and not r.get('contact'):
        return 'acts on a contact'
    if r.get('delete') == 'dt-damaged' and r.get('mat') not in ('hashin', 'puck'):
        return 'time step of damaged plies'
    return None


def build(row, scale=1., end=T):
    r"""The model of ``row``; ``scale`` multiplies the coordinates of the plate P and all initial velocities (another design)"""
    r = {k: v for k, v in row.items() if v is not None}
    if r.get('solid') == 'hex-axes':
        r['smat'] = 'foam'
    s = Site()
    _base(s, r)
    for k, f in ADD.items():
        if r.get(k):
            f(s, r[k])
    if r.get('free') and r.get('kin'):                         # velocities that satisfy the constraints: a tie would overwrite others
        s.v[(s.X[:, 2] < 5.5) & s.rot] = (0., 0., -2e4)
        s.v[(s.X[:, 2] > 5.5) & (s.X[:, 2] < 7.2) & s.rot] = (0., 0., 1e4)
    am = np.zeros(len(s.X))
    for k, v in s.mass.items():
        am[k] = v
    if any(isinstance(b, RigidBody) for b in s.rigid) and s.walls:
        s.walls.insert(0, RigidPredictor(s.rigid))
    m = CrashModel(X0=s.X, rot=s.rot, blocks=s.blocks, rigid=s.rigid, contacts=s.contacts, walls=s.walls, loads=s.loads,
                   prescribed=s.prescribed, monitors=s.monitors, v0=scale * s.v, added_mass=am, T=end * row.get('end', 1.), **s.kw)
    for f in s.after:
        f(m)
    return m
