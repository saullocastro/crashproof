r"""Rigid ball on a block meshed with Tet4, Tet10M or Penta6: contact and energy balance

A rigid steel ball (radius 8 mm, icosphere of 320 triangles, rigid body with the mass and the
inertia of the full sphere) hits the centre of a 40 x 40 x 20 mm block (bottom face fixed) at
10 m/s. Contact :class:`~crashproof.explicit.contact.Type25` between the outer faces of the
block (:func:`~crashproof.explicit.tetpenta.external_faces`, stiffness ``K S^2 / V``) and the
ball. Units mm, t, s, N, MPa.

Checks, for each element kind and an elastic and an elastic-plastic block:

* energy balance ``|ALLKE + ALLIE + ALLCT - KE0| / KE0`` over the run (no viscosity in the
  contact, bulk viscosity of the solid included in ALLIE),
* the ball rebounds (elastic case: coefficient of restitution close to 1 apart from the
  energy left in the waves of the block),
* no penetration: the largest depth of block nodes inside the ball, relative to the element
  size,
* contact duration and peak force against Hertz (elastic half-space, rigid sphere; the
  block is finite and coarse, so only the order is compared).

Usage: ``python impact.py [outdir]``; writes ``summary_impact.txt``.
"""
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
from crashproof.explicit.contact import Surface, Type25  # noqa: E402
from crashproof.explicit.hex8r import ElasticSolid  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.rigid import RigidBody  # noqa: E402
from crashproof.explicit.plane_stress import JohnsonCookHardening  # noqa: E402
from crashproof.explicit.solid_materials import J2JohnsonCookSolid  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.tetpenta import (Penta6, Tet4, Tet10M, box_mesh,  # noqa: E402
                                          external_faces, face_stiffness)

E, NU, RHO = 70e3, 0.3, 2.7e-9            # aluminium block
R, RHOB, V0 = 8., 7.85e-9, 1e4            # steel ball, 10 m/s
L, H, N = 40., 20., (8, 8, 4)


def icosphere(level=2):
    t = (1 + 5 ** 0.5) / 2
    v = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t],
         [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
         [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
         [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(level):
        mid, nf = {}, []

        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid:
                p = v[a] + v[b]
                v.append(p / np.linalg.norm(p))
                mid[k] = len(v) - 1
            return mid[k]
        for a, b, c in f:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        f = nf
    return np.array(v), np.array(f)


def run(kind, plastic, out=None):
    X, conn = box_mesh(*N, (L, L, H), kind=kind)
    X[:, :2] -= L / 2
    nb = len(X)
    if plastic:
        mat = J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(a=100., b=300., n=0.3),
                                 pressure='hypo')
    else:
        mat = ElasticSolid(E, NU, RHO)
    cls = {'tet4': Tet4, 'tet10': Tet10M, 'penta6': Penta6}[kind]
    blk = cls(conn, mat, bulk_viscosity=(0.06, 1.2))
    segs, el = external_faces(conn, X)
    K = E / (3 * (1 - 2 * NU))
    kseg = face_stiffness(segs, el, X, _volumes(cls(conn, mat), X), K, conn.shape[1])
    surf_b = Surface(segs, thick=0., kseg=kseg,
                     elements=[(blk, int(e), i) for i, e in enumerate(el)])
    vs, fs = icosphere(2)
    gap0 = 0.2
    xb = vs * R + np.array([0., 0., H + R + gap0])
    segb = np.c_[fs, fs[:, 2]] + nb
    centre = nb + len(vs)
    surf_s = Surface(segb, thick=0., kseg=float(np.median(kseg)))
    Xall = np.vstack([X, xb, [[0., 0., H + R + gap0]]])
    mb = RHOB * 4 / 3 * math.pi * R ** 3
    Jb = 0.4 * mb * R ** 2
    added = np.zeros(len(Xall))
    added[nb:centre] = mb / len(vs)      # mass on the surface nodes (contact time step)
    rb = RigidBody(centre, np.arange(nb, centre), mass=0., J=(Jb, Jb, Jb, 0, 0, 0), ispher=1)
    v = np.zeros_like(Xall)
    v[nb:, 2] = -V0
    ct = Type25(surf_b, surf_s, vis_s=0.)
    bottom = np.where(X[:, 2] < 1e-9)[0]
    Tc = 2.87 * (mb ** 2 / (R * (E / (1 - NU ** 2)) ** 2 * V0)) ** 0.2     # Hertz duration
    T = gap0 / V0 + 2.5 * Tc
    model = CrashModel(X0=Xall, blocks=[blk], rigid=[rb], contacts=[ct], v0=v,
                       added_mass=added, prescribed=[Prescribed(bottom, (0, 1, 2))], T=T)
    s = CrashSolver(model)
    ke0 = s.E['ALLKE']
    err, fz, tt, pen = [], [], [], 0.
    t0 = time.time()
    h = L / N[0]
    while s.t < T * (1 - 1e-12):
        s.step()
        e = s.E
        err.append((e['ALLKE'] + e['ALLIE'] + e['ALLCT'] - ke0) / ke0)
        c = (s.X0[centre] + s.u[centre]).cpu().numpy()
        xbk = (s.X0[:nb] + s.u[:nb]).cpu().numpy()
        d = R - np.linalg.norm(xbk - c, axis=1)
        pen = max(pen, float(d.max()))
        tt.append(s.t)
        fz.append(float(ct.npairs > 0))
    vz = float(s.v[centre, 2])
    on = np.array(tt)[np.array(fz) > 0]
    tcon = on[-1] - on[0] if len(on) else 0.
    eie, ect = s.E['ALLIE'], s.E['ALLCT']
    keb = 0.5 * mb * vz ** 2
    res = dict(kind=kind, plastic=plastic, ne=len(conn), inc=s.inc, cpu=time.time() - t0,
               err=float(np.max(np.abs(err))), e_end=float(err[-1]), vz=vz, cor=vz / V0,
               keball=keb / ke0, ie=eie / ke0, ct=ect / ke0, pen=pen / h,
               tcon=tcon, tc_hertz=Tc, pd=s.E.get('ALLPD', 0.) / ke0)
    return res


def _volumes(blk, X):
    blk._tables(torch.device('cpu'), torch.float64)
    return blk._geom(torch.as_tensor(X[blk.conn], dtype=torch.float64))['W'].sum(1).numpy()


def main(out='.'):
    rows = []
    for kind in ('tet4', 'tet10', 'penta6'):
        for plastic in (False, True):
            r = run(kind, plastic)
            rows.append(r)
            print(r, flush=True)
    hdr = ('kind     law    ne  inc  max|dE|/KE0  E_end  cor     KEball  IE     CT      PD     '
           'pen/h   tcon/tHertz')
    lines = [hdr]
    for r in rows:
        lines.append(f"{r['kind']:7s} {'J2' if r['plastic'] else 'el':5s} {r['ne']:5d} {r['inc']:5d} "
                     f"{r['err']:.2e}  {r['e_end']:+.1e} {r['cor']:+.3f}  {r['keball']:.3f}  "
                     f"{r['ie']:.3f}  {r['ct']:+.1e} {r['pd']:.3f}  {r['pen']:.3f}  "
                     f"{r['tcon'] / r['tc_hertz']:.2f}")
    txt = '\n'.join(lines)
    print(txt)
    with open(os.path.join(out, 'summary_impact.txt'), 'w') as f:
        f.write(txt + '\n')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '.')
