r"""Cost per increment of the reproducible scatter sums (``set_deterministic``) on CUDA

Cases (each built and run with the option off and on, twice in alternation):

- ``plate7``: two stacked torch Shell4 plates (``--nx`` x ``--nx`` elements each), the upper one
  moving down onto the lower one (edges clamped) through a torch Type7 contact;
- ``platecc``: the same plates bonded by a :class:`CohesiveContact` (offset 'auto'), the upper
  plate pushed up in its centre (damage and release);
- ``tube_torch`` / ``tube_full``: the composite tube of ``verif/crash/fused/tube_plydamage.py``
  with torch blocks and contacts, or compiled shells, contact and rigid bodies (CUDA graph).

    python verif/crash/layer_contact/det_cost.py --cases plate7,platecc --device cuda
    python verif/crash/layer_contact/det_cost.py --cases tube_full --tube starter engine
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))

from crashproof.explicit.determinism import set_deterministic  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


def plates(nx, gap_extra=0.):
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    from crashproof.explicit.shell4 import Shell4
    L, t = 100., 1.
    xs = np.linspace(0, L, nx + 1)
    P = np.array([[x, y, 0.] for y in xs for x in xs])
    conn = np.array([[j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1,
                      (j + 1) * (nx + 1) + i] for j in range(nx) for i in range(nx)])
    npl = len(P)
    X = np.vstack([P, P + [0, 0, t + gap_extra]])
    mat = ElasticPlaneStress(70., 0.3, 2.7e-6)
    edge = np.where((P[:, 0] < 1e-9) | (P[:, 0] > L - 1e-9) | (P[:, 1] < 1e-9) | (P[:, 1] > L - 1e-9))[0]
    centre = np.where(np.hypot(P[:, 0] - L / 2, P[:, 1] - L / 2) < L / 6)[0]
    return X, conn, npl, [Shell4(conn, t, mat), Shell4(conn + npl, t, mat)], edge, centre


def make(case, a):
    from crashproof.explicit.model import CrashModel, Prescribed
    if case.startswith('tube'):
        import tube_plydamage as tp
        b = tp.main.__globals__['argparse'].Namespace(
            starter=a.tube[0], engine=a.tube[1], crit='hashin', eta=0., strength=1., v0=0., pthick=None,
            dmax=1., failure='fibre', dtdel_ratio=0.1, dtdel_element=False, dt_damaged=False,
            jump='stiffness', deterministic=False, device=a.device, ply_kw=dict(dmax=1., failure='fibre'))
        return tp.make(b, case.split('_')[1])[1]
    from crashproof.explicit.contact import Surface, Type7
    X, conn, npl, blocks, edge, centre = plates(a.nx, 0.05 if case == 'plate7' else 0.)
    v0 = np.zeros((len(X), 3))
    pres = [Prescribed(edge, (0, 1, 2, 3, 4, 5))]
    if case == 'plate7':
        v0[npl:, 2] = -20.
        ct = Type7(np.arange(npl, 2 * npl), Surface(conn, thick=1., kseg=70.), igap=1000, gap_min=1.)
        return CrashSolver(CrashModel(X, rot=np.ones(len(X), bool), blocks=blocks, contacts=[ct],
                                      prescribed=pres, v0=v0, T=1e3), device=a.device)
    from crashproof.explicit.cohesive import BilinearTractionSeparation
    from crashproof.explicit.cohesive_contact import CohesiveContact
    law = BilinearTractionSeparation(EN=1e3, ES=4e2, TN=0.03, TS=0.04, GIC=0.5e-3, GIIC=1e-3, eta=2.)
    cc = CohesiveContact(conn + npl, conn, law, t_main=1., t_sec=1., layer_contact=False)
    v0[npl + centre, 2] = 20.
    return CrashSolver(CrashModel(X, rot=np.ones(len(X), bool), blocks=blocks + [cc],
                                  prescribed=pres, v0=v0, T=1e3), device=a.device)


def sync(dev):
    if str(dev).startswith('cuda'):
        torch.cuda.synchronize()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--cases', default='plate7,platecc')
    ap.add_argument('--nx', type=int, default=40)
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--warm', type=int, default=30)
    ap.add_argument('--rep', type=int, default=2)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--tube', nargs=2, default=None)
    a = ap.parse_args(argv)
    torch.set_default_dtype(torch.float64)
    for case in a.cases.split(','):
        res = {False: [], True: []}
        for r in range(a.rep):
            for on in (False, True):
                set_deterministic(on)
                s = make(case, a)
                for _ in range(a.warm):
                    s.step()
                sync(a.device)
                t0 = time.time()
                for _ in range(a.n):
                    s.step()
                sync(a.device)
                ms = 1e3 * (time.time() - t0) / a.n
                res[on].append(ms)
                print('%-10s rep %d det %-5s: %.3f ms/increment (t = %.4g, ALLIE %.6g)'
                      % (case, r, on, ms, float(s.t), float(s.E['ALLIE'])), flush=True)
                del s
                if a.device == 'cuda':
                    torch.cuda.empty_cache()
        off, on = min(res[False]), min(res[True])
        print('SUMMARY %-10s off %.3f  on %.3f ms/increment  (+%.1f %%)' % (case, off, on, 100 * (on / off - 1)),
              flush=True)
    set_deterministic(False)


if __name__ == '__main__':
    main()
