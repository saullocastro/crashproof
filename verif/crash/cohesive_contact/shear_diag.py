r"""Diagnosis of offset='normals' in the impact demonstrator: is its damage caused by the
transverse shear of the Reissner-Mindlin layers?

Runs the demonstrator of :mod:`impact_demo` (offset given on the command line, default
``'normals'``) to a short time and, every increment, carries along each interface a shadow
:class:`~crashproof.explicit.cohesive_contact.CohesiveContact` with ``offset='filtered'`` (arms
turned with the hourglass-free rotation of the segments around the node, i.e. the director of
the one-point shell, transverse shear included) on the same nodes. The recorded results
(``results/shear_diag_normals_h1.6*``) were made with the shadow offset ``'averaged'`` (mean
rotation of the segments), removed in 2026-12; they are historical. The shadow adds no force; it
gives the separation of the same pair with Mindlin arms. Also computed: the prediction of the
difference from the shells' own transverse shear strains, `\boldsymbol\delta_{avg} -
\boldsymbol\delta_{nrm} \approx -\boldsymbol R (\tfrac{t_s}{2}\bar{\boldsymbol\gamma}_s +
\tfrac{t_m}{2}\bar{\boldsymbol\gamma}_m)`, `\bar{\boldsymbol\gamma}` the node average of the
element shear strains `\gamma = (k \boldsymbol G_{ts})^{-1}\boldsymbol\tau` turned to global
axes (`\gamma_{xz}\boldsymbol e_1 + \gamma_{yz}\boldsymbol e_2`).

Output ``results/shear_diag_<offset>_h<h>.npz``: time series (max over the pairs of the
tangential separations of the model, of the shadow and of the prediction, damaged area) and
snapshots of the pair values at the first damage and at fixed times.

    ~/bin/pyfex verif/crash/cohesive_contact/shear_diag.py [offset] [h] [T]
"""
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
import impact_demo as demo  # noqa: E402
from crashproof.explicit.cohesive import BilinearTractionSeparation  # noqa: E402
from crashproof.explicit.cohesive_contact import CohesiveContact  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


class _Proxy:
    def __init__(self, s):
        self.X0, self.u, self.w = s.X0, s.u, s.w
        self.fint = torch.zeros_like(s.u)
        self.mint = torch.zeros_like(s.u)


def node_gamma(shell, s):
    r"""Node average of the element transverse shear strain vectors (global axes), (nn, 3)"""
    xe = (s.X0 + s.u)[shell.c]
    R = shell.geometry(xe)[0]
    Gts = getattr(shell.material, 'Gts', None)
    if Gts is not None:
        g = torch.linalg.solve(shell.kshear * Gts, shell.tau)
    else:
        G = shell.material.E / (2. * (1. + shell.material.nu))
        g = shell.tau / (shell.kshear * G)
    gv = torch.einsum('eji,ej->ei', R[:, :2], g)          # gxz e1 + gyz e2
    out = torch.zeros(s.nn, 3, dtype=s.u.dtype)
    cnt = torch.zeros(s.nn, dtype=s.u.dtype)
    c = shell.c.reshape(-1)
    out.index_add_(0, c, gv.repeat_interleave(4, 0))
    cnt.index_add_(0, c, torch.ones_like(c, dtype=s.u.dtype))
    return out / cnt.clamp_min(1.)[:, None]


def main(offset='normals', hx=1.6, T=4e-4):
    torch.set_default_dtype(torch.float64)
    import impact_demo
    orig = CohesiveContact.__init__

    def init(self, *a, **k):
        k.setdefault('offset', offset)
        orig(self, *a, **k)
    CohesiveContact.__init__ = init
    m, itfs, wall, wn, npl = impact_demo.build(hx, T, **impact_demo.ONEPOINT)
    CohesiveContact.__init__ = orig
    shells = m.blocks[:3]
    s = CrashSolver(m)
    big = BilinearTractionSeparation(EN=demo.COH['EN'], ES=demo.COH['ES'], TN=1e3, TS=1e3,
                                     GIC=1e6, GIIC=1e6)
    tk = [1., 2., 1.]
    shadows = []
    for k, it in enumerate(itfs):
        sh = CohesiveContact(it.secondary, it.main, big, t_main=tk[k], t_sec=tk[k + 1],
                             offset='filtered', name='shadow %d' % k)
        sh.setup(s)
        assert torch.equal(sh.sec, it.sec)
        shadows.append(sh)
    ts, rows, snaps = [], [], {}
    first = [None, None]
    tsnap = [1e-4, 2e-4, 3e-4, 4e-4, 6e-4, 8e-4, 1e-3]

    def pair_values(k):
        it, sh = itfs[k], shadows[k]
        x = s.X0 + s.u
        R = sh._frame(x)[0]
        gs, gm = node_gamma(shells[k + 1], s), node_gamma(shells[k], s)
        gmc = (it.H[:, :, None] * gm[it.seg]).sum(1)
        pred = -torch.einsum('eij,ej->ei', R, 0.5 * tk[k + 1] * gs[it.sec] + 0.5 * tk[k] * gmc)
        return dict(X=s.X0[it.sec].numpy(), d_model=it.delta.numpy().copy(),
                    d_avg=sh.delta.numpy().copy(), pred=pred.numpy(), D=it.D.numpy().copy(),
                    active=it.active.numpy().copy())

    def cb(s):
        for sh in shadows:
            sh.forces(_Proxy(s), s.t - cb.tprev)
        cb.tprev = s.t
        if s.inc % 10 == 0 or any(f is None and bool((it.D > 0).any()) for f, it in zip(first, itfs)):
            row = [s.t, float(s.u[wn, 2])]
            for k, it in enumerate(itfs):
                pv = pair_values(k)
                tn = lambda a: np.linalg.norm(a[:, :2], axis=1)
                row += [tn(pv['d_model']).max(), tn(pv['d_avg']).max(),
                        tn(pv['d_model'] - pv['d_avg']).max(), tn(pv['pred']).max(),
                        float((it.area * (it.D > 0)).sum()), float((it.D > 0).sum())]
                if first[k] is None and bool((it.D > 0).any()):
                    first[k] = s.t
                    snaps['first%d' % k] = pv
                    print('first damage itf %d at t=%.4g' % (k, s.t), flush=True)
            ts.append(s.t)
            rows.append(row)
        for tt in list(tsnap):
            if s.t >= tt:
                for k in range(2):
                    snaps['t%g_%d' % (tt, k)] = pair_values(k)
                tsnap.remove(tt)
                print('snapshot t=%g' % tt, flush=True)
    cb.tprev = 0.
    t0 = time.time()
    s.run(every=1, callback=cb)
    print('wall %.0f s, %d increments' % (time.time() - t0, s.inc))
    out = os.path.join(HERE, 'results', 'shear_diag_%s_h%g.npz' % (offset, hx))
    flat = {'%s__%s' % (a, b): v for a, d in snaps.items() for b, v in d.items()}
    np.savez_compressed(out, hist=np.array(rows), first=np.array([np.nan if f is None else f
                                                                  for f in first]), **flat)
    print('saved', out)


if __name__ == '__main__':
    off = sys.argv[1] if len(sys.argv) > 1 else 'normals'
    hx = float(sys.argv[2]) if len(sys.argv) > 2 else 1.6
    T = float(sys.argv[3]) if len(sys.argv) > 3 else 4e-4
    main(off, hx, T)
