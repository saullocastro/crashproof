r"""Contact energy and late time step of the composite tube with time-step deletion.

The tube of ``verif/crash/fused/tube_plydamage.py`` (deck strengths, Hashin, immediate deletion,
compiled shells, contact and rigid bodies on the device, no CUDA graphs so that the contact
force of each increment can be read) runs to ``--tend`` with the options of the tube script
(``--dtdel-ratio``, ``--dmax``, ``--dt-damaged``...). At every increment the work of the contact
forces on each node, `\Delta W_I = -\tfrac12 (f^{n} + f^{n+1})_I \cdot \Delta u_I` (the terms of
the contact energy ALLCT, ``_Interface._assemble``), is added to

* the node (cumulative, (nn,)),
* a bucket of the node at that increment: rigid-body node, shell node with all its shells
  alive and never next to a deleted shell, shell node whose last neighbouring deletion was
  0-19, 20-199 or >= 200 increments before, node with all its shells deleted.

Every ``--every`` increments one line: time, ALLCT, the contact energy split (elastic energy
of the normal penalty, damping, friction), the buckets, the deleted shells, the time step and
what controls it (smallest element time step and its block/element, smallest nodal time step
and its node, contact time step). At the end the nodes with the most negative cumulative work.

    python verif/crash/plydt/diag_contact.py starter engine --dtdel-ratio 0.1 --tend 2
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

import tube_plydamage as tp  # noqa: E402
from crashproof.explicit.fused_contact import fuse_contacts  # noqa: E402
from crashproof.explicit.fused_rigid import fuse_rigid  # noqa: E402
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

BUCKETS = ('rigid', 'intact', 'del<20', 'del<200', 'del>=200', 'free', 'other')


def make(a):
    r"""As ``tube_plydamage.make(a, 'full')`` without CUDA graphs"""
    import warnings
    from crashproof.explicit.from_radioss import model_from_radioss
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_radioss(a.starter, a.engine, strict=False)
    m.rigid = [r for r in m.rigid if len(np.atleast_1d(r.slaves)) > 0]
    tp.replace_plies(m, a.crit, a.eta, a.strength, None, **a.ply_kw)
    lay = [i for i, b in enumerate(m.blocks) if b in tp.layered(m)]
    if a.dtdel_ratio > 0:
        from crashproof.explicit.shell4 import set_dt_delete
        kw = dict(per_element=True) if a.dtdel_element else {}
        set_dt_delete(m, ratio=a.dtdel_ratio, blocks=lay, **kw)
    if a.dt_damaged:
        from crashproof.explicit.shell4 import set_dt_damaged
        set_dt_damaged(m, blocks=lay)
    c = m.contacts[0]
    if a.inacti is not None:
        c.inacti = a.inacti                    # 0: initial penetrations kept fixed; 5: relaxed
    if a.no_pjump:
        c.penetration_jump = False
    if a.fric is not None:
        c.fric = a.fric
    fuse_model(m)
    if a.torch_contact:
        c.diag_energy = True                   # torch Type25 with the energy attribution
    else:
        fuse_contacts(m)
    fuse_rigid(m)
    s = CrashSolver(m, device=a.device, device_time=a.device == 'cuda' and not a.torch_contact, cuda_graph=False)
    return m, s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('starter')
    ap.add_argument('engine')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--crit', default='hashin')
    ap.add_argument('--eta', type=float, default=0.)
    ap.add_argument('--strength', type=float, default=1.)
    ap.add_argument('--dmax', type=float, default=1.)
    ap.add_argument('--failure', default='fibre')
    ap.add_argument('--dtdel-ratio', type=float, default=0.1)
    ap.add_argument('--dtdel-element', action='store_true')
    ap.add_argument('--dt-damaged', action='store_true')
    ap.add_argument('--inacti', type=int, default=None, help='contact Inacti (deck: 5)')
    ap.add_argument('--no-pjump', action='store_true', help='contact without the penetration-jump limit')
    ap.add_argument('--torch-contact', action='store_true',
                    help='torch Type25 (not fused) with the diag_energy attribution of the contact energy')
    ap.add_argument('--fric', type=float, default=None, help='contact friction coefficient (deck: 0.25)')
    ap.add_argument('--tend', type=float, default=2.)
    ap.add_argument('--every', type=int, default=500)
    ap.add_argument('--top', type=int, default=25)
    ap.add_argument('--npz', default='diag_contact.npz')
    a = ap.parse_args(argv)
    torch.set_default_dtype(torch.float64)
    a.ply_kw = dict(dmax=a.dmax, failure=a.failure)
    m, s = make(a)
    dev = s.dev
    lay = tp.layered(m)
    c = m.contacts[0]
    nn = s.nn
    # node incidence of the layered shells
    conn = torch.cat([b.c.to(dev) for b in lay])
    ntot = torch.zeros(nn, dtype=torch.long, device=dev)
    ntot.index_add_(0, conn.reshape(-1), torch.ones(conn.numel(), dtype=torch.long, device=dev))
    rig = torch.zeros(nn, dtype=torch.bool, device=dev)
    for r in m.rigid:
        rig[torch.as_tensor(np.atleast_1d(r.slaves), dtype=torch.long, device=dev)] = True
        rig[int(r.master)] = True

    def alive_count():
        act = torch.cat([b.active.to(dev) for b in lay]).long()
        k = torch.zeros(nn, dtype=torch.long, device=dev)
        k.index_add_(0, conn.reshape(-1), act[:, None].expand(-1, 4).reshape(-1))
        return k

    nal = alive_count()
    last_del = torch.full((nn,), -10 ** 9, dtype=torch.long, device=dev)
    W = torch.zeros(nn, dtype=s.dtype, device=dev)
    B = torch.zeros(len(BUCKETS), dtype=s.dtype, device=dev)
    nod = s.nodal_dt
    hist = []
    t0 = time.time()
    print('blocks %s, layered %s, contact %s (idel %d, inacti %d), nodal dt %s' % (
        [type(b).__name__ for b in m.blocks], [b.ne for b in lay], type(c).__name__, c.idel, c.inacti,
        nod is not None), flush=True)
    print('contact: inacti %d, penetration_jump %s, fric %g' % (c.inacti, c.penetration_jump, c.fric), flush=True)
    print('cols: t inc dt | ALLCT eel edamp efric | ' + ' '.join(BUCKETS) + ' | deleted | dte_min (blk el) '
          'dt_node (node) dt_contact', flush=True)
    while True:
        fo = c.f_prev.clone() if torch.is_tensor(c.f_prev) else torch.zeros(nn, 3, dtype=s.dtype, device=dev)
        uo = c.u_prev.clone()
        s.step()
        dW = -(0.5 * (fo + c.f_prev) * (c.u_prev - uo)).sum(1)
        W += dW
        k = alive_count()
        dropped = k < nal
        last_del = torch.where(dropped, torch.full_like(last_del, s.inc), last_del)
        nal = k
        age = s.inc - last_del
        b = torch.full((nn,), 6, dtype=torch.long, device=dev)
        b = torch.where((ntot > 0) & (last_del < 0), torch.ones_like(b), b)
        b = torch.where((ntot > 0) & (last_del >= 0) & (age < 20), torch.full_like(b, 2), b)
        b = torch.where((ntot > 0) & (last_del >= 0) & (age >= 20) & (age < 200), torch.full_like(b, 3), b)
        b = torch.where((ntot > 0) & (last_del >= 0) & (age >= 200), torch.full_like(b, 4), b)
        b = torch.where((ntot > 0) & (k == 0), torch.full_like(b, 5), b)
        b = torch.where(rig, torch.zeros_like(b), b)
        B.index_add_(0, b, dW)
        t = float(s.t)
        if s.inc % a.every == 0 or t >= a.tend * (1 - 1e-12):
            dte = [x.stable_dt_current(s) for x in lay]
            mins = [(float(x.min()), i, int(x.argmin())) for i, x in enumerate(dte)]
            de, bi, ei = min(mins)
            if nod is not None:
                dl = [s._dt_last[i] for i in nod.blocks]
                cand = nod._candidates(s, dl)
                j = int(cand.argmin())
                dn, jn = float(cand[j]), (j if j < nn else -int(nod.kin.main[j - nn]) - 1)
            else:
                dn, jn = float('inf'), -1
            dc = float(c.stable_dt())
            E = [float(s.E['ALLCT']), float(c.eelastic), float(c.edamp), float(c.efric)]
            row = [t, s.inc, float(s.dt)] + E + [float(x) for x in B] + [tp.deleted(m), de, bi, ei, dn, jn, dc]
            hist.append(row)
            ed = getattr(c, 'ediag', None)
            if ed is not None:
                print('   ediag: created fresh %.1f jump %.1f other %.1f | lost %.1f | residual %.1f' % (
                    ed['fresh'], ed['jump'], ed['other'], ed['lost'], E[0] - sum(E[1:])), flush=True)
            print('%.4f %6d %.3e | %9.1f %8.1f %8.1f %8.1f | %s | %4d | %.3e (%d %d) %.3e (%d) %.3e  (%.0f s)' % (
                t, s.inc, float(s.dt), *E, ' '.join('%9.1f' % float(x) for x in B), tp.deleted(m), de, bi, ei,
                dn, jn, dc, time.time() - t0), flush=True)
        if t >= a.tend * (1 - 1e-12):
            break
    # nodes with the most negative work
    k = torch.argsort(W)[:a.top]
    X = s.X0 + s.u
    print('\nnodes with the most negative cumulative contact work (mJ): node W alive/total last_del_inc x y z')
    for i in k.tolist():
        print('%7d %10.2f %d/%d %7d  %8.2f %8.2f %8.2f' % (i, float(W[i]), int(nal[i]), int(ntot[i]),
                                                       int(last_del[i]), *[float(v) for v in X[i]]))
    print('sum of the node work %.2f, ALLCT %.2f; most negative 100 nodes %.2f, 1000 nodes %.2f' % (
        float(W.sum()), float(s.E['ALLCT']), float(torch.sort(W)[0][:100].sum()), float(torch.sort(W)[0][:1000].sum())))
    np.savez_compressed(a.npz, hist=np.array(hist), W=W.cpu().numpy(), last_del=last_del.cpu().numpy(),
                        nal=nal.cpu().numpy(), ntot=ntot.cpu().numpy())
    print('saved', a.npz)


if __name__ == '__main__':
    main()
