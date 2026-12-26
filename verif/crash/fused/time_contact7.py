r"""Time per increment of the torch and the compiled TYPE7, TYPE24 and TYPE25 on the crushing tube

The tube of the design study (``notebooks/data/tube_study``) at 8 times its impact velocity, with compiled elements and
rigid bodies. Its self-contact is TYPE25 (that of the study), TYPE7 where all segments within the gap act, TYPE7 with friction where the
closest one acts, or TYPE24. The wall is 2 mm thick: for smaller elements the gap of TYPE7 is limited by the mesh size (``igap`` 3). Each run goes on until the folds touch; then ``--steps`` increments are timed in three parts, and the
fastest part counts. The table gives the time of an increment and, inside it, of the contact.

    python verif/crash/fused/time_contact7.py [kind ...] [--size 5] [--threads 1] [--steps 90] [--device cpu] [--mode default|dev|graph]

``--mode dev`` and ``graph`` time the device-time mode, without and with CUDA graphs (compiled contacts only).
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'verif', 'crash', 'batch')]
KINDS = ('type7', 'type7/friction', 'type24', 'type25')


def model(kind, size, compiled):
    r"""The tube with a self-contact of type ``kind``"""
    import time_batch as tb
    from crashproof.explicit.contact import Type7
    from crashproof.explicit.contact_extra import Type24
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_rigid import fuse_rigid
    m = tb.designs('tube:%g' % size, 'fused', 1)[0]
    fuse_rigid(m)
    m.v0 = None if m.v0 is None else 8. * np.asarray(m.v0)
    for p in m.prescribed:
        p.value = 8. * np.asarray(p.value)
    s = m.contacts[0].surf1
    if kind == 'type24':
        m.contacts = [Type24(s, fric=0.2, iedge=1)]
    elif kind.startswith('type7'):
        kw = dict(fric=0.2, iform=2, inacti=5) if kind.endswith('friction') else {}
        m.contacts = [Type7(np.unique(s.segs_np), s, secondary_surface=s, igap=1 if size > 2. else 3, **kw)]
    if compiled:
        assert fuse_contacts(m) == 1
    return m


def measure(kind, size, compiled, steps, device, mode):
    r"""Milliseconds per increment, of the contact in it, elements, pairs in contact at the end"""
    import torch
    from crashproof.explicit.solver import CrashSolver
    s = CrashSolver(model(kind, size, compiled), device=device, **{
        'default': {}, 'dev': dict(device_time=True), 'graph': dict(device_time=True, cuda_graph=True)}[mode])
    c, spent = s.model.contacts[0], [0.]
    sync = torch.cuda.synchronize if device == 'cuda' else (lambda: None)
    while s.inc % 20 or c.npairs < 20:                         # the folds touch
        s.step()
        assert s.inc < 20000
    if mode == 'default':
        old = c.forces

        def forces(solver, dt):
            sync()
            t0 = time.perf_counter()
            old(solver, dt)
            sync()
            spent[0] += time.perf_counter() - t0
        c.forces = forces
    best = None
    for _ in range(3):
        sync()
        spent[0], t0 = 0., time.perf_counter()
        for _ in range(steps // 3):
            s.step()
        sync()
        t = (1e3 * (time.perf_counter() - t0) / (steps // 3), 1e3 * spent[0] / (steps // 3))
        best = t if best is None else min(best, t)
    assert c.npairs > 0 and np.isfinite(s.E['ALLIE'])
    return best + (sum(len(b.conn) for b in s.model.blocks), c.npairs, s.inc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kinds', nargs='*')
    ap.add_argument('--size', type=float, default=5.)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--steps', type=int, default=90)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--mode', choices=('default', 'dev', 'graph'), default='default')
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    warnings.simplefilter('ignore')
    for kind in a.kinds or KINDS:
        for compiled in ((False, True) if a.mode == 'default' else (True,)):
            t, tc, ne, pairs, inc = measure(kind, a.size, compiled, a.steps, a.device, a.mode)
            print('%-15s %-8s %-4s %-7s threads %2d | %6d elements, %5d pairs, increment %5d | %8.3f ms per increment%s' % (
                kind, 'compiled' if compiled else 'torch', a.device, a.mode, a.threads, ne, pairs, inc, t,
                ', %8.3f ms of it in the contact' % tc if a.mode == 'default' else ''), flush=True)


if __name__ == '__main__':
    main()
