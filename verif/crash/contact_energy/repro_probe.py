r"""Where do two identical GPU runs of the composite tube part?

Builds the tube of ``verif/crash/fused/tube_plydamage.py`` (compiled shells, contact and rigid
bodies, ``--kind full``) twice in one process and compares, bit for bit: the setup arrays
(nodal mass and rotary inertia, element time steps), then after every increment ``u``, ``v``,
``fint``, ``fcont``, the time step and the contact energy. Prints the first array and increment
that differ (or that all agree up to ``--n`` increments). ``--deterministic`` switches on
:func:`crashproof.explicit.determinism.set_deterministic` before both builds.

    python verif/crash/contact_energy/repro_probe.py starter engine --n 3000 --dtdel-ratio 0.1
"""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))

import tube_plydamage as tp  # noqa: E402


def args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('starter')
    ap.add_argument('engine')
    ap.add_argument('--n', type=int, default=3000)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--kind', default='full', choices=('torch', 'fused', 'full'))
    ap.add_argument('--dtdel-ratio', type=float, default=0.1)
    ap.add_argument('--jump', default='stiffness', choices=('stiffness', 'shift'))
    ap.add_argument('--deterministic', action='store_true')
    a = ap.parse_args(argv)
    a.crit, a.eta, a.strength, a.v0, a.pthick, a.dmax, a.failure = 'hashin', 0., 1., 0., None, 1., 'fibre'
    a.dtdel_element, a.dt_damaged = False, False
    a.ply_kw = dict(dmax=a.dmax, failure=a.failure)
    return a


def main(argv=None):
    a = args(argv)
    torch.set_default_dtype(torch.float64)
    if a.deterministic:
        from crashproof.explicit.determinism import set_deterministic
        set_deterministic(True)
    runs = []
    for r in range(2):
        t0 = time.time()
        m, s = tp.make(a, a.kind)
        print('build %d: %.1f s' % (r, time.time() - t0), flush=True)
        runs.append((m, s))
    (m0, s0), (m1, s1) = runs
    eq = lambda x, y: bool(torch.equal(x, y))
    for name in ('mass', 'Ir', 'X0'):
        print('setup %-5s equal: %s' % (name, eq(getattr(s0, name), getattr(s1, name))))
    for ib, (b0, b1) in enumerate(zip(m0.blocks, m1.blocks)):
        d0, d1 = b0.stable_dt(), b1.stable_dt()
        if not eq(d0, d1):
            print('setup block %d stable_dt differs' % ib)
    first = None
    t0 = time.time()
    for k in range(1, a.n + 1):
        s0.step()
        s1.step()
        diff = [nm for nm in ('u', 'v', 'fint', 'fcont') if not eq(getattr(s0, nm), getattr(s1, nm))]
        if float(s0.dt) != float(s1.dt):
            diff.append('dt')
        e0 = [float(c.energy) for c in m0.contacts]
        e1 = [float(c.energy) for c in m1.contacts]
        if e0 != e1:
            diff.append('contact energy')
        if diff and first is None:
            first = k
            print('increment %d: first difference in %s (t = %.6g ms)' % (k, diff, float(s0.t)), flush=True)
            for nm in ('u', 'fint', 'fcont'):
                x, y = getattr(s0, nm), getattr(s1, nm)
                dd = (x - y).abs()
                print('   %-5s max |diff| %.3e  rows differing %d' % (nm, float(dd.max()), int((dd > 0).any(1).sum())))
        if first is not None and k >= first + 200:
            break
    if first is None:
        print('all equal up to increment %d (t = %.6g ms)' % (a.n, float(s0.t)))
    else:
        du = float((s0.u - s1.u).abs().max())
        print('after %d increments: max |u0 - u1| = %.3e' % (k, du))
    print('%.1f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
