r"""Probe of the coupled Type7 layer contact in the impact demonstrator (coarse mesh)

Builds ``verif/crash/cohesive_contact/impact_demo.build`` and runs it to ``T``, printing every
``every`` increments the energy balance with the contact energy (``ALLWK - ALLIE - ALLKE -
ALLCT``, the demo omits ALLCT), the contact energy of each layer contact, the interface
dissipation and released area, the number of contact pairs with force and among them those
whose secondary node is still bonded (should be 0), and the largest contact penetration.

    python verif/crash/layer_contact/probe.py --hx 4 --T 1.6e-3 --contact 1 [--strong]
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'cohesive_contact'))
import impact_demo as demo  # noqa: E402
demo.ke0 = 0.5 * demo.MASS * demo.V0 ** 2
from crashproof.explicit.solver import CrashSolver  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--hx', type=float, default=4.)
    ap.add_argument('--T', type=float, default=1.6e-3)
    ap.add_argument('--contact', type=int, default=1)
    ap.add_argument('--offset', default=None)
    ap.add_argument('--strong', action='store_true', help='interface that never damages')
    ap.add_argument('--every', type=int, default=200)
    ap.add_argument('--save', default='')
    ap.add_argument('--no-release-offset', action='store_true')
    ap.add_argument('--projection', default='radioss')
    a = ap.parse_args(argv)
    torch.set_default_dtype(torch.float64)
    if a.strong:
        demo.COH.update(TN=1e4, TS=1e4, GIC=1e4, GIIC=1e4)
    m, itfs, wall, wn, npl = demo.build(a.hx, a.T, a.offset, bool(a.contact), **demo.ONEPOINT)
    for c in m.contacts:
        c.release_offset = not a.no_release_offset
        c.projection = a.projection
    s = CrashSolver(m)
    rows = []
    while s.t < a.T and not s.stop:
        s.step()
        if s.inc % a.every == 0 or s.t >= a.T:
            E = s.E
            ct = [c.energy for c in m.contacts]
            # pairs with force: stifn > 0 on secondary nodes; bonded among them
            nb, npair, pmax = 0, 0, 0.
            for k, c in enumerate(m.contacts):
                st = c.nodal_stiffness()
                secn = c.passes[0].sec
                on = st[secn] > 0
                npair += int(on.sum())
                nb += int((on & itfs[k].bond[secn]).sum())
            bal = demo.ke0 + E['ALLWK'] - E['ALLIE'] - E['ALLKE'] - E['ALLCT']
            res = [c.energy - c.eelastic - c.edamp - c.efric for c in m.contacts]
            h = [it.history() for it in itfs]
            r = [s.t, float(s.v[wn, 2]), E['ALLWK'], E['ALLIE'], E['ALLKE'], E['ALLCT']] + ct + res + \
                [h[0]['edis'], h[1]['edis'], h[0]['area_released'], h[1]['area_released'], npair, nb, bal]
            rows.append(r)
            print('t %.3e inc %6d v %8.1f WK %8.1f IE %8.1f KE %8.1f CT %8.2f (%s) edis %7.1f %7.1f '
                  'Arel %6.1f %6.1f pairs %4d bonded %4d bal %+8.2f (%+.2f %%) dt %.2e ctres %s'
                  % (s.t, s.inc, r[1], r[2], r[3], r[4], r[5], ' '.join('%.2f' % e for e in ct),
                     h[0]['edis'], h[1]['edis'], h[0]['area_released'], h[1]['area_released'],
                     npair, nb, bal, 100 * bal / demo.ke0, float(s.dt), ' '.join('%.2f' % e for e in res)) + ' released-in-gap %s max pc %s' % (
                      [getattr(c, 'n_release_offset', 0) for c in m.contacts],
                      ['%.3g' % getattr(c, 'max_release_offset', 0.) for c in m.contacts]), flush=True)
    if a.save:
        np.save(a.save, np.array(rows))


if __name__ == '__main__':
    main()
