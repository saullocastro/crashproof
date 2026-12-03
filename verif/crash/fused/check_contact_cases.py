r"""Compiled TYPE25 contact against the torch interface on the cases of
``tests/test_fused_contact.py``, on a chosen device.

For every case: the largest relative difference over the run of each compared quantity
(displacements, velocities, contact forces, nodal stiffness, energies, resultants, contact time
step, friction state and history of every secondary entity) between the torch interface and
the compiled one (``torch,fused``), and with ``--repeat`` also between two compiled runs
(``fused,fused``, bitwise equal unless another block of the case sums with atomic operations,
e.g. the test ``Truss``) and with ``--spread`` between two torch runs (``torch,torch``, the
run-to-run scatter of the torch interface on a GPU).

    python verif/crash/fused/check_contact_cases.py --device cuda [case ...]
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))

import test_fused_contact as T  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cases', nargs='*')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--repeat', action='store_true', help='also fused against fused')
    ap.add_argument('--spread', action='store_true', help='also torch against torch (run-to-run scatter)')
    a = ap.parse_args(argv)
    names = a.cases or sorted(T.CASES)
    worst = 0.
    for name in names:
        t0 = time.time()
        d, on, k = T.run_pair(name, device=a.device)
        top = sorted(d.items(), key=lambda kv: -kv[1])[:3]
        worst = max(worst, max(d.values()))
        line = '%-38s increments %6d (contact %5d)  torch,fused max %.2e  [%s]' % (
            name, k, on, max(d.values()), ', '.join('%s %.1e' % kv for kv in top))
        if a.repeat:
            d2, _, _ = T.run_pair(name, device=a.device, kinds=(True, True))
            line += '  fused,fused max %.2e' % max(d2.values())
        if a.spread:
            d3, _, _ = T.run_pair(name, device=a.device, kinds=(False, False))
            line += '  torch,torch max %.2e' % max(d3.values())
        print(line + '  (%.0f s)' % (time.time() - t0), flush=True)
    print('largest torch,fused difference over the cases: %.2e (tolerance %.0e)' % (worst, T.TOL))


if __name__ == '__main__':
    main()
