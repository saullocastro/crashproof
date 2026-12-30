r"""Compiled = torch on CUDA for the TYPE25 cases of tests/test_fused_contact.py with the
'shift' jump law (and two default cases), largest relative differences per case."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, 'tests'))
import test_fused_contact as t  # noqa: E402

for name in ('sheets_shift', 'sheets_shift_inacti5_idel', 'fold_shift', 'sheets_shift_passage', 'sheets_passage', 'sheets', 'fold'):
    d, on, k = t.run_pair(name, device='cuda')
    worst = max(d.items(), key=lambda kv: kv[1])
    print('%-28s increments %4d with contact %4d  max rel diff %.2e (%s)' % (name, k, on, worst[1], worst[0]),
          flush=True)
