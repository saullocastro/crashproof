"""Peak memory of the torch TYPE25 contact on a large shell model, chunked and unchunked.

    ~/bin/pyfex type25_memory.py <starter.rad> <engine.rad> <out.npz> [chunk] [n]

Reads the deck (``model_from_radioss``), runs ``n`` increments (default 20) on the CPU with the
torch blocks and contact, and prints the peak resident memory of the process (``ru_maxrss``),
the candidate pairs of each contact pass and the time; the displacements and energies go to
``out.npz``. ``chunk`` sets :data:`crashproof.explicit.contact.CHUNK` (``0``: no chunking, the
behaviour before it). Two runs with different chunks must give equal ``u`` (bitwise).
"""
import os
import resource
import sys
import time
import warnings

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
from crashproof.explicit import contact  # noqa: E402
from crashproof.explicit.from_radioss import model_from_radioss  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


def main(starter, engine, out, chunk=None, n=20):
    torch.set_default_dtype(torch.float64)
    if chunk is not None:
        contact.CHUNK = int(chunk) if int(chunk) > 0 else 1 << 62
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_radioss(starter, engine, strict=False)
    t0 = time.time()
    s = CrashSolver(m)
    t1 = time.time()
    for _ in range(int(n)):
        s.step()
    t2 = time.time()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024. ** 2
    cands = [len(p.cand[0]) for c in getattr(m, 'contacts', []) for p in getattr(c, 'passes', [])]
    print('CHUNK %d: peak RSS %.2f GB, set-up %.1f s, %d increments %.1f s, candidates %s'
          % (contact.CHUNK, rss, t1 - t0, int(n), t2 - t1, cands))
    np.savez(out, u=s.u.numpy(), E=np.array([float(s.E[k]) for k in ('ALLIE', 'ALLKE', 'ALLWK', 'ALLCT')]))


if __name__ == '__main__':
    main(*sys.argv[1:])
