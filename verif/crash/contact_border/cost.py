r"""Time per increment of a model with many free borders, with the contact points at the nodes and inside the shell: ``python cost.py [threads]``

Two layers of crossing strips, four elements wide, and small plates that fall on them: about 20 000 shells with 12 800 free borders."""
import os
import sys
import tempfile
import time
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', '..', '..')]
from borders import Scenes  # noqa: E402
from probe import grid  # noqa: E402


def deck(n=24, m=96, a=5.):
    s = Scenes()
    x, y = np.arange(5) * a, np.arange(m + 1) * a
    for i in range(n):
        s.part('A%d' % i, *grid(x + 4. * i * a + .4 * i, y), shift=(0., 0., 0.))
        s.part('B%d' % i, *grid(y, x + 4. * i * a + .4 * i), shift=(0., 0., 1.02), v=(0., 0., -5000.))
    for i in range(20):
        for j in range(20):
            s.part('P%d_%d' % (i, j), *grid(np.arange(3) * a, np.arange(3) * a), shift=(20. * i + 3.3, 20. * j + 4.1, 2.04), v=(0., 0., -9000.))
    return s.text(1., 'TIME INTERVAL=1.', damping=.03, viscosity='0.06, 1.2')


def main(threads=1, steps=60):
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.solver import CrashSolver
    torch.set_num_threads(int(threads))
    run = {}
    with tempfile.TemporaryDirectory() as f, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with open(os.path.join(f, 'a.inp'), 'w') as g:
            g.write(deck())
        for name, nodes, bars in (('node', 'node', 'node'), ('nodes inside', 'inside', 'node'), ('all inside', 'inside', 'inside')):
            m = model_from_abaqus(os.path.join(f, 'a.inp'))
            m.contacts[0].border, m.contacts[1].border = nodes, bars
            fuse_model(m)
            fuse_contacts(m)
            c = CrashSolver(m)
            t = [np.zeros(0)] * 2
            for q, k in zip(m.contacts, range(2)):
                def timed(*a, q=q, k=k, f=q.forces):
                    s = time.perf_counter()
                    f(*a)
                    t[k] = np.append(t[k], time.perf_counter() - s)
                q.forces = timed
            w, touch = [], []
            for _ in range(steps):
                s = time.perf_counter()
                c.step()
                w.append(time.perf_counter() - s)
                touch.append([q.npairs for q in m.contacts])
            run[name] = 1e3 * np.median(w[10:]), 1e3 * np.median(t[0][10:]), 1e3 * np.median(t[1][10:]), 1e3 * np.mean(w[10:])
            print('%-13s ms per increment %.2f, nodes on faces %.2f, borders %.2f (medians), mean %.2f; shells %d, borders %d, mean pairs that touch %d and %d' % (
                (name, *run[name], sum(b.ne for b in m.blocks), int((m.contacts[1].passes[0].level > 0).sum()), *np.mean(touch[10:], 0))), flush=True)
    return run


if __name__ == '__main__':
    main(*sys.argv[1:])
