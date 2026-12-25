r"""Do the operations of the torch contacts on CUDA depend on the number of pairs in the batch?

Rows ``0..m`` of a batch of ``m`` pairs are compared with the same rows of a batch of 6000. An operation that differs gives
a pair another force when its interface is divided among processes, since each process evaluates fewer pairs.

    python verif/crash/distributed/probe_batch.py

torch 2.4.0 (cu121), MIG slice 1g.10gb of an A100 (14 multiprocessors): ``torch.einsum`` of ``mkvn,mnd->mkvd`` differs for
batches of 16 pairs or fewer (up to 4e-15) and ``mkv,mkvd->mkd`` for 8 or fewer; from 31 pairs on all rows are equal. The
sums written out term by term do not differ (``crashproof.explicit.contact._contract``).
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from crashproof.explicit import contact as C  # noqa: E402

BATCHES = (1, 2, 3, 5, 8, 16, 31, 33, 64, 100, 127, 129, 200, 255, 257, 500, 1000, 1023, 1025, 2000, 3000, 4095, 4097, 5000)


def cases(M=6000):
    r"""``{name: function of the row numbers}``"""
    d = torch.device('cuda')
    g = torch.Generator().manual_seed(3)
    rand = lambda *n: torch.rand(*n, generator=g)
    q = torch.tensor([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    xs = (q[None] * 5 + rand(M, 4, 3) * .7 + 30 * rand(M, 1, 3)).to(d)
    p = (xs.mean(1).cpu() + rand(M, 3) * 2 - 1).to(d)
    tri = torch.zeros(M, dtype=torch.bool, device=d)
    tri[::7] = True
    gap = torch.full((M,), 3., device=d)
    W = torch.where(tri[:, None, None, None], torch.as_tensor(C._WT, device=d), torch.as_tensor(C._WQ, device=d))
    B, V = rand(M, 4, 3).to(d), rand(M, 4, 3, 3).to(d) * 30
    ops = {'mkvn,mnd->mkvd': (W, xs), 'mkv,mkvd->mkd': (B, V), 'mkv,mkvn->mkn': (B, W), 'mv,mvn->mn': (B[:, 0], W[:, 0])}
    F = {}
    for eq, (a, b) in ops.items():
        F['einsum ' + eq] = lambda i, eq=eq, a=a, b=b: torch.einsum(eq, a[i], b[i])
        F['_contract ' + eq] = lambda i, eq=eq, a=a, b=b: C._contract(eq, a[i], b[i])
    F['closest_point_segment'] = lambda i: torch.cat(C.closest_point_segment(p[i], xs[i], tri[i]), 1)
    F['blended_projection'] = lambda i: torch.cat([x.reshape(len(x), -1) for x in C.blended_projection(p[i], xs[i], tri[i], gap[i])], 1)
    F['segment_normal'] = lambda i: C.segment_normal(xs[i])
    return F, torch.arange(M, device=d)


def main():
    torch.set_default_dtype(torch.float64)
    print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).multi_processor_count, 'multiprocessors, torch', torch.__version__)
    F, rows = cases()
    for name, f in F.items():
        full, bad = f(rows), []
        for m in BATCHES:
            y = f(rows[:m])
            if not torch.equal(y, full[:m]):
                bad.append('%d (%.0e)' % (m, float((y - full[:m]).abs().max())))
        print('%-28s' % name, 'independent of the batch' if not bad else 'differs for batches of ' + ', '.join(bad), flush=True)


if __name__ == '__main__':
    main()
