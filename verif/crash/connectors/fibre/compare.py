r"""Decks of ``ordecks.py`` in crashproof (through ``model_from_radioss``) against OpenRadioss.

``python compare.py <run dir> [deck ...]``: for each element the largest difference of its
section forces and moments (F1 ... M3; trusses: the force) over the history, divided by the largest value
of that group (forces, moments) in the OpenRadioss history, and the final values."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, *['..'] * 4)]
from orread import th  # noqa: E402


def run(root, name, times):
    from crashproof.explicit.from_radioss import model_from_radioss, solver_from_radioss
    m = model_from_radioss(os.path.join(root, name, name + '_0000.rad'), strict=False)
    s = solver_from_radioss(m)
    one = [b for b in m.blocks if hasattr(b, 'part_id')]
    T, H = [], {int(b.elem_id[0]): [] for b in one}
    while s.t < times[-1] * (1 - 1e-9):
        s.step()
        T.append(s.t)
        for b in one:
            F = b.F.cpu().numpy()
            H[int(b.elem_id[0])].append(np.r_[F[0], b.M.cpu().numpy()[0]] if getattr(b, 'M', None) is not None else F[:1])
    return m, np.array(T), {k: np.array(v) for k, v in H.items()}


if __name__ == '__main__':
    root = sys.argv[1]
    for name in sys.argv[2:] or ('PLA', 'RATE', 'TRU'):
        t, el, part = th(root, name)
        m, T, H = run(root, name, t)
        print('==', name, 'cycles', len(T))
        for k in sorted(H):
            h = np.stack([np.interp(t[1:], T, c) for c in H[k].T], 1)
            o = el[k][1:, 1:1 + h.shape[1]]
            e = []
            for g in ((0, 1, 2), (3, 4, 5)) if h.shape[1] > 1 else ((0,),):
                sc = np.abs(o[:, g]).max()
                e.append(np.abs(h[:, g] - o[:, g]).max() / sc if sc > 1e-9 else np.abs(h[:, g]).max())
            f = lambda a: ' '.join('%9.4g' % x for x in a)
            print('%3d' % k, 'max diff', ' '.join('%8.1e' % x for x in e), '\n    OR', f(o[-1]), '\n    cp', f(h[-1]))
