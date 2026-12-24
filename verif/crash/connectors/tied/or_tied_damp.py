r"""``/DAMP`` on the nodes of a TYPE2 tied interface: crashproof against OpenRadioss.

The cases of ``or_tied_compare.py`` (model read from the deck) with a ``/DAMP`` card: mass damping of all dofs or of
the rotations only, stiffness damping, on all nodes or on the secondary nodes only. Printed: the largest differences
relative to the largest OpenRadioss magnitude (``results_damp.txt``, with those of 65f05b5, before the damping acted
after the tie). The external work ``WK`` differs because the damping work at the driven nodes is booked differently.

    ~/bin/pyfex verif/crash/connectors/tied/or_tied_damp.py out_dir [variant ...]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import or_tied_compare as T  # noqa: E402
from crashproof.explicit import from_radioss  # noqa: E402
from crashproof.explicit.damping import damping_from_radioss  # noqa: E402

#: (alpha, beta) of the translations, of the rotations (1/ms, ms), damped nodes
VARIANTS = {'none': None, 'mass': ((20., 0.), (20., 0.), 'all'), 'rot': ((0., 0.), (20., 0.), 'all'),
            'stiff': ((0., 2e-4), (0., 2e-4), 'all'), 'sec': ((20., 0.), (20., 0.), 'sec')}


def main(out, names):
    write, read = T.write_deck, from_radioss.model_from_radioss
    T.HERE = out
    for case in ('lap', 'edge'):
        for v in ['none'] + [n for n in names if n != 'none']:
            def deck(path, name, c, par=VARIANTS[v]):
                write(path, name, c)
                if par is None:
                    return
                tra, rot, grp = par
                nodes = [n + 1 for n in (range(len(c['X'])) if grp == 'all' else c['sec'])]
                L = ['/GRNOD/NODE/900', 'damped'] + [''.join('%10d' % n for n in nodes[k:k + 10]) for k in range(0, len(nodes), 10)]
                L += ['/DAMP/1', 'damp', '%20s%20s%10d%10d%20s%20s' % (*tra, 900, 0, '0.', '0.')]
                L += ['%20s%20s' % p for p in (tra, tra, rot, rot, rot)]
                fn = os.path.join(path, name + '_0000.rad')
                txt = open(fn).read().replace('/END\n', '\n'.join(L) + '\n/END\n')
                open(fn, 'w').write(txt)

            def model(*a, **k):
                m = read(*a, strict=False, **k)             # /DAMP is read by damping_from_radioss
                d = damping_from_radioss(m)
                assert bool(d) == (VARIANTS[v] is not None)
                return m

            T.write_deck, from_radioss.model_from_radioss = deck, model
            res, _, _ = T.compare(case, verbose=False, reader=True)
            print('%-4s %-5s' % (case, v), ' '.join('%s=%.1e' % (k, res[k]) for k in ('u', 'u_sec', 'w', 'reac', 'KE', 'IE', 'WK')), flush=True)


if __name__ == '__main__':
    main(os.path.abspath(sys.argv[1]), sys.argv[2:] or list(VARIANTS))
