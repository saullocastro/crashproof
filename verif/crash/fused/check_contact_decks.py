r"""Verification decks with TYPE7, TYPE24 and TYPE25 contacts: the torch and the compiled contacts against OpenRadioss

The decks are those of ``verif/crash/from_radioss_verif.py`` (``contact/*``, ``extras/int24_block``, ``qa/int7_friction``) and
the crash box ``verif/crash/ams/runs/boxbeam/noams`` (``boxbeam``: 897 shells, TYPE7 self-contact and TYPE7 contact with the
impactor). The time histories of OpenRadioss were made before; this script only reads them. Every case runs with the torch
contacts, and with :func:`crashproof.explicit.fused_contact.fuse_contacts`; everything else is the same.

Per case it prints, for both runs, the largest difference from OpenRadioss relative to its largest magnitude (per group of
columns, as ``from_radioss_verif.py``). Then it prints the same measure between the two runs, without energies below 1e-12 of the
largest one: the internal energy of a plate that moves as a rigid body is round-off. ``--t-end`` ends the runs earlier.

    python verif/crash/fused/check_contact_decks.py [case ...] [--t-end T] [--threads N] [--device cpu]
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CRASH = os.path.dirname(HERE)
sys.path[:0] = [os.path.dirname(os.path.dirname(CRASH)), CRASH]
import from_radioss_verif as fv  # noqa: E402
import run_rad  # noqa: E402

BOX = os.path.join(CRASH, 'ams', 'runs', 'boxbeam', 'noams')
CASES = ['contact/int7_friction', 'qa/int7_friction', 'extras/int24_block', 'contact/int25_slide', 'contact/int25_edge', 'boxbeam']


def files(case):
    r"""Deck and OpenRadioss history of a case"""
    if case == 'boxbeam':
        return os.path.join(BOX, 'BOXBEAM_0000.rad'), os.path.join(BOX, 'BOXBEAMT01.csv')
    return next((st, cs) for name, st, cs in fv.cases() if name == case)


def run(case, compiled, t_end, device='cpu'):
    r"""Differences from OpenRadioss, the own history, the types of the contacts and the milliseconds per increment"""
    from crashproof.explicit.fused_contact import fuse_contacts
    st, cs = files(case)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model = run_rad.model_from_radioss(st, strict=False)
        why = []
        if compiled:
            n = fuse_contacts(model, report=why)
            assert n == len(model.contacts) > 0, why
        t0 = time.time()
        hdr, data, s = run_rad.run(st, verbose=False, model=model, t_end=t_end, device=device)
        wall = time.time() - t0
        ho, do = run_rad.read_csv(cs)
        if t_end is not None:
            do = do[do[:, 0] <= t_end * (1 + 1e-9)]
        res = run_rad.compare((ho, do), (hdr, np.array(data)), quiet=True)
    return fv.summarise(s.th_writer.kinds, res), hdr, s.th_writer.kinds, np.array(data), [type(c).__name__ for c in model.contacts], s.inc, 1e3 * wall / s.inc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cases', nargs='*')
    ap.add_argument('--t-end', type=float)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(a.threads)
    for case in a.cases or CASES:
        out = []
        for compiled in (False, True):
            sm, hdr, kind, data, kinds, inc, ms = run(case, compiled, a.t_end, a.device)
            out.append(data)
            print('%-22s %-22s %6d increments, %7.3f ms each | %s' % (case, '+'.join(sorted(set(kinds))), inc, ms, ' '.join(
                '%s %.2e' % kv for kv in sm.items())), flush=True)
        x, y = out
        if x.shape != y.shape:
            print('%-22s torch and compiled: %d and %d rows' % (case, len(x), len(y)))
            continue
        res = run_rad.compare((hdr, x), (hdr, y), quiet=True)
        energy = [j for j, *_ in res if 'ENERGY' in kind[j][1] or kind[j][1] in ('IE', 'KE', 'HE')]
        top = max(sc for j, _, _, sc in res if j in energy)
        d = fv.summarise(kind, [r for r in res if r[0] not in energy or r[3] > 1e-12 * top])
        print('%-22s torch against compiled: largest %.1e | %s' % (case, max(d.values()), ' '.join('%s %.1e' % kv for kv in d.items())),
              flush=True)


if __name__ == '__main__':
    main()
