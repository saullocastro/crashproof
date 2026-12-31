r"""Two, three and more sheets thrown at each other with ``/INTER/TYPE25``: crashproof against OpenRadioss

    python pile.py --radioss FOLDER [--prefix COMMAND] [--sheets 2 3 4] [--type 25] [--torch]

Sheets of 24 x 16 shells (QEPH, 5 mm, 1.6 mm thick, 0.1 mm apart, self-contact of all of them) that meet with 8 mm/ms. Prints the energies
over time of both codes. The sum of kinetic, internal and contact energy of crashproof must stay at that of the start. With two sheets it
rises by 14 %, and so does that of OpenRadioss. With three, where the middle sheet has contact on both sides, that of crashproof grows until
the run is stopped at three times the start energy; with ``TYPE7`` it does not. ``--torch``: without the compiled contact.
"""
import argparse
import os
import re
import sys
import tempfile
import types
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(os.path.dirname(os.path.dirname(HERE)))]
import bench  # noqa: E402
import rad_decks  # noqa: E402

T = .3


def ours(path, name, fused):
    r"""``[(t, kinetic, internal, contact, increment)]`` of crashproof, up to three times the start energy"""
    from crashproof.explicit.from_radioss import model_from_radioss
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.solver import CrashSolver
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_radioss(path, strict=False)
        m.v0 = rad_decks.velocities(name)[0]
        fuse_model(m)
        if fused:
            fuse_contacts(m)
        s = CrashSolver(m)
    row = lambda: (s.t, *(float(s.E[k]) for k in ('ALLKE', 'ALLIE', 'ALLCT')), s.dt_prev)
    out = [row()]
    while s.t < T * (1 - 1e-9):
        s.step()
        out.append(row())
        if out[-1][1] > 3 * out[0][1]:
            break
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--radioss', help='folder of the OpenRadioss release (without: crashproof alone)')
    p.add_argument('--prefix', default='')
    p.add_argument('--sheets', nargs='+', type=int, default=[2, 3, 4])
    p.add_argument('--type', type=int, default=25, choices=(7, 25))
    p.add_argument('--torch', action='store_true')
    a = p.parse_args(argv)
    for n in a.sheets:
        name = 'contact%d' % a.type
        rad_decks.CASES[name] = lambda q: rad_decks.contact(q, a.type, stack=n, nx=24, ny=16)
        bench.END[name] = T
        with tempfile.TemporaryDirectory(prefix='pile_') as work:
            q = ours(rad_decks.write(work, name, T), name, not a.torch)
            total = [sum(x[1:4]) / q[0][1] for x in q]
            print('%d sheets, TYPE%d, crashproof: energy over that of the start %.3f at t = %.3f ms, largest %.3f%s' % (
                n, a.type, total[-1], q[-1][0], max(total), '' if q[-1][0] > .99 * T else ', STOPPED: kinetic energy %.1f times that of the start' % (q[-1][1] / q[0][1])))
            if a.radioss:
                b = types.SimpleNamespace(radioss=a.radioss, prefix=a.prefix, mpirun='', work=work, free=False, prepare=False)
                bench.openradioss(b, 'or-dp', name, 2, bench.quiet_cores(2)[0])
                with open(os.path.join(work, '%s_or-dp_0.9_1x2' % name, name + '_0001.out')) as f:
                    err = re.findall(r'^ +\d+ +\S+ +\S+ +\w+ +\d+ +(\S+)%', f.read(), re.M)
                print('%d sheets, TYPE%d, OpenRadioss: its energy error at the end %s %%, largest %s %%' % (n, a.type, err[-1], max(err, key=lambda x: float(x))))


if __name__ == '__main__':
    main()
