"""QA deck onefile_rad/CRA2AV4 (/RWALL/PARAL, SPHER, CYL and PLANE on a shell model): rerun.

The OpenRadioss QA deck ``miniqa/onefile_rad/data/CRA2AV4_0000.rad`` (768 Belytschko-Tsay shells,
/MAT/PLAS_JOHNS, a rigid body, /INTER/TYPE7, a moving parallelogram wall and fixed spherical,
cylindrical and planar walls with friction; 20 ms) is prepared in RUNDIR by :func:`prepare`
(the include of the QA diagnostics is removed and the engine part of the one-file deck is
written to ``CRA2AV4_0001.rad``), run with OpenRadioss, and rerun with fextorch through
``verif/crash/run_rad.py``. The builder maps only ``/RWALL/PLANE``; here
:func:`fextorch.explicit.rwall.rwalls_from_deck` is wrapped so that the other wall types come
from :func:`fextorch.explicit.rwall_shapes.rwalls_shapes_from_deck` (the mapping the builder
needs).

Usage::

    ~/bin/pyfex verif/crash/extras/rwall/qa_cra2av4.py [RUNDIR] [--t-end T]

Default RUNDIR: ~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/extras/qa_cra2av4. The deck
is untrusted data: it is only read by the deck reader and run by the OpenRadioss wrappers.
"""
import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash'))
import fextorch.explicit.rwall as rwall  # noqa: E402
from fextorch.explicit.rwall_shapes import rwalls_shapes_from_deck  # noqa: E402
import run_rad  # noqa: E402

OR = os.path.expanduser('~/opt/OpenRadioss_20260615/wrap')
QA = os.path.expanduser('~/repos/ext/openradioss_qa/data/qa-tests/miniqa/onefile_rad/data/CRA2AV4_0000.rad')
NAME = 'CRA2AV4'


def prepare(rundir):
    st = os.path.join(rundir, NAME + '_0000.rad')
    if not os.path.exists(st):
        shutil.copy(QA, st)
        lines = open(st).read().split('\n')
        lines = ['# (qadiags.inc include removed)' if l.startswith('#include qadiags.inc') else l
                 for l in lines]
        open(st, 'w').write('\n'.join(lines))
        # engine part of the one-file deck: from /RUN to /END/ENGINE, without /ANIM
        i0 = next(i for i, l in enumerate(lines) if l.startswith('/RUN/'))
        i1 = next(i for i, l in enumerate(lines) if l.startswith('/END/ENGINE'))
        eng, skip = [], False
        for l in lines[i0:i1]:
            if l.startswith('/'):
                skip = l.startswith('/ANIM')
            if not skip:
                eng.append(l)
        open(os.path.join(rundir, NAME + '_0001.rad'), 'w').write('\n'.join(eng + ['/END', '']))
    if not os.path.exists(os.path.join(rundir, NAME + 'T01.csv')):
        env = dict(os.environ, OMP_NUM_THREADS='1')
        for cmd in (['starter_linux64_gf', '-i', NAME + '_0000.rad', '-np', '1'],
                    ['engine_linux64_gf', '-i', NAME + '_0001.rad', '-nt', '1'],
                    ['th_to_csv_linux64_gf', NAME + 'T01']):
            with open(os.path.join(rundir, cmd[0] + '.log'), 'w') as log:
                subprocess.run([os.path.join(OR, cmd[0])] + cmd[1:], cwd=rundir, env=env,
                               stdout=log, stderr=subprocess.STDOUT, check=True)


def all_walls(deck, _planes=rwall.rwalls_from_deck):
    r"""``/RWALL/PLANE`` from the original reader plus the shaped walls"""
    keep = deck.unknown
    deck.unknown = [u for u in keep if not (u['keyword'].strip().upper().startswith('/RWALL/') and
                                            u['keyword'].strip().upper().split('/')[2] != 'PLANE')]
    try:
        out = _planes(deck)
    finally:
        deck.unknown = keep
    out.update(rwalls_shapes_from_deck(deck))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('rundir', nargs='?',
                    default=os.path.expanduser('~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/extras/qa_cra2av4'))
    ap.add_argument('--t-end', type=float, default=None)
    a = ap.parse_args(argv)
    os.makedirs(a.rundir, exist_ok=True)
    prepare(a.rundir)
    rwall.rwalls_from_deck = all_walls
    st = os.path.join(a.rundir, NAME + '_0000.rad')
    fx = os.path.join(a.rundir, NAME + '_fextorch.csv')
    h, rows, s = run_rad.run(st, os.path.join(a.rundir, NAME + '_0001.rad'), out=fx, strict=False,
                             t_end=a.t_end, progress=2000)
    run_rad.compare(os.path.join(a.rundir, NAME + 'T01.csv'), fx)
    print('walls:', {w.rwall_id: (type(w).__name__, len(w.slaves)) for w in s.model.walls})


if __name__ == '__main__':
    main()
