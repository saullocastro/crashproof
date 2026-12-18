r"""Why a cancelled DelftBlue run folder stays ``running``: the composite tube (full device model,
CUDA graphs) with :class:`~crashproof.explicit.agent_output.AgentOutput`, run until cancelled.

On SIGTERM, ``faulthandler`` first prints the Python stacks of all threads with a time stamp
(stderr), then the AgentOutput handler runs (chained). ``atexit`` prints the time and the state
of the run folder at exit. Cancel the job with ``scancel`` while it runs and read the .out and
``status.json`` / ``summary.json`` of the run folder.

    python verif/crash/plydt/sigterm_test.py starter engine --out RUN
"""
import argparse
import atexit
import faulthandler
import json
import os
import signal
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))
import tube_plydamage as tp  # noqa: E402
from crashproof.explicit.agent_output import AgentOutput  # noqa: E402


def stamp(msg):
    sys.stderr.write('[%s pid %d] %s\n' % (time.strftime('%H:%M:%S'), os.getpid(), msg))
    sys.stderr.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('starter')
    ap.add_argument('engine')
    ap.add_argument('--out', required=True)
    ap.add_argument('--kind', default='full')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    a.crit, a.eta, a.strength, a.v0 = 'hashin', 0., 1., 0.
    torch.set_default_dtype(torch.float64)
    m, s = tp.make(a, a.kind)
    out = AgentOutput(s, a.out, hist_every=50, overwrite=True, run_info=dict(note='sigterm test'))

    def at_exit():
        for f in ('summary.json', 'status.json'):
            p = os.path.join(a.out, f)
            if os.path.exists(p):
                stamp('at exit: %s state %s' % (f, json.load(open(p)).get('state')))
            else:
                stamp('at exit: no %s' % f)
    atexit.register(at_exit)
    out.start()
    # after start(): AgentOutput's SIGTERM handler is installed; wrap it to time-stamp its entry
    h = signal.getsignal(signal.SIGTERM)

    def logged(signum, frame):
        stamp('python SIGTERM handler entered (AgentOutput handler %s)' % getattr(h, '__name__', h))
        h(signum, frame)
    signal.signal(signal.SIGTERM, logged)
    out._old_sig.setdefault(signal.SIGTERM, signal.SIG_DFL)
    # C-level: dump all Python stacks the moment SIGTERM arrives, then chain to the handler
    faulthandler.register(signal.SIGTERM, file=sys.stderr, all_threads=True, chain=True)
    stamp('running; cancel me')
    try:
        s.run(1e9)
        out.close()
    except BaseException as e:
        stamp('exception %r reached the script; calling fail()' % (e,))
        t0 = time.time()
        out.fail(e)
        stamp('fail() returned after %.2f s' % (time.time() - t0))
        raise


if __name__ == '__main__':
    main()
