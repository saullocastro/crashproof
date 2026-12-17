r"""Worked example of the run folder for AI agents (:mod:`crashproof.results`).

1. Run a small model (a clamped shell strip of J2 Johnson-Cook shells pulled at its tip, the
   model of ``tests/test_vtk_out.py``) with :class:`~crashproof.explicit.agent_output.AgentOutput`:
   history rows every 0.01, field frames every 0.1, a probe on the tip displacement.
2. Read the folder three ways: the command line summary, the reader API, plain json/h5py.
3. Run it again with a monitor that raises at increment 100 and show what a failed run leaves:
   ``error.json``, the summary with state ``failed`` and the histories up to the failure.

Usage::

    ~/bin/pyfex verif/crash/output/agent_output_example.py [OUT_DIR]

(default OUT_DIR: a temporary directory, removed at the end).
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
from crashproof.explicit.agent_output import AgentOutput, node_probe  # noqa: E402
from crashproof.results import open_run  # noqa: E402


def strip_solver():
    from test_vtk_out import _strip
    s, blk, conn = _strip()
    return s


def main(out_dir):
    # 1. run with the output ----------------------------------------------------------------
    s = strip_solver()
    tip = np.nonzero(s.X0.numpy()[:, 0] == 40.)[0]
    run = os.path.join(out_dir, 'strip')
    out = AgentOutput(s, run, hist_dt=0.01, fields_dt=0.1, units=('t', 'mm', 's'), overwrite=True,
                      probes=[node_probe('tip_U1', tip, 'U', comp=0, description='mean x-displacement of the tip')])
    out.run()

    # 2a. command line summary (what an agent reads first) ------------------------------------
    print("$ python -m crashproof.results", run, flush=True)
    subprocess.run([sys.executable, '-m', 'crashproof.results', run], cwd=ROOT, check=True)

    # 2b. reader API ------------------------------------------------------------------------
    r = open_run(run)
    print('\nstate:', r.state, '| checks passed:', r.summary['checks_passed'])
    print('failed checks:', [c['name'] for c in r.summary['checks'] if c['passed'] is False])
    q = r.quantities()
    print('histories:', ', '.join('%s [%s]' % (k, v['units']) for k, v in q.items()))
    t, u = r.history('time'), r.history('tip_U1')
    print('tip_U1: %d rows, max %.4g %s at t = %.3g' % (len(t), u.max(), q['tip_U1']['units'], t[u.argmax()]))
    tf, inc = r.frames()
    peeq = r.field('element/PEEQ', frame=None)
    print('frames at t =', np.round(tf, 4).tolist(), '| largest PEEQ per frame', np.round(peeq.max(1), 5).tolist())

    # 2c. plain json and h5py ----------------------------------------------------------------
    import h5py
    st = json.load(open(os.path.join(run, 'status.json')))
    with h5py.File(os.path.join(run, 'history.h5'), 'r') as f:
        ie = f['ALLIE'][:]
        unit = f['ALLIE'].attrs['units']
    with h5py.File(os.path.join(run, 'fields.h5'), 'r') as f:
        U = f['node/U'][-1]
    print('plain: state %s, %d increments, final ALLIE %.5g %s, |U| max %.4g' %
          (st['state'], st['increment'], ie[-1], unit, np.linalg.norm(U, axis=1).max()))

    # 3. a failed run --------------------------------------------------------------------------
    class Boom:
        def after_step(self, s):
            if s.inc == 100:
                raise FloatingPointError('example failure at increment 100')
    s = strip_solver()
    s.model.monitors.append(Boom())
    run2 = os.path.join(out_dir, 'strip_failed')
    try:
        AgentOutput(s, run2, hist_every=10, overwrite=True).run()
    except FloatingPointError as e:
        print('\nraised:', e)
    r2 = open_run(run2)
    err = r2.error
    print('state %s; error.json: %s: %s; last history increment %d' % (r2.state, err['type'], err['message'],
                                                                      r2.history('increment')[-1]))
    print("$ python -m crashproof.results", run2, flush=True)
    subprocess.run([sys.executable, '-m', 'crashproof.results', run2], cwd=ROOT, check=True)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        os.makedirs(sys.argv[1], exist_ok=True)
        main(sys.argv[1])
    else:
        with tempfile.TemporaryDirectory() as d:
            main(d)
