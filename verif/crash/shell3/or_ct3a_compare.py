r"""Three-node shells: crashproof against OpenRadioss on the QA deck COQUES3N/ct3a.

Deck: OpenRadioss miniqa ``COQUES3N/ct3a`` (``CT3AV4``), run unchanged with the release
latest-20260615 (``runs/ct3a``): a strip 1.525 x 12.25 (units kg, m, s) of 40 ``/SH3N``
triangles (``Ish3n = 1`` from ``/DEF_SHELL``, ``N = 5``, t = 0.3175), ``/MAT/PLAS_JOHNS``
(E = 0.7173, nu = 0.3, rho = 2.7, a = 0.00295, b = 0.00543, n = 1, sig_max = 0.00345,
``Iplas = 0``), supports and symmetry conditions by ``/BCS``, an initial velocity -0.0117 in z
on the nodes of the free end (``/INIVEL``), 2000 s, time-step factor 0.5 (``/DT``).

The model is rebuilt from the starter deck (:func:`crashproof.radioss.read_starter`) as a
:class:`~crashproof.explicit.model.CrashModel` with one :class:`~crashproof.explicit.shell3.Shell3`
block and run with the increment of OpenRadioss, 0.5 times the smallest element time step on
the current geometry (it grows by 0.5 % during the run; with the fixed initial increment the
histories differ by 1e-3 to 1e-2 because of the plastic path). Compared histories: global internal and
kinetic energies, DX, DY, DZ, VX, VY, VZ of the 32 nodes, and F1, F2, F12, M1, M2, M12 of the
40 triangles (OpenRadioss: forces per unit thickness and moments per unit thickness squared,
element axes; ours divided accordingly).

Usage::

    ~/bin/pyfex verif/crash/shell3/or_ct3a_compare.py [--ish3n 2]

``--ish3n 2`` reruns OpenRadioss with ``Ish3n = 2`` in ``/DEF_SHELL`` (``runs/ct3a_ish3n2``),
``--iplas 1`` with ``Iplas = 1`` in ``/PROP/SHELL`` (``runs/ct3a_iplas1``).
Writes ``runs/<dir>/summary.txt``.

Results (``max |fex - OR| / max |OR|`` over the 100 output times; the strip deflects by 1.74
with plastic hinges, internal energy 2.4e-4 J of which 93 % plastic): original deck
(Ish3n = 1, Iplas = 0): internal and kinetic energy 4e-6, displacements 8e-7 (DZ) to 2e-5
(DX, small), velocities 4e-5 to 4e-4, F and M 3e-5 to 7e-5; the same with Ish3n = 2 and with
Iplas = 1. The OpenRadioss PLASTIC WORK of the Iplas = 0 run (2.27e-4) is 9 % below the energy
dissipated by our material (2.48e-4) while the internal energies agree to 4e-6; with
Iplas = 1 the two agree to 3e-4, so the difference is in the OpenRadioss plastic-work
counter for Iplas = 0, not in the response.
"""
import csv
import os
import shutil
import subprocess
import sys
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from crashproof.radioss import read_starter  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.shell3 import Shell3  # noqa: E402
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress  # noqa: E402

OR = os.path.expanduser('~/opt/OpenRadioss_20260615/wrap')
QA = os.path.expanduser('~/repos/ext/openradioss_qa/data/qa-tests/miniqa/COQUES3N/ct3a/data')
NAME = 'CT3AV4'
NODE_VARS = ('DX', 'DY', 'DZ', 'VX', 'VY', 'VZ')
SH3N_VARS = ('F1', 'F2', 'F12', 'M1', 'M2', 'M12', 'IEM', 'IEB', 'OFF', 'EMIN', 'EMAX')


def run_or(path, ish3n=None, iplas=None):
    """Copy the QA deck to ``path`` (optionally with another ``Ish3n`` or ``Iplas``), run starter,
    engine and ``th_to_csv``"""
    os.makedirs(path, exist_ok=True)
    for f in ('CT3AV4_0000.rad', 'CT3AV4_0001.rad'):
        shutil.copy(os.path.join(QA, f), path)
    # the starter deck includes this file; the one of the QA suite holds only a license header
    with open(os.path.join(path, 'qadiags.inc'), 'w') as f:
        f.write('# crashproof: empty include file.\n'
                '# The deck that includes this file needs it to exist; it holds no input data.\n')
    if ish3n is not None:
        fn = os.path.join(path, NAME + '_0000.rad')
        txt = open(fn).read()
        old = '         0         0         0         0         0                             1'
        assert txt.count(old) == 1
        open(fn, 'w').write(txt.replace(old, old[:-1] + str(ish3n)))
    if iplas is not None:
        fn = os.path.join(path, NAME + '_0000.rad')
        txt = open(fn).read()
        old = '.3175                   0                   0         0\n'
        assert txt.count(old) == 1
        open(fn, 'w').write(txt.replace(old, old[:-2] + str(iplas) + '\n'))
    env = dict(os.environ, OMP_NUM_THREADS='1')
    for exe, deck, extra in (('starter_linux64_gf', NAME + '_0000.rad', ['-np', '1']),
                             ('engine_linux64_gf', NAME + '_0001.rad', ['-nt', '1'])):
        subprocess.run([os.path.join(OR, exe), '-i', deck] + extra, cwd=path, env=env,
                       capture_output=True, text=True)
        log = os.path.join(path, '%s_%s.out' % (NAME, deck[-8:-4]))
        txt = open(log).read()
        if 'NORMAL TERMINATION' not in txt and ' 0 ERROR(S)' not in txt:
            raise RuntimeError('%s failed in %s' % (exe, path))
    subprocess.run([os.path.join(OR, 'th_to_csv_linux64_gf'), NAME + 'T01'], cwd=path,
                   capture_output=True, text=True, check=True)


def read_t01(path):
    rows = list(csv.reader(open(os.path.join(path, NAME + 'T01.csv'))))
    head = [h.strip() for h in rows[0]]
    while head and not head[-1]:
        head.pop()
    data = np.array([[float(x) for x in r[:len(head)]] for r in rows[1:] if r], float)
    return head, data


def build(deck, T, dt_factor):
    """CrashModel of the deck: one Shell3 block, BCs, initial velocities"""
    d = deck
    X = d.xyz.copy()
    pid = int(np.unique(d.sh3n['part'])[0])
    part = d.parts[pid]
    p, m = d.props[part['prop_ID']], d.mats[part['mat_ID']]
    defs = d.controls.get('DEF_SHELL', {})
    ish3n = p['Ish3n'] or defs.get('Ish3n', 0) or 2
    iplas = p['Iplas'] or defs.get('Iplas', 0)     # 0 as resolved by the starter listing
    mat = J2JohnsonCookPlaneStress.from_radioss(
        m['E'], m['nu'], m['rho_I'], iplas=iplas, a=m['a'], b=m['b'], n=m['n'],
        eps_max=m['eps_p_max'], sig_max=m['sig_max0'], c=m['c'], eps_dot0=m['eps_dot_0'],
        icc=m['ICC'], vp=m['VP'], fcut=m['Fcut'])
    conn = d.node_index(d.sh3n['nodes'])
    blk = Shell3(conn, p['Thick'], mat, N=p['N'], ish3n=ish3n,
                 shear_factor=p['Ashear'] or 5. / 6.)
    presc = []
    for bc in d.bcs.values():
        nodes = d.node_index(d.groups['GRNOD'][bc['grnd_ID']]['ids'])
        dofs = tuple(i for i in range(6) if bc['dofs'][i])
        if dofs:
            presc.append(Prescribed(nodes, dofs, 'fixed'))
    v0 = np.zeros_like(X)
    for iv in d.inivel.values():
        assert iv['type'] == 'TRA'
        nodes = d.node_index(d.groups['GRNOD'][iv['grnd_ID']]['ids'])
        v0[nodes] = (iv['Vx'], iv['Vy'], iv['Vz'])
    model = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[blk], prescribed=presc, v0=v0,
                       T=T, dt_factor=dt_factor)
    return model, blk


def run_fex(model, blk, times):
    s = CrashSolver(model)
    t = blk.thk
    out = []

    def rec():
        vh = s.v                   # OpenRadioss writes the half-step velocity v^{n+1/2}
        row = [s.t, s.E['ALLIE'], s.E['ALLKE']]
        row += torch.cat((s.u, vh), 1).flatten().tolist()
        row += torch.cat((blk.Nres / t[:, None], blk.Mres / (t * t)[:, None]), 1).flatten().tolist()
        out.append(row)

    rec()
    while s.t < model.T * (1 - 1e-12):
        # increment of OpenRadioss: element time step on the current geometry
        xe = (s.X0 + s.u)[blk.c]
        s.step(model.dt_factor * float(blk.char_length(xe).min()) / blk.wave_speed)
        rec()                     # every increment, interpolated to the output times below
    a = np.array(out)
    res = np.empty((len(times), a.shape[1]))
    res[:, 0] = times
    for j in range(1, a.shape[1]):
        res[:, j] = np.interp(times, a[:, 0], a[:, j])
    return res, s


def compare(ish3n=None, iplas=None):
    tag = ('' if ish3n is None else '_ish3n%d' % ish3n) + ('' if iplas is None else '_iplas%d' % iplas)
    path = os.path.join(HERE, 'runs', 'ct3a' + tag)
    if not os.path.exists(os.path.join(path, NAME + 'T01.csv')):
        run_or(path, ish3n, iplas)
    head, d = read_t01(path)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        deck = read_starter(os.path.join(path, NAME + '_0000.rad'))
    eng = open(os.path.join(path, NAME + '_0001.rad')).read()
    T = float(eng.split('/RUN/')[1].split('\n')[1])
    dtf = float(eng.split('\n/DT\n')[1].split()[0])
    model, blk = build(deck, T, dtf)
    res, s = run_fex(model, blk, d[:, 0])
    nn, ne = len(model.X0), blk.ne
    j0 = head.index('OUTLET ENERGY') + 1 + 9                # after the 9 part variables
    orn = d[:, j0:j0 + 6 * nn].reshape(len(d), nn, 6)
    ors = d[:, j0 + 6 * nn:j0 + 6 * nn + 11 * ne].reshape(len(d), ne, 11)
    fxn = res[:, 3:3 + 6 * nn].reshape(len(d), nn, 6)
    fxs = res[:, 3 + 6 * nn:].reshape(len(d), ne, 6)
    rel = lambda a, b: float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))
    lines = ['ct3a Ish3n=%d: dt fex %.6e, OpenRadioss first dt %.6e, increments fex %d'
             % (blk.ish3n, s.dt, d[1, head.index('TIME STEP')], s.inc)]
    for name, a, b in (('IE', res[:, 1], d[:, head.index('INTERNAL ENERGY')]),
                       ('KE', res[:, 2], d[:, head.index('KINETIC ENERGY')]
                        + d[:, head.index('ROTATION ENERGY')])):
        lines.append('%-4s max|OR| %11.4e  max|diff|/max|OR| %9.3e  end OR %11.5e fex %11.5e'
                     % (name, np.abs(b).max(), rel(a, b), b[-1], a[-1]))
    for k, v in enumerate(NODE_VARS):
        lines.append('%-4s max|OR| %11.4e  max|diff|/max|OR| %9.3e'
                     % (v, np.abs(orn[..., k]).max(), rel(fxn[..., k], orn[..., k])))
    for k, v in enumerate(SH3N_VARS[:6]):
        lines.append('%-4s max|OR| %11.4e  max|diff|/max|OR| %9.3e'
                     % (v, np.abs(ors[..., k]).max(), rel(fxs[..., k], ors[..., k])))
    pw = d[:, head.index('PLASTIC WORK')]
    lines.append('plastic work OR end %.5e, fex dissipated %.5e' % (pw[-1], float(blk.edis.sum())))
    txt = '\n'.join(lines)
    open(os.path.join(path, 'summary.txt'), 'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    args = sys.argv[1:]
    opt = lambda k: int(args[args.index(k) + 1]) if k in args else None
    compare(opt('--ish3n'), opt('--iplas'))
