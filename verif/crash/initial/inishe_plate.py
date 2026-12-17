r"""/INISHE and OpenRadioss state files on a small plate: crashproof against OpenRadioss, history by history

1. Run A (OpenRadioss): a cantilever plate of 4 x 2 four-node shells (``Ishell`` 1 or 24,
   five points through the thickness, ``/MAT/PLAS_JOHNS``) clamped at ``x = 0`` and pulled and
   bent at ``x = L`` by prescribed velocities for 1 ms; ``/STATE/DT/ALL`` + ``/STATE/SHELL/STRES/FULL``
   write the state file ``A_0001.sta`` (coordinates, thicknesses, stresses, plastic strains).
2. Run B (OpenRadioss): the same plate at the deformed coordinates of the state file, the tip
   released, the cards ``/INISHE/STRS_F`` of the state file pasted into the starter deck; the
   plate springs back for 1 ms. Case C (crashproof only): the deck of A without the
   prescribed velocities and the state file read by
   :func:`crashproof.explicit.initial_state.read_state_file` (coordinates, thicknesses,
   stresses), compared with run B. (``/INISTA`` of OpenRadioss reads the binary ``Y000``/``Ynnn``
   files of a previous run, not the ``.sta`` file: the starter stops with error 557 on a
   ``.sta`` file, so it is not used here.)
3. crashproof: the model of deck B (resp. C) from
   :func:`crashproof.explicit.from_radioss.model_from_radioss` (which applies the ``/INISHE``
   thicknesses and coordinates of deck B; for C the state file is applied to the model here and
   kept in ``model.radioss.initial_state``), run with ``verif/crash/run_rad.py``, whose solver
   :func:`~crashproof.explicit.from_radioss.solver_from_radioss` applies the stresses, plastic
   strains and energies; every column of the OpenRadioss time history compared.

Usage: ``~/bin/pyfex verif/crash/initial/inishe_plate.py [ishell ...]`` (default 1 24); results in
``verif/crash/initial/runs/inishe_plate_ish<k>/`` and a summary ``summary_inishe_plate.txt``.
"""
import os
import shutil
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'shell4'))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))

import radrun                                      # noqa: E402
import run_rad                                     # noqa: E402
from crashproof.explicit.from_radioss import model_from_radioss   # noqa: E402
from crashproof.explicit import initial_state as ist             # noqa: E402

nx, ny, L, W = 4, 2, 40., 20.
MAT = dict(rho=7.8e-6, E=210., nu=0.3, jc=(0.3, 0.5, 0.3, 0., 0.))


def mesh():
    x, y = np.meshgrid(np.linspace(0, L, nx + 1), np.linspace(0, W, ny + 1), indexing='ij')
    X = np.c_[x.ravel(), y.ravel(), 0 * x.ravel()]
    nid = np.arange(len(X)).reshape(nx + 1, ny + 1)
    conn = np.array([[nid[i, j], nid[i + 1, j], nid[i + 1, j + 1], nid[i, j + 1]]
                     for i in range(nx) for j in range(ny)])
    return X, conn, nid


def insert_before_end(path, text):
    with open(path) as f:
        s = f.read()
    k = s.rfind('/END')
    with open(path, 'w') as f:
        f.write(s[:k] + text + s[k:])


def sta_blocks(path, keyword):
    r"""Text of the blocks of ``keyword`` in a state file (comment lines removed)"""
    out, on = [], False
    for line in open(path):
        if line.startswith('/'):
            on = line.strip().startswith(keyword)
        if on and not line.startswith('#'):
            out.append(line)
    return ''.join(out)


def case(ishell, root):
    X, conn, nid = mesh()
    prop = dict(ishell=ishell, N=5, t=1.0, iplas=1)
    tip, clamp = nid[-1], nid[0]
    th_nodes = sorted([int(nid[2, 1])] + [int(i) for i in tip])   # OpenRadioss sorts /TH/NODE by id
    dA = os.path.join(root, 'A')
    radrun.write_deck(dA, 'A', X, conn, MAT, prop, bcs=[('111 111', clamp)],
                      funct=[(1, [0, 0.5, 10], [0, 1, 1])],
                      impvel=[(1, 'Z', tip, 4.0), (1, 'X', tip, 1.0)],
                      th_nodes=th_nodes, th_shells=[0, 7], T=1.0, dt_his=1e-2,
                      extra_engine='/STATE/DT/ALL\n0.999 10.\n/STATE/SHELL/STRES/FULL\n')
    radrun.run(dA, 'A', th_nodes=th_nodes, th_shells=[0, 7])
    sta = os.path.join(dA, 'A_0001.sta')
    st = ist.read_state_file(sta)
    Xd = np.array([st.nodes[i + 1] for i in range(len(X))])
    res = {}
    for name in ('B', 'C'):
        d = os.path.join(root, name)
        Xn = Xd if name == 'B' else X
        radrun.write_deck(d, name, Xn, conn, MAT, prop, bcs=[('111 111', clamp)],
                          th_nodes=th_nodes, th_shells=[0, 7], T=1.0, dt_his=1e-2)
        if name == 'B':
            insert_before_end(os.path.join(d, 'B_0000.rad'), sta_blocks(sta, '/INISHE'))
        if name == 'B':
            radrun.run(d, name, th_nodes=th_nodes, th_shells=[0, 7])
        orcsv = os.path.join(root, 'B', 'BT01.csv')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model = model_from_radioss(os.path.join(d, name + '_0000.rad'), strict=False)
        if name == 'B':                   # /INISHE of the deck: applied by the builder and the solver
            state = model.radioss.initial_state
        else:                             # .sta file: applied to the model here, to the solver by
            state = ist.read_state_file(sta)          # solver_from_radioss (run_rad.run)
            ist.apply_to_model(model, state)
            model.radioss.initial_state = state
        fx = os.path.join(d, name + 'T01_crashproof.csv')
        run_rad.run(os.path.join(d, name + '_0000.rad'), out=fx, model=model, verbose=False)
        res[name] = run_rad.compare(orcsv, fx, quiet=True)
        res[name + '_notes'] = state.notes
        ho, do = run_rad.read_csv(orcsv)
        res[name + '_IE0_OR'] = do[0, ho.index('INTERNAL ENERGY')]
        hf, df = run_rad.read_csv(fx)
        res[name + '_IE0_FX'] = df[0, hf.index('INTERNAL ENERGY')]
    return res


def main(argv):
    shells = [int(a) for a in argv] or [1, 24]
    lines = []
    for ish in shells:
        root = os.path.join(HERE, 'runs', 'inishe_plate_ish%d' % ish)
        r = case(ish, root)
        for name in ('B', 'C'):
            cmp = r[name]
            lines.append('Ishell %d, run %s (%s)'
                         % (ish, name, '/INISHE pasted' if name == 'B' else '.sta file read by crashproof'))
            for n in r[name + '_notes']:
                lines.append('    note: ' + n)
            lines.append('    initial INTERNAL ENERGY column: OpenRadioss %.6g, crashproof %.6g'
                         % (r[name + '_IE0_OR'], r[name + '_IE0_FX']))
            for j, h, v, sc in cmp:
                if np.isfinite(v) and sc > 0:
                    lines.append('    %-52s %.3e  (max |OR| %.4g)' % (h.strip()[:52], v, sc))
    txt = '\n'.join(lines) + '\n'
    print(txt)
    with open(os.path.join(HERE, 'runs', 'summary_inishe_plate.txt'), 'w') as f:
        f.write(txt)


if __name__ == '__main__':
    main(sys.argv[1:])
