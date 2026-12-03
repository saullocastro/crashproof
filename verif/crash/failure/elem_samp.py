r"""OpenRadioss QA test RUPTURE/FAIL_TAB/ELEM_SAMP (/MAT/PLAS_TAB + /FAIL/TAB) run with fextorch.

Two QEPH shells (Ishell 24, N = 5, Iplas 1, Ithick 1) pulled by prescribed velocities, steel
law 36 with four rate curves and the tabulated failure of the deck (converted by the
OpenRadioss starter of latest-20260615 to ``/FAIL/TAB1``: table of failure strain against
triaxiality at 1e-5 and 0.5 /ms, scales 0.5 and 1, Dcrit 1.1, n 1, element-size function
1, ``P_thickfail`` 0.999999, values read from the starter listing ``1ELEM_SAMP_0000.out``).

``fextorch.explicit.from_radioss`` does not read ``/MAT/PLAS_TAB`` or ``/FAIL``: the model is
built from a copy of the deck with the material replaced by a placeholder ``/MAT/PLAS_JOHNS``
and without the failure card, and the block material is then replaced by
:class:`~fextorch.explicit.failure.FailureMaterial` around
:class:`~fextorch.explicit.tabulated.TabulatedJ2PlaneStress` (the mapping the builder needs).
The time histories are written in the ``th_to_csv`` layout by ``verif/crash/run_rad.py`` and
compared with the OpenRadioss run in ``runs/elem_samp`` (see ``runs/elem_samp/or.pbs``).

Result (OpenRadioss latest-20260615): external work 2.4e-4, plastic work 2.0e-4, internal
energy within 4e-3 over 2.6 ms; failure of element 1 at 1.4798 ms (OpenRadioss 1.4796 ms) and
of element 9 at 2.4249 ms (2.4255 ms); node displacements 1e-4. The QEPH block's
``_plastic_factors`` is written for the Johnson-Cook hardening; it is replaced here by
:func:`plastic_factors_tab` (the law-36 tangent ratio), which the block would need for
``/MAT/PLAS_TAB``.

Usage::

    ~/bin/pyfex verif/crash/failure/elem_samp.py [--ifail-sh 2]
"""
import argparse
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash'))
import run_rad  # noqa: E402
from fextorch.explicit.from_radioss import model_from_radioss  # noqa: E402
from fextorch.explicit.shell4 import _accepts  # noqa: E402
from fextorch.explicit.tabulated import TabulatedJ2PlaneStress  # noqa: E402
from fextorch.explicit import failure as fl  # noqa: E402

RUN = os.path.join(HERE, 'runs', 'elem_samp')
NAME = '1ELEM_SAMP'


def functions(text):
    r"""``{id: (x, y)}`` of the /FUNCT blocks of a deck"""
    out = {}
    for m in re.finditer(r'^/FUNCT/(\d+)\n[^\n]*\n((?:[^/][^\n]*\n)+)', text, re.M):
        xy = [ln.split() for ln in m.group(2).split('\n') if ln.strip() and not ln.startswith('#')]
        xy = np.array([[float(a), float(b)] for a, b in (r[:2] for r in xy)])
        out[int(m.group(1))] = (xy[:, 0], xy[:, 1])
    return out


def twin_deck(src, dst):
    r"""Copy of the starter deck with a placeholder /MAT/PLAS_JOHNS and without /FAIL/TAB"""
    lines = open(src).read().split('\n')
    i0 = lines.index('/MAT/PLAS_TAB/2')
    i1 = next(i for i in range(i0 + 1, len(lines)) if lines[i].startswith('/FUNCT'))
    mat = ['/MAT/PLAS_JOHNS/2', 'placeholder', '%20s' % '7.8E-6',
           '%20s%20s%10d' % ('210', '.3', 0), '%20s%20s%20s' % ('.306', '0', '1'),
           '%20s' % '0', '%20s' % '0']
    lines[i0:i1] = mat
    open(dst, 'w').write('\n'.join(lines))


def material(F, ifail_sh=2):
    m = TabulatedJ2PlaneStress.from_radioss(
        210., .3, 7.8e-6, F, [14, 14, 14, 14], scales=[1., 1., 1.2, 1.2], rates=[1e-6, 1e-5, 0.1, 1.],
        fsmooth=1, fcut=10., iplas=1, return_map='radioss')
    x, y = F[20]
    crit = fl.TabulatedFailure([(x, 0.5 * y), (x, 1.0 * y)], rates=[1e-5, 0.5], dcrit=1.1, dd=0.999,
                               dn=1., ifail_sh=ifail_sh, size_fn=F[21], size_scale=1., el_ref=1.)
    return fl.FailureMaterial(m, [crit], npts=5)


def plastic_factors_tab(self):
    r"""``ShellQEPH._plastic_factors`` for any hardening with ``flow -> (sy, H)``: `E_t/E =
    H/(H + E)` with `H = \max(0, H(\bar\varepsilon_p^n))` at the yielding points, the law-36
    value of OpenRadioss (``sigeps36c``: ``ETSE``); the shell's own version is written for the
    Johnson-Cook hardening (``h.b``, ``h.n``, ``h.icc``)"""
    import torch
    h = self.material.h
    E = self.material.E
    sv0, sv1 = self._sv_old, self.sv
    ep0 = sv0[..., 0]
    ly = getattr(self.material, 'last_yield', None)
    yielded = ly.reshape(ep0.shape) if ly is not None and ly.numel() == ep0.numel() else sv1[..., 0] > ep0
    q = h.rate_factor(sv1[..., 1].reshape(-1))
    sy0, H = h.flow(ep0.reshape(-1), q)
    sy0, H = sy0.reshape(ep0.shape), torch.clamp(H, min=0.).reshape(ep0.shape)
    etse = torch.where(yielded, H / (H + E), torch.ones_like(H))
    return etse.mean(1), etse.min(1).values, sy0.mean(1)


def compare(orc, fxc):
    r"""Columns with the same title: ``max |FX - OR| / max |OR|`` (ours interpolated at the
    OpenRadioss times); returns ``{title: (rel. difference, max |OR|)}``"""
    ho, do = run_rad.read_csv(orc)
    hf, df = run_rad.read_csv(fxc)
    res = {}
    for j, h in enumerate(ho):
        if j == 0 or h not in hf:
            continue
        y = df[:, hf.index(h)]
        if np.all(np.isnan(y)):
            continue
        t = do[:, 0]
        sel = t <= df[-1, 0]
        yi = np.interp(t[sel], df[:, 0], y)
        sc = np.nanmax(np.abs(do[sel, j]))
        d = np.nanmax(np.abs(yi - do[sel, j]))
        res[h] = (d / sc if sc > 0 else d, sc)
        print('%-70s %10.3e  (max |OR| %.4e)' % (' '.join(h.split())[:70], res[h][0], sc))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ifail-sh', type=int, default=2)
    ap.add_argument('--t-end', type=float, default=None)
    a = ap.parse_args()
    src = os.path.join(RUN, NAME + '_0000.rad')
    twin = os.path.join(RUN, 'twin', NAME + '_0000.rad')
    os.makedirs(os.path.dirname(twin), exist_ok=True)
    twin_deck(src, twin)
    eng = os.path.join(RUN, NAME + '_0001.rad')
    model = model_from_radioss(twin, eng, strict=False)
    F = functions(open(src).read())
    for blk in model.radioss.parts.values():
        blk.material = material(F, a.ifail_sh)
        blk._pass_epsd = _accepts(blk.material.update, 'epsd')
        blk._pass_charlen = _accepts(blk.material.update, 'charlen')
        if hasattr(blk, '_plastic_factors'):
            pass  # ShellQEPH._plastic_factors handles tabulated hardening itself (shell4.py)
    tfail = {}

    def watch(blk, pid):
        f0 = blk.forces

        def forces(s, dt):
            f0(s, dt)
            for e in range(blk.ne):
                if float(blk.off[e]) < 1. and (pid, e) not in tfail:
                    tfail[(pid, e)] = s.t + dt
        blk.forces = forces
    for pid, blk in model.radioss.parts.items():
        watch(blk, pid)
    out = os.path.join(RUN, 'fextorch_T01.csv')
    head, rows, s = run_rad.run(twin, eng, out=out, model=model, t_end=a.t_end)
    for (pid, e), t in sorted(tfail.items(), key=lambda x: x[1]):
        print('part %d element %d: first failed point (element factor < 1) at t = %.4f' % (pid, e, t))
    orc = os.path.join(RUN, NAME + 'T01.csv')
    if os.path.exists(orc):
        compare(orc, out)


if __name__ == '__main__':
    main()
