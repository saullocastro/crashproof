"""Per-element damage of the solid notch (ALLDMD diagnosis), crashproof against Abaqus.

    ~/bin/pyfex notch_elements.py run <deck.inp> <out.npz> [nframes]
    python3 notch_elements.py compare <abaqus run dir> <case> <out.npz>

``run``: the Abaqus deck through ``model_from_abaqus`` (Hex8R), snapshots at ``nframes`` (default
40) equally spaced times of the element PEEQ, SDEG (`D`), active flag, damage dissipation
``edmd`` and plastic dissipation ``edis - edmd`` (mJ), the volume, and the characteristic length
used. ``compare``: the same per element against the Abaqus field output written by
``extract_elements.py`` (SDEG, STATUS, ELDMD, ELPD, EVOL; C3D8R, one point) at the last frame and
at the frame of the first deletion, and the ALLDMD split into deleted elements, damaged live
elements and the rest.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))


def run(deck, out, nframes=40):
    import torch
    torch.set_default_dtype(torch.float64)
    import warnings
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.solver import CrashSolver
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_abaqus(deck)
    s = CrashSolver(m)
    b = m.blocks[0]
    mat = b.material
    X0 = s.X0.cpu().numpy()
    cent = X0[np.asarray(b.conn)].mean(1)
    snaps = dict(t=[], peeq=[], D=[], active=[], edmd=[], epd=[], V=[], E=[])
    nxt = [m.T * (k + 1) / nframes for k in range(nframes)]

    def snap():
        sv = b.sv.reshape(b.sv.shape[0], -1, b.sv.shape[-1])[:, 0]
        snaps['t'].append(s.t)
        snaps['peeq'].append(sv[:, 0].cpu().numpy().copy())
        snaps['D'].append(sv[:, mat.damage_index].cpu().numpy().copy())
        snaps['active'].append(b.active.cpu().numpy().copy())
        snaps['edmd'].append(b.edmd.cpu().numpy().copy())
        snaps['epd'].append((b.edis - b.edmd).cpu().numpy().copy())
        snaps['V'].append(b.V.cpu().numpy().copy())
        snaps['E'].append([float(s.E[k]) for k in ('ALLDMD', 'ALLPD', 'ALLIE', 'ALLWK')])
    snap()
    k = 0
    while s.t < m.T * (1 - 1e-12):
        s.step()
        while k < nframes and s.t >= nxt[k] * (1 - 1e-9):
            snap()
            k += 1
    np.savez_compressed(out, centroid=cent, V0=b.V0.cpu().numpy(),
                        **{key: np.array(v) for key, v in snaps.items()})
    print('done: %d increments, ALLDMD %.4f, deleted %d' % (s.inc, float(s.E['ALLDMD']),
                                                           int((~b.active).sum())))


def _abq(d, case):
    a = np.genfromtxt(os.path.join(d, case + '_elements.csv'), delimiter=',', names=True)
    fr = a['frame'].astype(int)
    out = {}
    for f in np.unique(fr):
        r = a[fr == f]
        o = np.argsort(r['element'])
        out[f] = {k: r[k][o] for k in a.dtype.names}
    return out


def compare(d, case, npz):
    A = _abq(d, case)
    C = np.load(npz)
    last = max(A)
    a = A[last]
    del_a = a['STATUS'] == 0
    del_c = ~C['active'][-1]
    print('%s: frame %d t %.4g ms (cp %.4g)' % (case, last, a['time'][0], C['t'][-1]))
    print('deleted Abaqus %d, crashproof %d, both %d' % (del_a.sum(), del_c.sum(), (del_a & del_c).sum()))
    ea, ec = a['ELDMD'], C['edmd'][-1]
    pa, pc = a['ELPD'], C['epd'][-1]
    for name, sel in (('deleted (both)', del_a & del_c), ('deleted only Abaqus', del_a & ~del_c),
                      ('deleted only cp', ~del_a & del_c),
                      ('live, D > 0.01', ~del_a & ~del_c & ((a['SDEG'] > 0.01) | (C['D'][-1] > 0.01))),
                      ('live, D <= 0.01', ~del_a & ~del_c & (a['SDEG'] <= 0.01) & (C['D'][-1] <= 0.01))):
        print('  %-22s n %4d  ELDMD abq %8.4f cp %8.4f   ELPD abq %8.3f cp %8.3f' % (
            name, sel.sum(), ea[sel].sum(), ec[sel].sum(), pa[sel].sum(), pc[sel].sum()))
    print('  total                         ELDMD abq %8.4f cp %8.4f   ELPD abq %8.3f cp %8.3f' % (
        ea.sum(), ec.sum(), pa.sum(), pc.sum()))
    cen = C['centroid']
    o = np.argsort(-ea)[:30]
    print('largest ELDMD elements: el x y z | SDEG abq cp | ELDMD abq cp | ELDMD/V0 abq cp | PEEQ abq cp')
    for i in o:
        print('  %5d %6.3f %6.3f %6.3f | %.3f %.3f | %.4f %.4f | %.3f %.3f | %.3f %.3f' % (
            i + 1, cen[i, 0], cen[i, 1], cen[i, 2], a['SDEG'][i], C['D'][-1][i], ea[i], ec[i],
            ea[i] / C['V0'][i], ec[i] / C['V0'][i], a['PEEQ'][i], C['peeq'][-1][i]))


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run(sys.argv[2], sys.argv[3], *(int(x) for x in sys.argv[4:]))
    else:
        compare(*sys.argv[2:5])
