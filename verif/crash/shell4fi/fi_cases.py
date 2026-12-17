r"""Verification of the fully integrated shell :class:`Shell4FI` against OpenRadioss ``Ishell = 12``.

The cases are those of ``verif/crash/shell4/cases.py`` (single elements, 4x4 plates, strip,
tube; elastic steel and J2 Johnson-Cook aluminium), run with ``Ishell = 12`` in OpenRadioss
(under ``runs/<name>``) and with :class:`Shell4FI`. Histories compared as in that module:
``max |ours - OR| / max |OR|`` over the OpenRadioss output times.

Usage: ``python fi_cases.py [name ...] [--opt key=value ...]`` (default: :data:`ELASTIC`);
``run_cases.py`` runs lists of cases with the damping off and/or on.

Results (OpenRadioss latest-20260615; internal energy unless stated). Numerical damping off in
both codes (OpenRadioss ``dn`` = 1e-8, ours 0; runs ``runs/<name>_dn0``): elastic steel
single elements membrane 3e-7, cantilever bend 9e-7 (rotations 4e-7), twist 6e-7, free
vibration of all modes 2e-5, clamped 4x4 plates (regular, distorted) 7e-7 / 5e-7, plate
impulse 1.2e-4; distorted cantilever element 2.3e-4 (free rotations 9e-3), warped cantilever
1.6e-3, free vibration of the distorted element 2.6e-5 in-plane, 4e-4 out of plane, 8e-2
with both at large amplitude. J2 Johnson-Cook aluminium (Iplas 1, Ithick 1, N = 5): strip
with a plastic hinge 5e-7, bending 4e-6, tension to 5 % 4e-5, distorted bending 1e-4,
plate impulses at 50 m/s 4e-3 (regular) / 1.2e-3 (distorted), large twist of one element
(corner deflection 11 mm on 10 mm) 2e-2. With the default ``dn`` = 0.001 in both codes:
membrane 1e-6; bending cases 3e-3 (the bending part of the OpenRadioss damping acts as a
0.29 % stiffer bending, not reproduced; see the Notes of :class:`Shell4FI`); dynamic plates
1e-2 to 4e-2. OpenRadioss reports no transverse shear resultant (Q1, Q2) for QBAT and no
hourglass energy.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S4 = os.path.join(os.path.dirname(HERE), 'shell4')
sys.path.insert(0, S4)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))

import cases as c4  # noqa: E402
from radrun import write_deck, run  # noqa: E402

ELASTIC = ['membrane', 'free_hourglass', 'free_hourglass_dist', 'bend', 'bend_dist', 'bend_warp1',
           'twist', 'spin_x', 'spin_xy', 'spin_z', 'plate', 'plate_dist', 'plate_impulse']
PLASTIC = ['al_membrane', 'al_bend', 'al_bend_dist', 'al_twist', 'al_strip', 'al_plate_impulse',
           'al_plate_impulse_dist']


def _extra():
    r"""Cases added here: the free element of ``free_hourglass(_dist)`` with only the in-plane
    (``_m``) or only the out-of-plane (``_b``) initial velocities, and the uniaxial membrane case
    on the distorted element"""
    C = {}
    for base in ('free_hourglass', 'free_hourglass_dist'):
        b = c4.CASES[base]
        vm, vb = b['v0'].copy(), b['v0'].copy()
        vm[:, 2] = 0.
        vb[:, :2] = 0.
        C[base + '_m'] = dict(b, v0=vm, w0=0. * b['w0'])
        C[base + '_b'] = dict(b, v0=vb)
    C['membrane_dist'] = dict(c4.CASES['membrane'], X=c4.DIST)
    return C


EXTRA = _extra()


def case(name):
    r"""The case ``name`` of ``shell4/cases.py`` (or of :data:`EXTRA`) with ``Ishell = 12``"""
    c = dict(EXTRA[name] if name in EXTRA else c4.CASES[name])
    c['ishell'] = 12
    return c


def openradioss(name, c, prop=None, tag=''):
    r"""Run the case in OpenRadioss under ``runs/<name><tag>``; return its histories"""
    p = dict(ishell=12, N=c.get('N', 5), t=c.get('t', 1.0))
    p.update(c.get('prop', {}))
    if prop:
        p.update(prop)
    nn = len(c['X'])
    inivel = []
    for key, typ in (('v0', 'TRA'), ('w0', 'ROT')):
        if key in c:
            for k in range(nn):
                if np.any(c[key][k] != 0):
                    inivel.append((typ, c[key][k], [k]))
    th_nodes = c.get('th_nodes', list(range(nn)))
    th_shells = list(range(len(c['conn'])))
    path = os.path.join(HERE, 'runs', name + tag)
    stem = (name + tag).upper()
    write_deck(path, stem, c['X'], c['conn'], c.get('mat', c4.MAT), p, bcs=c.get('bcs', ()),
               impvel=c.get('impvel', ()), cload=c.get('cload', ()), inivel=inivel,
               funct=c.get('funct', ()), th_nodes=th_nodes, th_shells=th_shells, T=c['T'],
               dt_his=c['T'] / c.get('nout', 100), units=c.get('units', ('kg', 'mm', 'ms')),
               extra_engine='/DT\n%20s%20s\n' % (c.get('dtf', 0.9), 0.) if 'dtf' in c else '')
    return run(path, stem, th_nodes=th_nodes, th_shells=th_shells)


def block(c, **opt):
    r"""The :class:`Shell4FI` block of a case"""
    from crashproof.explicit.shell4fi import Shell4FI
    cp = c.get('prop', {})
    kw = dict(N=c.get('N', 5), ithick=cp.get('ithick', 2) == 1)
    kw.update(opt)
    return Shell4FI(c['conn'], c.get('t', 1.0), c4.material(c), **kw)


def ours(c, callback=None, **opt):
    r"""Run the case with :class:`Shell4FI`; histories at every increment"""
    import torch
    from crashproof.explicit.model import CrashModel, Prescribed, Amplitude, Load
    from crashproof.explicit.solver import CrashSolver
    blk = block(c, **opt)
    fun = {f[0]: Amplitude('table', t=np.array(f[1]), f=np.array(f[2])) for f in c.get('funct', ())}
    pres = []
    for code, nodes in c.get('bcs', ()):
        dofs = tuple(i for i, ch in enumerate(code.replace(' ', '')) if ch == '1')
        pres.append(Prescribed(np.array(nodes), dofs))
    D = {'X': 0, 'Y': 1, 'Z': 2, 'XX': 3, 'YY': 4, 'ZZ': 5}
    for fid, d, nodes, sc in c.get('impvel', ()):
        pres.append(Prescribed(np.array(nodes), (D[d],), 'velocity', sc, fun[fid]))
    loads = [Load(np.array(nodes), D[d], sc, fun[fid]) for fid, d, nodes, sc in c.get('cload', ())]
    nn = len(c['X'])
    m = CrashModel(X0=np.array(c['X'], float), rot=np.ones(nn, bool), blocks=[blk],
                   prescribed=pres, loads=loads, v0=c.get('v0'), w0=c.get('w0'), T=c['T'],
                   dt_factor=c.get('dtf', 0.9))
    s = CrashSolver(m)
    H = dict(time=[s.t], IE=[0.], IEOR=[0.], KE=[s.E['ALLKE']], WK=[0.], u=[s.u.clone()], w=[s.w.clone()],
             rf=[s.rf.clone()], N=[blk.Nres / blk.thk[:, None]], M=[blk.Mres / blk.thk[:, None] ** 2],
             dt=[s.dt])
    while s.t < m.T * (1 - 1e-12):
        s.step()
        H['time'].append(s.t)
        H['IE'].append(s.E['ALLIE'])
        # OpenRadioss counts half of the work of the numerical damping in its internal energy
        H['IEOR'].append(s.E['ALLIE'] - 0.5 * float(blk.edamp.sum()))
        H['KE'].append(s.E['ALLKE'])
        H['WK'].append(s.E['ALLWK'])
        H['u'].append(s.u.clone())
        H['w'].append(s.w.clone())
        H['rf'].append(s.rf.clone())
        H['N'].append(blk.Nres / blk.thk[:, None])
        H['M'].append(blk.Mres / blk.thk[:, None] ** 2)
        H['dt'].append(s.dt)
        if callback:
            callback(s, blk)
    out = {k: np.array(v) if k in ('time', 'IE', 'IEOR', 'KE', 'WK', 'dt') else torch.stack(v).numpy()
           for k, v in H.items()}
    out['solver'], out['block'] = s, blk
    return out


def compare(name, rerun=True, verbose=True, prop=None, tag='', **opt):
    r"""Run case ``name`` both ways; return a dict of relative differences"""
    c = case(name)
    if rerun or not os.path.exists(os.path.join(HERE, 'runs', name + tag, (name + tag).upper() + 'T01.csv')):
        d = openradioss(name, c, prop=prop, tag=tag)
    else:
        from radrun import read_csv, _th_groups
        d = read_csv(os.path.join(HERE, 'runs', name + tag, (name + tag).upper() + 'T01.csv'))
        keys = list(d.keys())
        j = keys.index('OUTLET ENERGY') + 1
        for vars_, ids, kind in _th_groups(c.get('th_nodes', list(range(len(c['X'])))),
                                           list(range(len(c['conn'])))):
            for i in ids:
                for v in vars_:
                    d['%s%d.%s' % ('N' if kind == 'NODE' else 'E', i, v)] = d[keys[j]]
                    j += 1
    o = ours(c, **opt)
    tr = d['time']
    ip = lambda y: np.interp(tr, o['time'], y)
    rel = lambda a, b: float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))
    res = {}
    res['IE'] = rel(ip(o['IEOR']), d['INTERNAL ENERGY'])
    res['KE'] = rel(ip(o['KE']), d['KINETIC ENERGY'] + d['ROTATION ENERGY'])
    nodes = c.get('th_nodes', list(range(len(c['X']))))
    U = np.stack([[ip(o['u'][:, n, k]) for k in range(3)] for n in nodes])
    Ur = np.stack([[d['N%d.D%s' % (n, ax)] for ax in 'XYZ'] for n in nodes])
    res['u'] = rel(U, Ur)
    W = np.stack([[ip(o['w'][:, n, k]) for k in range(3)] for n in nodes])
    Wr = np.stack([[d['N%d.VR%s' % (n, ax)] for ax in 'XYZ'] for n in nodes])
    res['w'] = rel(W, Wr) if np.max(np.abs(Wr)) > 0 else float(np.max(np.abs(W)))
    ne = len(c['conn'])
    Fr = np.stack([[d['E%d.%s' % (e, v)] for v in ('F1', 'F2', 'F12')] for e in range(ne)])
    F = np.stack([[ip(o['N'][:, e, k]) for k in range(3)] for e in range(ne)])
    res['N'] = rel(F, Fr)
    Mr = np.stack([[d['E%d.%s' % (e, v)] for v in ('M1', 'M2', 'M12')] for e in range(ne)])
    M = np.stack([[ip(o['M'][:, e, k]) for k in range(3)] for e in range(ne)])
    res['M'] = rel(M, Mr) if np.max(np.abs(Mr)) > 0 else float(np.max(np.abs(M)))
    res['IE_end'] = (float(ip(o['IEOR'])[-1]), float(d['INTERNAL ENERGY'][-1]))
    res['HG_OR'] = float(np.max(np.abs(d['HOURGLASS ENERGY'])))
    if verbose:
        print(name, ' '.join('%s=%.2e' % (k, v) for k, v in res.items() if not isinstance(v, tuple)),
              'IE_end ours/OR = %.6e / %.6e' % res['IE_end'], flush=True)
    return res, d, o


if __name__ == '__main__':
    args = sys.argv[1:]
    opt = {}
    if '--opt' in args:
        k = args.index('--opt')
        for kv in args[k + 1:]:
            key, val = kv.split('=')
            try:
                val = float(val)
            except ValueError:
                pass
            opt[key] = val
        args = args[:k]
    rerun = '--cached' not in args
    args = [a for a in args if a != '--cached']
    for n in args or ELASTIC:
        compare(n, rerun=rerun, **opt)
