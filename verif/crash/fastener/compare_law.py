"""Connector damage laws of FastenerLaw against the single-connector Abaqus/Explicit runs.

    pyfex compare_law.py <abq_law run dir> [out.csv]

Feeds the Abaqus relative displacements (CU1-3) of each case to FastenerLaw (through the same
damage update as Fasteners.forces) and compares the force magnitude |CTF| and ALLDMD. Writes the
reduced reference histories (u1, u3, |F|, ALLDMD) to out.csv (tests/data/fastener_law_abaqus.csv).
"""
import csv, math, sys, os
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
from crashproof.explicit.fastener import FastenerLaw

K = 1e4
LAWS = {'lin': dict(fn_max=1000., evolution='linear', du_f=0.5),
        'expo': dict(fn_max=1000., evolution='exponential', du_f=0.5, alpha=3.),
        'energy': dict(fn_max=1000., evolution='energy', G=200.),
        'mixlin': dict(fn_max=1000., fs_max=800., evolution='linear', du_f=0.5)}


def run_law(law, U):
    """Damage update of Fasteners.forces for prescribed local displacements U (n, 3)"""
    k = torch.tensor([law.ks, law.ks, law.kn], dtype=torch.float64)
    st = dict(init=False, u0=0., umax=0., F0=0., d=0., edis=0.)
    F, E = [], []
    for u in torch.as_tensor(U, dtype=torch.float64):
        fe = u * k
        psi = 0.5 * float((fe * u).sum())
        ub = float(u.norm())
        if not st['init'] and float(law.criterion(fe[None])[0]) >= 1.:
            st.update(init=True, u0=ub, F0=2 * psi / max(ub, 1e-300))
        d = st['d']
        if st['init'] and d < 1:
            st['umax'] = max(st['umax'], ub)
            dn = float(law.damage(torch.tensor([st['umax']]), torch.tensor([st['u0']]), torch.tensor([st['F0']]))[0])
            dn = 1. if dn >= 1 - 1e-12 else max(d, min(max(dn, 0.), 1.))
            st['edis'] += psi * (dn - d)
            st['d'] = dn
        F.append((1 - st['d']) * float(fe.norm()))
        E.append(st['edis'])
    return np.array(F), np.array(E)


def load(d, c):
    r = list(csv.reader(open(os.path.join(d, c, c + '_hist.csv'))))
    h, a = r[0], np.array(r[1:], float)
    col = lambda k: a[:, [i for i, x in enumerate(h) if x.endswith('|' + k)][0]]
    U = np.stack([col('CU1'), col('CU2'), col('CU3')], 1)
    F = np.sqrt(col('CTF1') ** 2 + col('CTF2') ** 2 + col('CTF3') ** 2)
    return a[:, 0], U, F, col('ALLDMD')


if __name__ == '__main__':
    d = sys.argv[1]
    rows = []
    for c, kw in LAWS.items():
        t, U, Fa, Ea = load(d, c)
        law = FastenerLaw(kn=K, ks=K, **kw)
        Fc, Ec = run_law(law, U)
        ip = np.argmax(Fa)
        fail_a = np.argmax(Fa[ip:] < 1e-6 * Fa.max()) + ip
        fail_c = np.argmax(Fc[ip:] < 1e-6 * Fc.max()) + ip
        un = np.linalg.norm(U, axis=1)
        print('%-7s peak F abq %.2f cp %.2f (%+.2f%%)  u_fail abq %.4f cp %.4f  ALLDMD abq %.2f cp %.2f (%+.2f%%)  '
              'max |dF|/F0 %.3f%%' % (c, Fa.max(), Fc.max(), 100 * (Fc.max() / Fa.max() - 1), un[fail_a], un[fail_c],
                                      Ea[-1], Ec[-1], 100 * (Ec[-1] / Ea[-1] - 1), 100 * np.abs(Fc - Fa).max() / Fa.max()))
        rows += [(c, t[i], U[i, 0], U[i, 2], Fa[i], Ea[i]) for i in range(len(t))]
    if len(sys.argv) > 2:
        with open(sys.argv[2], 'w') as f:
            f.write('case,time,u1,u3,F,ALLDMD\n')
            for r in rows:
                f.write('%s,%.6g,%.8g,%.8g,%.8g,%.8g\n' % r)
