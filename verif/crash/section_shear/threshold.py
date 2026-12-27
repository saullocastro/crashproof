r"""Ratio of the transverse shear stiffness with 5/6 to that of the section, for common sections. Usage: python threshold.py"""
import itertools
import numpy as np
from crashproof.explicit.composite import LayeredSection, OrthotropicPlaneStress, Ply
from crashproof.explicit.section_shear import stiffness_ratio

M = {'carbon/epoxy UD': (135e3, 9e3, .3, 5e3, 3.3e3), 'carbon/epoxy IM7': (165e3, 9e3, .34, 5.6e3, 2.8e3), 'glass/epoxy UD': (45e3, 12e3, .28, 5.5e3, 4e3),
     'aramid/epoxy UD': (76e3, 5.5e3, .34, 2.3e3, 1.8e3), 'carbon HM': (290e3, 6e3, .3, 4.8e3, 2.4e3), 'carbon fabric': (60e3, 60e3, .05, 4.5e3, 3e3)}
ang = (0., 90., 45., -45.)
for name, (E1, E2, nu, G, G23) in M.items():
    m = OrthotropicPlaneStress(E1, E2, nu, G, 1.6e-9, G13=G, G23=G23)
    r = []
    for n in (1, 2, 3, 4):
        for a in itertools.product(ang, repeat=n):
            for lay in {a, a + a[::-1], a + a[:-1][::-1]}:
                r.append((stiffness_ratio(LayeredSection([Ply(1., x, m) for x in lay]), 5. / 6.), lay))
    hi, lo = max(r, key=lambda x: x[0][1]), min(r, key=lambda x: x[0][0])
    q = np.array([x[0][1] for x in r])
    sym = max((x for x in r if x[1] == x[1][::-1] and len(x[1]) >= 5), key=lambda x: x[0][1])
    print('%-18s %d layups: largest %.3f %s, 99 %% %.3f; symmetric with 5 plies or more %.3f %s; smallest %.3f' % (name, len(r), hi[0][1], hi[1], np.quantile(q, .99), sym[0][1], sym[1], lo[0][0]))
al = lambda E: OrthotropicPlaneStress(E, E, .3, E / 2.6, 1e-9)
for tf, tc, Ec in ((1., 18., 70.), (1., 18., 700.), (1., 18., 7e3), (1., 3., 7e3), (1., 1., 35e3)):
    print('sandwich', tf, tc, Ec, stiffness_ratio(LayeredSection([Ply(tf, 0., al(70e3)), Ply(tc, 0., al(Ec)), Ply(tf, 0., al(70e3))]), 5. / 6.))
c = OrthotropicPlaneStress(120e3, 9e3, .3, 5e3, 1.6e-9, G13=5e3, G23=3.3e3); gl = OrthotropicPlaneStress(55e3, 10e3, .3, 5.5e3, 2e-9, G13=5.5e3, G23=4e3)
for hyb in ([(.4, 0., al(72e3)), (.125, 0., gl), (.125, 90., gl), (.4, 0., al(72e3))], [(.4, 0., al(72e3)), (.125, 0., gl), (.125, 90., gl), (.4, 0., al(72e3)), (.125, 90., gl), (.125, 0., gl), (.4, 0., al(72e3))],
            [(.2, 0., al(210e3)), (1., 0., al(3e3)), (.2, 0., al(210e3))]):
    print('metal laminate', [round(x[0], 3) for x in hyb], stiffness_ratio(LayeredSection([Ply(*x) for x in hyb]), 5. / 6.))
