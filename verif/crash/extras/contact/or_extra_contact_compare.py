"""TYPE11 and TYPE24 contact: crashproof against OpenRadioss, time history by time history.

Our decks (kg, m, s), each run with the OpenRadioss wrappers of notes/crash_solver_design.md and
rebuilt as a :class:`crashproof.explicit.model.CrashModel` with the interfaces of
:mod:`crashproof.explicit.contact_extra` (the builder of :mod:`crashproof.explicit.from_radioss`
does not map them):

- ``int11_cross``: /INTER/TYPE11 between two truss lines (/LINE/PART): a fixed line A along x
  (2 trusses) and a rigid line B along y (2 trusses in a /RBODY, master at the centre of mass)
  falling on it at (1, 0, -3) m/s, crossing inside an element of each line; all fields
  default (Istf 0 -> series stiffness ``E sqrt(A)``, Igap 0 -> constant default gap
  ``sqrt(A)``, viscous friction) except Fric 0.2. Soft trusses (E = 2.1 GPa) so that the
  penetration reaches a fifth of the gap (non-linear penalty).
- ``int11_edge``: /INTER/TYPE11 self-contact of the free edges (/LINE/EDGE) of two crossing
  shell plates: a fixed plate in y = 0 and a rigid plate in x = 0 falling on it at
  (2, 0, -3) m/s (the geometry of verif/crash/contact int25_edge), Igap 1 with Gap_min
  5 mm (gap ``t/2 + t/2``), Fric 0.25.
- ``int24_block``: /INTER/TYPE24 nodes-to-surface contact (grnd_IDs: the nodes of an elastic
  steel brick, one /BRICK of 0.2 m; surf_ID2: a fixed shell plate, one /SHELL, t = 10 mm): the
  brick falls at (1, 0, -2) m/s and slides with Fric 0.3; all other fields default. (The
  symmetric form, /SURF/PART/EXT of the brick as surf_ID1 and the plate as surf_ID2, and the
  self-contact of their union stop the latest-20260615 engine at the first cycle with
  "INFINITE DOMAIN DETECTED (I24BUCE)"; each surface alone runs.)
- ``int24_edge``: /INTER/TYPE24 self-contact with Iedge 1 of the two crossing plates of
  ``int11_edge`` (Fric 0.25): edge-to-edge contact only. The latest-20260615 engine finds no
  contact at all (the falling plate passes through the fixed one), whereas crashproof applies
  the edge-to-edge contact of TYPE25: this case documents the difference, it does not verify.

Results (2026-12-03, largest |OR - FX| / max|OR|): int11_cross node displacement 1.3e-3,
velocity 5e-3, KE 2e-4, normal / tangential impulse 2.7e-3 / 3.3e-3, elastic / friction
energy 7e-4 / 5.6e-3; int11_edge 4e-4, 3.4e-3, 8e-5, 1.7e-3 / 2.2e-3, 2.9e-4 / 3.6e-3 (with
the nodal rotary inertia of the shells, ``m A / 12``, in the rigid plate); int24_block 5e-4,
1.4e-3, 6e-4, 6e-4 / 7e-4, elastic 2.5e-4, total contact energy 4.3e-3; the TYPE24 friction
energy differs by 25 %: crashproof books the dissipation of the Coulomb return, OpenRadioss the
friction work.

Compared histories: displacement and velocity of a node of the moving body, kinetic energy,
the contact energies of the global time history and the /TH/INTER impulses (time integrals of
the normal and tangential interface forces), with the sign of each component taken from the
data (see verif/crash/contact/or_contact_compare.py).

Usage::

    ~/bin/pyfex verif/crash/extras/contact/or_extra_contact_compare.py [RUNDIR] [case ...]

Default RUNDIR: ~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/extras/contact. Writes
``compare_<case>.csv`` per case and prints, per history, the largest difference relative to the
largest OpenRadioss magnitude.
"""
import os
import shutil
import sys
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'contact'))
from or_contact_compare import (EDGE, PointMasses, compare, edge_nodes, f20, i10,  # noqa: E402
                                run_fex, run_or)
from crashproof.explicit.contact import Surface  # noqa: E402
from crashproof.explicit.contact_extra import (Lines, Type11, Type24,  # noqa: E402
                                             read_type11_card, read_type24_card)
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.rigid import RigidBody  # noqa: E402
from crashproof.radioss import read_starter  # noqa: E402

class MassesIr(PointMasses):
    """Lumped masses and rotary inertias at nodes, no forces, a fixed element time step"""

    def __init__(self, m, ir, dt_elem):
        super().__init__(m, dt_elem)
        self.ir = np.asarray(ir, float)

    def masses(self, scale):
        m, _ = super().masses(scale)
        return m, torch.as_tensor(self.ir, dtype=m.dtype)


HEAD = ['#RADIOSS STARTER', '/BEGIN', None, '      2024         0',
        '                  kg                   m                   s',
        '                  kg                   m                   s']


def _begin(name):
    h = list(HEAD)
    h[2] = name
    return h + ['/TITLE', name]


def type11_card(iid, ls, lm, fric=0., igap=0, gapmin=0., istf=0, iform=0):
    return [f'/INTER/TYPE11/{iid}', 'lines',
            i10(ls) + i10(lm) + i10(istf) + i10(0) + i10(igap) + ' ' * 10 + i10(0) + i10(0),
            f20(0.) * 4 + i10(iform) + i10(0),
            f20(0.) + f20(fric) + f20(gapmin) + f20(0.) + f20(0.),
            ' ' * 7 + '000' + ' ' * 20 + i10(0) + f20(0.) + f20(0.) + f20(0.),
            ' ' * 90 + i10(0)]


def type24_card(iid, s1, s2, fric=0., iedge=0, grnd=0):
    return [f'/INTER/TYPE24/{iid}', 'general',
            i10(s1) + i10(s2) + i10(0) + ' ' * 20 + i10(0) + ' ' * 10 + i10(0) + ' ' * 10 + i10(0),
            i10(grnd) + ' ' * 20 + i10(iedge) + f20(0.) * 3,
            f20(0.) * 2 + i10(0) * 2 + f20(0.) * 2,
            f20(0.) + f20(fric) + ' ' * 20 + f20(0.) * 2,
            ' ' * 7 + '000' + ' ' * 20 + i10(0) + f20(0.) + ' ' * 20 + f20(0.),
            i10(0) * 2 + f20(0.) + ' ' * 10 + i10(0) + f20(0.) + ' ' * 10 + i10(0)]


def _engine(path, name, T, dtsca, nth=300):
    E = ['/RUN/' + name + '/1', f20(T), '/TFILE/4', f20(T / nth), '/DT', f20(dtsca) + f20(0.),
         '/PRINT/-1000', '/ANIM/DT', f20(T) + f20(T), '/END']
    with open(os.path.join(path, f'{name}_0001.rad'), 'w') as f:
        f.write('\n'.join(E) + '\n')


def _write(path, name, L):
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, f'{name}_0000.rad'), 'w') as f:
        f.write('\n'.join(L + ['/END']) + '\n')


def _card_from_deck(path, name, kw, reader):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        d = read_starter(os.path.join(path, f'{name}_0000.rad'))
    blk = [u for u in d.unknown if u['keyword'].strip().upper().startswith(kw)]
    return reader(blk[0]['lines']), d


# ------------------------------------------------------------------------------------------------
# int11_cross: truss lines
# ------------------------------------------------------------------------------------------------
CROSS = dict(rho=7850., E=2.1e9, nu=0.3, A=1e-4, h=0.013, v0=(1., 0., -3.), T=4e-3, dtsca=0.005,
             fric=0.2)


def cross_nodes():
    h = CROSS['h']
    return np.array([[-1., 0, 0], [0.4, 0, 0], [1, 0, 0],
                     [0.3, -1, h], [0.3, 0.35, h], [0.3, 1, h], [0.3, 0., h]])


def write_cross_deck(path, name):
    p = CROSS
    X = cross_nodes()
    L = _begin(name) + ['/NODE'] + [i10(i + 1) + ''.join(f20(c) for c in x) for i, x in enumerate(X)]
    L += ['/MAT/LAW1/1', 'soft', f20(p['rho']), f20(p['E']) + f20(p['nu']),
          '/PROP/TRUSS/1', 'truss', f20(p['A']) + f20(0.)]
    for k in (1, 2):
        L += [f'/PART/{k}', f'line {k}', i10(1) + i10(1) + i10(0)]
    L += ['/TRUSS/1', i10(1) + i10(1) + i10(2), i10(2) + i10(2) + i10(3),
          '/TRUSS/2', i10(3) + i10(4) + i10(5), i10(4) + i10(5) + i10(6)]
    L += ['/GRNOD/NODE/1', 'fixed', i10(1) + i10(2) + i10(3),
          '/BCS/1', 'fixed', '   111 111         0' + i10(1),
          '/GRNOD/NODE/2', 'slaves', i10(4) + i10(5) + i10(6),
          '/GRNOD/NODE/3', 'moving', i10(4) + i10(5) + i10(6) + i10(7),
          '/RBODY/1', 'line B', i10(7) + i10(0) + i10(0) + i10(0) + f20(0.) + i10(2) + i10(0)
          + i10(1) + i10(0), f20(0.) * 3, f20(0.) * 3, i10(0) + i10(0),
          '/INIVEL/TRA/1', 'v0', ''.join(f20(c) for c in p['v0']) + i10(3) + i10(0), f20(0.) + i10(0),
          '/LINE/PART/1', 'line A', i10(1), '/LINE/PART/2', 'line B', i10(2)]
    L += type11_card(1, 2, 1, fric=p['fric'])
    L += ['/TH/INTER/1', 'interface', 'DEF       ', i10(1),
          '/TH/NODE/2', 'master', 'DEF       ', i10(7) + i10(0),
          '/TH/RBODY/3', 'rbody', 'DEF       ', i10(1)]
    _write(path, name, L)
    _engine(path, name, p['T'], p['dtsca'])


def cross_model(path, name, dt):
    p = CROSS
    X = cross_nodes()
    conn = np.array([[0, 1], [1, 2], [3, 4], [4, 5]])
    Lc = np.linalg.norm(X[conn[:, 1]] - X[conn[:, 0]], axis=1)
    m = np.zeros(len(X))
    np.add.at(m, conn[:, 0], 0.5 * p['rho'] * p['A'] * Lc)
    np.add.at(m, conn[:, 1], 0.5 * p['rho'] * p['A'] * Lc)
    la = Lines.from_beams(conn[:2], p['A'], p['E'], kind='truss')
    lb = Lines.from_beams(conn[2:], p['A'], p['E'], kind='truss')
    card, _ = _card_from_deck(path, name, '/INTER/TYPE11', read_type11_card)
    ct = Type11.from_card(card, lb, la)          # line_IDs = 2 (B), line_IDm = 1 (A)
    rb = RigidBody(6, [3, 4, 5], ispher=0, icog=1)
    v = np.zeros((7, 3))
    v[3:] = p['v0']
    model = CrashModel(X0=X, blocks=[PointMasses(m, dt / 0.9)], rigid=[rb], contacts=[ct], v0=v,
                       prescribed=[Prescribed(np.arange(3), (0, 1, 2))], T=p['T'])
    return model, ct, 6


# ------------------------------------------------------------------------------------------------
# crossing plates (shell edges): TYPE11 on /LINE/EDGE, TYPE24 Iedge 1
# ------------------------------------------------------------------------------------------------
T_PLATES = 12e-3       # long enough for the TYPE24 edge contact, which starts late


def write_plates_deck(path, name, kind):
    p = EDGE
    X = edge_nodes()
    L = _begin(name) + ['/NODE'] + [i10(i + 1) + ''.join(f20(c) for c in x) for i, x in enumerate(X)]
    L += ['/MAT/LAW1/1', 'steel', f20(p['rho']), f20(p['E']) + f20(p['nu'])]
    L += ['/PROP/SHELL/1', 'shell', i10(24) + i10(4) + i10(0) + i10(0) + i10(0) + ' ' * 10 + f20(0.),
          f20(0.) * 5, i10(5) + ' ' * 10 + f20(p['t']) + f20(0.) + ' ' * 10 + i10(1) + i10(1) + i10(0)]
    for k in (1, 2):
        L += [f'/PART/{k}', f'plate {k}', i10(1) + i10(1) + i10(0)]
    L += ['/SHELL/1', i10(1) + i10(1) + i10(2) + i10(3) + i10(4),
          '/SHELL/2', i10(2) + i10(5) + i10(6) + i10(7) + i10(8)]
    L += ['/GRNOD/NODE/1', 'fixed', i10(1) + i10(2) + i10(3) + i10(4),
          '/BCS/1', 'fixed', '   111 111         0' + i10(1),
          '/GRNOD/NODE/2', 'slaves', i10(5) + i10(6) + i10(7) + i10(8),
          '/GRNOD/NODE/3', 'moving', i10(5) + i10(6) + i10(7) + i10(8) + i10(9),
          '/RBODY/1', 'plate B', i10(9) + i10(0) + i10(0) + i10(0) + f20(0.) + i10(2) + i10(0)
          + i10(1) + i10(0), f20(0.) * 3, f20(0.) * 3, i10(0) + i10(0),
          '/INIVEL/TRA/1', 'v0', ''.join(f20(c) for c in p['v0']) + i10(3) + i10(0), f20(0.) + i10(0),
          '/SURF/PART/10', 'both plates', i10(1) + i10(2)]
    if kind == 'int11':
        L += ['/LINE/EDGE/1', 'free edges', i10(10)]
        L += type11_card(1, 1, 1, fric=0.25, igap=1, gapmin=0.005)
    else:
        L += type24_card(1, 10, 0, fric=0.25, iedge=1)
    L += ['/TH/INTER/1', 'interface', 'DEF       ', i10(1),
          '/TH/NODE/2', 'master', 'DEF       ', i10(9) + i10(0),
          '/TH/RBODY/3', 'rbody', 'DEF       ', i10(1)]
    _write(path, name, L)
    _engine(path, name, T_PLATES, p['dtsca'])


def plates_model(path, name, kind, dt):
    p = EDGE
    X = edge_nodes()
    mn = p['rho'] * p['t'] * 2.0 / 4
    m = np.r_[mn * np.ones(8), 0.]
    # nodal rotary inertia of the 4-node shells, m_node A / 12 (read from the rigid-body
    # inertia of the OpenRadioss starter listing); it enters the inertia of the rigid plate
    ir = np.r_[mn * 2.0 / 12 * np.ones(8), 0.]
    segs = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    if kind == 'int11':
        card, _ = _card_from_deck(path, name, '/INTER/TYPE11', read_type11_card)
        lines = Lines.from_shell_edges(segs, p['t'], p['E'], free_only=True)
        ct = Type11.from_card(card, lines, lines)
    else:
        card, _ = _card_from_deck(path, name, '/INTER/TYPE24', read_type24_card)
        both = Surface(segs, thick=p['t'], kseg=p['E'] * p['t'])
        ct = Type24.from_card(card, both, None)
    rb = RigidBody(8, [4, 5, 6, 7], ispher=0, icog=1)
    v = np.zeros((9, 3))
    v[4:] = p['v0']
    model = CrashModel(X0=X, blocks=[MassesIr(m, ir, dt / 0.9)], rigid=[rb], contacts=[ct], v0=v,
                       prescribed=[Prescribed(np.arange(4), (0, 1, 2))], T=T_PLATES)
    return model, ct, 8


# ------------------------------------------------------------------------------------------------
# int24_block: elastic brick on a fixed shell plate
# ------------------------------------------------------------------------------------------------
BLOCK = dict(rho=7850., E=2.1e11, nu=0.3, t=0.01, a=0.2, z0=0.008, v0=(1., 0., -2.), T=4e-3,
             fric=0.3)


def block_nodes():
    a, z0 = BLOCK['a'], BLOCK['z0']
    plate = [[-1., -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]
    c = [[-a / 2, -a / 2], [a / 2, -a / 2], [a / 2, a / 2], [-a / 2, a / 2]]
    brick = [[x, y, z0] for x, y in c] + [[x, y, z0 + a] for x, y in c]
    return np.array(plate + brick)


def write_block_deck(path, name):
    p = BLOCK
    X = block_nodes()
    L = _begin(name) + ['/NODE'] + [i10(i + 1) + ''.join(f20(c) for c in x) for i, x in enumerate(X)]
    L += ['/MAT/LAW1/1', 'steel', f20(p['rho']), f20(p['E']) + f20(p['nu'])]
    L += ['/PROP/SHELL/1', 'shell', i10(24) + i10(4) + i10(0) + i10(0) + i10(0) + ' ' * 10 + f20(0.),
          f20(0.) * 5, i10(5) + ' ' * 10 + f20(p['t']) + f20(0.) + ' ' * 10 + i10(1) + i10(1) + i10(0),
          '/PROP/SOLID/2', 'brick', i10(24) + i10(0) * 4, f20(0.) * 5]
    L += ['/PART/1', 'plate', i10(1) + i10(1) + i10(0), '/PART/2', 'brick', i10(2) + i10(1) + i10(0)]
    L += ['/SHELL/1', i10(1) + i10(1) + i10(2) + i10(3) + i10(4),
          '/BRICK/2', i10(2) + ''.join(i10(k) for k in range(5, 13))]
    L += ['/GRNOD/NODE/1', 'fixed', i10(1) + i10(2) + i10(3) + i10(4),
          '/BCS/1', 'fixed', '   111 111         0' + i10(1),
          '/GRNOD/PART/2', 'brick', i10(2),
          '/INIVEL/TRA/1', 'v0', ''.join(f20(c) for c in p['v0']) + i10(2) + i10(0), f20(0.) + i10(0),
          '/SURF/PART/EXT/1', 'brick', i10(2), '/SURF/PART/2', 'plate', i10(1)]
    L += type24_card(1, 0, 2, fric=p['fric'], grnd=2)
    L += ['/TH/INTER/1', 'interface', 'DEF       ', i10(1),
          '/TH/NODE/2', 'corner', 'DEF       ', i10(5) + i10(0)]
    _write(path, name, L)
    _engine(path, name, p['T'], 0.1)


def block_model(path, name):
    from crashproof.explicit.from_radioss import model_from_radioss
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model = model_from_radioss(os.path.join(path, f'{name}_0000.rad'),
                                   os.path.join(path, f'{name}_0001.rad'), strict=False)
    p = BLOCK
    card, _ = _card_from_deck(path, name, '/INTER/TYPE24', read_type24_card)
    plate = Surface(np.array([[0, 1, 2, 3]]), thick=p['t'], kseg=p['E'] * p['t'])
    # nodes-to-surface: the brick nodes (grnd_IDs, zero gap) against the plate
    ct = Type24.from_card(card, None, plate, nodes=np.arange(4, 12))
    model.contacts = list(model.contacts) + [ct]
    return model, ct, 4


# ------------------------------------------------------------------------------------------------
def main():
    args = sys.argv[1:]
    root = args[0] if args and not args[0].startswith('int') else \
        os.path.expanduser('~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/extras/contact')
    cases = [a for a in args if a.startswith('int')] or \
        ['int11_cross', 'int11_edge', 'int24_block', 'int24_edge']
    for case in cases:
        path = os.path.join(root, case)
        if os.path.isdir(path):
            shutil.rmtree(path)
        name = case.upper().replace('_', '')
        if case == 'int11_cross':
            write_cross_deck(path, name)
        elif case in ('int11_edge', 'int24_edge'):
            write_plates_deck(path, name, case[:5])
        else:
            write_block_deck(path, name)
        head, data = run_or(path, name)
        dt = float(data[1, head.index('TIME STEP')])
        if case == 'int11_cross':
            model, ct, node = cross_model(path, name, dt)
            label = 'master'
        elif case in ('int11_edge', 'int24_edge'):
            model, ct, node = plates_model(path, name, case[:5], dt)
            label = 'master'
        else:
            model, ct, node = block_model(path, name)
            label = 'corner'
        s, rec = run_fex(model, ct, node)
        print(f'{case}: OpenRadioss dt {dt:.4e} s, crashproof increments {s.inc}')
        # edge-to-edge forces of TYPE24 (as TYPE25) are booked half in /TH/INTER and the contact
        # energies; TYPE11 books them in full
        compare(case, head, data, rec, path, label, scale_if=0.5 if case == 'int24_edge' else 1.)


if __name__ == '__main__':
    main()
