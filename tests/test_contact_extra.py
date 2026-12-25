"""TYPE11 (edge-to-edge) and TYPE24 (general) penalty contact of
:mod:`crashproof.explicit.contact_extra` against closed forms.

TYPE11 (no damping unless stated):

- two crossing lines pressed together at rest: the normal force is ``(K/2) p / s`` with the
  series stiffness ``K`` of the two lines, ``s = (0.9 g - p) / (0.9 g)``, along the common
  normal, split equally between the nodes of each line (crossing at mid-length);
- a line dropped on a fixed crossing line rebounds with the impact speed, conserves
  ``ALLKE + ALLCT`` and reaches the largest penetration of
  ``M v0^2 / 2 = (K/2) g'^2 (s - 1 - ln s)``;
- the self-contact of one line set gives the same force as two sets (each pair once);
- the default minimum gap and the card reader.

TYPE24:

- a mass resting on a fixed shell plate under its weight (damped) settles at the
  penetration ``W / k`` below the gap ``t/2``, ``k = Stfac E t / 2``;
- a mass dropped on the plate without damping rebounds with the impact speed and conserves
  ``ALLKE + ALLCT``;
- Coulomb friction: a mass pressed on the plate by ``N`` and pulled by ``T`` sticks for
  ``T < mu N`` and slides with the acceleration ``(T - mu N) / m`` for ``T > mu N``;
- a node driven deeper than half the size of a solid face stays in contact with it and is
  pushed back (TYPE24 contact history), where TYPE25 loses it;
- edge-to-edge contact of two crossing shell plates (Iedge), and the card reader.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.contact import Surface, Type25  # noqa: E402
from crashproof.explicit.contact_extra import (Lines, Type11, Type24,  # noqa: E402
                                             read_line_block, read_type11_card,
                                             read_type24_card)
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

DT = torch.float64


class Masses:
    """Lumped masses without stiffness (test block)"""

    def __init__(self, m, dt_elem):
        self.m = np.asarray(m, float)
        self.dt_elem = dt_elem

    def setup(self, s):
        self.eint = torch.zeros(1, dtype=DT)

    def masses(self, scale):
        m = torch.as_tensor(self.m, dtype=DT)
        return m, torch.zeros_like(m)

    def stable_dt(self):
        return torch.full((1,), self.dt_elem, dtype=DT)

    def forces(self, s, dt):
        pass


def _run(model, ct, every=1):
    s = CrashSolver(model)
    hist = []
    while s.t < model.T * (1 - 1e-12):
        s.step()
        h = ct.history()
        hist.append((s.t, h['npairs'], s.E['ALLKE'], s.E['ALLCT'], s.u.clone(), s.v.clone(),
                     h['fnz'], h['ftx']))
    return s, hist


# ------------------------------------------------------------------------------------------------
# TYPE11
# ------------------------------------------------------------------------------------------------
E, A = 2e5, 1e-2            # line modulus and section (sqrt(A) = 0.1)


def _cross(zb, L=1.):
    """Fixed line A along x at z = 0, line B along y at height zb, crossing at mid-length"""
    return np.array([[-L, 0., 0.], [L, 0., 0.], [0., -L, zb], [0., L, zb]])


def _lines():
    la = Lines.from_beams([[0, 1]], A, E)
    lb = Lines.from_beams([[2, 3]], A, E)
    return la, lb


def test_type11_static_force_closed_form():
    r"""TYPE11 force, nodal split and energy of two crossing lines against the closed form.

    With the penetration p = 0.02, ``g' = 0.9 g`` and ``s = (g' - p)/g'``, the normal force is
    ``(K/2) p / s`` and the energy ``(K/2) g'^2 (s - 1 - ln s)``, where ``K`` is the series
    stiffness of the two lines. The force is split equally between the nodes of a line (crossing
    at mid-length). Tolerance 1e-6 after one increment of 1e-6; lateral forces below 1e-9 of the
    force."""
    gap = 0.1                    # default: mean of the two sides' min(l/2, sqrt(A)) = 0.1
    p = 0.02
    X = _cross(gap - p)
    la, lb = _lines()
    ct = Type11(lb, la, vis_s=0.)
    m = np.array([1., 1., 1e6, 1e6])
    model = CrashModel(X0=X, blocks=[Masses(m, 1e-6)], contacts=[ct],
                       prescribed=[Prescribed(np.array([0, 1]), (0, 1, 2))], T=1e-6)
    s = CrashSolver(model)
    s.step()
    assert ct.gap_min == pytest.approx(gap)
    k = E * math.sqrt(A)
    K = k * k / (k + k)
    g9 = 0.9 * gap
    sr = (g9 - p) / g9
    F = 0.5 * K * p / sr
    h = ct.history()
    assert h['npairs'] == 1
    assert h['fnz'] == pytest.approx(F, rel=1e-6)
    # equal split on the two nodes of each line, opposite on the fixed line
    assert s.fcont[2, 2].item() == pytest.approx(F / 2, rel=1e-6)
    assert s.fcont[3, 2].item() == pytest.approx(F / 2, rel=1e-6)
    assert s.fcont[0, 2].item() == pytest.approx(-F / 2, rel=1e-6)
    assert abs(s.fcont[:, :2]).max() < 1e-9 * F
    assert h['eelastic'] == pytest.approx(0.5 * K * g9 ** 2 * (sr - 1 - math.log(sr)), rel=1e-6)


def test_type11_drop_rebound_energy():
    r"""A line dropped on a fixed crossing line rebounds elastically (TYPE11 without damping).

    The rebound speed equals the impact speed and ``ALLKE + ALLCT`` stays constant, both to 2e-3.
    The closed-form contact energy at the largest penetration equals the initial kinetic energy to
    1 % (the penetration is the largest sampled one). The increment is 0.004 of the inverse
    frequency of the initial contact stiffness."""
    v0, mb = 1.0, 0.5            # mass per node of line B
    la, lb = _lines()
    ct = Type11(lb, la, vis_s=0.)
    X = _cross(0.1 + 0.01)
    k = E * math.sqrt(A)
    K = 0.5 * k
    M = 2 * mb
    om = math.sqrt(0.5 * K / M)
    dt = 0.004 / om
    v = np.zeros((4, 3))
    v[2:, 2] = -v0
    T = (0.01 / v0) + 2.5 * math.pi / om
    model = CrashModel(X0=X, blocks=[Masses([1., 1., mb, mb], dt / 0.9)], contacts=[ct], v0=v,
                       prescribed=[Prescribed(np.array([0, 1]), (0, 1, 2))], T=T)
    s, hist = _run(model, ct)
    on = [i for i, h in enumerate(hist) if h[1] > 0]
    assert on and on[-1] < len(hist) - 1
    vz = hist[-1][5][2:, 2]
    assert torch.allclose(vz, torch.full_like(vz, v0), rtol=2e-3)
    e0 = 0.5 * M * v0 ** 2
    err = max(abs(h[2] + h[3] - e0) for h in hist)
    assert err < 2e-3 * e0
    # largest penetration from the energy balance
    g9 = 0.09
    pmax = 0.1 - min(float(0.1 + 0.01 + h[4][2, 2]) for h in hist)
    srm = (g9 - pmax) / g9
    assert 0.5 * K * g9 ** 2 * (srm - 1 - math.log(srm)) == pytest.approx(e0, rel=1e-2)


def test_type11_self_contact_same_force():
    r"""Self-contact of one line set against the same two lines given as two sets (TYPE11): one pair
    and the same nodal contact forces to 1e-12, so the pair is not counted twice."""
    X = _cross(0.08)
    both = Lines.from_beams([[0, 1], [2, 3]], A, E)
    ct = Type11(both, vis_s=0.)
    model = CrashModel(X0=X, blocks=[Masses([1., 1., 1e6, 1e6], 1e-6)], contacts=[ct],
                       prescribed=[Prescribed(np.array([0, 1]), (0, 1, 2))], T=1e-6)
    s = CrashSolver(model)
    s.step()
    la, lb = _lines()
    ct2 = Type11(lb, la, vis_s=0.)
    model2 = CrashModel(X0=X, blocks=[Masses([1., 1., 1e6, 1e6], 1e-6)], contacts=[ct2],
                        prescribed=[Prescribed(np.array([0, 1]), (0, 1, 2))], T=1e-6)
    s2 = CrashSolver(model2)
    s2.step()
    assert ct.history()['npairs'] == 1
    assert torch.allclose(s.fcont, s2.fcont, rtol=1e-12, atol=0)


def test_type11_default_gaps_and_card():
    r"""TYPE11 default gaps and card reading, against values worked out by hand.

    Default gap: a tenth of the shortest edge for shell edges; for beams the mean
    (``default_gap(0)``) or the smallest (``default_gap(1)``) ``sqrt(A)``. The reader returns
    the fields of a written card, ``from_card`` applies the defaults to blank fields and accepts
    a dictionary, an unsupported ``Ithe`` raises ``NotImplementedError``, and a ``/LINE/SEG``
    block gives its segments."""
    X0 = torch.as_tensor(_cross(1.), dtype=DT)
    shell = Lines.from_shell_edges([[0, 1, 2, 3]], 0.01, 1.)
    shell.setup(X0)
    assert len(shell.edges) == 4
    assert shell.default_gap(0) == pytest.approx(0.1 * float(shell.length.min()))
    beams = Lines.from_beams([[0, 1], [2, 3]], [0.01, 0.04], 1.)
    beams.setup(X0)
    assert beams.default_gap(0) == pytest.approx(0.15)      # mean of sqrt(A)
    assert beams.default_gap(1) == pytest.approx(0.1)       # min of sqrt(A)
    data = ['crossing lines',
            '         1         2         0         0      1000                   0         0',
            '                   0                   0                   0                   0'
            '         2         0',
            '                   2                 0.3               0.005                   0'
            '                   0',
            '       000                             0                   0                   0'
            '                   0', '']
    c = read_type11_card(data)
    assert (c['line_IDs'], c['line_IDm'], c['Igap'], c['Iform']) == (1, 2, 1000, 2)
    assert (c['Stfac'], c['Fric'], c['Gap_min']) == (2., 0.3, 0.005)
    ct = Type11.from_card(c, beams)
    assert (ct.istf, ct.igap, ct.iform, ct.stfac, ct.fric, ct.vis_s) == (5, 0, 2, 2., 0.3, 0.05)
    # a hand-written card: the names of the guide in any case; an unknown name is refused
    ct = Type11.from_card({'STFAC': 3., 'Fric': 0.1, 'Istf': 4}, beams)
    assert (ct.stfac, ct.fric, ct.istf) == (3., 0.1, 4)
    with pytest.raises(ValueError, match='unknown card field'):
        Type11.from_card({'Stfak': 3.}, beams)
    with pytest.raises(NotImplementedError):
        Type11.from_card({'Ithe': 1}, beams)
    ln = read_line_block('/LINE/SEG/7', ['t', '         1        10        11'])
    assert ln['type'] == 'SEG' and ln['segments'].tolist() == [[1, 10, 11]]


# ------------------------------------------------------------------------------------------------
# TYPE24
# ------------------------------------------------------------------------------------------------
Ep, tp = 1e5, 0.2            # plate modulus and thickness: k = E t / 2 = 1e4


def _plate_node(z, thick=tp):
    X = np.array([[-5., -5, 0], [5, -5, 0], [5, 5, 0], [-5, 5, 0], [0.3, 0.2, z]])
    plate = Surface(np.array([[0, 1, 2, 3]]), thick=thick, kseg=Ep * thick)
    return X, plate


def test_type24_static_penetration_weight():
    r"""A mass resting on a fixed shell plate settles at the penetration ``W / k`` (TYPE24, damped).

    ``k = E t / 2`` for the plate alone. After 40 inverse frequencies the penetration and the normal
    force ``W`` agree with the closed form to 1e-3."""
    m, gacc = 2.0, 9.81
    X, plate = _plate_node(0.5 * tp)
    ct = Type24(None, plate, nodes=[4], vis_s=0.7)
    k = 0.5 * Ep * tp
    om = math.sqrt(k / m)
    W = m * gacc
    model = CrashModel(X0=X, blocks=[Masses([1, 1, 1, 1, m], 0.02 / om / 0.9)], contacts=[ct],
                       loads=[Load(np.array([4]), 2, -W)],
                       prescribed=[Prescribed(np.arange(4), (0, 1, 2))], T=40. / om)
    s = CrashSolver(model)
    s.run()
    assert -s.u[4, 2].item() == pytest.approx(W / k, rel=1e-3)
    assert ct.history()['fnz'] == pytest.approx(W, rel=1e-3)


def test_type24_rebound_energy():
    r"""A mass dropped on a fixed plate rebounds as on a linear spring (TYPE24 without damping).

    Against closed forms: contact time ``pi sqrt(m/k)`` to 1 %, rebound speed equal to the impact
    speed to 1e-3, and ``ALLKE + ALLCT`` constant to 1e-3 of the initial kinetic energy."""
    m, v0 = 1.0, 2.0
    X, plate = _plate_node(0.5 * tp + 0.01)
    ct = Type24(None, plate, nodes=[4], vis_s=0.)
    k = 0.5 * Ep * tp
    om = math.sqrt(k / m)
    v = np.zeros((5, 3))
    v[4, 2] = -v0
    model = CrashModel(X0=X, blocks=[Masses([1, 1, 1, 1, m], 0.005 / om / 0.9)], contacts=[ct],
                       v0=v, prescribed=[Prescribed(np.arange(4), (0, 1, 2))],
                       T=0.01 / v0 + 1.5 * math.pi / om)
    s, hist = _run(model, ct)
    on = [i for i, h in enumerate(hist) if h[1] > 0]
    t_on = hist[on[-1]][0] - hist[on[0]][0]
    assert t_on == pytest.approx(math.pi / om, rel=1e-2)
    assert s.v[4, 2].item() == pytest.approx(v0, rel=1e-3)
    e0 = 0.5 * m * v0 ** 2
    assert max(abs(h[2] + h[3] - e0) for h in hist) < 1e-3 * e0


@pytest.mark.parametrize('ratio', [0.5, 1.5])
def test_type24_friction_stick_slip(ratio):
    r"""Coulomb friction of TYPE24: a mass pressed by N and pulled by T sticks or slides.

    For T = 0.5 mu N the node is an undamped oscillator on the tangential stiffness `K = E t`: after the
    linear ramp of duration `t_r` the force oscillates about T with the relative amplitude
    `|\sin(\omega t_r / 2)| / (\omega t_r / 2) = 0.1085`, `\omega = \sqrt{K / m}`. The largest force and displacement
    follow it to 1e-3 (`(\omega dt)^2 = 8e-4`), and no friction energy is dissipated. For T = 1.5 mu N the
    acceleration is ``(T - mu N) / m`` and the friction force ``mu N``, both to 1e-3 (the normal force still
    oscillates by the damped rest of its settling)."""
    m, N, mu = 1.0, 50.0, 0.3
    T = ratio * mu * N
    X, plate = _plate_node(0.5 * tp)            # touching; N then T applied after settling
    ct = Type24(None, plate, nodes=[4], fric=mu, vis_s=0.5)
    k = 0.5 * Ep * tp
    om = math.sqrt(k / m)
    Tend = 0.3
    ramp = Amplitude('table', t=np.array([0., 0.1, 0.15, 1.]), f=np.array([0., 0., 1., 1.]))
    model = CrashModel(X0=X, blocks=[Masses([1, 1, 1, 1, m], 0.02 / om / 0.9)], contacts=[ct],
                       loads=[Load(np.array([4]), 2, -N), Load(np.array([4]), 0, T, ramp)],
                       prescribed=[Prescribed(np.arange(4), (0, 1, 2))], T=Tend)
    s, hist = _run(model, ct)
    if ratio < 1:
        # stick: undamped oscillation about T on the elastic tangential stiffness K
        K = Ep * tp
        x = 0.5 * math.sqrt(K / m) * 0.05
        amp = abs(math.sin(x)) / x
        f = np.array([-h[7] for h in hist if h[0] > 0.15])
        assert abs(f / T - 1.).max() == pytest.approx(amp, abs=1e-3)
        assert max(abs(h[4][4, 0].item()) for h in hist) == pytest.approx(T / K * (1. + amp), rel=1e-3)
        assert max(abs(h[7]) for h in hist) < mu * N
        assert ct.efric == pytest.approx(0., abs=1e-12)
    else:
        # slip: constant acceleration (T - mu N) / m once the pull is constant
        i0 = next(i for i, h in enumerate(hist) if h[0] >= 0.2)
        t0, v0 = hist[i0][0], hist[i0][5][4, 0].item()
        t1, v1 = hist[-1][0], hist[-1][5][4, 0].item()
        assert (v1 - v0) / (t1 - t0) == pytest.approx((T - mu * N) / m, rel=1e-3)
        assert abs(hist[-1][7]) == pytest.approx(mu * N, rel=1e-3)
        assert ct.efric > 0


def test_type24_solid_face_contact_history():
    r"""A node driven deeper than half the size of a solid face stays in contact (TYPE24 history).

    The largest penetration ``v0 sqrt(m/k) = 1`` (linear spring, to `(\omega dt)^2 = 4e-6`) exceeds the depth limit 0.5
    of new contacts on the unit face, and the node still rebounds with the impact speed (same limit).
    With the penetration rule of TYPE25, which has no such history, the node is lost and keeps
    moving down."""
    # one solid face (thick 0, size 1: new contacts within 0.5 behind it); a heavy node arrives
    # fast and penetrates deeper than 0.5 before it is stopped
    m, v0 = 1.0, 10.0
    X = np.array([[-0.5, -0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0], [-0.5, 0.5, 0],
                  [0.1, 0.05, 0.01]])
    k = 100.
    face = Surface(np.array([[0, 1, 2, 3]]), thick=0., kseg=2 * k)
    om = math.sqrt(k / m)
    pmax = v0 / om                     # 1.0 > 0.5
    v = np.zeros((5, 3))
    v[4, 2] = -v0
    ct = Type24(None, face, nodes=[4], vis_s=0.)
    model = CrashModel(X0=X, blocks=[Masses([1, 1, 1, 1, m], 0.002 / om / 0.9)],
                       contacts=[ct], v0=v, prescribed=[Prescribed(np.arange(4), (0, 1, 2))],
                       T=1.2 * math.pi / om)
    s, hist = _run(model, ct)
    zmin = min(float(h[4][4, 2]) for h in hist) + 0.01
    assert zmin == pytest.approx(-pmax, rel=4e-6)             # (om dt)^2, om dt = 0.002
    assert s.v[4, 2].item() == pytest.approx(v0, rel=4e-6)
    # without the history (penetration depth limit only) the node is lost: TYPE25 rule
    ct25 = Type24(None, face, nodes=[4], vis_s=0.)
    ct25._penetration = lambda p, g: Type25._penetration(ct25, p, g)
    model = CrashModel(X0=X, blocks=[Masses([1, 1, 1, 1, m], 0.002 / om / 0.9)],
                       contacts=[ct25], v0=v, prescribed=[Prescribed(np.arange(4), (0, 1, 2))],
                       T=1.2 * math.pi / om)
    s25, _ = _run(model, ct25)
    assert s25.v[4, 2].item() < 0


def test_type24_edge_to_edge_crossing_plates():
    r"""Edge-to-edge contact (``Iedge`` 1) of two crossing shell plates of one self-contact surface.

    The upper plate moves down onto the top edge of the fixed one. Contact starts at the
    distance t/2 (square gap at the free edge of the main plate), to the travel of two
    increments, and the plate rebounds with the impact speed to `(\omega dt)^2 = 2.5e-5` (no damping)."""
    # fixed plate in y = 0 (top edge along x at z = 0), plate in x = 0 above it (bottom edge
    # along y at z = h), both as one surface (self-contact) with Iedge 1, the upper plate as
    # four masses moving down together
    t, h, v0 = 0.02, 0.1, 1.0
    X = np.array([[-1., 0, -1], [1, 0, -1], [1, 0, 0], [-1, 0, 0],
                  [0., -1, h], [0, 1, h], [0, 1, h + 1], [0, -1, h + 1]])
    both = Surface(np.array([[0, 1, 2, 3], [4, 5, 6, 7]]), thick=t, kseg=1e7 * t)
    ct = Type24(both, iedge=1, vis_s=0.)
    v = np.zeros((8, 3))
    v[4:, 2] = -v0
    m = 0.25
    k = 0.5 * 1e7 * t
    om = math.sqrt(k / (4 * m))
    model = CrashModel(X0=X, blocks=[Masses([1] * 4 + [m] * 4, 0.005 / om / 0.9)], contacts=[ct],
                       v0=v, prescribed=[Prescribed(np.arange(4), (0, 1, 2)),
                                         Prescribed(np.arange(4, 8), (0, 1))],
                       T=(h - 0.5 * t) / v0 + 2. * math.pi / om)
    s, hist = _run(model, ct)
    on = [i for i, hh in enumerate(hist) if hh[1] > 0]
    assert on
    # contact starts at the distance t/2: square gap at the free edge of the main plate (the
    # main half thickness is not extended beyond the edge, Ishape 1 of TYPE25)
    zc = h + float(hist[on[0]][4][4, 2])
    assert zc == pytest.approx(0.5 * t, abs=2 * v0 * (hist[1][0] - hist[0][0]))
    assert s.v[4, 2].item() == pytest.approx(v0, rel=2.5e-5)


def test_type24_card_and_flags():
    r"""TYPE24 card reading and options: the reader returns the fields of a written card and
    ``from_card`` sets the symmetric mode, edges, friction and largest gap.

    Unsupported options (``Inacti`` -1, ``Istf`` 12, ``Ipstif``, ``IBC_x``) raise
    ``NotImplementedError``. With ``Istf`` 1 the combined stiffness is ``2 Stfac``, because the
    force uses half of it, so the penalty is ``Stfac`` itself."""
    data = ['general', '         1         2      1000                             0'
            '                   0',
            '         0                             1                 135                0.01'
            '                   0',
            '                   0                   0         0         0'
            '                   0                   0',
            '                   1                 0.2                                       0'
            '                   0',
            '       000                             0                   0'
            '                                       0',
            '         0         0                   0                   0'
            '                   0                   0']
    c = read_type24_card(data)
    assert (c['surf_ID1'], c['surf_ID2'], c['Istf'], c['Iedge']) == (1, 2, 1000, 1)
    assert (c['Gap_max_s'], c['Fric'], c['Stfac']) == (0.01, 0.2, 1.)
    s1 = Surface(np.array([[0, 1, 2, 3]]), thick=0.1, kseg=1.)
    s2 = Surface(np.array([[4, 5, 6, 7]]), thick=0.1, kseg=1.)
    ct = Type24.from_card(c, s1, s2)
    assert ct.mode == 'sym' and ct.iedge and ct.fric == 0.2 and ct.gap_max_s == 0.01
    for bad in ({'Inacti': -1}, {'Istf': 12}, {'Ipstif': 1}, {'IBC_x': 1}):
        with pytest.raises(NotImplementedError):
            Type24.from_card(bad, s1, s2)
    # Istf 1: the penalty is Stfac itself
    ct = Type24(s1, s2, istf=1, stfac=7.)
    assert float(ct._combine(torch.ones(1, dtype=DT), torch.ones(1, dtype=DT), True)) == 14.
