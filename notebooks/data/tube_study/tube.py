r"""Axial crush of a square aluminium tube: model builder and closed form for the study ``tube.json``

Units: mm, tonne, s, N, MPa.
"""
import numpy as np

from crashproof.explicit.agent_output import Probe, node_probe
from crashproof.explicit.contact import Surface, Type25
from crashproof.explicit.model import Amplitude, CrashModel, Prescribed
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening
from crashproof.explicit.shell4 import ShellQEPH
from crashproof.study import Case

E, NU, RHO = 70000., 0.33, 2.7e-9
A, B, N = 180., 130., 0.4                     # yield stress A + B eps^N of an extruded alloy, assumed


def ultimate_stress():
    r"""Largest engineering stress of the tension test, ``max (A + B eps^N) exp(-eps)``"""
    e = np.linspace(0., 1., 100001)
    return float(((A + B * e ** N) * np.exp(-e)).max())


def half_fold(t, width):
    r"""Half folding length ``H = 0.99 (C / h)^(2/3) h`` of Wierzbicki and Abramowicz"""
    return 0.99 * (width / t) ** (2. / 3.) * t


def mean_force(t, width, flow_stress=None):
    r"""Mean crush force of Wierzbicki and Abramowicz (1983), ``38.27 M0 (C / h)^(1/3)``, ``M0 = s0 h^2 / 4``

    The flow stress ``s0`` is by default the mean of the yield and the ultimate stress."""
    s0 = 0.5 * (A + ultimate_stress()) if flow_stress is None else flow_stress
    return 38.27 * s0 * t ** 2 / 4. * (width / t) ** (1. / 3.)


def build(t, width, length=120., crush=75., speed=2e4, size=5., trigger=0.2):
    r"""A quarter of the tube (two symmetry planes), clamped at the bottom and crushed at the top

    Parameters
    ----------
    t, width : float
        Wall thickness and width of the middle surface.
    length, crush, speed : float
        Length of the tube, crush distance and speed of the upper end (after a smooth start).
    size : float
        Element size, rounded to a whole number of elements.
    trigger : float
        Amplitude of the initial fold at the upper end, as a fraction of ``t``.
    """
    c = 0.5 * width
    n, m = max(2, int(round(c / size))), int(round(length / size))
    s = np.linspace(-c, c, 2 * n + 1)                  # along the section: s < 0 on the side y = c, s > 0 on x = c
    x, y = np.where(s < 0., c + s, c), np.where(s < 0., c, c - s)
    z = np.linspace(0., length, m + 1)
    X = np.stack([np.tile(x, m + 1), np.tile(y, m + 1), np.repeat(z, 2 * n + 1)], 1)
    i = (np.arange(m)[:, None] * (2 * n + 1) + np.arange(2 * n)[None]).ravel()
    conn = np.stack([i, i + 2 * n + 1, i + 2 * n + 2, i + 1], 1)      # normals outwards

    # one fold of the symmetric mode at the upper end: one side moves inwards, the other outwards
    H = half_fold(t, width)
    f = trigger * t * np.where(X[:, 2] > length - 2. * H, np.sin(np.pi * (length - X[:, 2]) / (2. * H)), 0.)
    side = np.tile(s < 0., m + 1)
    X[:, 1] += np.where(side, -f * np.cos(np.pi * X[:, 0] / width), 0.)
    X[:, 0] += np.where(side, 0., f * np.cos(np.pi * np.minimum(X[:, 1], c) / width))

    mat = J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(A, B, N))
    shells = ShellQEPH(conn, t, mat, N=5, ithick=True)
    contact = Type25(Surface(conn, thick=t, kseg=E * t), fric=0.1)
    bottom, top = np.arange(2 * n + 1), np.arange(m * (2 * n + 1), (m + 1) * (2 * n + 1))
    inner = np.arange(1, m) * (2 * n + 1)
    ramp = 2e-4                                                      # smooth start: distance speed * ramp / 2
    T = crush / speed + 0.5 * ramp
    ts = np.linspace(0., ramp, 21)
    start = Amplitude('table', t=np.append(ts, 2. * T), f=np.append(np.sin(0.5 * np.pi * ts / ramp) ** 2, 1.))
    model = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[shells], contacts=[contact], T=T, prescribed=[
        Prescribed(bottom, (0, 1, 2, 3, 4, 5)), Prescribed(top, (0, 1, 3, 4, 5)),
        Prescribed(top, (2,), 'velocity', -speed, start),
        Prescribed(inner, (0, 4, 5)), Prescribed(inner + 2 * n, (1, 3, 5))])
    probes = [Probe('force', lambda s: -4. * float(s.rf[top[0]:top[-1] + 1, 2].sum()), 'force', 'force on the upper end, whole tube'),
              node_probe('shortening', top[:1], 'U', comp=2)]
    return Case(model, probes, data={'mass': 4. * RHO * width * length * t})      # of the whole tube


def theory(run, parameters):
    r"""Responses ``theory`` (closed form, N) and ``ratio`` (computed mean crush force / closed form)"""
    from crashproof.study import crush_metrics
    p = mean_force(parameters['t'], parameters['width'])
    return dict(theory=p, ratio=crush_metrics(run.history('force'), run.history('shortening'))['mean_force'] / p)
