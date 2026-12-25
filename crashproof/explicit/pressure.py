r"""
Follower pressure loads (:mod:`crashproof.explicit.pressure`)
=============================================================

:class:`Pressure` is the pressure load of OpenRadioss ``/PLOAD``: a pressure, scaled by a time
function and optionally switched by a sensor, on the segments of a surface (shell elements or
faces of solid elements), acting on the current normal and area of each segment (a follower
load). :func:`ploads_from_deck` reads the ``/PLOAD`` cards of a deck.

Solver hook. The load adds its nodal forces to ``solver.fext`` (the external forces of the
increment), so that :class:`crashproof.explicit.solver.CrashSolver` counts its work in ``ALLWK``
through its trapezoidal rule on ``fext``. Put the object in ``CrashModel.loads``: the solver
calls :meth:`Pressure.setup` (which adds the load of ``t = 0`` to ``solver.fext`` before the
initial accelerations) and :meth:`Pressure.add_fext` with ``t^{n+1}`` at every increment, right
after the concentrated loads. In ``CrashModel.contacts`` it also works (:meth:`Pressure.forces`),
with a contact energy of zero.

In the device-time mode of the solver :meth:`Pressure.start_dev` prepares the load once and
:meth:`Pressure.add_fext_dev` takes the place of :meth:`Pressure.add_fext`
(:mod:`crashproof.explicit.device_loads`).
"""
import math

import numpy as np
import torch

from crashproof.explicit.contact import segmented_sum
from crashproof.explicit.device_loads import hostprop, to_device_scalars
from crashproof.explicit.model import Amplitude

__all__ = ['Pressure', 'ploads_from_deck', 'segment_load_vectors']


def segment_load_vectors(x, segs):
    r"""Nodal load vectors of a unit pressure on 4-node segments (OpenRadioss distribution)

    Parameters
    ----------
    x : (nn, 3) tensor
        Current nodal coordinates.
    segs : (ns, 4) int64 tensor
        Segment nodes; a triangle repeats its third node as the fourth.

    Returns
    -------
    (ns, 4, 3) tensor
        Force on each of the four segment nodes per unit pressure; a triangle has the third
        node once (its fourth row is zero).

    Notes
    -----
    Quadrilateral: every node takes a quarter of the area vector,
    `\tfrac18 (x_3 - x_1) \times (x_4 - x_2)`, whose norm is the area of a planar quadrilateral
    (half the norm of the cross product of the diagonals) divided by 4. Triangle: every node
    takes a third, `\tfrac16 (x_2 - x_1) \times (x_3 - x_1)`. The direction is the normal of the
    node numbering (right-hand rule): a positive pressure pushes the segment along this normal.
    The normal is the product of the diagonals of the Radioss Reference Guide (``/PLOAD``); the
    equal shares match OpenRadioss (``verif/crash/extras/pressure``). For a flat segment of uniform
    pressure the distribution equals the consistent one of bilinear shape functions on a
    parallelogram and of linear ones on a triangle.
    """
    xs = x[segs]
    tri = segs[:, 2] == segs[:, 3]
    nq = torch.cross(xs[:, 2] - xs[:, 0], xs[:, 3] - xs[:, 1], dim=-1) / 8.
    nt = torch.cross(xs[:, 1] - xs[:, 0], xs[:, 2] - xs[:, 0], dim=-1) / 6.
    f = torch.where(tri[:, None], nt, nq)[:, None, :].expand(-1, 4, -1).clone()
    f[:, 3] = torch.where(tri[:, None], torch.zeros_like(nt), f[:, 3])
    return f


class Pressure:
    r"""Follower pressure on surface segments (OpenRadioss ``/PLOAD``)

    Parameters
    ----------
    segs : (ns, 4) int array_like
        Segment nodes (0-based), shell connectivity or solid faces; a triangle repeats its third
        node. The node numbering gives the normal along which a positive pressure acts.
    value : float or (ns,) array_like
        Pressure scale (``Fscale_y``), stress units; multiplied by ``amplitude``. Default 1.
    amplitude : callable, optional
        Time function ``f(t)``, e.g. :class:`~crashproof.explicit.model.Amplitude` (``/FUNCT``
        with ``Ascale_x``, :func:`crashproof.explicit.from_radioss.function_amplitude`) or
        :class:`~crashproof.explicit.sensors.SensorAmplitude` for a load switched by a sensor
        (evaluated at the time since activation, as OpenRadioss). Default: constant 1.
    elements : list of (block, (k,) int array, (k,) int array), optional
        Elements of the segments, as :attr:`crashproof.explicit.contact.Surface.elements`:
        ``(block, element indices, segment indices)``; used with ``idel``.
    idel : int, optional
        0 (default) the load stays on segments of eroded elements; 1 a segment stops being
        loaded when all its elements are deleted; 2 when one of them is.
    name : str, optional
        Title.

    Attributes
    ----------
    f : (nn, 3) tensor
        Nodal forces of the last evaluation.
    work : float
        Work of the load since ``t = 0`` (trapezoidal rule on the displacement increments);
        the solver counts the same work in ``ALLWK``.
    force, area : float
        Sum of the segment forces ``p A`` and loaded area ``sum A`` of the last
        evaluation (current configuration).
    energy, efric, edamp, eelastic : float
        Zero: contact-interface attributes, so that the object can sit in
        ``CrashModel.contacts``.

    Notes
    -----
    At time `t` the nodal forces are `f_a = p(t) \sum_{s \ni a} \mathbf a_{s,a}(x)` with the
    current coordinates `x` and the area vectors `\mathbf a_{s,a}` of
    :func:`segment_load_vectors` (a quarter or a third of the segment area along its current
    normal): the load follows the rotation and the change of area of the surface. The stiffness
    of this non-conservative load is not needed by the explicit scheme. The nodal sums are
    deterministic (sorted segmented sums).

    In the device-time mode the forces of the segments of a node are added in the same order through a fixed list, so the
    nodal forces and the work are the same bit for bit on the CPU. Only :attr:`area` can differ by round-off when some
    segments are not loaded, because their zeros take part in the sum.

    Not supported: pinching pressure (``Ipinch``), abscissa types other than time
    (``Itypfun`` 2, 3), 2D analyses.
    """

    energy = 0.
    efric = 0.
    edamp = 0.
    eelastic = 0.
    work = hostprop('_work', 'Work of the load since ``t = 0``')
    force = hostprop('_force', 'Sum of the segment forces ``p A`` of the last evaluation')
    area = hostprop('_area', 'Loaded area of the last evaluation')

    def __init__(self, segs, value=1., amplitude=None, elements=None, idel=0, name=''):
        self.segs_np = np.asarray(segs, dtype=np.int64).reshape(-1, 4)
        ns = len(self.segs_np)
        self.value_np = np.broadcast_to(np.asarray(value, float), (ns,)).copy()
        self.amplitude = Amplitude('const') if amplitude is None else amplitude
        self.elements = list(elements) if elements else []
        self.idel = abs(int(idel))
        if self.idel not in (0, 1, 2):
            raise ValueError('Idel = %d' % idel)
        self.name = name
        self._solver = None

    def setup(self, solver):
        r"""Move the data to the device and add the load of ``t = 0`` to ``solver.fext``

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        if self._solver is solver:
            return
        self._solver = solver
        dev, dt = solver.dev, solver.dtype
        self.nn = solver.nn
        self.segs = torch.as_tensor(self.segs_np, device=dev)
        self.tri = self.segs[:, 2] == self.segs[:, 3]
        self.value = torch.as_tensor(self.value_np, dtype=dt, device=dev)
        self.f = torch.zeros(self.nn, 3, dtype=dt, device=dev)
        self.__dict__.update(_work=0., _force=0., _area=0., _els=None)     # numbers also after a run on the device
        self._u_old = solver.u.clone()
        self._f_old = self.f
        self._t_last = None
        self.add_fext(solver, solver.t)

    def alive(self):
        r"""Segments still loaded, (ns,) bool tensor (``idel``; all True for ``idel = 0``)"""
        ns = len(self.segs)
        if not self.idel or not self.elements:
            return torch.ones(ns, dtype=torch.bool, device=self.segs.device)
        nel = torch.zeros(ns, dtype=torch.long, device=self.segs.device)
        ndead = torch.zeros_like(nel)
        els = self.__dict__.get('_els')                        # with index tensors, in the device-time mode
        for blk, e, s in els or self.elements:
            act = getattr(blk, 'active', None)
            s = s if els else torch.as_tensor(np.asarray(s), device=self.segs.device)
            nel.index_add_(0, s, torch.ones_like(s))
            if act is not None:
                dead = (~act[e if els else torch.as_tensor(np.asarray(e), device=act.device)]).to(self.segs.device)
                ndead.index_add_(0, s, dead.long())
        dead = (ndead > 0) if self.idel == 2 else ((nel > 0) & (ndead >= nel))
        return ~dead

    def nodal_forces(self, x, t):
        r"""Nodal forces (nn, 3) of the pressure at time ``t`` on the coordinates ``x``

        Parameters
        ----------
        x : (nn, 3) tensor
            Current nodal coordinates.
        t : float
            Time, in the time unit of the model.

        Returns
        -------
        (nn, 3) tensor
            The forces, in the force unit of the model.
        """
        p = self.value * float(self.amplitude(t))
        p = torch.where(self.alive(), p, torch.zeros_like(p))
        av = segment_load_vectors(x, self.segs)                       # (ns, 4, 3)
        fa = p[:, None, None] * av
        area_seg = torch.where(self.tri, 3., 4.) * av[:, 0].norm(dim=-1)
        self.area = float(area_seg[p != 0].sum())
        self.force = float((p * area_seg).sum())
        keep = torch.ones(len(self.segs), 4, dtype=torch.bool, device=x.device)
        keep[:, 3] = ~self.tri
        idx = self.segs[keep]
        return segmented_sum(idx, fa[keep], self.nn)

    def add_fext(self, solver, t):
        r"""Add the nodal forces at time ``t`` on the current configuration to ``solver.fext``

        Also updates :attr:`work` with the displacement increment since the previous call.
        Called once per increment.

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        t : float
            Time, in the time unit of the model.
        """
        x = solver.X0 + solver.u
        f = self.nodal_forces(x, t)
        du = solver.u - self._u_old
        self.work += float((0.5 * (self._f_old + f) * du).sum())
        self._f_old, self._u_old = f, solver.u.clone()
        self.f = f
        solver.fext += f

    # --- device-time mode -------------------------------------------------------------------
    def start_dev(self, solver):
        r"""Prepare the device-time mode: tensors that are written in place, index tensors of the elements and the list of
        the segment forces of every node

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        to_device_scalars(self, ('_work', '_force', '_area'), solver)
        dev = solver.dev
        self.f = self._f_old = self._f_old.clone()
        self._u_old = self._u_old.clone()
        ix = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.long, device=dev)
        if self.elements:
            self._els = [(b, ix(e), ix(s)) for b, e, s in self.elements]
        # per node its segment forces in the order of the segments, filled up with a row of zeros (4 ns)
        ns, segs = len(self.segs_np), self.segs_np
        row = np.arange(4 * ns).reshape(ns, 4)
        use = np.ones((ns, 4), bool)
        use[:, 3] = segs[:, 2] != segs[:, 3]
        node, row = segs[use], row[use]
        order = np.argsort(node, kind='stable')
        un, first, cnt = np.unique(node[order], return_index=True, return_counts=True)
        G = np.full((len(un), cnt.max() if len(cnt) else 0), 4 * ns)
        G[np.repeat(np.arange(len(un)), cnt), np.arange(len(node)) - np.repeat(first, cnt)] = row[order]
        self._gnode, self._glist = ix(un), [ix(c) for c in G.T]

    def add_fext_dev(self, solver, amp):
        r"""As :meth:`add_fext`, with the value of the amplitude as a device scalar and without synchronisation

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        amp : 0-d tensor
            Value of the amplitude at the end of the increment.
        """
        p = self.value * amp
        p = torch.where(self.alive(), p, torch.zeros_like(p))
        av = segment_load_vectors(solver.X0 + solver.u, self.segs)
        fa = torch.cat(((p[:, None, None] * av).reshape(-1, 3), torch.zeros(1, 3, dtype=p.dtype, device=p.device)))
        area_seg = torch.where(self.tri, 3., 4.) * av[:, 0].norm(dim=-1)
        D = self.__dict__
        D['_area'] = torch.where(p != 0, area_seg, torch.zeros_like(area_seg)).sum()
        D['_force'] = (p * area_seg).sum()
        fn = 0.
        for g in self._glist:
            fn = fn + fa.index_select(0, g)
        f = torch.zeros_like(self._f_old)
        if self._glist:
            f.index_copy_(0, self._gnode, fn)
        D['_work'] = D['_work'] + (0.5 * (self._f_old + f) * (solver.u - self._u_old)).sum()
        self._f_old.copy_(f)                                   # also self.f
        self._u_old.copy_(solver.u)
        solver.fext.add_(f)

    # --- contact-interface hook -------------------------------------------------------------
    def forces(self, solver, dt):
        r"""Contact hook: add the load of ``t^{n+1} = solver.t + dt`` to ``solver.fext``

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        dt : float
            Time increment, in the time unit of the model.
        """
        self.add_fext(solver, solver.t + dt)

    def stable_dt(self):
        r"""No time-step limit, ``inf``"""
        return math.inf

    def history(self):
        r"""Dict of the last evaluation: ``force`` (sum of p A), ``area``, ``work``"""
        return dict(force=self.force, area=self.area, work=self.work)


def ploads_from_deck(deck, surface, functions=None, sensors=None):
    r"""Pressure loads ``/PLOAD`` of a deck

    Parameters
    ----------
    deck : crashproof.radioss.RadiossDeck
        Deck read by :func:`crashproof.radioss.read_starter` (``/PLOAD`` blocks are kept in
        ``deck.unknown``).
    surface : callable
        ``surface(surf_ID) -> (segs (ns, 4), elements)``: the segments of a ``/SURF`` (0-based
        nodes) and their ``elements`` list, e.g. from
        :func:`crashproof.explicit.from_radioss.surface_from_deck` (its first and fourth
        results).
    functions : callable, optional
        ``functions(fct_ID, Ascale_x, Fscale_y) -> (amplitude, factor)``. Default:
        :func:`crashproof.explicit.from_radioss.function_amplitude` on ``deck``.
    sensors : dict, optional
        ``{sensor_ID: Sensor}``; a load with a sensor gets a
        :class:`~crashproof.explicit.sensors.SensorAmplitude`. A sensor not in the dict raises
        ``NotImplementedError``.

    Returns
    -------
    dict
        ``{pload_ID: Pressure}``.

    Notes
    -----
    Card of ``/PLOAD/load_ID/unit_ID`` (Reference Guide; format of 2023 and later): title;
    ``surf_ID functIDT sensor_ID Ipinch Idel Itypfun Ascale_x Fscale_y``. ``functIDT = 0``
    gives the constant ``Fscale_y``.
    """
    from crashproof.explicit.admas import unknown_blocks
    from crashproof.radioss import _card, _layout
    lay = _layout('%10d%10d%10d%10d%10d%10d%20lg%20lg',
                  'surf_ID functIDT sensor_ID Ipinch Idel Itypfun Ascale_x Fscale_y')
    if functions is None:
        from crashproof.explicit.from_radioss import function_amplitude
        functions = lambda f, a, s: function_amplitude(deck, f, a, s)
    out = {}
    for parts, lines in unknown_blocks(deck, '/PLOAD'):
        if len(parts) > 2 and parts[2] not in ('', '0'):
            raise NotImplementedError('/PLOAD with unit_ID')
        pid = int(parts[1])
        c = _card(lines[1], lay)
        if c['Ipinch']:
            raise NotImplementedError('/PLOAD/%d: Ipinch' % pid)
        if c['Itypfun'] not in (0, 1):
            raise NotImplementedError('/PLOAD/%d: Itypfun = %d' % (pid, c['Itypfun']))
        amp, fs = functions(c['functIDT'], c['Ascale_x'], c['Fscale_y'])
        if c['sensor_ID']:
            if not sensors or c['sensor_ID'] not in sensors:
                raise NotImplementedError('/PLOAD/%d: sensor %d' % (pid, c['sensor_ID']))
            from crashproof.explicit.sensors import SensorAmplitude
            amp = SensorAmplitude(amp, sensors[c['sensor_ID']])
        segs, elements = surface(c['surf_ID'])
        out[pid] = Pressure(segs, value=fs, amplitude=amp, elements=elements, idel=c['Idel'],
                            name=lines[0].strip())
    return out
