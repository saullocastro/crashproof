r"""
Model of the general explicit solver (:mod:`crashproof.explicit.model`)
=======================================================================

:class:`CrashModel` holds the nodes, the element blocks, the rigid bodies, the contacts, the
prescribed motions, the initial velocities and the step time. It is a plain container; the
solver :class:`crashproof.explicit.solver.CrashSolver` moves it to a device and integrates it.
"""
from dataclasses import dataclass, field

import numpy as np


def quad_segments(segs):
    r"""Surface segments with four nodes; a triangle repeats its third node

    Parameters
    ----------
    segs : (n, 4) or (n, 3) int array
        Nodes of the segments (0-based), e.g. the ``conn`` of a shell block. A flat array holds four nodes per segment.

    Returns
    -------
    (n, 4) int array

    Raises
    ------
    ValueError
        Another number of nodes per segment.
    """
    s = np.asarray(segs, np.int64)
    if s.ndim == 2 and s.shape[1] == 3:
        return s[:, [0, 1, 2, 2]]
    if s.size and (s.ndim > 1 and s.shape[-1] != 4 or s.size % 4):
        raise ValueError('segments with %s nodes: give four per segment, or three for triangles' % (s.shape[-1] if s.ndim > 1 else s.size))
    return s.reshape(-1, 4)


@dataclass
class Amplitude:
    r"""Amplitude of a prescribed motion or load as a function of time

    Parameters
    ----------
    kind : str
        ``'const'`` (1 at all times), ``'table'`` (piecewise linear through ``t``, ``f``; constant
        beyond the ends) or ``'smooth'`` (smooth step from 0 at ``t = 0`` to 1 at ``t = T``).
    t, f : array_like, optional
        Abscissae (s) and values of ``'table'``.
    T : float, optional
        Duration of ``'smooth'``, in s.
    """
    kind: str = 'const'
    t: np.ndarray = None
    f: np.ndarray = None
    T: float = 0.

    def __call__(self, time):
        r"""Value of the amplitude at ``time`` (float)

        Parameters
        ----------
        time : float
            Time, in the time unit of the model.

        Returns
        -------
        float
            Value of the amplitude (dimensionless factor of the load or prescribed motion).
        """
        if self.kind == 'const':
            return 1.
        if self.kind == 'table':
            return float(np.interp(time, self.t, self.f))
        if self.kind == 'smooth':
            s = min(max(time / self.T, 0.), 1.)
            return s ** 3 * (10. - 15. * s + 6. * s * s)
        raise ValueError(self.kind)

    def points(self):
        r"""The amplitude as points, for its evaluation on the device
        (:class:`~crashproof.explicit.device_loads.AmplitudeTable`)

        A subclass with its own ``__call__`` needs its own ``points`` for the device-time mode of the solver.

        Returns
        -------
        t, f : (m,) float arrays
            Times, not decreasing, and values. The first value holds before and the last after the points.
        smooth : bool
            Smooth steps between the points, otherwise straight lines.

        Raises
        ------
        ValueError
            Unknown ``kind``, or ``'smooth'`` without a duration.
        """
        if self.kind == 'const':
            return np.zeros(1), np.ones(1), False
        if self.kind == 'table':
            return np.asarray(self.t, float), np.asarray(self.f, float), False
        if self.kind == 'smooth':
            if not self.T > 0.:
                raise ValueError("'smooth' needs a duration T > 0")
            return np.array([0., self.T]), np.array([0., 1.]), True
        raise ValueError('kind %r' % self.kind)


@dataclass
class Prescribed:
    r"""Prescribed motion of some degrees of freedom of a set of nodes

    Parameters
    ----------
    nodes : (n,) int array
        Node indices (0-based, into :attr:`CrashModel.X0`).
    dofs : sequence of int
        Degrees of freedom, 0-2 translations, 3-5 rotations (global axes).
    kind : str
        ``'fixed'`` (zero velocity), ``'velocity'`` (velocity ``value`` times the amplitude) or
        ``'displacement'`` (displacement or rotation ``value`` times the amplitude).
    value : float or (n, len(dofs)) array
        Magnitude, in the units of the deck.
    amplitude : Amplitude
        Time function.
    """
    nodes: np.ndarray
    dofs: tuple
    kind: str = 'fixed'
    value: object = 0.
    amplitude: Amplitude = field(default_factory=Amplitude)


@dataclass
class Load:
    r"""Concentrated force or moment on a set of nodes (global axes)

    Parameters
    ----------
    nodes : (n,) int array
        Node indices (0-based), each once; the solver refuses repeats.
    dof : int
        0-2 force components, 3-5 moment components.
    value : float or (n,) array
        Magnitude (force or moment units of the deck) multiplied by the amplitude.
    amplitude : Amplitude
        Time function.
    """
    nodes: np.ndarray
    dof: int
    value: object = 1.
    amplitude: Amplitude = field(default_factory=Amplitude)


@dataclass
class CrashModel:
    r"""Container of a model of the general explicit solver

    Parameters
    ----------
    X0 : (nn, 3) float array
        Initial nodal coordinates.
    rot : (nn,) bool array, optional
        Nodes with rotational degrees of freedom (shell nodes). Default: none.
    blocks : list
        Element blocks (e.g. :class:`crashproof.explicit.shell4.Shell4`), each with the interface
        ``setup``, ``masses``, ``stable_dt`` (and optionally ``stable_dt_current``), ``forces``,
        ``eint`` and ``ehg`` (see :mod:`crashproof.explicit.solver`).
    rigid : list
        Rigid bodies (:mod:`crashproof.explicit.rigid`).
    contacts : list
        Contact interfaces (:mod:`crashproof.explicit.contact`). Blocks with a
        ``layer_contacts(model)`` method add theirs here on construction (the automatic layer
        contact of :class:`~crashproof.explicit.cohesive_contact.CohesiveContact`).
    walls : list
        Rigid walls (:mod:`crashproof.explicit.rwall`): kinematic conditions on the half-step
        velocities, applied after the prescribed motions and before the rigid bodies.
    ams : object, optional
        Selective mass scaling (:class:`crashproof.explicit.ams.AMS`): its ``accelerations``
        replace the lumped-mass division and its ``next_dt`` gives the increment (interface in
        :mod:`crashproof.explicit.ams`).
    monitors : list
        Objects with ``after_step(solver)`` called at the end of every increment (sensors, stop
        criteria, output: :mod:`crashproof.explicit.sensors`); a monitor with ``stop`` true ends
        :meth:`~crashproof.explicit.solver.CrashSolver.run`.
    prescribed : list of Prescribed
        Boundary conditions.
    loads : list of Load
        Concentrated forces and moments (OpenRadioss /CLOAD), and follower loads with an
        ``add_fext(solver, t)`` method (/PLOAD: :class:`crashproof.explicit.pressure.Pressure`). The device-time mode of
        the solver reads the loads and prescribed motions once, at its first increment.
    v0, w0 : (nn, 3) float arrays, optional
        Initial translational and angular velocities (global axes).
    added_mass : (nn,) float array, optional
        Concentrated masses added to the lumped mass.
    T : float
        Duration of the step, in the time unit of the model. Default 1.
    dt_factor : float
        Safety factor on the smallest element time step (0.9, the OpenRadioss default).
    dt_min_target : float, optional
        Target time step of conventional per-element mass scaling (0 = none).
    dt_nodal : str, optional
        ``'interface'``: the increment is also limited by the nodal time step of OpenRadioss
        with contact interfaces (:mod:`crashproof.explicit.nodal_dt`; element and interface
        stiffness at the nodes, rigid bodies at their main nodes). Default ``None``: element
        (and contact pair) time steps only.
    dt_global : dict, optional
        Settings of the increment from the assembled mesh of the solid blocks, written by :func:`~crashproof.explicit.global_step.set_global_step`.
        Default ``None``: element time steps.
    node_groups : dict, optional
        Node indices (0-based) of the named node sets, filled by
        :func:`~crashproof.explicit.from_abaqus.model_from_abaqus`. Default empty.
    """
    X0: np.ndarray
    rot: np.ndarray = None
    blocks: list = field(default_factory=list)
    rigid: list = field(default_factory=list)
    contacts: list = field(default_factory=list)
    walls: list = field(default_factory=list)
    ams: object = None
    monitors: list = field(default_factory=list)
    prescribed: list = field(default_factory=list)
    loads: list = field(default_factory=list)
    v0: np.ndarray = None
    w0: np.ndarray = None
    added_mass: np.ndarray = None
    T: float = 1.
    dt_factor: float = 0.9
    dt_min_target: float = 0.
    dt_nodal: str = None
    dt_global: dict = None
    node_groups: dict = field(default_factory=dict)

    def __post_init__(self):
        self.contacts = list(self.contacts)
        # contacts that blocks ask for (e.g. the automatic layer contact of a CohesiveContact)
        for b in self.blocks:
            f = getattr(b, 'layer_contacts', None)
            if f is not None:
                for c in f(self):
                    if not any(c is x for x in self.contacts):
                        self.contacts.append(c)

    @property
    def nn(self):
        r"""Number of nodes"""
        return len(self.X0)
