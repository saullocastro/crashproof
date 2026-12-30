r"""
Integrated (fibre) beam (:mod:`crashproof.explicit.fibre_beam`)
===============================================================

:class:`FibreBeam`: two-node corotational Timoshenko beam whose section forces come from the
stresses at the integration points of its cross-section (:mod:`crashproof.explicit.beam_sections`),
as the OpenRadioss integrated beam ``/PROP/TYPE18`` and the Abaqus ``B31`` with ``*BEAM SECTION``.
Plasticity spreads through the section, points fail one by one, and the element is removed when
enough of them have. The kinematics are those of :class:`~crashproof.explicit.beam.Beam`.
:func:`j2_uniaxial_shear` is the point material (von Mises, one normal and two shear stresses), with
any hardening object of :mod:`~crashproof.explicit.plane_stress` or
:mod:`~crashproof.explicit.tabulated`.
"""
import math

import numpy as np
import torch

from . import line_viscosity
from .beam import _BeamKinematics, check_axes, check_failure, mode_step, point_state
from .determinism import index_add

__all__ = ['FibreBeam', 'j2_uniaxial_shear', 'beam_probes']


def j2_uniaxial_shear(s, t2, ep, q, hard, E, G, radial=False, dt=None, tol=1e-12, maxit=60, soft=None):
    r"""Backward-Euler return of a point with the stresses `\sigma, \tau_1, \tau_2` only

    Parameters
    ----------
    s, t2 : (n,) tensors
        Trial normal stress and trial `\tau_1^2 + \tau_2^2`.
    ep : (n,) tensor
        Equivalent plastic strain.
    q : (n,) tensor
        Rate factor of ``hard``.
    hard : JohnsonCookHardening or TabulatedHardening
    E, G : float
        Young's modulus and shear modulus, force per area.
    radial : bool
        Radial return instead of the associated flow, see Notes.
    dt : float, optional
        Given: ``q`` follows the plastic strain rate `\Delta\bar\varepsilon_p/\Delta t` of the increment
        itself (:func:`implicit_rate`); time unit of the model.
    tol : float
        Largest residual of the yield condition, relative to the flow stress.
    maxit : int
        Largest number of iterations; the last iterate is used beyond it.
    soft : (n,) tensor, optional
        Factor of the flow stress (the temperature term), which multiplies the rate factor. Default ``None``: 1.

    Returns
    -------
    fs, ft, dp, sy : (n,) tensors
        Factors of the normal and shear stresses, plastic strain increment and flow stress.

    Notes
    -----
    With the lateral stresses zero, the associated von Mises flow leaves `\sigma =
    \sigma^{tr}/(1 + E r)` and `\tau = \tau^{tr}/(1 + 3 G r)`, `r = \Delta\bar\varepsilon_p/\sigma_y`;
    `\sigma^2 + 3\tau^2 = \sigma_y^2(\bar\varepsilon_p + \Delta\bar\varepsilon_p)` is solved for
    `\Delta\bar\varepsilon_p` by Newton iterations kept inside a bracket.

    ``radial``: both stresses are scaled by `\sigma_y/\sigma_{eq}^{tr}`, with `\sigma_{eq}^{tr} -
    E\Delta\bar\varepsilon_p = \sigma_y(\bar\varepsilon_p + \Delta\bar\varepsilon_p)`: what OpenRadioss
    integrated beams do (measured: the ratio of moment to shear force of plastic beams is `E/G`
    instead of 3 times that of the strains). It is the associated flow for `3 G = E`.
    """
    factor = hard.rate_factor
    if soft is not None:
        soft = soft.clamp_min(1e-9)                   # molten points: practically no flow stress
        q = q * soft
    sy, _ = hard.flow(ep, q)
    one = torch.ones_like(s)
    seq = torch.sqrt(s * s + 3. * t2)
    idx = torch.nonzero(seq > sy).reshape(-1)
    if idx.numel() == 0:
        return one, one, torch.zeros_like(s), sy
    a, b, e0, qq, s0 = s[idx], 3. * t2[idx], ep[idx], q[idx], sy[idx]
    G = E / 3. if radial else G
    if soft is not None:
        cold = soft[idx]
        factor = lambda rate: hard.rate_factor(rate) * cold
    lo = torch.zeros_like(a)
    hi = seq[idx] / min(E, 3. * G)
    x = (seq[idx] - s0) / max(E, 3. * G)
    # rate-factor hooks of the hardening classes work on whole vectors: flow is called on the subset
    for _ in range(maxit):
        if dt is not None:
            qq = factor(x / dt)
        sg, H = hard.flow(e0 + x, qq)
        if dt is not None:                       # slope of the rate term by a forward difference
            h = 1e-6 * x + 1e-300
            H = H + (hard.flow(e0 + x, factor((x + h) / dt))[0] - sg) / h
        r = x / sg
        u, v = 1. + E * r, 1. + 3. * G * r
        eq = torch.sqrt((a / u) ** 2 + b / (v * v))
        f = eq - sg
        if bool((f.abs() <= tol * sg).all()):
            break
        lo, hi = torch.where(f > 0, x, lo), torch.where(f > 0, hi, x)
        df = -(a * a * E / u ** 3 + b * 3. * G / v ** 3) / eq * (1. / sg - x * H / (sg * sg)) - H
        xn = x - f / df
        x = torch.where((xn > lo) & (xn < hi), xn, 0.5 * (lo + hi))
    sg, _ = hard.flow(e0 + x, qq if dt is None else factor(x / dt))
    r = x / sg
    fs, ft, dp, syo = one.clone(), one.clone(), torch.zeros_like(s), sy.clone()
    fs[idx], ft[idx], dp[idx], syo[idx] = 1. / (1. + E * r), 1. / (1. + 3. * G * r), x, sg
    return fs, ft, dp, syo


def implicit_rate(hard):
    r"""True if the rate term of ``hard`` is solved within the return mapping: plastic strain rate
    (``vp = 1``) without a filter, the Abaqus definition; a lagged rate would oscillate

    Parameters
    ----------
    hard : JohnsonCookHardening or TabulatedHardening

    Returns
    -------
    bool
    """
    return hard.c != 0. and hard.vp == 1 and (getattr(hard, 'fcut', None) is None or math.isinf(hard.fcut))


def _check_thermal(hardening, thermal):
    r"""``thermal`` of beams and trusses, which the temperature term of the hardening needs"""
    if thermal is None and getattr(hardening, 'm', 0.):
        raise ValueError('the temperature term of the hardening needs thermal')
    if thermal is not None and not hasattr(hardening, 'thermal_factor'):
        raise ValueError('thermal needs Johnson-Cook hardening')
    return thermal


def beam_probes(b, index, Probe, name):
    r"""History datasets of a block of line elements for the run folder

    Parameters
    ----------
    b : Beam, FibreBeam, QuadraticBeam or Truss
        The block, after its set-up when the probes are read.
    index : int
        Index of the block, part of the names.
    Probe : type
        :class:`~crashproof.explicit.agent_output.Probe`.
    name : str
        Start of the names, ``'beam'`` or ``'truss'``.

    Returns
    -------
    list of Probe
        ``<name><index>_force`` (axial force and shears, or the axial force of trusses), ``_moment`` (torque, bending),
        ``_strain`` (axial, logarithmic), ``_peeq`` (largest over the points), ``_failed`` and ``_failed_count``, with a
        temperature also ``_temperature`` (largest over the points), in the units of the model.
    """
    n = lambda a: a.detach().cpu().numpy().copy()
    p = '%s%d_' % (name, index)
    beam = getattr(b, 'M', None) is not None
    what = 'N, V2, V3 in the element axes' if beam else 'axial force (tension +)'
    out = [Probe(p + 'failed_count', lambda s: float((~b.active).sum()), 'count', 'removed elements of block %d' % index),
           Probe(p + 'force', lambda s: n(b.F), 'force', what, key=False, shape=(b.ne, 3) if beam else (b.ne,))]
    if beam:
        out.append(Probe(p + 'moment', lambda s: n(b.M), 'moment', 'torque, bending moments about the local 2 and 3 axes at '
                         'mid-length, about the line of the nodes', key=False, shape=(b.ne, 3)))
    out += [Probe(p + 'strain', lambda s: n(b.axial_strain(s)), 'strain', 'logarithmic strain of the line of the nodes',
                  key=False, shape=(b.ne,)),
            Probe(p + 'peeq', lambda s: n(b.peeq()), 'strain', 'largest equivalent plastic strain over the section', key=False,
                  shape=(b.ne,)),
            Probe(p + 'failed', lambda s: n(b.failed_fraction()), 'ratio', 'failed fraction of the section (1: element removed)',
                  key=False, shape=(b.ne,))]
    if getattr(b, 'temp', None) is not None:
        out.append(Probe(p + 'temperature', lambda s: n(b.temp.reshape(b.ne, -1).max(1).values), 'temperature',
                         'largest temperature over the section', key=False, shape=(b.ne,)))
    return out


class FibreBeam(_BeamKinematics):
    r"""Block of two-node beams integrated over their cross-section

    Parameters
    ----------
    conn : (ne, 2) int array
        Connectivity; the nodes must carry rotations.
    section : BeamSection
        Integration points (:mod:`crashproof.explicit.beam_sections`); the line of the nodes is
        the origin of its coordinates.
    E, nu, rho : float
        Young's modulus, Poisson's ratio, density.
    hardening : JohnsonCookHardening or TabulatedHardening, optional
        Flow stress, rate dependence and failure strain ``eps_max`` of the points. Default
        ``None``: elastic.
    yaxis : (ne, 3) array, optional
        Vector in the local ``x-y`` plane (:func:`~crashproof.explicit.beam.beam_y_axis`).
    shear : {'integrated', 'elastic'}
        Transverse shear: at the integration points and part of their yield condition
        (OpenRadioss), or a linear elastic section force that acts at the shear centre
        (Abaqus); the torsional shear is at the points in both.
    scf : float, optional
        Slenderness compensation factor of Abaqus (0.25 there). Default ``None``: the series
        combination of :class:`~crashproof.explicit.beam.Beam`.
    dm, df : float
        Membrane and flexural damping coefficients as in :class:`~crashproof.explicit.beam.Beam`
        (used as given: 0 is no damping).
    rotary_inertia : {'scaled', 'section', 'radioss'}
        Lumped isotropic inertia of the nodes, see Notes. Default ``'scaled'``.
    section_poisson : float
        Effective Poisson's ratio of the section: its dimensions scale with
        `(L/L_0)^{-\nu_s}` (Abaqus ``POISSON``). Default 0.
    fail_fraction : float
        Failed fraction of the section area at which the element is removed. Default 1.
    flow : {'associated', 'radial'}
        Return mapping of the points (:func:`j2_uniaxial_shear`); ``'radial'`` is that of
        OpenRadioss.
    twist_axial : bool or 'average'
        Second-order axial strain of the twist (Wagner effect): True, `\tfrac12 (y^2 + z^2)\kappa_x^2` at each
        point; ``'average'``, its mean over the section at all points, as Abaqus. Default False: none.

    thermal : AdiabaticHeating, optional
        Temperature of the points from their plastic work
        (:class:`~crashproof.explicit.plane_stress.AdiabaticHeating`), used by the temperature term of a
        :class:`~crashproof.explicit.plane_stress.JohnsonCookHardening`. Default ``None``.
    release : (2, 3) or (ne, 2, 3) bool array, optional
        Released rotations about the local ``x, y, z`` axes at the two nodes (``Omega DOF`` of
        ``/PROP/TYPE18``), :meth:`set_release`. Default ``None``: none.
    failure : JohnsonCookFailure, optional
        Failure strain of the points that depends on the triaxiality and the strain rate
        (:class:`~crashproof.explicit.failure.JohnsonCookFailure`, ``/FAIL/JOHNSON``); needs ``hardening``.
        Default ``None``: only the ``eps_max`` of the hardening.
    fail_points : int, optional
        Number of failed points at which the element is removed, besides ``fail_fraction`` (``FAILIP`` of ``/FAIL``).
        Default ``None``: not used.
    shear_axes : {'chord', 'section'}
        Axes on which the shear forces and the moments act (:class:`~crashproof.explicit.beam.Beam`). Default ``'chord'``.

    Attributes
    ----------
    F, M : (ne, 3) tensors
        Normal and shear forces; torque and bending moments about the local ``y`` and ``z`` axes, for
        the line of the nodes, at mid-length.
    sigf : (ne, np, 3) tensor
        `\sigma_{xx}, \tau_{xy}, \tau_{xz}` of the points.
    svf : (ne, np, 2) tensor
        Equivalent plastic strain and filtered strain rate of the points.
    temp : (ne, np) tensor
        Temperature of the points, K (with ``thermal`` only).
    alive : (ne, np) bool tensor
        Points that have not failed.
    eint, edis, edamp : (ne,) tensors
        Internal energy, plastic dissipation (part of it), work of the damping forces.
    evd : (ne,) tensor
        Work of the bulk viscosity, part of ``eint`` (:mod:`~crashproof.explicit.line_viscosity`).
    active : (ne,) bool tensor
    gam : (ne, 2) tensor or None
        Shear strains of the section axes (``shear_axes='section'`` only).

    Notes
    -----
    **Strains** at the point ``(y_i, z_i)`` from the increments of
    :class:`~crashproof.explicit.beam.Beam` (Radioss Theory Manual, Integrated Beam Elements):

    .. math::
        \Delta\varepsilon_i = \Delta\varepsilon + z_i \Delta\kappa_y - y_i \Delta\kappa_z, \quad
        \Delta\gamma_{xy,i} = a_y \Delta\gamma_y + t_{y,i} \Delta\kappa_x, \quad
        \Delta\gamma_{xz,i} = a_z \Delta\gamma_z + t_{z,i} \Delta\kappa_x,

    with the twist field ``ty, tz`` of the section (`-z, y` for a section that stays plane; no
    warping stiffness). `a_y^2 = S_z/(G A)`, `S_z = (1/(k_y G A) + L^2/(12 E I_{zz}))^{-1}`, makes
    the elastic shear stiffness that of the exact Timoshenko element, so that one element per member is
    exact in the elastic range and slender elements do not lock (the manual does not say what
    OpenRadioss does; measured in ``verif/crash/connectors/fibre``). With ``scf``: `S_z = k_y G A
    / (1 + s\,A L^2/(12 I_{zz}))` (Abaqus Analysis User's Guide, 29.3.3). The increments have the length `L` at mid-increment, the
    section forces that at the end. With it the energy of undamped elastic frames has no trend (Notes of
    :class:`~crashproof.explicit.beam.Beam`, Energy).

    **Stresses**: :func:`j2_uniaxial_shear`; the lateral stresses are zero.

    **Section forces** (the work conjugates): `N = \sum A_i\sigma_i`, `M_y = \sum A_i z_i\sigma_i`,
    `M_z = -\sum A_i y_i\sigma_i`, `V_y = a_y\sum A_i\tau_{xy,i}`, `V_z` alike, `M_x = \sum A_i
    (t_{y,i}\tau_{xy,i} + t_{z,i}\tau_{xz,i}) + G J_{el}\kappa_x`. With ``shear='elastic'``, `V =
    S\gamma` for the strain at the shear centre `(y_s, z_s)`, `\gamma_y^s = \gamma_y - z_s\kappa_x`,
    `\gamma_z^s = \gamma_z + y_s\kappa_x`, whose forces add `y_s V_z - z_s V_y` to the torque.

    **Finite twist** (``twist_axial``): the fibres off the axis lengthen by `\tfrac12 (y^2 + z^2)\kappa_x^2`, and
    their stresses add `\kappa_x\sum A_i (y_i^2 + z_i^2)\sigma_i` to the torque. ``'average'`` replaces `y_i^2 + z_i^2`
    by `\bar r^2 = \sum A_i (y_i^2 + z_i^2)/A` in both, the assumption of Abaqus (Theory Guide, 3.5.2: only the average axial
    strain due to the second-order twist term is kept): the section then stays in uniform tension, and the
    torque is lower by `\tfrac12 E \kappa_x^3 [\sum A_i r_i^4 - A\bar r^4]` in the elastic range. The two are the same for a thin
    circular tube; for open sections the term at each point is the physical one.

    **Strain rate**: ``hardening.vp`` 2 or 3, `\dot\varepsilon = \sqrt{\Delta\varepsilon^2 +
    (\Delta\gamma_{xy}^2 + \Delta\gamma_{xz}^2)/3}/\Delta t`, filtered; 1, the filtered plastic
    strain rate of the previous increment, or without a filter that of the increment itself
    (:func:`implicit_rate`).

    **Temperature** (``thermal``): the flow stress is multiplied by the temperature factor of the hardening at the
    temperature of the start of the increment, as in the shells and solids. Adiabatic, `\Delta T = \eta\,\sigma_y
    \Delta\bar\varepsilon_p/(\rho c_p)` at each point: points do not exchange heat.

    **Failure**: a point whose plastic strain reaches ``eps_max`` loses its stresses for good
    (the elastic section forces scale with the area left); the element is removed when
    ``fail_fraction`` of the area has failed. With ``failure`` a point also fails when its damage `D = \sum
    \Delta\bar\varepsilon_p/\varepsilon_f(\eta, \dot\varepsilon)` reaches 1, with the triaxiality `\eta = \sigma/(3\sigma_{eq})`
    at the end of the increment and the total strain rate above, not filtered.

    **Masses**: `m = \rho A L_0/2` per node. Rotary inertia ``'section'``: `\rho L_0 \max(I_{yy}, I_{zz}, I_{yy}
    + I_{zz})/2`; ``'scaled'``: at least the flexural value and large enough for bending,
    torsion and shear not to limit the time step below `L/c`; ``'radioss'``: that of
    OpenRadioss integrated beams (measured on the rotational kinetic energy of eight elements to 1e-4,
    not in the manual), `I_a = 1.2\, m\, (1.2 L_0)^2 + \rho L_0 I_{max}/2` for `f = A L_0^2/(12 I_{max})
    \ge 1`, else `\Phi\,[1.2\, m (1.2 L_0)^2/12 + \rho L_0 I_{max}/2]` with the factor `\Phi` of
    :class:`~crashproof.explicit.beam.Beam`, and at least `\rho L_0 (I_{yy} + I_{zz})/2`; it is large and
    lowers the bending frequencies of coarse meshes.

    **Time step**: the smallest `2 (\sqrt{1 + \xi^2} - \xi)/\omega` of the modes of the unsupported element with its lumped masses (an upper
    bound of the frequencies of the assembly): axial `\omega^2 = 2 E A/(L m)`, bending `2 E I/(L I_a)`,
    torsion `2 G J/(L I_a)`, shear `S L (2/(m L^2) + 1/(2 I_a))` on the current length; the
    coupling of sections with their centroid off the line of the nodes enters by the ratio of
    the eigenvalues of the initial element with and without it. `\xi` is the damping ratio of the
    mode, `\xi = \omega\,c/(2 K)` for the damping coefficient `c` and the stiffness `K` of its strain; it is
    largest for the shear, whose damping force scales with `E A` and not with `S`. With
    ``rotary_inertia = 'radioss'`` not above `(\sqrt{1 + 2 d^2} - \sqrt 2 d) L/c`, `d = \max(d_m, d_f)` (Reference
    Guide, ``/PROP/TYPE18``).

    **Bulk viscosity**: none by default. The attribute ``b_lin`` above 0 adds that of Abaqus/Explicit, a viscous axial force and bending moments of the
    initial section with its offset (:func:`~crashproof.explicit.line_viscosity.viscous_constants`). It is in the nodal forces only, stays until the
    element is removed, and enters `\xi` of the axial and the bending mode, in an offset section of all modes.

    Limits: no warping stiffness, damage or softening.

    References
    ----------
    - Belytschko, T., Schwer, L. and Klein, M. J., Large displacement, transient analysis of space
      frames, International Journal for Numerical Methods in Engineering, 11(1), 65-84, 1977.
      https://doi.org/10.1002/nme.1620110108
    - Altair Engineering, Radioss Theory Manual, Integrated Beam Elements (TYPE 18), and Reference
      Guide, ``/PROP/TYPE18``, https://help.altair.com/hwsolvers/rad/.
    - Dassault Systemes, Abaqus Analysis User's Guide 2016, 29.3.3, 29.3.5 to 29.3.9; Abaqus Theory Guide 2016,
      3.5.2 "Beam element formulation".
    """

    def __init__(self, conn, section, E, nu, rho, hardening=None, yaxis=None, shear='integrated', scf=None, dm=0., df=0.,
                 rotary_inertia='scaled', section_poisson=0., fail_fraction=1., flow='associated', twist_axial=False,
                 thermal=None, release=None, failure=None, fail_points=None, shear_axes='chord'):
        self.conn = np.asarray(conn, dtype=np.int64).reshape(-1, 2)
        self.ne = ne = len(self.conn)
        self.section = section
        self.E, self.nu, self.rho = float(E), float(nu), float(rho)
        self.G = self.E / (2. * (1. + self.nu))
        self.yaxis = None if yaxis is None else np.asarray(yaxis, float).reshape(ne, 3)
        self.thermal = _check_thermal(hardening, thermal)
        if shear not in ('integrated', 'elastic'):
            raise ValueError(shear)
        if rotary_inertia not in ('scaled', 'section', 'radioss'):
            raise ValueError(rotary_inertia)
        if not 0. < fail_fraction <= 1.:
            raise ValueError('fail_fraction must be in (0, 1]')
        self.hardening, self.shear, self.scf = hardening, shear, scf
        self.dm, self.df = float(dm), float(df)
        self.rotary_inertia, self.section_poisson = rotary_inertia, float(section_poisson)
        self.fail_fraction = float(fail_fraction)
        if flow not in ('associated', 'radial'):
            raise ValueError(flow)
        if twist_axial not in (False, True, 'average'):
            raise ValueError(twist_axial)
        self.flow, self.twist_axial = flow, twist_axial
        self.failure = check_failure(failure, hardening is not None)
        if fail_points is not None and fail_points < 1:
            raise ValueError('fail_points must be at least 1')
        self.fail_points = fail_points
        self.shear_axes = check_axes(shear_axes)
        self.set_release(release)

    #: length of the bulk viscosity over that of the element
    _bv_length = 1.
    #: 0, or for an offset section the factor of the viscosity in the time step of all modes
    _bv_step = 0.

    # -----------------------------------------------------------------------------------------
    def setup(self, solver):
        r"""State tensors on the device of ``solver``, initial triads, inertias and time step

        Parameters
        ----------
        solver : CrashSolver
            The solver (reads ``dev``, ``dtype``, ``nn``, ``X0``, ``rot``).
        """
        dev, dt, ne, sec = solver.dev, solver.dtype, self.ne, self.section
        self.dev, self.dtype, self.nn = dev, dt, solver.nn
        self.c = torch.as_tensor(self.conn, device=dev)
        self._initial_frame(solver)
        tt = lambda a: torch.as_tensor(a, dtype=dt, device=dev)
        z = lambda *k: torch.zeros(ne, *k, dtype=dt, device=dev)
        full = lambda v: torch.full((ne,), float(v), dtype=dt, device=dev)
        self.yf, self.zf, self.Af, self.tyf, self.tzf = (tt(a) for a in (sec.y, sec.z, sec.A, sec.ty, sec.tz))
        self.A, self.Iyy, self.Izz, self.Ixx = full(sec.area), full(sec.Iyy), full(sec.Izz), full(sec.J)
        # about the centroid: transverse shear stiffness and twist
        self._Iyc, self._Izc = sec.Iyy - sec.area * sec.zc ** 2, sec.Izz - sec.area * sec.yc ** 2
        self._Iyp, self._Izp = float(sec.A @ (sec.z - sec.zc) ** 2), float(sec.A @ (sec.y - sec.yc) ** 2)   # points only
        self.F, self.M, self.Fd, self.Md = z(3), z(3), z(3), z(3)
        self.Fel, self.Mel = z(2), z()                    # elastic section shear forces and torque
        self.twist = z()                                  # accumulated twist per length
        self.sigf, self.svf = z(sec.np, 3), z(sec.np, 2)
        if self.thermal is not None:
            self.temp = torch.full((ne, sec.np), self.thermal.t0, dtype=dt, device=dev)
        self.alive = torch.ones(ne, sec.np, dtype=torch.bool, device=dev)
        if self.failure is not None:
            self.damage = z(sec.np)
        self.eint, self.ehg, self.edis, self.edamp = z(), z(), z(), z()
        self.off = torch.ones(ne, dtype=dt, device=dev)
        self.active = torch.ones(ne, dtype=torch.bool, device=dev)
        self._m = self.rho * self.A * self.L0 / 2.
        self._mscale = torch.ones(ne, dtype=dt, device=dev)
        self._Ia = self._rotary(self.L0)
        self._dtc = 1.                                    # for the frequencies in the next call
        self._dtc = self._coupling_factor()
        self._bv_step = float(line_viscosity.product_factor(sec)) if self._offset() >= 1e-9 * math.sqrt(sec.area) else 0.
        line_viscosity.viscous_constants(self, (sec.area, sec.Iyy, sec.Izz, sec.area * sec.zc, -sec.area * sec.yc, -sec.area * sec.yc * sec.zc), self._bv_length)

    def _shear_stiffness(self, L):
        r"""``S_z, S_y``: stiffness of the shears along ``y`` and ``z``"""
        sec, E, out = self.section, self.E, []
        for k, I in ((sec.ky, self._Izp), (sec.kz, self._Iyp)):
            kGA = k * self.G * sec.area
            if self.scf == 0.:
                r = 0.
            elif I < 1e-9 * sec.area ** 2:               # no bending stiffness in this plane
                r = 1e30
            else:
                r = kGA / (12. * E * I) if self.scf is None else self.scf * sec.area / (12. * I)
            out.append(kGA / (1. + r * L * L))
        return out

    def _shear_yz(self, L):
        r"""Stiffness of the shears along ``y`` and ``z``"""
        return self._shear_stiffness(L)

    def _rotary(self, L):
        sec, rho, A = self.section, self.rho, self.section.area
        Imax, Ip = max(sec.Iyy, sec.Izz), sec.Iyy + sec.Izz
        h = 0.5 * rho * L
        if self.rotary_inertia == 'radioss':
            f, cst = A * L * L / (12. * Imax), 1.2 * self.E / self.G
            pmax = cst / f
            pmin = pmax * min(sec.Iyy, sec.Izz) / Imax
            phi = torch.clamp((4. + pmin) / (1. + pmin) / (1. + f), min=1.)
            mL = 1.2 * self._m * (1.2 * L) ** 2
            return torch.where(f < 1., phi * (mL / 12. + h * Imax), mL + h * Imax).maximum(h * Ip)
        if self.rotary_inertia == 'section':
            return h * Ip
        Ia = torch.maximum(h * Imax, h * sec.J * self.G / self.E)
        for S in self._shear_stiffness(L):
            Ia = torch.maximum(Ia, S * rho * L ** 3 / (8. * (self.E - S / A).clamp_min(1e-3 * self.E)))
        return Ia

    def _modes(self, L):
        r"""``(omega^2, 2 xi/omega)`` of the uncoupled deformation modes of the free element of length ``L``"""
        sec, E, G, rho, m, I = self.section, self.E, self.G, self.rho, self._m, self._Ia
        q = math.sqrt(2. * rho)
        # the viscosity is in proportion to the stiffness of a coupled mode, whose frequency is 1 / _dtc times larger
        bv = line_viscosity.axial_ratio(self, L, self._bv_length) / self._dtc
        out = [(2. * E * sec.area / (L * m), self.dm * L * q / math.sqrt(E) + bv),
               (2. * E * max(self._Iyc, self._Izc) / (L * I), self.df * L * q / math.sqrt(E) + bv),
               (2. * G * sec.J / (L * I), self.df * L * q / math.sqrt(G))]
        for S in self._shear_stiffness(L):
            out.append((S * L * (2. / (m * L * L) + 0.5 / I), self.df * sec.area * L * q * math.sqrt(E) / S.clamp_min(1e-300)))
        if self._bv_step > 0. and self.b_lin > 0.:      # offset: the highest mode is viscous, whichever it is without the offset
            out = [(w2, c + bv * (self._bv_step - 1. if k < 2 else self._bv_step)) for k, (w2, c) in enumerate(out)]
        return out

    def _omega2(self, L):
        r"""Largest squared frequency of the uncoupled free element of length ``L``"""
        w = self._modes(L)
        out = w[0][0]
        for v, _ in w[1:]:
            out = torch.maximum(out, v)
        return out

    def _offset(self):
        r"""Largest measure of the coupling of the axial strain and the curvatures, a length"""
        sec = self.section
        return max(abs(sec.yc), abs(sec.zc), abs(sec.Iyz) / sec.area ** 1.5)

    def _coupling_factor(self):
        r"""Time-step factor (<= 1) of the axial-bending-torsion coupling of offset sections"""
        sec, L = self.section, self.L0
        off = self._offset()
        ys, zs = self._shear_centre()
        if max(off, abs(ys), abs(zs)) < 1e-9 * math.sqrt(sec.area):
            return torch.ones_like(L)
        E, G, A, ne = self.E, self.G, sec.area, self.ne
        Sz, Sy = self._shear_stiffness(L)
        # section stiffness for (eps, gy, gz, kx, ky, kz)
        D = torch.zeros(ne, 6, 6, dtype=self.dtype, device=self.dev)
        D[:, 0, 0], D[:, 4, 4], D[:, 5, 5] = E * A, E * sec.Iyy, E * sec.Izz
        D[:, 0, 4] = D[:, 4, 0] = E * A * sec.zc
        D[:, 0, 5] = D[:, 5, 0] = -E * A * sec.yc
        D[:, 4, 5] = D[:, 5, 4] = -E * sec.Iyz
        D[:, 1, 1], D[:, 2, 2] = Sz, Sy
        D[:, 3, 3] = G * sec.J + Sz * zs * zs + Sy * ys * ys
        D[:, 1, 3] = D[:, 3, 1] = -Sz * zs
        D[:, 2, 3] = D[:, 3, 2] = Sy * ys
        # B M^-1 B^T for the free element (diagonal: each strain has its own displacement pattern)
        m, I = self._m, self._Ia
        P = torch.stack((2. / (m * L * L), 2. / (m * L * L) + 0.5 / I, 2. / (m * L * L) + 0.5 / I, 2. / (I * L * L),
                         2. / (I * L * L), 2. / (I * L * L)), 1).sqrt()
        w2 = torch.linalg.eigvalsh(P[:, :, None] * D * P[:, None, :] * L[:, None, None])[:, -1]
        return torch.clamp(torch.sqrt(self._omega2(L) / w2), max=1.)

    def _shear_centre(self):
        if self.shear == 'elastic':
            return getattr(self.section, 'ys', 0.), getattr(self.section, 'zs', 0.)
        return 0., 0.

    def masses(self, scale):
        r"""Lumped masses and rotary inertias of the nodes; see the Notes of the class

        Parameters
        ----------
        scale : (ne,) tensor
            Mass factor of each element (1: no mass scaling).

        Returns
        -------
        m, Ir : (nn,) tensors
            Contributions of the block, in mass and mass times length squared.
        """
        self._mscale = scale
        me, Ie = self._m * scale, self._Ia * scale
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        Ir = torch.zeros_like(m)
        index_add(m, self.c.flatten(), me[:, None].expand(-1, 2).flatten())
        index_add(Ir, self.c.flatten(), Ie[:, None].expand(-1, 2).flatten())
        return m, Ir

    def _dt(self, L):
        dt = torch.full_like(L, math.inf)
        for w2, c in self._modes(L):
            dt = torch.minimum(dt, mode_step(w2, c))
        if self.rotary_inertia == 'radioss':             # not above the element time step of OpenRadioss
            d = math.sqrt(2.) * max(self.dm, self.df) + self.b_lin
            dt = torch.minimum(dt, (math.sqrt(1. + d * d) - d) * L * math.sqrt(self.rho / self.E))
        return self._dtc * dt

    def stable_dt(self):
        r"""Element time steps on the initial geometry (before the safety factor)"""
        return self._dt(self.L0)

    def stable_dt_current(self, s):
        r"""Element time steps on the current length (removed elements: infinite)

        Parameters
        ----------
        s : CrashSolver
            The solver (reads ``X0``, ``u``).

        Returns
        -------
        (ne,) tensor
            Before the safety factor, in the time unit of the model.
        """
        x = s.X0 + s.u
        L = (x[self.c[:, 1]] - x[self.c[:, 0]]).norm(dim=1)
        return torch.where(self.active, self._dt(L), torch.full_like(L, math.inf))

    # -- output -------------------------------------------------------------------------------
    def axial_strain(self, s):
        r"""Logarithmic strain of the line of the nodes

        Parameters
        ----------
        s : CrashSolver
            The solver (not used: the length of the last increment is stored).

        Returns
        -------
        (ne,) tensor
            Dimensionless, tension positive.
        """
        return torch.log(self.Lold / self.L0)

    def peeq(self):
        r"""Largest equivalent plastic strain over the points, (ne,)"""
        return self.svf[:, :, 0].max(1).values

    def failed_fraction(self):
        r"""Failed fraction of the section area (1 for removed elements), (ne,)"""
        f = ((~self.alive).to(self.dtype) @ self.Af) / self.section.area
        return torch.where(self.active, f, torch.ones_like(f))

    def mises(self):
        r"""Largest von Mises stress over the points, (ne,)"""
        return torch.sqrt(self.sigf[:, :, 0] ** 2 + 3. * (self.sigf[:, :, 1:] ** 2).sum(2)).max(1).values

    def line_fields(self):
        r"""Element fields of the outputs (:data:`crashproof.explicit.vtk_out.LINE_FIELDS`)"""
        return dict(SF=self.F, SM=self.M, LE=torch.log(self.Lold / self.L0), FAILED=self.failed_fraction())

    def agent_probes(self, index, Probe):
        r"""History datasets of the run folder (:func:`beam_probes`)

        Parameters
        ----------
        index : int
            Index of the block, part of the names of the datasets.
        Probe : type
            :class:`~crashproof.explicit.agent_output.Probe`.

        Returns
        -------
        list of Probe
        """
        return beam_probes(self, index, Probe, 'beam')

    # -----------------------------------------------------------------------------------------
    def forces(self, s, dt):
        r"""Internal forces and moments at the end of the increment (see the Notes of the class)

        Parameters
        ----------
        s : CrashSolver
            Solver: reads ``X0``, ``u`` (end of the increment) and ``w`` (half step), adds to ``fint`` and ``mint``.
        dt : float
            Increment, in the time unit of the model.
        """
        self._advance(s, dt)

    _state = ('F', 'M', 'Fel', 'Mel', 'twist', 'sigf', 'svf', 'temp', 'alive', 'eint', 'edis', 'off', 'active', 'damage')

    def _points(self, L):
        r"""Coordinates, twist shears, areas and squared radii of the twist strain of the points at length ``L``"""
        y, z, ty, tz, A = self.yf[None], self.zf[None], self.tyf[None], self.tzf[None], self.Af
        if self.section_poisson:
            lam = ((L / self.L0) ** (-self.section_poisson))[:, None]
            y, z, ty, tz, A = lam * y, lam * z, lam * ty, lam * tz, lam * lam * A
        rr = None
        if self.twist_axial:
            rr = y * y + z * z
            if self.twist_axial == 'average':
                rr = (rr * self.Af).sum(1, keepdim=True).expand_as(rr) / self.section.area
        return y, z, ty, tz, A, rr

    def _tangent(self, L):
        r"""Elastic stiffness (ne, 6, 6) of the section for the strains, shears, twist and curvatures"""
        E, G, sec = self.E, self.G, self.section
        if not (self.section_poisson or self.twist_axial) and bool(self.alive.all()):
            return self._tangent_intact(L)
        y, z, ty, tz, A, rr = self._points(L)
        w = self.alive.to(self.dtype) * A
        left = (self.alive.to(self.dtype) @ self.Af) / sec.area
        Sz, Sy = self._shear_stiffness(L)
        z0 = torch.zeros_like(w)
        ex = lambda a: a.expand_as(w)
        tw = z0 if rr is None else rr * self.twist[:, None]
        rows = [(E, (z0 + 1., z0, z0, tw, ex(z), -ex(y)))]
        if self.shear == 'integrated':
            ay, az = (torch.sqrt(S / (G * sec.area))[:, None] for S in (Sz, Sy))
            rows += [(G, (z0, ex(ay), z0, ex(ty), z0, z0)), (G, (z0, z0, ex(az), ex(tz), z0, z0))]
        else:
            rows += [(G, (z0, z0, z0, ex(ty), z0, z0)), (G, (z0, z0, z0, ex(tz), z0, z0))]
        D = torch.zeros(self.ne, 6, 6, dtype=self.dtype, device=self.dev)
        for C, b in rows:
            b = torch.stack(b, 2)
            D = D + C * torch.einsum('ep,epi,epj->eij', w, b, b)
        if self.shear != 'integrated':
            ys, zs = self._shear_centre()
            o, one = torch.zeros_like(L), torch.ones_like(L)
            for S, b in ((Sz, (o, one, o, -zs * one, o, o)), (Sy, (o, o, one, ys * one, o, o))):
                b = torch.stack(b, 1)
                D = D + (S * left)[:, None, None] * b[:, :, None] * b[:, None, :]
        D[:, 3, 3] += G * sec.J_elastic * left
        if rr is not None:                               # tension of the fibres off the axis
            D[:, 3, 3] += (w * rr * self.sigf[:, :, 0]).sum(1).clamp_min(0.)
        return D

    def _tangent_intact(self, L):
        r""":meth:`_tangent` from the section constants: no failed point, constant section, no strain of finite twist"""
        E, G, sec = self.E, self.G, self.section
        A, y, z, ty, tz = sec.A, sec.y, sec.z, sec.ty, sec.tz
        D = np.zeros((6, 6))
        D[0, 0], D[4, 4], D[5, 5] = E * A.sum(), E * (A @ z ** 2), E * (A @ y ** 2)
        D[0, 4], D[0, 5], D[4, 5] = E * (A @ z), -E * (A @ y), -E * (A @ (y * z))
        D[3, 3] = G * (A @ (ty ** 2 + tz ** 2) + sec.J_elastic)
        D = torch.as_tensor(np.triu(D) + np.triu(D, 1).T, dtype=self.dtype, device=self.dev).repeat(self.ne, 1, 1)
        Sz, Sy = self._shear_stiffness(L)
        if self.shear == 'integrated':
            a = float(A.sum()) / sec.area
            D[:, 1, 1], D[:, 2, 2] = Sz * a, Sy * a
            D[:, 1, 3] = D[:, 3, 1] = torch.sqrt(Sz * G / sec.area) * float(A @ ty)
            D[:, 2, 3] = D[:, 3, 2] = torch.sqrt(Sy * G / sec.area) * float(A @ tz)
        else:
            ys, zs = self._shear_centre()
            D[:, 1, 1], D[:, 2, 2] = Sz, Sy
            D[:, 3, 3] += Sz * zs * zs + Sy * ys * ys
            D[:, 1, 3] = D[:, 3, 1] = -Sz * zs
            D[:, 2, 3] = D[:, 3, 2] = Sy * ys
        return D

    def _increment_tangent(self, L, Lm):
        D = self._tangent(Lm)
        if self.shear == 'integrated':                  # strains with the shear factors of Lm, forces with those of L
            q = [torch.sqrt(a / b) for a, b in zip(self._shear_stiffness(L), self._shear_stiffness(Lm))]
            D = torch.cat((D[:, :1], D[:, 1:3] * torch.stack(q, 1)[:, :, None], D[:, 3:]), 1)
        return D

    def _carried(self, L):
        T = torch.cat((self.F, self.M), 1)
        if self.shear == 'integrated':                  # the shear factors a_y, a_z change with the length
            q = [torch.sqrt(a / b) for a, b in zip(self._shear_stiffness(L), self._shear_stiffness(self.Lold))]
            T = torch.cat((T[:, :1], T[:, 1:3] * torch.stack(q, 1), T[:, 3:]), 1)
        return T

    def _section_forces(self, L, Lm, de, dgy, dgz, dk, dt):
        r"""Stresses of the points, section forces, failure and energies of the deformation increments, for elements of
        length ``L`` at the end and ``Lm`` in the middle of the increment; returns the elements active after the increment"""
        act, E, G, sec = self.active, self.E, self.G, self.section
        y, z, ty, tz, A, rr = self._points(L)
        Sz, Sy = self._shear_stiffness(Lm)
        kx = dk[:, 0]
        dep = de[:, None] + z * dk[:, 1:2] - y * dk[:, 2:3]
        g1, g2 = ty * kx[:, None], tz * kx[:, None]
        if self.twist_axial:
            dep = dep + rr * ((self.twist + 0.5 * kx) * kx)[:, None]
            self.twist = self.twist + kx
        integ = self.shear == 'integrated'
        if integ:
            ay, az = torch.sqrt(Sz / (G * sec.area)), torch.sqrt(Sy / (G * sec.area))
            g1, g2 = g1 + (ay * dgy)[:, None], g2 + (az * dgz)[:, None]
        sg = self.sigf + torch.stack((E * dep, G * g1, G * g2), 2)
        live = self.alive & act[:, None]
        h = self.hardening
        if h is not None:
            ep, rate = self.svf[:, :, 0], self.svf[:, :, 1]
            cyc0 = dt < 1e-200                            # cycle 0 of an initial state: no rate
            al = h.alpha(dt)
            if h.c != 0. and h.vp != 1 and not cyc0:
                rate = al * torch.sqrt(dep ** 2 + (g1 ** 2 + g2 ** 2) / 3.) / dt + (1. - al) * rate
            impl = dt if implicit_rate(h) and not cyc0 else None
            q = h.rate_factor((rate if impl is None else 0. * rate).reshape(-1))
            fs, ft, dp, sy = j2_uniaxial_shear(sg[:, :, 0].reshape(-1), (sg[:, :, 1] ** 2 + sg[:, :, 2] ** 2).reshape(-1),
                                               ep.reshape(-1), q, h, E, G, self.flow == 'radial', impl,
                                               soft=None if self.thermal is None else h.thermal_factor(self.temp.reshape(-1)))
            fs, ft, dp, sy = (v.reshape(ep.shape) for v in (fs, ft, dp, sy))
            sg = sg * torch.stack((fs, ft, ft), 2)
            dp = dp * live
            ep = ep + dp
            if h.c != 0. and h.vp == 1 and not cyc0:
                rate = al * dp / dt + (1. - al) * rate
            self.svf = torch.stack((ep, rate), 2)
            self.edis = self.edis + Lm * (sy * dp * A).sum(1)
            if self.thermal is not None:
                self.temp = self.temp + self.thermal.heating(self.rho) * sy * dp
            if self.failure is not None:
                eq = torch.sqrt(sg[:, :, 0] ** 2 + 3. * (sg[:, :, 1] ** 2 + sg[:, :, 2] ** 2)).clamp_min(1e-300)
                tot = torch.sqrt(dep ** 2 + (g1 ** 2 + g2 ** 2) / 3.) / dt if not cyc0 else torch.zeros_like(ep)
                v = [a.reshape(-1) for a in (sg[:, :, 0], eq, dp, ep, tot)]
                D, _, _ = self.failure.evaluate(point_state(*v, dt), self.damage.reshape(-1, 1), live.reshape(-1))
                self.damage = D.reshape(ep.shape)
                self.alive = self.alive & (self.damage < 1.)
            if math.isfinite(h.eps_max) or self.failure is not None:
                self.alive = self.alive & (ep < h.eps_max)
                live = self.alive & act[:, None]
                dead = ((~self.alive).to(self.dtype) @ self.Af) / sec.area
                self.active = act & (dead < self.fail_fraction * (1. - 1e-12))
                if self.fail_points is not None:
                    self.active = self.active & ((~self.alive).sum(1) < self.fail_points)
        sg = sg * live[:, :, None]
        self.sigf = sg
        w = sg * (A[..., None] if A.dim() == 2 else A[None, :, None])
        N, My, Mz = w[:, :, 0].sum(1), (w[:, :, 0] * z).sum(1), -(w[:, :, 0] * y).sum(1)
        Mx = (w[:, :, 1] * ty + w[:, :, 2] * tz).sum(1)
        if self.twist_axial:
            Mx = Mx + self.twist * (w[:, :, 0] * rr).sum(1)
        left = (live.to(self.dtype) @ self.Af) / sec.area
        if integ:
            ay, az = (torch.sqrt(S / (G * sec.area)) for S in self._shear_stiffness(L))
            Vy, Vz = ay * w[:, :, 1].sum(1), az * w[:, :, 2].sum(1)
        else:
            ys, zs = self._shear_centre()
            self.Fel = self.Fel + torch.stack((Sz * (dgy - zs * kx), Sy * (dgz + ys * kx)), 1)
            Vy, Vz = self.Fel[:, 0] * left, self.Fel[:, 1] * left
            Mx = Mx + ys * Vz - zs * Vy
        if sec.J_elastic:
            self.Mel = self.Mel + G * sec.J_elastic * kx
            Mx = Mx + self.Mel * left
        F0, M0 = self.F, self.M
        F, M = torch.stack((N, Vy, Vz), 1), torch.stack((Mx, My, Mz), 1)
        act = self.active
        F, M = F * act[:, None], M * act[:, None]
        self.eint = self.eint + 0.5 * Lm * (((F0 + F) * torch.stack((de, dgy, dgz), 1)).sum(1) + ((M0 + M) * dk).sum(1))
        self.F, self.M = F, M
        self.off = act.to(self.dtype)
        return act
