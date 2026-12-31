r"""
Compiled line blocks (:mod:`crashproof.explicit.fused_line`)
============================================================

:class:`FusedTruss`, :class:`FusedBeam`, :class:`FusedFibreBeam`, :class:`FusedSpring4` and
:class:`FusedSpring13` are :class:`~crashproof.explicit.truss.Truss`, :class:`~crashproof.explicit.beam.Beam`,
:class:`~crashproof.explicit.fibre_beam.FibreBeam`, :class:`~crashproof.explicit.spring.Spring4` and
:class:`~crashproof.explicit.spring.Spring13` whose ``forces`` and ``stable_dt_current`` run in a
compiled extension (``csrc/fex_line.h``, one thread per element, CPU with OpenMP or CUDA) instead of
vectorised torch. :func:`~crashproof.explicit.fused_shell.fuse_model` switches the blocks of a model. The
results equal those of the torch blocks to round-off.

Supported (:func:`why_not` gives the reason when a block is not):

- ``Truss`` with every option: area rules, gap, failure strains, Johnson-Cook or tabulated hardening
  with any rate definition and filter, heating;
- ``Beam`` with every option of the section, elastic and plastic: ``ishear``, ``shear_factors`` and
  ``scf`` (Abaqus B31), ``shear_axes``, ``twist_axial``, strain rate, Johnson-Cook failure; released ends for
  elastic beams with ``shear_axes='chord'`` and without ``twist_axial``;
- ``FibreBeam`` without released ends, all other options;
- ``Spring4`` and ``Spring13``, with and without mass, every law of :class:`~crashproof.explicit.spring.SpringLaw`;
- the joints :class:`~crashproof.explicit.tied_rupture.TiedType2Rupture` and
  :class:`~crashproof.explicit.fastener.Fasteners`, whose compiled versions are in :mod:`crashproof.explicit.fused_joint`.

Not supported: released ends of plastic beams, of beams with ``twist_axial`` or ``shear_axes='section'`` (``*RELEASE`` on
the ``B31`` of Abaqus decks) and of ``FibreBeam``, which are solved by an iteration over the element; subclasses of the blocks and of their materials; other
precisions than ``float64``.

Notes
-----
Each call runs two loops. The element loop updates the state of the block in place and writes the nodal
forces (and moments) of each element, in global axes, into its own rows of ``fe``: (ne, 2, 6), or (ne, 2, 3)
for ``Truss`` and ``Spring4``. The node loop adds the rows to ``solver.fint`` and ``solver.mint`` in the order
of the ``index_add_`` calls of the torch blocks. So the sums do not depend on the
threads and need no atomic operations. The element loop also stores the element time steps, which
``stable_dt_current`` returns at the next increment if ``solver.u`` has not changed since.

The kernels follow the torch blocks line by line. One difference is above round-off of a single
operation: the return mapping of a point stops when that point has converged (relative residual
`10^{-12}`), whereas the torch version iterates until all points of the block have converged.

The kernels run in the device-time mode of the solver and in CUDA graphs: ``forces_dev`` takes the increment
from device memory and replaces no tensor.

References
----------
The formulations are those of the torch blocks; see :class:`~crashproof.explicit.truss.Truss`,
:class:`~crashproof.explicit.beam.Beam`, :class:`~crashproof.explicit.fibre_beam.FibreBeam` and
:class:`~crashproof.explicit.spring.SpringLaw` for the theory and the literature.
"""
import math
import weakref
from types import SimpleNamespace

import numpy as np
import torch

from . import fused_joint as _fj
from . import fused_solid as _fs
from ..ext_build import load_ext
from .beam import Beam
from .beam_sections import BeamSection
from .cohesive_contact import CohesiveContact
from .connector import Connectors
from .device_loads import Derived, FixedSum
from .failure import JohnsonCookFailure
from .fastener import Fasteners
from .fibre_beam import FibreBeam
from .plane_stress import AdiabaticHeating, JohnsonCookHardening
from .spring import Spring4, Spring13, SpringLaw
from .tabulated import TabulatedHardening
from .tied_rupture import TiedType2Rupture
from .truss import Truss

__all__ = ['FusedTruss', 'FusedBeam', 'FusedFibreBeam', 'FusedSpring4', 'FusedSpring13', 'fuse_lines', 'supported',
           'why_not']


def _ext(device):
    r"""Compiled extension module for a device type, built on first use"""
    return load_ext('line_' + ('cuda' if device.type == 'cuda' else 'cpu'))


def _part_reason(o, types, what):
    r"""Reason why a part ``o`` of a block (hardening, heating, failure) keeps it in torch, or ``''``"""
    if o is None:
        return ''
    if type(o) not in types:
        return '%s %s has no compiled version' % (what, type(o).__name__)
    extra = _fs._unknown(o)
    if extra:
        return '%s %s with attributes unknown to the compiled path: %s' % (what, type(o).__name__, ', '.join(sorted(extra)))
    return ''


def why_not(block):
    r"""Reason why a line block has no compiled version

    Parameters
    ----------
    block : object
        Element block.

    Returns
    -------
    str
        Empty if the block has a compiled version.
    """
    for T, F in _FUSED.items():
        if type(block) in (T, F):
            break
    else:
        return 'no compiled version of %s' % type(block).__name__
    if T in (Spring4, Spring13):
        laws = [block.law] if T is Spring4 else block.laws
        return next(('spring law %s has no compiled version' % type(q).__name__ for q in laws if type(q) is not SpringLaw), '')
    if T in (TiedType2Rupture, Fasteners, CohesiveContact, Connectors):
        return _fj.why_not(block)
    r = _part_reason(getattr(block, 'hardening', None), (JohnsonCookHardening, TabulatedHardening), 'hardening') \
        or _part_reason(getattr(block, 'thermal', None), (AdiabaticHeating,), 'heating') \
        or _part_reason(getattr(block, 'failure', None), (JohnsonCookFailure,), 'failure criterion')
    if r:
        return r
    h = getattr(block, 'hardening', None)
    if type(h) is TabulatedHardening and h.nrate > _fs.MAXRATE:
        return 'tabulated hardening with more than %d curves' % _fs.MAXRATE
    if T is FibreBeam and type(block.section) is not BeamSection:
        return 'section %s has no compiled version' % type(block.section).__name__
    if getattr(block, 'release', None) is not None:
        if T is FibreBeam:
            return 'released ends of FibreBeam are iterated in torch'
        if block.plastic or block.twist_axial or block.shear_axes != 'chord':
            return "released ends of a plastic Beam, or with twist_axial or shear_axes='section', are iterated in torch"
    return ''


def supported(block):
    r"""Whether a line block has a compiled version

    Parameters
    ----------
    block : object
        Element block.

    Returns
    -------
    bool
        ``True`` if :func:`why_not` is empty.
    """
    return why_not(block) == ''


def _material_params(b, dev):
    r"""Settings of the hardening and heating of ``b`` (``line_material``, ``csrc/fex_line_bind.h``) and
    its curves, a tensor on ``dev``"""
    h, th = b.hardening, b.thermal
    none = torch.zeros(0, dtype=torch.float64, device=dev)
    if h is None:
        return [0.] * (24 + 2 * _fs.MAXRATE + 1 + 5), none
    tab, tabh = none, type(h) is TabulatedHardening
    nrate, rates, off = 0, [0.] * _fs.MAXRATE, [0] * (_fs.MAXRATE + 1)
    if tabh:
        tab, (nrate, rates, off) = _fs._hardening_buffer(SimpleNamespace(h=h), dev)
    nofilt = h.fcut is None or math.isinf(h.fcut)
    p = [1, b.E, b.nu, b.rho, b.G, 0., 0., 0., 0, 1 if nofilt else 0, 60, 1e-12, 1 if tabh else 0]
    if tabh:
        p += [h.a, 0., 1., h.eps_max, math.inf, h.c, 1., 1, h.vp, nrate, 1 if h.log_interp else 0]
    else:
        p += [h.a, h.b, h.n, h.eps_max, h.sig_max, h.c, h.eps_dot0, h.icc, h.vp, 0, 0]
    p += rates + off
    if th is None:
        return p + [0, 0., 0., 1., 0.], tab
    return p + [1, h.m, h.t_ref, h.t_melt, th.heating(b.rho)], tab


class _FusedLineMixin:
    r"""``setup``, ``forces`` and ``stable_dt_current`` of the compiled line blocks"""
    _moments = True      # rows of fe with moments

    def setup(self, solver):
        r"""Create the state tensors (torch block ``setup``) and the compiled block on the device of ``solver``

        Parameters
        ----------
        solver : CrashSolver
            The solver (reads ``dev``, ``dtype``, ``nn``, ``X0``, ``rot``).

        Raises
        ------
        NotImplementedError
            For a block without compiled version or a dtype other than ``torch.float64``.
        """
        r = why_not(self)
        if r:
            raise NotImplementedError('%s: %s' % (type(self).__name__, r))
        if solver.dtype != torch.float64:
            raise NotImplementedError('the compiled line blocks work in float64')
        super().setup(solver)
        self._bind()

    def _bind(self):
        r"""Compiled block on the state tensors of the block"""
        dev, f64 = self.dev, dict(dtype=torch.float64, device=self.dev)
        self.fe = torch.zeros(self.ne, 2, 6 if self._moments else 3, **f64)
        self.dte = torch.full((self.ne,), math.inf, **f64)
        self._T, name, p = self._tensors(self._rows(), torch.zeros(0, **f64))
        self._blk = getattr(_ext(dev), name)(self._T, [float(x) for x in p])
        self._u_ref, self._u_ver = None, -1

    def _rows(self):
        r"""Connectivity, block nodes and the rows ``2 e + a`` of ``fe`` that act on each, in the order of the torch block"""
        return _fs._csr(self.conn, self.dev)

    def _state_tensors(self, names):
        r"""The attributes ``names``, made contiguous so that they share their memory with the kernel"""
        for k in names:
            setattr(self, k, getattr(self, k).contiguous())
        return [getattr(self, k) for k in names]

    def _common(self, csr):
        r"""Tensors and settings that the two-node beams share (``LineBase``, ``csrc/fex_line_bind.h``)"""
        T = csr + self._state_tensors(('A', 'Iyy', 'Izz', 'Ixx', 'L0', 'triad', 'Lold', 'F', 'M', 'Fd', 'Md', 'eint', 'edis',
                                       'edamp', 'off', 'active')) + [self.fe, self.dte]
        E, G, rho = self.E, self.G, self.rho
        return T, [self.ne, E, G, rho, self.dm, self.df, math.sqrt(2. * E * rho), math.sqrt(2. * G * rho)]

    def _tilt_tensor(self, none):
        r"""Shear strains ``gam`` of the section axes, after the state of a beam block; ``none`` with ``shear_axes='chord'``"""
        return self._state_tensors(('gam',)) if self.gam is not None else [none]

    def _viscosity(self, none):
        r"""Tensors of the bulk viscosity, the last three of a truss or beam block (``viscous_tensors``, ``csrc/fex_line_bind.h``)"""
        return [none] * 3 if self._kbv is None else self._state_tensors(('_kbv', '_qbv', 'evd'))

    def _nodes(self, s):
        r"""Node arrays of the kernel call"""
        a = (s.X0.contiguous(), s.u.contiguous())
        return a + ((s.w.contiguous(), s.fint, s.mint) if self._moments else (s.fint,))

    def _stamp(self, u):
        self._u_ref, self._u_ver = weakref.ref(u), u._version

    def restored(self, solver):
        r"""After :func:`~crashproof.explicit.restart.load_restart`: the element time steps of the last
        :meth:`forces` call are evaluated again on the restored geometry

        Parameters
        ----------
        solver : CrashSolver
            The solver (not used).
        """
        self._u_ref, self._u_ver = None, -1

    def forces(self, s, dt):
        r"""Internal forces at the end of the increment, compiled (see ``forces`` of the torch block)

        Parameters
        ----------
        s : CrashSolver
            Solver: reads ``X0``, ``u`` and, for beams, ``w``; adds to ``fint`` (and ``mint``).
        dt : float
            Increment, in the time unit of the model.
        """
        h = getattr(self, 'hardening', None)
        self._blk.forces(*self._nodes(s), float(dt), float(h.alpha(dt)) if h is not None else 1.)
        self._stamp(s.u)

    def forces_dev(self, s, dt):
        r""":meth:`forces` in the device-time mode of the solver, without synchronisation

        Parameters
        ----------
        s : CrashSolver
            Solver, as in :meth:`forces`.
        dt : scalar tensor
            Increment on the device, in the time unit of the model.
        """
        h = getattr(self, 'hardening', None)
        self._blk.forces_dev(*self._nodes(s), torch.stack([dt, torch.ones_like(dt) if h is None
                                                           else _fs._hardening_alpha(h, dt)]))
        self._stamp(s.u)

    def _stable_dt_compiled(self, s):
        r"""Element time steps on the current length (removed elements: infinite)

        Parameters
        ----------
        s : CrashSolver
            The solver (reads ``X0``, ``u``).

        Returns
        -------
        (ne,) tensor
            Before the safety factor, in the time unit of the model. The values of the last
            :meth:`forces` call if ``s.u`` is unchanged since.

        Notes
        -----
        The method ``stable_dt_current`` of the classes whose torch block has one. ``Spring4`` with a mass has none, because its step is constant:
        with it, :class:`~crashproof.explicit.failure.TimeStepErosion` would delete compiled springs and leave those in torch.
        """
        u = s.u
        ref = self._u_ref() if self._u_ref is not None else None
        if not (u is ref and u._version == self._u_ver):
            self._blk.dt(s.X0.contiguous(), u.contiguous())
            self._stamp(u)
        return self.dte


class FusedTruss(_FusedLineMixin, Truss):
    r""":class:`~crashproof.explicit.truss.Truss` with compiled forces and time steps

    Notes
    -----
    Parameters, state and results are those of the torch block; see the module notes.
    """
    stable_dt_current = _FusedLineMixin._stable_dt_compiled
    _moments = False

    def _tensors(self, csr, none):
        r"""Tensors, class name and settings of the compiled block (``TrussBase``, ``csrc/fex_line_bind.h``)"""
        mat, tab = _material_params(self, self.dev)
        T = csr + self._state_tensors(('A', 'gap', 'L0')) + [tab] + self._state_tensors(
            ('Lold', 'area_now', 'F', 'stress', 'epsp', 'rate', 'eint', 'edis'))
        T += self._state_tensors(('temp',)) if self.thermal is not None else [none]
        T += self._state_tensors(('active',)) + [self.fe, self.dte] + self._viscosity(none)
        area = ('poisson', 'incompressible', 'constant').index(self.area_rule)
        return T, 'TrussBlock', [self.ne, area, 0 if self.hardening is None else 1, self.E, self.nu, self.G, self.eps_t,
                                 self.eps_c, math.sqrt(self.E / self.rho)] + mat + [self.b_lin]


class FusedBeam(_FusedLineMixin, Beam):
    r""":class:`~crashproof.explicit.beam.Beam` with compiled forces and time steps

    Notes
    -----
    Parameters, state and results are those of the torch block; see the module notes. Released ends of a
    linear beam are solved in closed form, as in the torch block.
    """
    stable_dt_current = _FusedLineMixin._stable_dt_compiled

    def _tensors(self, csr, none):
        r"""Tensors, class name and settings of the compiled block (``BeamBase``, ``csrc/fex_line_bind.h``)"""
        T, p = self._common(csr)
        T += self._state_tensors(('epsp',))
        T += self._state_tensors(('twist',)) if self.twist_axial else [none]
        T += self._state_tensors(('damage',)) if self.failure is not None else [none]
        T += [none if self.release is None else torch.as_tensor(self.release.reshape(-1, 6), dtype=torch.float64,
                                                                device=self.dev).contiguous()]
        k = self.shear_factors
        shear = self.ishear if k is None else (2 if self.scf is None else 3)
        p += [1 if self.plastic else 0, 1 if self.twist_axial else 0, shear, self.icc, 0 if self.failure is None else 1,
              0 if self.release is None else 1, self.ya, self.hb, self.hn, self.eps_max, self.sig_max, self.hc,
              self.eps_dot0] + ([0., 0.] if k is None else list(k))
        p += [0. if self.scf is None else self.scf, math.sqrt(self.E / self.rho)]
        f = self.failure
        p += [0.] * 9 if f is None else list(f.d) + [f.eps_dot0, f.epsf_min, 0., 1., 0.]
        return T + self._tilt_tensor(none) + self._viscosity(none), 'BeamBlock', p + [1 if self.rotary_inertia == 'section' else 0, self.b_lin]


class FusedFibreBeam(_FusedLineMixin, FibreBeam):
    r""":class:`~crashproof.explicit.fibre_beam.FibreBeam` with compiled forces and time steps

    Notes
    -----
    Parameters, state and results are those of the torch block; see the module notes. The kernel passes
    once over the points of an element.
    """
    stable_dt_current = _FusedLineMixin._stable_dt_compiled

    def _tensors(self, csr, none):
        r"""Tensors, class name and settings of the compiled block (``FibreBase``, ``csrc/fex_line_bind.h``)"""
        sec, h, f, E, G = self.section, self.hardening, self.failure, self.E, self.G
        T, p = self._common(csr)
        mat, tab = _material_params(self, self.dev)
        rr = self.yf ** 2 + self.zf ** 2
        if self.twist_axial == 'average':
            rr = ((rr * self.Af).sum() / sec.area).expand_as(rr)
        T += [torch.stack((self.yf, self.zf, self.Af, self.tyf, self.tzf, rr), 1).contiguous(), tab]
        T += self._state_tensors(('_m', '_Ia', '_dtc', 'sigf', 'svf', 'alive'))
        T += self._state_tensors(('temp',)) if self.thermal is not None else [none]
        T += self._state_tensors(('damage',)) if f is not None else [none]
        T += self._state_tensors(('Fel', 'Mel', 'twist'))
        kGA, rs = [], []
        for k, I in ((sec.ky, self._Izp), (sec.kz, self._Iyp)):        # as _shear_stiffness of the torch block
            kGA.append(k * G * sec.area)
            if self.scf == 0.:
                rs.append(0.)
            elif I < 1e-9 * sec.area ** 2:
                rs.append(1e30)
            else:
                rs.append(kGA[-1] / (12. * E * I) if self.scf is None else self.scf * sec.area / (12. * I))
        check = h is not None and (math.isfinite(h.eps_max) or f is not None)
        ys, zs = self._shear_centre()
        p += [sec.np, 0 if h is None else 1, 1 if self.shear == 'integrated' else 0, 1 if self.flow == 'radial' else 0,
              1 if self.twist_axial else 0, 1 if check else 0, 0 if f is None else 1, self.fail_points or 0,
              1 if self.rotary_inertia == 'radioss' else 0, sec.area, sec.J, sec.J_elastic, self.section_poisson,
              self.fail_fraction, ys, zs, max(self._Iyc, self._Izc)] + kGA + rs
        p += [0.] * 6 + [1., 0.] if f is None else list(f.d) + [f.eps_dot0, f.epsf_min, 1., 0.]
        return T + self._tilt_tensor(none) + self._viscosity(none), 'FibreBlock', p + mat + [self._bv_step, self.b_lin]


class _FusedSpring(_FusedLineMixin):
    r"""What the two compiled springs share: laws, state and node arrays"""
    _state = ('f', 'fep', 'dp', 'dp2', 'd')

    def _rows(self):
        r"""See the mixin; the torch springs add the rows of all first nodes, then those of the second ones"""
        c = np.asarray(self.conn)[:, :2]
        csr = _fs._csr(c.T.reshape(-1, 1), self.dev)
        order = csr[3]
        return [torch.as_tensor(np.ascontiguousarray(c), dtype=torch.int32, device=self.dev), csr[1], csr[2],
                2 * (order % self.ne) + order // self.ne]

    def _nodes(self, s):
        r"""Node arrays of the kernel call"""
        return tuple(x.contiguous() for x in (s.X0, s.u, s.v, s.w)) + (s.fint, s.mint)

    def _spring_tensors(self, csr, ey, laws, step):
        r"""Tensors, class name and settings of the compiled block (``SpringBase``, ``csrc/fex_line_bind.h``)"""
        tab, p = [], [self.ne, len(laws), self.mass] + step
        for q in laws:
            c = q.p
            curves = [c.fct, c.fct2, c.fct3]
            n, o = [0 if x is None else len(x[0]) for x in curves], []
            for x in curves:
                o.append(len(tab))
                tab += [] if x is None else np.concatenate(x).tolist()
            p += [1 if q.linear else 0, c.H] + n + o + [c.K, c.C, c.A, c.B, c.D, c.E, c.F, c.Ascale, c.dmin, c.dmax, q.Ku]
        self.st.update((k, self.st[k].contiguous()) for k in self._state)
        self._share()
        T = csr + self._state_tensors(('L0', 'xl0')) + [torch.tensor(tab, dtype=torch.float64, device=self.dev)]
        return T + [self.st[k] for k in self._state] + [ey] + self._state_tensors(('eint', 'active')) + [self.fe, self.dte], 'SpringBlock', p

    def _share(self):
        r"""The attributes of the torch block that are entries of the state dictionary"""

    # springs without mass: the time step of the torch block, with index lists made once
    def _lists(self):
        r"""Index lists of the time step of springs without mass (see :meth:`_node_sums`), not in restart files"""
        q = self.__dict__.get('_dtlists')
        if q is None:
            q = self._dtlists = Derived(sums={}, bounds=_fj.NodeBounds(
                self._dtconn, self.nn, lambda b: b is self or getattr(b, 'massless', False)))
        return q

    def _lam_nodes(self, solver):
        r"""Largest element eigenvalue bound `(2/\Delta t_e)^2` of the other blocks at the nodes of the springs, (nn,)"""
        J = _fj.joint_sum(solver)
        return self._lists().bounds(solver) if J is None else J.nodal(solver, springs=False)

    def _node_sums(self, blocks, names):
        r"""Largest, over the two nodes of each spring, of the sums of the attributes ``names`` over the springs of ``blocks``
        at the node, in the order of the sums of the torch block"""
        sums, key = self._lists().sums, (names, tuple(b.ne for b in blocks))
        if key not in sums:
            nd, inv = torch.unique(self._dtconn, return_inverse=True)
            idx, rows = [], []
            n = 0
            for b in blocks:                                   # rows of the first nodes, then those of the second ones
                j = torch.searchsorted(nd, b._dtconn.T.reshape(-1).contiguous()).clamp(max=len(nd) - 1)
                hit = torch.nonzero(nd[j] == b._dtconn.T.reshape(-1)).reshape(-1)
                idx.append(j[hit])
                rows.append(n + hit % b.ne)
                n += b.ne
            sums[key] = torch.cat(rows), FixedSum(torch.cat(idx), len(nd)), inv
        rows, add, inv = sums[key]
        out = []
        for name in names:
            v = []
            for b in blocks:
                k = getattr(b, name)
                v.append(b.active.to(self.dtype) * k)
            out.append(add(torch.cat(v).index_select(0, rows))[inv].max(1).values)
        return tuple(out)

    def _sums(self):
        r"""As the torch block, with fixed index lists"""
        return self._node_sums([b for b in self._solver.model.blocks if getattr(b, 'massless', False) and hasattr(b, '_dtconn')],
                               ('_kdt', '_cdt'))

    def restored(self, solver):
        r"""After :func:`~crashproof.explicit.restart.load_restart`: the state read goes to the memory of the kernel

        Parameters
        ----------
        solver : CrashSolver
            The solver (not used).
        """
        for k, t in zip(self._state, self._T[7:12]):       # the restart leaves _T alone
            if self.st[k] is not t:
                t.copy_(self.st[k])
                self.st[k] = t
        self._share()
        super().restored(solver)


class FusedSpring4(_FusedSpring, Spring4):
    r""":class:`~crashproof.explicit.spring.Spring4` with compiled forces and time steps

    Notes
    -----
    Parameters, state and results are those of the torch block; see the module notes.
    """
    _moments = False

    def _tensors(self, csr, none):
        r"""See :meth:`_spring_tensors`"""
        q = self._law
        self.__dict__.pop('_dtlists', None)
        return self._spring_tensors(csr, none, [q], [0., q.kdt, q.p.C, 0., 0., 0., 0.])

    def _share(self):
        super()._share()
        self.f, self.dl = self.st['f'][:, 0], self.st['d'][:, 0]


class FusedSpring13(_FusedSpring, Spring13):
    r""":class:`~crashproof.explicit.spring.Spring13` with compiled forces and time steps

    Notes
    -----
    Parameters, state and results are those of the torch block; see the module notes.
    """
    stable_dt_current = _FusedLineMixin._stable_dt_compiled

    def _tensors(self, csr, none):
        r"""See :meth:`_spring_tensors`; time step as ``Spring13._dt``"""
        k, c = [q.kdt for q in self._laws], [q.p.C for q in self._laws]
        self._state_tensors(('ey',))
        self.__dict__.pop('_dtlists', None)
        return self._spring_tensors(csr, self.ey, self._laws, [self.inertia, max(k[:3]), max(c[:3]), max(k[3:]), max(k[1:3]),
                                                               max(c[3:]), max(c[1:3])])

    def _share(self):
        super()._share()
        self.f, self.d = self.st['f'], self.st['d']

    def _rot_sums(self):
        r"""As the torch block, with fixed index lists"""
        return self._node_sums([b for b in self._solver.model.blocks if isinstance(b, Spring13) and b.massless and hasattr(b, '_krdt')],
                               ('_krdt', '_crdt'))


_FUSED = {Truss: FusedTruss, Beam: FusedBeam, FibreBeam: FusedFibreBeam, Spring4: FusedSpring4, Spring13: FusedSpring13,
          TiedType2Rupture: _fj.FusedTiedType2Rupture, Fasteners: _fj.FusedFasteners,
          CohesiveContact: _fj.FusedCohesiveContact, Connectors: _fj.FusedConnectors}


def fuse_lines(model, strict=False):
    r"""Switch the trusses, beams, springs, connectors, fasteners, ties with rupture and cohesive interfaces of a model to their compiled versions, in place

    Parameters
    ----------
    model : CrashModel
        Model, before the solver is created.
    strict : bool, optional
        Raise ``NotImplementedError`` for a block of these types (``Truss``, ``Beam``, ``FibreBeam``, ``Spring4``,
        ``Spring13``, ``Fasteners``, ``TiedType2Rupture``, ``CohesiveContact``, ``Connectors``) without compiled version. Default ``False``: such blocks stay in torch.

    Returns
    -------
    n : int
        Number of blocks switched.
    kept : list of (int, str, str)
        The blocks of these types that stay in torch: index in ``model.blocks``, class name and reason.
    """
    n, kept = 0, []
    for i, b in enumerate(model.blocks):
        if type(b) not in _FUSED:
            continue
        r = why_not(b)
        if not r:
            b.__class__ = _FUSED[type(b)]
            n += 1
        elif strict:
            raise NotImplementedError('block %d (%s): %s' % (i, type(b).__name__, r))
        else:
            kept.append((i, type(b).__name__, r))
    return n, kept
