r"""
Compiled tied interface (:mod:`crashproof.explicit.fused_tied`)
===============================================================

:class:`FusedTiedType2` is :class:`~crashproof.explicit.tied.TiedType2` (kinematic tied
interface, OpenRadioss ``/INTER/TYPE2``, Abaqus ``*TIE`` as read by
:func:`~crashproof.explicit.from_abaqus.from_abaqus`) whose per-increment updates
(``update_velocity``, ``update_acceleration``, ``reactions``) run in the compiled rigid-body
extension (``csrc/fex_tied.h``, CPU or CUDA) without host synchronisation: the torch class reads
the interface force and the ``/TH/INTER`` sums back to the host every increment and takes the
increment as a float, which kept tied models out of the device-time mode of
:class:`~crashproof.explicit.solver.CrashSolver` and its CUDA graphs. The set-up (projection,
mass and inertia transfer) is the torch one.

The formulas and their order are those of :class:`TiedType2`: one thread per secondary node
for the velocities, the net forces, the offsets and the normal/tangential parts; one thread
per main node for the transferred force, moment and inertia, summed over the (secondary node,
corner) entries of that node in increasing order of the flat index ``k i + j`` (``k`` main nodes in a row: 4, or those of ``average``) from zero (the
order of ``index_add_`` in the torch class), then the main-node accelerations; one thread per
secondary node for the interpolated accelerations. The interface sums (``force`` and the
normal/tangential sums of the impulses) run over the secondary nodes in a fixed order (CPU: node
order; CUDA: one block reduction), so they are deterministic; they differ from the torch sums
in round-off only. No atomic operations.

Supported (:func:`why_not` gives the reason otherwise): every :class:`TiedType2` (exactly that
class) without ``rupture``, in float64. The rupture (:class:`~crashproof.explicit.tied.TieRupture`)
releases nodes and moves masses at run time; such interfaces stay in torch (and then the model
runs in the default mode).

The increment is passed in a device tensor ``[dt]`` filled from a Python number or copied from
the device scalar of the device-time mode. The attributes ``force`` and ``impulse`` read the
device sums (one synchronisation per read); ``fsec`` and ``msec`` are the device tensors of the
last increment, as in the torch class.
"""
import functools

import numpy as np
import torch

from .fused_rigid import _ext
from .tied import TiedType2

__all__ = ['FusedTiedType2', 'fuse_ties', 'why_not']


@functools.lru_cache(maxsize=None)
def _none(device):
    r"""The empty tensor of a device, for the arguments of the kernels that a tie does not have: making one takes longer than a call for a small tie"""
    return torch.zeros(0, dtype=torch.float64, device=device)


def why_not(tie):
    r"""Reason why the tied interface ``tie`` has no compiled version, ``''`` if it has

    Parameters
    ----------
    tie : object
        Kinematic hook of ``model.rigid``.

    Returns
    -------
    str
    """
    if type(tie) not in (TiedType2, FusedTiedType2):
        return '%s is not a TiedType2' % type(tie).__name__
    if tie.rupture is not None:
        return 'tied interface %s with rupture (TieRupture) has no compiled version' % tie.name
    return ''


class FusedTiedType2(TiedType2):
    r""":class:`~crashproof.explicit.tied.TiedType2` with compiled per-increment updates (same
    parameters; ``rupture`` must be ``None``); see the module docstring

    Notes
    -----
    With the shape functions `H_j`, `H^{(2)}_j` of the projection, the offset
    `d = x_s - \sum_j H_j x_j`, the net force `f_s` and moment `m_s` of the secondary node and
    the masses of the solver (main nodes include `H^{(2)}_j m_s`), the compiled increment does,
    as :class:`TiedType2`:

    - velocities: `v_s = \sum_j H_j v_j + (c_1\,\theta \times d + c_2\,\theta\times(\theta\times
      d))/\Delta t`, `\theta = \Delta t \sum_j H_j \omega_j` (Rodrigues coefficients `c_1`,
      `c_2`, series below `|\theta|^2 = 10^{-8}`), `\omega_s = \sum_j H_j \omega_j`;
    - main nodes `q`: `F_q = \sum_{(s, j): n_{sj} = q} H_j f_s`, `a_q \mathrel{+}= F_q / m_q`;
      with rotations `M_q = \sum H_j r_j (m_s + d \times f_s)`,
      `I_q = I_q^{base} + \sum H^{(2)}_j r_j (I_s + |d|^2 m_s)`,
      `\dot\omega_q = (m_q^{net} + M_q) / I_q`, `M_q` and the sum in `I_q` including those of the ties
      before this one in ``model.rigid`` that have `q` as main node;
    - secondary nodes: `a_s = \sum_j H_j a_j + \dot{\bar\omega} \times d`,
      `\dot\omega_s = \dot{\bar\omega} = \sum_j H_j \dot\omega_j`;
    - reactions of prescribed main dofs `r_q \mathrel{-}= F_q` (`M_q`), and the impulses
      `\mathrm{impulse} \mathrel{+}= \Delta t\,(\sum_s (f_s\cdot n) n, \sum_s f_s - (f_s\cdot n) n)`
      with the unit normal `n` of the segment from its diagonals (current geometry).

    (`r_j` is 1 at main nodes with rotations and `H_j \ne 0`.)

    References
    ----------
    As :class:`~crashproof.explicit.tied.TiedType2` (Radioss Theory Manual, "Tied Interface
    (TYPE2)").
    """

    # output attributes of the torch class as views of the device sums
    @property
    def force(self):
        r"""Sum of the secondary forces of the last increment, (3,) ndarray (one
        synchronisation)"""
        s = self.__dict__.get('_sums')
        return self.__dict__.get('_force_np', np.zeros(3)) if s is None else s[:3].cpu().numpy()

    @force.setter
    def force(self, value):
        self.__dict__['_force_np'] = np.asarray(value, float)

    @property
    def impulse(self):
        r"""Time integral of the normal (0-2) and tangential (3-5) sums, (6,) ndarray (one
        synchronisation)"""
        s = self.__dict__.get('_imp')
        return self.__dict__.get('_imp_np', np.zeros(6)) if s is None else s.cpu().numpy()

    @impulse.setter
    def impulse(self, value):
        s = self.__dict__.get('_imp')
        if s is None:
            self.__dict__['_imp_np'] = np.asarray(value, float)
        else:
            s.copy_(torch.as_tensor(np.asarray(value, float), dtype=s.dtype))

    @property
    def _fn_ft(self):
        s = self.__dict__.get('_sums')
        return self.__dict__.get('_fnft_np', np.zeros(6)) if s is None else s[3:].cpu().numpy()

    @_fn_ft.setter
    def _fn_ft(self, value):
        self.__dict__['_fnft_np'] = np.asarray(value, float)

    def setup(self, solver):
        r"""Torch set-up (:meth:`TiedType2.setup`), then the arrays of the compiled updates

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Raises
        ------
        NotImplementedError
            With ``rupture`` or a dtype other than ``torch.float64``.
        """
        r = why_not(self)
        if r:
            raise NotImplementedError('FusedTiedType2: ' + r)
        if solver.dtype != torch.float64:
            raise NotImplementedError('the compiled tied interface works in float64')
        super().setup(solver)
        dev = solver.dev
        f64 = dict(dtype=torch.float64, device=dev)
        i32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int32, device=dev)
        seg = self.seg.cpu().numpy()
        flat = seg.reshape(-1)
        order = np.argsort(flat, kind='stable')          # entries of each node, increasing
        n = None
        if self.average is not None:                      # rows of different length, the unused places at their end
            n = np.maximum((self.H.cpu().numpy() != 0.).cumsum(1).argmax(1) + 1, 1)
            order = order[order % seg.shape[1] < n[order // seg.shape[1]]]
        mn, counts = np.unique(flat[order], return_counts=True)
        self._len32, self._face32 = i32(np.zeros(0) if n is None else n), i32(self.face_seg.cpu().numpy())
        self._sec32, self._seg32 = i32(self.sec.cpu().numpy()), i32(seg)
        self._mn32, self._qptr, self._qent = i32(mn), i32(np.concatenate(([0], np.cumsum(counts)))), i32(order)
        self._Hc, self._H2c = self.H.to(**f64).contiguous(), self.H2.to(**f64).contiguous()
        ns = len(self._sec32)
        e = torch.zeros(0, **f64)
        self._rotc = (2 if self.free_rotation else 1) if self.rotc else 0
        self._rmaskc = self.rmask.to(**f64).contiguous() if self.rotc else e
        self._msc, self._Isc = self.ms.to(**f64).contiguous(), self.Is.to(**f64).contiguous()
        self.fsec = torch.zeros(ns, 3, **f64)
        self.msec = torch.zeros(ns, 3, **f64)
        z3 = lambda: torch.zeros(ns, 3, **f64) if self.rotc else e
        self._dsec, self._mom = z3(), z3()
        self._Ins = torch.zeros(ns, **f64) if self.rotc else e
        self._fnft = torch.zeros(ns, 6, **f64)
        self._Fm = torch.zeros(solver.nn, 3, **f64)
        self._Mm = torch.zeros(solver.nn, 3, **f64)
        self._sums = torch.zeros(9, **f64)
        self._imp = torch.zeros(6, **f64)
        self._dtv = torch.zeros(1, **f64)
        self._ke0 = torch.zeros((), **f64)
        for name in ('_force_np', '_imp_np', '_fnft_np'):
            self.__dict__.pop(name, None)
        for t in (solver.mass, solver.Ir):
            if not t.is_contiguous():
                raise ValueError('fused tied interface: solver masses must be contiguous')

    def _tie(self, s, shares=False):
        e = _none(self._Fm.device)
        Irb = self.Ir_base.contiguous() if self.rotc else e
        if self.rotc:
            self.Ir_base = Irb
        return [self._sec32, self._seg32, self._Hc, self._H2c, self._rmaskc, self._msc, self._Isc, self._mn32,
                self._qptr, self._qent, Irb, self.fsec, self.msec, self._dsec, self._mom, self._Ins,
                self._fnft, self._Fm, self._Mm, self._sums, self._imp, s.mass, s.Ir, s.presc.contiguous(),
                self._Iadd if self.rotc else e, *(self._shares(s, e) if shares else (e, e)),
                *(self._received(e) if shares else (e, e, e)), e if self._arm is None else self._arm, self._face32, self._len32]

    def _received(self, e):
        r"""Forces, moments (nn, 3) and inertias (nn,) that the ties hanging on this one moved to the nodes"""
        F = M = I = None
        for t in self._up:
            F, M = (t._Fm, t._Mm) if F is None else (F + t._Fm, M + t._Mm)
            if t.rotc:
                I = t._Iadd if I is None else I + t._Iadd
        return tuple(e if q is None else q.contiguous() for q in (F, M, I))

    def _shares(self, s, e):
        r"""Moments (nn, 3) and inertias (nn,) that the ties before this one move to the nodes (empty
        tensors without such ties)"""
        M = I = None
        for t in self._before(s):
            M, I = (t._Mm, t._Iadd) if M is None else (M + t._Mm, I + t._Iadd)
        return (e, e) if M is None else (M.contiguous(), I.contiguous())

    @staticmethod
    def _node(s, a=None, wd=None):
        e = _none(s.u.device)
        c = lambda t: e if t is None else t.contiguous()
        return [c(s.X0), c(s.u), s.v, s.w, c(s.fext), c(s.fcont), c(s.fint), c(s.mext), c(s.mcont), c(s.mint),
                s.rot.contiguous(), c(a), c(wd), c(s.rf), c(s.rm)]

    def _set_dt(self, dt):
        if isinstance(dt, torch.Tensor):
            self._dtv.copy_(dt.reshape(1))
        else:
            self._dtv.fill_(0. if dt is None else float(dt))

    def update_velocity(self, solver, dtavg=None, dt=None):
        r"""As :meth:`TiedType2.update_velocity`, compiled (``dt`` a number or a device scalar)

        Parameters
        ----------
        solver : CrashSolver
            The solver; ``v`` and ``w`` of the secondary nodes are changed in place.
        dtavg : float, optional
            Mean time increment (interface of the kinematic hooks). Not used.
        dt : float or 0-d tensor, optional
            Time increment, in the time unit of the model. Default ``None``: the offsets do not
            turn.
        """
        self._set_dt(dt)
        for t in (solver.v, solver.w):
            if not t.is_contiguous():
                raise ValueError('fused tied interface: solver velocities must be contiguous')
        _ext(solver.dev).tie_velocity(self._tie(solver), self._node(solver), self._rotc, self._dtv)
        self._dt = 0. if dt is None else dt
        self._turn_arm(solver)
        for t in reversed(self._up):
            t.update_velocity(solver, dtavg, dt)

    def update_acceleration(self, solver, a, wd):
        r"""As :meth:`TiedType2.update_acceleration`, compiled, in place in ``a``, ``wd``

        Parameters
        ----------
        solver : CrashSolver
            The solver, with the forces and moments of time ``n + 1``.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations of all nodes, in the units of the model,
            changed in place.
        """
        if not (a.is_contiguous() and wd.is_contiguous()):
            raise ValueError('fused tied interface: accelerations must be contiguous')
        self._follow_arm()
        _ext(solver.dev).tie_acceleration(self._tie(solver, True), self._node(solver, a, wd), self._rotc)
        self._bend(solver, wd)
        for t in self._before(solver):
            t.follow_acceleration(solver, a, wd)
        for t in reversed(self._up):
            t.follow_acceleration(solver, a, wd)

    # the arms (``face``): compiled on the CPU, in torch on a GPU and where an increment of the device-time mode is recorded
    def _arm_loops(self, solver):
        return solver.dev.type == 'cpu' and not (torch.is_tensor(self.__dict__.get('_dt')) and solver.__dict__.get('_graph') is not None)

    def _turn_arm(self, solver):
        if self._arm is None or not self._arm_loops(solver):
            return super()._turn_arm(solver)
        if self._dt > 0:
            r = torch.empty(len(self.sec), 3, dtype=torch.float64)
            _ext(solver.dev).tie_turn(self._tie(solver), self._node(solver), float(self._dt), r)
            self._arm_next = r

    def _bend(self, solver, wd):
        if self._arm is None or not self._arm_loops(solver):
            return super()._bend(solver, wd)
        _ext(solver.dev).tie_bend(self._tie(solver), self._node(solver, None, wd))

    def follow_acceleration(self, solver, a, wd):
        r"""As :meth:`TiedType2.follow_acceleration`; compiled on the CPU, in torch on a GPU

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations of all nodes, in the units of the model, changed in place.
        """
        if solver.dev.type != 'cpu' or not (a.is_contiguous() and wd.is_contiguous()):
            return super().follow_acceleration(solver, a, wd)
        _ext(solver.dev).tie_follow(self._tie(solver), self._node(solver, a, wd), self._rotc)

    def reactions(self, solver):
        r"""As :meth:`TiedType2.reactions`, compiled (reactions of prescribed main dofs in
        ``solver.rf``, ``solver.rm``, in place; impulses)

        Parameters
        ----------
        solver : CrashSolver
            The solver; ``rf`` and ``rm`` are changed in place.
        """
        for t in (solver.rf, solver.rm):
            if not t.is_contiguous():
                raise ValueError('fused tied interface: reactions must be contiguous')
        _ext(solver.dev).tie_reactions(self._tie(solver), self._node(solver), self._rotc, self._dtv)

    def kinetic_energy_t(self):
        r"""0 as a device scalar (the secondary masses are part of the main-node masses)"""
        return self._ke0


def fuse_ties(model, strict=False, report=None):
    r"""Switch the :class:`~crashproof.explicit.tied.TiedType2` objects of ``model.rigid``
    (exactly that class) to :class:`FusedTiedType2`, in place, before the solver is created

    Parameters
    ----------
    model : CrashModel
    strict : bool, optional
        Raise ``NotImplementedError`` for an interface that has no compiled version (with
        ``rupture``). Default ``False``: it stays in torch.
    report : list, optional
        When given, receives one ``(index in model.rigid, name, reason)`` per interface that
        stays in torch.

    Returns
    -------
    int
        Number of interfaces switched.
    """
    n = 0
    for i, t in enumerate(model.rigid):
        if type(t) is not TiedType2:
            continue
        r = why_not(t)
        if r:
            if strict:
                raise NotImplementedError('model.rigid[%d]: %s' % (i, r))
            if report is not None:
                report.append((i, t.name, r))
            continue
        t.__class__ = FusedTiedType2
        n += 1
    return n
