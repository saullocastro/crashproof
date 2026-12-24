r"""
Run folder of a coupon run (:mod:`crashproof.coupon_output`)
============================================================

:class:`CouponOutput` writes the run folder of :mod:`crashproof.results` for the coupon solvers
(:class:`crashproof.solver.Solver`, :class:`crashproof.fused.FusedSolver`) driven by
``verif/run_coupon.py``, one folder for the run (one coupon or a batch). The driver gives it
the history rows it records anyway (:meth:`CouponOutput.history_row`) and the element fields of
its frames (:meth:`CouponOutput.frame`); the status is rewritten from the last row, so the
output adds no synchronisation of the fused solver.

Histories (``history.h5``): ``time``, ``increment``, ``dt``, ``wall_s`` and per coupon ``u``
(shortening of the top grip), ``F`` (compressive force), ``ALLWK``, ``ALLSE``, ``ALLPD``,
``ALLVD``, ``ALLKE``, ``ALLIE``, ``ALLDMD`` and ``eroded_elements`` (``ALLPD`` the plastic
dissipation of the nylon, ``ALLDMD`` the damage dissipation of the ccf3d plies, see
:meth:`crashproof.solver.Solver.dissipated`; before 2026-12-23 ``ALLPD`` held both); a batch prefixes the coupon
quantities with ``<coupon>/``. Fields (``fields.h5``): the mesh of each coupon (a batch: one
group per coupon) and the element fields of ``verif/run_coupon.py`` per frame, plus the nodal
displacements ``node/U``. Units: tonne, mm, s (N, mJ, MPa), those of the decks.
"""
import numpy as np
import torch

from crashproof.results.units import unit_system
from crashproof.results.writer import ELEMENT_TYPES, RunWriter

HIST = [('u', 'length', 'shortening of the top grip (reference point RPT)'),
        ('F', 'force', 'compressive force on the top grip (minus the reaction)'),
        ('ALLWK', 'energy', 'external work'),
        ('ALLSE', 'energy', 'recoverable strain energy ALLIE - ALLPD - ALLDMD'),
        ('ALLPD', 'energy', 'plastic dissipation'), ('ALLVD', 'energy', 'viscous dissipation'),
        ('ALLKE', 'energy', 'kinetic energy'), ('ALLIE', 'energy', 'internal energy'),
        ('ALLDMD', 'energy', 'damage dissipation')]

FIELD_DIMS = {
    'd1': ('ratio', 'fibre damage (SDV 5), mean over the points'), 'd2': ('ratio', 'matrix damage, mean'),
    'd6': ('ratio', 'shear damage, mean'), 'phi1p': ('ratio', 'fibre tension criterion, mean'),
    'phi1m': ('ratio', 'fibre compression criterion, mean'), 'phi2': ('ratio', 'matrix criterion, mean'),
    'alpha': ('angle', 'fracture plane angle, mean'), 'peeq': ('strain', 'equivalent plastic strain (nylon), mean'),
    'r1p': ('ratio', 'SDV 1, max over the points'), 'r1m': ('ratio', 'SDV 2, max'), 'r2p': ('ratio', 'SDV 3, max'),
    'r2m': ('ratio', 'SDV 4, max'), 'd1p': ('ratio', 'SDV 9, max'), 'd1m': ('ratio', 'SDV 10, max'),
    'd2p': ('ratio', 'SDV 11, max'), 'd2m': ('ratio', 'SDV 12, max'),
    'pd': ('energy', 'dissipated energy of the element'),
    's11': ('stress', 'stress 11 (material frame for CF, global for nylon), mean'), 's22': ('stress', 'stress 22'),
    's12': ('stress', 'stress 12'), 'le11': ('strain', 'logarithmic strain 11, mean'),
    'status': ('none', '1 active, 0 deleted'), 'jmin': ('ratio', 'min over points of the current/initial volume ratio'),
}


def model_summary(s, models, names):
    r"""Manifest model summary of a coupon run (``models`` per coupon, ``s`` the solver)

    Parameters
    ----------
    s : Solver or FusedSolver
        The solver.
    models : list of Model
        Model of each coupon.
    names : list of str
        Name of each coupon.

    Returns
    -------
    dict
        JSON-ready entries of the manifest.
    """
    coupons = []
    mats = {}
    for nm, m in zip(names, models):
        emat = np.asarray(m.emat)
        cm = {}
        for k, mat in enumerate(m.materials):
            n = int((emat == k).sum())
            label = getattr(mat, 'name', None) or type(mat).__name__
            cm[label] = cm.get(label, 0) + n
            mm = mats.setdefault(type(mat).__name__, dict(n_elements=0))
            mm['n_elements'] += n
        coupons.append(dict(name=nm, n_nodes=int(len(m.nodes)), n_elements=int(len(m.conn)), materials=cm,
                            t_end=float(m.T), groups=sorted(getattr(m, 'groups', {}) or {})))
    return dict(name=names[0] if len(names) == 1 else 'batch of %d' % len(names), n_nodes=int(s.nn),
                n_elements=int(s.ne), element_counts={'hex8': int(s.ne)}, n_coupons=len(names), coupons=coupons,
                n_materials=len(mats), materials=mats, t_end=float(s.T))


def solver_summary(s, fused=False, precision='fp64', block_e=None, extra=None):
    r"""Manifest solver settings of a coupon run

    Parameters
    ----------
    s : Solver or FusedSolver
        The solver.
    fused : bool
        The solver is the compiled one. Default False.
    precision : str
        Precision of the compiled solver. Default ``'fp64'``; ignored without ``fused``.
    block_e : int, optional
        Number of elements per block of the compiled solver. Default ``None``.
    extra : dict, optional
        Further entries. Default ``None``.

    Returns
    -------
    dict
        JSON-ready entries of the manifest.
    """
    dev = s.dev
    out = {'class': type(s).__name__, 'device': str(dev),
           'device_name': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else None,
           'dtype': str(s.dtype).replace('torch.', ''), 'precision': precision if fused else 'fp64',
           'fused': bool(fused), 'block_e': block_e, 'dt_initial': float(s.dt),
           'dt_factor': getattr(s.model, 'dt_factor', None), 'del_mode': getattr(s.model, 'del_mode', None),
           'mass_scaling': dict(kind='element (fixed)' if s.mass_total > s.mass_unscaled_total * (1 + 1e-12) else 'none',
                                mass_total=float(s.mass_total), mass_unscaled=float(s.mass_unscaled_total),
                                added_pct=float(100 * (s.mass_total / s.mass_unscaled_total - 1))),
           'torch_threads': torch.get_num_threads()}
    out.update(extra or {})
    return out


class CouponOutput:
    r"""Run folder of a coupon run (see the module docstring)

    Parameters
    ----------
    solver : Solver or FusedSolver
    run_dir : str
    models, names : list
        The model and the name of each coupon (a batch: several).
    ranges, nranges : list of (int, int)
        Element and node ranges of each coupon in the solver.
    decks : list of str
        Input decks (sha256 in the manifest).
    fused, precision, block_e : solver options (manifest).
    run_info : dict
        Driver options (manifest ``run``).
    status_every, float32_fields, overwrite, arrays : see
        :class:`crashproof.results.writer.RunWriter`.
    t_end : float, optional
        End time, s. Default ``None``: the step time of the solver.
    solver_extra : dict, optional
        Further solver settings of the manifest. Default ``None``.
    """

    def __init__(self, solver, run_dir, models, names, ranges, nranges, decks=(), fused=False, precision='fp64',
                 block_e=None, run_info=None, status_every=10., float32_fields=False, overwrite=False, arrays=True,
                 t_end=None, solver_extra=None):
        self.s = s = solver
        self.models, self.names, self.ranges, self.nranges = models, list(names), ranges, nranges
        self.batch = len(names) > 1
        self.t_end = float(t_end if t_end is not None else s.T)
        self.w = RunWriter(run_dir, unit_system('tonne', 'mm', 's'), status_every=status_every, arrays=arrays,
                           float32_fields=float32_fields, overwrite=overwrite)
        w = self.w
        w.write_manifest(model=model_summary(s, models, names),
                         solver=solver_summary(s, fused, precision, block_e, solver_extra), inputs=decks,
                         run=dict(t_end=self.t_end, driver='verif/run_coupon.py', **(run_info or {})))
        H = w.history
        H.define('time', 'time', 'step time')
        H.define('increment', 'count', 'increment number')
        H.define('dt', 'time', 'time increment')
        H.define('wall_s', 'wall_time', 'wall seconds since the start of the output')
        for nm in self.names:
            for k, d, desc in HIST:
                H.define(self.q(nm, k), d, desc, key=k in ('u', 'F', 'ALLKE', 'ALLIE', 'ALLWK', 'ALLPD', 'ALLDMD'))
            H.define(self.q(nm, 'eroded_elements'), 'count', 'deleted elements of the coupon')
        self.fields = None
        self._eroded = [0] * len(names)
        self._last = dict(time=0., increment=0, dt=float(s.dt))
        self._energies = {}
        self.dt0 = self.dt_min = self.dt_max = float(s.dt)
        w.event('run_start', 'run started: %d coupon(s), %d nodes, %d elements, t_end %g'
                % (len(names), s.nn, s.ne, self.t_end), time=0., increment=0)
        w.wall_setup = w.wall()
        self.status(force=True, state='running')

    def q(self, name, k):
        r"""Name of a quantity of a coupon in the run folder

        Parameters
        ----------
        name : str
            Name of the coupon.
        k : str
            Name of the quantity.

        Returns
        -------
        str
            ``'<name>/<k>'`` in a batch, ``k`` otherwise.
        """
        return '%s/%s' % (name, k) if self.batch else k

    # -- during the run ------------------------------------------------------------------------
    def history_row(self, rows, eroded):
        r"""One history row: ``rows[k] = [t, u, F, ALLWK, ALLSE, ALLPD, ALLVD, ALLKE, ALLIE, ALLDMD]`` of
        coupon ``k`` (the row of its ``_fd.csv``), ``eroded[k]`` its deleted elements

        Parameters
        ----------
        rows : list of sequence of float
            Row of each coupon (units mm, N, mJ, s).
        eroded : list of int
            Number of deleted elements of each coupon.
        """
        s = self.s
        t = float(rows[0][0])
        dt = float(s.dt_prev) if getattr(s, 'dt_prev', None) is not None and s.inc else float(s.dt)
        self.dt_min, self.dt_max = min(self.dt_min, float(s.dt)), max(self.dt_max, float(s.dt))
        row = dict(time=t, increment=int(s.inc), dt=dt, wall_s=self.w.wall())
        for k, (nm, r) in enumerate(zip(self.names, rows)):
            for (key, _, _), v in zip(HIST, r[1:]):
                row[self.q(nm, key)] = v
            row[self.q(nm, 'eroded_elements')] = eroded[k]
            if eroded[k] > self._eroded[k]:
                self.w.event('erosion', '%s: %d elements deleted (+%d)' % (nm, eroded[k], eroded[k] - self._eroded[k]),
                             time=t, increment=int(s.inc), coupon=nm, eroded=eroded[k], new=eroded[k] - self._eroded[k])
                self._eroded[k] = eroded[k]
            if not all(np.isfinite(r)):
                self.w.event('nonfinite', '%s: non-finite history values' % nm, level='error', time=t,
                             increment=int(s.inc), coupon=nm)
        self.w.history.append(row)
        self._last = dict(time=t, increment=int(s.inc), dt=dt)
        if self.batch:
            self._energies = {nm: dict(zip([h[0] for h in HIST[2:]], r[3:])) for nm, r in zip(self.names, rows)}
        else:
            self._energies = dict(zip([h[0] for h in HIST[2:]], rows[0][3:]))

    def status(self, force=False, state=None):
        r"""Rewrite ``status.json`` if due (values of the last history row; no synchronisation)

        Parameters
        ----------
        force : bool
            Write also when it is not due. Default False.
        state : str, optional
            New state of the run. Default ``None``: unchanged.
        """
        if not force and not self.w.status_due():
            return
        st = dict(self._last)
        st['time'], st['increment'] = float(self.s.t), int(self.s.inc)     # host values of both solvers
        self.w.status(state=state, force=force, t_end=self.t_end, energies=self._energies,
                      eroded_elements=int(sum(self._eroded)), **st)

    def _mesh(self):
        from crashproof.results.writer import FieldsWriter
        F = self.fields = self.w.open_fields()
        self._F = {}
        if not self.batch:
            self._write_mesh(F, 0)
        else:
            for k, nm in enumerate(self.names):
                fw = FieldsWriter(self.w.p('fields.h5'), self.w.units, float32=self.w.float32_fields, group=nm)
                self._write_mesh(fw, k, mode='a' if k else 'w')
                self._F[k] = fw
        for fw in ([F] if not self.batch else self._F.values()):
            for k, (d, desc) in FIELD_DIMS.items():
                fw.define('element', k, d, desc, dtype='u1' if k == 'status' else None)
            fw.define('node', 'U', 'length', 'displacement')

    def _write_mesh(self, fw, k, mode='w'):
        m = self.models[k]
        ne = len(m.conn)
        fw.write_mesh(m.nodes, m.conn, np.full(ne, 8), np.full(ne, ELEMENT_TYPES.index('hex8')),
                      block=np.zeros(ne), material=np.asarray(m.emat), mode=mode)

    def frame(self, k, fields):
        r"""Frame of coupon ``k``: ``fields`` the element arrays of ``verif/run_coupon.py``
        (fp64 numpy), at the current state

        Parameters
        ----------
        k : int
            Index of the coupon.
        fields : dict
            Element arrays by name, one row per element of the coupon.
        """
        if not self.w.arrays:
            return
        if self.fields is None:
            self._mesh()
        fw = self._F[k] if self.batch else self.fields
        s = self.s
        a, b = self.nranges[k]
        el = {key: (v.astype(np.uint8) if key == 'status' else v) for key, v in fields.items()}
        fw.write_frame(float(s.t), int(s.inc), node={'U': s.u[a:b].detach().cpu().numpy()}, element=el)
        self.w.event('field_frame', '%s frame %d' % (self.names[k], fw.nf - 1), time=float(s.t), increment=int(s.inc),
                     coupon=self.names[k], frame=fw.nf - 1)

    # -- end -----------------------------------------------------------------------------------
    def _summary_kw(self):
        s = self.s
        ne = int(s.ne)
        er = int(sum(self._eroded))
        groups = {nm: ('%s/' % nm if self.batch else '') for nm in self.names}
        return dict(mass=dict(total=float(s.mass_total), unscaled=float(s.mass_unscaled_total),
                              added_pct=float(100 * (s.mass_total / s.mass_unscaled_total - 1))),
                    eroded=dict(elements=er, total=ne, fraction=er / ne if ne else None,
                                per_coupon=dict(zip(self.names, self._eroded))),
                    dt=dict(initial=self.dt0, min=self.dt_min, max=self.dt_max, final=float(s.dt)),
                    energy_groups=groups)

    def close(self, state=None, stop_reason=None, extra=None):
        r"""End: ``summary.json`` and the final status; returns the summary

        Parameters
        ----------
        state : str, optional
            Final state. Default ``'finished'`` when the end time was reached, else ``'stopped'``.
        stop_reason : str, optional
            Reason of the end. Default ``None``.
        extra : dict, optional
            Further entries of the summary. Default ``None``.

        Returns
        -------
        dict
            The run summary.
        """
        self.status(force=True)
        reached = self._last['time'] >= self.t_end * (1 - 1e-9)
        if state is None:
            state = 'finished' if reached else 'stopped'
        if stop_reason is None and reached:
            stop_reason = 'end time reached'
        if stop_reason and state != 'finished':
            self.w.event('stop', stop_reason, time=self._last['time'], increment=self._last['increment'])
        st = dict(self._last, t_end=self.t_end, energies=self._energies, eroded_elements=int(sum(self._eroded)))
        return self.w.finish(state=state, stop_reason=stop_reason, status=st, extra=extra, **self._summary_kw())

    def fail(self, exc):
        r"""Failure: ``error.json`` and the summary of the failed run

        Parameters
        ----------
        exc : BaseException
            The exception that ended the run.

        Returns
        -------
        dict
            The summary of the failed run.
        """
        from crashproof.explicit.agent_output import _Killed
        state = 'killed' if isinstance(exc, (_Killed, KeyboardInterrupt)) else 'failed'
        st = dict(self._last, t_end=self.t_end, energies=self._energies)
        return self.w.fail(exc, state=state, status=st, **self._summary_kw())
