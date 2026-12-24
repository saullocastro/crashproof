r"""Run an OpenRadioss deck with :class:`crashproof.explicit.solver.CrashSolver` and write its time
histories in the column layout of OpenRadioss ``th_to_csv``.

The model is built by :func:`crashproof.explicit.from_radioss.model_from_radioss` and the solver
by :func:`~crashproof.explicit.from_radioss.solver_from_radioss` (initial state of the deck
applied). The CSV has the
columns that ``th_to_csv`` writes for the ``T01`` file of the same deck (latest-20260615): the
time, the 22 global variables, then the ``/TH`` groups ordered by type (``PART``, ``INTER``,
``RWALL``, ``SECTIO``, ``ACCEL``, ``BRIC``, ``NODE``, ``SHEL``, ``SH3N``, ``RBODY``; the order of
``SECTIO``, ``ACCEL`` and ``BRIC`` among themselves is assumed) and within a type in the order of
the deck, with the same header strings, so that the files can be compared column by column.
Groups or variables that are not computed are written as ``nan`` (shell and brick stresses,
sections, accelerometers, part eroded mass, ...).

Variables (OpenRadioss names, values of crashproof; impulses are time integrals of forces):

- global: INTERNAL ENERGY (``ALLIE - ALLHG``: OpenRadioss excludes the hourglass energy,
  except the stabilisation energy of thick shells, which stays in both columns as there),
  KINETIC ENERGY (translational) and ROTATION ENERGY (nodal rotations and rigid-body
  rotation), X/Y/Z-MOMENTUM, MASS (incl. rigid-body card masses and added masses), TIME STEP
  (last increment), EXTERNAL WORK (``ALLWK``, incl. the rigid-wall work), CONTACT ENERGY
  (elastic + friction), HOURGLASS ENERGY, ELASTIC, FRICTIONAL (friction work ``wfric``) and DAMPING CONTACT ENERGY,
  PLASTIC WORK (energy dissipated by the materials), ADDED MASS and PERCENTAGE ADDED MASS
  (conventional mass scaling), the others 0;
- ``/TH/PART``: IE (without hourglass), KE (translational), XMOM, YMOM, ZMOM, MASS, HE, ERODED
  (nan), HEAT (0), from the part's own block masses without the mass added by conventional
  mass scaling (as OpenRadioss);
- ``/TH/NODE`` (nodes of a group sorted by identifier, as OpenRadioss): DX DY DZ, VX VY VZ, AX AY AZ, VRX VRY VRZ, ARX ARY ARZ, X Y Z (``DEF`` = D, V
  in this order, checked on runs); a group with REAC, REACX..., DR... is supported when it
  holds only one such triple; REACX... and REACXX... are the impulses (time integrals) of the reactions
  plus the applied loads of the node, as OpenRadioss writes them; at rigid-body slaves without rotational dofs VR, AR,
  DR are those of the master (what OpenRadioss writes);
- ``/TH/RBODY``: FX FY FZ, MX MY MZ (impulses of the sum of the forces on the body and of
  their moment about its centre) and RX RY RZ (sum of ``w dt`` of the master) = ``DEF``;
- ``/TH/RWALL``: FNX FNY FNZ, FTX FTY FTZ (normal and tangential impulses on the wall) =
  ``DEF``; OpenRadioss writes at time ``t^n`` the impulse including the wall action that starts
  the next increment, so these columns are taken one increment later;
- ``/TH/INTER``: FNX FNY FNZ, FTX FTY FTZ impulses = ``DEF`` (``FN``, ``FT`` for the three
  components); sign: TYPE7, TYPE11 and TYPE24 main side (the negative of the secondary side),
  TYPE25 normal on the secondary side and tangential on the main side (signs found on the
  reruns of ``verif/crash/contact`` and ``verif/crash/extras/contact``).

Rows: time 0, then the first increment at or after every multiple of the ``/TFILE`` interval
(the rule of OpenRadioss). Velocities: half-step ``v^{n-1/2}`` (``--velocity half``, default;
what OpenRadioss writes outside rigid-wall impacts) or full-step ``v^{n-1/2} + dt/2 a^n``
(``--velocity full``). Kinetic energies and momenta use the full-step velocity.

Usage::

    ~/bin/pyfex verif/crash/run_rad.py NAME_0000.rad [NAME_0001.rad] [-o OUT.csv]
        [--device cpu|cuda] [--velocity half|full] [--compare NAMET01.csv] [--no-strict]
        [--fused none|shells|full] [--dt radioss|element] [--converged] [--drilling zhu|off|S]
        [--hg-visc-energy end|trapezoid]
        [--run-dir DIR [--fields-dt DT] [--float32-fields]]

``--run-dir`` also writes the run folder of :mod:`crashproof.results` (manifest, status, events,
summary, ``history.h5`` with every CSV column as ``th/<column>`` (same values, full precision;
attribute ``title`` = the CSV header) and the default histories, ``fields.h5`` frames every
``--fields-dt``); ``python -m crashproof.results DIR`` summarises it.

Default output: ``NAMET01_crashproof.csv`` next to the starter deck. ``--compare`` prints, per
column of the OpenRadioss CSV, ``max |ours - OR| / max |OR|`` over the OpenRadioss rows (ours
interpolated linearly in time; columns matched by title and object identifier, see
:func:`compare`).
"""
import argparse
import csv
import math
import os
import re
import sys
import time
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from crashproof.explicit.from_radioss import model_from_radioss, solver_from_radioss  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402,F401  (used by older scripts)

GLOBAL = ['INTERNAL ENERGY', 'KINETIC ENERGY', 'X-MOMENTUM', 'Y-MOMENTUM', 'Z-MOMENTUM', 'MASS',
          'TIME STEP', 'ROTATION ENERGY', 'EXTERNAL WORK', 'SPRING ENERGY', 'CONTACT ENERGY',
          'HOURGLASS ENERGY', 'ELASTIC CONTACT ENERGY', 'FRICTIONAL CONTACT ENERGY',
          'DAMPING CONTACT ENERGY ', 'PLASTIC WORK', 'ADDED MASS', 'PERCENTAGE ADDED MASS',
          'INLET MASS', 'OUTLET MASS', 'INLET ENERGY', 'OUTLET ENERGY']
TYPE_ORDER = ['PART', 'INTER', 'RWALL', 'SECTIO', 'ACCEL', 'BRIC', 'NODE', 'SHEL', 'SH3N', 'RBODY']
_ALIAS = {'SHELL': 'SHEL', 'BRICK': 'BRIC', 'SECT': 'SECTIO', 'SH3': 'SH3N', 'INTERF': 'INTER'}
PART_VARS = ['IE', 'KE', 'XMOM', 'YMOM', 'ZMOM', 'MASS', 'HE', 'ERODED', 'HEAT']
NODE_ORDER = ['DX', 'DY', 'DZ', 'VX', 'VY', 'VZ', 'AX', 'AY', 'AZ', 'VRX', 'VRY', 'VRZ', 'ARX', 'ARY',
              'ARZ', 'X', 'Y', 'Z']
NODE_GROUPS = {'DEF': ['DX', 'DY', 'DZ', 'VX', 'VY', 'VZ'], 'D': ['DX', 'DY', 'DZ'],
               'V': ['VX', 'VY', 'VZ'], 'A': ['AX', 'AY', 'AZ'], 'VR': ['VRX', 'VRY', 'VRZ'],
               'AR': ['ARX', 'ARY', 'ARZ'], 'XYZ': ['X', 'Y', 'Z'], 'DR': ['DRX', 'DRY', 'DRZ'],
               'REAC': ['REACX', 'REACY', 'REACZ'], 'REACM': ['REACXX', 'REACYY', 'REACZZ']}
# triples whose position among the other node variables is not known: alone in a group only
NODE_SOLO = [['DRX', 'DRY', 'DRZ'], ['REACX', 'REACY', 'REACZ'], ['REACXX', 'REACYY', 'REACZZ']]
RBODY_ORDER = ['FX', 'FY', 'FZ', 'MX', 'MY', 'MZ', 'RX', 'RY', 'RZ']
FORCE6 = ['FNX', 'FNY', 'FNZ', 'FTX', 'FTY', 'FTZ']
# number of DEF variables of the groups written as nan
NAN_DEF = {'SHEL': 11, 'SH3N': 11, 'SECTIO': 9, 'ACCEL': 3, 'BRIC': 11}
# element variable names that give several columns (found on runs)
NAN_MULTI = {('SHEL', 'PLAS'): 2, ('SH3N', 'PLAS'): 2}


def _hg_reported(b):
    r"""Hourglass energy of a block that OpenRadioss reports as HOURGLASS ENERGY (outside the
    internal energy): that of the shells and solids, not the stabilisation energy of the thick
    shells (:class:`~crashproof.explicit.tshell.TShell8`), which it counts in INTERNAL ENERGY"""
    if type(b).__name__ == 'TShell8' or not hasattr(b, 'ehg'):
        return 0.
    return float(b.ehg.sum())


def _hdr(title, oid, name, k):
    return '%-40s %s %-40s var %d' % (title, oid, name, k)


def _expand_node(vs):
    out = []
    for v in vs:
        v = v.upper()
        out += NODE_GROUPS.get(v, [v])
    out = list(dict.fromkeys(out))
    for trip in NODE_SOLO:
        if any(v in trip for v in out):
            if sorted(out) != sorted(trip):
                return None
            return trip
    if any(v not in NODE_ORDER for v in out):
        return None
    return [v for v in NODE_ORDER if v in out]


class THWriter:
    r"""Columns and rows of the OpenRadioss-like time history of a model built from a deck

    Parameters
    ----------
    model : CrashModel
        Built by :func:`~crashproof.explicit.from_radioss.model_from_radioss`.
    solver : CrashSolver
        Its solver (after construction, before the first increment).
    velocity : str
        ``'half'`` or ``'full'``, see the module docstring.

    Attributes
    ----------
    header : list of str
        Column titles, as ``th_to_csv``.
    rows : list of list of float
    """

    def __init__(self, model, solver, velocity='half'):
        self.m, self.s, self.velocity = model, solver, velocity
        info = model.radioss
        self.info = info
        deck = info.deck
        s = solver
        self.dev = s.dev
        self.header = ['time'] + GLOBAL
        self.kinds = [('TIME', 'time')] + [('GLOBAL', g.strip()) for g in GLOBAL]
        self._typ = ''
        self.getters = []           # (ncol, function() -> list of floats, lagged)
        self.skipped = []
        # rigid-body nodes, impulses
        self.rb_imp = {rid: [torch.zeros(3, dtype=s.dtype, device=s.dev), torch.zeros(3, dtype=s.dtype, device=s.dev)]
                       for rid in info.rbodies}
        self.slave_rb = {int(n): rb for rb in info.rbodies.values() for n in rb.slaves}
        self.masters = {rb.master for rb in info.rbodies.values()}
        self.imp_rf = torch.zeros_like(s.u)
        self.imp_rm = torch.zeros_like(s.u)
        # unscaled mass for the added mass
        self.m_unscaled = None
        if model.dt_min_target:
            m0 = torch.zeros_like(s.mass)
            for b in model.blocks:
                m0 += b.masses(torch.ones_like(b.stable_dt()))[0]
            if model.added_mass is not None:
                m0 += torch.as_tensor(model.added_mass, dtype=s.dtype, device=s.dev)
            self.m_unscaled = float(m0.sum())
        # part masses: the element masses without the mass added by mass scaling (what
        # OpenRadioss writes for /TH/PART MASS, KE and momenta; checked on a /DT/NODA/CST deck)
        self.part_mass = {pid: b.masses(torch.ones_like(b.stable_dt()))[0]
                          for pid, b in info.parts.items()}
        groups = []
        for g in info.th:
            typ = g['keyword'].split('/')[2].upper() if g['keyword'].count('/') >= 2 else ''
            typ = _ALIAS.get(typ, typ)
            groups.append((typ, g))
        unknown = [t for t, _ in groups if t not in TYPE_ORDER]
        for t in sorted(set(unknown)):
            warnings.warn('/TH/%s: group type not written (position unknown)' % t)
            self.skipped.append('/TH/%s' % t)
        for typ in TYPE_ORDER:
            for t, g in groups:
                if t == typ:
                    self._group(typ, g)

    # ------------------------------------------------------------------------------------------
    def _ids(self, g, per_line=False):
        out = []
        for line in g['lines']:
            if per_line:
                f = line[:10].strip()
                if f.lstrip('-').isdigit():
                    out.append((int(f), int(line[10:20].strip() or 0), line[20:].strip()))
            else:
                for k in range(0, len(line), 10):
                    f = line[k:k + 10].strip()
                    if f.lstrip('-').isdigit() and int(f) > 0:
                        out.append(int(f))
        return out

    def _add(self, titles, fn, lag=False, kinds=None):
        self.header += titles
        self.kinds += kinds if kinds is not None else [(self._typ, '')] * len(titles)
        self.getters.append((len(titles), fn, lag))

    def _nan(self, titles):
        self._add(titles, lambda n=len(titles): [math.nan] * n)

    def _group(self, typ, g):
        deck, info, s = self.info.deck, self.info, self.s
        self._typ = typ
        vars_ = [v.upper() for v in g['variables']] or ['DEF']
        title = g['title']
        if typ == 'PART':
            pv = []
            for v in vars_:
                pv += PART_VARS if v in ('DEF', 'ALL') else [v]
            pv = [v for v in PART_VARS if v in pv]
            for pid in self._ids(g):
                if pid not in deck.parts:
                    continue
                ptitle = deck.parts[pid]['title']
                self._add(['%-40s  %s ' % (ptitle, v) for v in pv],
                          lambda pid=pid, pv=pv: self._part(pid, pv), kinds=[('PART', v) for v in pv])
            return
        if typ == 'NODE':
            nv = _expand_node(vars_)
            # OpenRadioss writes the nodes of a group sorted by identifier, not in deck order
            for nid, skew, name in sorted(self._ids(g, per_line=True), key=lambda x: x[0]):
                k0 = len(self.header)
                if nv is None:
                    n = None
                    self.skipped.append('/TH/NODE/%d variables %s' % (g['id'], vars_))
                    warnings.warn('/TH/NODE/%d: variables %s not written' % (g['id'], vars_))
                    return
                titles = [_hdr(title, nid, name, k0 + j) for j in range(len(nv))]
                if skew:
                    self.skipped.append('/TH/NODE/%d node %d with skew' % (g['id'], nid))
                    self._nan(titles)
                    continue
                i = int(deck.node_index([nid])[0])
                self._add(titles, lambda i=i, nv=nv: self._node(i, nv),
                          kinds=[('NODE', v) for v in nv])
            return
        if typ == 'RBODY':
            rv = [v for v in RBODY_ORDER if v in sum([RBODY_ORDER if v in ('DEF', 'ALL') else [v]
                                                      for v in vars_], [])]
            ok = len(rv) == len([v for v in vars_ if v not in ('DEF',)]) or vars_ == ['DEF']
            for rid in self._ids(g):
                rb = info.rbodies.get(rid)
                k0 = len(self.header)
                name = deck.rbodies[rid]['title'] if rid in deck.rbodies else ''
                n = len(rv) if ok else 0
                titles = [_hdr(title, rid, name, k0 + j) for j in range(n)]
                if rb is None or not ok:
                    self.skipped.append('/TH/RBODY/%d' % g['id'])
                    if ok:
                        self._nan(titles)
                    continue
                self._add(titles, lambda rid=rid, rv=rv: self._rbody(rid, rv),
                          kinds=[('RBODY', v) for v in rv])
            return
        if typ in ('RWALL', 'INTER'):
            if vars_ != ['DEF']:
                # FN, FT stand for their three components
                vx = sum([[v + c for c in 'XYZ'] if v in ('FN', 'FT') else [v] for v in vars_], [])
                fv = [v for v in FORCE6 if v in vx]
                vars_ = vx
                if len(fv) != len(vars_):
                    self.skipped.append('/TH/%s/%d variables %s' % (typ, g['id'], vars_))
                    warnings.warn('/TH/%s/%d: variables %s not written' % (typ, g['id'], vars_))
                    return
            else:
                fv = FORCE6
            for oid in self._ids(g):
                k0 = len(self.header)
                if typ == 'RWALL':
                    obj = info.walls.get(oid)
                    name = obj.name if obj is not None else ''
                else:
                    obj = info.interfaces.get(oid)
                    name = deck.interfaces[oid]['title'] if oid in deck.interfaces else ''
                titles = [_hdr(title, oid, name, k0 + j) for j in range(len(fv))]
                if obj is None:
                    self._nan(titles)
                    continue
                kd = [(typ, v) for v in fv]
                if typ == 'RWALL':
                    self._add(titles, lambda w=obj, fv=fv: self._wall(w, fv), lag=True, kinds=kd)
                else:
                    self._add(titles, lambda c=obj, i=oid, fv=fv: self._inter(c, i, fv), kinds=kd)
            return
        # groups written as nan
        # explicit lists of element variables: one column per name (names that stand for
        # several variables, DEF and ALL, only alone)
        n = NAN_DEF.get(typ) if vars_ == ['DEF'] else \
            (sum(NAN_MULTI.get((typ, v), 1) for v in vars_)
             if typ in ('SHEL', 'SH3N', 'BRIC') and 'ALL' not in vars_ and 'DEF' not in vars_
             else None)
        if n is None:
            self.skipped.append('/TH/%s/%d (column count unknown)' % (typ, g['id']))
            warnings.warn('/TH/%s/%d: not written (column count unknown)' % (typ, g['id']))
            return
        per_line = typ in ('BRIC', 'SHEL', 'SH3N')
        titles = {}
        if not per_line:
            from crashproof.explicit.admas import unknown_blocks
            kw = {'SECTIO': '/SECT', 'ACCEL': '/ACCEL'}.get(typ)
            for parts, lines in (unknown_blocks(deck, kw) if kw else []):
                if parts[-1].isdigit() and lines:
                    titles[int(parts[-1])] = lines[0].strip()
        for it in self._ids(g, per_line=per_line):
            oid, name = (it[0], it[2]) if per_line else (it, titles.get(it, ''))
            k0 = len(self.header)
            self._nan([_hdr(title, oid, name, k0 + j) for j in range(n)])

    # ------------------------------------------------------------------------------------------
    def _vfull(self):
        s = self.s
        return s.v + 0.5 * s.dt_prev * s.a if s.inc else s.v

    def _part(self, pid, pv):
        b = self.info.parts[pid]
        m = self.part_mass[pid]
        v = self._vfull()
        he = _hg_reported(b)
        ie = float(b.eint.sum()) - he
        mom = (m[:, None] * v).sum(0)
        val = dict(IE=ie, KE=0.5 * float((m[:, None] * v * v).sum()), XMOM=float(mom[0]),
                   YMOM=float(mom[1]), ZMOM=float(mom[2]), MASS=float(m.sum()), HE=he,
                   ERODED=math.nan, HEAT=0.)
        return [val[k] for k in pv]

    def _node(self, i, nv):
        s = self.s
        v = s.v if self.velocity == 'half' else self._vfull()
        src = {'D': s.u, 'V': v, 'A': s.a, 'VR': s.w, 'AR': s.wdot, 'DR': s.th,
               'REAC': self.imp_rf, 'REACM': self.imp_rm}
        rb = self.slave_rb.get(i)
        if rb is not None and not bool(s.rot[i]):
            # OpenRadioss writes the body's angular velocity and acceleration at the slaves
            # without rotational dofs (crashproof keeps them zero there)
            m = rb.master
            src['VR'], src['AR'], src['DR'] = (z[m].expand(s.nn, 3) for z in (s.w, s.wdot, s.th))
        out = []
        rigid0 = s.inc == 0 and (i in self.slave_rb or i in self.masters)
        for name in nv:
            if rigid0 and name[0] == 'A':
                out.append(math.nan)      # accelerations of rigid bodies at t = 0: not computed
            elif name in ('X', 'Y', 'Z'):
                out.append(float(s.X0[i, 'XYZ'.index(name)] + s.u[i, 'XYZ'.index(name)]))
            elif name.startswith('REAC'):
                k = 'REACM' if len(name) == 6 else 'REAC'
                out.append(float(src[k][i, 'XYZ'.index(name[-1])]))
            else:
                out.append(float(src[name[:-1]][i, 'XYZ'.index(name[-1])]))
        return out

    def _rbody(self, rid, rv):
        rb = self.info.rbodies[rid]
        F, M = self.rb_imp[rid]
        th = self.s.th[rb.master].detach().cpu().numpy()
        val = dict(FX=F[0], FY=F[1], FZ=F[2], MX=M[0], MY=M[1], MZ=M[2], RX=th[0], RY=th[1],
                   RZ=th[2])
        return [float(val[k]) for k in rv]

    def _wall(self, w, fv):
        h = w.history()
        x = np.concatenate([h['IN'], h['IT']])
        return [float(x[FORCE6.index(k)]) for k in fv]

    def _inter(self, c, iid, fv):
        h = c.history()
        # signs found on the OpenRadioss reruns (verif/crash/contact, verif/crash/extras/contact)
        sn, st = (1., -1.) if self.info.inter_type[iid] == 'TYPE25' else (-1., -1.)
        x = [sn * h['imp_n' + a] for a in 'xyz'] + [st * h['imp_t' + a] for a in 'xyz']
        return [float(x[FORCE6.index(k)]) for k in fv]

    def _global(self):
        s, m = self.s, self.m
        E = s.E
        vf = self._vfull()
        wf = s.w + 0.5 * s.dt_prev * s.wdot if s.inc else s.w
        k = s.ke_mask
        ket = 0.5 * float((s.mass[k, None] * vf[k] ** 2).sum())
        ker = 0.5 * float((s.Ir[k, None] * wf[k] ** 2).sum())
        mom = (s.mass[k, None] * vf[k]).sum(0).detach().cpu().numpy()
        mass = float(s.mass[k].sum())
        for rb in m.rigid:
            V = (rb.V + 0.5 * s.dt_prev * rb.A) if s.inc else rb.V
            kt = 0.5 * rb.M * float(V @ V)
            ket += kt
            ker += rb.ke - kt
            mom = mom + rb.M * V.detach().cpu().numpy()
            mass += rb.M
        # OpenRadioss conventions (radioss_energies): friction work as frictional energy, edge-to-
        # edge pairs of TYPE25/24 at half; CONTACT ENERGY = elastic + frictional
        ect = eel = efr = 0.
        for c in m.contacts:
            el, fr = c.radioss_energies() if hasattr(c, 'radioss_energies') else (c.eelastic, c.efric)
            ect += c.energy - c.edamp + (el - c.eelastic) + (fr - getattr(c, 'wfric', c.efric))
            eel += el
            efr += fr
        eda = sum(c.edamp for c in m.contacts)
        pw = sum(float(b.edis.sum()) for b in m.blocks if hasattr(b, 'edis'))
        added = float(s.mass.sum()) - self.m_unscaled if self.m_unscaled is not None else 0.
        tot = float(s.mass.sum())
        hg = sum(_hg_reported(b) for b in m.blocks)
        return [E['ALLIE'] - hg, ket, mom[0], mom[1], mom[2], mass,
                s.dt_prev if s.inc else s.dt, ker, E['ALLWK'], 0., ect, hg, eel, efr, eda,
                pw, added, 100. * added / tot if tot else 0., 0., 0., 0., 0.]

    # ------------------------------------------------------------------------------------------
    def after_step(self, dt):
        r"""Update the impulses of the reactions and rigid bodies (call after every increment)"""
        self.imp_rf += dt * (self.s.rf + self.s.fext)
        self.imp_rm += dt * (self.s.rm + self.s.mext)
        for rid, (F, M) in self.rb_imp.items():       # on the device: no synchronisation
            rb = self.info.rbodies[rid]
            F += dt * rb.F.detach()
            M += dt * rb.Mc.detach()

    def row(self):
        r"""Values of the current state: (row, lagged column positions)"""
        r = [self.s.t] + self._global()
        lag = []
        for n, fn, lg in self.getters:
            if lg:
                lag.append((len(r), n, fn))
            r += fn()
        return r, lag


# ------------------------------------------------------------------------------------------------
# run folder (crashproof.results)
_TH_DIM = {'TIME': 'time', 'TIME STEP': 'time', 'MASS': 'mass', 'ADDED MASS': 'mass', 'INLET MASS': 'mass',
           'OUTLET MASS': 'mass', 'PERCENTAGE ADDED MASS': 'percent', 'X-MOMENTUM': 'impulse',
           'Y-MOMENTUM': 'impulse', 'Z-MOMENTUM': 'impulse', 'XMOM': 'impulse', 'YMOM': 'impulse',
           'ZMOM': 'impulse', 'IE': 'energy', 'KE': 'energy', 'HE': 'energy', 'HEAT': 'energy',
           'ERODED': 'mass', 'X': 'length', 'Y': 'length', 'Z': 'length'}


def _th_dimension(kind, var):
    r"""Dimension of a ``th_to_csv`` column from its group type and variable name"""
    v = (var or '').strip().upper()
    if v in _TH_DIM:
        return _TH_DIM[v]
    if 'ENERGY' in v or v.endswith('WORK'):
        return 'energy'
    if kind == 'NODE':
        if v in ('DX', 'DY', 'DZ'):
            return 'length'
        if v in ('VX', 'VY', 'VZ'):
            return 'velocity'
        if v in ('AX', 'AY', 'AZ'):
            return 'acceleration'
        if v in ('DRX', 'DRY', 'DRZ'):
            return 'angle'
        if v in ('VRX', 'VRY', 'VRZ'):
            return 'angular_velocity'
        if v in ('REACX', 'REACY', 'REACZ'):
            return 'impulse'
        if v in ('REACXX', 'REACYY', 'REACZZ'):
            return 'angular_impulse'
    if kind == 'RBODY':
        return {'F': 'impulse', 'M': 'angular_impulse', 'R': 'angle'}.get(v[:1], 'none')
    if kind in ('RWALL', 'INTER') and v[:1] == 'F':
        return 'impulse'
    return 'none'


def th_names(header):
    r"""Dataset names ``th/<column>`` of the CSV header (blanks squeezed, ``/`` replaced, unique)"""
    out, seen = [], set()
    for h in header:
        n = re.sub(r'[^A-Za-z0-9_.+-]+', '_', ' '.join(h.split())).strip('_') or 'col'
        base, k = n, 1
        while n in seen:
            k += 1
            n = '%s~%d' % (base, k)
        seen.add(n)
        out.append('th/' + n)
    return out


def run_output(w, s, run_dir, starter, engine=None, fields_dt=None, float32_fields=False, **kw):
    r"""Run folder of a deck run: :class:`~crashproof.explicit.agent_output.AgentOutput` without
    automatic history rows; the rows of the CSV are added by :func:`run` (``th/`` datasets)

    Returns ``(out, names)``: the output object (started) and the dataset names of the columns.
    """
    from crashproof.explicit.agent_output import AgentOutput
    from crashproof.explicit.from_radioss import _engine_path
    eng = engine or _engine_path(starter)
    out = AgentOutput(s, run_dir, hist_dt=0, hist_every=0, fields_dt=fields_dt, fields_at_end=fields_dt is not None,
                      float32_fields=float32_fields, inputs=[starter] + ([eng] if eng and os.path.exists(eng) else []),
                      run_info=dict(driver='verif/crash/run_rad.py', velocity=w.velocity, tfile=w.info.tfile,
                                    th_columns=len(w.header), th_skipped=list(w.skipped)), **kw)
    names = th_names(w.header)
    H = out.w.history
    out._define_history()
    for n, h, (kind, var) in zip(names, w.header, w.kinds):
        H.define(n, _th_dimension(kind, var), '%s %s' % (kind, var) if var else kind, title=h, allow_nan=True)
    out.start()
    return out, names


def run(starter, engine=None, out=None, device='cpu', velocity='half', strict=True, verbose=True,
        model=None, t_end=None, progress=0, run_dir=None, fields_dt=None, float32_fields=False, output_kw=None):
    r"""Run a deck and write the CSV; return ``(header, rows, solver)``

    With ``run_dir``, also the run folder (:func:`run_output`; ``output_kw`` passed to
    :class:`~crashproof.explicit.agent_output.AgentOutput`); the solver gets the attribute
    ``agent_output``."""
    if model is None:
        model = model_from_radioss(starter, engine, strict=strict)
    info = model.radioss
    t0 = time.time()
    s = solver_from_radioss(model, device=device)     # with the initial state of the deck
    w = THWriter(model, s, velocity)
    s.th_writer = w
    dth = info.tfile
    rows = []
    pending = []
    r, lag = w.row()
    rows.append(r)
    pending = lag
    nxt = dth if dth > 0 else math.inf
    if t_end is not None:
        model.T = min(model.T, t_end)
    ao = names = None
    if run_dir:
        ao, names = run_output(w, s, run_dir, starter, engine, fields_dt, float32_fields, **(output_kw or {}))
        s.agent_output = ao
        rows_h = {'n': 0}

    def sync_h5(lag_only=None):
        r"""Rows of the CSV into history.h5: new rows appended, lagged columns of the last row updated"""
        if ao is None:
            return
        while rows_h['n'] < len(rows):
            ao.record_history(extra=dict(zip(names, rows[rows_h['n']])))
            rows_h['n'] += 1
        if lag_only:
            ao.w.history.update_last({names[pos + j]: rows[-1][pos + j] for pos, n, _ in lag_only for j in range(n)})
    try:
        _run_loop(s, w, model, rows, pending, nxt, dth, velocity, progress, sync_h5)
    except BaseException as e:
        if ao is not None:
            ao.fail(e)
        raise
    if ao is not None:
        ao.close(final_row=False)
    if verbose:
        print('%s: %d increments, t = %g, %.1f s; %d columns, %d rows'
              % (os.path.basename(os.fspath(starter)), s.inc, s.t, time.time() - t0,
                 len(w.header), len(rows)))
        for k in w.skipped:
            print('  not written:', k)
    if out:
        with open(out, 'w', newline='') as f:
            cw = csv.writer(f, quoting=csv.QUOTE_NONNUMERIC)
            cw.writerow(w.header)
            for r in rows:
                cw.writerow([float('%.10e' % x) for x in r])
    return w.header, rows, s


def _run_loop(s, w, model, rows, pending, nxt, dth, velocity, progress, sync_h5):
    r"""The increments of :func:`run` (rows appended to ``rows``)"""
    sync_h5()
    tw = time.time()
    if getattr(s, 'device_time', False):
        # device-time mode: the time is read once per output row (and by the solver's own
        # checks); the impulses accumulate on the device every increment
        state = dict(pending=pending)

        def each(s_):
            w.after_step(s_.__dict__['_dtp'])
            for pos, n, fn in state['pending']:
                rows[-1][pos:pos + n] = fn()
            sync_h5(state['pending'])
            state['pending'] = []
            if progress and s_.inc % progress == 0:
                print('inc %d t %.5g dt %.4g  %.2f ms/inc  KE %.6g IE %.6g'
                      % (s_.inc, s_.t, s_.dt_prev, 1e3 * (time.time() - tw) / s_.inc, s_.E['ALLKE'],
                         s_.E['ALLIE']), flush=True)
        while s.t < model.T * (1 - 1e-12):
            n0 = s.inc
            s.run(T=min(nxt, model.T), every=1, callback=each)
            if s.inc == n0:                      # t just below the output time (run's tolerance)
                s.step()
                each(s)
            if s.t >= nxt:
                r, state['pending'] = w.row()
                rows.append(r)
                sync_h5()
                while nxt <= s.t:
                    nxt += dth
        pending = state['pending']
    while s.t < model.T * (1 - 1e-12):
        s.step()
        if progress and s.inc % progress == 0:
            print('inc %d t %.5g dt %.4g  %.2f ms/inc  KE %.6g IE %.6g'
                  % (s.inc, s.t, s.dt_prev, 1e3 * (time.time() - tw) / s.inc, s.E['ALLKE'], s.E['ALLIE']),
                  flush=True)
        w.after_step(s.dt_prev)
        for pos, n, fn in pending:
            rows[-1][pos:pos + n] = fn()
        sync_h5(pending)
        pending = []
        if s.t >= nxt:
            r, pending = w.row()
            rows.append(r)
            sync_h5()
            while nxt <= s.t:
                nxt += dth


def read_csv(fn):
    r"""Header and data array of a ``th_to_csv`` file (or of ours)"""
    with open(fn) as f:
        rows = list(csv.reader(f))
    head = [h.strip() for h in rows[0]]
    while head and not head[-1]:
        head.pop()
    data = np.array([[float(x) for x in r[:len(head)]] for r in rows[1:] if r], float)
    return head, data


def column_keys(head):
    r"""Keys that identify the columns of a ``th_to_csv`` header independently of their position

    ``th_to_csv`` titles the columns of an object of a ``/TH`` group as ``"<group title> <id>
    <name> var <k>"`` with ``k`` the position of the column in the file. Under ``/AMS`` OpenRadioss
    writes the elements of a ``/TH/SHEL`` group in its internal order, not in the order of the
    deck, so the position does not identify a column. The key of a column is its title without
    the ``var <k>`` suffix (blanks normalised) and the number of earlier columns with the same
    title: the ``m``-th variable of an object. Global and part columns carry the variable name
    and are unique.

    Parameters
    ----------
    head : list of str
        Column titles.

    Returns
    -------
    list of tuple (str, int)
    """
    seen = {}
    out = []
    for h in head:
        t = ' '.join(re.sub(r'\s+var\s+\d+\s*$', '', h).split())
        m = seen.get(t, 0)
        seen[t] = m + 1
        out.append((t, m))
    return out


def compare(or_csv, fx_csv, tmin=0., quiet=False):
    r"""Per column ``max |FX - OR| / max |OR|`` (ours interpolated at the OpenRadioss times)

    Columns are matched by title and object identifier (:func:`column_keys`), never by position:
    OpenRadioss may write the objects of a group in another order (``/TH/SHEL`` under ``/AMS``).

    Parameters
    ----------
    or_csv, fx_csv : str or tuple (list of str, ndarray)
        OpenRadioss and crashproof histories: a CSV file name or ``(header, data)``.
    tmin : float
        Only OpenRadioss rows with ``t >= tmin`` are compared.
    quiet : bool
        Do not print the table.

    Returns
    -------
    list of (column index, header, rel. difference, max |OR|)
        The column index is that of the crashproof history (``fx_csv``); columns that are ``nan``
        throughout in ours are left out.

    Raises
    ------
    ValueError
        If a column title of one history has no match in the other (the message lists them).
    """
    ho, do = read_csv(or_csv) if isinstance(or_csv, str) else or_csv
    hf, df = read_csv(fx_csv) if isinstance(fx_csv, str) else fx_csv
    ko, kf = column_keys(ho), column_keys(hf)
    pos = {k: j for j, k in enumerate(kf)}
    if len(pos) != len(kf) or len(set(ko)) != len(ko):
        raise ValueError('duplicate column keys')
    miss_f = [ho[j] for j, k in enumerate(ko) if k not in pos]
    so = set(ko)
    miss_o = [hf[j] for j, k in enumerate(kf) if k not in so]
    if miss_f or miss_o:
        raise ValueError('unmatched column titles: %d OpenRadioss columns not in ours (first %r), '
                         '%d of ours not in OpenRadioss (first %r)'
                         % (len(miss_f), miss_f[:3], len(miss_o), miss_o[:3]))
    t = do[:, 0]
    sel = t >= tmin
    out = []
    for jo in range(1, len(ho)):
        j = pos[ko[jo]]
        if np.all(np.isnan(df[:, j])):
            continue
        y = np.interp(t, df[:, 0], df[:, j])
        sc = np.nanmax(np.abs(do[sel, jo])) if sel.any() else 0.
        d = np.nanmax(np.abs(y[sel] - do[sel, jo])) if sel.any() else 0.
        out.append((j, ho[jo], d / sc if sc > 0 else d, sc))
    if not quiet:
        for j, h, r, sc in out:
            print('%4d %-60s %10.3e  (max |OR| %.4e)' % (j, h.strip()[:60], r, sc))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('starter')
    ap.add_argument('engine', nargs='?')
    ap.add_argument('-o', '--out')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--velocity', default='half', choices=('half', 'full'))
    ap.add_argument('--compare')
    ap.add_argument('--no-strict', action='store_true')
    ap.add_argument('--t-end', type=float, default=None, help='stop at this time (deck units)')
    ap.add_argument('--progress', type=int, default=0, help='print every N increments')
    ap.add_argument('--fused', default='none', choices=('none', 'shells', 'full'),
                    help='compiled shell blocks (shells) and also TYPE25 contacts and rigid bodies (full)')
    ap.add_argument('--dt', default='radioss', choices=('radioss', 'element'),
                    help='element: without the nodal time step of OpenRadioss with contact interfaces')
    ap.add_argument('--converged', action='store_true',
                    help='radioss_conventions=False (converged return map of Iplas 1, ...)')
    ap.add_argument('--drilling', default=None,
                    help="drilling of model_from_radioss for Idrill 1 on QEPH ('zhu', 'off' or a factor)")
    ap.add_argument('--run-dir', default=None, help='also write the run folder of crashproof.results here')
    ap.add_argument('--hg-visc-energy', default='end', choices=('end', 'trapezoid'),
                    help='booking of the viscous hourglass work of the shells')
    ap.add_argument('--fields-dt', type=float, default=None, help='run folder: field frame interval (deck time)')
    ap.add_argument('--float32-fields', action='store_true', help='run folder: field frames in float32')
    ap.add_argument('--overwrite', action='store_true', help='run folder: replace an existing run folder')
    a = ap.parse_args(argv)
    model = None
    if a.fused != 'none' or a.dt != 'radioss' or a.converged or a.drilling is not None \
            or a.hg_visc_energy != 'end':
        drill = a.drilling
        if drill not in (None, 'zhu', 'off'):
            drill = float(drill)
        model = model_from_radioss(a.starter, a.engine, strict=not a.no_strict,
                                   radioss_conventions=not a.converged, drilling=drill,
                                   hg_visc_energy=a.hg_visc_energy)
        if a.dt == 'element':
            model.dt_nodal = None
        if a.fused != 'none':
            from crashproof.explicit.fused_shell import fuse_model
            print('fused shell blocks:', fuse_model(model))
        if a.fused == 'full':
            from crashproof.explicit.fused_contact import fuse_contacts
            from crashproof.explicit.fused_rigid import fuse_rigid
            print('fused contacts:', fuse_contacts(model))
            print('fused rigid bodies:', fuse_rigid(model))
    out = a.out
    if out is None:
        base = os.fspath(a.starter)
        base = base[:-len('_0000.rad')] if base.endswith('_0000.rad') else os.path.splitext(base)[0]
        out = base + 'T01_crashproof.csv'
    run(a.starter, a.engine, out, device=a.device, velocity=a.velocity, strict=not a.no_strict,
        t_end=a.t_end, progress=a.progress, model=model, run_dir=a.run_dir, fields_dt=a.fields_dt,
        float32_fields=a.float32_fields, output_kw=dict(overwrite=a.overwrite))
    print('written', out)
    if a.compare:
        compare(a.compare, out)


if __name__ == '__main__':
    main()
