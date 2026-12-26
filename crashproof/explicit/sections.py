r"""
Section forces through a cut (:mod:`crashproof.explicit.sections`)
==================================================================

:class:`Section` measures the force and the moment transmitted through a cut of the model, as the
``/SECT`` option of OpenRadioss with its ``/TH/SECTIO`` output: the cut is given by a group of
nodes (the nodes on the cut) and a group of elements (the elements on one side of the cut that
touch those nodes); the section force is the sum of the internal forces of these elements at
these nodes. In a crush test of a tube with the cut across the tube, it is the crush force.

The per-element nodal forces are taken where the blocks add them to the solver:
:func:`attach_sections` wraps ``block.forces`` of the blocks that hold elements of a section so
that, during the call, ``solver.fint`` and ``solver.mint`` record the rows that the block adds with
``index_add_`` (row ``r`` of a block with ``ne`` elements and ``k ne`` rows belongs to element
``r // k``; the block interface of ``notes/crash_solver_design.md`` adds ``(ne, nen, 3)`` arrays
reshaped to ``(ne nen, 3)``, or ``(ne, 3)`` arrays per element end). No change of the blocks or of
:class:`~crashproof.explicit.solver.CrashSolver` is needed.

The compiled blocks (:mod:`crashproof.explicit.fused_shell`, :mod:`crashproof.explicit.fused_solid`)
keep the nodal forces and moments of each element of the last increment in ``block.fe``, the rows that
the kernel sums into ``solver.fint`` and ``solver.mint`` (the fasteners of :mod:`crashproof.explicit.fused_joint`
give them by ``section_rows()``); :meth:`Section.compute` reads them there, also in
the device-time mode and with CUDA graphs, where the solver does not call ``block.forces``.

:func:`sections_from_radioss` builds the sections of the ``/SECT`` cards of a deck read by
:func:`crashproof.explicit.from_radioss.model_from_radioss` (manual definition: ``node_ID1..3``,
``grnod_ID``, ``grshel_ID``, ``grtria_ID``, ``grbric_ID``, ``Iframe``).
"""
import re

import numpy as np
import torch

from .determinism import index_add


class _Tap:
    r"""Stand-in for ``solver.fint`` / ``solver.mint`` during the ``forces`` call of a block

    Forwards ``index_add_`` to the real tensor and keeps ``(index, source)`` of each call; any
    other use is forwarded unchanged (not recorded).
    """

    def __init__(self, real):
        object.__setattr__(self, '_real', real)
        object.__setattr__(self, 'calls', [])

    def index_add_(self, dim, index, source, **kw):
        if dim != 0:
            raise NotImplementedError('section tap: index_add_ along dim %d' % dim)
        self.calls.append((index, source))
        if kw:
            self._real.index_add_(dim, index, source, **kw)
        else:                                   # the sum of a run without sections, also on a GPU
            index_add(self._real, index, source)
        return self._real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def __getitem__(self, k):
        return self._real[k]

    def __setitem__(self, k, v):
        raise NotImplementedError('section tap: a block writes into solver.fint/mint other than '
                                  'with index_add_; its section forces cannot be attributed')


def _compiled(block):
    r"""Whether the block runs in a compiled kernel, which keeps its element forces in ``block.fe``"""
    return hasattr(type(block), 'forces_dev')


def _wrap_block(block):
    r"""Install the recording wrapper on ``block.forces`` (once per block)"""
    if getattr(block, '_section_list', None) is not None:
        return
    block._section_list = []
    block._section_own_forces = 'forces' in block.__dict__
    orig = block.forces

    def forces(s, dt, _orig=orig, _blk=block):
        if _compiled(_blk):             # also a block that was switched after the sections were attached
            return type(_blk).forces(_blk, s, dt)
        if not _blk._section_list:
            return _orig(s, dt)
        f_real, m_real = s.fint, s.mint
        tf, tm = _Tap(f_real), _Tap(m_real)
        s.fint, s.mint = tf, tm
        try:
            out = _orig(s, dt)
        finally:
            s.fint, s.mint = f_real, m_real
        for sec in _blk._section_list:
            sec._collect(s, _blk, tf.calls, tm.calls, dt)
        return out

    block._section_forces_orig = orig
    block.forces = forces


def attach_sections(model, sections):
    r"""Attach sections to the blocks of a model

    Parameters
    ----------
    model : CrashModel
        The model; call before or after the solver is created (before: the forces of the cycle
        0 of the initial velocities are also measured).
    sections : list of Section
        Sections; their element lists name blocks of ``model.blocks``.

    Returns
    -------
    list of Section
        ``sections``.
    """
    for sec in sections:
        for blk, _ in sec.elements:
            _wrap_block(blk)
            if sec not in blk._section_list:
                blk._section_list.append(sec)
    return sections


def detach_sections(model):
    r"""Remove the wrappers of :func:`attach_sections` from the blocks of ``model``

    Parameters
    ----------
    model : CrashModel
        Model whose blocks are restored.
    """
    for blk in model.blocks:
        if getattr(blk, '_section_list', None) is not None:
            if blk._section_own_forces:
                blk.forces = blk._section_forces_orig
            else:
                del blk.forces
            del blk._section_forces_orig, blk._section_own_forces
            blk._section_list = None


def _frame(x1, x2, x3):
    r"""Orthonormal axes of a section from three points: e1 along 1-2, e3 normal to 1-2-3"""
    e1 = x2 - x1
    e1 = e1 / max(np.linalg.norm(e1), 1e-20)
    e3 = np.cross(e1, x3 - x1)
    e3 = e3 / max(np.linalg.norm(e3), 1e-20)
    e2 = np.cross(e3, e1)
    e2 = e2 / max(np.linalg.norm(e2), 1e-20)
    return np.stack((e1, e2, e3))


class Section:
    r"""Force and moment through a cut

    Parameters
    ----------
    nodes : (n,) int array
        Nodes of the cut (0-based).
    elements : list of (block, (m,) int array)
        Elements on one side of the cut, per block (indices into the block).
    frame_nodes : (3,) int array, optional
        Nodes ``N1, N2, N3`` of the section frame (current positions): `e_1` along N1-N2, `e_3`
        (the normal of the cut) normal to the plane N1-N2-N3, `e_2 = e_3 \times e_1`. Default
        ``None``: global axes, normal `z`.
    iframe : int
        Centre of the moments and output axes (OpenRadioss ``Iframe``): 0, the projection of N3
        on the line N1-N2; 1, the mean position of the cut nodes; 2, their centre of mass; 3,
        the global origin; moments ``M`` in the section axes. 10-13: the same centres, moments
        in global axes. Default 0.
    name : str
        Title.
    record : bool
        Keep the history of :attr:`out` in :attr:`history` (with the time). Default True.

    Attributes
    ----------
    out : dict
        Resultants of the last increment (time ``t^{n+1}``), numpy arrays of shape (3,):
        ``F`` (global force), ``FN`` (normal part, `(F\cdot e_3) e_3`), ``FT`` (``F - FN``),
        ``Mg`` (moment about the centre, global axes), ``M`` (``Mg`` in the output axes, see
        ``iframe``), ``C`` (centre), and the scalar ``P`` (power of the section forces and
        moments on the half-step velocities of the cut nodes).
    history : list of (float, dict)
        ``(t, out)`` per increment when ``record``.

    Notes
    -----
    The section force is

    .. math::
        \boldsymbol F = \sum_{e \in E} \sum_{a \in e \cap N} \boldsymbol f^{int}_{e,a},
        \qquad
        \boldsymbol M = \sum_{e \in E} \sum_{a \in e \cap N} (\boldsymbol x_a - \boldsymbol c)
        \times \boldsymbol f^{int}_{e,a} + \boldsymbol m^{int}_{e,a}

    with `E` the elements of the section, `N` its nodes, `\boldsymbol f^{int}_{e,a}` and
    `\boldsymbol m^{int}_{e,a}` the internal force and moment of element `e` at node `a` (as
    added to ``solver.fint``, ``solver.mint``) and `\boldsymbol c` the centre. With the
    elements of one side of a cut, `\boldsymbol F` is the force that the other side exerts on
    them through the cut nodes when those nodes carry no mass and no load; in a static state it
    equals the reaction of a support beyond the cut (with the sign of ``solver.rf``). The
    OpenRadioss ``/TH/SECTIO`` output has the same sign (checked on the QA deck ``box1_42``). The normal and the
    tangential parts and the centre follow the ``/SECT`` definition of the OpenRadioss Reference
    Guide (frame from N1, N2, N3; ``Iframe``); the centres and the normal direction match the
    OpenRadioss output of the QA deck ``box1_42`` for all the values of ``Iframe``
    (``verif/crash/output/sect_box1.py``). Positions are those of time `t^{n+1}`, at which the
    forces are evaluated. OpenRadioss writes impulses, `\sum_k \boldsymbol F^k \Delta t^{k+1/2}`
    (force of cycle `k` times an increment); :func:`impulse` forms them from :attr:`history`.

    Torch and compiled blocks give the same resultants to round-off.

    Only the forces of the elements are counted (OpenRadioss can add interfaces, ``Ninter``; not
    supported). An eroded element contributes nothing (its forces are zero).
    """

    def __init__(self, nodes, elements, frame_nodes=None, iframe=0, name='', record=True):
        self.nodes = np.unique(np.asarray(nodes, np.int64))
        self.elements = [(b, np.asarray(e, np.int64)) for b, e in elements]
        self.frame_nodes = None if frame_nodes is None else np.asarray(frame_nodes, np.int64)
        if iframe % 10 not in (0, 1, 2, 3) or iframe not in (0, 1, 2, 3, 10, 11, 12, 13):
            raise ValueError('iframe %r' % iframe)
        self.iframe = int(iframe)
        self.name = name
        self.record = record
        self.history = []
        self.out = None

    # ------------------------------------------------------------------------------------------
    def _masks(self, s, blk):
        # cache per block, keyed by its position in the element list (no object ids: the
        # attributes of a section are restored from a restart file in another process)
        key = [k for k, (b, _) in enumerate(self.elements) if b is blk][0]
        m = getattr(self, '_mcache', {}).get(key)
        if m is None:
            ne = blk.c.shape[0] if hasattr(blk, 'c') else len(blk.conn)
            esel = torch.zeros(ne, dtype=torch.bool, device=s.dev)
            for b, e in self.elements:
                if b is blk:
                    esel[torch.as_tensor(e, device=s.dev)] = True
            nsel = torch.zeros(s.nn, dtype=torch.bool, device=s.dev)
            nsel[torch.as_tensor(self.nodes, device=s.dev)] = True
            m = (esel, nsel, ne)
            self.__dict__.setdefault('_mcache', {})[key] = m
        return m

    def _reset(self, s, key=None):
        z = lambda: torch.zeros(s.nn, 3, dtype=s.dtype, device=s.dev)
        self._f, self._m = z(), z()
        self._key = key

    def _collect(self, s, blk, fcalls, mcalls, dt):
        r"""Add the rows of the cut nodes and section elements of one ``forces`` call"""
        # one evaluation of the forces = (increment counter, increment): the cycle 0 of the
        # initial velocities (dt = 1e-300) and the first step share the counter 0
        key = (int(s.inc), float(dt))
        if getattr(self, '_key', None) != key or not hasattr(self, '_f'):
            self._reset(s, key)
        self._add(s, blk, fcalls, self._f)
        self._add(s, blk, mcalls, self._m)

    def _add(self, s, blk, calls, acc):
        r"""Add to ``acc`` (nn, 3) the rows ``calls`` of the block at the cut nodes and section elements"""
        if calls:
            esel, nsel, ne = self._masks(s, blk)
            for idx, src in calls:
                nr = idx.numel()
                if nr % ne:
                    raise ValueError('section: %d rows added by a block of %d elements' % (nr, ne))
                el = torch.div(torch.arange(nr, device=s.dev), nr // ne, rounding_mode='floor')
                keep = esel[el] & nsel[idx]
                acc.index_add_(0, idx[keep], src.reshape(nr, 3)[keep].to(acc.dtype))

    def _forces(self, s):
        r"""Forces and moments (nn, 3) of the section elements at the cut nodes"""
        f, m = self._f, self._m
        blocks = {id(b): b for b, _ in self.elements if _compiled(b)}
        if blocks:
            f, m = f.clone(), m.clone()
            for b in blocks.values():
                idx, fe = b.section_rows() if hasattr(b, 'section_rows') else (b.c.reshape(-1), b.fe)
                self._add(s, b, [(idx, fe[..., :3])], f)
                if fe.shape[-1] == 6:
                    self._add(s, b, [(idx, fe[..., 3:])], m)
        return f, m

    # ------------------------------------------------------------------------------------------
    def compute(self, s):
        r"""Resultants of the forces collected in the last increment

        Parameters
        ----------
        s : CrashSolver
            Solver after its step (positions ``X0 + u`` and half-step velocities ``v``, ``w``).

        Returns
        -------
        dict
            :attr:`out`.
        """
        if not hasattr(self, '_f'):
            self._reset(s)        # no force call yet
        x = (s.X0 + s.u).detach().cpu().numpy()
        nd = self.nodes
        f, m = (q[nd].detach().cpu().numpy() for q in self._forces(s))
        xs = x[nd]
        if self.frame_nodes is not None:
            n1, n2, n3 = self.frame_nodes
            ax = _frame(x[n1], x[n2], x[n3])
        else:
            ax = np.eye(3)
        k = self.iframe % 10
        if k == 0:
            if self.frame_nodes is None:
                c = np.zeros(3)
            else:
                d13 = np.dot(x[n3] - x[n1], ax[0])
                c = x[n1] + d13 * ax[0]
        elif k == 1:
            c = xs.mean(0)
        elif k == 2:
            ms = s.mass[torch.as_tensor(nd, device=s.dev)].detach().cpu().numpy()
            c = (xs * ms[:, None]).sum(0) / max(ms.sum(), 1e-30)
        else:
            c = np.zeros(3)
        F = f.sum(0)
        Mg = (np.cross(xs - c, f) + m).sum(0)
        nrm = ax[2]
        FN = np.dot(F, nrm) * nrm
        M = Mg @ ax.T if self.iframe < 10 else Mg.copy()
        v = s.v[torch.as_tensor(nd, device=s.dev)].detach().cpu().numpy()
        w = s.w[torch.as_tensor(nd, device=s.dev)].detach().cpu().numpy()
        P = float((f * v).sum() + (m * w).sum())
        self.out = dict(F=F, FN=FN, FT=F - FN, Mg=Mg, M=M, C=c, P=P, axes=ax)
        return self.out

    def after_step(self, s):
        r"""Compute :attr:`out` and append it to :attr:`history` (monitor interface)

        Parameters
        ----------
        s : CrashSolver
            The solver, at the end of an increment.

        Returns
        -------
        dict
            :attr:`out`.
        """
        out = self.compute(s)
        if self.record:
            self.history.append((float(s.t), out))
        return out

    def series(self, key):
        r"""History of one resultant: ``(t (n,), values (n, 3))``

        Parameters
        ----------
        key : str
            Name of a resultant, a key of :attr:`out` (e.g. ``'F'`` or ``'M'``).

        Returns
        -------
        t : (n,) ndarray
            Times of the records, in the time unit of the model.
        values : (n, 3) ndarray
            The resultant at these times ((n,) for the scalar ``'P'``).
        """
        t = np.array([h[0] for h in self.history])
        return t, np.array([h[1][key] for h in self.history])


def impulse(t, F, t0=0., rule='previous'):
    r"""Impulses of a force history, as OpenRadioss writes them in its time histories

    Parameters
    ----------
    t : (n,) array
        Times ``t^1 .. t^n`` of the forces (one per increment).
    F : (n, ...) array
        Forces at these times.
    t0 : float
        Start time ``t^0``.
    rule : {'previous', 'next'}
        ``'previous'`` (default): `I^k = \sum_{j \le k} F^j (t^j - t^{j-1})`; ``'next'``:
        `I^k = \sum_{j \le k} F^j (t^{j+1} - t^j)` (the last increment repeated).

    Returns
    -------
    (n + 1,) times and (n + 1, ...) impulses
        Starting with ``t0`` and zero.

    Notes
    -----
    On the QA deck ``box1_42`` the ``/TH/SECTIO`` impulses agree with ``'previous'`` to 7e-5
    and with ``'next'`` to 2e-4 (ours interpolated linearly at the output times); the
    ``/TH/RBODY`` impulses of ``verif/crash/run_rad.py`` use the same rule.
    """
    t = np.concatenate(([t0], np.asarray(t, float)))
    F = np.asarray(F, float)
    dt = np.diff(t)
    if rule == 'next':
        dt = np.concatenate((dt[1:], dt[-1:]))
    elif rule != 'previous':
        raise ValueError(rule)
    shape = (-1,) + (1,) * (F.ndim - 1)
    I = np.cumsum(F * dt.reshape(shape), 0)
    return t, np.concatenate((np.zeros_like(I[:1]), I), 0)


# ------------------------------------------------------------------------------------------------
def _ints(line, w=10):
    out = []
    for k in range(0, len(line.rstrip('\n')), w):
        s = line[k:k + w].strip()
        out.append(int(float(s)) if s else 0)
    return out


def sections_from_radioss(model, strict=True):
    r"""Sections of the ``/SECT`` cards of the deck of a model built from OpenRadioss

    Parameters
    ----------
    model : CrashModel
        Built by :func:`crashproof.explicit.from_radioss.model_from_radioss` (``model.radioss``
        with the deck and the block of each part).
    strict : bool
        Raise on options that are not supported (``frame_ID``, ``Ninter > 0``, element groups
        other than shells, 3-node shells and bricks, ``ISAVE >= 100``); otherwise skip them.

    Returns
    -------
    dict
        ``{sect_ID: Section}`` in deck order, attached to the blocks (:func:`attach_sections`).

    Notes
    -----
    ``/SECT`` (block format, OpenRadioss Reference Guide): line 1 ``node_ID1 node_ID2 node_ID3
    grnod_ID ISAVE frame_ID Dt alpha``, line 2 the file name, line 3 ``grbric_ID (blank)
    grshel_ID grtrus_ID grbeam_ID grsprg_ID grtria_ID Ninter (blank) Iframe`` (10 characters
    each). The element groups are matched to
    the blocks through the element identifiers of each part, in the order in which the builder
    creates the blocks (elements of a part in deck order).
    """
    info = model.radioss
    deck = info.deck
    secs = {}
    eidx = {}
    for kind, typ in (('shell', 'SHEL'), ('sh3n', 'SH3N'), ('brick', 'BRIC')):
        el = getattr(deck, kind)
        if not el:
            continue
        for pid, blk in info.parts.items():
            sel = np.nonzero(el['part'] == pid)[0]
            for j, e in enumerate(el['id'][sel]):
                eidx[(typ, int(e))] = (blk, j)
    for u in deck.unknown:
        m = re.match(r'/SECT(?:/(\d+))?\s*$', u['keyword'].strip())
        if not m:
            continue
        sid = int(m.group(1) or 0)
        lines = list(u['lines'])
        # title line, then the cards (comments already removed by the reader)
        title = lines[0].strip() if lines else ''
        c1 = _ints(lines[1][:60]) + [0] * 6
        n1, n2, n3, grnod, isave, frame = c1[:6]
        c3 = _ints(lines[3].ljust(100)[:100]) + [0] * 10
        grbric, _, grshel, grtrus, grbeam, grsprg, grtria, ninter, _, iframe = c3[:10]
        bad = []
        if frame:
            bad.append('frame_ID')
        if ninter:
            bad.append('Ninter')
        if grtrus or grbeam or grsprg:
            bad.append('truss/beam/spring groups')
        if isave >= 100:
            bad.append('ISAVE %d' % isave)
        if bad:
            if strict:
                raise NotImplementedError('/SECT/%d: %s' % (sid, ', '.join(bad)))
            continue
        nodes = deck.node_index(np.asarray(deck.groups['GRNOD'][grnod]['ids'])) if grnod else []
        per = {}
        for gid, gt in ((grshel, 'GRSHEL'), (grtria, 'GRSH3N'), (grbric, 'GRBRIC')):
            if not gid:
                continue
            g = deck.groups[gt][gid]
            typ = {'SHELL': 'SHEL'}.get(g['type'].upper(), g['type'].upper())
            if typ not in ('SHEL', 'SH3N', 'BRIC'):
                raise NotImplementedError('/SECT/%d: /%s/%s' % (sid, gt, g['type']))
            for e in g['ids']:
                blk, j = eidx[(typ, int(e))]
                per.setdefault(id(blk), (blk, []))[1].append(j)
        fn = deck.node_index([n1, n2, n3]) if n1 and n2 and n3 else None
        secs[sid] = Section(nodes, [(b, np.array(j)) for b, j in per.values()], frame_nodes=fn,
                            iframe=iframe, name=title)
    attach_sections(model, list(secs.values()))
    return secs
