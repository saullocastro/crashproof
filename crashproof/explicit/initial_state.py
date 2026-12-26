r"""
Initial state of shells and solids (:mod:`crashproof.explicit.initial_state`)
=============================================================================

Reads the initial-state cards of an OpenRadioss starter deck (``/INISHE``, ``/INISH3``,
``/INIBRI``) or of a state file named by ``/INISTA`` (the ``.sta`` file written by the engine
keywords ``/STATE/...``) into an :class:`InitialState`, and applies it to a
:class:`~crashproof.explicit.model.CrashModel` (thicknesses, nodal coordinates; before the solver
is built) and to the element blocks of a :class:`~crashproof.explicit.solver.CrashSolver`
(stresses, equivalent plastic strains, resultants, internal energy; after the solver is built),
then recomputes the initial accelerations from the internal forces of the pre-stress.

Typical use::

    model = model_from_radioss('PLATE_0000.rad')
    state = read_initial_state(model.radioss.deck)
    apply_to_model(model, state)          # thicknesses, coordinates of /INISTA
    solver = CrashSolver(model)
    apply_to_solver(solver, state)        # stresses, plastic strains, energies, a0

Keywords read (card formats of the Radioss Reference Guide, input versions 2021 and later):

======================================================  ===================================================
``/INISHE/THICK``, ``/INISH3/THICK``                    element thickness
``/INISHE/EPSP``, ``/INISH3/EPSP``                      equivalent plastic strain of the element
``/INISHE/EPSP_F``, ``/INISH3/EPSP_F``                  equivalent plastic strain per point
``/INISHE/STRS_F``, ``/INISH3/STRS_F``                  stresses (element frame), plastic strain and
                                                        energies per point; resultants for ``npt = 0``
``/INISHE/STRS_F_GLOB``, ``/INISH3/STRS_F_GLOB``        the same in global axes
``/INISHE/STRA_F``, ``/INISH3/STRA_F``                  strains (read, not applied: the elements of
                                                        this solver have no total-strain state)
``/INIBRI/STRS_F``, ``/INIBRI/STRS_FGLO``               solid stresses, plastic strain, energy density
``/INIBRI/STRESS``, ``/INIBRI/EPSP``, ``/INIBRI/ENER``  older solid forms (one value set per element)
``/INISTA``                                             state file: its ``/NODE`` (coordinates), ``/SHELL``
                                                        (thickness) and initial-state cards
======================================================  ===================================================
"""
import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import torch

__all__ = ['InitialState', 'parse_initial_state', 'read_initial_state', 'read_state_file',
           'element_map', 'apply_to_model', 'apply_to_solver', 'initial_accelerations',
           'state_from_solver', 'write_inishe', 'nodal_to_element_thickness',
           'elastic_energy_shell']


# ------------------------------------------------------------------------------------------------
# containers
# ------------------------------------------------------------------------------------------------
@dataclass
class InitialState:
    r"""Initial state of the elements of a model, keyed by element identifiers of the deck

    Attributes
    ----------
    thick : dict
        ``{(kind, eid): t}`` element thickness, ``kind`` ``'SHELL'`` or ``'SH3N'``.
    shell : dict
        ``{(kind, eid): rec}`` with ``rec`` a dict: ``'npt'`` (points through the thickness,
        0 for resultants), ``'npg'`` (points in the plane), ``'sig'`` (npg, npt, 5) stresses
        ``11, 22, 12, 23, 31`` in the element frame (``None`` when absent), ``'epsp'`` (npg, npt)
        equivalent plastic strain (``None`` when absent), ``'energy'`` (5,) ``Em, Eb, H1, H2,
        H3`` (``None`` when absent): membrane and bending internal energies of the element and
        its three generalised hourglass forces, ``'res'`` (npg, 9) ``N1, N2, N12, N23, N31, EPSP, M1, M2,
        M12`` for ``npt = 0``, ``'sig_glob'`` (npg, npt, 6) global stresses ``XX, YY, ZZ, XY,
        YZ, ZX`` (``_GLOB`` cards; rotated to the element frame when applied).
    brick : dict
        ``{eid: rec}``: ``'sig'`` (np, 6) ``11, 22, 33, 12, 23, 31``, ``'frame'`` ``'local'`` or
        ``'global'``, ``'epsp'`` (np,), ``'eint'`` (np,) internal energy per unit volume,
        ``'rho'`` (np,) density (each ``None`` when absent).
    nodes : dict
        ``{nid: (3,) xyz}`` coordinates of a state file (``/INISTA``).
    strains : dict
        ``{(kind, eid): (npg, 8)}`` strains of ``STRA_F`` (``e1, e2, e12, e23, e31, k1, k2,
        k12``), kept for reference.
    notes : list of str
        What was read and not applied, or approximated.
    """
    thick: dict = field(default_factory=dict)
    shell: dict = field(default_factory=dict)
    brick: dict = field(default_factory=dict)
    nodes: dict = field(default_factory=dict)
    strains: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    def merge(self, other):
        r"""Add the entries of ``other`` (later entries replace earlier ones field by field)

        Parameters
        ----------
        other : InitialState
            The state to add.
        """
        self.thick.update(other.thick)
        for k, r in other.shell.items():
            cur = self.shell.setdefault(k, _shell_rec(r['npt'], r['npg']))
            for f, v in r.items():
                if v is not None:
                    cur[f] = v
        for k, r in other.brick.items():
            cur = self.brick.setdefault(k, _brick_rec())
            for f, v in r.items():
                if v is not None:
                    cur[f] = v
        self.nodes.update(other.nodes)
        self.strains.update(other.strains)
        self.notes.extend(other.notes)
        return self


def _shell_rec(npt, npg):
    return dict(npt=int(npt), npg=int(npg), sig=None, sig_glob=None, epsp=None, energy=None,
                res=None)


def _brick_rec():
    return dict(sig=None, frame='local', epsp=None, eint=None, rho=None)


# ------------------------------------------------------------------------------------------------
# fixed-width fields
# ------------------------------------------------------------------------------------------------
def _num(s):
    s = s.strip()
    if not s:
        return 0.
    try:
        return float(s)
    except ValueError:
        # Fortran exponent without 'E' (1.0-3) and 'D' exponents
        s2 = s.replace('D', 'E').replace('d', 'e')
        for k in range(len(s2) - 1, 0, -1):
            if s2[k] in '+-' and s2[k - 1] not in 'eE':
                s2 = s2[:k] + 'E' + s2[k:]
                break
        return float(s2)


def _cols(line, widths):
    out, p = [], 0
    for w in widths:
        out.append(line[p:p + w])
        p += w
    return out


def _ints(line, n=9):
    return [int(_num(c)) for c in _cols(line, (10,) * n)]


def _reals(line, n=5):
    return [_num(c) for c in _cols(line, (20,) * n)]


class _Lines:
    r"""Cursor over the data lines of a keyword block"""

    def __init__(self, lines):
        self.lines = list(lines)
        self.i = 0

    def more(self):
        return any(l.strip() for l in self.lines[self.i:])

    def next(self):
        if self.i >= len(self.lines):
            raise ValueError('initial-state block ends early')
        line = self.lines[self.i]
        self.i += 1
        return line.ljust(200)


# ------------------------------------------------------------------------------------------------
# keyword parsers
# ------------------------------------------------------------------------------------------------
def _p_thick(st, kind, cur):
    while cur.more():
        line = cur.next()
        if not line.strip():
            continue
        eid = int(_num(line[0:10]))
        st.thick[(kind, eid)] = _num(line[30:50])


def _p_epsp(st, kind, cur):
    while cur.more():
        line = cur.next()
        if not line.strip():
            continue
        eid = int(_num(line[0:10]))
        rec = st.shell.setdefault((kind, eid), _shell_rec(1, 1))
        rec['epsp_elem'] = _num(line[30:50])


def _p_epsp_f(st, kind, cur):
    while cur.more():
        line = cur.next()
        if not line.strip():
            continue
        eid, npt, npg = _ints(line, 3)
        thk = _num(line[30:50])
        n = max(npt, 1) * max(npg, 1)
        vals = []
        while len(vals) < n:
            row = cur.next()
            k = min(5, n - len(vals))
            vals.extend(_reals(row, k))
        rec = st.shell.setdefault((kind, eid), _shell_rec(npt, npg))
        rec['npt'], rec['npg'] = npt, npg
        # order of the cards: point in the plane fastest, then the point through the thickness
        rec['epsp'] = np.array(vals).reshape(max(npt, 1), max(npg, 1)).T.copy()
        if thk > 0:
            st.thick[(kind, eid)] = thk


def _p_strs_f(st, kind, cur, glob=False):
    while cur.more():
        line = cur.next()
        if not line.strip():
            continue
        eid, npt, npg = _ints(line, 3)
        thk = _num(line[30:50])
        en = np.array(_reals(cur.next(), 5))
        nq = max(npg, 1)
        rec = st.shell.setdefault((kind, eid), _shell_rec(npt, npg))
        rec['npt'], rec['npg'] = npt, npg
        rec['energy'] = en
        if npt == 0:
            if glob:
                raise NotImplementedError('STRS_F_GLOB with npt = 0 (global integration)')
            res = np.array([_reals(cur.next(), 5) + _reals(cur.next(), 4) for _ in range(nq)])
            rec['res'] = res
        else:
            rows = []
            for _ in range(npt * nq):
                if glob:
                    a = _reals(cur.next(), 3)
                    b = _reals(cur.next(), 5)
                    rows.append(a + b[:3] + [b[3]])
                else:
                    rows.append(_reals(cur.next(), 3) + _reals(cur.next(), 3))
            rows = np.array(rows).reshape(npt, nq, -1).transpose(1, 0, 2)
            if glob:
                rec['sig_glob'] = rows[..., :6].copy()
            else:
                # cards S1 S2 S12 / S23 S31 EPSP
                rec['sig'] = rows[..., :5].copy()
            rec['epsp'] = rows[..., -1].copy()
        if thk > 0:
            st.thick[(kind, eid)] = thk


def _p_stra_f(st, kind, cur):
    while cur.more():
        line = cur.next()
        if not line.strip():
            continue
        eid, npt, npg = _ints(line, 3)
        rows = [_reals(cur.next(), 5) + _reals(cur.next(), 3) for _ in range(max(npg, 1))]
        st.strains[(kind, eid)] = np.array(rows)


def _p_bri_strs_f(st, cur, frame):
    while cur.more():
        line = cur.next()
        if not line.strip():
            continue
        eid, nb, isolnod, isolid = _ints(line, 4)
        nb = max(nb, 1)
        first = (isolnod == 8 and nb in (1, 8) and isolid != 14) or (isolnod == 4 and nb == 1)
        sig, ep, ei, rho = [], [], [], []
        for _ in range(nb):
            if first:
                e, r = _reals(cur.next(), 2)
                s = _reals(cur.next(), 3) + _reals(cur.next(), 3)
                p = _reals(cur.next(), 1)[0]
            else:
                s = _reals(cur.next(), 3) + _reals(cur.next(), 3)
                p, e, r = _reals(cur.next(), 3)
            sig.append(s)
            ep.append(p)
            ei.append(e)
            rho.append(r)
        rec = st.brick.setdefault(eid, _brick_rec())
        rec.update(sig=np.array(sig), frame=frame, epsp=np.array(ep), eint=np.array(ei),
                   rho=np.array(rho))


def _p_bri_stress(st, cur):
    while cur.more():
        line = cur.next()
        if not line.strip():
            continue
        eid = int(_num(line[0:10]))
        a = [_num(c) for c in _cols(line[20:], (20, 20, 20))]
        b = _reals(cur.next(), 3)
        rec = st.brick.setdefault(eid, _brick_rec())
        # /INIBRI/STRESS: SIGMA_x SIGMA_y SIGMA_z / SIGMA_xy SIGMA_yz SIGMA_xz, global axes
        rec.update(sig=np.array([a + b]), frame='global')


def _p_bri_value(st, cur, what):
    while cur.more():
        line = cur.next()
        if not line.strip():
            continue
        eid = int(_num(line[0:10]))
        rec = st.brick.setdefault(eid, _brick_rec())
        rec[what] = np.array([_num(line[20:40])])


def parse_initial_state(blocks, base_dir='.', _depth=0):
    r"""Initial state from keyword blocks of a deck

    Parameters
    ----------
    blocks : list of dict
        Keyword blocks ``{'keyword': '/INISHE/STRS_F', 'lines': [...]}`` (the form of
        :attr:`crashproof.radioss.RadiossDeck.unknown`); other keywords are skipped.
    base_dir : str
        Directory against which the file of ``/INISTA`` is searched.

    Returns
    -------
    InitialState

    Notes
    -----
    Point ordering of ``STRS_F`` and ``EPSP_F``: the cards run over the points in the plane
    (``npg``) fastest, then over the points through the thickness (``npt``), from the bottom
    surface (`\zeta = -1/2`) to the top (the order of the state files of OpenRadioss, checked
    on their bending stresses); the arrays are stored as (npg, npt).
    """
    st = InitialState()
    for b in blocks:
        kw = b['keyword'].strip().upper()
        parts = [p for p in kw.split('/') if p]
        if not parts:
            continue
        cur = _Lines(b['lines'])
        head = parts[0]
        opt = parts[1] if len(parts) > 1 else ''
        if head in ('INISHE', 'INISH3'):
            kind = 'SHELL' if head == 'INISHE' else 'SH3N'
            if opt == 'THICK':
                _p_thick(st, kind, cur)
            elif opt == 'EPSP':
                _p_epsp(st, kind, cur)
            elif opt == 'EPSP_F':
                _p_epsp_f(st, kind, cur)
            elif opt == 'STRS_F':
                _p_strs_f(st, kind, cur)
            elif opt == 'STRS_F_GLOB':
                _p_strs_f(st, kind, cur, glob=True)
            elif opt == 'STRA_F':
                _p_stra_f(st, kind, cur)
                st.notes.append('/%s/STRA_F read, not applied (no total-strain state)' % head)
            else:
                st.notes.append('/%s/%s not supported, ignored' % (head, opt))
        elif head == 'INIBRI':
            if opt == 'STRS_F':
                _p_bri_strs_f(st, cur, 'local')
            elif opt == 'STRS_FGLO':
                _p_bri_strs_f(st, cur, 'global')
            elif opt == 'STRESS':
                _p_bri_stress(st, cur)
            elif opt == 'EPSP':
                _p_bri_value(st, cur, 'epsp')
            elif opt == 'ENER':
                _p_bri_value(st, cur, 'eint')
            else:
                st.notes.append('/INIBRI/%s not supported, ignored' % opt)
        elif head == 'INISTA':
            if _depth > 2:
                raise ValueError('/INISTA nested too deeply')
            name = cur.next()[:16].strip() if cur.more() else ''
            st.merge(read_state_file(_find_state_file(name, base_dir), _depth=_depth + 1))
    return st


def _find_state_file(name, base_dir):
    cands = [name, name + '.sta']
    for c in cands:
        p = c if os.path.isabs(c) else os.path.join(base_dir, c)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError('/INISTA: state file %r not found in %s' % (name, base_dir))


def read_state_file(path, _depth=0):
    r"""Initial state of an OpenRadioss state file (``.sta``, written by ``/STATE/...``)

    Parameters
    ----------
    path : str
        The state file. Its ``/NODE`` cards give :attr:`InitialState.nodes` (the coordinates at
        the time of the state), its ``/SHELL`` and ``/SH3N`` cards the thicknesses, its
        ``/INISHE``, ``/INISH3`` and ``/INIBRI`` cards the rest.

    Returns
    -------
    InitialState
    """
    with open(path, 'r', encoding='latin-1') as f:
        raw = f.read().splitlines()
    blocks, cur = [], None
    for line in raw:
        if line[:1] in ('#', '$'):
            continue
        if line[:1] == '/' and len(line) > 1 and line[1].isalpha():
            cur = {'keyword': line.split()[0] if line.split() else line, 'lines': [],
                   'full': line.strip()}
            blocks.append(cur)
        elif cur is not None:
            cur['lines'].append(line.rstrip('\r'))
    st = InitialState()
    other = []
    for b in blocks:
        kw = b['full'].replace(' ', '').upper()
        if kw.startswith('/NODE'):
            for line in b['lines']:
                if line.strip():
                    line = line.ljust(70)
                    st.nodes[int(_num(line[0:10]))] = np.array(
                        [_num(line[10:30]), _num(line[30:50]), _num(line[50:70])])
        elif kw.startswith('/SHELL') or kw.startswith('/SH3N'):
            kind = 'SHELL' if kw.startswith('/SHELL') else 'SH3N'
            for line in b['lines']:
                if line.strip():
                    line = line.ljust(100)
                    t = _num(line[80:100])                 # as THICK of the starter cards
                    if t > 0:
                        st.thick[(kind, int(_num(line[0:10])))] = t
        elif kw.startswith('/BEGIN') or kw.startswith('/ENDDATA'):
            continue
        else:
            other.append({'keyword': b['full'], 'lines': b['lines']})
    st.merge(parse_initial_state(other, os.path.dirname(os.path.abspath(path)), _depth))
    return st


def read_initial_state(deck):
    r"""Initial state of a :class:`crashproof.radioss.RadiossDeck` (from ``deck.unknown``)

    Parameters
    ----------
    deck : crashproof.radioss.RadiossDeck
        The starter deck.

    Returns
    -------
    InitialState
        The state; empty when the deck has no such cards.
    """
    blocks = [u for u in deck.unknown
              if u['keyword'].strip().upper().split('/')[1:2][0] in
              ('INISHE', 'INISH3', 'INIBRI', 'INISTA')]
    return parse_initial_state(blocks, os.path.dirname(os.path.abspath(deck.path or '.')))


# ------------------------------------------------------------------------------------------------
# element identifiers of the blocks
# ------------------------------------------------------------------------------------------------
def element_map(model):
    r"""Block and row of each element identifier of a model built from an OpenRadioss deck

    Parameters
    ----------
    model : CrashModel
        With ``model.radioss`` (:func:`crashproof.explicit.from_radioss.model_from_radioss`), or
        with blocks that carry ``elem_id`` (ne,) and ``elem_kind`` (``'SHELL'``, ``'SH3N'``,
        ``'BRICK'``).

    Returns
    -------
    dict
        ``{(kind, eid): (block, row)}``.

    Notes
    -----
    Without ``elem_id`` on a block the rows are those of the builder: the elements of the part
    of the block in the order of the deck (``/SHELL``, ``/SH3N`` or ``/BRICK``).
    """
    out = {}
    info = getattr(model, 'radioss', None)
    for blk in model.blocks:
        ids = getattr(blk, 'elem_id', None)
        if ids is not None:
            kind = getattr(blk, 'elem_kind', 'SHELL')
            for r, e in enumerate(np.asarray(ids)):
                out[(kind, int(e))] = (blk, r)
    if info is None:
        return out
    deck = info.deck
    for pid, blk in info.parts.items():
        if getattr(blk, 'elem_id', None) is not None:
            continue
        for kind, el in (('SHELL', deck.shell), ('SH3N', deck.sh3n), ('BRICK', deck.brick)):
            if el and np.any(el['part'] == pid):
                ids = el['id'][el['part'] == pid]
                for r, e in enumerate(ids):
                    out[(kind, int(e))] = (blk, r)
    return out


def nodal_to_element_thickness(conn, t_node):
    r"""Element thicknesses from nodal thicknesses: the mean over the distinct nodes

    Parameters
    ----------
    conn : (ne, nen) int array
        Connectivity (a triangle as a quadrilateral with ``conn[:, 2] == conn[:, 3]`` counts its
        third node once).
    t_node : (nn,) float array
        Thickness at the nodes.

    Returns
    -------
    (ne,) float array

    Notes
    -----
    The one-point shells use one thickness per element; the mean of the nodal values is the
    thickness at the element centre for a thickness linear over a triangle or bilinear over a
    parallelogram.
    """
    conn = np.asarray(conn)
    t_node = np.asarray(t_node, float)
    if conn.shape[1] == 4:
        tri = conn[:, 2] == conn[:, 3]
        t4 = t_node[conn].mean(1)
        t3 = t_node[conn[:, :3]].mean(1)
        return np.where(tri, t3, t4)
    return t_node[conn].mean(1)


# ------------------------------------------------------------------------------------------------
# apply
# ------------------------------------------------------------------------------------------------
def apply_to_model(model, state, emap=None):
    r"""Apply the thicknesses and the coordinates of an initial state to a model

    Call before the solver is built: the thickness enters the masses and the time step.

    Parameters
    ----------
    model : CrashModel
    state : InitialState
    emap : dict, optional
        :func:`element_map` of the model (computed when ``None``).

    Returns
    -------
    int
        Number of thicknesses set.
    """
    emap = element_map(model) if emap is None else emap
    n = 0
    for key, t in state.thick.items():
        if key not in emap:
            raise KeyError('initial state: element %s %d not in the model' % key)
        blk, r = emap[key]
        blk.t0[r] = t
        n += 1
    if state.nodes:
        deck = model.radioss.deck
        ids = np.array(sorted(state.nodes))
        idx = deck.node_index(ids)
        X0 = np.array(model.X0, float)
        X0[idx] = np.array([state.nodes[i] for i in ids])
        model.X0 = X0
    return n


def _shell_frame(blk, X0):
    r"""Rotation (ne, 3, 3) of the element frames of a shell block on ``X0`` (rows = axes)"""
    xe = X0[blk.c]
    return blk.geometry(xe)[0]


def elastic_energy_shell(blk, rows=None):
    r"""Elastic strain energy of the stresses of shell elements (plane stress + transverse shear)

    Parameters
    ----------
    blk : Shell4, ShellQEPH or Shell3
        A block after ``setup``.
    rows : array of int, optional
        Elements (all when ``None``).

    Returns
    -------
    (n,) tensor
        `A t \sum_k w^N_k \tfrac{1}{2E}(\sigma_{11}^2 + \sigma_{22}^2 - 2\nu\sigma_{11}\sigma_{22}
        + 2(1+\nu)\sigma_{12}^2) + A t \tau^2 / (2 k G)`, `A` the area of the initial geometry.
    """
    rows = torch.arange(blk.ne, device=blk.dev) if rows is None else torch.as_tensor(rows, device=blk.dev)
    E, nu = blk.material.E, blk.material.nu
    s = blk.sig[rows]
    w = (s[..., 0] ** 2 + s[..., 1] ** 2 - 2 * nu * s[..., 0] * s[..., 1]
         + 2 * (1 + nu) * s[..., 2] ** 2) / (2 * E)
    t = blk.thk[rows]
    A = blk.A0[rows].abs()
    e = A * t * (blk.wN[None, :] * w).sum(1)
    k = getattr(blk, 'kshear', 0.)
    if k > 0:
        G = E / (2 * (1 + nu))
        e = e + A * t * (blk.tau[rows] ** 2).sum(1) / (2 * k * G)
    return e


def apply_to_solver(solver, state, energy='auto', emap=None, accelerations=True, hourglass=True):
    r"""Apply the stresses, plastic strains and energies of an initial state to the blocks

    Parameters
    ----------
    solver : CrashSolver
        Built on the model to which :func:`apply_to_model` was applied (no increment taken).
    state : InitialState
    energy : str
        Initial internal energy of the elements with stresses: ``'auto'`` (the energies
        ``Em + Eb`` of the cards when given and non-zero, else ``'elastic'``),
        ``'given'``, ``'elastic'`` (:func:`elastic_energy_shell`; for solids `V \sigma :
        C^{-1} \sigma / 2`, or ``Eint V`` when the cards give it) or ``'zero'``.
    emap : dict, optional
        :func:`element_map` of the model.
    accelerations : bool
        Recompute the initial accelerations from the internal forces of the pre-stress
        (:func:`initial_accelerations`). Default ``True``.
    hourglass : bool
        Set the elastic hourglass forces ``hgf`` of :class:`~crashproof.explicit.shell4.Shell4`
        (``Ishell`` 1, 4) to ``H1, H2, H3`` of the cards. Default ``True``.

    Returns
    -------
    dict
        ``{'shells': n, 'bricks': n, 'E0': initial internal energy}``.

    Raises
    ------
    NotImplementedError
        For a :class:`~crashproof.explicit.distributed.DistributedSolver`.

    Notes
    -----
    **Shells** (:class:`~crashproof.explicit.shell4.Shell4`, ``ShellQEPH``,
    :class:`~crashproof.explicit.shell3.Shell3`): the stresses ``11, 22, 12`` of the points go to
    ``sig`` (the corotational element frame, the frame of the cards ``STRS_F``; the global
    stresses of ``STRS_F_GLOB`` are rotated into it, `\sigma_l = R \sigma_g R^T` with the
    frame `R` of the initial geometry), the transverse shear ``31, 23`` (mean over the points
    with the membrane weights) to ``tau = (13, 23)``, the plastic strain to the first state
    variable of the material (the equivalent plastic strain of
    :mod:`crashproof.explicit.plane_stress`), and the resultants ``Nres``, ``Mres``, ``Qres``
    follow from :func:`crashproof.explicit.shell4.thickness_rule`. The number of points through
    the thickness must be that of the block. Several points in the plane (OpenRadioss writes
    four for ``Ishell = 24``) are averaged: the one-point blocks keep the mean, and the
    linear part (the QEPH hourglass stresses) starts from zero (noted in ``state.notes``).
    ``npt = 0`` (resultants of global integration) is applied as the linear stress
    distribution `\sigma(\zeta) = N/t + 12 M \zeta / t^2` with ``N1..N12`` taken as forces per
    unit length and ``M1..M12`` as moments per unit length (an assumption, not checked against
    OpenRadioss). A plastic strain of ``/INISHE/EPSP`` (one per element) goes to every point.
    ``H1, H2, H3`` of ``STRS_F`` are the elastic generalised hourglass forces of the element
    (membrane x, membrane y, out of plane), the ``hgf`` of
    :class:`~crashproof.explicit.shell4.Shell4`; with them, the state written by OpenRadioss at
    the end of a run continues in this solver as in OpenRadioss (``verif/crash/initial``:
    histories within 2e-5). The internal energy of an element is ``Em + Eb``, which is what
    OpenRadioss reports as its initial internal energy.

    **Solids** (:class:`~crashproof.explicit.hex8r.Hex8R`): the mean over the points of the cards
    to ``sig`` (global) and ``sig_loc`` (corotational frame of the initial geometry,
    ``sig_loc = E^T sig E``); ``STRS_F`` stresses are taken in that corotational frame,
    ``STRS_FGLO`` and ``STRESS`` in global axes.
    """
    if hasattr(solver, 'dec'):
        raise NotImplementedError('initial state on a DistributedSolver: it holds a part of the elements only')
    emap = element_map(solver.model) if emap is None else emap
    E0 = 0.
    nsh = nbr = 0
    touched = {}
    for key, rec in state.shell.items():
        if key not in emap:
            raise KeyError('initial state: element %s %d not in the model' % key)
        blk, r = emap[key]
        N = blk.N
        dev, dt = blk.dev, blk.dtype
        sig = rec.get('sig')
        if rec.get('sig_glob') is not None:
            R = _shell_frame(blk, solver.X0)[r].cpu().numpy()
            g = rec['sig_glob']
            S = np.zeros(g.shape[:2] + (3, 3))
            S[..., 0, 0], S[..., 1, 1], S[..., 2, 2] = g[..., 0], g[..., 1], g[..., 2]
            S[..., 0, 1] = S[..., 1, 0] = g[..., 3]
            S[..., 1, 2] = S[..., 2, 1] = g[..., 4]
            S[..., 0, 2] = S[..., 2, 0] = g[..., 5]
            L = np.einsum('ij,pqjk,lk->pqil', R, S, R)
            sig = np.stack((L[..., 0, 0], L[..., 1, 1], L[..., 0, 1], L[..., 1, 2], L[..., 0, 2]), -1)
        if rec.get('res') is not None:
            res = rec['res'].mean(0)
            t = float(blk.thk[r])
            z = blk.zeta.cpu().numpy()
            sig = np.zeros((1, N, 5))
            for j, (n_, m_) in enumerate(((0, 6), (1, 7), (2, 8))):
                sig[0, :, j] = res[n_] / t + 12. * res[m_] * z / (t * t)
            sig[0, :, 3] = res[3] / t
            sig[0, :, 4] = res[4] / t
            rec_ep = np.full((1, N), res[5])
            state.notes.append('%s %d: npt = 0 resultants applied as a linear stress' % key)
        else:
            rec_ep = rec.get('epsp')
        if sig is not None:
            if sig.shape[1] != N:
                raise ValueError('%s %d: %d points through the thickness in the state, %d in the '
                                 'block' % (key[0], key[1], sig.shape[1], N))
            if sig.shape[0] > 1:
                touched.setdefault('npg', set()).add(sig.shape[0])
            s = torch.as_tensor(sig.mean(0), dtype=dt, device=dev)          # (N, 5)
            blk.sig[r] = s[:, :3]
            tau = (blk.wN[:, None] * s[:, 3:5]).sum(0)                       # (23, 31)
            blk.tau[r] = torch.stack((tau[1], tau[0]))
        ep = rec_ep
        if ep is None and rec.get('epsp_elem') is not None:
            ep = np.full((1, N), rec['epsp_elem'])
        if ep is not None:
            ep = np.asarray(ep, float)
            if ep.shape[-1] != N:
                raise ValueError('%s %d: %d plastic strains through the thickness, %d points'
                                 % (key[0], key[1], ep.shape[-1], N))
            if blk.sv.shape[-1] >= 1:
                blk.sv[r, :, 0] = torch.as_tensor(ep.mean(0), dtype=blk.dtype, device=blk.dev)
            elif np.any(ep != 0):
                raise ValueError('%s %d: plastic strain given, material without state' % key)
        if sig is not None:
            t = blk.thk[r]
            blk.Nres[r] = t * (blk.wN[:, None] * blk.sig[r]).sum(0)
            blk.Mres[r] = t * t * (blk.wM[:, None] * blk.sig[r]).sum(0)
            blk.Qres[r] = t * blk.tau[r]
            en = rec.get('energy')
            if hourglass and en is not None and rec['npg'] <= 1 and hasattr(blk, 'hgf') \
                    and not hasattr(blk, 'hgs'):
                blk.hgf[r] = torch.as_tensor(en[2:5], dtype=blk.dtype, device=blk.dev)
            mode = energy
            en = rec.get('energy')
            if mode == 'auto':
                mode = 'given' if en is not None and np.any(en != 0) else 'elastic'
            if mode == 'given':
                e = float(en[0] + en[1]) if en is not None else 0.
            elif mode == 'elastic':
                e = float(elastic_energy_shell(blk, [r])[0])
            elif mode == 'zero':
                e = 0.
            else:
                raise ValueError(energy)
            blk.eint[r] = e
            E0 += e
        nsh += 1
    if 'npg' in touched:
        state.notes.append('stresses of %s points in the plane averaged to one point; the linear '
                           'part (hourglass stresses) starts from zero' % sorted(touched['npg']))
    for eid, rec in state.brick.items():
        key = ('BRICK', eid)
        if key not in emap:
            raise KeyError('initial state: brick %d not in the model' % eid)
        blk, r = emap[key]
        dev, dt = blk.dev, blk.dtype
        if rec.get('sig') is not None:
            s = torch.as_tensor(np.asarray(rec['sig'], float).mean(0), dtype=dt, device=dev)
            S = _tensor6(s)
            Ef = blk.E0[r] if hasattr(blk, 'E0') else torch.eye(3, dtype=dt, device=dev)
            if rec['frame'] == 'global':
                Sg, Sl = S, Ef.T @ S @ Ef
            else:
                Sl, Sg = S, Ef @ S @ Ef.T
            blk.sig[r] = _voigt6(Sg)
            blk.sig_loc[r] = _voigt6(Sl)
            V = blk.V0[r]
            mode = energy
            ei = rec.get('eint')
            if mode == 'auto':
                mode = 'given' if ei is not None and np.any(np.asarray(ei) != 0) else 'elastic'
            if mode == 'given':
                e = float(np.mean(ei) * V) if ei is not None else 0.
            elif mode == 'elastic':
                m = blk.material
                Em, nu = m.E, m.nu
                sv = _voigt6(Sg)
                e = float(V * ((sv[:3] ** 2).sum() - 2 * nu * (sv[0] * sv[1] + sv[1] * sv[2] + sv[0] * sv[2])
                               + 2 * (1 + nu) * (sv[3:] ** 2).sum()) / (2 * Em))
            elif mode == 'zero':
                e = 0.
            else:
                raise ValueError(energy)
            blk.eint[r] = e
            E0 += e
        if rec.get('epsp') is not None:
            if blk.sv.shape[-1] >= 1:
                blk.sv[r, 0] = float(np.mean(rec['epsp']))
            elif np.any(np.asarray(rec['epsp']) != 0):
                raise ValueError('brick %d: plastic strain given, material without state' % eid)
        nbr += 1
    if accelerations:
        initial_accelerations(solver)
    solver.E['ALLIE'] = float(sum(b.eint.sum() for b in solver.model.blocks))
    return dict(shells=nsh, bricks=nbr, E0=E0)


def _tensor6(s):
    S = torch.zeros(3, 3, dtype=s.dtype, device=s.device)
    S[0, 0], S[1, 1], S[2, 2] = s[0], s[1], s[2]
    S[0, 1] = S[1, 0] = s[3]
    S[1, 2] = S[2, 1] = s[4]
    S[0, 2] = S[2, 0] = s[5]
    return S


def _voigt6(S):
    return torch.stack((S[0, 0], S[1, 1], S[2, 2], S[0, 1], S[1, 2], S[0, 2]))


_CONTACT_ACCUMULATORS = ('energy', 'efric', 'wfric', 'wfric_ee', 'edamp', 'edamp_ee', 'impulse_n',
                         'impulse_t', 'inc')


def _contact_cycle0(s, c):
    r"""Forces of the contact ``c`` at ``t = 0`` added to ``s.fcont`` (cycle 0 of an initial state)

    The contact is called with the first increment ``s.dt`` (its rate terms, damping and the
    friction increment, vanish for a state at rest; its stability-based stiffnesses need a
    finite increment). Its cumulative counters (energies, impulses, increment count) are left
    as they were; the force and position it keeps for the trapezoidal work of the next increment
    are those of ``t = 0``.
    """
    keep = {k: getattr(c, k) for k in _CONTACT_ACCUMULATORS if hasattr(c, k)}
    keep = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in keep.items()}
    c.forces(s, s.dt)
    for k, v in keep.items():
        setattr(c, k, v)


def initial_accelerations(solver):
    r"""Recompute the accelerations at ``t = 0`` with the internal forces of the initial state

    To be called after an initial stress has been applied. The accelerations of the solver are
    replaced; the internal energy of the blocks is not changed.

    Parameters
    ----------
    solver : CrashSolver
        The solver, before its first increment.

    Notes
    -----
    The solver computes `a^0` at construction from the loads and the viscous forces of the
    initial velocities only (a stress-free start). This function repeats that start with the
    internal forces of the stresses: the blocks are called with a vanishing increment
    (``1e-300``, no strain increment, the cycle 0 of
    :class:`~crashproof.explicit.solver.CrashSolver`), and the contacts on the initial geometry
    (:func:`_contact_cycle0`): `a^0 = (f_{ext} + f_{cont} - f_{int}) / m` (or the accelerations
    of the selective mass scaling), zero at the prescribed dofs. Without the contact forces a
    state clamped through penalty contacts (a preloaded bolted joint) would start with its
    clamping force as an unbalanced nodal force and would not be at rest.
    """
    s = solver
    m = s.model
    for x in (s.fint, s.mint, s.fcont, s.mcont):
        x.zero_()
    e0 = [b.eint.clone() for b in m.blocks]
    for b in m.blocks:
        b.forces(s, 1e-300)
    for b, e in zip(m.blocks, e0):
        b.eint.copy_(e)             # in place: a compiled block works on this memory
    for c in m.contacts:
        _contact_cycle0(s, c)
    fnet = s.fext + s.fcont - s.fint
    mnet = s.mext + s.mcont - s.mint
    if m.ams is not None:
        zero = torch.zeros(s.nn, 6, dtype=s.dtype, device=s.dev)
        a, wd = m.ams.accelerations(s, fnet, mnet, s.dt, zero)
        s.fadd = m.ams.coupling_force()
    else:
        msafe = torch.where(s.mass > 0, s.mass, torch.ones_like(s.mass))
        Isafe = torch.where(s.Ir > 0, s.Ir, torch.ones_like(s.Ir))
        a = fnet / msafe[:, None]
        wd = mnet / Isafe[:, None] * s.rot[:, None]
    for w in m.walls:
        if hasattr(w, 'update_acceleration'):
            w.update_acceleration(s, a, wd)
    ke = [getattr(r, 'ke', None) for r in m.rigid]
    for r, k in zip(m.rigid, ke):
        r.update_acceleration(s, a, wd)
        if k is not None:
            r.ke = k                # of the initial velocities; the call takes those half an increment later
    for w in m.walls:
        if hasattr(w, 'after_kinematics'):
            w.after_kinematics(s, a, wd)
    s.a = a * (~s.presc[:, :3])
    s.wdot = wd * s.rot[:, None] * (~s.presc[:, 3:])
    s._E_ke()


# ------------------------------------------------------------------------------------------------
# export (round trip)
# ------------------------------------------------------------------------------------------------
def state_from_solver(solver, emap=None, kinds=('SHELL', 'SH3N')):
    r"""Initial state of the shells of a solver (stresses, plastic strain, thickness, energy)

    The inverse of :func:`apply_to_solver` for the shells: one point in the plane, ``sig`` with
    the transverse shear ``tau`` repeated at every point, ``energy`` ``(eint, 0, H1, H2, H3)``
    with the hourglass forces ``hgf`` of :class:`~crashproof.explicit.shell4.Shell4` (zeros for
    the other blocks).

    Parameters
    ----------
    solver : CrashSolver
        The solver.
    emap : dict, optional
        ``{(kind, eid): (block, row)}``, the elements to read. Default: :func:`element_map` of the
        model.
    kinds : sequence of str
        Element kinds to keep. Default ``('SHELL', 'SH3N')``.

    Returns
    -------
    InitialState
        The state at the current time.
    """
    emap = element_map(solver.model) if emap is None else emap
    st = InitialState()
    for key, (blk, r) in emap.items():
        if key[0] not in kinds:
            continue
        N = blk.N
        s = np.zeros((1, N, 5))
        s[0, :, :3] = blk.sig[r].cpu().numpy()
        tau = blk.tau[r].cpu().numpy()
        s[0, :, 3], s[0, :, 4] = tau[1], tau[0]
        rec = _shell_rec(N, 1)
        rec['sig'] = s
        rec['epsp'] = (blk.sv[r, :, 0].cpu().numpy()[None] if blk.sv.shape[-1] else np.zeros((1, N)))
        H = (blk.hgf[r].cpu().numpy() if hasattr(blk, 'hgf') and not hasattr(blk, 'hgs')
             else np.zeros(3))
        rec['energy'] = np.r_[float(blk.eint[r]), 0., H]
        st.shell[key] = rec
        st.thick[key] = float(blk.thk[r])
    return st


def write_inishe(state, energies=True):
    r"""Text of ``/INISHE/STRS_F`` and ``/INISH3/STRS_F`` blocks of the shells of ``state``

    Parameters
    ----------
    state : InitialState
        Shells with ``sig`` (npg, npt, 5) and ``epsp``.
    energies : bool
        Write the energies of the records (else zeros).

    Returns
    -------
    str
        Cards in the fixed format of input version 2021 and later (``%10d`` / ``%20.13E``).
    """
    f = lambda x: '%20.13E' % x
    out = []
    for kind, kw in (('SHELL', '/INISHE/STRS_F'), ('SH3N', '/INISH3/STRS_F')):
        keys = sorted(k for k in state.shell if k[0] == kind and state.shell[k].get('sig') is not None)
        if not keys:
            continue
        out.append(kw + '\n')
        for k in keys:
            rec = state.shell[k]
            sig = rec['sig']
            npg, npt = sig.shape[:2]
            ep = rec['epsp'] if rec.get('epsp') is not None else np.zeros((npg, npt))
            en = rec['energy'] if (energies and rec.get('energy') is not None) else np.zeros(5)
            out.append('%10d%10d%10d%s\n' % (k[1], npt, npg, f(state.thick.get(k, 0.))))
            out.append(''.join(f(x) for x in en) + '\n')
            for kk in range(npt):
                for ii in range(npg):
                    s = sig[ii, kk]
                    out.append(f(s[0]) + f(s[1]) + f(s[2]) + '\n')
                    out.append(f(s[3]) + f(s[4]) + f(ep[ii, kk]) + '\n')
    return ''.join(out)
