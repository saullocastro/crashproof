r"""
VTK output for ParaView (:mod:`crashproof.explicit.vtk_out`)
============================================================

:func:`write_vtu` writes the current state of a :class:`~crashproof.explicit.solver.CrashSolver` as
a VTK XML unstructured grid (``.vtu``): the deformed nodes with the displacement, velocity and
rotation vectors, and one cell per element of every block (4-node shells as quadrilaterals,
3-node shells and degenerate quadrilaterals as triangles, 8-node solids as hexahedra, 2-node
elements as lines) with the element data: block index, active flag (0 = eroded), thickness,
mean stress over the integration points, largest von Mises stress, largest equivalent plastic
strain, internal energy. :class:`VTKWriter` writes a series during a run with a ParaView
collection file (``.pvd``) that lists the files with their times.

Format: VTK XML file format, ``UnstructuredGrid`` version 1.0, ``byte_order LittleEndian``,
``header_type UInt64``; data arrays ``ascii`` or ``binary`` (base64 of a 64-bit byte count
followed by the raw little-endian values). :func:`read_vtu` reads these files back (both
encodings) without VTK, for checks.
"""
import base64
import os
import xml.etree.ElementTree as ET

import numpy as np
import torch

VTK_LINE, VTK_TRIANGLE, VTK_QUAD, VTK_HEXAHEDRON = 3, 5, 9, 12
#: VTK cells of the blocks with an ``elem_type`` (:mod:`crashproof.explicit.tetpenta`): type and
#: node order (the VTK wedge has its first triangle facing away from the second one)
VTK_SOLIDS = {'tet4': (10, [0, 1, 2, 3]), 'tet10': (24, list(range(10))),
              'wedge6': (13, [0, 2, 1, 3, 5, 4]), 'line3': (21, [0, 2, 1])}
_NP2VTK = {np.dtype('float64'): 'Float64', np.dtype('float32'): 'Float32', np.dtype('int64'): 'Int64',
           np.dtype('int32'): 'Int32', np.dtype('uint8'): 'UInt8'}
_VTK2NP = {v: k for k, v in _NP2VTK.items()}


def _np(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def connectivity(block):
    r"""Nodes of the elements of a block

    Parameters
    ----------
    block : object
        Block of ``model.blocks``.

    Returns
    -------
    (ne, nen) int64 ndarray
        Without rows for the helper blocks that have no elements: gravity, and the cap of the time increment of a deck.
    """
    c = getattr(block, 'c', None)
    c = getattr(block, 'conn', None) if c is None else c
    c = np.zeros((0, 2), np.int64) if c is None else _np(c).astype(np.int64)
    return c[:, :10] if getattr(block, 'elem_type', None) == 'tet10' else c                   # without the internal node of C3D10M


def _plastic_index(material):
    r"""Index of the equivalent plastic strain in the state variables of a material, or None"""
    k = getattr(material, 'plastic_strain_index', None)
    if k is not None:
        return k
    try:
        from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress
        from crashproof.explicit.solid_materials import J2JohnsonCookSolid
    except ImportError:            # pragma: no cover
        return None
    return 0 if isinstance(material, (J2JohnsonCookPlaneStress, J2JohnsonCookSolid)) else None


#: element fields of material state variables: name -> (material attribute of the index,
#: description); present only when a block's material has the index
STATE_FIELDS = (('SDEG', 'damage_index', 'largest stress degradation (ductile damage) over the points'),
                ('TEMP', 'temperature_index', 'largest temperature over the points'))


def state_field_names(blocks):
    r"""Names of :data:`STATE_FIELDS` that some block's material provides

    Parameters
    ----------
    blocks : sequence
        Element blocks.

    Returns
    -------
    list of str
        Names, in the order of :data:`STATE_FIELDS`.
    """
    return [k for k, a, _ in STATE_FIELDS
            if any(getattr(getattr(b, 'material', None), a, None) is not None for b in blocks)]


def _state_fields(blocks):
    r"""Element arrays of :data:`STATE_FIELDS` (largest value over the points, nan for blocks
    without the variable), only for the fields some block provides"""
    out = {}
    for k, a, _ in STATE_FIELDS:
        if k not in state_field_names(blocks):
            continue
        vals = []
        for b in blocks:
            ne = len(connectivity(b))
            i = getattr(getattr(b, 'material', None), a, None)
            sv = getattr(b, 'sv', None)
            if i is not None and isinstance(sv, torch.Tensor) and sv.shape[0] == ne:
                vals.append(_np(sv).reshape(ne, -1, sv.shape[-1])[:, :, i].max(1))
            else:
                vals.append(np.full(ne, np.nan))
        out[k] = np.concatenate(vals) if vals else np.zeros(0)
    return out


#: element fields of the beam and truss blocks (those with ``line_fields()``); present only with such blocks
LINE_FIELDS = (('SF', 'force', 'beam and truss section forces N, V2, V3 in the element axes'),
               ('SM', 'moment', 'beam torque and bending moments about the local 2 and 3 axes, about the line of the nodes'),
               ('LE', 'strain', 'logarithmic axial strain of beams and trusses'),
               ('FAILED', 'ratio', 'failed fraction of the section of beams and trusses (1: removed)'))


def line_field_names(blocks):
    r"""Names of :data:`LINE_FIELDS` if a block is made of beams or trusses, else empty

    Parameters
    ----------
    blocks : list
        Element blocks of the model.

    Returns
    -------
    list of str
        The names.
    """
    return [k for k, _, _ in LINE_FIELDS] if any(hasattr(b, 'line_fields') for b in blocks) else []


def _line_fields(blocks):
    r"""Element arrays of :data:`LINE_FIELDS` (nan for the other blocks)"""
    out = {}
    if line_field_names(blocks):
        f = [b.line_fields() if hasattr(b, 'line_fields') else {} for b in blocks]
        for k, _, _ in LINE_FIELDS:
            n = 3 if k in ('SF', 'SM') else None
            out[k] = np.concatenate([_np(q[k]).astype(float) if k in q else np.full(
                (len(connectivity(b)),) + ((n,) if n else ()), np.nan) for b, q in zip(blocks, f)])
    return out


def _mises(sig):
    r"""von Mises stress of (..., 3) plane stress [11, 22, 12] or (..., 6) [11, 22, 33, 12, 23, 13]"""
    if sig.shape[-1] == 3:
        a, b, c = sig[..., 0], sig[..., 1], sig[..., 2]
        return np.sqrt(np.maximum(a * a + b * b - a * b + 3 * c * c, 0.))
    a, b, c = sig[..., 0], sig[..., 1], sig[..., 2]
    return np.sqrt(np.maximum(0.5 * ((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2)
                              + 3 * (sig[..., 3] ** 2 + sig[..., 4] ** 2 + sig[..., 5] ** 2), 0.))


def mesh_arrays(solver):
    r"""Points, cells and data of the current state

    Parameters
    ----------
    solver : CrashSolver

    Returns
    -------
    dict
        ``points`` (nn, 3) deformed coordinates; ``connectivity``, ``offsets``, ``types``
        (VTK cell arrays); ``point_data`` and ``cell_data`` dictionaries of numpy arrays
        ``(n,)`` or ``(n, k)``.

    Notes
    -----
    Cell data (``nan`` where a block has no such quantity): ``block`` (index in
    ``model.blocks``), ``element`` (index in the block), ``active`` (1, or 0 for an eroded
    element), ``thickness`` (current, shells), ``S`` (mean of the stresses over the integration
    points: 3 components 11, 22, 12 in the element frame for shells, 6 components 11, 22, 33,
    12, 23, 13 for solids; with both kinds in a model, shells fill the first three), ``Mises``
    (largest von Mises stress over the points), ``PEEQ`` (largest equivalent plastic strain, J2
    materials, beams and trusses), ``EINT`` (internal energy of the element); with beams or trusses in
    the model also :data:`LINE_FIELDS`. Point data: ``U`` displacement,
    ``V`` half-step velocity, ``ROT`` rotation vector (sum of `\omega \Delta t`), ``mass``.
    """
    s = solver
    X = _np(s.X0 + s.u)
    conn, offs, types = [], [], []
    off = 0
    for ib, b in enumerate(s.model.blocks):
        c = connectivity(b)
        ne, nen = c.shape
        et = getattr(b, 'elem_type', None)
        if et in VTK_SOLIDS:
            t, order = VTK_SOLIDS[et]
            conn.extend(list(c[:, order]))
            offs.extend(list(off + nen * np.arange(1, ne + 1)))
            off += nen * ne
            types.extend([t] * ne)
        elif nen == 4:
            tri = c[:, 2] == c[:, 3]
            for e in range(ne):
                cc = c[e, :3] if tri[e] else c[e]
                conn.append(cc)
                off += len(cc)
                offs.append(off)
                types.append(VTK_TRIANGLE if tri[e] else VTK_QUAD)
        else:
            t = {2: VTK_LINE, 3: VTK_TRIANGLE, 8: VTK_HEXAHEDRON}.get(nen)
            if t is None:
                raise NotImplementedError('VTK cells of %d-node elements' % nen)
            conn.extend(list(c))
            offs.extend(list(off + nen * np.arange(1, ne + 1)))
            off += nen * ne
            types.extend([t] * ne)
    point_data = {'U': _np(s.u), 'V': _np(s.v), 'ROT': _np(s.th), 'mass': _np(s.mass)}
    return dict(points=X, connectivity=np.concatenate(conn).astype(np.int64) if conn else np.zeros(0, np.int64),
                offsets=np.asarray(offs, np.int64), types=np.asarray(types, np.uint8),
                point_data=point_data, cell_data=cell_data(s))


def cell_data(solver):
    r"""Element data of the current state (the ``cell_data`` of :func:`mesh_arrays`), one row per
    element of every block in the order of ``model.blocks``

    Parameters
    ----------
    solver : CrashSolver
        The solver.

    Returns
    -------
    dict
        Arrays by name with one row per element; ``nan`` where a block has no such quantity.
    """
    s = solver
    cd = {k: [] for k in ('block', 'element', 'active', 'thickness', 'Mises', 'PEEQ', 'EINT')}
    S6 = []
    for ib, b in enumerate(s.model.blocks):
        ne = len(connectivity(b))
        nanv = np.full(ne, np.nan)
        cd['block'].append(np.full(ne, ib, np.int64))
        cd['element'].append(np.arange(ne, dtype=np.int64))
        cd['active'].append(_np(b.active).astype(np.int64) if ne and hasattr(b, 'active') else np.ones(ne, np.int64))
        cd['thickness'].append(_np(b.thk).astype(float).reshape(ne) if hasattr(b, 'thk') else nanv)
        sig = _np(b.sig) if isinstance(getattr(b, 'sig', None), torch.Tensor) else None
        s6 = np.full((ne, 6), np.nan)
        if sig is not None and sig.shape[0] == ne and sig.shape[-1] in (3, 6):
            sg = sig.reshape(ne, -1, sig.shape[-1])
            s6[:, :sg.shape[-1]] = sg.mean(1)
            cd['Mises'].append(_mises(sg).max(1))
        else:
            cd['Mises'].append(_np(b.mises()).astype(float) if hasattr(b, 'mises') else nanv)
        S6.append(s6)
        k = _plastic_index(getattr(b, 'material', None))
        sv = getattr(b, 'sv', None)
        if k is not None and isinstance(sv, torch.Tensor) and sv.shape[0] == ne and sv.shape[-1] > k:
            cd['PEEQ'].append(_np(sv).reshape(ne, -1, sv.shape[-1])[:, :, k].max(1))
        elif hasattr(b, 'peeq'):
            cd['PEEQ'].append(_np(b.peeq()).astype(float))
        else:
            cd['PEEQ'].append(nanv)
        cd['EINT'].append(_np(b.eint).astype(float) if ne and hasattr(b, 'eint') else nanv)
    out = {k: np.concatenate(v) if v else np.zeros(0) for k, v in cd.items()}
    out.update(_state_fields(s.model.blocks))
    out.update(_line_fields(s.model.blocks))
    S6 = np.concatenate(S6) if S6 else np.zeros((0, 6))
    out['S'] = S6 if np.isfinite(S6[:, 3:]).any() else S6[:, :3]
    return out


def _data_array(parent, name, a, encoding):
    a = np.ascontiguousarray(a)
    if a.dtype == np.bool_:
        a = a.astype(np.uint8)
    if a.dtype not in _NP2VTK:
        a = a.astype(np.float64)
    el = ET.SubElement(parent, 'DataArray', type=_NP2VTK[a.dtype], Name=name,
                       NumberOfComponents=str(1 if a.ndim == 1 else a.shape[1]),
                       format='ascii' if encoding == 'ascii' else 'binary')
    flat = a.reshape(-1)
    if encoding == 'ascii':
        el.text = ' '.join(repr(float(x)) if a.dtype.kind == 'f' else str(int(x)) for x in flat)
    else:
        raw = flat.astype(a.dtype.newbyteorder('<')).tobytes()
        el.text = base64.b64encode(np.uint64(len(raw)).tobytes() + raw).decode('ascii')
    return el


def write_vtu(solver, path, encoding='binary', extra_point_data=None, extra_cell_data=None):
    r"""Write the current state as a VTK XML unstructured grid

    Parameters
    ----------
    solver : CrashSolver
    path : str
        File name (``.vtu``).
    encoding : {'binary', 'ascii'}
        Data arrays inline as base64 (default, smaller) or text.
    extra_point_data, extra_cell_data : dict, optional
        Further arrays ``{name: (nn,) or (nn, k)}`` / ``{name: (ncells,) or (ncells, k)}``.

    Returns
    -------
    str
        ``path``.
    """
    m = mesh_arrays(solver)
    root = ET.Element('VTKFile', type='UnstructuredGrid', version='1.0', byte_order='LittleEndian',
                      header_type='UInt64')
    ug = ET.SubElement(root, 'UnstructuredGrid')
    fd = ET.SubElement(ug, 'FieldData')
    _data_array(fd, 'TIME', np.array([float(solver.t)]), encoding)
    _data_array(fd, 'CYCLE', np.array([int(solver.inc)], np.int64), encoding)
    pc = ET.SubElement(ug, 'Piece', NumberOfPoints=str(len(m['points'])), NumberOfCells=str(len(m['types'])))
    pd = ET.SubElement(pc, 'PointData', Vectors='U')
    for k, v in list(m['point_data'].items()) + list((extra_point_data or {}).items()):
        _data_array(pd, k, _np(v), encoding)
    cdl = ET.SubElement(pc, 'CellData')
    for k, v in list(m['cell_data'].items()) + list((extra_cell_data or {}).items()):
        _data_array(cdl, k, _np(v), encoding)
    pts = ET.SubElement(pc, 'Points')
    _data_array(pts, 'Points', m['points'], encoding)
    cells = ET.SubElement(pc, 'Cells')
    _data_array(cells, 'connectivity', m['connectivity'], encoding)
    _data_array(cells, 'offsets', m['offsets'], encoding)
    _data_array(cells, 'types', m['types'], encoding)
    ET.ElementTree(root).write(path, xml_declaration=True, encoding='utf-8')
    return path


def write_pvd(path, entries):
    r"""Write a ParaView collection file

    Parameters
    ----------
    path : str
        File name (``.pvd``).
    entries : list of (float, str)
        Time and file name (relative to the directory of ``path``) of each step.
    """
    root = ET.Element('VTKFile', type='Collection', version='0.1', byte_order='LittleEndian')
    col = ET.SubElement(root, 'Collection')
    for t, f in entries:
        ET.SubElement(col, 'DataSet', timestep=repr(float(t)), group='', part='0', file=f)
    ET.ElementTree(root).write(path, xml_declaration=True, encoding='utf-8')


def _decode(el):
    typ = _VTK2NP[el.get('type')].newbyteorder('<')
    nc = int(el.get('NumberOfComponents', '1'))
    txt = (el.text or '').strip()
    if el.get('format') == 'ascii':
        a = np.array(txt.split(), dtype=float).astype(typ) if txt else np.zeros(0, typ)
    else:
        raw = base64.b64decode(txt)
        n = int(np.frombuffer(raw[:8], '<u8')[0])
        a = np.frombuffer(raw[8:8 + n], typ).copy()
    return a.reshape(-1, nc) if nc > 1 else a


def read_vtu(path):
    r"""Read a ``.vtu`` written by :func:`write_vtu` (or any file with inline arrays)

    Parameters
    ----------
    path : str
        Name of the file.

    Returns
    -------
    dict
        ``points``, ``connectivity``, ``offsets``, ``types``, ``point_data``, ``cell_data``,
        ``field_data``.

    Raises
    ------
    ValueError
        The file is not an unstructured grid with ``UInt64`` headers.
    """
    root = ET.parse(path).getroot()
    if root.get('type') != 'UnstructuredGrid' or root.get('header_type', 'UInt32') != 'UInt64':
        raise ValueError('not a UInt64-header unstructured grid: %s' % path)
    ug = root.find('UnstructuredGrid')
    pc = ug.find('Piece')
    fd = ug.find('FieldData')
    out = {'field_data': {e.get('Name'): _decode(e) for e in (list(fd) if fd is not None else [])}}
    out['points'] = _decode(pc.find('Points').find('DataArray'))
    for e in pc.find('Cells'):
        out[e.get('Name')] = _decode(e)
    out['point_data'] = {e.get('Name'): _decode(e) for e in pc.find('PointData')}
    out['cell_data'] = {e.get('Name'): _decode(e) for e in pc.find('CellData')}
    if len(out['points']) != int(pc.get('NumberOfPoints')) or len(out['types']) != int(pc.get('NumberOfCells')):
        raise ValueError('inconsistent counts in %s' % path)
    return out


def read_pvd(path):
    r"""List ``(time, absolute file name)`` of a ``.pvd`` collection

    Parameters
    ----------
    path : str
        Name of the file.

    Returns
    -------
    list of (float, str)
        Time and absolute file name of each entry.
    """
    root = ET.parse(path).getroot()
    d = os.path.dirname(os.path.abspath(path))
    return [(float(e.get('timestep')), os.path.join(d, e.get('file'))) for e in root.find('Collection')]


class VTKWriter:
    r"""Write a ``.vtu`` series and its ``.pvd`` during a run (monitor for
    :class:`~crashproof.explicit.sensors.Controls`)

    Parameters
    ----------
    directory : str
        Output directory (created).
    name : str
        Base name: files ``name_000000.vtu`` and ``name.pvd``.
    dt : float, optional
        Interval in time (the first increment at or after each multiple, as OpenRadioss
        ``/ANIM/DT``).
    every : int, optional
        Interval in increments.
    encoding : {'binary', 'ascii'}

    Attributes
    ----------
    entries : list of (float, str)
        Written files with their times (the ``.pvd`` is rewritten after each file).

    Notes
    -----
    The state at the first call (normally time 0) is written as the first file.
    """

    def __init__(self, directory, name='fex', dt=None, every=None, encoding='binary'):
        self.directory, self.name, self.dt, self.every, self.encoding = directory, name, dt, every, encoding
        os.makedirs(directory, exist_ok=True)
        self.entries = []
        self._next = 0.

    def write(self, s):
        r"""Write the current state now

        Parameters
        ----------
        s : CrashSolver
            The solver.

        Returns
        -------
        str
            Name of the ``.vtu`` file, relative to ``directory``.
        """
        f = '%s_%06d.vtu' % (self.name, len(self.entries))
        write_vtu(s, os.path.join(self.directory, f), self.encoding)
        self.entries.append((float(s.t), f))
        write_pvd(os.path.join(self.directory, self.name + '.pvd'), self.entries)
        return f

    def after_step(self, s):
        r"""Write the state when the interval in increments or in time has passed (monitor interface)

        The first call always writes, and a time already written is not repeated.

        Parameters
        ----------
        s : CrashSolver
            The solver, at the end of an increment.
        """
        due = not self.entries
        if self.every and s.inc % self.every == 0:
            due = True
        if self.dt and s.t >= self._next * (1 - 1e-12):
            due = True
        if self.dt:
            while self._next <= s.t * (1 + 1e-12):
                self._next += self.dt
        if due and not (self.entries and self.entries[-1][0] == float(s.t)):
            self.write(s)
