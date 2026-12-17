# Reader adapted from structfea/abaqus_inp.py (branch explicit-solid, commit 7b51d9f): the
# deck reader only (AbaqusDeck); the model builders of structfea are not included.
r"""
=====================================================================
Reader of Abaqus/Explicit input decks (:mod:`crashproof.deck`)
=====================================================================

.. currentmodule:: crashproof.deck

:class:`AbaqusDeck` reads the subset of the Abaqus keyword language used by
part/assembly decks of solid models, as written by Abaqus/CAE, into numpy
arrays and dictionaries. :func:`crashproof.build.model_from_deck` builds the
solver model from it.

Keywords read: ``*Part``/``*End Part``, ``*Instance`` (without
transformation), ``*Assembly``, ``*Node``, ``*Element`` (``C3D8``; also
``C3D8R``, read as ``C3D8``: the solver always integrates with 2x2x2
points), ``*Nset``/``*Elset`` (lists and ``generate``, ``instance=``),
``*Surface, type=ELEMENT`` (faces ``S1``-``S6``), ``*Orientation``
(rectangular, ``definition=COORDINATES``, with the additional rotation
line), ``*Solid Section``, ``*Coupling``/``*Kinematic``, ``*Material``,
``*Density``, ``*Elastic`` (isotropic and ``ENGINEERING CONSTANTS``),
``*Plastic``, ``*User Material``, ``*Depvar`` (``delete=``),
``*Amplitude`` (``SMOOTH STEP`` and tabular), ``*Boundary`` (in the model
data and in the step, with ``amplitude=``, also ``ENCASTRE``/``PINNED``),
``*Step``, ``*Dynamic, Explicit``, ``*Fixed Mass Scaling`` and
``*Bulk Viscosity``. Other keywords are listed in ``AbaqusDeck.ignored``.
Flat decks (without ``*Part``/``*Instance``), other element types,
instance transformations, part-level surfaces, assembly-level elements and
orientations, surfaces given by element labels, other boundary types and
other procedures than ``*Dynamic, Explicit`` raise ``NotImplementedError``.

"""
import re
from collections import OrderedDict

import numpy as np


# C3D8 faces S1..S6, zero-based local nodes
C3D8_FACES = {'S1': [0, 1, 2, 3], 'S2': [4, 7, 6, 5], 'S3': [0, 4, 5, 1],
              'S4': [1, 5, 6, 2], 'S5': [2, 6, 7, 3], 'S6': [3, 7, 4, 0]}


def _params(line):
    r"""Keyword (upper case) and parameters (upper-case keys) of a keyword line

    Parameters without ``=`` get the value ``True``.
    """
    parts = [p.strip() for p in line.split(',')]
    kw = parts[0].lstrip('*').strip().upper()
    par = {}
    for p in parts[1:]:
        if not p:
            continue
        if '=' in p:
            k, v = p.split('=', 1)
            par[k.strip().upper()] = v.strip()
        else:
            par[p.strip().upper()] = True
    return kw, par


def _blocks(path):
    r"""Keyword blocks of a deck

    Comment lines (``**``) and empty lines are skipped.

    Parameters
    ----------
    path : str
        Path of the deck.

    Yields
    ------
    keyword : str
        Upper-case keyword without the ``*``.
    parameters : dict
        As :func:`_params`.
    data : list of str
        Data lines of the keyword, stripped.

    """
    kw = None
    par = None
    data = []
    with open(path, 'r') as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith('**'):
                continue
            if line.startswith('*'):
                if kw is not None:
                    yield kw, par, data
                kw, par = _params(line)
                data = []
            else:
                data.append(line)
    if kw is not None:
        yield kw, par, data


def _fields(data):
    r"""Non-empty comma-separated fields of data lines, as strings"""
    out = []
    for line in data:
        out.extend([v.strip() for v in line.split(',') if v.strip() != ''])
    return out


class AbaqusDeck(object):
    r"""Contents of an Abaqus input deck

    Parameters
    ----------
    path : str
        Path of the ``.inp`` file.

    Raises
    ------
    NotImplementedError
        For keywords or options outside the subset of :mod:`crashproof.deck`.

    Attributes
    ----------
    nodes : (nn, 3) array
        Coordinates of all nodes (parts expanded per instance, then the
        assembly nodes), in the order of reading.
    node_key : dict
        ``(scope, label) -> index`` in ``nodes``; ``scope`` is the instance
        name for part nodes and ``''`` for assembly nodes.
    elements : (ne, 8) array
        Zero-based connectivity (indices in ``nodes``).
    elem_key : dict
        ``(instance, label) -> element index``.
    nsets, elsets : dict
        Upper-case names (``INST.NAME`` for the sets of a part seen through
        an instance, plain names for assembly sets) -> index arrays.
    surfaces : dict
        Name -> list of ``(element index, face)``.
    orientations : dict
        Name -> ``3 x 3`` array (columns = local axes).
    sections : list of dict
        ``elset``, ``material``, ``orientation`` (instance-expanded).
    materials : dict
        Name -> dict of the material options read.
    couplings : list of dict
        ``ref`` (node set name), ``surface``, ``dofs`` (one-based).
    amplitudes : dict
        Name -> ``(definition, data array)``.
    boundaries : list of dict
        ``set``, ``dof1``, ``dof2``, ``value``, ``amplitude``, ``step``.
    step : dict
        ``time``, ``nlgeom``, ``mass_scaling`` (``dt``, ``type``),
        ``bulk_viscosity`` (default ``(0.06, 1.2)``).
    ignored : list of str
        Keywords not read.

    Notes
    -----
    ``*Orientation, definition=COORDINATES`` with the points `\boldsymbol{a}`
    (on the local 1 axis), `\boldsymbol{b}` (in the local 1-2 plane) and
    `\boldsymbol{c}` (origin, default 0) gives `\boldsymbol{e}_1 =
    (\boldsymbol{a} - \boldsymbol{c})/|\cdot|`, `\boldsymbol{e}_3 =
    \boldsymbol{e}_1 \times (\boldsymbol{b} - \boldsymbol{c})/|\cdot|`,
    `\boldsymbol{e}_2 = \boldsymbol{e}_3 \times \boldsymbol{e}_1`; the
    optional second line rotates the two other axes about the local axis
    given, by the angle given in degrees.

    """
    def __init__(self, path):
        self.path = path
        self.ignored = []
        self._read(path)

    def _read(self, path):
        parts = OrderedDict()           # part name -> dict
        part = None
        in_assembly = False
        in_step = False
        instances = OrderedDict()       # name -> part name
        asm_nodes = OrderedDict()
        asm_nsets = OrderedDict()
        asm_elsets = OrderedDict()
        asm_surf = OrderedDict()
        couplings = []
        materials = OrderedDict()
        mat = None
        amplitudes = OrderedDict()
        boundaries = []
        step = dict(time=None, nlgeom=False, mass_scaling=None,
                    bulk_viscosity=(0.06, 1.2))
        last_coupling = None
        last_elem_part_lines = None
        for kw, par, data in _blocks(path):
            if kw == 'PART':
                part = dict(nodes=OrderedDict(), elements=OrderedDict(),
                            etype={}, nsets=OrderedDict(),
                            elsets=OrderedDict(), sections=[],
                            orientations=OrderedDict())
                parts[par['NAME']] = part
            elif kw == 'END PART':
                part = None
            elif kw == 'ASSEMBLY':
                in_assembly = True
            elif kw == 'END ASSEMBLY':
                in_assembly = False
            elif kw == 'INSTANCE':
                if data:
                    raise NotImplementedError('instance transformations')
                instances[par['NAME']] = par['PART']
            elif kw == 'END INSTANCE':
                pass
            elif kw == 'NODE':
                tgt = part['nodes'] if part is not None else asm_nodes
                for line in data:
                    v = [s for s in line.split(',') if s.strip() != '']
                    xyz = [float(s) for s in v[1:4]] + [0.]*(4 - len(v))
                    tgt[int(v[0])] = xyz[:3]
                if 'NSET' in par:
                    names = [int(line.split(',')[0]) for line in data]
                    if part is not None:
                        part['nsets'][par['NSET'].upper()] = names
                    else:
                        asm_nsets[par['NSET'].upper()] = [('', n) for n in names]
            elif kw == 'ELEMENT':
                etype = par['TYPE'].upper()
                if etype not in ('C3D8', 'C3D8R'):
                    raise NotImplementedError('element type %s' % etype)
                vals = [int(v) for v in _fields(data)]
                tgt = part if part is not None else None
                if tgt is None:
                    raise NotImplementedError('assembly-level elements')
                for k in range(0, len(vals), 9):
                    tgt['elements'][vals[k]] = vals[k+1:k+9]
                    tgt['etype'][vals[k]] = etype
                if 'ELSET' in par:
                    tgt['elsets'][par['ELSET'].upper()] = vals[0::9]
            elif kw in ('NSET', 'ELSET'):
                name = par[kw].upper()
                if 'GENERATE' in par:
                    labels = []
                    for line in data:
                        a, b, *c = [int(v) for v in line.split(',') if v.strip()]
                        labels.extend(range(a, b + 1, c[0] if c else 1))
                    labels = [('#', l) for l in labels]
                else:
                    labels = []
                    for v in _fields(data):
                        labels.append(('#', int(v)) if re.match(r'^-?\d+$', v)
                                      else ('@', v.upper()))
                if part is not None:
                    d = part['nsets'] if kw == 'NSET' else part['elsets']
                    out = []
                    for t, l in labels:
                        out.extend([l] if t == '#' else d[l])
                    d[name] = out
                else:
                    inst = par.get('INSTANCE', '')
                    d = asm_nsets if kw == 'NSET' else asm_elsets
                    out = []
                    for t, l in labels:
                        if t == '#':
                            out.append((inst, l))
                        else:
                            out.extend(d[l])
                    d[name] = out
            elif kw == 'SURFACE':
                if par.get('TYPE', 'ELEMENT').upper() != 'ELEMENT':
                    raise NotImplementedError('surface type %s' % par['TYPE'])
                faces = []
                for line in data:
                    a, f = [s.strip() for s in line.split(',')[:2]]
                    faces.append((a.upper(), f.upper()))
                if part is not None:
                    raise NotImplementedError('part-level surfaces')
                asm_surf[par['NAME'].upper()] = faces
            elif kw == 'ORIENTATION':
                if par.get('DEFINITION', 'COORDINATES').upper() != 'COORDINATES' \
                        or par.get('SYSTEM', 'RECTANGULAR').upper() != 'RECTANGULAR':
                    raise NotImplementedError('orientation %s' % par)
                v = [float(s) for s in _fields(data[:1])]
                a = np.array(v[0:3])
                b = np.array(v[3:6])
                c = np.array(v[6:9]) if len(v) >= 9 else np.zeros(3)
                e1 = a - c
                e1 /= np.linalg.norm(e1)
                e3 = np.cross(e1, b - c)
                e3 /= np.linalg.norm(e3)
                e2 = np.cross(e3, e1)
                Qo = np.column_stack([e1, e2, e3])
                if len(data) > 1:
                    ax, ang = _fields(data[1:2])[:2]
                    ax = int(ax)
                    ang = np.deg2rad(float(ang))
                    if ang != 0.:
                        i, j = [k for k in range(3) if k != ax - 1]
                        c_, s_ = np.cos(ang), np.sin(ang)
                        qi, qj = Qo[:, i].copy(), Qo[:, j].copy()
                        Qo[:, i] = c_*qi + s_*qj
                        Qo[:, j] = -s_*qi + c_*qj
                tgt = part['orientations'] if part is not None else None
                if tgt is None:
                    raise NotImplementedError('assembly-level orientations')
                tgt[par['NAME'].upper()] = Qo
            elif kw == 'SOLID SECTION':
                part['sections'].append(dict(
                    elset=par['ELSET'].upper(),
                    material=par['MATERIAL'].upper(),
                    orientation=par.get('ORIENTATION', '').upper() or None))
            elif kw == 'COUPLING':
                last_coupling = dict(name=par.get('CONSTRAINT NAME', ''),
                                     ref=par['REF NODE'].upper(),
                                     surface=par['SURFACE'].upper(),
                                     dofs=None)
                couplings.append(last_coupling)
            elif kw == 'KINEMATIC':
                dofs = []
                for line in data:
                    v = [int(s) for s in line.split(',') if s.strip()]
                    dofs.extend(range(v[0], (v[1] if len(v) > 1 else v[0]) + 1))
                last_coupling['dofs'] = dofs if dofs else [1, 2, 3, 4, 5, 6]
            elif kw == 'MATERIAL':
                mat = dict(name=par['NAME'].upper())
                materials[mat['name']] = mat
            elif kw == 'DENSITY':
                mat['density'] = float(_fields(data)[0])
            elif kw == 'ELASTIC':
                typ = par.get('TYPE', 'ISOTROPIC').upper()
                mat['elastic'] = (typ, [float(v) for v in _fields(data)])
            elif kw == 'PLASTIC':
                v = [float(s) for s in _fields(data)]
                mat['plastic'] = np.array(v).reshape(-1, 2)
            elif kw == 'USER MATERIAL':
                mat['user'] = [float(v) for v in _fields(data)]
            elif kw == 'DEPVAR':
                mat['depvar'] = int(_fields(data)[0])
                mat['delete'] = int(par.get('DELETE', 0))
            elif kw == 'AMPLITUDE':
                v = [float(s) for s in _fields(data)]
                amplitudes[par['NAME'].upper()] = (
                    par.get('DEFINITION', 'TABULAR').upper(),
                    np.array(v).reshape(-1, 2))
            elif kw == 'BOUNDARY':
                for line in data:
                    v = [s.strip() for s in line.split(',')]
                    while v and v[-1] == '':
                        v.pop()
                    name = v[0].upper()
                    if len(v) > 1 and not re.match(r'^\d+$', v[1]):
                        typ = v[1].upper()
                        if typ == 'ENCASTRE':
                            rng = (1, 6)
                        elif typ == 'PINNED':
                            rng = (1, 3)
                        else:
                            raise NotImplementedError('boundary %s' % typ)
                        boundaries.append(dict(set=name, dof1=rng[0],
                                               dof2=rng[1], value=0.,
                                               amplitude=None, step=in_step))
                        continue
                    d1 = int(v[1])
                    d2 = int(v[2]) if len(v) > 2 and v[2] else d1
                    val = float(v[3]) if len(v) > 3 else 0.
                    boundaries.append(dict(
                        set=name, dof1=d1, dof2=d2, value=val,
                        amplitude=par.get('AMPLITUDE', '').upper() or None,
                        step=in_step))
            elif kw == 'STEP':
                in_step = True
                step['nlgeom'] = str(par.get('NLGEOM', 'NO')).upper() == 'YES'
            elif kw == 'END STEP':
                in_step = False
            elif kw == 'DYNAMIC':
                if 'EXPLICIT' not in par:
                    raise NotImplementedError('only *Dynamic, Explicit')
                v = [s.strip() for s in data[0].split(',')]
                step['time'] = float(v[1])
            elif kw == 'FIXED MASS SCALING':
                step['mass_scaling'] = dict(
                    dt=float(par['DT']) if 'DT' in par else None,
                    factor=float(par['FACTOR']) if 'FACTOR' in par else None,
                    type=str(par.get('TYPE', 'BELOW MIN')).upper())
            elif kw == 'BULK VISCOSITY':
                v = [float(s) for s in _fields(data)]
                step['bulk_viscosity'] = (v[0], v[1] if len(v) > 1 else 1.2)
            else:
                self.ignored.append(kw)

        # ---- expand the parts per instance ---------------------------
        if not instances:
            # flat deck: a single implicit part
            raise NotImplementedError('decks without *Part/*Instance')
        coords = []
        node_key = {}
        elems = []
        elem_key = {}
        etypes = []
        nsets = {}
        elsets = {}
        sections = []
        orient = {}
        for inst, pname in instances.items():
            p = parts[pname]
            for lab, xyz in p['nodes'].items():
                node_key[(inst, lab)] = len(coords)
                coords.append(xyz)
            for lab, c in p['elements'].items():
                elem_key[(inst, lab)] = len(elems)
                elems.append([node_key[(inst, n)] for n in c])
                etypes.append(p['etype'][lab])
            for name, labs in p['nsets'].items():
                nsets[inst.upper() + '.' + name] = np.array(
                    [node_key[(inst, l)] for l in labs], dtype=int)
            for name, labs in p['elsets'].items():
                elsets[inst.upper() + '.' + name] = np.array(
                    [elem_key[(inst, l)] for l in labs], dtype=int)
            for name, Qo in p['orientations'].items():
                orient[inst.upper() + '.' + name] = Qo
            for sec in p['sections']:
                sections.append(dict(
                    elset=inst.upper() + '.' + sec['elset'],
                    material=sec['material'],
                    orientation=(inst.upper() + '.' + sec['orientation'])
                    if sec['orientation'] else None))
        n_part_nodes = len(coords)
        for lab, xyz in asm_nodes.items():
            node_key[('', lab)] = len(coords)
            coords.append(xyz)
        inst_upper = {k.upper(): k for k in instances}
        for name, labs in asm_nsets.items():
            nsets[name] = np.array([node_key[(inst_upper.get(i.upper(), i), l)]
                                    for i, l in labs], dtype=int)
        for name, labs in asm_elsets.items():
            elsets[name] = np.array([elem_key[(inst_upper[i.upper()], l)]
                                     for i, l in labs], dtype=int)
        surfaces = {}
        for name, faces in asm_surf.items():
            out = []
            for a, f in faces:
                if re.match(r'^\d+$', a):
                    raise NotImplementedError('surface by element label')
                for e in elsets[a]:
                    out.append((e, f))
            surfaces[name] = out

        self.nodes = np.array(coords, dtype=float)
        self.n_part_nodes = n_part_nodes
        self.node_key = node_key
        self.elements = np.array(elems, dtype=int)
        self.etypes = etypes
        self.elem_key = elem_key
        self.nsets = nsets
        self.elsets = elsets
        self.surfaces = surfaces
        self.orientations = orient
        self.sections = sections
        self.materials = materials
        self.couplings = couplings
        self.amplitudes = amplitudes
        self.boundaries = boundaries
        self.step = step
        self.instances = instances

    def surface_nodes(self, name):
        r"""Node indices of a surface

        Parameters
        ----------
        name : str
            Surface name (case-insensitive).

        Returns
        -------
        (k,) ndarray of int
            Sorted unique indices in ``nodes`` of the nodes of its faces.

        """
        out = set()
        for e, f in self.surfaces[name.upper()]:
            out.update(self.elements[e, C3D8_FACES[f]].tolist())
        return np.array(sorted(out), dtype=int)

    def set_nodes(self, name):
        r"""Node indices of a node set

        Parameters
        ----------
        name : str
            Node set name (case-insensitive).

        Returns
        -------
        ndarray of int
            Indices in ``nodes``.

        Raises
        ------
        KeyError
            If there is no such node set.

        """
        name = name.upper()
        if name in self.nsets:
            return self.nsets[name]
        raise KeyError(name)
