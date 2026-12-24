r"""
Added nodal masses and node groups of OpenRadioss decks (:mod:`crashproof.explicit.admas`)
==========================================================================================

:func:`admas_to_added_mass` turns the ``/ADMAS`` blocks of a deck read by
:func:`crashproof.radioss.read_starter` into the nodal array
:attr:`crashproof.explicit.model.CrashModel.added_mass`. :func:`grnod_indices` resolves a
``/GRNOD`` node group into zero-based node indices; :func:`unknown_blocks` returns the blocks
of a keyword that the reader keeps as text (``/ADMAS``, ``/RWALL``).
"""
import numpy as np

from crashproof.radioss import _card, _layout

_ADMAS_GROUP = _layout('%20lg%10d', 'Mass set_ID')
_ADMAS_PARTGROUP = _layout('%20lg%10d%10d', 'Mass set_ID IFLAG')
_ADMAS_NODE = _layout('%20lg%10d', 'Mass node_ID')
_ADMAS_PART = _layout('%20lg%10d%10d', 'Mass part_ID IFLAG')


def unknown_blocks(deck, keyword):
    r"""Blocks of a keyword kept as text by the deck reader

    Parameters
    ----------
    deck : crashproof.radioss.RadiossDeck
        Deck read by :func:`crashproof.radioss.read_starter`.
    keyword : str
        Leading part of the keyword path, upper case, e.g. ``'/ADMAS'`` or ``'/RWALL/PLANE'``.

    Returns
    -------
    list of (list of str, list of str)
        ``(parts, lines)`` per block: the header split at ``/`` without the leading empty
        field (``['RWALL', 'PLANE', '1']``) and the data lines (comments removed; the first
        line is the title for the keywords that have one).
    """
    out = []
    key = keyword.strip('/').upper().split('/')
    for u in deck.unknown:
        parts = [p.strip() for p in u['keyword'].strip()[1:].split('/')]
        if [p.upper() for p in parts[:len(key)]] == key:
            out.append((parts, u['lines']))
    return out


def _line_nodes(deck, pids):
    r"""Node identifiers of the ``/BEAM``, ``/TRUSS`` and ``/SPRING`` elements of the parts ``pids``"""
    out = []
    for key in ('/BEAM', '/TRUSS', '/SPRING'):
        for parts, lines in unknown_blocks(deck, key):
            if parts[0].upper() == key[1:] and len(parts) > 1 and parts[1].isdigit() and int(parts[1]) in pids:
                out += [int(ln[k:k + 10]) for ln in lines if ln.strip() for k in (10, 20)]
    return np.array(out, dtype=np.int64)


def grnod_indices(deck, gid, _depth=0):
    r"""Zero-based node indices of a ``/GRNOD`` node group

    Parameters
    ----------
    deck : crashproof.radioss.RadiossDeck
        Deck read by :func:`crashproof.radioss.read_starter`.
    gid : int
        Group identifier; 0 gives an empty group.

    Returns
    -------
    (n,) int64 numpy array
        Sorted unique indices into ``deck.xyz``.

    Raises
    ------
    KeyError
        If the group is not in the deck.
    NotImplementedError
        For group types other than ``NODE``, ``GENE``, ``GEN_INCR``, ``PART``, ``GRNOD``,
        ``GRSHEL`` and ``GRSH3N``.

    Notes
    -----
    ``NODE``: node identifiers; a negative identifier removes that node. ``GENE``: ranges
    ``first last``; ``GEN_INCR``: ranges ``first last increment``; ranges keep only the
    identifiers that exist in the deck. ``PART``: the nodes of the shells, 3-node shells,
    bricks, beams, trusses and springs of the listed parts. ``GRNOD``: union of other node groups, minus the groups given
    with a negative identifier. ``GRSHEL``,
    ``GRSH3N``: the nodes of the elements of shell groups (:func:`shell_group_rows`).
    """
    if not gid:
        return np.zeros(0, dtype=np.int64)
    if _depth > 20:
        raise RecursionError('/GRNOD nesting too deep')
    g = deck.groups.get('GRNOD', {})[gid]
    typ = g['type'].upper()
    if typ in ('GENE', 'GEN_INCR'):
        ids = []
        for r in g['ranges']:
            step = r[2] if len(r) > 2 and r[2] else 1
            ids.append(np.arange(r[0], r[1] + 1, step))
        ids = np.concatenate(ids) if ids else np.zeros(0, dtype=np.int64)
        ids = ids[np.isin(ids, deck.node_id)]
        return np.unique(deck.node_index(ids))
    if typ == 'NODE':
        ids = np.asarray(g['ids'], dtype=np.int64)
        keep = set(ids[ids > 0].tolist()) - set((-ids[ids < 0]).tolist())
        return np.unique(deck.node_index(np.array(sorted(keep), dtype=np.int64)))
    if typ == 'PART':
        pids = np.asarray(g['ids'], dtype=np.int64)
        nodes = [e['nodes'][np.isin(e['part'], pids)].ravel()
                 for e in (deck.shell, deck.sh3n, deck.brick) if e] + [_line_nodes(deck, pids)]
        ids = np.unique(np.concatenate(nodes)) if nodes else np.zeros(0, dtype=np.int64)
        return np.unique(deck.node_index(ids))
    if typ == 'GRNOD':
        # a negative identifier removes the nodes of that group
        sub = [grnod_indices(deck, int(k), _depth + 1) for k in g['ids'] if k > 0]
        out = np.unique(np.concatenate(sub)) if sub else np.zeros(0, dtype=np.int64)
        rem = [grnod_indices(deck, int(-k), _depth + 1) for k in g['ids'] if k < 0]
        if rem:
            out = np.setdiff1d(out, np.concatenate(rem))
        return out
    if typ in ('GRSHEL', 'GRSH3N'):
        elems = deck.shell if typ == 'GRSHEL' else deck.sh3n
        rows = np.unique(np.concatenate(
            [shell_group_rows(deck, typ, int(k)) for k in g['ids'] if k > 0] + [np.zeros(0, int)]))
        if not len(rows):
            return np.zeros(0, dtype=np.int64)
        return np.unique(deck.node_index(np.unique(elems['nodes'][rows].ravel())))
    raise NotImplementedError('/GRNOD/%s' % g['type'])


def shell_group_rows(deck, kind, gid, _depth=0):
    r"""Rows (into ``deck.shell`` or ``deck.sh3n``) of the elements of a shell group

    Parameters
    ----------
    deck : crashproof.radioss.RadiossDeck
    kind : str
        ``'GRSHEL'`` (4-node shells) or ``'GRSH3N'`` (3-node shells).
    gid : int
        Group identifier.

    Returns
    -------
    (n,) int64 numpy array
        Sorted unique rows.

    Raises
    ------
    NotImplementedError
        For group types other than ``SHEL``/``SH3N`` (element identifiers, a negative one
        removes that element), ``PART`` and nested groups of the same kind.
    """
    if _depth > 20:
        raise RecursionError('/%s nesting too deep' % kind)
    elems = deck.shell if kind == 'GRSHEL' else deck.sh3n
    g = deck.groups.get(kind, {})[gid]
    typ = g['type'].upper()
    ids = np.asarray(g['ids'], dtype=np.int64)
    if not elems:
        return np.zeros(0, dtype=np.int64)
    if typ in ('SHEL', 'SHELL', 'SH3N'):
        keep = set(ids[ids > 0].tolist()) - set((-ids[ids < 0]).tolist())
        return np.flatnonzero(np.isin(elems['id'], sorted(keep)))
    if typ == 'PART':
        return np.flatnonzero(np.isin(elems['part'], ids[ids > 0]))
    if typ == kind:
        sub = [shell_group_rows(deck, kind, int(k), _depth + 1) for k in ids if k > 0]
        return np.unique(np.concatenate(sub)) if sub else np.zeros(0, dtype=np.int64)
    raise NotImplementedError('/%s/%s' % (kind, g['type']))


def _part_weights(deck, pid, iflag, part_nodal_mass):
    r"""Nodal weights (sum 1) distributing an added mass over the nodes of a part"""
    if iflag == 1:                                     # area of the shells, equal share per node
        w = np.zeros(len(deck.node_id))
        for e in (deck.shell, deck.sh3n):
            if not e:
                continue
            sel = e['part'] == pid
            conn = deck.node_index(e['nodes'][sel])
            x = deck.xyz[conn]
            if conn.shape[1] == 4:
                area = 0.5 * np.linalg.norm(np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]), axis=1)
            else:
                area = 0.5 * np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)
            np.add.at(w, conn, (area / conn.shape[1])[:, None] * np.ones(conn.shape))
    else:                                              # volume weighting: structural nodal mass
        if part_nodal_mass is None or pid not in part_nodal_mass:
            raise ValueError('/ADMAS on part %d needs part_nodal_mass[%d]' % (pid, pid))
        w = np.asarray(part_nodal_mass[pid], dtype=float).copy()
    s = w.sum()
    if not s > 0:
        raise ValueError('/ADMAS: part %d has no mass or area to distribute over' % pid)
    return w / s


def admas_to_added_mass(deck, part_nodal_mass=None):
    r"""Added nodal masses of the ``/ADMAS`` blocks of a deck

    Parameters
    ----------
    deck : crashproof.radioss.RadiossDeck
        Deck read by :func:`crashproof.radioss.read_starter` (the ``/ADMAS`` blocks are in
        ``deck.unknown``).
    part_nodal_mass : dict, optional
        ``{part_ID: (nn,) array}``: lumped structural nodal mass of each part, in deck mass
        units. Needed only for the part types (3, 4, 6, 7) with ``IFLAG = 0``.

    Returns
    -------
    (nn,) float numpy array
        Added mass per node, in the order of ``deck.xyz``; for
        :attr:`crashproof.explicit.model.CrashModel.added_mass`.

    Raises
    ------
    NotImplementedError
        For ``/ADMAS`` type 2 (mass per unit area of a surface).
    ValueError
        If a final mass (types 4 and 7) is not larger than the structural mass, or a part
        has nothing to distribute over.

    Notes
    -----
    Types of ``/ADMAS/type/admas_ID`` (OpenRadioss Reference Guide, ``/ADMAS``):

    - 0: ``Mass`` added to each node of the node group;
    - 1: ``Mass / N`` added to each of the ``N`` nodes of the group;
    - 3: ``Mass`` added to the part group, shared between the parts in proportion to their
      structural masses;
    - 4: as 3, with ``Mass`` the final mass of the part group (the added mass is
      ``Mass`` minus the structural mass of the group);
    - 5: one ``Mass node_ID`` pair per card;
    - 6: one ``Mass part_ID IFLAG`` per card, added to that part;
    - 7: as 6, with ``Mass`` the final mass of the part.

    Within a part the added mass goes to its nodes in proportion to the structural nodal mass
    (``IFLAG = 0``, volume weighting; uniform density in the part assumed, as the manual
    advises) or to the shell area, a quarter (a third for triangles) of each element area per
    node (``IFLAG = 1``). The share between parts in proportion to their structural masses
    (types 3, 4) agrees with OpenRadioss runs (nodal masses within 3e-7, case ``admas`` of
    ``verif/crash/conventions``). The added mass changes the nodal masses only, not the element
    time steps.
    """
    nn = len(deck.node_id)
    out = np.zeros(nn)
    for parts, lines in unknown_blocks(deck, '/ADMAS'):
        typ = int(parts[1])
        body = [ln for ln in lines[1:] if ln.strip()]
        if typ in (0, 1):
            c = _card(body[0], _ADMAS_GROUP)
            idx = grnod_indices(deck, c['set_ID'])
            out[idx] += c['Mass'] if typ == 0 else c['Mass'] / max(len(idx), 1)
        elif typ == 5:
            for ln in body:
                c = _card(ln, _ADMAS_NODE)
                out[deck.node_index([c['node_ID']])] += c['Mass']
        elif typ in (3, 4):
            c = _card(body[0], _ADMAS_PARTGROUP)
            pids = [int(p) for p in deck.groups['GRPART'][c['set_ID']]['ids'] if p > 0]
            ms = np.array([np.sum(part_nodal_mass[p]) if part_nodal_mass and p in part_nodal_mass
                           else np.nan for p in pids])
            if np.any(np.isnan(ms)):
                raise ValueError('/ADMAS/%d needs part_nodal_mass of parts %s' % (typ, pids))
            add = c['Mass'] - ms.sum() if typ == 4 else c['Mass']
            if typ == 4 and not add > 0:
                raise ValueError('/ADMAS/4: final mass %g <= structural mass %g'
                                 % (c['Mass'], ms.sum()))
            for p, m in zip(pids, ms):
                out += add * m / ms.sum() * _part_weights(deck, p, c['IFLAG'], part_nodal_mass)
        elif typ in (6, 7):
            for ln in body:
                c = _card(ln, _ADMAS_PART)
                p = c['part_ID']
                add = c['Mass']
                if typ == 7:
                    if part_nodal_mass is None or p not in part_nodal_mass:
                        raise ValueError('/ADMAS/7 needs part_nodal_mass[%d]' % p)
                    add = c['Mass'] - float(np.sum(part_nodal_mass[p]))
                    if not add > 0:
                        raise ValueError('/ADMAS/7: final mass of part %d not above its '
                                         'structural mass' % p)
                out += add * _part_weights(deck, p, c['IFLAG'], part_nodal_mass)
        else:
            raise NotImplementedError('/ADMAS type %d' % typ)
    return out
