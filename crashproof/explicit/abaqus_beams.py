r"""
Beams and trusses of Abaqus decks (:mod:`crashproof.explicit.abaqus_beams`)
===========================================================================

:func:`line_block` builds the blocks of ``B31``, ``PIPE31`` and ``T3D2`` elements for
:func:`~crashproof.explicit.from_abaqus.model_from_abaqus`; :func:`end_releases` reads ``*RELEASE``.
"""
import math

import numpy as np

from crashproof.abaqus import _float, _trim

__all__ = ['line_block', 'end_releases']

_FACTORS = {'RECT': 0.85, 'CIRC': 0.89, 'PIPE': 0.53, 'BOX': 0.44, 'I': 0.44, 'L': 1., 'TRAPEZOID': 0.822, 'HEX': 0.53,
            'ARBITRARY': 1., 'GENERAL': 1.}


def _rows(kw):
    return [[_float(x) for x in _trim(r)] for r in kw.data]


def _n1(inp, sec, kw, rows, conn, sel, X, rep):
    r"""First section axis of the elements, (ne, 3): orientation node, data line or (0, 0, -1)"""
    v = (rows[0] + [0.] * 3)[:3] if rows else [0.] * 3
    if not any(v):
        v = [0., 0., -1.]
    ins = inp.instances.get(sec['instance'])
    v = np.asarray(v, float) if ins is None else np.asarray(ins['R']) @ np.asarray(v, float)
    y = np.tile(v, (len(conn), 1))
    for i, e in enumerate(sel):
        k = inp.beam_nodes.get(int(e))
        if k is not None:
            y[i] = X[k] - X[conn[i, 0]]
    d = X[conn[:, 1]] - X[conn[:, 0]]
    c = np.linalg.norm(np.cross(y, d), axis=1) / np.maximum(np.linalg.norm(y, axis=1) * np.linalg.norm(d, axis=1), 1e-300)
    if (c < 1e-6).any():
        rep.error(kw, 'first section axis parallel to the beam (element %d)' % inp.elem_ids[sel[int(np.argmin(c))]][1])
        return None
    return y


def _shear(kw, section, rep, G, A):
    r"""Shear factors ``(ky, kz)`` and slenderness compensation factor"""
    ky = kz = _FACTORS[section]
    scf = 0.25
    o = kw.option('TRANSVERSE SHEAR STIFFNESS')
    if o is not None:
        v = (o.floats() + [0.] * 3)[:3]           # K23, K13, SCF
        if len(o.data) and _trim(o.data[0]) and str(_trim(o.data[0])[-1]).strip().upper() == 'SCF':
            rep.error(o, 'SCF label: compensation from the material not supported')
        if v[0] or v[1]:
            kz, ky = (v[0] or v[1]) / (G * A), (v[1] or v[0]) / (G * A)
        scf = v[2] or 0.25
        rep.mapped(o, 'transverse shear stiffness, compensation factor %g' % scf)
    if kw.option('BEAM ADDED INERTIA') is not None:
        rep.error(kw.option('BEAM ADDED INERTIA'), 'added inertia not supported')
    return ky, kz, scf


def _library(kw, section, rows, rep):
    r"""Library section and the rows after its geometry; ``None`` if refused"""
    from crashproof.explicit.beam_sections import abaqus_section
    if section == 'ARBITRARY':
        r = rows[0] + [0.] * (6 - len(rows[0]))
        n = int(r[0])
        P, t = [tuple(r[1:3]), tuple(r[3:5])], [r[5]]
        for q in rows[1:n]:
            P.append(tuple(q[:2]))
            t.append(q[2])
        rest = rows[n:]
        dims = (P, t)
    else:
        dims, rest = rows[0], rows[1:]
    npts = [int(x) for x in rest[1]] if kw.name == 'BEAM SECTION' and len(rest) > 1 else ()
    return abaqus_section(section, dims, npts), rest


def line_block(inp, sec, kw, et, conn, sel, mats, rep, X):
    r"""Block of one ``*BEAM SECTION``, ``*BEAM GENERAL SECTION`` or ``*SOLID SECTION`` (``T3D2``)

    Parameters
    ----------
    inp : AbaqusInput
    sec : dict
        Section of ``inp.sections``.
    kw : Keyword
    et : str
        Element type.
    conn, sel : arrays
        Connectivity and element indices.
    mats, rep
        Materials and report of the reader.
    X : (nn, 3) array

    Returns
    -------
    FibreBeam, Beam, Truss or None
        ``None`` with an error in the report when not supported.

    Notes
    -----
    - ``*BEAM SECTION`` (integrated during the analysis) ->
      :class:`~crashproof.explicit.fibre_beam.FibreBeam` with the points of
      :func:`~crashproof.explicit.beam_sections.abaqus_section`, elastic transverse shear with the
      slenderness compensation factor (0.25 or ``*TRANSVERSE SHEAR STIFFNESS``), ``POISSON``, and the
      second-order axial strain of twist averaged over the section (Theory Guide, 3.5.2).
    - ``*BEAM GENERAL SECTION`` (linear): ``SECTION=GENERAL`` and the library shapes symmetric
      about the line of the nodes -> :class:`~crashproof.explicit.beam.Beam` on the principal axes; the
      others -> an elastic ``FibreBeam``.
    - ``T3D2`` -> :class:`~crashproof.explicit.truss.Truss`, area `A_0 L_0/L`, default area 1.

    The local ``y`` axis is the Abaqus 1-direction, ``z`` the 2-direction. Section forces of the
    blocks refer to the line of the nodes, those of Abaqus (``SM``) to the centroid. Not supported: open
    sections with warping (``B31OS``), quadratic beams (``B32``), ``THICK PIPE``, nonlinear and tapered
    general sections, damage and failure of the material.

    References
    ----------
    - Dassault Systemes, Abaqus Analysis User's Guide 2016, 29.2.1, 29.3.3 to 29.3.9, and
      Keywords Reference Guide, ``*BEAM SECTION``, ``*BEAM GENERAL SECTION``; Abaqus Theory Guide 2016, 3.5.2.
    """
    rows = _rows(kw)
    if kw.name == 'SOLID SECTION':
        from crashproof.explicit.truss import Truss
        rep.params(kw, ('ELSET', 'MATERIAL'), harmless=('CONTROLS',))
        m = mats.get(sec['material'], 'beam', None, kw)
        if m is None:
            return None
        E, nu, rho, h, th = m
        rep.mapped(kw, 'T3D2 -> Truss, area A0 L0/L')
        return Truss(conn, rows[0][0] if rows and rows[0] else 1., E, nu, rho, h, area='incompressible', thermal=th)
    if et not in ('B31', 'PIPE31'):
        rep.error(kw, 'beam section on %s (only B31 and PIPE31)' % et)
        return None
    section = kw.pname('SECTION') or ''
    if et == 'PIPE31' and section != 'PIPE':
        rep.error(kw, 'SECTION=%s on PIPE31' % section)
        return None
    if section not in _FACTORS or (section == 'GENERAL' and kw.name == 'BEAM SECTION'):
        rep.error(kw, 'SECTION=%s not supported' % section)
        return None
    if kw.name == 'BEAM SECTION':
        from crashproof.explicit.fibre_beam import FibreBeam
        rep.params(kw, ('ELSET', 'MATERIAL', 'SECTION', 'POISSON'), harmless=('TEMPERATURE', 'CONTROLS'))
        m = mats.get(sec['material'], 'beam', None, kw)
        if m is None:
            return None
        E, nu, rho, h, th = m
        s, rest = _library(kw, section, rows, rep)
        y = _n1(inp, sec, kw, rest, conn, sel, X, rep)
        if y is None:
            return None
        s.ky, s.kz, scf = _shear(kw, section, rep, E / (2. * (1. + nu)), s.area)
        blk = FibreBeam(conn, s, E, nu, rho, h, yaxis=y, shear='elastic', scf=scf, twist_axial='average',
                        section_poisson=float(kw.p('POISSON', 0.)), thermal=th)
        rep.mapped(kw, '%s, SECTION=%s -> FibreBeam, %d points' % (et, section, s.np))
        return blk
    # linear general section
    rep.params(kw, ('ELSET', 'SECTION', 'DENSITY', 'POISSON', 'LINEAR'), harmless=('ZERO', 'DEPENDENCIES'))
    if any(a[0] == 'error' for a in kw.actions):
        return None
    if not kw.has('DENSITY'):
        rep.error(kw, 'DENSITY needed')
        return None
    if float(kw.p('POISSON', 0.)):
        rep.error(kw, 'POISSON of a general section')
        return None
    for o in kw.options:
        if o.name not in ('TRANSVERSE SHEAR STIFFNESS', 'BEAM ADDED INERTIA'):
            if o.name in ('CENTROID', 'SHEAR CENTER') and not any(o.floats()):
                rep.mapped(o, 'at the line of the nodes')
            elif o.name == 'SECTION POINTS':
                rep.ignored(o, 'stress output points')
            else:
                rep.error(o, 'not supported')
                return None
    rho = float(kw.p('DENSITY'))
    if section == 'GENERAL':
        A, I11, I12, I22, J = (rows[0] + [0.] * 5)[:5]
        s, rest = None, rows[1:]
    else:
        s, rest = _library(kw, section, rows, rep)
        A, I11, I12, I22, J = s.area, s.Iyy, s.Iyz, s.Izz, s.J
    if len(rest) < 2:
        rep.error(kw, 'data lines: first section axis and moduli needed')
        return None
    E, G = (rest[1] + [0., 0.])[:2]
    y = _n1(inp, sec, kw, rest, conn, sel, X, rep)
    if y is None:
        return None
    if E <= 0. or G <= 0.:
        rep.error(kw, 'moduli E = %g, G = %g' % (E, G))
        return None
    ky, kz, scf = _shear(kw, section, rep, G, A)
    nu = E / (2. * G) - 1.
    if s is not None and max(abs(v) for v in (s.yc, s.zc, s.ys, s.zs)) > 1e-6 * math.sqrt(A):
        from crashproof.explicit.fibre_beam import FibreBeam
        s.ky, s.kz = ky, kz
        rep.mapped(kw, '%s, SECTION=%s with its centroid or shear centre off the line of the nodes -> elastic FibreBeam' % (
            et, section))
        return FibreBeam(conn, s, E, nu, rho, None, yaxis=y, shear='elastic', scf=scf, twist_axial='average')
    from crashproof.explicit.beam import Beam
    if I12:                                      # principal axes, turned by t from the 1-direction
        t = 0.5 * math.atan2(2. * I12, I22 - I11)
        c, q = math.cos(t), math.sin(t)
        I1p = I11 * c * c + I22 * q * q - 2. * I12 * c * q      # int (z c - y q)^2
        I2p = I11 * q * q + I22 * c * c + 2. * I12 * c * q
        d = X[conn[:, 1]] - X[conn[:, 0]]
        d /= np.linalg.norm(d, axis=1)[:, None]
        y = y - (y * d).sum(1)[:, None] * d
        y /= np.linalg.norm(y, axis=1)[:, None]
        y = c * y + q * np.cross(d, y)
        if ky != kz:
            rep.approx(kw, 'different shear stiffnesses kept on the principal axes')
        I11, I22 = I1p, I2p
    turned = bool(I12)
    blk = Beam(conn, A, I11, I22, J, E, nu, rho, yaxis=y, df=1e-30, shear_factors=(ky, kz), scf=scf)
    blk.axes_turned = turned
    rep.mapped(kw, '%s, SECTION=%s -> Beam (elastic resultants)' % (et, section))
    return blk


def end_releases(inp, kw, scope, rep, elem_block):
    r"""Released rotations of ``*RELEASE`` on the blocks of the beams

    Parameters
    ----------
    inp : AbaqusInput
    kw : Keyword
        The ``*RELEASE`` keyword; rows of element label or set, ``S1`` or ``S2``, combination code.
    scope : str
        Instance from which its names are seen.
    rep
        Report of the reader.
    elem_block : dict
        ``{element index: (block, row)}``.

    Notes
    -----
    ``S1`` is the first and ``S2`` the second node of the element; ``M1``, ``M2`` and ``T`` are the rotations about the
    first and second section axis and the beam axis, local ``y``, ``z`` and ``x`` of the blocks
    (:meth:`crashproof.explicit.beam._BeamKinematics.set_release`). ``*RELEASE`` is an Abaqus/Standard keyword
    (Analysis User's Guide, 35.5.1); the reader takes it as an extension of Abaqus/Explicit decks.

    References
    ----------
    - Dassault Systemes, Abaqus Analysis User's Guide 2016, 35.5.1 "Element end release".
    """
    rep.params(kw, ())
    n = 0
    for row in kw.data:
        r = [str(x).strip().upper() for x in _trim(row)]
        if not r:
            continue
        end, code = (r + ['', ''])[1:3]
        parts = {'ALLM': ['M1', 'M2', 'T']}.get(code, code.split('-') if code else [])
        if end not in ('S1', 'S2') or any(p not in ('M1', 'M2', 'T') for p in parts):
            rep.error(kw, 'data line %s' % ', '.join(r))
            continue
        try:
            els = inp.elem_ref(_trim(row)[0], scope)
        except KeyError as e:
            rep.error(kw, str(e))
            continue
        for e in els:
            blk, k = elem_block.get(int(e), (None, 0))
            if not hasattr(blk, 'set_release'):
                rep.error(kw, 'element %d is not a B31 or PIPE31 beam' % inp.elem_ids[int(e)][1])
                break
            if getattr(blk, 'axes_turned', False) and ('M1' in parts) != ('M2' in parts):
                rep.error(kw, 'M1 or M2 alone on a general section with I12: the block uses its principal axes')
                break
            rel = np.zeros((blk.ne, 2, 3), bool) if blk.release is None else blk.release.copy()
            for p in parts:
                rel[k, int(end[1]) - 1, {'T': 0, 'M1': 1, 'M2': 2}[p]] = True
            blk.set_release(rel)
            n += 1
    if not any(a[0] == 'error' for a in kw.actions):
        rep.mapped(kw, 'released rotations at %d element ends (Abaqus/Standard keyword)' % n)
