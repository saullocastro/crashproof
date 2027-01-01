r"""
Contact surface of shells with an offset (:mod:`crashproof.explicit.offset_surface`)
====================================================================================

The nodes of a shell with ``offset`` are not on its mid-surface, and its gaps to the two sides differ. The contacts of crashproof count half a thickness to both
sides of the surface through the nodes. This module gives them the mid-surface: a view of the solver with the nodes moved to it. The contacts, torch or
compiled, are the same and do not know of the offset; models without an offset do not pass through this module.

:func:`set_offset_surface` computes the shift of the nodes of a model; the reader of Abaqus decks calls it.

Notes
-----
At the start the shift `\boldsymbol d_I` of node `I` meets the planes of its shells `e`,

.. math::
    \boldsymbol d_I \cdot \boldsymbol n_e = -o_e h_e ,

by least squares with the smallest norm: the normal of a flat or smooth surface, the intersection of the moved planes at an edge or a corner
(a mitre). Directions in which the normals differ by less than about 16 degrees are not resolved (ratio of the eigenvalues of `\sum\boldsymbol n\boldsymbol n^T`
below 0.02), and a shift is at most twice the largest `|o_e h_e|` of the node. Shells without an offset at the node count with a zero.

Then the shift turns with the node, `\boldsymbol d^{n+1} = \boldsymbol R(\boldsymbol\omega\Delta t)\,\boldsymbol d^n`, as the director of a shell. The contacts see

.. math::
    \boldsymbol X_I + \boldsymbol d_I^0, \qquad \boldsymbol u_I + \boldsymbol d_I - \boldsymbol d_I^0, \qquad
    \boldsymbol v_I + \boldsymbol\omega_I \times \boldsymbol d_I ,

and their force `\boldsymbol f_I` acts on the node with the moment `\boldsymbol d_I \times \boldsymbol f_I`, which has the same power.
So a flat shell with an offset and the same shell with its nodes on the mid-surface have the same contact.

**Abaqus/Explicit 2021.** The surface follows the offset (documented: Interactions Guide, *Assigning surface properties for general contact in
Abaqus/Explicit*; measured, ``verif/crash/shell_offset/contact.py``). The moment is not in Abaqus: with friction on a fixed shell the nodes had no
moment for the offsets 0, 0.5 and -0.5 (measured). A normal force on a flat shell has none here either.

Limits: the shift keeps its length when the thickness changes (the gap of the contacts does too); no decomposed runs and no batches of designs.
"""
import numpy as np
import torch

__all__ = ['nodal_shift', 'set_offset_surface', 'OffsetSurface']


def nodal_shift(X, shells):
    r"""Vectors from the nodes to the mid-surface

    Parameters
    ----------
    X : (nn, 3) ndarray
        Initial positions of the nodes.
    shells : sequence of (conn, distance)
        Connectivity (ne, 3) or (ne, 4) of shells, and `-o h`, the distance from the nodes to the mid-surface along the normal: a number or (ne,).

    Returns
    -------
    (nn, 3) ndarray
        The shifts, unit of length; 0 at nodes without an offset.
    """
    nn = len(X)
    S, b, top = np.zeros((nn, 3, 3)), np.zeros((nn, 3)), np.zeros(nn)
    for conn, dist in shells:
        conn = np.asarray(conn)
        x, h = X[conn], np.broadcast_to(np.asarray(dist, float), (len(conn),))
        n = np.cross(x[:, 2] - x[:, 0], x[:, -1] - x[:, 1])
        n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
        for a in range(conn.shape[1]):
            np.add.at(S, conn[:, a], n[:, :, None] * n[:, None, :])
            np.add.at(b, conn[:, a], n * h[:, None])
            np.maximum.at(top, conn[:, a], np.abs(h))
    d, on = np.zeros((nn, 3)), np.nonzero(top > 0.)[0]
    if len(on):
        w, V = np.linalg.eigh(S[on])
        i = np.where(w > 0.02 * w[:, -1:], 1. / np.maximum(w, 1e-300), 0.)
        q = np.einsum('nij,nj,nkj,nk->ni', V, i, V, b[on])
        r = np.linalg.norm(q, axis=1)
        d[on] = q * np.minimum(1., 2. * top[on] / np.maximum(r, 1e-300))[:, None]
    return d


def set_offset_surface(model):
    r"""Let the contacts of a model see the mid-surfaces of its shells with an offset

    Parameters
    ----------
    model : CrashModel
        The model, before the solver is made; it gets the attribute ``contact_shift``, ``None`` without an offset or a contact.

    Returns
    -------
    int
        Number of nodes with a shift.

    Raises
    ------
    NotImplementedError
        A node of a shell with an offset belongs to a solid element too: its faces would move with the shell.

    Examples
    --------
    >>> from crashproof.explicit.offset_surface import set_offset_surface
    >>> set_offset_surface(model)                                     # doctest: +SKIP
    """
    shells = [(b.conn, -b.offset * b.t0) for b in model.blocks if hasattr(b, 'bv_section')]
    model.contact_shift = None
    if not model.contacts or not any(np.any(d) for _, d in shells):
        return 0
    d = nodal_shift(np.asarray(model.X0, float), shells)
    on = np.abs(d).max(1) > 0.
    for b in model.blocks:
        c = getattr(b, 'conn', None)
        if c is not None and not hasattr(b, 'bv_section') and np.ndim(c) == 2 and np.shape(c)[1] >= 4 and on[np.asarray(c)].any():
            raise NotImplementedError('%s shares nodes with shells that have an offset: the contact surface of one of them would be wrong' % type(b).__name__)
    model.contact_shift = d
    return int(on.sum())


class OffsetSurface(object):
    r"""The solver as the contacts see it: nodes on the mid-surface

    Parameters
    ----------
    solver : CrashSolver
        The solver; ``solver.model.contact_shift`` holds the shifts of the start. The current ones are ``solver.contact_shift``, so that they
        are in a restart file.

    Notes
    -----
    ``X0``, ``u``, ``v`` and ``fcont`` are own tensors, everything else is that of the solver. :meth:`advance` comes before the contacts,
    :meth:`collect` after them.
    """

    def __init__(self, solver):
        s = self.solver = solver
        T = lambda a: torch.as_tensor(a, dtype=s.dtype, device=s.dev)
        d = np.asarray(s.model.contact_shift, float)
        on = np.nonzero(np.abs(d).max(1) > 0.)[0]
        self.on, self.d0 = torch.as_tensor(on, device=s.dev), T(d[on])
        s.contact_shift = self.d0.clone()
        self.X0, self.u, self.v, self.fcont = s.X0 + T(d), s.u.clone(), s.v.clone(), torch.zeros_like(s.fcont)

    def __getattr__(self, name):
        return getattr(self.__dict__['solver'], name)

    def advance(self, dt):
        r"""Turn the shifts with the nodes over the increment ``dt`` (time unit of the model), and move the nodes"""
        s = self.solver
        d, w = s.contact_shift, s.w[self.on]
        q = 0.5 * dt * w                                     # Rodrigues formula with tan(a/2) ~ a/2: a rotation for every increment
        c = torch.linalg.cross(q, d)
        d += 2. / (1. + (q * q).sum(1, keepdim=True)) * (c + torch.linalg.cross(q, c))
        self.u.copy_(s.u).index_add_(0, self.on, d - self.d0)
        self.v.copy_(s.v).index_add_(0, self.on, torch.linalg.cross(w, d))
        self.fcont.zero_()

    def collect(self):
        r"""Add the forces of the contacts and their moments to those of the solver"""
        s = self.solver
        s.fcont += self.fcont
        s.mcont.index_add_(0, self.on, torch.linalg.cross(s.contact_shift, self.fcont[self.on]))
