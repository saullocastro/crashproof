r"""
Lowest natural frequencies of a model (:mod:`crashproof.explicit.modes`)
========================================================================

.. currentmodule:: crashproof.explicit.modes

:func:`lowest_modes` gives the lowest eigenfrequencies and mode shapes of the lumped-mass model of a
:class:`~crashproof.explicit.solver.CrashSolver` at its current state, with the supports, rigid bodies,
ties, interpolation elements and joints of the model. The stiffness comes from finite differences of the internal forces of the
element blocks, so every element and material of the solver can be used, compiled or not. The state
of the solver is put back exactly: a run continued afterwards is bitwise the same.

Example::

    from crashproof.explicit.modes import lowest_modes

    m = lowest_modes(solver, 5)
    print(m.frequency)           # cycles per time unit of the model (Hz with seconds)
    T1 = m.period[0]             # period of the lowest mode, for crashproof.explicit.quasi_static
"""
import time as _time

import numpy as np
import torch

from .joints import KJoint2
from .pretension import PretensionSection
from .rbe import RBE2, RBE3
from .rigid import RigidBody
from .tied import TiedType2
from .vtk_out import connectivity

__all__ = ['lowest_modes', 'Modes', 'StateSnapshot', 'TangentProduct', 'tangent_matrix']

#: hooks of ``model.walls`` that add no elastic stiffness: left out with a note (by module)
_IGNORED_HOOKS = ('rwall', 'rwall_shapes', 'damping', 'rigid')


class StateSnapshot(object):
    r"""Exact copy of the state of the element blocks, to evaluate their forces without a trace

    Parameters
    ----------
    solver : CrashSolver
        The solver, between two increments.

    Notes
    -----
    Walks through the attributes of the blocks and of the objects that they hold (materials,
    sections, containers). Of every tensor and array it keeps the object and a copy of the values, of
    every object the attributes. :meth:`restore` puts back both: blocks in torch make new tensors in
    each force evaluation, compiled blocks write into the memory that their kernels were given. The
    solver itself is not walked; :class:`TangentProduct` gives it temporary nodal arrays.
    """

    def __init__(self, solver):
        self.objects, self.tensors, self.arrays, self.lists, self.dicts = [], [], [], [], []
        own = {id(v) for v in solver.__dict__.values() if isinstance(v, (torch.Tensor, np.ndarray))}
        seen = {id(solver), id(solver.model)} | own
        for b in solver.model.blocks:
            self._walk(b, seen, 0)

    def _walk(self, x, seen, depth):
        if x is None or isinstance(x, (int, float, complex, str, bytes, bool, np.generic, type, torch.device,
                                       torch.dtype)) or id(x) in seen or depth > 12:
            return
        seen.add(id(x))
        if isinstance(x, torch.Tensor):
            self.tensors.append((x, x.detach().clone()))
        elif isinstance(x, np.ndarray):
            self.arrays.append((x, x.copy()))
        elif isinstance(x, (list, tuple)):
            if isinstance(x, list):
                self.lists.append((x, list(x)))
            for y in x:
                self._walk(y, seen, depth + 1)
        elif isinstance(x, dict):
            self.dicts.append((x, dict(x)))
            for y in list(x.values()):
                self._walk(y, seen, depth + 1)
        elif type(x).__module__.startswith('crashproof') and hasattr(x, '__dict__'):
            self.objects.append((x, dict(x.__dict__)))
            for y in list(x.__dict__.values()):
                self._walk(y, seen, depth + 1)

    def restore(self):
        r"""Put the state back: the same objects with the same values"""
        for x, d in self.objects:
            x.__dict__.clear()
            x.__dict__.update(d)
        for x, v in self.lists:
            x[:] = v
        for x, v in self.dicts:
            x.clear()
            x.update(v)
        for x, v in self.tensors:
            x.copy_(v)
        for x, v in self.arrays:
            if x.flags.writeable:
                x[...] = v


class TangentProduct(object):
    r"""Product of the tangent stiffness of the element blocks with a nodal vector, without a matrix

    Parameters
    ----------
    solver : CrashSolver
        The solver, between two increments.
    eps : float
        Size of the perturbation: largest rotation (rad), and largest displacement divided by the element
        length. Default 1e-6.

    Attributes
    ----------
    n_forces : int
        Force evaluations made.
    length : float
        Median element edge, in the length unit of the model.

    Notes
    -----
    With the internal forces `\boldsymbol f(\boldsymbol q)` at the end of a virtual increment
    `\boldsymbol q` from the current state,

    .. math::
        \boldsymbol K \boldsymbol x \approx \frac{\boldsymbol f(h\boldsymbol x) - \boldsymbol f(-h\boldsymbol x)}{2h}

    with an error of order `h^2`. `\boldsymbol K` contains the geometric stiffness of the current stresses. The
    increment lasts `10^{12}` stable increments: its velocities, and with them the viscous forces
    (bulk viscosity, viscous hourglass control, membrane damping), vanish. For the same reason a
    viscoelastic material answers with its long-term stiffness, and a rate-dependent one with its
    quasi-static flow stress.

    At a point that is yielding one of the two increments loads and the other unloads, and the
    product is the mean of the elastic and the elastoplastic stiffness. :func:`lowest_modes`
    measures this difference and reports it (``nonlinearity``).

    Use it as a context manager, or call :meth:`close`, to put the solver back.
    """

    def __init__(self, solver, eps=1e-6):
        self.s = s = solver
        if type(s).__module__.rsplit('.', 1)[-1] == 'distributed':
            raise NotImplementedError('modes: a decomposed solver is not supported, use a CrashSolver of the whole model')
        if type(s).__module__.rsplit('.', 1)[-1] == 'batch_models':
            raise NotImplementedError('modes: a batch of models is not supported, use a CrashSolver of the design alone; for the '
                                      'quasi-static assessment give its period, QuasiStatic(period=...)')
        self.eps = float(eps)
        self.n_forces = 0
        ed = _edges(s)
        self.length = float(ed.median()) if len(ed) else 1.
        self.snap = StateSnapshot(s)
        self._names = ('u', 'v', 'w', 'th', 'fint', 'mint', 'fext', 'mext', 'fcont', 'mcont', 'fadd')
        self._solver = dict(s.__dict__)
        self._u0 = s.u
        self._copies = {k: s.__dict__[k].clone() for k in self._names}
        dt = s.__dict__['_dt']
        self.dt = 1e12 * float(dt)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
        return False

    def close(self):
        r"""Put the solver and its blocks back into the state of the start"""
        self.snap.restore()
        self.s.__dict__.clear()
        self.s.__dict__.update(self._solver)

    def forces(self, q=None, r=None):
        r"""Internal forces and moments after a virtual increment

        Parameters
        ----------
        q, r : (nn, 3) tensors, optional
            Displacement (length unit) and rotation (rad) increments. Default ``None``: zero.

        Returns
        -------
        f, m : (nn, 3) tensors
            Internal forces and moments, in the units of the model.
        """
        s = self.s
        self.snap.restore()
        for k in self._names:                            # blocks may change them in place
            s.__dict__[k] = self._copies[k].clone()
        z = torch.zeros_like(self._u0)
        q, r = z if q is None else q, z if r is None else r
        s.__dict__['u'] = self._u0 + q
        s.__dict__['v'] = q / self.dt
        s.__dict__['w'] = r / self.dt * s.rot[:, None]
        s.__dict__['fint'], s.__dict__['mint'] = z.clone(), z.clone()
        for b in s.model.blocks:
            b.forces(s, self.dt)
        self.n_forces += 1
        return s.fint, s.mint

    def product(self, x):
        r"""`\boldsymbol K\boldsymbol x`

        Parameters
        ----------
        x : (nn, 6) tensor
            Displacements (length unit) and rotations (rad); any size, the perturbation is scaled.

        Returns
        -------
        (nn, 6) tensor
            Forces and moments per unit of ``x``, in the units of the model.
        """
        size = max(float(x[:, :3].abs().max()) / self.length, float(x[:, 3:].abs().max()))
        if not size > 0.:
            return torch.zeros_like(x)
        h = self.eps / size
        fp, mp = self.forces(h * x[:, :3], h * x[:, 3:])
        fm, mm = self.forces(-h * x[:, :3], -h * x[:, 3:])
        return torch.cat((fp - fm, mp - mm), 1) / (2. * h)


def _stencil(b):
    r"""Nodes that the forces of each element of a block act on and depend on: list of (m, k) integer tensors

    The connectivity of the block. Joints between surfaces act on more nodes than those of their two ends: fasteners on their two clouds,
    rupture ties on the secondary node and the main segment, a cohesive contact also on the nodes that turn its offsets.
    """
    if hasattr(b, 'cn') and hasattr(b, 'ca'):                              # Fasteners
        return [torch.cat((b.cn[b.ca], b.cn[b.cb]), 1)]
    if hasattr(b, 'sec') and hasattr(b, 'seg'):                            # TiedType2Rupture, CohesiveContact
        q = [b.sec.reshape(-1, 1), b.seg]
        off = getattr(b, 'offset', None)
        if off in ('rotations', 'filtered'):
            q += [b.rn_s, b.rn_m]
        elif off == 'normals':
            q += [b.sseg, b.mseg]
        return [torch.cat([x.reshape(len(b.sec), -1) for x in q], 1)]
    if isinstance(b, KJoint2):
        return [torch.stack((b.n1, b.n2), 1)]
    return [torch.as_tensor(connectivity(b), dtype=torch.long)]


def _conns(s):
    out = []
    for b in s.model.blocks:
        for c in _stencil(b):
            c = c.to(s.dev, torch.long)
            out.append(torch.where(c < 0, c[:, :1], c))                    # -1: no node there (skew node of a spring)
    return out


def _edges(s):
    r"""Lengths of the first edge of the elements, for the size of the perturbation (joints left out unless there is nothing else)"""
    joint = lambda b: getattr(b, 'dt_of_others', False) or isinstance(b, KJoint2)
    for left_out in (True, False):
        ed = [torch.linalg.norm(s.X0[c[:, 1]] - s.X0[c[:, 0]], dim=1)
              for c in (torch.as_tensor(connectivity(b)[:, :2], dtype=torch.long, device=s.dev) for b in s.model.blocks
                        if not (left_out and joint(b)))]
        ed = torch.cat(ed) if ed else torch.zeros(0, dtype=s.dtype)
        ed = ed[ed > 0]
        if len(ed):
            break
    return ed


def _colouring(conns, nn):
    r"""Node pattern of the blocks (rows, columns) and a colouring in which two nodes of one colour have
    no neighbour in common"""
    from scipy import sparse
    I, J = [np.arange(nn)], [np.arange(nn)]
    for c in conns:
        c = c.cpu().numpy()
        n = c.shape[1]
        I.append(np.repeat(c, n, axis=1).reshape(-1))
        J.append(np.tile(c, (1, n)).reshape(-1))
    I, J = np.concatenate(I), np.concatenate(J)
    A = sparse.csr_matrix((np.ones(len(I), np.float32), (I, J)), shape=(nn, nn))
    A.data[:] = 1.
    A2 = (A @ A).tocsr()
    colour = np.full(nn, -1)
    ip, ix = A2.indptr, A2.indices
    for i in range(nn):
        used = set(colour[ix[ip[i]:ip[i + 1]]].tolist())
        k = 0
        while k in used:
            k += 1
        colour[i] = k
    A = A.tocoo()
    return A.row, A.col, colour


def tangent_matrix(product, rot):
    r"""Tangent stiffness of the blocks as a sparse matrix

    Parameters
    ----------
    product : TangentProduct
        The finite differences.
    rot : (nn,) bool ndarray
        Nodes with rotations.

    Returns
    -------
    (6 nn, 6 nn) scipy.sparse.csr_matrix
        Stiffness in the order of the nodes with six degrees of freedom each; not symmetrised.

    Notes
    -----
    A displacement of node `j` changes the forces of the nodes that share an element with it only. The
    nodes are coloured so that two nodes of one colour have no common neighbour; the columns of all
    the nodes of a colour then come from one product (Curtis, Powell and Reid 1974). The number of
    products is 6 times the number of colours (about 9 for quadrilaterals, 27 for hexahedra) and does not
    grow with the model.

    References
    ----------
    A. R. Curtis, M. J. D. Powell, J. K. Reid, On the estimation of sparse Jacobian matrices, IMA Journal
    of Applied Mathematics 13 (1974) 117-119. https://doi.org/10.1093/imamat/13.1.117
    """
    from scipy import sparse
    s = product.s
    nn = s.nn
    row, col, colour = _colouring(_conns(s), nn)
    R, C, V = [], [], []
    used = np.zeros(nn, bool)
    for c in _conns(s):
        used[np.unique(c.cpu().numpy())] = True
    order = np.argsort(colour[col], kind='stable')
    row, col = row[order], col[order]
    ptr = np.searchsorted(colour[col], np.arange(colour.max() + 2))
    for k in range(colour.max() + 1):
        i, j = row[ptr[k]:ptr[k + 1]], col[ptr[k]:ptr[k + 1]]
        ti = torch.as_tensor(i, device=s.dev)
        for d in range(6):
            nd = (colour == k) & used & (rot if d >= 3 else True)
            if not nd.any():
                continue
            x = torch.zeros(nn, 6, dtype=s.dtype, device=s.dev)
            x[torch.as_tensor(nd, device=s.dev), d] = 1.
            y = product.product(x)[ti].cpu().numpy()
            keep = nd[j]
            R.append((6 * i[keep, None] + np.arange(6)).reshape(-1))
            C.append(np.repeat(6 * j[keep] + d, 6))
            V.append(y[keep].reshape(-1))
    if not V:
        return sparse.csr_matrix((6 * nn, 6 * nn))
    return sparse.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(6 * nn, 6 * nn))


# ---------------------------------------------------------------------------------------------
def _skew(r):
    r"""``(n, 3, 3)`` matrices `S` with `S\theta = \theta \times r`"""
    z = np.zeros(len(r))
    return np.stack([np.stack([z, r[:, 2], -r[:, 1]], 1), np.stack([-r[:, 2], z, r[:, 0]], 1),
                     np.stack([r[:, 1], -r[:, 0], z], 1)], 1)


class _Rows(object):
    r"""Rows of a transformation that replace those of the identity"""

    def __init__(self, nn):
        self.n = 6 * nn
        self.rep, self.R, self.C, self.V = np.zeros(self.n, bool), [], [], []

    def add(self, i, ki, j, kj, B):
        r"""3 x 3 blocks ``B`` (n, 3, 3) at the dofs ``6 i + ki ..`` and ``6 j + kj ..``"""
        r = 6 * i[:, None, None] + ki + np.arange(3)[None, :, None]
        c = 6 * j[:, None, None] + kj + np.arange(3)[None, None, :]
        r, c = np.broadcast_arrays(r, c)
        self.R.append(r.reshape(-1))
        self.C.append(c.reshape(-1))
        self.V.append(np.broadcast_to(B, r.shape).reshape(-1))
        self.rep[r.reshape(-1)] = True

    def matrix(self):
        from scipy import sparse
        if not self.R:
            return sparse.identity(self.n, format='csr')
        T = sparse.csr_matrix((np.concatenate(self.V), (np.concatenate(self.R), np.concatenate(self.C))),
                              shape=(self.n, self.n))
        return (T + sparse.diags((~self.rep).astype(float))).tocsr()


def _constraints(s):
    r"""``(T, M, notes)``: dependent dofs from the independent ones, and the mass matrix"""
    from scipy import sparse
    N = lambda x: x.detach().cpu().numpy()
    nn = s.nn
    x = N(s.X0 + s.u)
    rot = N(s.rot)
    notes = []
    mass, Ir = N(s.mass).copy(), N(s.Ir) * rot
    Mb = {}                                              # 3 x 3 blocks that are not a multiple of the identity
    ghost, tie, rbe, rb = _Rows(nn), _Rows(nn), _Rows(nn), _Rows(nn)
    I3 = np.eye(3)
    for r in s.model.rigid:
        if isinstance(r, RigidBody):
            sl, m = N(r.nodes)[1:], int(r.master)
            mm = np.full(len(sl), m)
            if len(sl):
                rb.add(sl, 0, mm, 0, I3)
                rb.add(sl, 0, mm, 3, _skew(x[sl] - x[m]))
                rb.add(sl, 3, mm, 3, I3)
            mass[sl], Ir[sl] = 0., 0.
            mass[m] = float(r.M)
            R, J = N(r.R), N(r.Jp)
            Mb[(m, 3)] = R @ (J[:, None] * R.T)
        elif isinstance(r, RBE2):
            sl, m = N(r.s), int(r.ind)
            mm = np.full(len(sl), m)
            Pt, Pr = N(r.Pt), N(r.Pr)
            if len(sl):
                rbe.add(sl, 0, mm, 0, Pt)
                rbe.add(sl, 0, mm, 3, Pt @ _skew(x[sl] - x[m]))
                rbe.add(sl, 3, mm, 3, Pr)
                for P, k in ((Pt, 0), (Pr, 3)):          # components that stay free
                    if np.abs(I3 - P).max() > 1e-14:
                        rbe.add(sl, k, sl, k, I3 - P)
                        for i in sl:
                            Mb[(int(i), k)] = (mass if k == 0 else Ir)[i] * (I3 - P)
                    (mass if k == 0 else Ir)[sl] = 0.
            mass[m], Ir[m] = float(r.M), float(r.I)
        elif isinstance(r, RBE3):                        # its mass went to the independent nodes in the set-up
            r._matrices(s)
            B = np.linalg.solve(N(r.A), N(r.WG).transpose(0, 2, 1))      # (n, 6, 6): motion of the reference node
            nd = N(r.nodes)
            m = np.full(len(nd), int(r.ref))
            for a in (0, 3) if r.rot_ref else (0,):
                for b in (0, 3):
                    rbe.add(m, a, nd, b, B[:, a:a + 3, b:b + 3])
        elif isinstance(r, TiedType2):
            on = N(r.tied)
            sl, seg, H = N(r.sec)[on], N(r.seg)[on], N(r.H)[on]
            d = x[sl] - (H[:, :, None] * x[seg]).sum(1)
            arm = 0. * d if r._arm is None else N(r._arm)[on]
            for a in range(H.shape[1]):
                h = H[:, a, None, None]
                tie.add(sl, 0, seg[:, a], 0, h * I3)
                if r.rotc:
                    tie.add(sl, 0, seg[:, a], 3, h * _skew(d - arm))
                    if not r.free_rotation:
                        tie.add(sl, 3, seg[:, a], 3, h * I3)
            if r._arm is not None:                       # pinned away from the secondary node: this part of the offset turns with the node
                tie.add(sl, 0, sl, 3, _skew(arm))
        else:
            raise NotImplementedError('modes: the constraint %s (%s) is not supported; rigid bodies, RBE2, RBE3 and TYPE2 ties are'
                                      % (getattr(r, 'name', ''), type(r).__name__))
    for w in s.model.walls:
        if isinstance(w, PretensionSection):
            if w._state(float(s.t)) != 'locked':
                raise NotImplementedError(
                    'modes: the pretension section %s is still being tightened at t = %.6g: its force is prescribed and its length is '
                    'free. Compute the modes after t_lock, or make the section with mode=\'locked\'' % (w.name, float(s.t)))
            if len(w.cut.ghosts):                        # the ghost nodes move with their masters
                g, m = N(w.g), N(w.m)
                ghost.add(g, 0, m, 0, I3)
                ghost.add(g, 3, m, 3, I3)
            continue
        if type(w).__module__.rsplit('.', 1)[-1] not in _IGNORED_HOOKS:
            raise NotImplementedError('modes: the hook %s of model.walls is not supported: its effect on the stiffness is not known. '
                                      'Compute the modes of a solver without it' % type(w).__name__)
        t = '%s is left out (no stiffness)' % type(w).__name__
        if t not in notes and type(w).__name__ != 'RigidPredictor':
            notes.append(t)
    if s.model.contacts:
        f = float(s.fcont.abs().max())
        notes.append('the stiffness of %d contact interface(s) is left out%s' % (
            len(s.model.contacts), '; they carry forces now, so the true frequencies can be higher' if f > 0 else ''))
    if any(hasattr(ld, 'add_fext') for ld in s.model.loads):
        notes.append('the load stiffness of follower pressures is left out')
    if s.model.ams is not None:
        notes.append('selective mass scaling is left out: frequencies of the physical mass')
    if s.model.dt_min_target:
        notes.append('the mass includes the conventional mass scaling of the model')
    diag = np.repeat(np.stack([mass, Ir], 1), 3, axis=1)
    R, C, V = [], [], []
    for (i, k), B in Mb.items():
        diag[i, k:k + 3] = 0.
        r, c = np.meshgrid(6 * i + k + np.arange(3), 6 * i + k + np.arange(3), indexing='ij')
        R.append(r.reshape(-1)), C.append(c.reshape(-1)), V.append(B.reshape(-1))
    M = sparse.diags(diag.reshape(-1)).tocsr()
    if R:
        M = M + sparse.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=M.shape)
    # a cut element hangs on ghost nodes, and a tie can end on nodes of an RBE2 or RBE3: these first
    return ghost.matrix() @ tie.matrix() @ rbe.matrix() @ rb.matrix(), M, notes


def _basis(K, free, tol):
    r"""Basis of the free dofs without the directions of a node that have no stiffness: sparse ``Z``,
    numbers of translations and rotations left out"""
    from scipy import sparse
    n = K.shape[0]
    Kc = K.tocsc()
    nblk = n // 3
    # Gram matrices G_b = C_b^T C_b of the three columns of each block, free rows and columns
    F = sparse.diags(free.astype(float))
    Kf = (F @ Kc @ F).tocsc()
    G = np.zeros((nblk, 3, 3))
    for a in range(3):
        for b in range(a, 3):
            v = np.asarray(Kf[:, a::3].multiply(Kf[:, b::3]).sum(0)).reshape(-1)
            G[:, a, b] = G[:, b, a] = v
    fb = free.reshape(nblk, 3)
    lam, Q = np.linalg.eigh(G)
    R, C, V = [], [], []
    nc, lost = 0, [0, 0]
    for kind in (0, 1):                                  # translations, rotations
        sel = np.arange(kind, nblk, 2)
        ref = lam[sel].max(initial=0.)
        for b in sel:
            nf = int(fb[b].sum())
            if nf == 0:
                continue
            zero = lam[b] <= tol * tol * ref             # contains the 3 - nf fixed directions
            k = max(int(zero.sum()) - (3 - nf), 0)
            if k == 0:                                   # nothing lost: unit vectors
                for a in np.nonzero(fb[b])[0]:
                    R.append(3 * b + a), C.append(nc), V.append(1.)
                    nc += 1
                continue
            lost[kind] += k
            for a in np.nonzero(~zero)[0]:
                for q in range(3):
                    if Q[b, q, a] != 0.:
                        R.append(3 * b + q), C.append(nc), V.append(Q[b, q, a])
                nc += 1
    return sparse.csr_matrix((V, (R, C)), shape=(n, nc)), lost


def _solve(K, M, k, sigma):
    r"""``k`` eigenpairs of `K\phi = \lambda M\phi` closest to ``sigma`` from above, `M` semi-definite"""
    from scipy import linalg, sparse
    from scipy.sparse import linalg as sla
    n = K.shape[0]
    A = (K - sigma * M).tocsc()
    if n <= max(300, 3 * k):                             # small: dense, with W W = M; A is indefinite in an unstable state
        m, Q = linalg.eigh(M.toarray())
        W = (Q * np.sqrt(np.clip(m, 0., None))) @ Q.T
        AW = linalg.solve(A.toarray(), W, assume_a='sym')
        C = W @ AW
        mu, Y = linalg.eigh(0.5 * (C + C.T))
        ok = np.abs(mu) > 1e-14 * np.abs(mu).max()       # mu = 1/(lambda - sigma); 0: massless dofs
        lam, X = sigma + 1. / mu[ok], AW @ Y[:, ok] / mu[ok]
    else:
        lu = sla.splu(A, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True))
        op = sla.LinearOperator((n, n), matvec=lu.solve, dtype=float)
        v0 = np.random.default_rng(0).standard_normal(n)
        lam, X = sla.eigsh(K, k=k, M=sparse.csc_matrix(M), sigma=sigma, OPinv=op, which='LM', v0=v0)
    i = np.argsort(lam)[:k]
    return lam[i], X[:, i]


class Modes(object):
    r"""Result of :func:`lowest_modes`

    Attributes
    ----------
    frequency : (n,) ndarray
        Natural frequencies `f`, cycles per time unit of the model, ascending.
    period : (n,) ndarray
        `1/f`, time unit of the model.
    omega2 : (n,) ndarray
        Eigenvalues `\omega^2`, 1/time^2.
    shapes : (n, nn, 6) ndarray
        Mode shapes, displacements and rotations of all the nodes, dependent ones included; the largest
        displacement is 1.
    modal_mass : (n,) ndarray
        `\boldsymbol\phi^T \boldsymbol M \boldsymbol\phi`, mass unit of the model.
    mass_fraction : (n, 3) ndarray
        Effective mass in the directions x, y, z divided by the mass that can move.
    rotation_fraction : (n,) ndarray
        Part of the kinetic energy in the rotations of the nodes. A value near 1 is a local vibration of
        nodal rotations and not a mode of the structure.
    n_zero : int
        Modes with zero frequency left out: rigid-body motions, mechanisms, hourglass modes.
    n_negative : int
        Eigenvalues below zero among those computed, left out: the current state is unstable (buckled or
        softening).
    free_directions : (int, int)
        Translations and rotations of nodes without any stiffness, left out: e.g. the rotation about the
        normal of a flat shell, nodes of eroded elements.
    asymmetry, nonlinearity, product_error, residual : float
        Checks, relative: `|K - K^T|/|K|` before it is made symmetric; difference between the forward
        and the backward difference; matrix against a finite difference in a random direction; largest
        residual of the eigenpairs.
    n_forces : int
        Force evaluations.
    wall_s : float
        Wall seconds.
    notes : list of str
        What was left out or looks suspicious.
    """

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def structural(self):
        r"""Index of the lowest mode with most of its energy in displacements, ``None`` without one

        Returns
        -------
        int or None
            The index.
        """
        i = np.nonzero(self.rotation_fraction < 0.5)[0]
        return int(i[0]) if len(i) else None

    def as_dict(self):
        r"""Results without the shapes, ready for JSON

        Returns
        -------
        dict
            Lists and numbers under the names of the attributes.
        """
        out = {}
        for k, v in self.__dict__.items():
            if k != 'shapes':
                out[k] = v.tolist() if isinstance(v, np.ndarray) else list(v) if isinstance(v, tuple) else v
        return out


def lowest_modes(solver, n=6, eps=1e-6, null_tol=1e-8):
    r"""Lowest natural frequencies and mode shapes at the current state of a solver

    Parameters
    ----------
    solver : CrashSolver
        The solver, before the run or between two increments; its state does not change.
    n : int
        Number of modes with a frequency above zero. Default 6.
    eps : float
        Size of the perturbation of :class:`TangentProduct` (dimensionless). Default 1e-6.
    null_tol : float
        A direction of a node whose stiffness is below this fraction of the largest one of its kind
        (translations, rotations) is left out. Default 1e-8.

    Returns
    -------
    Modes
        Frequencies, shapes and checks.

    Raises
    ------
    NotImplementedError
        For a decomposed solver or a batch, constraints other than :class:`~crashproof.explicit.rigid.RigidBody`,
        :class:`~crashproof.explicit.rbe.RBE2`, :class:`~crashproof.explicit.rbe.RBE3` and
        :class:`~crashproof.explicit.tied.TiedType2`, pretension sections that are not locked yet, unknown hooks, and blocks whose
        forces act on nodes that the matrix does not know.
    ValueError
        The model has no free degree of freedom with stiffness, or hourglass modes hide the others.

    Notes
    -----
    Solves `\boldsymbol K\boldsymbol\phi = \omega^2\boldsymbol M\boldsymbol\phi`, `f = \omega/2\pi`.

    **Stiffness.** :func:`tangent_matrix`, made symmetric. A matrix-free iteration (Lanczos or LOBPCG on
    :meth:`TangentProduct.product`) needs no matrix, but its number of products grows with the ratio of
    the largest to the lowest eigenvalue. For the first mode of a simply supported plate of 40 x 40
    :class:`~crashproof.explicit.shell4.ShellQEPH` elements, Lanczos needs 2341 products at a side of 100
    thicknesses (ratio `2\cdot 10^6`) and 20971 at 400 thicknesses (ratio `4\cdot 10^7`), the matrix 56 in both cases.

    **Mass.** The lumped masses and isotropic nodal inertias of the solver, those of the explicit
    integration; a rigid body has its mass and inertia tensor at the main node.

    **Constraints.** Every prescribed degree of freedom is held, a driven one too. The dependent nodes of
    rigid bodies, RBE2 and ties, the reference node of an RBE3 and the ghost nodes of a locked pretension section follow the
    independent ones, `\boldsymbol u = \boldsymbol T\boldsymbol q`,
    with the matrices `\boldsymbol T^T\boldsymbol K\boldsymbol T` and
    `\boldsymbol T^T\boldsymbol M\boldsymbol T`. Contacts, rigid walls and damping are left out and named in
    ``notes``.

    **Joints.** Springs, spring joints, fasteners, rupture ties, cohesive elements and cohesive contacts are blocks: their tangent
    comes from the same differences, with the nodes on which they act. Their damping has no part in it. A damaged joint has its secant
    stiffness when it unloads and its tangent when it loads (``nonlinearity``). The number of products grows with the number of nodes in the clouds of
    the fasteners. A joint without mass at its own nodes is allowed.

    **Eigenvalues.** Shift-invert Lanczos (ARPACK through scipy, Ericsson and Ruhe 1980) with a shift
    just below zero, `\sigma = -10^{-10}\,(2/\Delta t)^2`, so that free structures can be solved too.
    Eigenvalues below `10^{-13}(2/\Delta t)^2` count as zero.

    References
    ----------
    T. Ericsson, A. Ruhe, The spectral transformation Lanczos method for the numerical solution of large
    sparse generalized symmetric eigenvalue problems, Mathematics of Computation 35 (1980) 1251-1268.
    https://doi.org/10.1090/S0025-5718-1980-0583502-2
    """
    from scipy import sparse
    t0 = _time.perf_counter()
    s = solver
    n = int(n)
    if n < 1:
        raise ValueError('n must be at least 1')
    N = lambda x: x.detach().cpu().numpy()
    with TangentProduct(s, eps) as P:                    # refuses what it cannot do first
        T, M, notes = _constraints(s)
        rot = N(s.rot)
        K = tangent_matrix(P, rot)
        # checks: a random direction against the matrix; forward against backward difference
        g = torch.Generator().manual_seed(1)
        x = 2. * torch.rand(s.nn, 6, dtype=torch.float64, generator=g).to(s.dev, s.dtype) - 1.
        x[:, :3] *= P.length
        x[:, 3:] *= s.rot[:, None]
        y = P.product(x).cpu().numpy().reshape(-1)
        yK = K @ x.cpu().numpy().reshape(-1)
        perr = float(np.abs(y - yK).max() / max(np.abs(y).max(), 1e-300))
        f0, m0 = P.forces()
        fp, mp = P.forces(P.eps * x[:, :3], P.eps * x[:, 3:])
        fm, mm = P.forces(-P.eps * x[:, :3], -P.eps * x[:, 3:])
        a = torch.cat((fp + fm - 2. * f0, (mp + mm - 2. * m0) / P.length))
        b = torch.cat((fp - fm, (mp - mm) / P.length))
        nonlin = float(a.abs().max() / b.abs().max().clamp_min(1e-300))
        nf = P.n_forces
    if perr > 1e-4:
        raise NotImplementedError(
            'modes: the stiffness matrix does not reproduce the internal forces (relative error %.2g): a block acts on nodes '
            'that the matrix does not know (a block of your own?), or the state is at a point where the forces are not '
            'smooth (yielding, failure, a joint at its limit): compute the modes before the load or after unloading. Blocks: %s' % (perr, ', '.join(type(b).__name__ for b in s.model.blocks)))
    if nonlin > 1e-2:
        notes.append('the stiffness differs between loading and unloading (%.1g): points are yielding or failing at the '
                     'current state; the frequencies are between the elastic and the tangent ones' % nonlin)
    asym = float(abs(K - K.T).max() / max(abs(K).max(), 1e-300))
    K = 0.5 * (K + K.T)
    presc = N(s.presc)
    free = np.concatenate([~presc[:, :3], ~presc[:, 3:] & rot[:, None]], 1).reshape(-1)
    Kr, Mr = (T.T @ K @ T).tocsr(), (T.T @ M @ T).tocsr()
    Kr = 0.5 * (Kr + Kr.T)
    dep = np.asarray((T != sparse.identity(T.shape[0], format='csr')).sum(1)).reshape(-1) > 0
    if dep.any():                                        # dependent dofs that keep nothing of their own
        free &= ~(dep & (np.asarray(abs(T).sum(0)).reshape(-1) == 0))
    Z, lost = _basis(Kr, free, null_tol)
    nd = Z.shape[1]
    if nd == 0:
        raise ValueError('modes: no free degree of freedom with stiffness')
    Kz, Mz = (Z.T @ Kr @ Z).tocsc(), (Z.T @ Mr @ Z).tocsc()
    lmax = (2. / float(s.dt_elem)) ** 2
    if not 0. < lmax < np.inf:                           # joints between rigid bodies only: they give no element time step
        d = Mz.diagonal()
        lmax = float((np.asarray(abs(Kz).sum(1)).reshape(-1)[d > 0] / d[d > 0]).max(initial=0.)) or 1.
    sigma, zero = -1e-10 * lmax, 1e-13 * lmax
    top = nd if nd <= 300 else nd - 1                    # the dense solution of a small model gives all modes, ARPACK one less
    k, kmax = min(n + 6, top), min(top, n + 200)
    while True:
        lam, X = _solve(Kz, Mz, k, sigma)
        good = lam > zero
        if good.sum() >= n or k >= kmax or len(lam) < k:
            break
        k = min(kmax, 2 * k)
    nz, nneg = int((np.abs(lam) <= zero).sum()), int((lam < -zero).sum())
    if not good.any() or (good.sum() < n and k >= n + 200):
        raise ValueError('modes: %d modes without stiffness hide the others. Usual reasons: a viscous hourglass control '
                         "(Hex8R(hourglass='viscous')), which gives hourglass modes no stiffness - use 'physical' or "
                         "'stiffness' -, trusses without lateral support, parts that are not connected" % nz)
    lam, X = lam[good][:n], X[:, good][:, :n]
    if nneg:
        notes.append('%d eigenvalue(s) below zero: the current state is unstable' % nneg)
    if nz > 6:
        notes.append('%d modes without stiffness (6 are the rigid motions of one free part): mechanisms, hourglass modes '
                     'or loose parts' % nz)
    r = Kz @ X - (Mz @ X) * lam
    res = float((np.abs(r).max(0) / np.maximum((np.abs(Kz) @ np.abs(X)).max(0), 1e-300)).max())
    phi = (T @ (Z @ X)).T.reshape(-1, s.nn, 6)
    big = np.abs(phi[:, :, :3]).max((1, 2))
    big = np.where(big > 0, big, 1.)
    phi, X = phi / big[:, None, None], X / big
    mm_ = (X * (Mz @ X)).sum(0)
    tr = np.zeros(6 * s.nn)
    tr.reshape(-1, 6)[:, :3] = 1.
    q = (Z @ X)
    mt = Mr.multiply(sparse.csr_matrix(tr)).tocsr()      # translations only
    rfrac = 1. - (q * (mt @ q)).sum(0) / mm_
    eff = np.zeros((X.shape[1], 3))
    for d in range(3):
        e = np.zeros((s.nn, 6))
        e[:, d] = 1.
        e = Z.T @ (Mr @ (e.reshape(-1) * (np.asarray(abs(T).sum(0)).reshape(-1) > 0)))
        tot = float(np.asarray(Mr.diagonal()).reshape(-1, 6)[:, d][free.reshape(-1, 6)[:, d]].sum())
        eff[:, d] = (X.T @ e) ** 2 / mm_ / tot if tot > 0 else 0.
    f = np.sqrt(lam) / (2. * np.pi)
    if (rfrac > 0.5).any():
        notes.append('modes %s are local vibrations of nodal rotations' % (np.nonzero(rfrac > 0.5)[0] + 1).tolist())
    return Modes(frequency=f, period=1. / f, omega2=lam, shapes=phi, modal_mass=mm_, mass_fraction=eff,
                 rotation_fraction=rfrac, n_zero=nz, n_negative=nneg, free_directions=(lost[0], lost[1]), asymmetry=asym,
                 nonlinearity=nonlin, product_error=perr, residual=res, n_forces=nf, wall_s=_time.perf_counter() - t0,
                 notes=notes)
