r"""
Hand-over of a preloaded state from an implicit run (:mod:`crashproof.explicit.handover`)
=======================================================================================

An implicit (static) run computes the preloaded state of a structure, e.g. a bolted joint after
tightening; the explicit crash run starts from it. This module defines the file that carries the
state (the *crashproof state file*), reads and writes it, and starts a
:class:`~crashproof.explicit.solver.CrashSolver` from it without a transient:

- :func:`read_state`, :func:`write_state`: the file (HDF5 ``.h5``, or ``.npz`` with the same
  dataset paths as keys, e.g. from ``abaqus python``, which has no h5py);
- :func:`apply_state` (before the solver is built): the reference configuration becomes the
  deformed configuration of the state (as Abaqus ``*IMPORT, UPDATE=YES``); the stresses,
  plastic strains, internal energies and velocities are set when the solver is set up, and the
  initial accelerations are computed with the internal forces of the state;
- :func:`state_from_solver`: the state of a crashproof run in the same format (round trip, and
  the reference of the format for other codes);
- :func:`state_from_abaqus_npz`: the ``.npz`` written by ``verif/crash/pretension/extract_abq.py``
  from an Abaqus/Standard output database (shell stresses in the default shell local axes).

Pretension sections are restarted *locked*: give each
:class:`~crashproof.explicit.pretension.PretensionSection` ``mode='locked'`` and
``delta0=state.pretension[name]['delta']`` after :func:`apply_state`.

File format (version 1)
-----------------------
Root attributes: ``format = 'crashproof-state'``, ``version = 1``, ``time`` (time of the state
in the implicit run), ``source`` (free text), ``units`` (free text, e.g. ``'mm N t s'``).

======================================  ==================================================
dataset                                 content
======================================  ==================================================
``nodes/id`` (nn,) int                  node identifiers (deck numbers; 0-based indices
                                        for models without deck)
``nodes/u`` (nn, 3)                     displacements from the original reference
``nodes/v``, ``nodes/w`` (nn, 3)        velocities, angular velocities (optional; zero
                                        for a static state)
``nodes/rot`` (nn, 3)                   rotation vectors (optional; not used: the element
                                        state carries the frames)
``elements/solid/id`` (ne,)             solid element identifiers
``elements/solid/stress`` (ne, 6)       Cauchy stress, global axes, ``XX YY ZZ XY YZ ZX``
``elements/solid/epsp`` (ne,)           equivalent plastic strain (optional)
``elements/solid/hourglass`` (ne,3,4)   hourglass stresses of one-point hexahedra with
                                        physical stabilisation (optional, crashproof only)
``elements/shell/id`` (ne,)             shell element identifiers
``elements/shell/stress`` (ne, np, 6)   stress at the section points (bottom to top),
                                        global axes (``ZZ`` ignored)
``elements/shell/stress_local``         alternative: ``S11 S22 S12`` (ne, np, 3) in the
                                        default local axes of Abaqus (1: projection of the
                                        global X axis on the element plane; global Z when
                                        the normal is within 0.1 degree of X)
``elements/shell/epsp`` (ne, np)        equivalent plastic strain (optional)
``elements/shell/hourglass`` (ne, 3)    hourglass forces of the stiffness hourglass
                                        control of one-point quadrilaterals (``hgf`` of
                                        Shell4; optional, crashproof only)
``elements/beam/id`` (ne,)              beam element identifiers
``elements/beam/force_local`` (ne, 3)   axial force and shears ``N V2 V3`` in the beam
                                        local axes (Abaqus ``SF1 SF2 SF3``)
``elements/beam/moment_local`` (ne, 3)  bending moments about the local 2 and 3 axes and
                                        the torque, ``M2 M3 T`` (Abaqus ``SM1 SM2 SM3``)
``pretension/<name>/delta`` (k,)        tightening adjustment of a pretension section
``pretension/<name>/force`` (k,)        force across it
======================================  ==================================================

Element identifiers are matched with ``elem_id`` of the blocks (models read by
:func:`~crashproof.explicit.from_abaqus.model_from_abaqus` or
:func:`~crashproof.explicit.from_radioss.model_from_radioss`); blocks without ``elem_id`` are
numbered from 0 per kind in the order of ``model.blocks``. Solids: one-point blocks with a
corotational stress (:class:`~crashproof.explicit.hex8r.Hex8R`); shells: blocks with section
points (:class:`~crashproof.explicit.shell4.Shell4`, ``ShellQEPH``,
:class:`~crashproof.explicit.shell3.Shell3`); beams: :class:`~crashproof.explicit.beam.Beam`.
"""
import math

import numpy as np
import torch

__all__ = ['PreloadState', 'read_state', 'write_state', 'apply_state', 'state_from_solver',
           'state_from_abaqus_npz', 'model_node_ids', 'abaqus_shell_axes']

FORMAT = 'crashproof-state'
VERSION = 1


class PreloadState:
    r"""A state for the hand-over (see the module docstring for the fields)

    Attributes
    ----------
    nodes : dict
        ``id``, ``u`` and optionally ``v``, ``w``, ``rot`` arrays.
    elements : dict
        ``{'solid' | 'shell' | 'beam': {name: array}}``.
    pretension : dict
        ``{name: {'delta': (k,), 'force': (k,)}}``.
    attrs : dict
        ``time``, ``source``, ``units``.
    """

    def __init__(self, nodes=None, elements=None, pretension=None, attrs=None):
        self.nodes = nodes or {}
        self.elements = elements or {}
        self.pretension = pretension or {}
        self.attrs = dict(format=FORMAT, version=VERSION, time=0., source='', units='')
        self.attrs.update(attrs or {})

    def flat(self):
        r"""``{path: array}`` of all datasets"""
        out = {'nodes/' + k: v for k, v in self.nodes.items()}
        for kind, d in self.elements.items():
            out.update({'elements/%s/%s' % (kind, k): v for k, v in d.items()})
        for nm, d in self.pretension.items():
            out.update({'pretension/%s/%s' % (nm, k): v for k, v in d.items()})
        return out

    @classmethod
    def from_flat(cls, d, attrs=None):
        st = cls(attrs=attrs)
        for path, v in d.items():
            p = path.split('/')
            v = np.asarray(v)
            if p[0] == 'nodes':
                st.nodes[p[1]] = v
            elif p[0] == 'elements':
                st.elements.setdefault(p[1], {})[p[2]] = v
            elif p[0] == 'pretension':
                st.pretension.setdefault(p[1], {})[p[2]] = np.atleast_1d(v)
            elif p[0] == 'attrs':
                st.attrs[p[1]] = v.item() if v.ndim == 0 else v
        return st


def write_state(path, state):
    r"""Write ``state`` to ``path`` (``.h5``: HDF5 with gzip; ``.npz``: numpy archive)"""
    flat = state.flat()
    if str(path).endswith('.npz'):
        extra = {'attrs/%s' % k: np.asarray(v) for k, v in state.attrs.items()}
        np.savez(path, **flat, **extra)
        return
    import h5py
    with h5py.File(path, 'w') as f:
        for k, v in state.attrs.items():
            f.attrs[k] = v
        for k, v in flat.items():
            v = np.asarray(v)
            f.create_dataset(k, data=v, compression='gzip' if v.size > 64 else None)


def read_state(path):
    r"""Read a state file (``.h5`` or ``.npz``) into a :class:`PreloadState`"""
    if str(path).endswith('.npz'):
        with np.load(path) as z:
            d = {k: z[k] for k in z.files}
        return PreloadState.from_flat(d)
    import h5py
    d = {}
    with h5py.File(path, 'r') as f:
        attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()}
        if attrs.get('format') != FORMAT:
            raise ValueError('%s: not a crashproof state file' % path)
        f.visititems(lambda name, obj: d.__setitem__(name, obj[()]) if hasattr(obj, 'shape') else None)
    return PreloadState.from_flat(d, attrs)


# ------------------------------------------------------------------------------------------------
def model_node_ids(model):
    r"""Node identifiers of a model: deck numbers (Abaqus or OpenRadioss) or 0-based indices"""
    ab = getattr(model, 'abaqus', None)
    if ab is not None and getattr(ab, 'input', None) is not None:
        ids = getattr(ab.input, 'node_id', None)
        if ids is None:
            ids = getattr(ab.input, 'node_ids', None)
        if ids is not None:
            # (instance, label) pairs of AbaqusInput: the labels (a flat, part-less deck)
            return np.asarray([i[1] if isinstance(i, tuple) else i for i in ids], np.int64)
    rd = getattr(model, 'radioss', None)
    if rd is not None:
        return np.asarray(rd.deck.node_id, np.int64)
    return np.arange(getattr(model, 'nn_nodes', len(model.X0)), dtype=np.int64)


def _kind(b):
    from .beam import Beam
    if isinstance(b, Beam):
        return 'beam'
    if hasattr(b, 'Nres') and hasattr(b, 'zeta'):
        return 'shell'
    if hasattr(b, 'sig_loc') or (hasattr(b, 'conn') and np.asarray(b.conn).shape[1] == 8
                                 and hasattr(b, 'material') and not hasattr(b, 'zeta')):
        return 'solid'
    return None


def _element_map(model):
    r"""``{kind: {id: (block, row)}}``"""
    out = {}
    count = {}
    for b in model.blocks:
        k = _kind(b)
        if k is None:
            continue
        ids = getattr(b, 'elem_id', None)
        if ids is None:
            n0 = count.get(k, 0)
            ids = np.arange(n0, n0 + b.ne)
            count[k] = n0 + b.ne
        d = out.setdefault(k, {})
        for r, e in enumerate(np.asarray(ids)):
            d[int(e)] = (b, r)
    return out


def abaqus_shell_axes(xe):
    r"""Default local axes of Abaqus shells (rows ``e1, e2, n``), (ne, 3, 3)

    ``n`` from the diagonals of the element; ``e1`` the projection of the global X axis on the
    element plane, or of the global Z axis when ``n`` is within 0.1 degree of X (Abaqus Analysis
    User's Guide, "Conventions", local directions on surfaces in space); ``e2 = n x e1``.
    """
    xe = torch.as_tensor(xe)
    n = torch.linalg.cross(xe[:, 2] - xe[:, 0], xe[:, 3] - xe[:, 1])
    n = n / n.norm(dim=1, keepdim=True)
    gx = torch.zeros_like(n)
    gx[:, 0] = 1.
    gz = torch.zeros_like(n)
    gz[:, 2] = 1.
    use_z = n[:, 0].abs() > math.cos(math.radians(0.1))
    g = torch.where(use_z[:, None], gz, gx)
    e1 = g - (g * n).sum(1, keepdim=True) * n
    e1 = e1 / e1.norm(dim=1, keepdim=True)
    e2 = torch.linalg.cross(n, e1)
    return torch.stack((e1, e2, n), 1)


def state_from_abaqus_npz(path, model=None):
    r"""State from the ``.npz`` of ``verif/crash/pretension/extract_abq.py`` (Abaqus/Standard)

    The shell stresses ``S11 S22 S12`` of the Abaqus default local axes are kept as
    ``stress_local`` (converted in :func:`apply_state` with the element geometry); the
    pretension node ``U1`` and ``TF1`` go to ``pretension/bolt``.
    """
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    st = PreloadState.from_flat(d, dict(source='Abaqus/Standard odb: %s' % path))
    return st


# ------------------------------------------------------------------------------------------------
def apply_state(model, state, velocities=True, missing='error'):
    r"""Start a model from a preloaded state (call before the solver is built)

    Parameters
    ----------
    model : CrashModel
        The model of the explicit run, with the same node and element identifiers as the state.
    state : PreloadState
    velocities : bool
        Set the velocities of the state (default; zero for a static state).
    missing : {'error', 'skip'}
        State nodes that are not in the model (e.g. the pre-tension node of Abaqus, which has no
        element): ``KeyError`` (default) or left out (listed in ``hook.report['skipped_nodes']``).

    Returns
    -------
    StateHook
        The hook put in front of ``model.walls``: it sets the element state when the solver is
        set up (``hook.report`` lists the counts).

    Notes
    -----
    The reference configuration of the explicit run is the deformed configuration of the state,
    `X_0 \leftarrow X_0 + u` (Abaqus ``*IMPORT, UPDATE=YES``): the elements are set up on it, so
    their frames, lengths and volumes are those of the preloaded state and the given stresses
    are in equilibrium with it; the displacements of the explicit run are measured from it
    (``model.u_offset`` keeps `u` for output). With the stresses, the solver computes the
    initial accelerations from the internal forces (:func:`~crashproof.explicit.initial_state.
    initial_accelerations`), so a state in static equilibrium starts at rest. Contact forces are
    not part of the state (as with ``*IMPORT``): the contacts are evaluated at ``t = 0`` on the
    deformed geometry, so they find their forces again when the state carries the penetrations
    of their penalty (a state written by :func:`state_from_solver`); a state from an implicit
    run with another contact law (e.g. Abaqus/Standard) has no such penetration, and the
    clamping is lost until the contacts have penetrated (see the verification of the bolted
    joint). Friction forces that held the state (stick) are not carried and start at zero.
    """
    ids = model_node_ids(model)
    pos = {int(i): k for k, i in enumerate(ids)}
    sid = np.asarray(state.nodes['id'], np.int64)
    have = np.array([int(i) in pos for i in sid], bool)
    if not have.all() and missing != 'skip':
        raise KeyError('state nodes %s not in the model' % sid[~have][:10].tolist())
    idx = np.array([pos[int(i)] for i in sid[have]], np.int64)
    u = np.asarray(state.nodes['u'], float).reshape(-1, 3)[have]
    X0 = np.array(model.X0, float)
    X0[idx] += u
    model.X0 = X0
    off = np.zeros_like(X0)
    off[idx] = u
    model.u_offset = off
    if velocities:
        for key, att in (('v', 'v0'), ('w', 'w0')):
            if key in state.nodes:
                a = np.zeros_like(X0) if getattr(model, att) is None else np.array(getattr(model, att), float)
                a[idx] = np.asarray(state.nodes[key], float).reshape(-1, 3)[have]
                setattr(model, att, a)
    hook = StateHook(state)
    hook.skipped_nodes = sid[~have].tolist()
    model.walls.insert(0, hook)
    return hook


class StateHook:
    r"""Sets the element state of a :class:`PreloadState` when the solver is set up (in
    ``model.walls``; no action during the run)"""

    needs_cycle0 = True
    hook_first = True
    work = 0.

    def __init__(self, state):
        self.state = state
        self.report = {}

    def update_velocity(self, s, dtavg, dt=None):
        pass

    def update_acceleration(self, s, a, wd):
        pass

    def setup(self, s):
        emap = _element_map(s.model)
        st = self.state
        rep = {}
        for kind, d in st.elements.items():
            if kind not in emap:
                raise KeyError('state has %s elements, the model has none' % kind)
            m = emap[kind]
            ids = np.asarray(d['id'], np.int64)
            missing = [int(e) for e in ids if int(e) not in m]
            if missing:
                raise KeyError('%s elements %s not in the model' % (kind, missing[:10]))
            groups = {}
            for i, e in enumerate(ids):
                b, r = m[int(e)]
                groups.setdefault(id(b), (b, [], []))
                groups[id(b)][1].append(r)
                groups[id(b)][2].append(i)
            for b, rows, sel in groups.values():
                rows = np.asarray(rows)
                sel = np.asarray(sel)
                getattr(self, '_' + kind)(s, b, rows, {k: np.asarray(v)[sel] for k, v in d.items()})
            rep[kind] = len(ids)
        if getattr(self, 'skipped_nodes', None):
            rep['skipped_nodes'] = self.skipped_nodes
        self.report = rep

    # -- solids ------------------------------------------------------------------------------
    def _solid(self, s, b, rows, d):
        dev, dt = b.dev, b.dtype
        r = torch.as_tensor(rows, device=dev)
        sg = torch.as_tensor(d['stress'], dtype=dt, device=dev).reshape(-1, 6)
        S = _tensors(sg)
        E = b.E0[r] if hasattr(b, 'E0') else torch.eye(3, dtype=dt, device=dev).expand(len(r), 3, 3)
        Sl = E.transpose(1, 2) @ S @ E
        b.sig[r] = sg
        b.sig_loc[r] = _voigt(Sl)
        m = b.material
        Em, nu = float(m.E), float(m.nu)
        e = b.V0[r].abs() * ((sg[:, :3] ** 2).sum(1) - 2 * nu * (sg[:, 0] * sg[:, 1] + sg[:, 1] * sg[:, 2]
                                                                + sg[:, 0] * sg[:, 2])
                             + 2 * (1 + nu) * (sg[:, 3:] ** 2).sum(1)) / (2 * Em)
        b.eint[r] = e
        if 'epsp' in d and b.sv.shape[-1] >= 1:
            b.sv[r, 0] = torch.as_tensor(d['epsp'], dtype=dt, device=dev).reshape(-1)
        if 'hourglass' in d and hasattr(b, 'hgs'):
            b.hgs[r] = torch.as_tensor(d['hourglass'], dtype=dt, device=dev).reshape(-1, 3, 4)

    # -- shells ------------------------------------------------------------------------------
    def _shell(self, s, b, rows, d):
        from .initial_state import elastic_energy_shell
        dev, dt = b.dev, b.dtype
        r = torch.as_tensor(rows, device=dev)
        xe = s.X0[b.c[r]]
        R = b.geometry(xe)[0]
        if xe.shape[1] == 3:
            xe = torch.cat([xe, xe[:, 2:3]], 1)
        if 'stress' in d:
            Sg = torch.as_tensor(d['stress'], dtype=dt, device=dev)            # (n, np, 6)
            S = _tensors(Sg.reshape(-1, 6)).reshape(len(r), -1, 3, 3)
        else:
            Sl = torch.as_tensor(d['stress_local'], dtype=dt, device=dev)      # (n, np, 3)
            A = abaqus_shell_axes(xe)                                           # rows e1 e2 n
            T = torch.zeros(Sl.shape[:2] + (3, 3), dtype=dt, device=dev)
            T[..., 0, 0], T[..., 1, 1] = Sl[..., 0], Sl[..., 1]
            T[..., 0, 1] = T[..., 1, 0] = Sl[..., 2]
            S = torch.einsum('eji,epjk,ekl->epil', A, T, A)                     # A^T T A
        if S.shape[1] != b.N:
            raise ValueError('shell state with %d section points, block with %d' % (S.shape[1], b.N))
        L = torch.einsum('eij,epjk,elk->epil', R, S, R)                         # R S R^T
        b.sig[r] = torch.stack((L[..., 0, 0], L[..., 1, 1], L[..., 0, 1]), -1)
        tau = (b.wN[None, :, None] * torch.stack((L[..., 0, 2], L[..., 1, 2]), -1)).sum(1)
        b.tau[r] = tau
        t = b.thk[r]
        b.Nres[r] = t[:, None] * (b.wN[None, :, None] * b.sig[r]).sum(1)
        b.Mres[r] = (t * t)[:, None] * (b.wM[None, :, None] * b.sig[r]).sum(1)
        b.Qres[r] = t[:, None] * b.tau[r]
        if 'epsp' in d and b.sv.shape[-1] >= 1:
            b.sv[r, :, 0] = torch.as_tensor(d['epsp'], dtype=dt, device=dev)
        if 'hourglass' in d and hasattr(b, 'hgf'):
            b.hgf[r] = torch.as_tensor(d['hourglass'], dtype=dt, device=dev).reshape(-1, 3)
        b.eint[r] = elastic_energy_shell(b, rows)

    # -- beams -------------------------------------------------------------------------------
    def _beam(self, s, b, rows, d):
        dev, dt = b.dev, b.dtype
        r = torch.as_tensor(rows, device=dev)
        F = torch.as_tensor(d['force_local'], dtype=dt, device=dev).reshape(-1, 3)
        M = torch.as_tensor(d['moment_local'], dtype=dt, device=dev).reshape(-1, 3)
        b.F[r] = F
        # crashproof M = (torque, M about local 2, M about local 3)
        b.M[r] = torch.stack((M[:, 2], M[:, 0], M[:, 1]), 1)
        L = b.L0[r]
        e = 0.5 * L * (F[:, 0] ** 2 / (b.E * b.A[r]) + M[:, 2] ** 2 / (b.G * b.Ixx[r])
                       + M[:, 0] ** 2 / (b.E * b.Iyy[r]) + M[:, 1] ** 2 / (b.E * b.Izz[r]))
        b.eint[r] = e


def _tensors(v):
    S = torch.zeros(v.shape[0], 3, 3, dtype=v.dtype, device=v.device)
    S[:, 0, 0], S[:, 1, 1], S[:, 2, 2] = v[:, 0], v[:, 1], v[:, 2]
    S[:, 0, 1] = S[:, 1, 0] = v[:, 3]
    S[:, 1, 2] = S[:, 2, 1] = v[:, 4]
    S[:, 0, 2] = S[:, 2, 0] = v[:, 5]
    return S


def _voigt(S):
    return torch.stack((S[:, 0, 0], S[:, 1, 1], S[:, 2, 2], S[:, 0, 1], S[:, 1, 2], S[:, 0, 2]), 1)


# ------------------------------------------------------------------------------------------------
def state_from_solver(solver, source='crashproof'):
    r"""The current state of a solver as a :class:`PreloadState`

    Displacements include ``model.u_offset`` (a run started by :func:`apply_state`); shell
    stresses in global axes at the section points; beam resultants in the beam local axes;
    the adjustment and force of the pretension sections in ``model.walls``. Ghost nodes of
    pretension sections are left out (they are created again by the sections).
    """
    s = solver
    m = s.model
    ids = model_node_ids(m)
    nn0 = len(ids)
    u = s.u.detach().cpu().numpy()[:nn0].copy()
    off = getattr(m, 'u_offset', None)
    if off is not None:
        u += np.asarray(off)[:nn0]
    nodes = dict(id=ids, u=u, v=s.v.detach().cpu().numpy()[:nn0].copy(),
                 w=s.w.detach().cpu().numpy()[:nn0].copy())
    elements = {}
    counts = {}
    for b in m.blocks:
        k = _kind(b)
        if k is None:
            continue
        eid = getattr(b, 'elem_id', None)
        if eid is None:
            n0 = counts.get(k, 0)
            eid = np.arange(n0, n0 + b.ne)
            counts[k] = n0 + b.ne
        d = elements.setdefault(k, {})
        if k == 'solid':
            new = dict(id=np.asarray(eid), stress=b.sig.detach().cpu().numpy())
            if b.sv.shape[-1] >= 1:
                new['epsp'] = b.sv[:, 0].detach().cpu().numpy()
            if hasattr(b, 'hgs'):
                new['hourglass'] = b.hgs.detach().cpu().numpy()
        elif k == 'shell':
            xe = (s.X0 + s.u)[b.c]
            R = b.geometry(xe)[0]
            sg = b.sig
            L = torch.zeros(sg.shape[:2] + (3, 3), dtype=sg.dtype, device=sg.device)
            L[..., 0, 0], L[..., 1, 1] = sg[..., 0], sg[..., 1]
            L[..., 0, 1] = L[..., 1, 0] = sg[..., 2]
            L[..., 0, 2] = L[..., 2, 0] = b.tau[:, None, 0]
            L[..., 1, 2] = L[..., 2, 1] = b.tau[:, None, 1]
            G = torch.einsum('eji,epjk,ekl->epil', R, L, R)                   # R^T L R
            v6 = torch.stack((G[..., 0, 0], G[..., 1, 1], G[..., 2, 2], G[..., 0, 1], G[..., 1, 2],
                              G[..., 0, 2]), -1)
            new = dict(id=np.asarray(eid), stress=v6.detach().cpu().numpy())
            if b.sv.shape[-1] >= 1:
                new['epsp'] = b.sv[..., 0].detach().cpu().numpy()
            # zeros for shells without stiffness hourglass forces (keeps the rows aligned)
            new['hourglass'] = (b.hgf.detach().cpu().numpy() if hasattr(b, 'hgf')
                                else np.zeros((b.ne, 3)))
        else:
            M = b.M
            new = dict(id=np.asarray(eid), force_local=b.F.detach().cpu().numpy(),
                       moment_local=torch.stack((M[:, 1], M[:, 2], M[:, 0]), 1).detach().cpu().numpy())
        for key, v in new.items():
            d[key] = np.concatenate([d[key], v]) if key in d else v
    pre = {}
    for w in m.walls:
        if hasattr(w, 'cut') and hasattr(w, 'delta'):
            pre[w.name] = dict(delta=w.delta.detach().cpu().numpy(), force=w.T.detach().cpu().numpy())
    return PreloadState(nodes, elements, pre, dict(time=float(s.t), source=source))
