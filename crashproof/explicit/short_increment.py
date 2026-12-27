r"""
What sets the time increment, and a warning when it becomes very short (:mod:`crashproof.explicit.short_increment`)
===================================================================================================================

An explicit run whose increment falls towards zero never ends, and the energies do not show why. :func:`governing` names the
element, joint, contact or node that sets the increment. The solver calls it once, when the increment has fallen below
:data:`SHORT` of the first one, warns, and keeps the answer in ``solver.short_increment``
(:class:`~crashproof.explicit.agent_output.AgentOutput` writes it to the run folder). ``python -m
crashproof.explicit.short_increment DECK_0000.rad`` prints the increment of a deck and its cause while it runs.
"""
import math
import warnings

import numpy as np
import torch

__all__ = ['SHORT', 'ShortIncrement', 'governing']

#: Fraction of the first increment below which the solver warns (Notes of :class:`ShortIncrement`)
SHORT = 0.01

_ADVICE = dict(
    element='The element is very small or badly deformed. Delete such elements (crashproof.explicit.failure.TimeStepErosion, or a failure '
            'criterion of the material), scale the mass (model.dt_min_target or model.ams), or mesh this place more coarsely.',
    joint='Its stiffness or damping is high for the mass of its nodes. Lower them, join heavier nodes, or add mass there (model.added_mass).',
    contact='The contact is stiff for the mass of the nodes that it holds, or a node is close to the end of the gap. Use a softer contact '
            '(stfac), a larger gap, or contact mass scaling (NodalContactMassScaling).',
    damping='Stiffness damping (beta) shortens the increment when beta is not small against it. Lower beta.',
    ams='The elements without added mass or the contacts in reach limit the increment. Scale all blocks (AMS, blocks) or use a softer '
        'contact (stfac).')


def _part(b, i, info):
    r"""Name of the part of block ``b``, number ``i`` of the model, for a message"""
    pid = getattr(b, 'part_id', None)
    kind = type(b).__name__.replace('Fused', '', 1)
    if pid is not None:
        title = ((getattr(getattr(info, 'deck', None), 'parts', None) or {}).get(int(pid)) or {}).get('title') or ''
        return 'part %d%s (%s)' % (int(pid), ' "%s"' % title.strip() if title.strip() else '', kind)
    label = getattr(b, 'abaqus_label', None) or getattr(b, 'name', None)
    return '%sblock %d of model.blocks (%s)' % ('"%s", ' % (label,) if label else '', i, kind)


def _node(n, info):
    ids = getattr(getattr(info, 'deck', None), 'node_id', None)
    return 'node %d' % int(ids[n]) if ids is not None and n < len(ids) else 'node %d (0-based)' % n


def _heaviest(c, m):
    r"""Node with the largest interface stiffness over mass of the contact ``c`` in the last increment, ``-1`` if none"""
    k = getattr(c, 'stifn', None)
    if k is None or len(k) != len(m):
        return -1
    q = torch.where(m > 0, k.to(m.dtype) / m.clamp_min(1e-300), torch.zeros_like(m))
    return int(q.argmax()) if len(q) and float(q.max()) > 0 else -1


def governing(solver):
    r"""What sets the time increment of the last evaluation

    Parameters
    ----------
    solver : CrashSolver
        The solver, after at least one increment; of a batch, the view of a design. In a decomposed run all processes must call
        the function together, and get the same answer.

    Returns
    -------
    dict
        ``kind`` (``'element'``, ``'joint'``, ``'contact'``, ``'node'`` or ``'none'``), ``dt`` (its time step times the safety factor,
        in the time unit of the model), ``what`` (text), ``advice`` (text) and, where they apply, ``block`` (number in ``model.blocks``),
        ``part`` (text), ``element`` (row in the block), ``element_id`` (number in the deck), ``node`` (0-based) and ``contact`` (name).
        ``reduced_by``: hooks that shorten this step to less than half (damping).

    Notes
    -----
    The solver takes the smallest of the time steps of the elements and joints, `\Delta t_e`, of the nodes, `\sqrt{2 m / k}`
    (``model.dt_nodal``), and of the contacts, times the safety factor. The function compares the same values. At a node the
    part of the interfaces in the stiffness, `k^c / k`, tells whether the contact or the elements are the cause (above one
    half: the contact).
    """
    m = getattr(solver, 'global_model', solver.model)
    info, f = getattr(m, 'radioss', None), solver.model.dt_factor
    ams, best = solver._dt_ams(), dict(kind='none', dt=math.inf, what='no element, node or contact', advice='')
    for i, b, rows, x in solver._dt_sources():
        if x is None or not x.numel():
            continue
        e = int(x.argmin())
        d = float(x[e]) * f
        if not d < best['dt']:
            continue
        e = e if rows is None else int(rows[e])
        ids, joint = getattr(b, 'elem_id', None), bool(getattr(b, 'dt_of_others', False)) or type(b).__name__.endswith('Type2Rupture')
        ids = None if ids is None or len(ids) <= e else int(ids[e])
        name = 'element %d' % ids if ids is not None else 'element %d (0-based)' % e
        best = dict(kind='joint' if joint else 'element', dt=d, block=i, part=_part(b, i, info), element=e, element_id=ids,
                    what='%s of %s' % (name, _part(b, i, info)), advice=_ADVICE['joint' if joint else 'element'])
    nod = solver.nodal_dt
    dn, n = (math.inf, -1) if nod is None else nod.where(solver, [solver._dt_last[i] for i in nod.blocks])
    if dn * f < best['dt']:
        best = dict(kind='node', dt=dn * f, node=n, what=_node(n, info), advice=_ADVICE['element'])
        owner = next(((i, b) for i, b in enumerate(m.blocks) if n in np.asarray(getattr(b, 'conn', ()))), None)
        if owner is not None:
            best.update(block=owner[0], part=_part(owner[1], owner[0], info))
            best['what'] += ' of %s' % best['part']
        share = nod.contact_share(solver) if hasattr(nod, 'contact_share') else None
        if share is None:
            best['advice'] += ' If a contact holds the node: ' + _ADVICE['contact']
        elif share > 0.5:
            best['advice'] = _ADVICE['contact']
            best['what'] += ', %.0f %% of its stiffness from contacts' % (100. * share)
    contacts, mass = solver._dt_contacts()
    if ams is not None and getattr(ams, 'dt_touch', math.inf) < best['dt']:                 # before the pairs touch
        k = sum(c.touch_stiffness(solver) for c in contacts if hasattr(c, 'touch_stiffness'))
        n = int(torch.where(mass > 0, k / mass.clamp_min(1e-300), torch.zeros_like(mass)).argmax()) if isinstance(k, torch.Tensor) else -1
        best = dict(kind='contact', dt=float(ams.dt_touch), contact='', what='the contacts in reach' + (', most at %s' % _node(n, info) if n >= 0 else ''))
        contacts = []
    for c in contacts:
        d = float(c.stable_dt()) * f if hasattr(c, 'stable_dt') else math.inf
        if d < best['dt']:
            c = getattr(c, 'contact', c) if not hasattr(c, 'stifn') else c           # a gated contact
            name = getattr(c, 'name', None) or type(c).__name__
            n = _heaviest(c, mass)
            best = dict(kind='contact', dt=d, contact=str(name), what='contact %s (%s)' % (name, type(c).__name__.replace('Fused', '', 1)),
                        advice=_ADVICE['contact'])
            if n >= 0:
                best.update(node=n, what=best['what'] + ', most at %s' % _node(n, info))
    best = solver._dt_agree(best)
    if ams is not None:                                        # the scaled elements do not set the increment with their own step
        best['advice'] = _ADVICE['ams']
    now = float(solver.dt)
    hooks = [type(w).__name__ for w in m.walls if hasattr(w, 'limit_dt')]
    if hooks and ams is None and now < 0.5 * best['dt']:
        best.update(reduced_by=hooks, advice=_ADVICE['damping'])
        best['what'] += ', reduced %.3g times by %s' % (best['dt'] / now, ', '.join(hooks))
    return best


class ShortIncrement:
    r"""The warning about a very short increment

    Parameters
    ----------
    first : float
        First increment of the run, in the time unit of the model.

    Attributes
    ----------
    limit : float
        Increment below which :meth:`report` is due, :data:`SHORT` times ``first``; 0 after the report.
    found : dict or None
        The report: that of :func:`governing` with ``time``, ``increment``, ``dt``, ``dt_first`` and ``message``.

    Notes
    -----
    **When.** In the default mode the solver compares every increment with :attr:`limit`. In the device-time mode the host reads the
    increment only at its regular looks, and compares there: no further synchronisation, and the warning comes some increments later.

    **Why one per cent.** Folding shells and stiff contacts shorten the increment of a sound crash run too. In the crash boxes and tubes of
    the verification it stays above the values listed in :doc:`/explicit_integration`, all well above :data:`SHORT`, which is also the
    limit of the check ``dt_drop`` of the run folder (:mod:`crashproof.results.metrics`).
    """

    restart_state = False           # a restarted run compares with the same first increment and may warn again

    def __init__(self, first):
        self.first = float(first)
        self.limit = SHORT * self.first if math.isfinite(self.first) else 0.
        self.found = None

    def report(self, solver, dt):
        r"""Warn, and keep the cause in :attr:`found` and thereby in ``solver.short_increment``

        Parameters
        ----------
        solver : CrashSolver
            The solver, or the view of a design in a batch.
        dt : float
            The increment, in the time unit of the model.
        """
        self.limit = 0.
        g = governing(solver)
        t, inc = float(solver.t), int(solver.inc)
        text = 'the time increment has fallen to %.3g, %.2g %% of the first one (%.3g), at t = %.4g (increment %d). It is set by %s. %s' % (
            dt, 100. * dt / self.first, self.first, t, inc, g['what'], g['advice'])
        name = getattr(solver, 'name', None)
        if name:
            text = 'design %s: %s' % (name, text)
        self.found = dict(g, governing_dt=g['dt'], time=t, increment=inc, dt=float(dt), dt_first=self.first, message=text)
        if getattr(solver, 'rank', 0) == 0:
            warnings.warn(text, RuntimeWarning, stacklevel=3)


def main(argv=None):
    r"""Command line: run a Radioss deck and print the increment and its cause

    Parameters
    ----------
    argv : list of str, optional
        Arguments. Default ``None``: those of the command.
    """
    import argparse

    from .from_radioss import model_from_radioss
    from .solver import CrashSolver
    ap = argparse.ArgumentParser(prog='python -m crashproof.explicit.short_increment', description=main.__doc__.split('\n')[0])
    ap.add_argument('starter', help='starter deck, NAME_0000.rad')
    ap.add_argument('--every', type=int, default=100, help='increments between two lines (default 100; a new cause is always printed)')
    ap.add_argument('--increments', type=int, default=0, help='stop after this number (default: run to the end)')
    a = ap.parse_args(argv)
    s = CrashSolver(model_from_radioss(a.starter, strict=False))
    old = None
    while s.t < s.model.T * (1 - 1e-12) and not s.stop and not 0 < a.increments <= s.inc:
        s.step()
        g = governing(s)
        key = (g['kind'], g.get('block'), g.get('contact'))
        if key != old or s.inc % a.every == 0:
            old = key
            print('%8d  t %.5e  dt %.4e  %.4f of the first  %s' % (s.inc, s.t, s.dt_prev, s.dt / s._short.first, g['what']), flush=True)


if __name__ == '__main__':
    main()
