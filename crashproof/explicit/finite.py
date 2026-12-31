r"""
Numbers that are not finite (:mod:`crashproof.explicit.finite`)
================================================================

An infinite number or one that is not a number (nan) in the input of a model spreads through the forces to all nodes, and the run
may still look healthy: the elements at the node are deleted, the increment follows from the others, and the end time is reached.
:func:`check_input` therefore looks at the numbers of a model once, in the set-up of the solver, and :func:`check_energies` at the
energies whenever a run writes an output. Neither is called in an increment.
"""
import math
import types

import numpy as np
import torch

#: attributes that may be infinite: limits that are never reached. With the classes for which it holds, or ``None``: all classes
UNLIMITED = {
    # no failure strain or strain of softening
    'eps_max': None, 'eps_f': None, 'eps_t': None, 'eps_m': None, 'eps_c': None, 'eps_t1': None, 'eps_t2': None,
    'et': ('TsaiWuCompSh',), 'em': ('TsaiWuCompSh',), 'ef': ('TsaiWuCompSh',),
    # no largest flow stress or plastic work, no filter of the strain rate, no softening by heat, a yield stress that is never reached
    'sig_max': None, 'fmax': ('TsaiWuCompSh',), 'wpmax': ('TsaiWuCompSh',), 'fcut': None, 't_melt': None,
    'ya': ('Beam',), 'A': ('SwiftHardening',),
    # a mode of a ply that never starts, or starts and does not soften; a metal that starts to damage and does not soften
    'XT': None, 'XC': None, 'YT': None, 'YC': None, 'SL': None, 'ST': None, 'Gc': ('PlyDamage',), 'c0': ('CockcroftLathamFailure',),
    'value': ('DamageEvolution',),
    # connections that do not break
    'fn_max': None, 'fs_max': None, 'mr_max': None, 'mt_max': None, 'dn_max': ('TiedType2Rupture',), 'dt_max': ('TiedType2Rupture',),
    'dmin': ('SpringLaw', '_Law'), 'dmax': ('SpringLaw', '_Law'),
    # no largest gap; damping, contact and pretension without end
    'gap_max': None, 'gap_max_s': None, 'gap_max_m': None, 'tstop': None, 't_lock': ('PretensionSection',),
}
_CONTACT = ('_Interface',)
#: results kept on the objects of a model, no input: attribute and the classes that have it. A model may be used again after a run, also
#: after one that failed; energies that stay not finite then stop the new run (:func:`check_energies`)
RESULTS = {
    **{k: _CONTACT for k in ('energy', 'efric', 'wfric', 'wfric_ee', 'edamp', 'edamp_ee', 'eelastic', 'eelastic_ee', 'dt_contact',
                             'fn_sum', 'ft_sum', 'impulse_n', 'impulse_t')},
    'step': ('Motion',), 'far': ('Motion',), '_bounds': ('Motion',),
    '_work': ('Pressure', 'RigidWallPlane'), '_force': ('Pressure',), '_area': ('Pressure',), '_m_contact': ('RigidWallPlane',),
    '_vnw': ('RigidWallPlane',), '_wk': ('_NodalControl', 'PretensionSection'), '_kep': ('KineticRelaxation',),
    '_tlk': ('PretensionSection',), 'ke': ('RigidBody', 'RBE2'), 'work': ('AMS',), 'dt_touch': ('AMS',),
    'force': ('TiedType2',), 'impulse': ('TiedType2',), '_fn_ft': ('TiedType2',),
}
_FIELDS = ('X0', 'v0', 'w0', 'added_mass', 'T', 'dt_factor', 'dt_min_target', 'loads', 'prescribed', 'blocks', 'rigid', 'contacts',
           'walls', 'ams')
_LEAVES = (str, bytes, bool, int, np.integer, np.bool_, type(None), type, types.ModuleType, types.MethodType, types.BuiltinFunctionType,
           torch.Tensor)


class NotFiniteError(FloatingPointError):
    r"""The energies of a run are not finite (:func:`check_energies`)"""


def _listed(table, owner, name):
    r"""Whether ``table`` has the attribute ``name`` for the class of ``owner``"""
    if name not in table:
        return False
    c = table[name]
    return c is None or any(k.__name__ in c for k in type(owner).__mro__)


def _bad(x, owner, name):
    r"""Index of the first number of the array ``x`` that is refused, or ``None``"""
    ok = np.isfinite(x)
    if ok.all():
        return None
    if _listed(RESULTS, owner, name[4:] if name.startswith('_dv_') else name):         # _dv_: as a compiled contact keeps them
        return None
    if _listed(UNLIMITED, owner, name):
        ok |= np.isinf(x)
    return None if ok.all() else tuple(int(i) for i in np.argwhere(~ok)[0])


def _search(path, x, owner, name, seen):
    r"""``(path, index, value)`` of the first number below ``x`` that is refused, or ``None``"""
    if isinstance(x, _LEAVES):
        return None
    if isinstance(x, (float, np.floating)):
        return None if _bad(np.asarray(x), owner, name) is None else (path, (), float(x))
    if isinstance(x, np.ndarray) and x.dtype.kind != 'O':
        i = _bad(x, owner, name) if x.dtype.kind in 'fc' else None
        return None if i is None else (path, i, x[i])
    if id(x) in seen:
        return None
    seen[id(x)] = x                                            # kept: the number of an object that is freed is given again
    if isinstance(x, np.ndarray):
        parts = (('%s%s' % (path, list(i)), y, owner, name) for i, y in np.ndenumerate(x))
    elif isinstance(x, (list, tuple)):
        if x and all(type(y) in (float, int) for y in x):      # a long list of numbers: as an array
            i = _bad(np.asarray(x, float), owner, name)
            return None if i is None else (path, i, x[i[0]])
        parts = (('%s[%d]' % (path, i), y, owner, name) for i, y in enumerate(x))
    elif isinstance(x, dict):
        parts = (('%s[%r]' % (path, k), y, owner, k if isinstance(k, str) else name) for k, y in x.items())
    elif isinstance(x, types.FunctionType):                    # a limit or curve kept in a function
        cells = zip(x.__code__.co_freevars, x.__closure__ or ())
        parts = ((path + '.' + k, c.cell_contents, x, k) for k, c in cells if k != 'self')
    elif hasattr(x, 'after_step') or hasattr(x, 'next_dt') or not hasattr(x, '__dict__'):
        return None                                            # a sensor (its times are infinite until it switches), a solver
    else:
        parts = (('%s.%s' % (path, k), y, x, k) for k, y in list(x.__dict__.items()))
    for q in parts:
        bad = _search(*q, seen)
        if bad is not None:
            return bad
    return None


def check_input(model, name=''):
    r"""Refuse a model with a number that is not finite

    Parameters
    ----------
    model : CrashModel
        The model, before the set-up of its solver.
    name : str, optional
        Name of the design in a batch, for the message.

    Raises
    ------
    ValueError
        A coordinate, initial velocity, added mass, load, amplitude, prescribed motion, thickness or constant of a section, material,
        contact, wall, tie or other hook is nan or infinite. The message names the array and the index of the first such number.

    Notes
    -----
    All numbers and NumPy arrays below the listed fields of the model are looked at, through lists, dictionaries, objects and the
    variables of functions. Tensors are the state of a solver, not input. Limits that are infinite on purpose are accepted
    (:data:`UNLIMITED`): no failure strain, no release of a tie, a damping without end. Results of an earlier run
    (:data:`RESULTS`) are not looked at.
    """
    seen = {}
    for k in _FIELDS:
        bad = _search('model.' + k, getattr(model, k, None), model, k, seen)
        if bad is not None:
            path, i, x = bad
            where = '' if not i else ' at index %s' % (i[0] if len(i) == 1 else list(i))
            hint = ''
            if k in ('X0', 'v0', 'w0') and len(i) == 2:
                hint = ' (node %d, component %d)' % i
            raise ValueError('%s%s is %s%s%s: the input of a model must be finite' % (
                'design %s: ' % name if name else '', path, x, where, hint))


def check_energies(E, t, inc):
    r"""Stop a run whose energies are not finite

    Parameters
    ----------
    E : dict
        Energies ``{name: float}``.
    t : float
        Time.
    inc : int
        Increment.

    Raises
    ------
    NotFiniteError
        One of the energies is nan or infinite.

    See Also
    --------
    check_solver : The same for the state of a solver.
    """
    bad = ['%s = %s' % (k, v) for k, v in E.items() if not math.isfinite(v)]
    if bad:
        raise NotFiniteError('energies not finite at t = %g (increment %d): %s' % (t, inc, ', '.join(bad)))


def check_solver(solver):
    r""":func:`check_energies` for the present state of a solver; in a decomposed run all processes stop (collective)

    Parameters
    ----------
    solver : CrashSolver
        The solver, between two increments.

    Notes
    -----
    In the device-time mode the energies are read from the device once per increment, however often they are asked for.
    """
    E = solver.E
    bad = not all(math.isfinite(v) for v in E.values())
    if solver._any(bad):
        check_energies(E, solver.t, solver.inc)
        raise NotFiniteError('energies not finite at t = %g (increment %d), in another process' % (solver.t, solver.inc))
