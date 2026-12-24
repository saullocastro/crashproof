r"""
Unit systems of the run folders (:mod:`crashproof.results.units`)
=================================================================

crashproof computes in the consistent units of its input (an OpenRadioss deck gives mass,
length and time units in ``/BEGIN``; the coupon decks are in tonne, mm, s). Every quantity of a
run folder carries a *dimension* (``'energy'``, ``'force'``, ...) and the unit string that this
dimension has in the unit system of the run (``'mJ'``, ``'N'``, ...). :func:`unit_system` derives
the unit names of all dimensions from the three base units; a combination without a common
name is written as a product of the base units (``'g*mm/ms^2'``), and a run without declared
units writes ``'model'`` (consistent units of the input, not named).
"""

_MASS = {'kg': 1., 'g': 1e-3, 'mg': 1e-6, 't': 1e3, 'tonne': 1e3, 'Mg': 1e3, 'lb': 0.45359237}
_LENGTH = {'m': 1., 'cm': 1e-2, 'mm': 1e-3, 'um': 1e-6, 'km': 1e3, 'in': 0.0254, 'ft': 0.3048}
_TIME = {'s': 1., 'ms': 1e-3, 'us': 1e-6, 'mus': 1e-6, 'ns': 1e-9, 'min': 60., 'h': 3600.}

_NAMED = {
    'force': {1.: 'N', 1e3: 'kN', 1e-3: 'mN', 1e6: 'MN'},
    'energy': {1.: 'J', 1e-3: 'mJ', 1e3: 'kJ', 1e6: 'MJ'},
    'stress': {1.: 'Pa', 1e3: 'kPa', 1e6: 'MPa', 1e9: 'GPa'},
    'velocity': {1.: 'm/s', 1e-3: 'mm/s', 1e3: 'km/s'},
    'power': {1.: 'W', 1e3: 'kW', 1e-3: 'mW'},
}

#: dimensions of the quantities: (exponents of mass, length, time), description
DIMENSIONS = {
    'time': ((0, 0, 1), 'time'),
    'length': ((0, 1, 0), 'length, displacement'),
    'mass': ((1, 0, 0), 'mass'),
    'velocity': ((0, 1, -1), 'velocity'),
    'acceleration': ((0, 1, -2), 'acceleration'),
    'force': ((1, 1, -2), 'force'),
    'moment': ((1, 2, -2), 'moment (force times length)'),
    'energy': ((1, 2, -2), 'energy, work'),
    'power': ((1, 2, -3), 'power'),
    'stress': ((1, -1, -2), 'stress, pressure'),
    'impulse': ((1, 1, -1), 'impulse (time integral of a force), momentum'),
    'angular_impulse': ((1, 2, -1), 'time integral of a moment'),
    'density': ((1, -3, 0), 'mass density'),
    'angle': (None, 'angle, rotation (rad)'),
    'angular_velocity': ((0, 0, -1), 'angular velocity (rad per time unit)'),
    'strain': (None, 'strain (dimensionless)'),
    'ratio': (None, 'dimensionless ratio'),
    'percent': (None, 'percent'),
    'count': (None, 'count (integer)'),
    'wall_time': (None, 'wall-clock seconds'),
    'none': (None, 'no unit'),
    'temperature': (None, 'temperature (the unit of the input; K in Abaqus and OpenRadioss decks)'),
}

_FIXED = {'angle': 'rad', 'strain': '1', 'ratio': '1', 'percent': '%', 'count': '1', 'wall_time': 's',
          'none': '', 'temperature': 'K'}


def _key(x):
    return float('%.6g' % x)


def _product(e, names):
    num, den = [], []
    for n, k in zip(names, e):
        if k == 0:
            continue
        (num if k > 0 else den).append(n if abs(k) == 1 else '%s^%d' % (n, abs(k)))
    s = '*'.join(num) or '1'
    if den:
        s += '/' + ('*'.join(den) if len(den) == 1 else '(' + '*'.join(den) + ')')
    return s


def unit_system(mass=None, length=None, time=None):
    r"""Unit names of all :data:`DIMENSIONS` for the base units ``mass``, ``length``, ``time``

    Parameters
    ----------
    mass, length, time : str or None
        Base units (``'kg'``, ``'g'``, ``'t'`` or ``'tonne'``; ``'m'``, ``'mm'``; ``'s'``, ``'ms'``,
        ``'us'``). ``None`` for all three: units of the input, not declared.

    Returns
    -------
    dict
        ``{'system': {'mass', 'length', 'time'}, 'units': {dimension: unit string}}``.

    Notes
    -----
    A derived unit is named when its factor to SI is that of a common unit (e.g. tonne, mm, s
    give ``force: 'N'``, ``energy: 'mJ'``, ``stress: 'MPa'``); otherwise it is the product of
    the base units. Unknown base unit names are kept and used in the products.
    """
    if not (mass or length or time):
        return {'system': {'mass': None, 'length': None, 'time': None, 'declared': False},
                'units': {d: _FIXED.get(d, 'model') for d in DIMENSIONS}}
    base = (mass or '?', length or '?', time or '?')
    f = (_MASS.get(base[0]), _LENGTH.get(base[1]), _TIME.get(base[2]))
    out = {}
    for d, (e, _) in DIMENSIONS.items():
        if e is None:
            out[d] = _FIXED[d]
            continue
        if d == 'mass':
            out[d] = base[0]
            continue
        if d == 'length':
            out[d] = base[1]
            continue
        if d == 'time':
            out[d] = base[2]
            continue
        if d in ('moment', 'impulse', 'angular_impulse'):     # named from the force unit
            out[d] = {'moment': '%s*%s' % (out['force'], base[1]),
                      'impulse': '%s*%s' % (out['force'], base[2]),
                      'angular_impulse': '%s*%s*%s' % (out['force'], base[1], base[2])}[d]
            continue
        name = None
        if None not in f:
            fac = f[0] ** e[0] * f[1] ** e[1] * f[2] ** e[2]
            name = _NAMED.get(d, {}).get(_key(fac))
        out[d] = name or _product(e, base)
    return {'system': {'mass': base[0], 'length': base[1], 'time': base[2], 'declared': True},
            'units': out}


def radioss_units(deck):
    r"""Unit system of an OpenRadioss starter deck, or undeclared

    The ``/BEGIN`` input units; when that card is blank (no input-to-work conversion is
    possible), the work units, in which the deck values then are.

    Parameters
    ----------
    deck : crashproof.radioss.RadiossDeck
        The starter deck.

    Returns
    -------
    dict
        As :func:`unit_system`.
    """
    u = getattr(deck, 'units', None) or {}

    def card(key):
        return (tuple((x or '').strip() for x in u.get(key, ('', '', ''))) + ('', '', ''))[:3]

    m, l, t = card('input')
    if not (m or l or t):
        m, l, t = card('work')
    if not (m or l or t):
        return unit_system()
    return unit_system(m or None, l or None, t or None)
