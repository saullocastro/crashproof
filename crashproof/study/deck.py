r"""
Decks with named placeholders (:mod:`crashproof.study.deck`)
============================================================

An Abaqus or OpenRadioss deck becomes the model of a study when numbers in it are replaced by ``{name}``::

    *SHELL SECTION, ELSET=TUBE, MATERIAL=AL
    {t}, 5

In the fixed fields of an OpenRadioss deck the placeholder must fill the width that the number may use: spaces inside the braces count,
``{t                 }`` is a field of 20 characters. ``{t:.3f}`` gives a number format.
"""
import os
import re

__all__ = ['placeholders', 'fill', 'write_decks']

_FIELD = re.compile(r'\{\s*([A-Za-z_]\w*)\s*(?::([^{}\s]*)\s*)?\}')


def _comment(line, fixed):
    return line.startswith('#') and not line.startswith('#include') if fixed else line.startswith('**')


def placeholders(text, fixed=False):
    r"""Names of the placeholders of a deck, comment lines left out

    Parameters
    ----------
    text : str
        The deck.
    fixed : bool
        OpenRadioss deck (comments start with ``#``), else Abaqus (``**``). Default False.

    Returns
    -------
    set of str
    """
    return {m.group(1) for ln in text.splitlines() if not _comment(ln, fixed) for m in _FIELD.finditer(ln)}


def _number(x, width):
    r"""Shortest text of ``x`` that keeps it, or the most precise one that fits ``width``"""
    if isinstance(x, (str, int)) and not isinstance(x, bool):
        s = str(x)
        if len(s) > width:
            raise ValueError('%s does not fit a field of %d characters' % (s, width))
        return s
    x = float(x)
    for s in [repr(x)] + ['%.*g' % (p, x) for p in range(16, 3, -1)]:
        if len(s) <= width and abs(float(s) - x) <= 1e-4 * abs(x):
            return s
    raise ValueError('%r does not fit a field of %d characters with 4 digits: widen the placeholder' % (x, width))


def fill(text, values, fixed=False):
    r"""Deck with the placeholders replaced

    Parameters
    ----------
    text : str
        The deck.
    values : dict
        ``{name: number or str}``.
    fixed : bool
        OpenRadioss deck: each number takes exactly the width of its placeholder, to the right. Default False: Abaqus, free
        format.

    Returns
    -------
    str
        The deck.

    Raises
    ------
    KeyError
        For a placeholder without a value.
    ValueError
        For a number that does not fit its field.
    """
    def put(m):
        name, fmt = m.group(1), m.group(2)
        if name not in values:
            raise KeyError('no parameter for the placeholder {%s}' % name)
        w = len(m.group(0)) if fixed else 10 ** 6
        s = format(values[name], fmt) if fmt else _number(values[name], w)
        if len(s) > w:
            raise ValueError('{%s}: %s does not fit a field of %d characters' % (name, s, w))
        return s.rjust(w) if fixed else s
    return ''.join(ln if _comment(ln, fixed) else _FIELD.sub(put, ln) for ln in text.splitlines(True))


def write_decks(files, values, folder):
    r"""Write the decks of one design

    Parameters
    ----------
    files : list of str
        The main deck and all files that it includes; OpenRadioss: starter, engine. Files without placeholders are copied.
    values : dict
        Parameters of the design; each must have a placeholder.
    folder : str
        Folder of the new files (made if needed).

    Returns
    -------
    str
        The main deck of the design.

    Raises
    ------
    KeyError
        For a placeholder without a parameter.
    ValueError
        For a parameter without a placeholder (it would have no effect), an included file that is not in
        ``files``, or two files with the same name.
    """
    names = [os.path.basename(f) for f in files]
    if len(set(names)) != len(names):
        raise ValueError('deck files with the same name: %s' % names)
    os.makedirs(folder, exist_ok=True)
    used = set()
    for f in files:
        with open(f, encoding='latin-1', newline='') as g:
            text = g.read()
        fixed = f.lower().endswith('.rad')
        used |= placeholders(text, fixed)
        for m in re.finditer(r'(?im)^(?:\*include\b.*?input\s*=\s*|#include\s+)["\']?([^"\'\r\n,]+)', text):
            if os.path.basename(m.group(1).strip()) not in names or os.path.dirname(m.group(1).strip()):
                raise ValueError('%s includes %s: list this file in the study too, in the same folder' % (f, m.group(1).strip()))
        with open(os.path.join(folder, os.path.basename(f)), 'w', encoding='latin-1', newline='') as g:
            g.write(fill(text, values, fixed))
    if set(values) - used:
        raise ValueError('parameters without a placeholder in the deck: %s' % sorted(set(values) - used))
    return os.path.join(folder, names[0])
