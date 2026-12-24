r"""
Audit of the documentation levels 1 and 2 (``tools/doc_audit.py``)
=================================================================

Static check of the docstrings of ``crashproof/`` and ``tests/`` and of the comment blocks of
``csrc/`` against the rules of ``doc/source/documentation_levels.rst``. The sources are parsed,
never imported, so the audit needs neither torch nor a compiled extension::

    python tools/doc_audit.py                        # table of the gaps per group
    python tools/doc_audit.py --per-module           # table per module
    python tools/doc_audit.py --list crashproof/explicit/contact.py
    python tools/doc_audit.py --json gaps.json

Each gap has a ``kind``. The hard kinds (:data:`HARD`) are facts read from the source; the others
are heuristics that need a reader:

================  ====  =====================================================================
kind              hard  meaning
================  ====  =====================================================================
missing           yes   public module, class, function or method without docstring
mismatch          yes   names or order of ``Parameters`` differ from the signature
no_summary        no    the first paragraph is empty or longer than three lines
no_parameters     no    arguments without ``Parameters`` (nor ``Attributes`` of the same names)
no_units          no    parameter named as a physical quantity without unit or shape
no_notes          no    class of a formulation module without ``Notes``
no_references     no    idem without ``References``, and its ``Notes`` link to no other object
theory_summary    no    equation or citation before the first section (modules: display equations)
c_no_comment      no    C++ or CUDA function without a comment block above it
c_no_notes        no    kernel whose comment block has no ``Notes:``
c_no_references   no    kernel whose comment block has no ``References:``
================  ====  =====================================================================
"""
import argparse
import ast
import inspect
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HARD = ('missing', 'mismatch')
KINDS = ('missing', 'mismatch', 'no_summary', 'no_parameters', 'no_units', 'no_notes',
         'no_references', 'theory_summary', 'c_no_comment', 'c_no_notes', 'c_no_references')

_SECTIONS = ('Parameters', 'Attributes', 'Returns', 'Yields', 'Raises', 'Warns', 'See Also', 'Notes',
             'References', 'Examples', 'Other Parameters', 'Methods', 'Warnings')

#: modules owned by the code agents while levels 1 and 2 are completed (group ``deferred``)
DEFERRED = set('''damping tied tied_rupture fused_tied rbe rigid distributed tabulated fused_solid
fused_shell shell3 anisotropic foam solid_materials beam spring'''.split())

GROUPS = {
    'api': '''solver model from_radioss from_abaqus agent_output sections handover initial_state
              imperfection restart sensors vtk_out pretension determinism __init__''',
    'elements_materials': '''shell4 shell4fi tshell hex8r tetpenta plane_stress joints fastener''',
    'contact_failure_composites': '''contact contact_extra fused_contact composite ply_damage cohesive
              cohesive_contact failure ductile hyperelastic''',
    'integration_constraints': '''ams admas nodal_dt pressure rwall rwall_shapes step_graph
              fused_rigid''',
}
_GROUP = {m: g for g, ms in GROUPS.items() for m in ms.split()}

#: modules whose classes implement a formulation (element, material, contact, failure, integration)
FORMULATION = set('''shell4 shell4fi shell3 tshell hex8r tetpenta plane_stress solid_materials
hyperelastic tabulated failure ductile anisotropic composite ply_damage foam cohesive
cohesive_contact beam spring joints fastener contact contact_extra tied tied_rupture rigid rbe rwall
rwall_shapes pressure damping ams admas nodal_dt hex8 basic ccf3d ccf3d_mat'''.split())

#: names of physical quantities, whose description states a unit or a shape
PHYSICAL = re.compile(r'^(E\d*|G\d*|nu\d*|rho|sig\w*|eps\w*|deps\w*|thk|thickness|t|dt|dt_\w+|dtavg|mass\w*|area\w*|'
                      r'vol\w*|length\w*|lc|u|v|v0|w|w0|x|X0?|coords|forces|f|gap\w*|stiff\w*|rate\w*|'
                      r'density|velocity|pressure|temp\w*|T|energy|GI*c\w*|sy\w*|sigy\w*|h|d|disp\w*)$')
UNIT = re.compile(r'\([^()]*(,\s*\d*[^()]*)\)|\bunits?\b|dimensionless|\bratio\b|fraction|\bfactor\b|'
                  r'\b(mm|m|s|ms|kg|N|kN|MPa|GPa|Pa|J|mJ|K|rad|t|tonne)\b(\^?-?\d|/|\)|,|\.|;|$|\s)|'
                  r'time|scalar|^ \{|per (unit|point|element|node)|as :|see :', re.M)
_CITATION = re.compile(r'\bet al\b|\(\s*(19|20)\d\d[a-z]?\s*\)|[A-Z]\w+,? (19|20)\d\d\b|\[\d+\]_')
_EQUATION = re.compile(r'\.\. math::|(?<![:`\w])`[^`]*=[^`]*`(?!`|_)')
_ROLE = re.compile(r':(class|func|meth|mod|doc):')


def sections(doc):
    r"""Split a docstring into its numpydoc sections

    Parameters
    ----------
    doc : str
        The docstring, with its indentation.

    Returns
    -------
    out : dict
        Text of each section by title; ``''`` holds the summary and the extended summary.
    """
    lines = inspect.cleandoc(doc).split('\n')
    out, name, buf = {}, '', []
    i = 0
    while i < len(lines):
        if (lines[i].strip() in _SECTIONS and i + 1 < len(lines)
                and re.match(r'^\s*-{3,}\s*$', lines[i + 1])):
            out[name] = '\n'.join(buf)
            name, buf = lines[i].strip(), []
            i += 2
            continue
        buf.append(lines[i])
        i += 1
    out[name] = '\n'.join(buf)
    return out


def documented_parameters(text):
    r"""Names and descriptions of a ``Parameters`` section

    Parameters
    ----------
    text : str
        Body of the section, without indentation.

    Returns
    -------
    out : list of (str, str)
        Name (without ``*``) and type plus description of each parameter, in order; an entry
        ``a, b : float`` gives one item per name.
    """
    out = []
    for ln in text.split('\n'):
        if ln and not ln[0].isspace():
            head, _, typ = ln.partition(' :')
            names = [n.strip().lstrip('\\*') for n in head.rstrip(':').split(',')]
            out += [[n, typ + '\n', len(names)] for n in names if n]
        elif out:
            for item in out[-out[-1][2]:]:
                item[1] += ln.strip() + '\n'
    return [(n, d) for n, d, _ in out]


def signature(node, method):
    r"""Argument names of a function definition

    Parameters
    ----------
    node : ast.FunctionDef
        The function.
    method : bool
        Drop the first argument (``self`` or ``cls``) unless the function is a static method.

    Returns
    -------
    names : list of str
        Positional, variadic and keyword-only arguments in the order of the signature;
        the name of a ``**`` argument keeps its stars.
    """
    a = node.args
    names = [x.arg for x in a.posonlyargs + a.args]
    if method and 'staticmethod' not in _decorators(node):
        names = names[1:]
    names += [a.vararg.arg] if a.vararg else []
    names += [x.arg for x in a.kwonlyargs]
    names += ['**' + a.kwarg.arg] if a.kwarg else []
    return names


def _decorators(node):
    out = []
    for d in node.decorator_list:
        d = d.func if isinstance(d, ast.Call) else d
        out.append(d.attr if isinstance(d, ast.Attribute) else getattr(d, 'id', ''))
    return out


class _Package:
    r"""Classes of all parsed modules by name, to follow inherited constructors and docstrings"""

    def __init__(self):
        self.classes = {}

    def add(self, mod, tree):
        for n in tree.body:
            if isinstance(n, ast.ClassDef):
                self.classes.setdefault(n.name, []).append((mod, n))

    def mro(self, mod, cls):
        r"""The class and its bases found in the package, nearest first"""
        out, todo = [], [(mod, cls)]
        while todo:
            m, c = todo.pop(0)
            if c in out:
                continue
            out.append(c)
            for b in c.bases:
                name = b.attr if isinstance(b, ast.Attribute) else getattr(b, 'id', None)
                cand = self.classes.get(name, [])
                same = [x for x in cand if x[0] == m]
                todo += same[:1] or cand[:1]
        return out

    def constructor(self, mod, cls):
        r"""Argument names of the constructor, ``None`` when it is not defined in the package"""
        for c in self.mro(mod, cls):
            for n in c.body:
                if isinstance(n, ast.FunctionDef) and n.name == '__init__':
                    return signature(n, True), ast.get_docstring(n, clean=False)
            if 'dataclass' in _decorators(c):
                return [n.target.id for n in c.body if isinstance(n, ast.AnnAssign)
                        and 'ClassVar' not in ast.dump(n.annotation)], None
        return None, None

    def inherits_parameters(self, mod, cls):
        r"""Whether the constructor comes from a base class that documents its ``Parameters``"""
        for i, c in enumerate(self.mro(mod, cls)):
            own = any(isinstance(n, ast.FunctionDef) and n.name == '__init__' for n in c.body)
            if i == 0 and own:
                return False
            if i and 'Parameters' in sections(ast.get_docstring(c, clean=False) or ''):
                return True
            if own:
                return False
        return False

    def inherited_doc(self, mod, cls, name):
        r"""Docstring of the nearest base method of the same name"""
        for c in self.mro(mod, cls)[1:]:
            for n in c.body:
                if isinstance(n, ast.FunctionDef) and n.name == name and ast.get_docstring(n):
                    return ast.get_docstring(n, clean=False)
        return None


def audit_docstring(doc, params, formulation=False):
    r"""Gaps of one docstring

    Parameters
    ----------
    doc : str or None
        The docstring.
    params : list of str or None
        Arguments of the object; ``None`` when it takes none by nature (module, property).
    formulation : bool
        Whether ``Notes`` and ``References`` are expected.

    Returns
    -------
    gaps : list of (str, str)
        Kind and detail of each gap.
    """
    if not doc or not doc.strip():
        return [('missing', '')]
    gaps, sec = [], sections(doc)
    head = sec['']
    first = head.strip().split('\n\n')[0]
    if not first or len(first.split('\n')) > 3:
        gaps.append(('no_summary', first[:60].replace('\n', ' ')))
    if 'Parameters' in sec or 'Other Parameters' in sec:
        items = documented_parameters(sec.get('Parameters', '') + '\n' + sec.get('Other Parameters', ''))
        names = [n for n, _ in items]
        kwargs = bool(params) and params[-1].startswith('**')
        params = [n.lstrip('*') for n in params or [] if not n.startswith('_')]     # not private
        if kwargs and params[-1] not in names and names[:len(params) - 1] == params[:-1]:
            params = names          # the entries of ** are documented one by one
        if names != params:
            extra = [n for n in names if n not in params]
            lost = [n for n in params if n not in names]
            gaps.append(('mismatch', 'not in signature: %s; undocumented: %s%s' % (
                extra, lost, '' if extra or lost else '; order differs')))
        gaps += [('no_units', n) for n, d in items if PHYSICAL.match(n) and not UNIT.search(d)]
    elif params and not all(n.startswith('_') for n in params) and not (
            {n.lstrip('*') for n in params if not n.startswith('_')}
            <= {n for n, _ in documented_parameters(sec.get('Attributes', ''))}):
        gaps.append(('no_parameters', ', '.join(params)))
    if formulation:
        if 'Notes' not in sec:
            gaps.append(('no_notes', ''))
        if 'References' not in sec and not _ROLE.search(sec.get('Notes', '')):
            gaps.append(('no_references', ''))
    module = params is None and inspect.cleandoc(doc).split('\n')[1:2] and re.match(
        r'^[=-]{4,}$', inspect.cleandoc(doc).split('\n')[1])       # overview: may name its sources
    m = re.search(r'\.\. math::', head) if module else _EQUATION.search(head) or _CITATION.search(head)
    if m:
        gaps.append(('theory_summary', m.group(0)[:60].replace('\n', ' ')))
    return gaps


def audit_module(path, package, root=ROOT):
    r"""Gaps of the public objects of a Python module

    Parameters
    ----------
    path : pathlib.Path
        The source file.
    package : _Package
        Classes of the package, for inherited constructors and docstrings.
    root : pathlib.Path
        Root of the repository, to which the reported paths are relative.

    Returns
    -------
    n : int
        Number of public objects.
    gaps : list of dict
        ``file``, ``line``, ``object``, ``kind`` and ``detail`` of each gap.
    """
    tree = ast.parse(path.read_text())
    rel = str(path.relative_to(root))
    test = rel.startswith('tests')
    form = path.stem in FORMULATION and not test
    gaps, count = [], [0]

    def add(name, line, found):
        count[0] += 1
        gaps.extend(dict(file=rel, line=line, object=name, kind=k, detail=d) for k, d in found)

    add('<module>', 1, audit_docstring(ast.get_docstring(tree, clean=False), None))
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and not n.name.startswith('_'):
            if test and not n.name.startswith('test'):
                continue
            params = None if test else signature(n, False)
            add(n.name, n.lineno, audit_docstring(ast.get_docstring(n, clean=False), params))
        elif isinstance(n, ast.ClassDef) and not n.name.startswith('_') and not test:
            doc = ast.get_docstring(n, clean=False)
            params, idoc = package.constructor(rel, n)
            if doc and idoc and 'Parameters' not in sections(doc):
                sec = sections(idoc)
                if 'Parameters' in sec:
                    doc = inspect.cleandoc(doc) + '\n\nParameters\n----------\n' + sec['Parameters']
            if doc and 'Parameters' not in sections(doc) and package.inherits_parameters(rel, n):
                params = []             # the constructor and its documentation are the base's
            add(n.name, n.lineno, audit_docstring(doc, params, form))
            for f in n.body:
                if not isinstance(f, ast.FunctionDef) or (f.name.startswith('_') and f.name != '__call__'):
                    continue
                deco = _decorators(f)
                if 'setter' in deco or 'deleter' in deco:
                    continue
                prop = 'property' in deco or 'cached_property' in deco
                own = ast.get_docstring(f, clean=False)
                if own is None and package.inherited_doc(rel, n, f.name):
                    count[0] += 1       # rendered with the docstring of the base (inspect.getdoc)
                    continue
                add('%s.%s' % (n.name, f.name), f.lineno,
                    audit_docstring(own, None if prop else signature(f, True)))
    return count[0], gaps


_CFUN = re.compile(r'^(?!\s*(?:if|for|while|switch|return|else|do|namespace|struct|class|enum|union|'
                   r'#|//|typedef|using|extern "C" \{))[\w:<>,*&\s\[\]]*?\b([A-Za-z_]\w*)\s*\(')


def audit_csrc(path, root=ROOT):
    r"""Gaps of the comment blocks of a C++ or CUDA source

    A function is a definition at namespace scope. A kernel is a function marked ``FEX_HD``,
    ``__device__``, ``__global__`` or ``HD`` in a header.

    Parameters
    ----------
    path : pathlib.Path
        The source file.
    root : pathlib.Path
        Root of the repository, to which the reported paths are relative.

    Returns
    -------
    n : int
        Number of functions.
    gaps : list of dict
        As :func:`audit_module`.
    """
    rel = str(path.relative_to(root))
    lines = path.read_text().split('\n')
    clean, in_block = [], False
    for ln in lines:                    # blank the comments and strings, keep the line numbers
        s = re.sub(r'"(\\.|[^"\\])*"', '""', ln)
        if in_block:
            if '*/' not in s:
                clean.append('')
                continue
            s, in_block = s.split('*/', 1)[1], False
        s = re.sub(r'/\*.*?\*/', '', s).split('//')[0]
        if '/*' in s:
            s, in_block = s.split('/*')[0], True
        clean.append(s)
    n, gaps, stack, start, buf, macro = 0, [], [], None, '', False
    for i, s in enumerate(clean):
        if macro or s.lstrip().startswith('#'):
            macro = s.rstrip().endswith('\\')
            continue
        for ch in s + '\n':
            scope = all(x == 'ns' for x in stack)
            if ch == '{':
                head = buf.strip()
                if scope:
                    if re.search(r'\bnamespace\b|extern\s+""', head):
                        stack.append('ns')
                    else:
                        m = _CFUN.match(re.sub(r'template\s*<[^{;]*?>\s*(?=\w)', '', head))
                        stack.append('body')
                        if m and not re.match(r'(struct|class|enum|union)\b', head):
                            n += 1
                            _check_comment(rel, lines, start, m.group(1), head, gaps)
                else:
                    stack.append('body')
                buf, start = '', None
            elif ch == '}':
                if stack:
                    stack.pop()
                buf, start = '', None
            elif ch == ';' and scope and buf.count('(') == buf.count(')'):
                buf, start = '', None
            elif scope:
                if start is None and not ch.isspace():
                    start = i
                buf += ch
    return n, gaps


def _check_comment(rel, lines, start, name, head, gaps):
    block, j = [], start - 1
    while j >= 0 and (re.match(r'\s*(//|/\*|\*)', lines[j]) or lines[j].rstrip().endswith('*/')):
        block.append(lines[j])
        j -= 1
    text = '\n'.join(block)
    found = []
    if not block:
        found.append('c_no_comment')
    if re.search(r'\bFEX_HD\b|\bHD\b|__device__|__global__', head) and rel.endswith(('.h', '.cuh')):
        found += [k for k, w in (('c_no_notes', 'Notes:'), ('c_no_references', 'References:'))
                  if w not in text]
    gaps.extend(dict(file=rel, line=start + 1, object=name, kind=k, detail='') for k in found)


def group_of(rel):
    r"""Module group of a file, for the table

    Parameters
    ----------
    rel : str
        Path relative to the root of the repository.

    Returns
    -------
    group : str
        ``deferred`` for the files of :data:`DEFERRED`, a key of :data:`GROUPS`, ``coupon``,
        ``tests``, ``csrc`` or ``csrc_deferred``.
    """
    p = Path(rel)
    if p.parts[0] == 'csrc':
        return 'csrc_deferred' if p.name.startswith(('fex_solid', 'fex_shell')) else 'csrc'
    if p.parts[0] != 'crashproof':
        return p.parts[0]
    if 'explicit' not in p.parts:
        return 'coupon'
    return 'deferred' if p.stem in DEFERRED else _GROUP.get(p.stem, 'explicit_other')


def audit(root=ROOT, parts=('crashproof', 'tests', 'csrc')):
    r"""Audit the repository

    Parameters
    ----------
    root : pathlib.Path
        Root of the repository.
    parts : sequence of str
        Folders to audit, of ``'crashproof'``, ``'tests'`` and ``'csrc'`` (default: all).

    Returns
    -------
    counts : dict
        Number of public objects (functions for ``csrc/``) of each file.
    gaps : list of dict
        All gaps, see :func:`audit_module`.
    """
    root = Path(root)
    package = _Package()
    files = sorted((root / 'crashproof').rglob('*.py')) if 'crashproof' in parts else []
    files += sorted((root / 'tests').glob('test_*.py')) if 'tests' in parts else []
    for f in files:
        package.add(str(f.relative_to(root)), ast.parse(f.read_text()))
    counts, gaps = {}, []
    for f in files:
        n, g = audit_module(f, package, root)
        counts[str(f.relative_to(root))] = n
        gaps += g
    for f in sorted((root / 'csrc').iterdir()) if 'csrc' in parts else ():
        if f.suffix in ('.h', '.cuh', '.cpp', '.cu'):
            n, g = audit_csrc(f, root)
            counts[str(f.relative_to(root))] = n
            gaps += g
    return counts, gaps


def table(counts, gaps, per_module=False):
    r"""Text table of the number of gaps of each kind

    Parameters
    ----------
    counts, gaps : dict, list of dict
        Output of :func:`audit`.
    per_module : bool
        One row per file instead of one per group.

    Returns
    -------
    text : str
        The table, with the columns of :data:`KINDS`.
    """
    key = (lambda f: f) if per_module else group_of
    nobj, c = Counter(), {}
    for f, n in counts.items():
        nobj[key(f)] += n
    for g in gaps:
        c.setdefault(key(g['file']), Counter())[g['kind']] += 1
    w = max(len(k) for k in nobj) + 1
    short = ('missing', 'mismatch', 'summary', 'params', 'units', 'notes', 'refs', 'theory',
             'c_comm', 'c_notes', 'c_refs')
    rows = ['%-*s%6s ' % (w, 'group', 'n') + ' '.join('%8s' % s for s in short)]
    for k in nobj:
        if per_module and k not in c:
            continue
        rows.append('%-*s%6d ' % (w, k, nobj[k])
                    + ' '.join('%8d' % c.get(k, {}).get(q, 0) for q in KINDS))
    return '\n'.join(rows)


def main(argv=None):
    r"""Command line of the audit

    Parameters
    ----------
    argv : list of str or None
        Arguments; ``None`` for those of the process.

    Returns
    -------
    status : int
        0, also when there are gaps: the pass or fail rule is in ``tests/test_doc_levels.py``.
    """
    ap = argparse.ArgumentParser(description='Audit of the documentation levels 1 and 2')
    ap.add_argument('--root', default=str(ROOT))
    ap.add_argument('--json', help='write the counts and all gaps to this file')
    ap.add_argument('--parts', nargs='+', default=('crashproof', 'tests', 'csrc'), help='folders')
    ap.add_argument('--per-module', action='store_true')
    ap.add_argument('--list', nargs='+', metavar='FILE', help='list the gaps of these files')
    ap.add_argument('--kind', nargs='+', choices=KINDS, help='restrict --list to these kinds')
    a = ap.parse_args(argv)
    counts, gaps = audit(a.root, a.parts)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(counts=counts, gaps=gaps), indent=1))
    if a.list:
        for g in gaps:
            if any(g['file'].startswith(f) for f in a.list) and (not a.kind or g['kind'] in a.kind):
                print('%(file)s:%(line)d %(object)s %(kind)s %(detail)s' % g)
    else:
        print(table(counts, gaps, a.per_module))
    return 0


if __name__ == '__main__':
    sys.exit(main())
