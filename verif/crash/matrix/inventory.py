r"""Inventory of the features and of the ways to run them, made from the code.

    python inventory.py classes      the classes that the code defines, and the level of the matrix that holds each of them
    python inventory.py table        write the table of the documentation (doc/source/what_runs.rst)

:func:`classes` finds the public classes of ``crashproof.explicit``; :func:`reached` walks through the models of all single levels
(:data:`models.FACTORS`) and notes the classes in them, with those that an output attaches to the solver. A class that is in no model must be in :data:`OTHER` with a reason, so a new
feature without a level makes ``tests/test_matrix.py`` fail. :func:`reasons` asks the code which ways to run refuse a model, and why.
"""
import collections
import importlib
import inspect
import os
import pkgutil
import re
import sys
import tempfile
import warnings
from types import SimpleNamespace
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matrix as X  # noqa: E402
import models as M  # noqa: E402
import crashproof.explicit as package  # noqa: E402
from crashproof.explicit import batch_models, distributed  # noqa: E402
from crashproof.explicit.sensors import GatedContact  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

PAGE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), 'doc', 'source', 'what_runs.rst')
#: classes that no level holds, and why
OTHER = {
    'solver, batch and decomposition themselves': (
        'CrashModel CrashSolver BatchModel BatchSolver DesignView MemberContact JoinedContact Decomposition InterfaceSum SharedNodes NodalDt '
        'DistributedSolver DividedContacts SharedAMS NodalPressureSum GlobalState Monitors StepGraph HostReads CompiledStep LazyEnergies DeviceLoads DeviceMonitors '
        'AmplitudeTable FixedSum Derived NodeBounds RigidGroup RBE2Group RBE3Group CouplingCompliance CompiledContact KinematicNodes NodalTimeStep GlobalStep '
        'ShortIncrement JointSum Motion NotFiniteError BorderPoints AtPoints OffsetSurface DeletionWatch'),
    'reader': 'AbaqusWarning AbaqusInfo RadiossInfo SmoothStepAmplitude',
    'attached after the set-up of the solver (levels of output, and tests of the output)': (
        'AgentOutput Probe DistributedOutput VTKWriter RestartWriter StrengthAssessment Rule MaxStress MaxStrain TsaiWu VonMises QuasiStatic '
        'Interlaminar CoreShear TransverseShear '
        'Controls TimeStepErosion ContactAudit'),
    'changes the initial state or the geometry before the run (tests of its module)': 'PreloadState StateHook InitialState',
    'analysis of its own, not a part of a run': 'StateSnapshot TangentProduct Modes',
    'state inside a material': 'PointState',
    'base class': 'YieldFunction Sensor',
    'added with a rigid wall and a rigid body together (rows of the covering design)': 'RigidPredictor',
    'material option of the tests of its module': 'AdiabaticHeating Honeycomb',
    'joint whose time step needs the constraints that carry its ends (test_connector, test_connector_step)': 'Connectors PointInertia',
    'cut of a fastener, tested with the pretension': 'FastenerCut',
}
WAYS = collections.OrderedDict([
    ('compiled', 'Compiled'), ('device', 'Device time'), ('batch', 'Batch, common increment'), ('batch-device', 'Batch, device time'),
    ('dist', 'Several processes'), ('dist-device', 'Several processes, device time')])
TITLES = {'shell': 'Shell elements', 'mat': 'Shell materials (plate of ``Shell4``)', 'solid': 'Solid elements',
          'smat': 'Solid materials (block of ``Hex8R``)', 'line': 'Line elements', 'joint': 'Joints between surfaces', 'kin': 'Ties and rigid bodies',
          'contact': 'Contacts (with friction)', 'load': 'Loads and prescribed motions', 'wall': 'Rigid walls', 'hook': 'Damping and pretension',
          'delete': 'Deletion', 'sensor': 'Sensors', 'dt': 'Time step', 'output': 'Output'}


def classes():
    r"""``{name: module}`` of the public classes of ``crashproof.explicit`` (compiled versions left out)"""
    out = {}
    for x in pkgutil.iter_modules(package.__path__):
        mod = importlib.import_module('crashproof.explicit.' + x.name)
        out.update({n: x.name for n, c in vars(mod).items() if inspect.isclass(c) and c.__module__ == mod.__name__
                    and not n.startswith(('_', 'Fused'))})
    return out


def _walk(x, out, seen):
    if id(x) in seen or isinstance(x, (str, bytes, int, float, bool, type(None))):
        return
    seen.add(id(x))
    if isinstance(x, dict):
        x = list(x.values())
    if isinstance(x, (list, tuple, set)):
        for y in x:
            _walk(y, out, seen)
    elif inspect.isfunction(x) and x.__module__.startswith('crashproof'):      # a probe holds what it reads in its function
        for c in x.__closure__ or ():
            _walk(c.cell_contents, out, seen)
    elif type(x).__module__.startswith('crashproof') and not inspect.isclass(x):
        out.update(c.__name__ for c in type(x).__mro__[:1])
        _walk(getattr(x, '__dict__', {}), out, seen)


def reached():
    r"""``{class name: first level whose model holds it}``"""
    out = {}
    for f, v in X.levels():
        got, m = set(), M.build(X.single(f, v))
        if f == 'output':
            import ways
            with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, CP_MATRIX_DIR=tmp):
                ways.attach(CrashSolver(m))
                _walk(m, got, set())
                ways.outputs(m, read=False)                    # closes the files
        else:
            _walk(m, got, set())
        for n in got:
            out.setdefault(n, '%s: %s' % (f, v))
    return out


def other():
    return {n: why for why, names in OTHER.items() for n in names.split()}


def reasons(row):
    r"""``{way: reason why the code refuses the row, '' if it runs}``"""
    from ways import fuse
    out = {}
    torch_blocks = []
    m = M.build(row)
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_rigid import fuse_rigid
    from crashproof.explicit.fused_shell import fuse_model
    fuse_model(m, report=torch_blocks)
    fuse_contacts(m, report=torch_blocks)
    fuse_rigid(m, report=torch_blocks)
    names = ['%s: %s' % (k[1], k[2] or 'no compiled version') if isinstance(k, tuple) else str(k) for k in torch_blocks]
    names += ['%s: no compiled version' % type(r).__name__ for r in m.rigid if type(r).__name__ in ('RBE2', 'RBE3')]
    out['compiled'] = '; '.join(dict.fromkeys(names))
    ok, why = CrashSolver.device_time_support(SimpleNamespace(model=m))
    out['device'] = '' if ok else why
    if row.get('output') == 'strength':
        out['dist'] = 'it would judge one partition only'
    else:
        out['dist'] = '; '.join(distributed.why_not(M.build(row)))
    D = distributed.DistributedSolver
    q = SimpleNamespace(_support=None, global_model=m, model=m, _any=bool)
    q.shared = SimpleNamespace(model=m, contact=None, gates=[isinstance(c, GatedContact) for c in m.contacts])
    q._shared_support = lambda: D._shared_support(q)
    out['dist-device'] = out['dist'] or D.device_time_support(q)[1]
    clean = lambda q: '; '.join(dict.fromkeys(re.sub(r'design \d: (device-time mode: )?', '', x) for x in q))
    out['batch'] = clean(batch_models.why_not([M.build(row), M.build(row)]))
    out['batch-device'] = out['batch'] or clean(batch_models.why_not([fuse(M.build(row)), fuse(M.build(row))], device_time=True))
    return out


def table():
    r"""Text of the page: one table per factor, with the reasons of the refusals as numbered notes"""
    notes = {}
    note = lambda why: notes.setdefault(why, len(notes) + 1)
    rows = []
    for f, vs in M.FACTORS.items():
        rows += ['', TITLES[f], '-' * len(TITLES[f]), '', '.. list-table::', '    :header-rows: 1', '    :widths: 22' + ' 13' * len(WAYS), '',
                 '    * - Level'] + ['      - ' + t for t in WAYS.values()]
        for v in vs:
            if v is None:
                continue
            r = reasons(X.single(f, v))
            rows.append('    * - ``%s``' % v)
            for w in WAYS:
                no = 'torch' if w == 'compiled' else 'no'
                rows.append('      - ' + ('yes' if not r[w] else '%s (%d)' % (no, note(r[w]))))
    head = open(os.path.join(HERE, 'what_runs_head.txt')).read()
    clean = lambda q: q.replace('*', r'\*').replace('`', '')
    return head + '\n'.join(rows) + '\n\nNotes\n-----\n\n' + '\n'.join('%d. %s' % (n, clean(w)) for w, n in notes.items()) + '\n'


def main():
    warnings.simplefilter('ignore')
    if sys.argv[1:] == ['table']:
        with open(PAGE, 'w') as f:
            f.write(table())
        return
    r, o = reached(), other()
    for n, mod in sorted(classes().items(), key=lambda q: q[1]):
        print('%-22s %-26s %s' % (mod, n, r.get(n) or 'other: ' + o[n] if n in r or n in o else 'NOT COVERED'))


if __name__ == '__main__':
    main()
