r"""
Documentation levels 1 and 2 of the package (``tools/doc_audit.py``)
====================================================================

The audit parses the sources and imports nothing of the package. The hard rules are checked for
the modules listed in :data:`DONE` only: a module enters the list when its docstrings are complete,
and from then on a new argument or public function without documentation fails here.
"""
import ast
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('doc_audit', str(ROOT / 'tools' / 'doc_audit.py'))
doc_audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(doc_audit)

#: modules whose docstrings follow the levels 1 and 2, relative to the root of the repository
DONE = """
crashproof/__init__.py
crashproof/abaqus.py
crashproof/batch.py
crashproof/build.py
crashproof/coupon_output.py
crashproof/deck.py
crashproof/explicit/__init__.py
crashproof/explicit/abaqus_beams.py
crashproof/explicit/admas.py
crashproof/explicit/agent_output.py
crashproof/explicit/ams.py
crashproof/explicit/anisotropic.py
crashproof/explicit/batch_models.py
crashproof/explicit/beam.py
crashproof/explicit/beam_sections.py
crashproof/explicit/cohesive.py
crashproof/explicit/cohesive_contact.py
crashproof/explicit/composite.py
crashproof/explicit/contact.py
crashproof/explicit/contact_audit.py
crashproof/explicit/contact_extra.py
crashproof/explicit/damping.py
crashproof/explicit/determinism.py
crashproof/explicit/distributed.py
crashproof/explicit/distributed_contact.py
crashproof/explicit/distributed_hooks.py
crashproof/explicit/ductile.py
crashproof/explicit/failure.py
crashproof/explicit/failure_index.py
crashproof/explicit/fastener.py
crashproof/explicit/fibre_beam.py
crashproof/explicit/foam.py
crashproof/explicit/from_abaqus.py
crashproof/explicit/from_radioss.py
crashproof/explicit/fused_contact.py
crashproof/explicit/fused_rigid.py
crashproof/explicit/fused_shell.py
crashproof/explicit/fused_solid.py
crashproof/explicit/fused_line.py
crashproof/explicit/fused_joint.py
crashproof/explicit/fused_tied.py
crashproof/explicit/handover.py
crashproof/explicit/hex8r.py
crashproof/explicit/hyperelastic.py
crashproof/explicit/imperfection.py
crashproof/explicit/initial_state.py
crashproof/explicit/joints.py
crashproof/explicit/model.py
crashproof/explicit/modes.py
crashproof/explicit/nodal_dt.py
crashproof/explicit/plane_stress.py
crashproof/explicit/ply_damage.py
crashproof/explicit/pressure.py
crashproof/explicit/pretension.py
crashproof/explicit/quadratic_beam.py
crashproof/explicit/quasi_static.py
crashproof/explicit/rbe.py
crashproof/explicit/restart.py
crashproof/explicit/rigid.py
crashproof/explicit/rwall.py
crashproof/explicit/rwall_shapes.py
crashproof/explicit/sections.py
crashproof/explicit/sensors.py
crashproof/explicit/shell3.py
crashproof/explicit/shell4.py
crashproof/explicit/shell4fi.py
crashproof/explicit/solid_materials.py
crashproof/explicit/solver.py
crashproof/explicit/spring.py
crashproof/explicit/step_graph.py
crashproof/explicit/step_guard.py
crashproof/explicit/tabulated.py
crashproof/explicit/tetpenta.py
crashproof/explicit/tied.py
crashproof/explicit/tied_rupture.py
crashproof/explicit/truss.py
crashproof/explicit/tshell.py
crashproof/explicit/vtk_out.py
crashproof/ext_build.py
crashproof/fused.py
crashproof/hex8.py
crashproof/materials/__init__.py
crashproof/materials/basic.py
crashproof/materials/ccf3d.py
crashproof/materials/ccf3d_mat.py
crashproof/radioss.py
crashproof/results/__init__.py
crashproof/results/__main__.py
crashproof/results/cli.py
crashproof/results/metrics.py
crashproof/results/schema.py
crashproof/results/units.py
crashproof/results/writer.py
crashproof/solver.py
crashproof/study/__init__.py
crashproof/study/__main__.py
crashproof/study/analysis.py
crashproof/study/cli.py
crashproof/study/deck.py
crashproof/study/designs.py
crashproof/study/driver.py
crashproof/study/execute.py
crashproof/study/responses.py
""".split()


@pytest.fixture(scope='module')
def report():
    return doc_audit.audit(ROOT)


def test_done_modules_exist(report):
    r"""Every entry of the list of finished modules is an audited file (exact set inclusion)"""
    assert set(DONE) <= set(report[0])


def test_done_modules_follow_the_hard_rules(report):
    r"""The finished modules have no missing docstring and no ``Parameters`` that differ from the
    signature (the gaps of the kinds ``doc_audit.HARD``)"""
    bad = ['%(file)s:%(line)d %(object)s: %(kind)s %(detail)s' % g for g in report[1]
           if g['file'] in DONE and g['kind'] in doc_audit.HARD]
    assert not bad, '\n'.join(bad)


def _gaps(src, params_of='f'):
    fn = [n for n in ast.parse(src).body if getattr(n, 'name', '') == params_of][0]
    doc = ast.get_docstring(fn, clean=False)
    return [k for k, _ in doc_audit.audit_docstring(doc, doc_audit.signature(fn, False))]


def test_rules_detect_known_gaps():
    r"""The checker reports a missing docstring, an undocumented argument and a wrong order, and
    accepts grouped names, starred names and entries of ``**kw`` documented one by one (small
    functions written for this test)"""
    doc = 'def f(%s):\n    """Sum\n\n    Parameters\n    ----------\n%s    """\n'
    par = lambda *n: ''.join('    %s : float\n        Value, m.\n' % x for x in n)
    assert _gaps('def f(a):\n    pass\n') == ['missing']
    assert _gaps(doc % ('a, b', par('a'))) == ['mismatch']
    assert _gaps(doc % ('a, b', par('b', 'a'))) == ['mismatch']
    assert _gaps(doc % ('a, b', par('a, b'))) == []
    assert _gaps(doc % ('a, *b, c=1, **kw', par('a', '*b', 'c', '**kw'))) == []
    assert _gaps(doc % ('a, **kw', par('a', 'gap', 'fric'))) == []
    assert _gaps(doc % ('a, _depth=0', par('a'))) == []
    assert _gaps('def f(a):\n    """Sum"""\n') == ['no_parameters']


def test_csrc_comment_blocks(tmp_path):
    r"""Functions of a C++ source with and without a comment block are told apart, and calls and
    declarations are not counted (source written for this test)"""
    d = tmp_path / 'csrc'
    d.mkdir()
    f = d / 'k.h'
    f.write_text('namespace n {\n// area\n// Notes: A = b h\n// References: none\n'
                 'FEX_HD inline double a(double b, double h) {\n    if (b > 0) { return b * h; }\n'
                 '    return 0.;\n}\nvoid decl(int i);\nstruct S { int i; };\n'
                 'template <int N>\nFEX_HD void g(double* x) { a(1., 2.); }\n}\n')
    n, gaps = doc_audit.audit_csrc(f, tmp_path)
    assert n == 2
    assert [(g['object'], g['kind']) for g in gaps] == [
        ('g', 'c_no_comment'), ('g', 'c_no_notes'), ('g', 'c_no_references')]
