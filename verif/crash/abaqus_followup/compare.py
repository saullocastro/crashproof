r"""Abaqus/Explicit against ``model_from_abaqus`` + CrashSolver for the Abaqus follow-up.

    ~/bin/pyfex verif/crash/abaqus_followup/compare.py run <case> [...]   # crashproof runs
    ~/bin/pyfex verif/crash/abaqus_followup/compare.py table              # comparison table

Uses the run and comparison functions of ``verif/crash/abaqus_reader/compare.py`` (same
definitions: max |difference| / max |Abaqus| over the history, set means of U and V) with the
results written to ``runs/`` here. Cases:

- ``mixed_tet``: the C3D4 / C3D10M / C3D6 columns of ``decks.py`` (Abaqus run in
  ``~/work/runs_cp_abaqus_followup/abaqus``);
- ``impact_steel``, ``impact_n9``: the steel-plate impacts of the reader verification
  (Abaqus results of ``~/work/runs_cp_abaqus_reader/abaqus``), now with the Simpson rule and
  the rigid cap's mass on its reference node (contact masses of the rigid body);
- ``impact_steel_trap``: ``impact_steel`` with ``thickness_rule='trapezoid'`` (only the rigid
  body changes against the reader's run);
- ``plate_hashin``: the composite plate impact (composite section, rule unchanged) without the
  reader's mass spreading.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'abaqus_reader'))
import compare as C  # noqa: E402

OLD = os.path.expanduser('~/work/runs_cp_abaqus_reader/abaqus')
NEW = os.path.expanduser('~/work/runs_cp_abaqus_followup/abaqus')
C.OUT = os.path.join(HERE, 'runs')
C.EXTRA = {
    'mixed_tet': os.path.join(NEW, 'mixed_tet', 'mixed_tet.inp'),
    'impact_steel': os.path.join(OLD, 'impact_steel', 'impact_steel.inp'),
    'impact_n9': os.path.join(OLD, 'impact_n9', 'impact_n9.inp'),
    'impact_steel_trap': os.path.join(OLD, 'impact_steel', 'impact_steel.inp'),
    'plate_hashin': os.path.join(OLD, 'plate_hashin', 'plate_hashin.inp'),
}
KW = {'impact_steel_trap': dict(thickness_rule='trapezoid')}

# the history columns of instance-qualified node sets (``U3_TET4-1.TOPC``) keep their names
_genfromtxt = C.np.genfromtxt
C.np.genfromtxt = lambda *a, **k: _genfromtxt(*a, **dict(k, deletechars=''))
CASES = list(C.EXTRA)

if __name__ == '__main__':
    what = sys.argv[1]
    sel = sys.argv[2:] or CASES
    if what == 'run':
        for c in sel:
            C.run(c, **KW.get(c, {}))
    else:
        C.table(sel)
