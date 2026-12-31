"""Field outputs of the deck of given_motion.py as .json: ``abaqus python read_motion.py motion.odb motion.json``

[{RF, RM: {node: [3]}, S, LE: {element: [point][section point][4]}, PEEQ, SE, STH: {element: ...}}], one entry per frame. Python 2.7 of Abaqus.
"""
from __future__ import print_function
import json
import sys

from odbAccess import openOdb


def data(v):
    x = v.dataDouble if str(v.precision) == 'DOUBLE_PRECISION' else v.data
    return [float(q) for q in x] if hasattr(x, '__len__') else float(x)


odb = openOdb(sys.argv[1], readOnly=True)
out = []
for fr in list(odb.steps.values())[0].frames:
    q = {'time': fr.frameValue}
    for n in fr.fieldOutputs.keys():
        o, d = fr.fieldOutputs[n], {}
        for v in o.values:
            if v.elementLabel is None:
                d[v.nodeLabel] = data(v)
            elif v.sectionPoint is None or n in ('STH', 'SE'):
                d.setdefault(v.elementLabel, {})[v.integrationPoint] = data(v)
            else:
                d.setdefault(v.elementLabel, {}).setdefault(v.integrationPoint, {})[v.sectionPoint.number] = data(v)
        for e, p in d.items():
            if isinstance(p, dict):
                d[e] = [([p[i][s] for s in sorted(p[i])] if isinstance(p[i], dict) else p[i]) for i in sorted(p)]
        q[n] = d
    out.append(q)
with open(sys.argv[2], 'w') as f:
    json.dump(out, f)
print(sys.argv[2], len(out), sorted(out[-1]))
