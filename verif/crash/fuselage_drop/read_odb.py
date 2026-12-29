"""History outputs of an .odb as .json, for the small decks of decks.py: ``abaqus python read_odb.py JOB.odb [JOB2.odb ...] OUT.json``

``{job: {region: {variable: [[time, value], ...]}}}``; regions of nodes end with the label of the node. Python 2.7 of Abaqus.
"""
from __future__ import print_function
import json
import sys

from odbAccess import openOdb

out = {}
for path in sys.argv[1:-1]:
    odb = openOdb(path, readOnly=True)
    job = out.setdefault(path.replace("\\", "/").split("/")[-1][:-4], {})
    for s in odb.steps.values():
        for r in s.historyRegions.values():
            for k in r.historyOutputs.keys():
                job.setdefault(r.name, {}).setdefault(k, []).extend([float("%.7g" % t), float("%.7g" % v)] for t, v in r.historyOutputs[k].data)
    odb.close()
with open(sys.argv[-1], "w") as f:
    json.dump(out, f, sort_keys=True)
print(sys.argv[-1])
